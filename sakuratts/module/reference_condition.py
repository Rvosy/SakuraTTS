"""Portable audio and transcript conditions shared by the acoustic backends."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
import hashlib
import json
import logging
import tempfile
from pathlib import Path

import numpy as np
from ..model import V5_VARIANTS, VITS_VARIANTS


FORMAT = "sakuratts-prepared-reference-v1"
CFM_FORMAT = "sakuratts-cfm-reference-v1"
ARRAY_DTYPES = {
    "reference_phones": "int64", "prompt_semantic": "int64",
    "reference_bert": "float32", "ge": "float32", "ge512": "float32",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(array):
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def _array_dtypes(family, names):
    if family in V5_VARIANTS:
        dtypes = {"prompt_semantic": "int64", "ge": "float32", "mel_ref": "float32"}
        if "reference_phones" in names:
            dtypes.update(reference_phones="int64", reference_bert="float32")
        return dtypes
    if family == "v2":
        return {name: dtype for name, dtype in ARRAY_DTYPES.items() if name != "ge512"}
    return ARRAY_DTYPES


def validate_arrays(arrays, *, family="v2Pro"):
    dtypes = _array_dtypes(family, arrays)
    for name, dtype in dtypes.items():
        array = arrays[name]
        if array.dtype != np.dtype(dtype):
            raise ValueError(f"Reference dtype mismatch: {name}")
        if dtype == "float32" and not np.isfinite(array).all():
            raise ValueError(f"Non-finite reference array: {name}")
    prompt = arrays["prompt_semantic"]
    if prompt.ndim != 1 or prompt.size == 0 or (prompt < 0).any():
        raise ValueError("Expected nonempty one-dimensional reference semantic tokens")
    if "reference_phones" in arrays:
        phones = arrays["reference_phones"]
        if phones.ndim != 1 or phones.size == 0 or (phones < 0).any():
            raise ValueError("Expected nonempty one-dimensional reference phones")
        if arrays["reference_bert"].shape != (1024, phones.size):
            raise ValueError("Reference BERT and phone alignment mismatch")
    if family in V5_VARIANTS:
        mel = arrays["mel_ref"]
        if mel.ndim != 3 or mel.shape[:2] != (1, 100) or not mel.shape[-1]:
            raise ValueError("Expected V5 reference mel [1,100,frames]")
        return
    channels = 512 if family == "v2" else 1024
    if arrays["ge"].shape != (1, channels, 1):
        raise ValueError(f"Expected {family} ge [1,{channels},1]")
    if family != "v2" and arrays["ge512"].shape != (1, 512, 1):
        raise ValueError("Expected ge512 [1,512,1]")


@dataclass(frozen=True)
class PreparedReference:
    manifest: dict
    reference_phones: np.ndarray | None
    prompt_semantic: np.ndarray
    reference_bert: np.ndarray | None
    ge: np.ndarray
    ge512: np.ndarray | None = None
    mel_ref: np.ndarray | None = None
    fea_ref: np.ndarray | None = None

    def __post_init__(self):
        if self.manifest["model_family"] == "v2":
            # The VITS decoder API calls its MRTE input ge512 on every backend.
            object.__setattr__(self, "ge512", self.ge)

    @classmethod
    def load(cls, package):
        """Read the reference arrays; provenance metadata is descriptive."""
        package = Path(package)
        manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
        family = manifest["model_family"]
        if not (manifest["format"] == FORMAT and family in VITS_VARIANTS
                or manifest["format"] == CFM_FORMAT and family in V5_VARIANTS):
            raise ValueError("Unsupported reference condition format or model family")
        with np.load(package / manifest["archive"]["file"], allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in _array_dtypes(family, archive.files)}
        validate_arrays(arrays, family=family)
        for array in arrays.values():
            array.setflags(write=False)
        return cls(manifest=manifest, **{"reference_phones": None, "reference_bert": None, **arrays})


class JointReferenceCache:
    """Bind V5 audio to real phones in the active condition encoder's precision."""

    def __init__(self):
        self.directory = None
        self._disk_prefix = ()
        self.features = OrderedDict()

    def configure_disk(self, directory, backend, package_id):
        self.directory = directory
        self._disk_prefix = (backend.encode(), package_id.encode())

    @staticmethod
    def _save(path, features):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
        staged = Path(temporary.name)
        try:
            with temporary:
                np.save(temporary, features, allow_pickle=False)
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)

    def bind(self, reference, acoustic):
        identity = reference.manifest["identity"]
        phones = reference.reference_phones
        # In memory, each cache instance belongs to one immutable acoustic package.
        key = (identity["audio_sha256"].encode(), reference.prompt_semantic.tobytes(),
               reference.ge.tobytes(), phones.tobytes())
        if key in self.features:
            self.features.move_to_end(key)
        else:
            path = None
            if self.directory is not None:
                digest = hashlib.sha256()
                for value in (*self._disk_prefix, *key):
                    digest.update(len(value).to_bytes(8, "big"))
                    digest.update(value)
                path = self.directory / (digest.hexdigest() + ".npy")
            features = None
            if path is not None and path.is_file():
                try:
                    features = np.load(path, allow_pickle=False)
                except (OSError, EOFError, ValueError) as error:
                    logging.getLogger(__name__).debug("重新计算参考条件 | %s", error)
            if features is None:
                features = acoustic.encode_reference(reference.prompt_semantic[None, None, :],
                                                     phones[None, :], reference.ge)
                if path is not None:
                    try:
                        self._save(path, features)
                    except OSError as error:
                        logging.getLogger(__name__).debug("参考条件保存在内存，磁盘缓存写入失败 | %s", error)
            features.setflags(write=False)
            self.features[key] = features
            if len(self.features) > 8:
                self.features.popitem(last=False)
        return replace(reference, fea_ref=self.features[key])


@dataclass(frozen=True)
class BoundAcousticReference:
    """Immutable CPU conditions for one acoustic model.

    The byte-backed arrays cannot be made writable. This object never owns a
    model or the caller's mutable manifest, and switching requires a new model.
    """
    ge: np.ndarray
    ge512: np.ndarray

    @classmethod
    def from_reference(cls, reference, model_manifest):
        if not isinstance(reference, PreparedReference):
            raise TypeError("Binding requires a PreparedReference")
        family = model_manifest["config"]["model"]["version"]
        if family not in VITS_VARIANTS or reference.manifest["model_family"] != family:
            raise ValueError("Reference family and acoustic architecture must match")
        snapshots = {}
        for name in (("ge",) if family == "v2" else ("ge", "ge512")):
            shape = tuple(model_manifest["inputs"][name]["shape"])
            value = np.asarray(getattr(reference, name))
            if value.dtype != np.float32 or value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Expected finite FP32 {name} with shape {shape}")
            snapshots[name] = np.frombuffer(value.tobytes(order="C"), dtype=np.float32).reshape(shape)
        return cls(snapshots["ge"], snapshots.get("ge512", snapshots["ge"]))

    def validate_conditions(self, ge, ge512):
        for name, value in (("ge", ge), ("ge512", ge512)):
            expected = getattr(self, name)
            value = np.asarray(value)
            if value.dtype != np.float32 or not np.array_equal(value.view(np.uint32), expected.view(np.uint32)):
                raise ValueError(f"Bound acoustic reference {name} differs; load a new model for this reference")

    def validate_reference(self, reference):
        if not isinstance(reference, PreparedReference):
            raise TypeError("Binding requires a PreparedReference")
        self.validate_conditions(reference.ge, reference.ge512)
