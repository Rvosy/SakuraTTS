"""Locate the V5 inputs used by both cache selection and isolated preparation."""

import hashlib
from pathlib import Path
import pickle
import zipfile


VARIANTS = ("v5dev", "v5turbo")
PRETRAINED = Path("GPT_SoVITS/pretrained_models/gsv-v5-pretrained")
# process_ckpt.py at GPT-SoVITS 6d51ffce identifies the two stock PK archives
# by the MD5 of the first 8192 bytes. LoRA archives use the two-byte version.
_HEADERS = {b"07": "v5dev", b"08": "v5turbo"}
_STOCK = {"c4ce1f839a0d271e41963f9fb16ade76": "v5dev",
          "6bc5cb2a195cc8ec22b2e723cd4d6f47": "v5turbo"}


class _MetadataObject(dict):
    """A storage-free stand-in for tensor rebuilds and upstream HParams."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.update(state)


class _CheckpointMetadata(pickle.Unpickler):
    # Keep dictionary structure (including OrderedDict) and HParams fields.
    # Never invoke the original constructors or materialize tensor storage.
    def find_class(self, module, name):
        return _MetadataObject

    def persistent_load(self, storage):
        return None


def v5_identity(checkpoint):
    """Inspect metadata without loading PyTorch into the inference process."""
    with Path(checkpoint).open("rb") as stream:
        header = stream.read(8192)
    if header[:2] in _HEADERS:
        return _HEADERS[header[:2]], True
    if header[:2] != b"PK":
        return None
    stock = _STOCK.get(hashlib.md5(header).hexdigest())
    if stock:
        return stock, False
    # Full fine-tunes have ordinary torch ZIP headers. Read only their pickle
    # metadata, including HParams, without executing it or opening any storage.
    with zipfile.ZipFile(checkpoint) as archive:
        metadata = next((key for key in archive.namelist() if key == "data.pkl" or key.endswith("/data.pkl")), None)
        if metadata:
            with archive.open(metadata) as stream:
                config = _CheckpointMetadata(stream).load().get("config", {})
            variant = config.get("model", {}).get("version")
            if variant in VARIANTS:
                return variant, False
    return None


def checkpoint_family(checkpoint, source):
    """Use the upstream classifier, with full V5 PK metadata and legacy-source diagnostics."""
    v5 = v5_identity(checkpoint) if Path(checkpoint).is_file() else None
    if v5:
        if not (Path(source) / "GPT_SoVITS/module/models_v5.py").is_file():
            raise FileNotFoundError("GPT-SoVITS source lacks V5 support (GPT_SoVITS/module/models_v5.py). "
                                    "Upgrade runtime/preparation or select V5 source with --official-source.")
        return v5
    from process_ckpt import get_sovits_version_from_path_fast
    _, variant, lora = get_sovits_version_from_path_fast(str(checkpoint))
    return variant, lora


def resource_path(checkpoint, source, filename, override, setting):
    if override:
        return Path(override).resolve(strict=True)
    for path in (Path(checkpoint).parent / filename, Path(source) / PRETRAINED / filename):
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing V5 {filename}. Set sakuratts.{setting} or place {filename} "
                            f"beside {checkpoint} or under {Path(source) / PRETRAINED}.")


def conversion_resources(checkpoint, options, variant, lora):
    filenames = {"v5_vocoder": "vocoder.pth"}
    if lora:
        filenames["v5_base"] = f"s2G{variant}.pth"
    return {key: resource_path(checkpoint, options["official_source"], filename, options.get(key), key)
            for key, filename in filenames.items()}
