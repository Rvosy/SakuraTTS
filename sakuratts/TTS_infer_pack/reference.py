"""Transparent reference conditioning for the upstream audio-path API."""

from collections import OrderedDict
from dataclasses import replace
import hashlib
import json
import logging
from pathlib import Path

from ..model import SV_VARIANTS, acoustic_family, acoustic_variant
from ..module.reference_condition import PreparedReference, sha256_file
from ..text.profiles import language_profile

logger = logging.getLogger("sakuratts.TTS_infer_pack.reference")


def punctuate_transcript(text, language):
    from .text_segmentation_method import splits
    prompt = text.strip("\n")
    return prompt if prompt[-1] in splits else prompt + language_profile(language).terminal


class ReferenceCache:
    def __init__(self, engine, settings):
        self.engine = engine
        self.settings = settings
        self.audio_cache = OrderedDict()
        self.text_cache = None
        from ..prepare.reference_process import ReferencePreparer
        self.preparer = ReferencePreparer()
        self.cache_status = None
        self.resource_identity = None
        runtime = engine._runtime
        self.identity = {kind + "_checkpoint_sha256": runtime.manifests[kind]["source"]["checkpoint_sha256"]
                         for kind in ("gpt", "sovits")}
        self.identity["official_commit"] = runtime.manifests["gpt"]["source"]["official_commit"]
        acoustic = runtime.manifests["sovits"]
        self.variant = acoustic_variant(acoustic)
        self.cfm = acoustic_family(acoustic) == "cfm"
        if self.cfm:
            if "base_checkpoint_sha256" in acoustic["source"]:
                self.identity["base_checkpoint_sha256"] = acoustic["source"]["base_checkpoint_sha256"]
            package_id = sha256_file(runtime.packages["sovits"] / "manifest.json")
            directory = Path(settings.get("cache_dir", ".cache/sakuratts")) / "reference-features"
            runtime.joint_reference_cache.configure_disk(directory, runtime.name, package_id)
        self.paths = [] if settings.get("cnhubert") else [engine.model.path.parent / path
                      for path in engine.model.runtime_config.get("references", {}).values()]

    def _resource_identity(self, portable_root):
        if self.resource_identity is not None:
            return self.resource_identity
        resources = {"frontend": sha256_file(self.engine._runtime.packages["frontend"] / "manifest.json")}
        bundled_preparation = (portable_root is not None
                               and self.settings.get("official_source") and self.settings.get("python"))
        if bundled_preparation:
            manifest = portable_root / "runtime/preparation/preparation-manifest.json"
            if self.variant == "v2" or self.cfm:
                # Use the bundle's recorded hashes without reading HuBERT weights.
                # Only the reference encoder and HuBERT contribute audio features.
                files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
                prefixes = ("official/GPT_SoVITS/module/", "official/GPT_SoVITS/feature_extractor/",
                            "official/GPT_SoVITS/pretrained_models/chinese-hubert-base/")
                resources.update((name, row["sha256"]) for name, row in files.items() if name.startswith(prefixes))
            else:
                resources["preparation"] = sha256_file(manifest)
        directories = []
        if self.settings.get("official_source") and not bundled_preparation:
            source = Path(self.settings["official_source"]) / "GPT_SoVITS"
            directories = [("hubert", Path(self.settings.get("cnhubert", source / "pretrained_models/chinese-hubert-base")))]
            if self.variant in SV_VARIANTS:
                directories.append(("speaker", source / "eres2net"))
                speaker = source / "pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt"
                if speaker.is_file():
                    resources[str(speaker.relative_to(source))] = sha256_file(speaker)
        elif self.settings.get("cnhubert"):
            directories = [("hubert", Path(self.settings["cnhubert"]))]
        for prefix, directory in directories:
            for resource in sorted(directory.rglob("*")):
                if resource.is_file() and "__pycache__" not in resource.parts:
                    resources[prefix + "/" + str(resource.relative_to(directory))] = sha256_file(resource)
        script = Path(__file__).resolve().parents[1] / "prepare/prepare_resources.py"
        self.resource_identity = {"resources": resources, "preparer": sha256_file(script)}
        return self.resource_identity

    def _audio(self, audio_path):
        audio_path = Path(audio_path).resolve(strict=True)
        audio_hash = sha256_file(audio_path)
        if audio_hash in self.audio_cache:
            self.cache_status = 'memory'
            self.audio_cache.move_to_end(audio_hash)
            logger.debug("参考音频条件 | 命中内存缓存 | SHA256=%s", audio_hash)
            return self.audio_cache[audio_hash]
        expected = dict(self.identity, audio_sha256=audio_hash)
        base = None
        # Existing prepared packages are optional cache entries, never defaults.
        for path in self.paths:
            try:
                manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
                if not all(manifest["identity"].get(k) == v for k, v in expected.items()):
                    continue
                base = PreparedReference.load(path)
            except FileNotFoundError as error:
                logger.debug("跳过缺失的预制参考 | %s", error)
                continue
            self.cache_status = 'package'
            logger.debug("参考音频条件 | 复用部署包缓存 | %s", path)
            break
        if base is None:
            from ..prepare.converter import prepare_reference
            from ..runtime.portable import bundle_root
            portable_root = bundle_root()
            key = hashlib.sha256(json.dumps({**expected, **self._resource_identity(portable_root)},
                sort_keys=True).encode("utf-8")).hexdigest()
            path = Path(self.settings.get("cache_dir", ".cache/sakuratts")) / "references" / key
            if path.exists():
                self.cache_status = 'disk'
                logger.debug("参考音频条件 | 命中磁盘缓存 | %s", path)
            else:
                self.cache_status = 'miss'
                required = ("gpt_checkpoint", "sovits_checkpoint", "official_source", "python")
                missing = [name for name in required if not self.settings.get(name)]
                if missing:
                    if portable_root is not None and any(name in missing for name in ("official_source", "python")):
                        raise ValueError("This bundle cannot prepare new reference audio without its preparation component. "
                                         "Use the complete bundle, or install the matching component in runtime/preparation.")
                    raise ValueError("Raw reference preparation is not configured: " + ", ".join(missing)
                                     + ". Set these preparation paths in the sakuratts section of --tts-config.")
                logger.info("正在提取参考音频特征  %s", audio_path.name)
                logger.debug("Preparing reference audio: %s", audio_path)
                prepare_reference(gpt=self.settings["gpt_checkpoint"], sovits=self.settings["sovits_checkpoint"],
                    audio=audio_path, text=None if self.cfm else "参考音声。",
                    frontend=self.engine._runtime.packages["frontend"],
                    official_source=self.settings["official_source"], python=self.settings["python"], output=path,
                    cnhubert=self.settings.get("cnhubert"), runner=self.preparer.run,
                    v5_base=self.settings.get("v5_base"))
            base = PreparedReference.load(path)
        self.audio_cache[audio_hash] = base
        if len(self.audio_cache) > 8:
            self.audio_cache.popitem(last=False)
        return base

    def prepare_audio(self, path):
        self._audio(path)

    def close(self):
        self.preparer.close()

    def resolve(self, path, text, language):
        if not text or not text.strip():
            raise NotImplementedError("Inference without prompt_text is not implemented by the native backend")
        base = self._audio(path)
        import numpy as np
        prompt = punctuate_transcript(text, language)
        # This cache belongs to one engine and its loaded frontend.
        text_key = (prompt, language)
        if self.text_cache is None or self.text_cache[0] != text_key:
            target = self.engine._runtime.frontend.segment(prompt, language)
            phones = np.asarray(target["phones"], dtype=np.int64)
            bert = np.asarray(target["bert_features"], dtype=np.float32)
            phones.setflags(write=False)
            bert.setflags(write=False)
            self.text_cache = (text_key, target["norm_text"], phones, bert)
        _, normalized, phones, bert = self.text_cache
        # Acoustic/semantic audio features are independent of the transcript.
        # Keep each request's transcript identity separate from cached features.
        manifest = dict(base.manifest, identity=dict(base.manifest["identity"],
            reference_text=text, reference_language=language),
            reference={"prompt_text": prompt, "normalized_text": normalized})
        manifest.pop("arrays", None)
        return replace(base, manifest=manifest, reference_phones=phones, reference_bert=bert)
