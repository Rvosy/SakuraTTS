"""Model directory metadata, independent of optional inference libraries."""

from dataclasses import dataclass
import json
from pathlib import Path


FORMAT = "sakuratts-model-v1"
LEGACY_FORMAT = "sakuratts-windows-config-v1"
SV_VARIANTS = ("v2Pro", "v2ProPlus")
VITS_VARIANTS = ("v2", *SV_VARIANTS)
V5_VARIANTS = ("v5turbo", "v5dev")
CFM_ONNX = "sakuratts-cfm-onnx-v1"
CFM_MLX = "sakuratts-cfm-mlx-v1"


def acoustic_family(manifest):
    if manifest.get("family") == "cfm" or manifest.get("format") in (CFM_ONNX, CFM_MLX):
        return "cfm"
    return "vits"


def acoustic_variant(manifest):
    return manifest.get("variant") or manifest.get("config", {}).get("model", {}).get("version")


def validate_cfm_manifest(manifest, expected_format):
    if (manifest.get("format") != expected_format or manifest.get("family", "cfm") != "cfm"
            or acoustic_variant(manifest) not in V5_VARIANTS):
        raise ValueError(f"Expected a V5 Turbo or Dev {expected_format} acoustic package")


def cfm_parameters(variant, sample_steps=None, cfg_rate=None):
    """Resolve omitted request parameters against the active acoustic weights."""
    import math
    steps = (4 if variant == "v5turbo" else 32) if sample_steps is None else sample_steps
    cfg = (1.30 if variant == "v5dev" else 0.) if cfg_rate is None else cfg_rate
    if type(steps) is not int or steps < 1:
        raise ValueError("sample_steps must be a positive integer")
    if isinstance(cfg, bool) or not math.isfinite(cfg) or cfg < 0:
        raise ValueError("cfg_rate must be finite and nonnegative")
    return {"sample_steps": steps, "cfg_rate": cfg}


@dataclass(frozen=True)
class Model:
    path: Path
    manifest: dict

    @classmethod
    def load(cls, path):
        path = Path(path).resolve(strict=True)
        if path.is_dir():
            path = path / "model.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest.get("format") not in (FORMAT, LEGACY_FORMAT):
            raise ValueError("Expected a sakuratts-model-v1 or sakuratts-windows-config-v1 JSON object")
        model = cls(path, manifest)
        config = model.runtime_config
        for name in ("gpt", "sovits", "frontend"):
            if not isinstance(config.get(name), str) or not config[name].strip():
                raise ValueError(f"Model requires a nonempty {name!r} package path")
        refs = config.get("references", {})
        if not isinstance(refs, dict) or any(
            not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip()
            for k, v in refs.items()
        ):
            raise ValueError("Model requires named, nonempty reference package paths")
        if "default_reference" in config and config["default_reference"] not in refs:
            raise ValueError("default_reference must name a configured reference")
        for name in ("acoustic_python", "frontend_python", "main_dictionary"):
            if name in config and (not isinstance(config[name], str) or not config[name].strip()):
                raise ValueError(f"{name} must be a nonempty path")
        if manifest["format"] == FORMAT:
            if not isinstance(manifest.get("name"), str) or not manifest["name"].strip():
                raise ValueError("Model name must be nonempty")
            languages = manifest.get("languages")
            if (not isinstance(languages, list) or not languages
                    or any(not isinstance(language, str) or not language.strip() for language in languages)):
                raise ValueError("Model languages must be a nonempty list of language names")
            backend = manifest.get("backend", {"preferred": "cuda"})
            if (not isinstance(backend, dict) or not isinstance(backend.get("preferred"), str)
                    or not backend["preferred"].strip()):
                raise ValueError("Model backend.preferred must be a nonempty backend name")
        return model

    @property
    def runtime_config(self):
        config = dict(self.manifest)
        if config.get("format") == FORMAT:
            config["format"] = LEGACY_FORMAT
            config["sovits"] = config.pop("acoustic", None)
        return config

    @property
    def backend(self):
        return self.manifest.get("backend", {}).get("preferred", "cuda")

    @property
    def languages(self):
        return tuple(self.manifest.get("languages", ["ja"]))

    @property
    def name(self):
        return self.manifest.get("name", self.path.parent.name)

    @property
    def references(self):
        return tuple(self.manifest.get("references", {}))

    @property
    def default_reference(self):
        return self.manifest.get("default_reference", next(iter(self.references), None))

    def info(self):
        return {"name": self.name, "backend": self.backend, "languages": list(self.languages),
                "references": list(self.references), "default_reference": self.default_reference}
