"""Installation-owned paths for an explicitly launched portable runtime."""

import json
import os
from pathlib import Path, PurePosixPath


def read_bundle():
    value = os.environ.get("SAKURATTS_BUNDLE_ROOT")
    if not value:
        return None, {}
    root = Path(value).resolve(strict=True)
    marker = json.loads((root / "runtime/portable.json").read_text(encoding="utf-8"))
    if marker.get("format") != "sakuratts-portable-v1":
        raise ValueError("Unsupported portable runtime marker")
    return root, marker


def bundle_root():
    return read_bundle()[0]


def model_config(config):
    root, marker = read_bundle()
    if root is None:
        return config
    config = dict(config)
    for name in ("acoustic_python", "frontend_python"):
        config.pop(name, None)
    for role, path in worker_paths(root, marker).items():
        config[role + "_python"] = str(path)
    config.pop("main_dictionary", None)
    return config


def worker_paths(root, marker, *, required=True):
    workers = marker.get("workers", {"acoustic": "runtime/acoustic/python.exe",
                                     "frontend": "runtime/acoustic/python.exe"})
    result = {}
    for role, name in workers.items():
        path = Path(os.path.abspath(root / name))
        if root not in path.resolve(strict=required).parents:
            raise ValueError("Worker paths must stay inside the portable bundle")
        result[role] = path
    return result


def preparation_settings(settings):
    root, bundle = read_bundle()
    if root is None:
        return settings
    settings = dict(settings)
    # Installation paths cannot silently fall back to the machine that exported a model.
    for name in ("official_source", "python", "acoustic_python", "frontend_python", "language_model"):
        settings.pop(name, None)
    settings["cache_dir"] = str(Path(os.environ.get("SAKURATTS_CACHE_DIR", root / "cache")).resolve())
    for role, path in worker_paths(root, bundle, required=False).items():
        settings[role + "_python"] = str(path)
    preparation = root / "runtime/preparation"
    marker = preparation / "preparation.json"
    if marker.is_file():
        config = json.loads(marker.read_text(encoding="utf-8"))
        if config.get("format") != "sakuratts-preparation-v1":
            raise ValueError("Unsupported portable preparation marker")
        names = ["python", "official_source", "language_model"]
        if config.get("v5_vocoder") and not settings.get("v5_vocoder"):
            names.append("v5_vocoder")
        for name in names:
            relative = PurePosixPath(config[name])
            if (relative.is_absolute() or ".." in relative.parts
                    or ":" in str(relative) or "\\" in str(relative)):
                raise ValueError("Preparation paths must stay inside runtime/preparation")
            path = preparation / relative
            resolved = path.resolve(strict=name != "v5_vocoder")
            if preparation.resolve() not in resolved.parents:
                raise ValueError("Preparation path escaped runtime/preparation")
            if name == "v5_vocoder" and not resolved.is_file():
                continue
            settings[name] = os.path.abspath(path) if name == "python" else str(resolved)
    elif bundle.get("has_preparation"):
        raise FileNotFoundError("The bundled preparation component is incomplete: " + str(marker))
    return settings
