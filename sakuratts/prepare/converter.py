"""Build a model directory without importing training tools in the runtime."""

import json
import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile

from ..model import FORMAT, Model
from ..runtime.logging import run_conversion

logger = logging.getLogger("sakuratts.prepare.converter")


def acoustic_converter(backend):
    return "convert_sovits_mlx.py" if backend == "mlx" else "export_sovits_onnx.py"


def model_workers(frontend_manifest, preparation_python, workers):
    if not workers and frontend_manifest.get("japanese_g2p", {}).get("implementation") == "pyopenjtalk-classic":
        return {"acoustic_python": os.path.abspath(preparation_python)}
    return workers


def v5_precision(backend, options):
    if backend == "directml" or backend == "cuda" and (options or {}).get("allow_experimental_acoustic_fp16"):
        return "fp16"
    return "fp32"


def acoustic_arguments(backend, experimental, v5_base, v5_vocoder):
    args = [] if backend == "mlx" else ["--v5-precision", v5_precision(backend, experimental)]
    for flag, path in (("--v5-base", v5_base), ("--v5-vocoder", v5_vocoder)):
        if path:
            args += [flag, str(Path(path).resolve())]
    return args


def _preparation_identity(backend, experimental=None, *, kind=None, v5=None):
    """Cache the selected artifacts, independently of execution tuning."""
    from ..profiles import resolve_profile
    from ..module.reference_condition import sha256_file
    _, options = resolve_profile(backend, None, experimental)
    identity = {"backend": backend}
    scripts = ["sovits_checkpoint.py", "v5_resources.py"] if kind != "gpt" else []
    if v5:
        identity.update(family="cfm", variant=v5[0], sample_rate=48000, precision=v5_precision(backend, options),
                        reference_format="sakuratts-cfm-reference-v1", roles=["decode_encp", "estimator", "vocoder"])
        scripts.append("export_v5_mlx.py" if backend == "mlx" else "export_v5_onnx.py")
        if v5_precision(backend, options) == "fp16":
            scripts.append("conv_transpose_polyphase.py")
    if kind != "sovits" and backend in ("cpu", "directml"):
        scripts += ["prepare_backend.py", "export_gpt_onnx.py"]
    if kind != "sovits" and backend == "directml":
        identity["capacity"] = options["capacity"]
        scripts += ["export_gpt_directml.py"]
    if not v5 and kind != "gpt" and backend == "directml":
        scripts += ["export_sovits_fp16.py", "conv_transpose_polyphase.py"]
    if not v5 and kind != "gpt" and backend in ("cpu", "cuda") and (experimental or {}).get("acoustic_chunk_frames") is not None:
        identity["acoustic"] = "fp32-chunked" if backend == "cpu" else "fp16-chunked"
        scripts += ["export_sovits_chunks.py", "export_sovits_fp16.py",
                    "conv_transpose_polyphase.py", "split_sovits_vocoder.py", "vocoder_receptive_field.py"]
    root = Path(__file__).parent
    identity["scripts"] = {name: sha256_file(root / name) for name in scripts}
    return identity


def _prepare_backend(kind, package, *, backend, python, experimental=None):
    """Finish target resources inside the caller's unpublished staging directory."""
    manifest = package / "manifest.json"
    if kind == "sovits" and manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")).get("family") == "cfm":
        return package
    if backend in ("cpu", "cuda") and kind == "sovits" and (experimental or {}).get("acoustic_chunk_frames") is not None:
        precision = "fp32" if backend == "cpu" else "fp16"
        logger.info("准备 %s %s 分块声学资源", backend, precision)
        candidate = package.with_name(package.name + "-" + precision + "-chunked")
        run_conversion([str(python), "-B", str(Path(__file__).with_name("export_sovits_chunks.py")),
                        "--source", str(package), "--output", str(candidate), "--precision", precision],
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1"))
        return candidate
    if backend not in ("cpu", "directml"):
        return package
    from ..profiles import resolve_profile
    _, options = resolve_profile(backend, None, experimental)
    tools = Path(__file__).parent
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    if kind == "gpt":
        logger.info("准备 %s GPT 执行资源", backend)
        command = [str(python), "-B", str(tools / "prepare_backend.py"),
                   "--gpt", str(package), "--backend", backend]
        if backend == "directml":
            command += ["--capacity", str(options["capacity"])]
        run_conversion(command, env=env)
    elif backend == "directml":
        logger.info("转换 AMD FP16 声学资源")
        candidate = package.with_name(package.name + "-fp16")
        run_conversion([str(python), "-B", str(tools / "export_sovits_fp16.py"),
                        "--source", str(package), "--output", str(candidate)], env=env)
        return candidate
    return package


def _write_manifest(output, config, *, name):
    manifest = {"format": FORMAT, "name": name, "languages": config.get("languages", ["ja"]),
        "backend": config.get("backend", {"preferred": "cuda"}), "gpt": "gpt", "acoustic": "acoustic",
        "frontend": "frontend", "references": config.get("references", {})}
    if manifest["references"]:
        manifest["default_reference"] = config.get("default_reference", next(iter(manifest["references"])))
    for key in ("acoustic_python", "frontend_python", "main_dictionary"):
        if key in config:
            manifest[key] = config[key]
    (output / "model.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _destination(output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Choose a new model directory: " + str(output))
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def package_model(config, output, *, name=None):
    """Copy prepared resources and preserve shared interpreter/dictionary paths."""
    model = Model.load(config)
    config = model.runtime_config
    root = model.path.parent
    output = Path(output).resolve()
    sources = [(root / config[key]).resolve(strict=True) for key in ("gpt", "sovits", "frontend")]
    sources += [(root / path).resolve(strict=True) for path in config.get("references", {}).values()]
    if any(source == output or source in output.parents for source in sources):
        raise ValueError("Output must be outside the input resource directories")
    if model.backend == "mlx":
        from ..diagnostics.mlx import check_packages
    else:
        from ..diagnostics.resources import check_prepared_packages as check_packages
    output = _destination(output)
    with tempfile.TemporaryDirectory(prefix=".sakuratts-", dir=output.parent) as temporary:
        staged = Path(temporary) / "model"
        staged.mkdir()
        for key, target in (("gpt", "gpt"), ("sovits", "acoustic"), ("frontend", "frontend")):
            shutil.copytree(root / config[key], staged / target)
        refs = {}
        for index, (reference, path) in enumerate(config.get("references", {}).items()):
            target = f"references/{index:03d}"
            shutil.copytree(root / path, staged / target)
            refs[reference] = target
        config = dict(config, references=refs)
        for key in ("acoustic_python", "frontend_python", "main_dictionary"):
            if key in config:
                path = root / config[key]
                path.stat()
                config[key] = str(path.resolve()) if key == "main_dictionary" else os.path.abspath(path)
        _write_manifest(staged, config, name=name or model.name)
        check_packages(staged)
        staged.rename(output)
    return Model.load(output)


def _prepare_transcript(frontend_path, frontend_python, text, language, output):
    """Encode the transcript in the inference environment; audio encoding uses its own interpreter."""
    import numpy as np
    from ..TTS_infer_pack.frontend import load_frontend
    from ..TTS_infer_pack.reference import punctuate_transcript
    manifest = json.loads((frontend_path / "manifest.json").read_text(encoding="utf-8"))
    frontend = load_frontend(frontend_path / "manifest.json",
                             {"frontend_python": str(frontend_python)}, frontend_path, manifest)
    try:
        prompt = punctuate_transcript(text, language)
        segment = frontend.text.segment(prompt, language)
        np.savez(output, prompt=prompt, normalized=segment["norm_text"], phones=segment["phones"],
                 bert=segment["bert_features"])
    finally:
        frontend.close()


def convert(*, gpt, sovits, official_source, output, reference=None, reference_text=None, reference_language="ja",
            name=None, python=None, acoustic_python=None, frontend_python=None, language_model=None,
            backend="cuda", experimental=None, v5_base=None, v5_vocoder=None):
    """Convert supported checkpoints; reference audio is optional."""
    from ..backends import require_backend
    backend = require_backend(backend)
    if bool(reference) != bool(reference_text and reference_text.strip()):
        raise ValueError("Supply both reference and reference_text, or neither")
    if reference is None and reference_language != "ja":
        raise ValueError("A reference recording and transcript are required with reference_language")
    paths = {key: Path(value).resolve(strict=True) for key, value in
             (("gpt", gpt), ("sovits", sovits), ("source", official_source))}
    output = Path(output).resolve()
    if output == paths["source"] or paths["source"] in output.parents:
        raise ValueError("Output must be outside the official source")
    output = _destination(output)
    interpreter = os.path.abspath(python or sys.executable)
    os.stat(interpreter)
    workers = {name: os.path.abspath(path) for name, path in (
        ("acoustic_python", acoustic_python), ("frontend_python", frontend_python)) if path}
    for path in workers.values():
        os.stat(path)
    tools = Path(__file__).parent
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    with tempfile.TemporaryDirectory(prefix=".sakuratts-convert-", dir=output.parent) as temporary:
        temporary = Path(temporary)
        refs = [] if reference is None else [{"audio": str(Path(reference).resolve(strict=True)),
            "text": reference_text, "language": reference_language, "tone": "reference"}]
        prepared = temporary / "prepared"
        command = [interpreter, "-B", str(tools / "prepare_resources.py"),
                   "--official-source", str(paths["source"]), "--output", str(prepared), "--python", interpreter]
        if v5_base:
            command += ["--v5-base", str(Path(v5_base).resolve())]
        if language_model:
            command += ["--language-model", str(Path(language_model).resolve(strict=True))]
        logger.info("准备文本处理与参考资源")
        if not refs or reference_language != "ja":
            run_conversion([*command, "--frontend-only"], env=env)
        if reference_language != "ja":
            features = temporary / "transcript.npz"
            _prepare_transcript(prepared / "frontend", os.path.abspath(frontend_python or acoustic_python or interpreter),
                                reference_text, reference_language, features)
            refs[0]["text_features"] = str(features)
        if refs:
            inputs = temporary / "inputs.json"
            inputs.write_text(json.dumps({"gpt": str(paths["gpt"]), "sovits": str(paths["sovits"]),
                                         "references": refs}, ensure_ascii=False), encoding="utf-8")
            run_conversion([*command, "--inputs", str(inputs)], env=env)
        for script, checkpoint, target in (("convert_gpt.py", paths["gpt"], "gpt"),
                                           (acoustic_converter(backend), paths["sovits"], "sovits")):
            logger.info("转换 %s 权重，首次准备需要一些时间", "GPT" if target == "gpt" else "SoVITS")
            args = acoustic_arguments(backend, experimental, v5_base, v5_vocoder) if target == "sovits" else []
            run_conversion([interpreter, "-B", str(tools / script), "--checkpoint", str(checkpoint),
                "--official-source", str(paths["source"]), "--output", str(prepared / target), *args], env=env)
        _prepare_backend("gpt", prepared / "gpt", backend=backend, python=interpreter, experimental=experimental)
        acoustic = _prepare_backend("sovits", prepared / "sovits", backend=backend,
                                    python=interpreter, experimental=experimental)
        frontend_manifest = json.loads((prepared / "frontend/manifest.json").read_text(encoding="utf-8"))
        config = {"format": "sakuratts-windows-config-v1", "gpt": "gpt", "sovits": "sovits",
                  "frontend": "frontend", "references": {"reference": "references/000"} if refs else {},
                  "backend": {"preferred": backend}, "languages": ["ja", "en", "zh"] if "chinese_g2p" in frontend_manifest else ["ja", "en"]}
        config.update(model_workers(frontend_manifest, interpreter, workers))
        staged = temporary / "model"
        staged.mkdir()
        for source, target in ((prepared / "gpt", "gpt"), (acoustic, "acoustic"), (prepared / "frontend", "frontend")):
            source.rename(staged / target)
        if refs:
            (staged / "references").mkdir()
            (prepared / "references/reference").rename(staged / "references/000")
        _write_manifest(staged, config, name=name or output.name)
        from ..diagnostics.resources import check_prepared_packages, check_runtime_packages
        if backend == "mlx":
            from ..diagnostics.mlx import check_packages
            check_packages(staged)
        elif backend in ("cpu", "directml") or (experimental or {}).get("acoustic_chunk_frames") is not None:
            check_runtime_packages(staged, experimental=experimental)
        else:
            check_prepared_packages(staged)
        staged.rename(output)
        model = Model.load(output)
        logger.info("模型准备完成，后续启动将复用缓存")
        return model


def prepare_reference(*, gpt, sovits, audio, text, frontend, official_source, python, output,
                      cnhubert=None, v5_base=None, runner=None):
    """Encode raw reference audio in the separate preparation interpreter."""
    output = _destination(output)
    frontend = Path(frontend).resolve(strict=True)
    source = Path(official_source).resolve(strict=True)
    if output == source or source in output.parents:
        raise ValueError("Reference cache must be outside the official source")
    with tempfile.TemporaryDirectory(prefix=".sakuratts-reference-", dir=output.parent) as temporary:
        root = Path(temporary)
        inputs = root / "inputs.json"
        inputs.write_text(json.dumps({"gpt": str(Path(gpt).resolve(strict=True)),
            "sovits": str(Path(sovits).resolve(strict=True)), "references": [{
                "audio": str(Path(audio).resolve(strict=True)), "text": text, "audio_only": text is None,
                "language": "ja", "tone": "reference"}]}, ensure_ascii=False), encoding="utf-8")
        script = Path(__file__).parent / "prepare_resources.py"
        command = [str(python), "-B", str(script), "--official-source", str(source),
            "--inputs", str(inputs), "--output", str(root / "prepared"), "--frontend", str(frontend),
            "--language-model", str(frontend / "lid.176.bin"), "--python", str(python)]
        command += ["--cache-dir", str(output.parent / ".preparation-cache")]
        if cnhubert:
            command += ["--cnhubert", str(Path(cnhubert).resolve(strict=True))]
        if v5_base:
            command += ["--v5-base", str(Path(v5_base).resolve(strict=True))]
        (runner or run_conversion)(command, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1"))
        (root / "prepared/references/reference").rename(output)
    return output


def convert_checkpoint(kind, checkpoint, output, *, official_source, python, backend="cuda", experimental=None,
                       v5_base=None, v5_vocoder=None):
    """Publish one converted checkpoint only after its converter succeeds."""
    scripts = {"gpt": "convert_gpt.py", "sovits": acoustic_converter(backend)}
    script = Path(__file__).parent / scripts[kind]
    output = _destination(output)
    source = Path(official_source).resolve(strict=True)
    if output == source or source in output.parents:
        raise ValueError("Conversion cache must be outside the official source")
    with tempfile.TemporaryDirectory(prefix=".sakuratts-weight-", dir=output.parent) as temporary:
        staged = Path(temporary) / "model"
        args = acoustic_arguments(backend, experimental, v5_base, v5_vocoder) if kind == "sovits" else []
        run_conversion([str(python), "-B", str(script), "--checkpoint", str(Path(checkpoint).resolve(strict=True)),
            "--official-source", str(source), "--output", str(staged), *args],
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1"))
        prepared = _prepare_backend(kind, staged, backend=backend, python=python, experimental=experimental)
        prepared.rename(output)
    return output
