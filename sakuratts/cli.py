"""Command-line arguments and dispatch for the public product operations."""

import argparse
from importlib import metadata
import json
import math
from pathlib import Path
import subprocess
import sys

from .diagnostics.environment import doctor
from .text.profiles import DEFAULT_LANGUAGE, SUPPORTED_LANGUAGE_MODES


def positive_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("Seconds must be finite and greater than zero")
    return seconds


def command_parser():
    parser = argparse.ArgumentParser(description="SakuraTTS: convert models, synthesize speech, and run a local service")
    try:
        version = metadata.version("sakuratts")
    except metadata.PackageNotFoundError:
        version = "uninstalled source"
    parser.add_argument("--version", action="version", version="%(prog)s " + version)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("capabilities", help="List implemented backends and language modes without loading them")
    check = subparsers.add_parser("doctor", help="Check imports and optional CUDA development execution")
    check.add_argument("model", nargs="?", help="Model directory or legacy runtime configuration")
    check.add_argument("--japanese", action="store_true", help="Check Japanese frontend libraries")
    check.add_argument("--cuda", action="store_true", help="Run a small PyTorch CUDA development check")
    check.add_argument("--nvidia", action="store_true", help="Check Windows runtime dependencies without GPU execution")
    check.add_argument("--backend", choices=("cpu", "directml", "cuda", "mlx"),
                       help="Check this backend; otherwise use the model preference or legacy CUDA default")
    check.add_argument("--config", help="Check model package hashes, identities and selected interpreter imports")
    check.add_argument("--profile", help="Validate this profile's GPT resources and acoustic acceptance; no inference")
    speech = subparsers.add_parser("synthesize", help="Legacy preview command with experimental backend controls")
    speech.add_argument("--config", required=True)
    speech.add_argument("--text", required=True)
    speech.add_argument("--output", required=True)
    speech.add_argument("--reference")
    speech.add_argument("--seed", type=int, default=1234)
    speech.add_argument("--language", choices=SUPPORTED_LANGUAGE_MODES, default=DEFAULT_LANGUAGE)
    speech.add_argument("--text-split-method", choices=("cut0","cut2"), default="cut0")
    speech.add_argument("--top-k", type=int, default=15)
    speech.add_argument("--temperature", type=float, default=1.)
    speech.add_argument("--repetition-penalty", type=float, default=1.35)
    speech.add_argument("--early-stop-num", type=int, default=2700)
    speech.add_argument("--capacity", type=int, default=2048)
    speech.add_argument("--gpt-precision", choices=("fp32", "fp16"), default="fp32",
                        help="GPT execution precision; fp16 is experimental")
    speech.add_argument("--allow-experimental-acoustic-fp16", action="store_true",
                        help="Allow a separately converted and screened FP16 acoustic package")
    speech.add_argument("--acoustic-arena-shrink", action=argparse.BooleanOptionalAction, default=True,
                        help="Release unused CUDA acoustic arena regions after each decode (default: enabled)")
    speech.add_argument("--acoustic-chunk-frames", type=int,
                        help="Explicit experimental split-package chunk length; 0 runs its full vocoder control")
    speech.add_argument("--gpt-attention", choices=("baseline", "split-kv"), default="baseline",
                        help="GPT decode attention; split-kv is an explicit experimental candidate")
    speech.add_argument("--gpt-attention-chunk-size", type=int, choices=(256, 512), default=256,
                        help="KV tokens per chunk when using split-kv attention")
    speech.add_argument("--model-policy", choices=("resident","release-state","staged"), default="resident")
    speech.add_argument("--no-cuda-graph", action="store_true")
    for command, help_text in (("tts", "Generate a WAV from a model directory"),
                               ("serve", "Start the local HTTP API"),
                               ("benchmark", "Measure complete requests with explicit experimental options")):
        entry = subparsers.add_parser(command, help=help_text)
        entry.add_argument("model", nargs="?" if command == "serve" else None,
                           help="Model directory, model.json, or legacy runtime.json")
        entry.add_argument("--experimental", type=Path, help="Explicit JSON runtime options layered over the selected profile")
        entry.add_argument("--backend", help="Explicit backend override; defaults to model/config selection")
        entry.add_argument("--profile", help="Execution preset; run capabilities for the supported names per backend")
        if command == "serve":
            entry.add_argument("--runtime-mode", choices=("direct", "managed"), default="direct",
                               help="direct loads at startup (default); managed sleeps until wake or synthesis")
            entry.add_argument("--idle-sleep-seconds", type=positive_seconds, default=60.,
                               help="Managed mode: sleep after this many idle seconds (default: 60)")
            entry.add_argument("--wake-timeout-seconds", type=positive_seconds, default=120.,
                               help="Managed mode: maximum model loading time in seconds (default: 120)")
            entry.add_argument("--operation-timeout-seconds", type=positive_seconds, default=300.,
                               help="Managed mode: maximum worker operation time in seconds (default: 300)")
            entry.add_argument("--log-level", choices=("debug", "info", "warning", "error"), default="info",
                               help="Terminal detail; the log file always keeps full diagnostics")
            entry.add_argument("--log-file", type=Path, default=Path("logs/sakuratts.log"),
                               help="UTF-8 diagnostic log with size-based rotation")
            entry.add_argument("-a", "--host", "--bind_addr", default="127.0.0.1")
            entry.add_argument("-p", "--port", type=int, default=9880)
            entry.add_argument("-c", "--tts-config", "--tts_config", type=Path,
                               help="GPT-SoVITS YAML with optional sakuratts deployment settings")
        else:
            entry.add_argument("--text", required=True)
            entry.add_argument("--language", choices=SUPPORTED_LANGUAGE_MODES, default=DEFAULT_LANGUAGE)
            entry.add_argument("--reference")
            entry.add_argument("--seed", type=int, default=1234)
            entry.add_argument("--output", type=Path, required=True)
        if command == "benchmark":
            entry.add_argument("--repeats", type=int, default=3)
        if command == "tts":
            entry.add_argument("--sample-steps", type=int, help="V5 Euler steps (defaults to the model variant)")
            entry.add_argument("--cfg-rate", type=float, help="V5 guidance strength")
            from .TTS_infer_pack.text_segmentation_method import get_method_names
            entry.add_argument("--split-method", choices=get_method_names(),
                               default="cut0", help="Text splitting method; cut5 splits at punctuation")
    conversion = subparsers.add_parser("convert", help="Convert GPT and acoustic checkpoints or package prepared resources")
    conversion.add_argument("--config", type=Path, help="Package an existing prepared runtime.json")
    for name in ("gpt", "sovits", "reference", "official-source", "python", "acoustic-python", "frontend-python",
                 "language-model", "v5-base", "v5-vocoder"):
        conversion.add_argument("--" + name, type=Path)
    from .backends import SUPPORTED_BACKENDS
    conversion.add_argument("--backend", choices=SUPPORTED_BACKENDS,
                            help="Prepare execution resources for this backend; defaults to cuda")
    conversion.add_argument("--experimental", type=Path,
                            help="JSON runtime options; DirectML preparation uses capacity and device_id")
    conversion.add_argument("--profile", help="Prepare weights for this backend preset")
    conversion.add_argument("--reference-text")
    conversion.add_argument("--reference-language", choices=SUPPORTED_LANGUAGE_MODES,
                            help="Language of the reference transcript (default: ja)")
    conversion.add_argument("--name")
    conversion.add_argument("--output", type=Path, required=True)
    return parser


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = command_parser()
    args = parser.parse_args(argv)
    if args.command == "capabilities":
        from .backends import available_backends
        from .profiles import available_profiles
        from .runtime.portable import read_bundle
        from .text.profiles import LANGUAGE_PROFILES
        root, marker = read_bundle()
        # The first portable release shipped Japanese and had no release metadata.
        languages = list(LANGUAGE_PROFILES)
        if root is not None:
            languages = marker["release"]["languages"] if "release" in marker else ["ja"]
        modes = [mode for language in languages for mode in LANGUAGE_PROFILES[language].modes]
        print(json.dumps({"backends": available_backends(), "languages": languages,
            "profiles": available_profiles(),
            "experimental_backends": {"mlx": "Apple silicon, native FP32 V2/V2Pro/V2ProPlus and V5 Turbo/Dev"},
            "language_modes": [*modes, "auto"],
            "scope": "Implemented components; driver availability and model compatibility are checked when loading."}))
        return 0
    if args.command in ("tts", "serve", "convert", "benchmark"):
        try:
            return run_product_command(args)
        except (ValueError, TypeError, KeyError, OSError, RuntimeError, ImportError, subprocess.CalledProcessError) as exc:
            parser.exit(1, f"SakuraTTS: {exc}\n")
    if args.command == "synthesize":
        try:
            from sakuratts.diagnostics.resources import read_cuda_config
            read_cuda_config(args.config)
            from sakuratts.backends.cuda.engine import run_cli
            return run_cli(args)
        except KeyError as exc:
            parser.exit(1, f"SakuraTTS: incomplete model configuration or manifest: missing field {exc.args[0]!r}\n")
        except (ValueError, TypeError, OSError, RuntimeError, ImportError) as exc:
            parser.exit(1, f"SakuraTTS: {exc}\n")
    if args.model and args.config:
        parser.error("Use either a model argument or --config")
    try:
        report = doctor(japanese=args.japanese, cuda=args.cuda, nvidia=args.nvidia,
                        config=args.model or args.config, backend=args.backend, profile=args.profile)
    except (ValueError, TypeError, NotImplementedError) as exc:
        parser.exit(1, f"SakuraTTS: {exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["checks_passed"] else 1


def run_product_command(args):
    experimental = None
    if args.experimental:
        experimental = json.loads(args.experimental.read_text(encoding="utf-8"))
        if not isinstance(experimental, dict):
            raise ValueError("Experimental options must be a JSON object")
    if args.command == "convert":
        from .prepare.converter import convert, package_model
        raw = (args.gpt, args.sovits, args.reference, args.reference_text,
               args.reference_language, args.official_source)
        if args.config:
            if any(raw) or any((args.python, args.acoustic_python, args.frontend_python, args.language_model,
                               args.backend, args.experimental, args.profile, args.v5_base, args.v5_vocoder)):
                raise ValueError("--config cannot be combined with raw conversion options")
            model = package_model(args.config, args.output, name=args.name)
        else:
            from .runtime.portable import preparation_settings
            bundled = preparation_settings({})
            official_source = args.official_source or bundled.get("official_source")
            if not all((args.gpt, args.sovits, official_source)):
                raise ValueError("Provide --config, or --gpt, --sovits and --official-source")
            from .profiles import resolve_profile
            backend = args.backend or "cuda"
            _, experimental = resolve_profile(backend, args.profile, experimental)
            model = convert(gpt=args.gpt, sovits=args.sovits, reference=args.reference,
                reference_text=args.reference_text, reference_language=args.reference_language or "ja",
                official_source=official_source,
                output=args.output, name=args.name, python=args.python or bundled.get("python"),
                acoustic_python=args.acoustic_python or bundled.get("acoustic_python"),
                frontend_python=args.frontend_python or bundled.get("frontend_python"),
                language_model=args.language_model or bundled.get("language_model"), backend=backend, experimental=experimental,
                v5_base=args.v5_base, v5_vocoder=args.v5_vocoder or bundled.get("v5_vocoder"))
        print(json.dumps({"model": str(model.path), **model.info()}, ensure_ascii=False))
        return 0
    if args.command == "serve":
        if not 1 <= args.port <= 65535:
            raise ValueError("Port must be between 1 and 65535")
        from .server import start_server
        from .TTS_infer_pack.config import find_tts_config
        config = find_tts_config(args.model, args.tts_config)
        start_server(args.model, host=args.host, port=args.port, tts_config=config,
                     backend=args.backend, profile=args.profile, experimental=experimental, log_file=args.log_file,
                     log_level=args.log_level, runtime_mode=args.runtime_mode,
                     idle_sleep_seconds=args.idle_sleep_seconds, wake_timeout_seconds=args.wake_timeout_seconds,
                     operation_timeout_seconds=args.operation_timeout_seconds)
        return 0
    if args.command == "benchmark":
        from .benchmark import run
        return run(args, experimental=experimental)
    from .engine import Engine
    output = args.output.resolve()
    record = output.with_suffix(".json")
    if output.suffix.lower() != ".wav" or output.exists() or record.exists():
        raise ValueError("Choose a new .wav output path; neither WAV nor JSON may already exist")
    options = {"backend": args.backend} if args.backend is not None else {}
    if args.profile is not None:
        options["profile"] = args.profile
    with Engine.load(args.model, experimental=experimental, **options) as engine:
        audio = engine.synthesize(args.text, reference=args.reference, seed=args.seed,
                                  split_method=args.split_method, language=args.language,
                                  sample_steps=args.sample_steps, cfg_rate=args.cfg_rate)
        audio.save(output)
        with record.open("x", encoding="utf-8") as stream:
            json.dump(audio.report, stream, ensure_ascii=False, indent=2)
    print(json.dumps({"status": audio.report["status"], "audio": str(output), "record": str(record)}, ensure_ascii=False))
    return 0 if audio.report["status"] == "completed" else 2
