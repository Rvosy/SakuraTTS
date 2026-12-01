"""V5 request defaults, reference binding, profiles and live model switching."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from sakuratts.TTS_infer_pack.config import read_inference_configuration
from sakuratts.TTS_infer_pack.reference import ReferenceCache
from sakuratts.TTS_infer_pack.TTS import Inference
from sakuratts.model import CFM_ONNX, Model, cfm_parameters
from sakuratts.module.reference_condition import CFM_FORMAT, JointReferenceCache, PreparedReference, sha256_file
from sakuratts.profiles import available_profiles, resolve_cpu_acoustics, resolve_profile, validate_runtime_precision
from test_nvidia_package_startup import fixture
from test_synthesis import Frontend, GPT


def manifest(variant):
    return {"format": CFM_ONNX, "variant": variant, "family": "cfm", "dtype": "float32",
            "config": {"model": {"version": variant}, "sample_rate": 48000},
            "source": {"checkpoint_sha256": variant, "official_commit": "source"}}


def write_reference(package, audio, variant, *, phones=None):
    package.mkdir(parents=True)
    identity = {"sovits_checkpoint_sha256": variant, "gpt_checkpoint_sha256": "checkpoint",
                "official_commit": "source", "reference_language": "ja", "audio_sha256": sha256_file(audio)}
    (package / "manifest.json").write_text(json.dumps({"format": CFM_FORMAT, "model_family": variant,
        "identity": identity, "archive": {"file": "conditions.npz"}}))
    arrays = {"prompt_semantic": np.array([0, 1], np.int64), "ge": np.zeros((1, 512, 1), np.float32),
              "mel_ref": np.ones((1, 100, 8), np.float32)}
    if phones is not None:
        arrays.update(reference_phones=phones, reference_bert=np.zeros((1024, len(phones)), np.float32))
    np.savez(package / "conditions.npz", **arrays)


class Acoustic:
    sample_rate = 48000

    def __init__(self, metadata):
        self.manifest = metadata
        self.encode_reference = Mock(side_effect=lambda codes, phones, ge:
            np.full((1, 512, codes.size * 4), phones.sum(), np.float32))
        self.params = []
        self.close = Mock()

    def synthesize(self, codes, phones, ref, *, sample_steps, cfg_rate, **options):
        self.params.append((sample_steps, cfg_rate))
        return ref.fea_ref[:, :1] / 100


class V5InferenceTests(unittest.TestCase):
    def test_http_defaults_are_resolved_by_active_variant(self):
        from sakuratts.server import SpeechRequest
        fields = dict(text="a", text_lang="en", ref_audio_path="audio", prompt_text="b", prompt_lang="en")
        for overrides, turbo, dev in (({}, (4, 0), (32, 1.30)), ({"sample_steps": 32}, (32, 0), (32, 1.30)),
                                     ({"cfg_rate": 0}, (4, 0), (32, 0)),
                                     ({"sample_steps": 7, "cfg_rate": .2}, (7, .2), (7, .2))):
            request = SpeechRequest(**fields, **overrides).checked()
            for variant, expected in (("v5turbo", turbo), ("v5dev", dev)):
                result = cfm_parameters(variant, request["sample_steps"], request["cfg_rate"])
                self.assertEqual((result["sample_steps"], result["cfg_rate"]), expected)

    def test_invalid_cfg_rate_is_rejected_by_the_python_api(self):
        for cfg in (-1, False, True, float("inf"), float("nan")):
            with self.subTest(cfg=cfg), self.assertRaisesRegex(ValueError, "cfg_rate must be finite and nonnegative"):
                cfm_parameters("v5dev", cfg_rate=cfg)

    def test_invalid_http_parameters_are_rejected_before_managed_wake(self):
        from fastapi.testclient import TestClient
        from sakuratts.server import create_app
        from test_managed_server import process_double
        from test_server import REQUEST

        worker = process_double()
        with (
            patch("sakuratts.runtime.inference_process.ProcessInference", worker),
            TestClient(create_app("model", runtime_mode="managed")) as client,
        ):
            for field, value, message in (("sample_steps", 0, "sample_steps must be a positive integer"),
                                          ("cfg_rate", -1, "cfg_rate must be finite and nonnegative")):
                fields = dict(REQUEST, **{field: value})
                for response in (client.get("/tts", params=fields), client.post("/tts", json=fields)):
                    self.assertEqual(response.status_code, 400)
                    self.assertIn(message, response.json()["message"])
            self.assertEqual(worker.wake_calls, 0)

    def test_four_backends_use_existing_profiles(self):
        for backend, profiles in available_profiles().items():
            for profile in profiles:
                with self.subTest(backend=backend, profile=profile):
                    name, opts = resolve_profile(backend, profile)
                    precision = "fp16" if backend == "directml" or backend == "cuda" and profile != "fp32" else "fp32"
                    runtime = SimpleNamespace(acoustic_precision=precision, manifests={"sovits": manifest("v5dev")})
                    validate_runtime_precision(backend, name, runtime)
                    runtime.acoustic_precision = "fp32" if precision == "fp16" else "fp16"
                    with self.assertRaisesRegex(ValueError, "requires a"):
                        validate_runtime_precision(backend, name, runtime)
                    if backend == "cpu":
                        frames, policy = resolve_cpu_acoustics(CFM_ONNX, opts.get("acoustic_chunk_frames"),
                                                               opts.get("acoustic_session_policy", "resident"))
                        self.assertIsNone(frames)
                        self.assertEqual(policy == "staged", name == "minimum-memory")
                    self.assertEqual(opts["policy"] == "staged", name == "minimum-memory")

    def test_audio_and_joint_disk_cache_use_actual_phones_and_selected_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / "ref.wav"
            audio.write_bytes(b"audio")
            config, _, _ = fixture(root)
            sovits = manifest("v5dev")
            (root / "sovits/manifest.json").write_text(json.dumps(sovits))
            segment = Mock(side_effect=lambda text, lang: {"phones": [ord(text[0])], "norm_text": text,
                                                            "bert_features": np.zeros((1024, 1), np.float32)})
            runtime = SimpleNamespace(name="cpu", joint_reference_cache=JointReferenceCache(),
                manifests={"sovits": sovits, "gpt": {"source": {"checkpoint_sha256": "checkpoint",
                                                               "official_commit": "source"}}},
                packages={"frontend": root / "frontend", "sovits": root / "sovits"},
                frontend=SimpleNamespace(segment=segment))
            engine = SimpleNamespace(_runtime=runtime, model=Model(config, {"references": {}}))
            settings = dict(gpt_checkpoint="gpt", sovits_checkpoint="dev", official_source=str(root),
                            python="python", cache_dir=str(root / "cache"))
            cache = ReferenceCache(engine, settings)
            def prepare(**args):
                self.assertIsNone(args["text"])
                write_reference(args["output"], audio, "v5dev")
            acoustic = Acoustic(sovits)
            with patch("sakuratts.prepare.converter.prepare_reference", side_effect=prepare) as extract:
                cache.prepare_audio(audio)
                segment.assert_not_called()
                first = cache.resolve(audio, "A", "en")
                second = cache.resolve(audio, "B", "en")
                self.assertIs(first.ge, second.ge)
                self.assertIs(first.mel_ref, second.mel_ref)
                for ref in (first, second):
                    bound = runtime.joint_reference_cache.bind(ref, acoustic)
                    self.assertEqual(bound.fea_ref[0, 0, 0], ref.reference_phones.sum())
                with patch.object(np, "load", wraps=np.load) as disk_read:
                    rebound = runtime.joint_reference_cache.bind(first, acoustic)
                    self.assertEqual(rebound.fea_ref[0, 0, 0], first.reference_phones.sum())
                    disk_read.assert_not_called()
                self.assertEqual(acoustic.encode_reference.call_count, 2)
                runtime.joint_reference_cache = JointReferenceCache()
                cold = ReferenceCache(engine, settings)
                cold_ref = cold.resolve(audio, "B", "en")
                runtime.joint_reference_cache.bind(cold_ref, acoustic)
                self.assertEqual(acoustic.encode_reference.call_count, 2)
                cache_root = Path(settings["cache_dir"])
                saved_features = list((cache_root / "reference-features").rglob("*.npy"))
                self.assertEqual(len(saved_features), 2)
                for saved in saved_features:
                    self.assertLess(len(str(saved.relative_to(cache_root))), 100)
                    saved.write_bytes(b"")
                runtime.joint_reference_cache = JointReferenceCache()
                fresh = ReferenceCache(engine, settings)
                repaired = runtime.joint_reference_cache.bind(fresh.resolve(audio, "B", "en"), acoustic)
                self.assertEqual(repaired.fea_ref[0, 0, 0], ord("B"))
                self.assertEqual(acoustic.encode_reference.call_count, 3)
                fresh.close()
                extract.assert_called_once()
            cache.close()
            cold.close()

    def test_joint_disk_key_separates_backend_package_and_array_boundaries(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        audio = root / "ref.wav"
        audio.write_bytes(b"audio")
        write_reference(root / "prepared", audio, "v5dev", phones=[0, 7])
        reference = PreparedReference.load(root / "prepared")
        # Moving a zero token across the all-zero ge leaves the concatenated bytes identical.
        shifted = replace(reference, prompt_semantic=np.array([0, 1, 0], np.int64),
                          reference_phones=np.array([7], np.int64))
        acoustic = Acoustic(manifest("v5dev"))
        for calls, (backend, package, ref) in enumerate((
            ("cpu", "dev", reference), ("cpu", "dev", shifted),
            ("directml", "dev", reference), ("cpu", "turbo", reference),
        ), start=1):
            with self.subTest(backend=backend, package=package, tokens=ref.prompt_semantic.size):
                cache = JointReferenceCache()
                cache.configure_disk(root / "reference-features", backend, package)
                cache.bind(ref, acoustic)
                self.assertEqual(acoustic.encode_reference.call_count, calls)

    def test_joint_disk_write_failure_cleans_temporary_file_and_keeps_memory_hit(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        audio = root / "ref.wav"
        audio.write_bytes(b"audio")
        write_reference(root / "prepared", audio, "v5dev", phones=[7])
        reference = PreparedReference.load(root / "prepared")
        directory = root / "reference-features"
        cache = JointReferenceCache()
        cache.configure_disk(directory, "cpu", "dev")
        acoustic = Acoustic(manifest("v5dev"))
        with patch.object(Path, "replace", side_effect=PermissionError("read-only")):
            first = cache.bind(reference, acoustic)
        self.assertEqual(list(directory.iterdir()), [])
        self.assertIs(cache.bind(reference, acoustic).fea_ref, first.fea_ref)
        acoustic.encode_reference.assert_called_once()

    def test_yaml_and_public_engine_use_the_active_variant(self):
        from sakuratts import Engine
        for variant, expected in (("v5dev", (32, 1.30)), ("v5turbo", (4, 0))):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                config, _, _ = fixture(root)
                metadata = manifest(variant)
                if variant == "v5dev":
                    del metadata["family"], metadata["variant"]
                (root / "sovits/manifest.json").write_text(json.dumps(metadata))
                audio = root / "ref.wav"
                audio.write_bytes(b"audio")
                ref = root / "prepared"
                write_reference(ref, audio, variant, phones=[1, 2])
                data = json.loads(config.read_text())
                data["references"] = {"voice": "prepared"}
                config.write_text(json.dumps(data))
                yaml = root / "tts.json"
                yaml.write_text(json.dumps({"custom": {"version": variant, "device": "cpu"},
                    "sakuratts": {"model": str(config), "profile": "minimum-memory"}}))
                selected, settings = read_inference_configuration(tts_config=yaml)
                model = Acoustic(metadata)
                gpt = GPT()
                gpt.close = Mock()
                with patch("sakuratts.TTS_infer_pack.frontend.load_frontend",
                           return_value=Mock(text=Frontend(), profile={})), \
                     patch("sakuratts.backends.cpu.onnx_gpt.ONNXCPUGPT.load", return_value=gpt), \
                     patch("sakuratts.module.sovits.ORTSoVITS.load", return_value=model), \
                     Engine.load(selected, backend=settings["backend"], profile=settings["profile"]) as engine:
                    for overrides in ({}, {"sample_steps": 3, "cfg_rate": .5}):
                        result = engine.synthesize("voice", seed=42, **overrides)
                        self.assertEqual(result.sample_rate, 48000)
                        self.assertEqual(result.report["parameters"]["noise_temperature"], .875)
                    self.assertEqual(model.params, [expected, (3, .5)])
                    model.encode_reference.assert_called_once()
                    self.assertEqual(gpt.close.call_count, 2)
                    self.assertEqual(model.close.call_count, 2)

    def test_staged_weight_switch_defers_gpt_and_acoustic_loads(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        config, _, _ = fixture(root)
        package = root / "turbo"
        package.mkdir()
        (package / "manifest.json").write_text(json.dumps(manifest("v5turbo")))
        with (
            patch("sakuratts.TTS_infer_pack.frontend.load_frontend"),
            patch("sakuratts.backends.cpu.onnx_gpt.ONNXCPUGPT.load") as gpt,
            patch("sakuratts.module.sovits.ORTSoVITS.load") as acoustic,
        ):
            inference = Inference(config, backend="cpu", profile="minimum-memory", _allow_staged=True)
            self.addCleanup(inference.close)
            inference.set_weights("sovits", package)
            self.assertEqual(inference.info()["variant"], "v5turbo")
            gpt.assert_not_called()
            acoustic.assert_not_called()

    def test_failed_cross_family_switch_keeps_old_reference_and_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, _, _ = fixture(root)
            previous_manifest = root / "sovits/manifest.json"
            plus = json.loads(previous_manifest.read_text())
            plus.update(format="sakuratts-sovits-onnx-v1", config={"model": {"version": "v2ProPlus"}})
            previous_manifest.write_text(json.dumps(plus))
            path = root / "turbo"
            path.mkdir()
            (path / "manifest.json").write_text(json.dumps(manifest("v5turbo")))
            with patch("sakuratts.TTS_infer_pack.frontend.load_frontend", return_value=Mock()), \
                 patch("sakuratts.backends.cpu.onnx_gpt.ONNXCPUGPT.load", return_value=Mock()), \
                 patch("sakuratts.module.sovits.ORTSoVITS.load",
                       side_effect=[Mock(), RuntimeError("estimator load failed"), Mock()]):
                inference = Inference(config, backend="cpu")
                self.addCleanup(inference.close)
                previous = inference.engine
                cache = inference.references
                with self.assertRaisesRegex(RuntimeError, "estimator load failed"):
                    inference.set_weights("sovits", path)
                self.assertIs(inference.engine, previous)
                self.assertIs(inference.references, cache)
                self.assertIsNotNone(previous._runtime.sovits)
                self.assertEqual(previous._runtime.manifests["sovits"]["config"]["model"]["version"], "v2ProPlus")
