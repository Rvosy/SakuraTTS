"""CPU-only checks of the experimental worker lifecycle research.tools."""
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from contextlib import redirect_stderr, redirect_stdout

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/tools"))
import windows_chunked_lifecycle as probe
from sakuratts.AR.generation import check_cancelled
from sakuratts.backends.cuda.engine import NVIDIAEngine


class Process:
    next_pid = 1000

    def __init__(self):
        Process.next_pid += 1
        self.pid, self.returncode, self.kill_count = Process.next_pid, None, 0

    def poll(self):
        return self.returncode

    def kill(self):
        self.kill_count += 1
        self.returncode = -9

    def wait(self, timeout):
        if self.returncode is None:
            raise AssertionError("The fake owned process has not exited")
        return self.returncode


class GPT:
    def __init__(self):
        self.keys = self.values = self.graph = None

    def release_request_state(self):
        self.keys = self.values = self.graph = None

    close = release_request_state


class Worker:
    def __init__(self, *, chunks=3):
        self.process, self.last_transfer, self.chunks = Process(), None, chunks
        self.runtime = {"worker_pid": self.process.pid, "private_acoustic_process": True,
                        "shared_cuda_process": False, "chunk_frames": 256}

    def decode(self):
        self.last_transfer = None
        if self.process.poll() is not None:
            self.close()
            raise EOFError("owned acoustic worker exited")
        self.last_transfer = {"worker_acoustic": {"chunks": self.chunks, "latent_dtype": "float16",
            "latent_frames": 3, "chunk_frames": 3 if self.chunks == 1 else 1}}

    def close(self):
        process, self.process = self.process, None
        self.last_transfer = None
        if process is not None and process.poll() is None:
            process.returncode = 0


def record():
    return {"cases": [], "requests": [], "cleanup": [], "provenance": {"sample_ratio": 2}}


class EngineFactory:
    def __init__(self, *, pcm_delta=0, chunks=3):
        self.engines, self.workers, self.frontends = [], [], []
        self.pcm_delta, self.chunks, self.acoustic_calls = pcm_delta, chunks, 0
        self.texts = []

    def __call__(self, policy):
        engine = object.__new__(NVIDIAEngine)
        engine.policy, engine.busy = policy, False
        engine.frontend = object()
        engine.config = {"default_reference": "neutral"}
        engine.references = {"neutral": SimpleNamespace(manifest={"identity": {"name": "neutral"}})}
        engine.manifests = {"frontend": {}}
        engine.use_graph, engine.capacity = True, 2048
        engine.gpt_precision = engine.acoustic_precision = "fp16"
        engine.acoustic_family = "vits"
        engine.acoustic_arena_shrink = True
        engine.acoustic_chunk_frames = None
        engine.acoustic_session_policy = "resident"
        engine.gpt_attention, engine.gpt_attention_chunk_size = "baseline", 256
        engine.gpt_prefill_query_chunk_size = 0
        engine.gpt = engine.sovits = None
        frontend = Worker()
        self.frontends.append(frontend.process)
        engine.frontend_runtime = SimpleNamespace(profile={"implementation": "fixture"},
            components=(frontend,), close=frontend.close)

        def load_gpt():
            if engine.gpt is None:
                engine.gpt = GPT()

        def load_sovits():
            if engine.sovits is None:
                engine.sovits = Worker(chunks=self.chunks)
                self.workers.append(engine.sovits.process)

        engine._load_gpt, engine._load_sovits = load_gpt, load_sovits
        self.engines.append(engine)
        return engine

    def prepare(self, text, *args, **kwargs):
        self.texts.append(text)
        return SimpleNamespace(seconds=0., fragments=(SimpleNamespace(
            target={"norm_text": text, "phones": [1, 3, 5]}),))

    @staticmethod
    def semantic(*args, gpt, cancel_requested=None, **kwargs):
        check_cancelled(cancel_requested, "before_prefill")
        gpt.keys = gpt.values = gpt.graph = object()
        check_cancelled(cancel_requested, "after_prefill")
        return SimpleNamespace(generation=SimpleNamespace(semantic=np.asarray([[[1, 2]]], np.int64)))

    def acoustic(self, *args, sovits, cancel_requested=None, **kwargs):
        check_cancelled(cancel_requested, "before_acoustic")
        sovits.decode()
        check_cancelled(cancel_requested, "after_acoustic")
        self.acoustic_calls += 1
        delta = self.pcm_delta if self.acoustic_calls > 1 else 0
        return SimpleNamespace(pcm=np.asarray([1 + delta, 2, 3, 4, 5, 6, 0, 0, 0], np.int16), sample_rate=10,
            waveform=np.asarray([.1, .2, .3, .4, .5, .6], np.float32), timings={"acoustic_seconds": 0.}, generation=SimpleNamespace(
                sampled_tokens=np.asarray([1, 2, 1024], np.int64), semantic=np.asarray([[[1, 2]]], np.int64),
                stop=SimpleNamespace(reasons=("sample_eos",), returned_index=2)))


class ChunkedLifecycleTests(unittest.TestCase):
    def run_fake_suite(self, output, *, pcm_delta=0, chunks=3):
        factory, result = EngineFactory(pcm_delta=pcm_delta, chunks=chunks), record()
        with patch("sakuratts.TTS_infer_pack.runtime.prepare_text_request", side_effect=factory.prepare), \
                patch("sakuratts.TTS_infer_pack.runtime.generate_prepared_semantic", side_effect=factory.semantic), \
                patch("sakuratts.TTS_infer_pack.runtime.synthesize_acoustic", side_effect=factory.acoustic):
            probe.run_checks(factory, output, result)
        return factory, result

    def test_real_engine_state_machine_covers_kill_cancel_and_double_unload(self):
        with tempfile.TemporaryDirectory() as directory:
            factory, result = self.run_fake_suite(Path(directory))
            self.assertEqual(probe.aggregate(result["cases"], result["cleanup"]), {
                "lifecycle_passed": True, "numerical_within_existing_tolerance": True, "bitwise_equal": True})
            self.assertEqual(len(result["cases"]), 6)
            self.assertEqual(len(result["requests"]), 6)
            self.assertEqual(len(list(Path(directory).glob("*-pcm.npy"))), 6)
            self.assertEqual(sum(worker.kill_count for worker in factory.workers), 1)
            self.assertEqual(sum(process.kill_count for process in factory.frontends), 0)
            self.assertTrue(all(process.poll() is not None for process in factory.workers + factory.frontends))
            observed_frontends = {process["pid"] for row in result["cleanup"]
                                  for process in row["owned_processes"] if process["role"].startswith("frontend.")}
            self.assertEqual(observed_frontends, {process.pid for process in factory.frontends})
            self.assertTrue(all(not engine.busy and engine.gpt is None and engine.sovits is None for engine in factory.engines))
            self.assertEqual(set(factory.texts), {probe.TEXT})
            stages = {case.get("cancellation_stage") for case in result["cases"] if "cancellation_stage" in case}
            self.assertEqual(stages, {"after_prefill", "before_acoustic", "after_acoustic"})
            after = next(case for case in result["cases"] if case.get("cancellation_stage") == "after_acoustic")
            self.assertEqual(after["cancelled_acoustic_transport"]["worker_acoustic"]["chunks"], 3)

    def test_pcm_difference_does_not_become_a_lifecycle_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            _, result = self.run_fake_suite(Path(directory), pcm_delta=100)
            summary = probe.aggregate(result["cases"], result["cleanup"])
            self.assertTrue(summary["lifecycle_passed"])
            self.assertFalse(summary["numerical_within_existing_tolerance"])
            self.assertFalse(summary["bitwise_equal"])

    def test_single_chunk_cannot_pass_the_long_input_requirement(self):
        with tempfile.TemporaryDirectory() as directory:
            _, result = self.run_fake_suite(Path(directory), chunks=1)
            self.assertFalse(probe.aggregate(result["cases"], result["cleanup"])["lifecycle_passed"])
            self.assertFalse(result["cases"][0]["checks"]["actual_multiple_chunks"])

    def test_public_mode_observes_staged_and_resident_workers_without_wrapping_loaders(self):
        with tempfile.TemporaryDirectory() as directory:
            factory, result = EngineFactory(), record()
            result.update(entrypoint="public-package", loads=[])
            with patch("sakuratts.TTS_infer_pack.runtime.prepare_text_request", side_effect=factory.prepare), \
                    patch("sakuratts.TTS_infer_pack.runtime.generate_prepared_semantic", side_effect=factory.semantic), \
                    patch("sakuratts.TTS_infer_pack.runtime.synthesize_acoustic", side_effect=factory.acoustic):
                probe.run_checks(factory, Path(directory), result)
        self.assertTrue(probe.aggregate(result["cases"], result["cleanup"])["lifecycle_passed"])
        self.assertEqual({row["worker_pid"] for row in result["loads"]}, {worker.pid for worker in factory.workers})
        self.assertEqual(len(result["loads"]), len(factory.workers))
        self.assertEqual({row["policy"] for row in result["loads"]}, {"resident", "staged"})
        self.assertTrue(all(row["private_acoustic_process"] for row in result["loads"]))
        self.assertTrue(all(row["implementation"].endswith(".Worker") for row in result["loads"]))

    def test_comparison_checks_every_fragment(self):
        with tempfile.TemporaryDirectory() as directory:
            _, result = self.run_fake_suite(Path(directory))
            baseline = deepcopy(result["requests"][0]["report"])
            baseline["fragments"].append(deepcopy(baseline["fragments"][0]))
            actual = deepcopy(baseline)
            actual["fragments"][1]["sampled_tokens"][0] = 9
            pcm = np.zeros(18, np.int16)
            checks = probe._request_checks(pcm, actual, pcm, baseline, sample_ratio=2)
            self.assertFalse(checks["sampled_tokens_equal"])
            self.assertTrue(checks["phones_equal"])

    def test_close_failure_is_recorded_without_replacing_request_error(self):
        engine = SimpleNamespace(policy="resident", gpt=None, sovits=None,
                                 frontend_runtime=SimpleNamespace(components=()),
                                 close=Mock(side_effect=RuntimeError("injected close failure")))
        result = record()
        original = RuntimeError("original request failure")
        with self.assertRaises(RuntimeError) as caught:
            try:
                raise original
            finally:
                probe._close_engine(engine, result)
        self.assertIs(caught.exception, original)
        self.assertFalse(result["cleanup"][0]["passed"])
        self.assertIn("injected close failure", result["cleanup"][0]["errors"][0])

    def test_main_check_only_and_runtime_failure_restore_loader_and_save_status(self):
        for check_only in (True, False):
            with self.subTest(check_only=check_only), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                config = root / "config.json"
                config.write_text(json.dumps({"sovits": "unused"}), encoding="utf-8")
                output = root / "run"
                argv = ["--config", str(config), "--output", str(output), "--split-package", directory,
                    "--rf-spec", directory, "--acoustic-python", sys.executable, "--cuda-dir", directory,
                    "--acoustic-arena-shrink"] + (["--check-only"] if check_only else [])
                original_loader = NVIDIAEngine._load_sovits
                with patch.object(probe, "verify_split", return_value=({}, {}, None, {})), \
                        patch.object(probe, "run_checks", side_effect=RuntimeError("injected suite failure")) as run, \
                        redirect_stdout(io.StringIO()):
                    status = probe.main(argv)
                self.assertIs(NVIDIAEngine._load_sovits, original_loader)
                saved = json.loads((output / "results.json").read_text(encoding="utf-8"))
                self.assertEqual(status, 0 if check_only else 1)
                self.assertEqual(saved["status"], "configuration_verified" if check_only else "failed")
                self.assertEqual(run.call_count, 0 if check_only else 1)
                if not check_only:
                    self.assertIn("injected suite failure", saved["errors"][0])

    @staticmethod
    def public_configuration(root):
        from test_chunked_package import make_package
        package = root / "chunk-package"
        package.mkdir()
        make_package(package)
        config = root / "public-config.json"
        config.write_text(json.dumps({"format": "sakuratts-windows-config-v1",
            "sovits": "chunk-package", "acoustic_python": sys.executable}), encoding="utf-8")
        return config

    def test_public_main_uses_config_and_engine_options_without_any_loader_assignment(self):
        for precision, attention in (("fp16", "baseline"), ("fp32", "split-kv")):
            with self.subTest(precision=precision, attention=attention), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                config = self.public_configuration(root)
                output = root / "run"
                constructed = []

                class NoLoaderMutation(type):
                    def __setattr__(cls, name, value):
                        if name == "_load_sovits":
                            raise AssertionError("The public mode must never replace or restore a loader")
                        super().__setattr__(name, value)

                class Engine(metaclass=NoLoaderMutation):
                    _load_sovits = object()

                    def __init__(self, selected_config, **kwargs):
                        constructed.append((selected_config, kwargs))

                def run(engine_factory, actual_output, result):
                    engine_factory("resident")
                    engine_factory("staged")
                    self.assertEqual(actual_output, output.resolve())
                    self.assertEqual(result["entrypoint"], "public-package")
                    self.assertEqual(result["provenance"]["sample_ratio"], 3)
                    self.assertIn("sakuratts/module/chunked.py", result["sources_sha256"])
                    result["cases"].append({"checks": {"completed": True}})
                    result["cleanup"].append({"passed": True})

                argv = ["--public-package", "--config", str(config), "--output", str(output),
                    "--gpt-precision", precision, "--gpt-attention", attention,
                    "--allow-experimental-acoustic-fp16", "--acoustic-arena-shrink",
                    "--acoustic-session-policy", "staged"]
                with patch.object(probe, "NVIDIAEngine", Engine), \
                        patch.object(probe, "verify_split", side_effect=AssertionError("Development verifier invoked")), \
                        patch.object(probe, "ChunkedProcessSoVITS", side_effect=AssertionError("Development worker invoked")), \
                        patch.object(probe, "run_checks", side_effect=run), redirect_stdout(io.StringIO()):
                    self.assertEqual(probe.main(argv), 0)
                self.assertEqual([kwargs["policy"] for _, kwargs in constructed], ["resident", "staged"])
                for selected_config, kwargs in constructed:
                    self.assertEqual(selected_config, config.resolve())
                    self.assertEqual(kwargs["acoustic_chunk_frames"], 256)
                    self.assertEqual(kwargs["acoustic_session_policy"], "staged")
                    self.assertEqual(kwargs["gpt_precision"], precision)
                    self.assertEqual(kwargs["gpt_attention"], attention)
                    self.assertTrue(kwargs["allow_experimental_acoustic_fp16"])
                    self.assertTrue(kwargs["acoustic_arena_shrink"])
                saved = json.loads((output / "results.json").read_text(encoding="utf-8"))
                self.assertFalse(saved["loader_replaced"])
                self.assertEqual(saved["acoustic_python"], str(Path(sys.executable).resolve()))
                self.assertEqual(saved["status"], "lifecycle_completed")

    def test_public_check_only_and_failure_leave_the_public_loader_untouched(self):
        for check_only in (True, False):
            with self.subTest(check_only=check_only), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                config = self.public_configuration(root)
                output = root / "run"
                argv = ["--public-package", "--config", str(config), "--output", str(output),
                    "--allow-experimental-acoustic-fp16", "--acoustic-arena-shrink"]
                if check_only:
                    argv.append("--check-only")
                original_loader = NVIDIAEngine._load_sovits
                with patch.object(probe, "verify_split", side_effect=AssertionError("Development verifier invoked")), \
                        patch.object(probe, "run_checks", side_effect=RuntimeError("public suite failure")) as run, \
                        redirect_stdout(io.StringIO()):
                    self.assertEqual(probe.main(argv), 0 if check_only else 1)
                self.assertIs(NVIDIAEngine._load_sovits, original_loader)
                self.assertEqual(run.call_count, 0 if check_only else 1)
                saved = json.loads((output / "results.json").read_text(encoding="utf-8"))
                self.assertFalse(saved["loader_replaced"])
                self.assertEqual(saved["status"], "configuration_verified" if check_only else "failed")
                if not check_only:
                    self.assertIn("public suite failure", saved["errors"][0])

    def test_public_check_only_accepts_converted_and_historical_package_metadata(self):
        for converted in (True, False):
            with self.subTest(converted=converted), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                config = self.public_configuration(root)
                package = root / "chunk-package"
                manifest_path = package / "manifest.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if converted:
                    del manifest["provenance"]
                    manifest["validation"] = {
                        "onnx_checker_passed": True, "gpu_tested": False, "quality_accepted": False}
                    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                output = root / "run"
                with patch.object(probe, "run_checks") as run, redirect_stdout(io.StringIO()):
                    status = probe.main(["--public-package", "--check-only", "--config", str(config),
                        "--output", str(output), "--allow-experimental-acoustic-fp16", "--acoustic-arena-shrink"])
                self.assertEqual(status, 0)
                run.assert_not_called()
                saved = json.loads((output / "results.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["status"], "configuration_verified")
                self.assertFalse(saved["gpu_execution_requested"])
                self.assertEqual(saved["provenance"]["source_identity"], manifest["source"])
                self.assertEqual(saved["provenance"]["validation"], manifest["validation"])
                self.assertEqual(saved["provenance"]["sample_ratio"], 3)
                for key, value in manifest.get("provenance", {}).items():
                    self.assertEqual(saved["provenance"][key], value)

    def test_public_mode_rejects_development_overrides_and_wrong_chunk_before_loading(self):
        for extra in (["--split-package", "unused"], ["--rf-spec", "unused"],
                ["--acoustic-python", sys.executable], ["--cuda-dir", "unused"], ["--chunk-frames", "128"]):
            with self.subTest(extra=extra), patch.object(probe, "read_manifest") as read, \
                    redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                probe.main(["--public-package", "--config", "unused", "--output", "unused",
                            "--acoustic-arena-shrink", *extra])
            read.assert_not_called()

    def test_public_mode_requires_a_private_worker_before_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config.json"
            config.write_text(json.dumps({"format": "sakuratts-windows-config-v1", "sovits": "unused"}),
                              encoding="utf-8")
            output = root / "run"
            with patch.object(probe, "read_manifest") as read, self.assertRaisesRegex(ValueError, "private acoustic_python"):
                probe.main(["--public-package", "--config", str(config), "--output", str(output),
                            "--acoustic-arena-shrink"])
            read.assert_not_called()
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
