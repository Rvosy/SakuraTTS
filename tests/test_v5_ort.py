"""V5 CFM sampling, graph precision and complete-task worker transport."""

from io import BytesIO
import json
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from sakuratts.model import CFM_ONNX
from sakuratts.module.cfm import synthesize_mel
from sakuratts.module.sovits import ORTSoVITS, read_manifest
from sakuratts.runtime.cancellation import SynthesisCancelled
from sakuratts.runtime.ort_process import ORTProcessSoVITS
from sakuratts.runtime.ort_worker import serve
from sakuratts.runtime.protocol import read_message, write_message


def make_graphs(root, dtype):
    import onnx
    from onnx import helper as h, TensorProto as T
    floating = T.FLOAT if dtype == "float32" else T.FLOAT16
    features = [1, 1, "frames"]

    def tensor(name, shape=features, kind=floating):
        return h.make_tensor_value_info(name, kind, shape)

    def save(name, nodes, inputs, output):
        graph = h.make_graph(nodes, name, inputs, [output])
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
        onnx.save(model, root / (name + ".onnx"))

    save("decode_encp", [h.make_node("Cast", ["codes"], ["tokens"], to=floating),
                         h.make_node("Add", ["tokens", "ge"], ["features"])],
         [tensor("codes", features, T.INT64), tensor("phones", [1, "phones"], T.INT64),
          tensor("ge", [1, 1, 1])], tensor("features"))
    save("estimator", [h.make_node("Add", ["features", "time"], ["base"]),
                       h.make_node("Add", ["base", "prompt"], ["v"]),
                       h.make_node("Add", ["v", "x"], ["velocity"])],
         [tensor(k) for k in ("x", "prompt", "features")] + [tensor("time", [1])], tensor("velocity"))
    save("vocoder", [h.make_node("Identity", ["mel"], ["waveform"])], [tensor("mel")], tensor("waveform"))
    manifest = {"format": "sakuratts-cfm-onnx-v1", "family": "cfm", "variant": "v5dev", "dtype": dtype,
                "config": {"sample_rate": 48000, "model": {"version": "v5dev"}},
                "graphs": {k: {"file": k + ".onnx"} for k in ("decode_encp", "estimator", "vocoder")}}
    (root / "manifest.json").write_text(json.dumps(manifest))


def request(frames=4):
    return (np.ones((1, 1, frames), np.int64), np.ones((1, 1), np.int64),
            SimpleNamespace(ge=np.ones((1, 1, 1), np.float32),
                            fea_ref=np.ones((1, 1, 10), np.float32),
                            mel_ref=np.ones((1, 1, 10), np.float32)))


class WindowsTests(unittest.TestCase):
    def test_reference_alignment_rolling_tail_and_euler_cfg(self):
        # Align from the beginning, then keep the last 500 common frames.
        reference = np.arange(590, dtype=np.float32)[None, None, :]
        mel = np.arange(710, dtype=np.float32)[None, None, :]
        target = np.arange(1050, dtype=np.float32)[None, None, :]
        calls = []

        def estimate(x, prompt, features, time):
            calls.append((x, prompt, features, float(time[0])))
            return np.ones_like(x) * (3 if np.any(prompt) else 1)

        result = synthesize_mel(reference, target, mel, sample_steps=2, cfg_rate=1.5,
            estimate=estimate, noise=lambda shape: np.ones(shape, np.float32), xp=np)
        self.assertEqual(result.shape, target.shape)
        np.testing.assert_array_equal(result, 6.875)
        self.assertEqual([call[0].shape[-1] for call in calls], [1000] * 8 + [550] * 4)
        self.assertEqual([call[3] for call in calls], [0, 0, .5, .5] * 3)
        np.testing.assert_array_equal(calls[0][1][..., :500], mel[..., 90:590])
        for state, _, _, _ in calls:
            np.testing.assert_array_equal(state[..., :500], 0)
        for index in range(0, len(calls), 2):
            self.assertIs(calls[index][2], calls[index + 1][2])
            np.testing.assert_array_equal(calls[index + 1][1], 0)
        for i, start in ((4, 500), (8, 1000)):
            prompt, features = calls[i][1:3]
            np.testing.assert_array_equal(prompt[..., :468], mel[..., 90:558])
            np.testing.assert_array_equal(prompt[..., 468:500], 6.875)
            np.testing.assert_array_equal(features[..., 468:500], target[..., start - 32:start])
            np.testing.assert_array_equal(features[..., 500:], target[..., start:start + 500])

    def test_short_reference_caps_target_at_640_and_turbo_skips_cfg(self):
        ref = np.ones((1, 1, 5), np.float16)
        target = np.ones((1, 1, 641), np.float16)
        estimate = Mock(side_effect=lambda x, *args: np.zeros_like(x))
        result = synthesize_mel(ref, target, ref, sample_steps=4, cfg_rate=0, estimate=estimate,
                                noise=lambda shape: np.ones(shape, np.float16), xp=np)
        self.assertEqual([c.args[0].shape[-1] for c in estimate.call_args_list], [645] * 4 + [6] * 4)
        self.assertEqual(result.dtype, np.float16)


class ORTTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.codes, self.phones, self.ref = request(652)

    def synthesize(self, model, cancel=None):
        return model.synthesize(self.codes, self.phones, self.ref, rng=np.random.default_rng(42),
                                sample_steps=3, cfg_rate=1.30, cancel_requested=cancel)

    def test_real_cpu_graphs_and_staged_session_lifetime(self):
        for dtype in ("float32", "float16"):
            with self.subTest(dtype=dtype):
                make_graphs(self.root, dtype)
                options = dict(device="cpu", allow_experimental_fp16=True, acoustic_chunk_frames=128)
                resident = ORTSoVITS.load(self.root, **options)
                expected = self.synthesize(resident)
                resident.close()
                model = ORTSoVITS.load(self.root, acoustic_session_policy="staged", **options)
                self.assertFalse(model.sessions)
                with patch.object(model, "_load", wraps=model._load) as opened:
                    ref = model.encode_reference(self.codes, self.phones, self.ref.ge)
                    self.assertEqual(ref.dtype, np.dtype(dtype))
                    self.assertFalse(model.sessions)
                    actual = self.synthesize(model)
                    self.assertEqual([c.args[0] for c in opened.call_args_list],
                                     ["decode_encp", "decode_encp", "estimator", "vocoder"])
                    self.assertFalse(model.sessions)
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(actual.shape, (1, 1, self.codes.shape[-1]))
                self.assertEqual(model.sample_rate, 48000)
                self.assertEqual(actual.dtype, np.float32)
                model.close()

    def test_cancellation_stops_inside_euler_and_releases_estimator(self):
        make_graphs(self.root, "float32")
        model = ORTSoVITS.load(self.root, device="cpu", acoustic_session_policy="staged")
        with patch.object(model, "_estimate", wraps=model._estimate) as calls, \
                patch.object(model, "_load", wraps=model._load) as opened:
            with self.assertRaisesRegex(SynthesisCancelled, "cfm_cfg"):
                self.synthesize(model, lambda: calls.call_count >= 1)
            self.assertEqual([c.args[0] for c in opened.call_args_list], ["decode_encp", "estimator"])
        self.assertFalse(model.sessions)
        self.assertTrue(np.isfinite(self.synthesize(model)).all())

    def test_gpu_selection_and_fp16_through_all_stages(self):
        import onnxruntime as ort
        make_graphs(self.root, "float16")
        for device, provider in (("cuda", "CUDAExecutionProvider"), ("directml", "DmlExecutionProvider")):
            with self.subTest(device=device):
                stages = []

                def open_stage(path, *, sess_options, providers, **options):
                    self.assertEqual(providers[0][0], provider)
                    self.assertEqual(options, {"enable_fallback": False} if device == "directml" else {})
                    role = Path(path).stem
                    stages.append(role)
                    self.assertFalse(sess_options.enable_profiling)
                    half = SimpleNamespace(type="tensor(float16)")
                    session = Mock()
                    session.get_providers.return_value = [provider]
                    session.get_inputs.return_value = [half]
                    session.get_outputs.return_value = [half]

                    def run(names, feeds, options):
                        for value in feeds.values():
                            if value.dtype.kind == "f":
                                self.assertEqual(value.dtype, np.float16)
                        if role == "decode_encp":
                            return [feeds["codes"].astype(np.float16) + feeds["ge"]]
                        if role == "estimator":
                            return [np.zeros_like(feeds["x"])]
                        return [feeds["mel"]]

                    session.run.side_effect = run
                    return session

                with patch.object(ort, "get_available_providers", return_value=[provider]), \
                        patch.object(ort, "InferenceSession", side_effect=open_stage), \
                        patch("sakuratts.backends.cuda.runtime.configure_cuda"):
                    model = ORTSoVITS.load(self.root, device=device, allow_experimental_fp16=True,
                                           acoustic_session_policy="staged")
                    self.addCleanup(model.close)
                    self.assertTrue(np.isfinite(self.synthesize(model)).all())
                    self.assertTrue(np.isfinite(self.synthesize(model)).all())
                    self.assertEqual(stages, ["decode_encp", "estimator", "vocoder"] * 2)

    def test_primary_provider_mismatch_fails_at_load(self):
        import onnxruntime as ort
        make_graphs(self.root, "float16")
        session = Mock()
        session.get_providers.return_value = ["CPUExecutionProvider", "DmlExecutionProvider"]
        with patch.object(ort, "get_available_providers", return_value=["DmlExecutionProvider"]), \
                patch.object(ort, "InferenceSession", return_value=session):
            with self.assertRaisesRegex(RuntimeError, "decode_encp could not initialize DmlExecutionProvider"):
                ORTSoVITS.load(self.root, device="directml", allow_experimental_fp16=True)

    def test_explicit_profiling_prefix_reaches_each_session(self):
        import onnxruntime as ort
        make_graphs(self.root, "float32")
        prefix = str(self.root / "profile")
        with patch.object(ort, "InferenceSession") as create:
            create.return_value.get_providers.return_value = ["CPUExecutionProvider"]
            model = ORTSoVITS.load(self.root, device="cpu", profile_prefix=prefix)
            self.addCleanup(model.close)
            self.assertEqual(create.call_count, 3)
            for call in create.call_args_list:
                options = call.kwargs["sess_options"]
                self.assertTrue(options.enable_profiling)
                self.assertEqual(options.profile_file_prefix, prefix)

    def test_cuda_uses_private_worker_only_with_acoustic_python(self):
        from sakuratts.backends.cuda.engine import NVIDIAEngine
        from test_nvidia_package_startup import fixture

        config, _, _ = fixture(self.root)
        make_graphs(self.root / "sovits", "float32")
        settings = json.loads(config.read_text())
        private_python = settings.pop("acoustic_python")
        for python in (None, private_python):
            with (
                self.subTest(python=python),
                patch("sakuratts.TTS_infer_pack.frontend.load_frontend"),
                patch("sakuratts.module.sovits.ORTSoVITS.load") as local,
                patch("sakuratts.runtime.ort_process.ORTProcessSoVITS") as private,
            ):
                if python:
                    settings["acoustic_python"] = python
                config.write_text(json.dumps(settings))
                engine = NVIDIAEngine(config, policy="staged", load_references=False)
                self.addCleanup(engine.close)
                engine._load_sovits()
                if python:
                    self.assertIs(engine.sovits, private.return_value)
                    self.assertEqual(private.call_args.args, (self.root / "sovits", self.root / python))
                    local.assert_not_called()
                else:
                    self.assertIs(engine.sovits, local.return_value)
                    private.assert_not_called()

    def test_engines_ignore_vits_chunk_options_only_for_cfm(self):
        from sakuratts.backends.cpu.engine import CPUEngine
        from sakuratts.backends.cuda.engine import NVIDIAEngine
        from sakuratts.backends.directml.engine import DirectMLEngine
        from sakuratts.TTS_infer_pack.runtime import InferenceRuntime

        def configure(engine, family, **options):
            manifest = {"family": family, "dtype": "float32"}
            if family == "cfm":
                manifest.update(format=CFM_ONNX, variant="v5turbo")
            engine.manifests = {"sovits": manifest}
            engine._validate_acoustic_package()

        with patch.object(InferenceRuntime, "_prepare_model", configure):
            for engine_type, value in ((NVIDIAEngine, "auto"), (CPUEngine, "auto"), (DirectMLEngine, 256)):
                with self.subTest(backend=engine_type.name):
                    engine = engine_type("cfm", acoustic_chunk_frames=value, acoustic_session_policy="staged")
                    self.assertIsNone(engine.acoustic_chunk_frames)
                    self.assertEqual(engine.acoustic_session_policy, "staged")
            with self.assertRaisesRegex(ValueError, "acoustic_chunk_frames"):
                DirectMLEngine("vits", acoustic_chunk_frames=256)
            with self.assertRaisesRegex(ValueError, "acoustic_chunk_frames"):
                NVIDIAEngine("vits", acoustic_chunk_frames="auto")

    def test_manifest_checks_consumed_graphs_and_ignores_extra_roles(self):
        make_graphs(self.root, "float32")
        path = self.root / "manifest.json"
        raw = json.loads(path.read_text())
        raw["graphs"]["future_graph"] = {"file": "not-required.onnx"}
        path.write_text(json.dumps(raw))
        self.assertEqual(read_manifest(self.root), (raw, None))
        for key, value in (("dtype", "float64"), ("variant", "v4"), ("family", "vits")):
            path.write_text(json.dumps(dict(raw, **{key: value})))
            with self.assertRaisesRegex(ValueError, "V5 Turbo or Dev"):
                read_manifest(self.root)
        path.write_text(json.dumps(raw))
        (self.root / "vocoder.onnx").unlink()
        with self.assertRaises(FileNotFoundError):
            read_manifest(self.root)

    def test_graph_precision_mismatch_preserves_error(self):
        make_graphs(self.root, "float32")
        path = self.root / "manifest.json"
        declared = json.loads(path.read_text())
        declared["dtype"] = "float16"
        path.write_text(json.dumps(declared))
        with self.assertRaisesRegex(ValueError, "decode_encp.*FP16"):
            ORTSoVITS.load(self.root, device="cpu", allow_experimental_fp16=True)


class WorkerTests(unittest.TestCase):
    def test_single_rpc_for_all_windows_and_steps_and_separate_reference(self):
        parent = ORTProcessSoVITS.__new__(ORTProcessSoVITS)
        parent.process = SimpleNamespace(stdin=BytesIO(), stdout=BytesIO())
        codes, phones, ref = request(1050)
        output = np.ones((1, 1, 1050), np.float32)
        ref.fea_ref = ref.fea_ref.astype(np.float16)
        for data in ({"features": ref.fea_ref}, {"waveform": output}):
            write_message(parent.process.stdout, {"status": "ok", "compute_ms": 1}, data)
        parent.process.stdout.seek(0)
        np.testing.assert_array_equal(parent.encode_reference(codes, phones, ref.ge), ref.fea_ref)
        np.testing.assert_array_equal(parent.synthesize(codes, phones, ref, rng=np.random.default_rng(1),
                                      sample_steps=32, cfg_rate=1.3), output)
        wire = parent.process.stdin
        write_message(wire, {"command": "close"})
        wire.seek(0)
        model = Mock(last_transfer=None)
        model.decode_cfm.return_value = output
        model.encode_reference.return_value = ref.fea_ref
        replies = BytesIO()
        self.assertEqual(serve(model, {"status": "ready"}, wire, replies), 0)
        model.encode_reference.assert_called_once()
        model.decode_cfm.assert_called_once()
        args = model.decode_cfm.call_args.kwargs
        self.assertEqual(args["sample_steps"], 32)
        self.assertEqual(args["cfg_rate"], 1.3)
        np.testing.assert_array_equal(args["fea_ref"], ref.fea_ref)
        replies.seek(0)
        read_message(replies)
        self.assertEqual(read_message(replies)[1]["features"].dtype, np.float16)
        np.testing.assert_array_equal(read_message(replies)[1]["waveform"], output)

    def test_parent_forwards_mid_request_cancellation_and_reuses_the_worker(self):
        client, worker = socket.socketpair()
        self.addCleanup(client.close)
        self.addCleanup(worker.close)
        parent = ORTProcessSoVITS.__new__(ORTProcessSoVITS)
        parent.process = SimpleNamespace(stdin=self.enterContext(client.makefile("wb")),
                                         stdout=self.enterContext(client.makefile("rb")))
        worker_input = self.enterContext(worker.makefile("rb"))
        worker_output = self.enterContext(worker.makefile("wb"))
        started = threading.Event()
        codes, phones, ref = request()
        output = np.ones((1, 1, 4), np.float32)
        def compute(cancel_requested, **kwargs):
            if cancel_requested:
                started.set()
                while not cancel_requested():
                    time.sleep(.001)
                raise SynthesisCancelled("cfm_step")
            return output
        model = Mock(last_transfer=None)
        model.decode_cfm.side_effect = compute
        thread = threading.Thread(target=serve, args=(model, {"status": "ready"}, worker_input, worker_output))
        thread.start()
        try:
            read_message(parent.process.stdout)
            options = dict(rng=np.random.default_rng(11), sample_steps=32, cfg_rate=1.3)
            with self.assertRaisesRegex(SynthesisCancelled, "cfm_step"):
                parent.synthesize(codes, phones, ref, cancel_requested=started.is_set, **options)
            np.testing.assert_array_equal(parent.synthesize(codes, phones, ref, **options), output)
        finally:
            write_message(parent.process.stdin, {"command": "close"})
            thread.join()

    def test_callback_failure_terminates_worker_with_a_pending_reply(self):
        # The child holds stdout open. A reader that joins before cleanup will
        # have to wait for the child to exit successfully on its own.
        with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
            parent = ORTProcessSoVITS.__new__(ORTProcessSoVITS)
            parent.process = child
            error = KeyboardInterrupt("cancel callback interrupted")
            callback = Mock(side_effect=[False, error])
            with self.assertRaises(KeyboardInterrupt) as caught:
                parent._cfm_request({"command": "decode_cfm"}, {}, cancel_requested=callback)
            self.assertIs(caught.exception, error)
            self.assertIsNone(parent.process)
            self.assertNotEqual(child.returncode, 0)
            self.assertTrue(child.stdin.closed and child.stdout.closed)

    def test_worker_remains_available_after_cancel(self):
        wire, replies = BytesIO(), BytesIO()
        codes, phones, ref = request()
        metadata = {"command": "decode_cfm", "sample_steps": 32, "cfg_rate": 1.30, "seed": 77}
        tensors = dict(codes=codes, phones=phones, **vars(ref))
        model = Mock(last_transfer=None)
        with tempfile.NamedTemporaryFile() as flag:
            write_message(wire, dict(metadata, cancel_path=flag.name), tensors)
            write_message(wire, metadata, tensors)
            write_message(wire, {"command": "close"})
            wire.seek(0)

            def decode_cfm(cancel_requested, **kwargs):
                if cancel_requested and cancel_requested():
                    raise SynthesisCancelled("cfm_step")
                return np.ones((1, 1, 4), np.float32)
            model.decode_cfm.side_effect = decode_cfm
            self.assertEqual(serve(model, {"status": "ready"}, wire, replies), 0)
        replies.seek(0)
        read_message(replies)
        self.assertEqual(read_message(replies)[0], {"status": "cancelled", "stage": "cfm_step"})
        self.assertEqual(read_message(replies)[0]["status"], "ok")
