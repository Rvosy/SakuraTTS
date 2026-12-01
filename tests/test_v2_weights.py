"""Offline real-weight replay. Set SAKURATTS_V2_SOURCE and SAKURATTS_V2_S2
to an upstream checkout and V2 .pth; SAKURATTS_V2_S1 selects a GPT .ckpt.
"""
import io
import json
import os
import shutil
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import closing

import numpy as np

from sakuratts.module.reference_condition import PreparedReference
from sakuratts.module.sovits import INPUT_NAMES, ORTSoVITS


@unittest.skipUnless(os.getenv("SAKURATTS_V2_SOURCE") and os.getenv("SAKURATTS_V2_S2"),
                     "requires upstream GPT-SoVITS source and a V2 checkpoint")
class V2WeightTests(unittest.TestCase):
    @classmethod
    def export(cls, script, checkpoint, package):
        # Match the isolated preparation interpreter used by public conversion.
        path = Path(__file__).resolve().parents[1] / "sakuratts/prepare" / script
        subprocess.run([sys.executable, "-I", "-B", str(path), "--checkpoint", str(checkpoint),
                        "--official-source", str(cls.source), "--output", str(package)], cwd=cls.root, check=True)

    @classmethod
    def setUpClass(cls):
        cls.source = Path(os.environ["SAKURATTS_V2_SOURCE"]).resolve()
        cls.checkpoint = Path(os.environ["SAKURATTS_V2_S2"]).resolve()
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.package = cls.root / "onnx"
        cls.export("export_sovits_onnx.py", cls.checkpoint, cls.package)
        with np.load(cls.package / "validation-2.npz") as data:
            cls.inputs = tuple(data[name] for name in INPUT_NAMES[:-1])
            cls.wave = data["expected_waveform"]

    def test_v2_decode_over_private_worker_protocol(self):
        from sakuratts.runtime.ort_worker import serve
        from sakuratts.runtime.protocol import read_message, write_message
        incoming, outgoing = io.BytesIO(), io.BytesIO()
        write_message(incoming, {"command": "decode", "noise_scale": .5, "speed": 1.},
                      dict(zip(INPUT_NAMES[:-1], self.inputs)))
        write_message(incoming, {"command": "close"})
        incoming.seek(0)
        self.assertEqual(serve(ORTSoVITS.load(self.package, device="cpu"), {"status": "ready"},
                               incoming, outgoing), 0)
        outgoing.seek(0)
        read_message(outgoing)
        status, arrays = read_message(outgoing)
        self.assertEqual(status["status"], "ok")
        np.testing.assert_allclose(arrays["waveform"], self.wave, atol=1e-4, rtol=1e-5)

    def test_whole_and_staged_fp32(self):
        from sakuratts.prepare.export_sovits_chunks import prepare
        package = self.root / "chunks"
        prepare(self.package, package, precision="fp32")
        for path, options in ((self.package, {}), (package, dict(acoustic_chunk_frames=4)),
                              (package, dict(acoustic_chunk_frames=4, acoustic_session_policy="staged"))):
            with self.subTest(path=path.name, options=options), closing(ORTSoVITS.load(path, device="cpu", **options)) as model:
                waveform = model.decode(*self.inputs)
                self.assertEqual(model.sample_rate, 32000)
                np.testing.assert_allclose(waveform, self.wave, atol=1e-4, rtol=1e-5)
                if options.get("acoustic_session_policy") == "staged":
                    self.assertIsNone(model.session)
                    self.assertIsNone(model.vocoder_session)

    def test_fp16_directml_graph_and_cuda_polyphase_chunks(self):
        from sakuratts.prepare.export_sovits_chunks import prepare
        from sakuratts.prepare.acoustic_precision import waveform_metrics
        from sakuratts.prepare.export_sovits_fp16 import convert
        whole, chunked = self.root / "directml", self.root / "cuda"
        convert(self.package, whole)
        manifest = prepare(self.package, chunked, precision="fp16")
        self.assertEqual(manifest["precision"]["conv_transpose_lowering_method"], "polyphase")
        # Execute lowered FP16 graphs on the CPU EP so driver coverage stays explicit.
        for path, options in ((whole, {}), (chunked, dict(acoustic_chunk_frames=4, acoustic_session_policy="staged"))):
            with self.subTest(path=path.name), closing(ORTSoVITS.load(
                    path, device="cpu", allow_experimental_fp16=True, **options)) as model:
                wave = model.decode(*self.inputs)
                self.assertEqual(wave.shape, self.wave.shape)
                self.assertTrue(np.isfinite(wave).all())
                metrics = waveform_metrics(wave, self.wave)
                self.assertTrue(metrics["passed"], metrics)
                if path == chunked:
                    # Isolate chunking error from the FP32-to-FP16 precision change.
                    with closing(ORTSoVITS.load(chunked, device="cpu", allow_experimental_fp16=True,
                                               acoustic_chunk_frames=0)) as full:
                        np.testing.assert_allclose(wave, full.decode(*self.inputs), atol=.005, rtol=0.)

    def test_native_mlx_reference_projection_and_staged(self):
        try:
            import mlx.core
        except ImportError as exc:
            self.skipTest(str(exc))
        from sakuratts.backends.mlx.sovits import MLXSoVITS
        package = self.root / "mlx"
        # Upstream also accepts a two-byte version tag in place of the PK header.
        tagged = self.root / "tagged.pth"
        with self.checkpoint.open("rb") as source, tagged.open("wb") as target:
            source.read(2)
            target.write(b"01")
            shutil.copyfileobj(source, target)
        self.export("convert_sovits_mlx.py", tagged, package)
        meta = json.loads((package / "manifest.json").read_text())
        ge = self.inputs[2]
        np.testing.assert_array_equal(ge, self.inputs[3])
        reference = PreparedReference({"model_family": "v2"}, None, np.array([1]), None, ge, ge)
        for policy in ("resident", "bound", "staged"):
            model = (MLXSoVITS.staged(package, meta) if policy == "staged" else
                     MLXSoVITS.load(package, device="gpu", encoder_device="cpu",
                                    reference=reference if policy == "bound" else None))
            with self.subTest(policy=policy), closing(model):
                wave = np.array(model.decode(*self.inputs))
                np.testing.assert_allclose(wave, self.wave, atol=1e-4, rtol=1e-5)
                if policy == "bound":
                    model.bound_reference.validate_reference(reference)
                if policy == "staged":
                    self.assertIsNone(model.encoder)
                    self.assertIsNone(model.decoder)

    @unittest.skipUnless(os.getenv("SAKURATTS_V2_S1"), "requires V2 GPT checkpoint")
    def test_gpt_checkpoint(self):
        package = self.root / "gpt"
        self.export("convert_gpt.py", Path(os.environ["SAKURATTS_V2_S1"]).resolve(), package)
        manifest = json.loads((package / "manifest.json").read_text())
        self.assertEqual(manifest["config"]["vocab_size"], 1025)
