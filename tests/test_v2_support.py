"""The V2 archive has one style condition and uses the existing VITS graph interface."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from sakuratts.TTS_infer_pack.TTS import Inference
from sakuratts.TTS_infer_pack.config import read_inference_configuration
from sakuratts.TTS_infer_pack.reference import ReferenceCache
from sakuratts.diagnostics import mlx, resources
from sakuratts.model import Model
from sakuratts.module.reference_condition import BoundAcousticReference, FORMAT, PreparedReference
from test_nvidia_package_startup import fixture
from test_v5_inference import manifest as cfm_manifest


def v2_manifest():
    return {"variant": "v2", "family": "vits", "format": "sakuratts-sovits-onnx-v1", "dtype": "float32",
            "source": {"checkpoint_sha256": "sovits", "official_commit": "source"},
            "config": {"model": {"version": "v2"}, "sample_rate": 32000, "semantic_upsample_factor": 2},
            "inputs": {name: {"shape": [1, 512, 1]} for name in ("ge", "ge512")},
            "graphs": {"decode": {"file": "acoustic.onnx"}}}


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


class V2ServiceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config, frontend, front_manifest = fixture(self.root)
        front_manifest.pop("japanese_g2p")
        write_json(frontend, front_manifest)
        self.acoustic = self.root / "sovits"
        self.meta = v2_manifest()
        write_json(self.acoustic / "manifest.json", self.meta)
        config = json.loads(self.config.read_text())
        config.pop("acoustic_python")
        config["backend"] = {"preferred": "cpu"}
        write_json(self.config, config)
        self.ref = self.root / "reference"
        self.ref_meta = {"format": FORMAT, "model_family": "v2", "archive": {"file": "conditions.npz"}}
        write_json(self.ref / "manifest.json", self.ref_meta)
        self.ge = np.arange(512, dtype=np.float32).reshape(1, 512, 1)
        np.savez(self.ref / "conditions.npz", ge=self.ge, prompt_semantic=np.array([2]),
                 reference_phones=np.array([0, 1]), reference_bert=np.zeros((1024, 2), np.float32))

    def test_one_condition_serves_all_three_consumers(self):
        reference = PreparedReference.load(self.ref)
        self.assertIs(reference.ge, reference.ge512)
        self.assertFalse(reference.ge.flags.writeable)
        bound = BoundAcousticReference.from_reference(reference, self.meta)
        self.assertIs(bound.ge, bound.ge512)
        np.testing.assert_array_equal(bound.ge, self.ge)
        other = v2_manifest()
        other["config"]["model"]["version"] = "v2ProPlus"
        with self.assertRaisesRegex(ValueError, "family"):
            BoundAcousticReference.from_reference(reference, other)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "reference preparation requires PyTorch")
    def test_reference_preparer_uses_704_bins_and_never_requests_sv(self):
        import torch
        from sakuratts.prepare.prepare_resources import worker
        spec = torch.arange(1025 * 5, dtype=torch.float32).reshape(1, 1025, 5)
        ge = torch.from_numpy(self.ge)
        ref_enc = Mock(return_value=ge)
        engine = SimpleNamespace(configs=SimpleNamespace(version="v2"), precision=torch.float32,
                                 vits_model=SimpleNamespace(ref_enc=ref_enc), set_ref_audio=Mock(),
                                 prompt_cache={"refer_spec": [(spec, None)], "prompt_semantic": torch.tensor([3, 4])})
        features = self.root / "text.npz"
        np.savez(features, phones=[9], bert=np.zeros((1024, 1), np.float32), normalized="hello", prompt="hello.")
        job = {"output": str(self.root), "references": [{"audio": "audio", "text": "hello", "language": "en",
               "tone": "test", "text_features": str(features)}], "gpt": "gpt", "sovits": "s2",
               "device": "cpu", "precision": "fp32", "source_id": "src", "frontend_preflight": None,
               "source_hashes": {"gpt": "g", "s2": "s", "audio": "a"}}
        job_file = self.root / "job.json"
        write_json(job_file, job)
        module = ModuleType("module")
        module.commons = SimpleNamespace(sequence_mask=lambda lengths, size: torch.arange(size) < lengths[:, None])
        with patch.dict(sys.modules, {"module": module,
                             "TTS_infer_pack.text_segmentation_method": SimpleNamespace(splits="。")}):
            self.assertEqual(worker(job_file, session={"engine": engine}), 0)
        bins, mask = ref_enc.call_args.args
        torch.testing.assert_close(bins, spec[:, :704])
        torch.testing.assert_close(mask, torch.ones((1, 1, 5)))
        package = self.root / "references/test"
        with np.load(package / "conditions.npz") as archive:
            self.assertNotIn("ge512", archive.files)
        reference = PreparedReference.load(package)
        np.testing.assert_array_equal(reference.ge, ge.numpy())
        self.assertIs(reference.ge512, reference.ge)

    def test_diagnostics_check_v2_reference_against_both_package_formats(self):
        gpt = self.root / "gpt"
        write_json(gpt / "manifest.json", {"format": "sakuratts-gpt-fp32-v1", "dtype": "float32",
                   "architecture": "gpt-sovits-ar-postnorm-relu", "weights": {"file": "weights.npz"}})
        (gpt / "weights.npz").touch()
        (self.acoustic / "acoustic.onnx").touch()
        with patch.object(resources, "check_worker_imports", return_value={}):
            self.assertEqual(resources.check_prepared_packages(self.config)["model_family"], "v2")
        self.meta.update(format="sakuratts-sovits-decode-fp32-v1", weights={"file": "weights.npz"})
        write_json(self.acoustic / "manifest.json", self.meta)
        np.savez(self.acoustic / "weights.npz")
        self.assertEqual(mlx.check_packages(self.config)["model_family"], "v2")
        self.meta.update(variant="v2Pro")
        self.meta["config"]["model"]["version"] = "v2Pro"
        write_json(self.acoustic / "manifest.json", self.meta)
        with self.assertRaisesRegex(ValueError, "family"):
            mlx.check_packages(self.config)

    def test_cache_tracks_hubert_but_only_pro_tracks_sv(self):
        source = self.root / "GPT_SoVITS"
        hubert = source / "pretrained_models/chinese-hubert-base/weights"
        speaker = source / "pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt"
        for path in (hubert, speaker, source / "eres2net/model.py"):
            path.parent.mkdir(parents=True)
        hubert.write_bytes(b"hubert")
        runtime = SimpleNamespace(manifests={"gpt": self.meta, "sovits": self.meta},
                                  packages={"frontend": self.root / "frontend"})
        engine = SimpleNamespace(_runtime=runtime, model=Model.load(self.config))
        def identity(variant, bundle=None):
            runtime.manifests["sovits"] = dict(self.meta, variant=variant)
            cache = ReferenceCache(engine, {"official_source": str(self.root), "python": sys.executable})
            return cache._resource_identity(bundle)
        before = identity("v2")
        speaker.write_bytes(b"speaker")
        (source / "eres2net/model.py").write_bytes(b"encoder")
        self.assertEqual(before, identity("v2"))
        hubert.write_bytes(b"updated hubert")
        self.assertNotEqual(before, identity("v2"))

        manifest = self.root / "runtime/preparation/preparation-manifest.json"
        manifest.parent.mkdir(parents=True)
        prefix = "official/GPT_SoVITS/pretrained_models/"
        files = {prefix + "chinese-hubert-base/weights": {"sha256": "hubert"}}
        write_json(manifest, {"files": files})
        before = identity("v2", self.root)
        files[prefix + "sv/weights"] = {"sha256": "speaker"}
        write_json(manifest, {"files": files})
        self.assertEqual(before, identity("v2", self.root))
        files[prefix + "chinese-hubert-base/weights"]["sha256"] = "updated"
        write_json(manifest, {"files": files})
        self.assertNotEqual(before, identity("v2", self.root))
        before = identity("v2ProPlus")
        speaker.write_bytes(b"new speaker")
        self.assertNotEqual(before, identity("v2ProPlus"))

    def test_yaml_switch_weights_across_families_and_restore_failed_load(self):
        yaml = self.root / "tts.yaml"
        yaml.write_text(f"custom:\n  version: v3\n  device: cpu\nsakuratts:\n  model: {self.config}\n")
        selected, settings = read_inference_configuration(tts_config=yaml)
        self.assertEqual((selected, settings["backend"]), (str(self.config), "cpu"))
        with (patch("sakuratts.TTS_infer_pack.frontend.load_frontend"),
              patch("sakuratts.backends.cpu.onnx_gpt.ONNXCPUGPT.load"),
              patch("sakuratts.module.sovits.ORTSoVITS.load") as load):
            service = Inference(tts_config=yaml)
            self.addCleanup(service.close)
            self.assertEqual(service.info()["sample_rate"], 32000)
            for variant in ("v2ProPlus", "v5turbo", "v2"):
                package = self.root / variant
                package.mkdir()
                meta = cfm_manifest(variant) if variant == "v5turbo" else v2_manifest()
                meta["variant"] = meta["config"]["model"]["version"] = variant
                write_json(package / "manifest.json", meta)
                service.set_weights("sovits", package)
                self.assertEqual(service.references.variant, variant)
                self.assertEqual(service.info()["sample_rate"], meta["config"]["sample_rate"])
            gpt = self.root / "gpt"
            write_json(gpt / "manifest.json", {"format": "sakuratts-gpt-fp32-v1", "dtype": "float32",
                       "source": {"checkpoint_sha256": "new GPT", "official_commit": "source"}})
            service.set_weights("gpt", gpt)
            self.assertEqual(service.references.identity["gpt_checkpoint_sha256"], "new GPT")
            previous = service.references
            load.side_effect = [ValueError("bad estimator"), Mock()]
            with self.assertRaisesRegex(ValueError, "bad estimator"):
                service.set_weights("sovits", self.root / "v5turbo")
            self.assertIs(service.references, previous)
            self.assertEqual(service.references.variant, "v2")
