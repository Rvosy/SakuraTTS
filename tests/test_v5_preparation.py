"""V5 metadata, LoRA merge and graph precision at the conversion boundary."""

import json
import pickle
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np

try:
    import torch
except ImportError:
    torch = None


class V5CacheTests(unittest.TestCase):
    def test_named_profiles_publish_only_the_selected_cfm_export(self):
        from sakuratts.prepare.converter import convert_checkpoint
        from sakuratts.profiles import available_profiles, resolve_profile

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        checkpoint = root / "voice.pth"
        checkpoint.write_bytes(b"07fixture")
        source = root / "official"
        source.mkdir()

        def run(command, **_kwargs):
            output = Path(command[command.index("--output") + 1])
            if "--v5-precision" in command:
                precision = command[command.index("--v5-precision") + 1]
            else:
                precision = "fp32"
            output.mkdir()
            (output / "manifest.json").write_text(json.dumps({"family": "cfm", "precision": precision}))

        for backend, profiles in available_profiles().items():
            for profile in profiles:
                with self.subTest(backend=backend, profile=profile), patch(
                        "sakuratts.prepare.converter.run_conversion", side_effect=run) as runner:
                    output = root / (backend + "-" + profile)
                    _, options = resolve_profile(backend, profile)
                    convert_checkpoint("sovits", checkpoint, output, official_source=source,
                                       python=sys.executable, backend=backend, experimental=options)
                    precision = json.loads((output / "manifest.json").read_text())["precision"]
                    half = backend == "directml" or backend == "cuda" and profile != "fp32"
                    self.assertEqual(precision, "fp16" if half else "fp32")
                    runner.assert_called_once()

    def test_lora_header_selects_dependencies_and_keys_their_contents(self):
        from sakuratts.prepare.cache import acoustic_identity
        from sakuratts.profiles import resolve_profile

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        adapter = root / "voice.pth"
        adapter.write_bytes(b"08adapter")
        options = {"official_source": root}
        params = resolve_profile("cuda", "minimum-memory")[1]
        with self.assertRaisesRegex(FileNotFoundError, "sakuratts.v5_vocoder"):
            acoustic_identity(adapter, options, "cuda", params)
        (root / "vocoder.pth").write_bytes(b"public")
        with self.assertRaisesRegex(FileNotFoundError, "sakuratts.v5_base"):
            acoustic_identity(adapter, options, "cuda", params)
        base = root / "s2Gv5turbo.pth"
        base.write_bytes(b"base")
        first = acoustic_identity(adapter, options, "cuda", params)
        self.assertEqual((first["family"], first["variant"], first["sample_rate"], first["precision"]),
                         ("cfm", "v5turbo", 48000, "fp16"))
        self.assertEqual(acoustic_identity(adapter, options, "cuda", {**params, "acoustic_chunk_frames": 0}), first)
        base.write_bytes(b"changed")
        second = acoustic_identity(adapter, options, "cuda", params)
        self.assertNotEqual(first["v5_base"], second["v5_base"])
        override = root / "custom.pth"
        override.write_bytes(b"new vocoder")
        third = acoustic_identity(adapter, dict(options, v5_vocoder=override), "cuda", params)
        self.assertNotEqual(first["v5_vocoder"], third["v5_vocoder"])


@unittest.skipIf(torch is None, "PyTorch conversion extra")
class V5CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        upstream = self.root / "GPT_SoVITS/module/models_v5.py"
        upstream.parent.mkdir(parents=True)
        upstream.touch()
        from sakuratts.prepare.sovits_checkpoint import load_checkpoint
        self.load = load_checkpoint
        self.process = ModuleType("process_ckpt")
        self.models = ModuleType("module.models")
        self.models.SynthesizerTrn = Mock()

        class Tiny(torch.nn.Module):
            def __init__(self, *_args, **_kwargs):
                super().__init__()
                self.cfm = torch.nn.Linear(2, 2, bias=False)

        self.models.SynthesizerTrnV3 = Tiny
        self.config = {"data": {"n_speakers": 1, "hop_length": 320, "filter_length": 2048},
                       "train": {"segment_size": 6400}, "model": {"version": "v5dev"}}
        modules = {"process_ckpt": self.process, "module": ModuleType("module"), "module.models": self.models}
        self.enterContext(patch.dict(sys.modules, modules))
        self.enterContext(patch.object(sys, "path", sys.path.copy()))
        self.enterContext(patch.object(sys, "dont_write_bytecode", sys.dont_write_bytecode))

    def test_full_pk_finetune_uses_config_when_upstream_guesses_from_size(self):
        from sakuratts.prepare.v5_resources import v5_identity
        checkpoint = self.root / "renamed.pth"
        weight = torch.randn(2, 2)
        data = {"config": self.config, "weight": {"cfm.weight": weight}}
        torch.save(data, checkpoint)
        self.process.get_sovits_version_from_path_fast = Mock(return_value=("v1", "v1", False))
        self.process.load_sovits_new = Mock(return_value=data)
        self.assertEqual(v5_identity(checkpoint), ("v5dev", False))
        loaded = self.load(checkpoint, self.root)
        self.assertEqual(loaded.model_config["version"], "v5dev")
        torch.testing.assert_close(loaded.model.cfm.weight, weight)

    def test_root_pickle_identifies_v5_without_the_upstream_classifier(self):
        from sakuratts.prepare.v5_resources import checkpoint_family
        checkpoint = self.root / "voice.pth"
        with zipfile.ZipFile(checkpoint, "w") as archive:
            archive.writestr("data.pkl", pickle.dumps({"config": self.config}))
        self.process.get_sovits_version_from_path_fast = Mock()
        self.assertEqual(checkpoint_family(checkpoint, self.root), ("v5dev", False))
        self.process.get_sovits_version_from_path_fast.assert_not_called()

    def test_legacy_preparation_explains_how_to_supply_v5_source(self):
        (self.root / "GPT_SoVITS/module/models_v5.py").unlink()
        adapter = self.root / "voice.pth"
        adapter.write_bytes(b"07adapter")
        self.process.get_sovits_version_from_path_fast = Mock(side_effect=KeyError(b"07"))
        self.process.load_sovits_new = Mock()
        with self.assertRaisesRegex(FileNotFoundError, "--official-source"):
            self.load(adapter, self.root)
        self.process.get_sovits_version_from_path_fast.assert_not_called()

    def test_unknown_fields_do_not_reclassify_a_full_checkpoint(self):
        from sakuratts.prepare.v5_resources import v5_identity
        checkpoint = self.root / "custom.pth"
        torch.save({"config": {"model": {"version": "v2Pro"}, "notes": "v5dev"}}, checkpoint)
        self.assertIsNone(v5_identity(checkpoint))

    def test_lora_is_loaded_over_the_base_then_merged_into_plain_inference_weights(self):
        class Adapter(torch.nn.Module):
            def __init__(self, base):
                super().__init__()
                self.base = base
                self.lora_delta = torch.nn.Parameter(torch.zeros_like(base.weight))

            def merge_and_unload(self):
                with torch.no_grad():
                    self.base.weight.add_(self.lora_delta)
                return self.base

        peft = ModuleType("peft")
        peft.LoraConfig = Mock()
        peft.get_peft_model = lambda cfm, _config: Adapter(cfm)
        self.enterContext(patch.dict(sys.modules, {"peft": peft}))
        base = self.root / "s2Gv5dev.pth"
        base_weight = torch.randn(2, 2)
        delta = torch.randn(2, 2)
        base.write_bytes(b"base")
        checkpoint = self.root / "adapter.pth"
        checkpoint.write_bytes(b"07adapter")
        self.process.get_sovits_version_from_path_fast = Mock(return_value=("v2", "v5dev", True))
        self.process.load_sovits_new = lambda path: (
            {"config": self.config, "weight": {"cfm.lora_delta": delta}, "lora_rank": 2}
            if path == str(checkpoint) else {"weight": {"cfm.weight": base_weight}})
        loaded = self.load(checkpoint, self.root)
        self.assertEqual(loaded.base_path, base)
        self.assertEqual(list(loaded.model.state_dict()), ["cfm.weight"])
        torch.testing.assert_close(loaded.model.cfm.weight, base_weight + delta)
        peft.LoraConfig.assert_called_once_with(target_modules=["to_k", "to_q", "to_v", "to_out.0"],
                                                r=2, lora_alpha=2, init_lora_weights=True)


@unittest.skipIf(torch is None, "PyTorch conversion extra")
class V5ExportTests(unittest.TestCase):
    def test_export_attention_rotates_before_splitting_heads_and_matches_torch_sdpa(self):
        from torch.nn.functional import scaled_dot_product_attention
        from x_transformers.x_transformers import apply_rotary_pos_emb
        from sakuratts.prepare.export_v5_onnx import unpadded_attention

        nn = torch.nn
        attn = SimpleNamespace(to_q=nn.Linear(16, 16), to_k=nn.Linear(16, 16), to_v=nn.Linear(16, 16),
                               to_out=[nn.Linear(16, 16)], inner_dim=16, heads=2)
        x = torch.randn(1, 12, 16)
        rope = torch.randn(1, 12, 8)
        def split(value):
            return value.reshape(1, 12, 2, 8).transpose(1, 2)
        q = split(apply_rotary_pos_emb(attn.to_q(x), rope))
        k = split(apply_rotary_pos_emb(attn.to_k(x), rope))
        values = scaled_dot_product_attention(q, k, split(attn.to_v(x))).transpose(1, 2)
        torch.testing.assert_close(unpadded_attention(attn, x, None, (rope, 1.0)),
                                   attn.to_out[0](values.reshape(1, 12, 16)))


    def test_three_exported_graphs_run_with_dynamic_lengths_and_native_float_boundaries(self):
        import onnx
        import onnxruntime as ort
        from sakuratts.prepare.export_v5_onnx import export

        nn = torch.nn
        class Encoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.text_embedding = nn.Embedding(8, 8)

            def forward(self, quantized, lengths, phones, phone_lengths, ge):
                return (quantized + self.text_embedding(phones).mean(1)[:, :, None] + ge,)

        class WN(nn.Module):
            def forward(self, x, lengths, ge):
                return (x,)

        class Input(nn.Module):
            def __init__(self):
                super().__init__()
                self.project = nn.Linear(712, 8)

            def forward(self, x, prompt, text):
                return self.project(torch.cat((x, prompt, text), dim=2))

        class DiT(nn.Module):
            def __init__(self):
                super().__init__()
                self.time_embed = nn.Module()
                self.time_embed.time_embed = SimpleNamespace(dim=8)
                self.time_embed.time_mlp = nn.Linear(8, 8)
                self.rotary_embed = SimpleNamespace(forward_from_seq_len=lambda n: (torch.zeros(1, n, 8), 1))
                self.text_embed = nn.Module()
                self.text_embed.register_buffer("freqs_cis", torch.zeros(1000, 512))
                self.text_embed.text_blocks = nn.Identity()
                self.input_embed = Input()
                self.transformer_blocks = nn.ModuleList()
                self.proj = nn.Linear(8, 100)

            def head(self, x, time):
                return self.proj(x + time[:, None, :])

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "voice.pth"
        path.write_bytes(b"fixture")
        source_tts = root / "GPT_SoVITS/TTS_infer_pack/TTS.py"
        source_tts.parent.mkdir(parents=True)
        source_tts.write_text("fixture")
        (root / "LICENSE").write_text("fixture")
        for precision, dtype in (("fp32", np.float32), ("fp16", np.float16)):
            with self.subTest(precision=precision):
                model = SimpleNamespace(gin_channels=8, enc_p=Encoder(), wns1=WN(), bridge=nn.Conv1d(8, 512, 1),
                                        cfm=SimpleNamespace(estimator=DiT()), quantizer=SimpleNamespace(
                    vq=SimpleNamespace(layers=[SimpleNamespace(_codebook=SimpleNamespace(embed=torch.randn(17, 8)))])))
                destination = root / precision
                vocoder = nn.ConvTranspose1d(100, 1, 4, stride=2, padding=1)
                vocoder.source_path = root / "public-vocoder.pth"
                vocoder.source_path.write_bytes(b"public fixture")
                export(SimpleNamespace(model=model, model_config={"version": "v5turbo"}, base_path=None),
                       vocoder, destination, checkpoint=path, source=root, precision=precision)
                manifest = json.loads((destination / "manifest.json").read_text())
                self.assertEqual(manifest["dtype"], np.dtype(dtype).name)
                for role, feeds, expected in (
                    ("decode_encp", dict(codes=np.zeros((1, 1, 3), np.int64), phones=np.zeros((1, 2), np.int64),
                                         ge=np.ones((1, 8, 1), dtype)), (1, 512, 12)),
                    ("estimator", dict(x=np.ones((1, 100, 9), dtype), prompt=np.ones((1, 100, 9), dtype),
                                       features=np.ones((1, 512, 9), dtype), time=np.array([.5], dtype)), (1, 100, 9)),
                    ("vocoder", dict(mel=np.ones((1, 100, 9), dtype)), (1, 1, 18))):
                    graph = destination / manifest["graphs"][role]["file"]
                    if precision == "fp16":
                        exported = onnx.load(graph).graph
                        self.assertTrue(all(t.data_type != onnx.TensorProto.FLOAT for t in exported.initializer))
                        if role == "vocoder":
                            self.assertNotIn("ConvTranspose", [node.op_type for node in exported.node])
                    options = ort.SessionOptions()
                    options.intra_op_num_threads = 1
                    session = ort.InferenceSession(str(graph), options, providers=["CPUExecutionProvider"])
                    actual, = session.run(None, feeds)
                    self.assertEqual((actual.dtype, actual.shape), (dtype, expected))
                    self.assertTrue(np.isfinite(actual).all())
