"""Small native CFM networks with the upstream parameter names and layouts."""

import json
from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np


def tiny_package(directory):
    rng = np.random.default_rng(731)
    modules = {}

    def values(shape):
        return rng.normal(0, 0.15, shape).astype(np.float32)

    def conv(weights, name, out, inp, kernel=1, *, stride=1, transpose=False, dilation=1):
        weights[name + ".weight"] = values((inp, out, kernel) if transpose else (out, inp, kernel))
        weights[name + ".bias"] = values((out,))
        modules[name] = {"type": "ConvTranspose1d" if transpose else "Conv1d",
                         "kernel_size": [kernel], "stride": [stride], "groups": 1,
                         "padding": [(kernel - stride) // 2 if transpose else dilation * (kernel - 1) // 2],
                         "dilation": [dilation], "output_padding": [0]}

    encoder = {"quantizer.vq.layers.0._codebook.embed": values((8, 4)),
               "enc_p.text_embedding.weight": values((8, 4))}
    for name in ("enc_p.ssl_proj", "enc_p.mrte.c_pre", "enc_p.mrte.text_pre",
                 "enc_p.mrte.c_post", "bridge.0", "wns1.pre", "wns1.proj"):
        conv(encoder, name, 4, 4)
    prefix = "enc_p.mrte.cross_attention"
    modules[prefix] = {"type": "MultiHeadAttention", "block_length": None, "proximal_bias": False,
                       "n_heads": 2, "channels": 4, "window_size": None}
    for suffix in ("q", "k", "v", "o"):
        conv(encoder, prefix + ".conv_" + suffix, 4, 4)
    conv(encoder, "wns1.enc.cond_layer", 8, 4)
    conv(encoder, "wns1.enc.in_layers.0", 8, 4, 3)
    conv(encoder, "wns1.enc.res_skip_layers.0", 4, 4)

    dit = {"rotary_embed.inv_freq": np.power(10000., -np.arange(0, 8, 2) / 8).astype(np.float32)}

    def linear(name, out, inp):
        dit[name + ".weight"] = values((out, inp))
        dit[name + ".bias"] = values((out,))

    linear("time_embed.time_mlp.0", 16, 256)
    linear("time_embed.time_mlp.2", 16, 16)
    text = "text_embed.text_blocks.0."
    dit[text + "dwconv.weight"], dit[text + "dwconv.bias"] = values((4, 1, 7)), values((4,))
    dit[text + "norm.weight"], dit[text + "norm.bias"] = values((4,)), values((4,))
    linear(text + "pwconv1", 8, 4)
    dit[text + "grn.gamma"], dit[text + "grn.beta"] = values((1, 1, 8)), values((1, 1, 8))
    linear(text + "pwconv2", 4, 8)
    linear("input_embed.proj", 16, 8)
    for i in (0, 2):
        name = f"input_embed.conv_pos_embed.conv1d.{i}"
        dit[name + ".weight"], dit[name + ".bias"] = values((16, 1, 31)), values((16,))
    block = "transformer_blocks.0."
    linear(block + "attn_norm.linear", 96, 16)
    for part in ("q", "k", "v", "out.0"):
        linear(block + "attn.to_" + part, 16, 16)
    linear(block + "ff.ff.0.0", 32, 16)
    linear(block + "ff.ff.2", 16, 32)
    linear("norm_out.linear", 32, 16)
    linear("proj_out", 2, 16)

    vocoder = {}
    conv(vocoder, "dec.conv_pre", 4, 2, 7)
    conv(vocoder, "dec.ups.0", 2, 4, 4, stride=2, transpose=True)
    for i, dilation in enumerate((1, 3, 5)):
        conv(vocoder, f"dec.resblocks.0.convs1.{i}", 2, 2, 3, dilation=dilation)
        conv(vocoder, f"dec.resblocks.0.convs2.{i}", 2, 2, 3)
    conv(vocoder, "dec.conv_post", 1, 2, 7)

    components = {"decode_encp": "decode_encp.npz", "estimator": "estimator.npz", "vocoder": "vocoder.npz"}
    for name, weights in zip(components.values(), (encoder, dit, vocoder)):
        np.savez(directory / name, **weights)
    manifest = {
        "format": "sakuratts-cfm-mlx-v1", "family": "cfm", "variant": "v5dev",
        "dtype": "float32", "components": components, "config": {
            "model": {"version": "v5dev", "n_layers": 0, "inter_channels": 4}, "sample_rate": 48000},
        "modules": modules, "condition_encoder": {"wn_layers": 1},
        "estimator": {"depth": 1, "text_layers": 1, "heads": 2, "position_groups": 16},
        "vocoder": {"resblock_kernel_sizes": [3], "resblock_dilation_sizes": [[1, 3, 5]],
                    "upsample_rates": [2], "resblock": "1"}}
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


class MLXProfileTests(unittest.TestCase):
    def test_cfm_uses_its_own_windows_in_each_profile(self):
        from sakuratts.backends.mlx.engine import MLXEngine
        from sakuratts.profiles import resolve_profile

        manifest = {"family": "cfm", "variant": "v5dev", "dtype": "float32",
                    "format": "sakuratts-cfm-mlx-v1", "config": {"model": {"version": "v5dev"}}}

        def configure(engine, model, **options):
            engine.manifests = {"sovits": manifest}
            engine._validate_acoustic_package()

        with (
            patch("sakuratts.backends.mlx.engine._load_mlx"),
            patch.object(MLXEngine, "_prepare_model", configure),
        ):
            for profile, session in (("fp32", "resident"), ("low-memory", "resident"), ("minimum-memory", "staged")):
                with self.subTest(profile=profile):
                    _, options = resolve_profile("mlx", profile, {"acoustic_chunk_frames": 256})
                    engine = MLXEngine(None, **options)
                    self.assertIsNone(engine.acoustic_chunk_frames)
                    self.assertEqual(engine.acoustic_session_policy, session)


class NativeV5Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Failed Metal initialization leaves native nanobind registrations in
        # the process. Probe separately so other optional MLX importers can run.
        check = subprocess.run([sys.executable, "-c",
            "import mlx.core as mx; raise SystemExit(0 if mx.metal.is_available() else 1)"],
            capture_output=True, text=True)
        if check.returncode:
            raise unittest.SkipTest(check.stderr.strip() or "requires Apple Metal")

    def setUp(self):
        from sakuratts.backends.mlx.cfm import MLXCFM
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.manifest = tiny_package(self.directory)
        self.model = MLXCFM(self.directory, self.manifest, session_policy="staged")
        self.addCleanup(self.model.close)
        self.codes = np.array([[[1, 3, 2]]])
        self.phones = np.array([[4, 1]])
        self.ge = np.linspace(-.5, .5, 4, dtype=np.float32).reshape(1, 4, 1)

    def test_dit_matches_pinned_upstream(self):
        import mlx.core as mx
        rng = np.random.default_rng(84)
        x, prompt, features = (mx.array(rng.standard_normal((1, width, 4), dtype=np.float32))
                               for width in (2, 2, 4))
        sampler = self.model._load("estimator").sampler()
        actual = np.array(sampler(x, prompt, features, mx.array([0.375])))
        # GPT-SoVITS 6d51ffce DiT, populated with the same FP32 weights.
        expected = [[[0.65538788, -1.40426314, -0.25630596, 0.22161153],
                     [-0.46707332, 0.61193341, 0.49477690, -0.09641614]]]
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)

    def test_sampler_distinguishes_temporary_prompts_for_one_window(self):
        import mlx.core as mx
        dit = self.model._load("estimator")
        sample = dit.sampler()
        x = mx.zeros((1, 2, 4))
        features = mx.zeros((1, 4, 4))
        time = mx.array([0.375])
        prompt = mx.zeros_like(x)
        first_prompt = weakref.ref(prompt)
        first = np.array(sample(x, prompt, features, time))
        del prompt
        second = np.array(sample(x, mx.ones_like(x), features, time))
        expected = np.array(dit.sampler()(x, mx.ones_like(x), features, time))
        self.assertFalse(np.allclose(first, expected))
        np.testing.assert_array_equal(second, expected)
        # The address of the first projection's key stays occupied for this window.
        self.assertIsNotNone(first_prompt())

    def test_vits_stages_release_latent_weights_before_vocoder(self):
        import mlx.core as mx
        from sakuratts.backends.mlx import sovits

        model = sovits.MLXSoVITS.staged(self.directory, {"config": {"sample_rate": 32000}})
        self.addCleanup(model.close)
        hidden = mx.ones((1, 1, 4))
        encoder = SimpleNamespace(encode=lambda *args, **kw: (hidden, mx.zeros_like(hidden), hidden))
        flow = SimpleNamespace(reverse=lambda latent, *args: latent + 1)

        def load_decoder(source):
            self.assertIsNone(model.encoder)
            self.assertIsNone(model.flow)
            return SimpleNamespace(decode=lambda latent, ge: latent)

        with (
            patch.object(sovits.SoVITSPackage, "open", side_effect=lambda path: nullcontext(object())),
            patch.object(sovits.MLXSoVITSEncoder, "from_package", return_value=encoder),
            patch.object(sovits.MLXSoVITSFlow, "from_package", return_value=flow),
            patch.object(sovits.MLXSoVITSDecoder, "from_package", side_effect=load_decoder),
        ):
            wave = model.decode(self.codes, self.phones, self.ge, self.ge, mx.zeros_like(hidden))
            np.testing.assert_array_equal(np.array(wave), np.full((1, 1, 4), 2.))
            self.assertIsNone(model.decoder)

    def test_native_windowed_synthesis_releases_each_stage(self):
        from sakuratts.backends.mlx.cfm import MLXCFM
        from sakuratts.runtime.cancellation import SynthesisCancelled

        fea_ref = self.model.encode_reference(self.codes, self.phones, self.ge)
        self.assertEqual(fea_ref.shape, (1, 4, 12))
        ref = SimpleNamespace(fea_ref=fea_ref, mel_ref=np.ones((1, 2, 10), np.float32), ge=self.ge)
        codes = np.tile(self.codes, (1, 1, 54))  # 648 frames cross a V5 window boundary.
        loaded, stages = [], []
        load = self.model._load

        def observe(role):
            self.assertTrue(all(previous() is None for previous in loaded))
            component = load(role)
            loaded.append(weakref.ref(component))
            stages.append(role)
            return component

        def synth(model, cancel=None):
            return model.synthesize(codes, self.phones, ref, rng=np.random.default_rng(809),
                                    sample_steps=2, cfg_rate=1.3, cancel_requested=cancel)

        with patch.object(self.model, "_load", side_effect=observe):
            actual = synth(self.model)
        self.assertEqual(stages, ["decode_encp", "estimator", "vocoder"])
        self.assertTrue(all(previous() is None for previous in loaded))
        self.assertEqual(actual.shape, (1, 1, 1296))
        resident = MLXCFM(self.directory, self.manifest, session_policy="resident")
        self.addCleanup(resident.close)
        np.testing.assert_array_equal(actual, synth(resident))
        with self.assertRaises(SynthesisCancelled):
            synth(self.model, lambda: True)
