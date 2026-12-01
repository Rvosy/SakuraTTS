"""Native V5 condition encoding, flow matching and HiFi-GAN synthesis."""

from pathlib import Path

import mlx.core as mx
import numpy as np

from sakuratts.runtime.cancellation import check_cancelled
from sakuratts.module.cfm import denormalize_mel, noise_seed, synthesize_mel

from .decoder import MLXSoVITSDecoder, leaky_relu
from .dit import MLXDiT
from .encoder import MLXSoVITSEncoder
from .flow import wavenet


def _discard_stage(name, value):
    pass


class MLXConditionEncoder(MLXSoVITSEncoder):
    def __call__(self, codes, phones, ge):
        hidden, _ = self.hidden(codes, phones, ge, _discard_stage)
        x = mx.repeat(leaky_relu(self.conv(hidden, "bridge.0"), 0.01), 2, axis=1)
        x = self.conv(x, "wns1.pre")
        mask = mx.ones((1, x.shape[1], 1), dtype=x.dtype)
        x = wavenet(self.conv, x, mask, mx.array(ge).transpose(0, 2, 1),
                    "wns1.enc", self.manifest["condition_encoder"]["wn_layers"])
        return self.conv(x, "wns1.proj").transpose(0, 2, 1)


class MLXVocoder(MLXSoVITSDecoder):
    def __init__(self, manifest, weights):
        super().__init__({"modules": manifest["modules"], "weight_norm": {},
                          "config": {"model": manifest["vocoder"]}}, weights)

    def __call__(self, mel):
        return self.generate(self.conv(mel.transpose(0, 2, 1), "dec.conv_pre"), _discard_stage)


class MLXCFM:
    sample_rate = 48000
    _classes = {"decode_encp": MLXConditionEncoder, "estimator": MLXDiT, "vocoder": MLXVocoder}

    def __init__(self, package, manifest, *, session_policy):
        self.package, self.manifest = Path(package), manifest
        self.session_policy = session_policy
        self.components = {}
        if session_policy == "resident":
            self.components = {name: self._load(name) for name in self._classes}

    def _load(self, name):
        with np.load(self.package / self.manifest["components"][name], allow_pickle=False) as archive:
            weights = {key: mx.array(archive[key]) for key in archive.files}
        mx.eval(*weights.values())
        return self._classes[name](self.manifest, weights)

    def verify_stages(self):
        if self.session_policy == "staged":
            with mx.stream(mx.gpu):
                for name in self._classes:
                    self._load(name)
                    mx.clear_cache()

    def _run(self, name, operation):
        if self.session_policy == "resident":
            value = operation(self.components[name])
            mx.eval(value)
            return value
        component = self._load(name)
        try:
            value = operation(component)
            mx.eval(value)
            return value
        finally:
            del component
            mx.clear_cache()

    def encode_reference(self, prompt_semantic, phones, ge):
        with mx.stream(mx.gpu):
            return np.asarray(self._run("decode_encp", lambda encoder: encoder(prompt_semantic, phones, ge)))

    def synthesize(self, semantic, phones, reference, *, rng, sample_steps, cfg_rate, cancel_requested=None):
        with mx.stream(mx.gpu):
            check_cancelled(cancel_requested, "before_condition_encoder")
            target = self._run("decode_encp", lambda encoder: encoder(semantic, phones, reference.ge))
            generator = np.random.default_rng(noise_seed(rng))

            def sample(estimator):
                return synthesize_mel(mx.array(reference.fea_ref), target, mx.array(reference.mel_ref),
                                     sample_steps=sample_steps, cfg_rate=cfg_rate, estimate=estimator.sampler(),
                                     noise=lambda shape: mx.array(generator.standard_normal(shape, dtype=np.float32)),
                                     xp=mx, cancel_requested=cancel_requested)

            mel = self._run("estimator", sample)
            check_cancelled(cancel_requested, "before_vocoder")
            return np.asarray(self._run("vocoder", lambda vocoder: vocoder(denormalize_mel(mel))))

    def close(self):
        self.components.clear()
        mx.synchronize(mx.gpu)
        mx.clear_cache()
