"""GPT-SoVITS 6d51ffce CFM velocity estimator on MLX (MIT)."""

import math

import mlx.core as mx
from mlx import nn


def modulate(x, scale, shift):
    return mx.fast.layer_norm(x, None, None, 1e-6) * (1 + scale) + shift


class MLXDiT:
    def __init__(self, manifest, weights):
        self.config = manifest["estimator"]
        self.weights = weights

    def linear(self, x, name):
        return mx.addmm(self.weights[name + ".bias"], x, self.weights[name + ".weight"].T)

    def conv(self, x, name, groups):
        weight = self.weights[name + ".weight"].transpose(0, 2, 1)
        return mx.conv1d(x, weight, padding=weight.shape[1] // 2, groups=groups) + self.weights[name + ".bias"]

    def text_embedding(self, features):
        text = features.transpose(0, 2, 1)
        frames, width = text.shape[1:]
        freqs = mx.exp(mx.arange(0, width, 2) * (-math.log(10000) / width))
        angles = mx.arange(frames)[:, None] * freqs
        text = text + mx.concatenate((mx.cos(angles), mx.sin(angles)), axis=-1)
        for i in range(self.config["text_layers"]):
            prefix = f"text_embed.text_blocks.{i}."
            hidden = self.conv(text, prefix + "dwconv", width)
            hidden = mx.fast.layer_norm(hidden, self.weights[prefix + "norm.weight"],
                                        self.weights[prefix + "norm.bias"], 1e-6)
            hidden = nn.gelu(self.linear(hidden, prefix + "pwconv1"))
            magnitude = mx.sqrt(mx.sum(hidden * hidden, axis=1, keepdims=True))
            response = magnitude / (mx.mean(magnitude, axis=-1, keepdims=True) + 1e-6)
            hidden = self.weights[prefix + "grn.gamma"] * (hidden * response) + self.weights[prefix + "grn.beta"] + hidden
            text = text + self.linear(hidden, prefix + "pwconv2")
        return text

    def time_embedding(self, time):
        half = self.weights["time_embed.time_mlp.0.weight"].shape[1] // 2
        freqs = mx.exp(mx.arange(half) * (-math.log(10000) / (half - 1)))
        angles = mx.array(time).reshape(-1, 1) * 1000 * freqs
        emb = mx.concatenate((mx.sin(angles), mx.cos(angles)), axis=-1)
        emb = nn.silu(self.linear(emb, "time_embed.time_mlp.0"))
        return nn.silu(self.linear(emb, "time_embed.time_mlp.2"))[:, None, :]

    def attention(self, hidden, prefix, freqs):
        def project(suffix, rotary):
            value = self.linear(hidden, prefix + ".to_" + suffix)
            if rotary:
                # Upstream applies RoPE before the head split, to the first
                # dim_head channels of the complete projection.
                value = mx.fast.rope(value, 2 * freqs.size, traditional=True,
                                     base=None, freqs=freqs, scale=1.0, offset=0)
            batch, frames, _ = value.shape
            return value.reshape(batch, frames, self.config["heads"], -1).transpose(0, 2, 1, 3)

        q, k, v = project("q", True), project("k", True), project("v", False)
        result = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5)
        result = result.transpose(0, 2, 1, 3).reshape(hidden.shape)
        return self.linear(result, prefix + ".to_out.0")

    def sampler(self):
        """Cache static text and conditional projections for one request window."""
        current_features = None
        text = None
        projections = []
        freqs = 1 / self.weights["rotary_embed.inv_freq"]

        def estimate(x, prompt, features, time):
            nonlocal current_features, text
            if features is not current_features:
                current_features = features
                text = self.text_embedding(features)
                projections.clear()
            channels = x.shape[1]
            weight = self.weights["input_embed.proj.weight"]
            for cached_prompt, projected in projections:
                if prompt is cached_prompt:
                    break
            else:
                cond = mx.concatenate((prompt.transpose(0, 2, 1), text), axis=-1)
                projected = mx.addmm(self.weights["input_embed.proj.bias"], cond, weight[:, channels:].T)
                projections.append((prompt, projected))
            x = (x.transpose(0, 2, 1) @ weight[:, :channels].T) + projected
            position = x
            for i in (0, 2):
                position = nn.mish(self.conv(position, f"input_embed.conv_pos_embed.conv1d.{i}",
                                             self.config["position_groups"]))
            x = x + position
            t = self.time_embedding(time)
            for i in range(self.config["depth"]):
                block = f"transformer_blocks.{i}"
                shift, scale, gate, ff_shift, ff_scale, ff_gate = mx.split(
                    self.linear(t, block + ".attn_norm.linear"), 6, axis=-1)
                attended = self.attention(modulate(x, scale, shift), block + ".attn", freqs)
                x = x + gate * attended
                hidden = self.linear(modulate(x, ff_scale, ff_shift), block + ".ff.ff.0.0")
                x = x + ff_gate * self.linear(nn.gelu_approx(hidden), block + ".ff.ff.2")
            scale, shift = mx.split(self.linear(t, "norm_out.linear"), 2, axis=-1)
            velocity = self.linear(modulate(x, scale, shift), "proj_out").transpose(0, 2, 1)
            mx.eval(velocity)
            return velocity

        return estimate
