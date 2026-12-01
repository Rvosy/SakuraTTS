"""Export the three inference stages of GPT-SoVITS V5 from merged weights."""

import json
import math
from pathlib import Path
import shutil
import types

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .export_sovits_onnx import dynamic_relative_embeddings, sha256
else:
    from export_sovits_onnx import dynamic_relative_embeddings, sha256


class ConditionEncoder(nn.Module):
    """decode_encp for one unpadded utterance with prepared ge."""

    def __init__(self, model):
        super().__init__()
        self.register_buffer("codebook", model.quantizer.vq.layers[0]._codebook.embed.detach())
        self.enc_p, self.bridge, self.wns1 = model.enc_p, model.bridge, model.wns1
        for module in self.enc_p.modules():
            if type(module).__name__ == "MultiHeadAttention" and module.window_size is not None:
                module._get_relative_embeddings = types.MethodType(dynamic_relative_embeddings, module)

    def forward(self, codes, phones, ge):
        quantized = F.embedding(codes[0], self.codebook).transpose(1, 2)
        quantized = F.interpolate(quantized, scale_factor=2, mode="nearest")
        lengths = torch.ones_like(codes[:, 0, 0]) * quantized.shape[2]
        phone_lengths = torch.ones_like(phones[:, 0]) * phones.shape[1]
        encoded = self.enc_p(quantized, lengths, phones, phone_lengths, ge)[0]
        features = F.interpolate(self.bridge(encoded), scale_factor=2, mode="nearest")
        return self.wns1(features, lengths * 2, ge)[0]


def unpadded_attention(attn, x, mask, rope):
    from x_transformers.x_transformers import apply_rotary_pos_emb

    # GPT-SoVITS rotates the leading head in the unsplit projection.
    angles, scale = rope
    q = apply_rotary_pos_emb(attn.to_q(x), angles, scale)
    k = apply_rotary_pos_emb(attn.to_k(x), angles, scale ** -1)
    head_dim = attn.inner_dim // attn.heads
    def heads(tensor):
        return tensor.reshape(1, -1, attn.heads, head_dim).transpose(1, 2)
    # The head width is fixed by the checkpoint. Explicit prescaling keeps
    # the traced SDPA scale and its multiply in the activation dtype.
    factor = head_dim ** -0.25
    scores = torch.matmul(heads(q) * factor, heads(k).transpose(-1, -2) * factor)
    values = torch.matmul(scores.softmax(-1), heads(attn.to_v(x)))
    return attn.to_out[0](values.transpose(1, 2).reshape(1, -1, attn.inner_dim))


class Estimator(nn.Module):
    """Single DiT evaluation. The unconditional branch supplies a zero prompt."""

    def __init__(self, dit):
        super().__init__()
        self.dit = dit
        for block in self.dit.transformer_blocks:
            block.attn.processor = unpadded_attention
        # Static tables cover the upstream 1000-frame window. Only the slice
        # for this request enters the graph; time and text stay dynamic.
        half_dim = dit.time_embed.time_embed.dim // 2
        self.register_buffer("time_frequencies", torch.exp(
            torch.arange(half_dim).float() * (-math.log(10000) / (half_dim - 1))))
        angles, _ = dit.rotary_embed.forward_from_seq_len(1000)
        self.register_buffer("angles", angles)

    def forward(self, x, prompt, features, time):
        frames = x.shape[2]
        phase = (1000 * time[:, None]) * self.time_frequencies
        t = self.dit.time_embed.time_mlp(torch.cat((phase.sin(), phase.cos()), dim=-1))
        text = features.transpose(1, 2) + self.dit.text_embed.freqs_cis[:frames]
        text = self.dit.text_embed.text_blocks(text)
        hidden = self.dit.input_embed(x.transpose(1, 2), prompt.transpose(1, 2), text)
        rope = (self.angles[:, :frames], 1.0)
        # Every sequence is a single unpadded window; its mask is all true.
        for block in self.dit.transformer_blocks:
            hidden = block(hidden, t, mask=None, rope=rope)
        return self.dit.head(hidden, t).transpose(1, 2)


def export_graph(module, inputs, path, names, result, dynamic_axes, *, polyphase=False):
    import onnx
    torch.onnx.export(module.eval(), inputs, str(path), input_names=names, output_names=[result],
                      dynamic_axes=dynamic_axes, opset_version=17, dynamo=False)
    if polyphase:
        if __package__:
            from .conv_transpose_polyphase import lower_conv_transpose_polyphase
        else:
            from conv_transpose_polyphase import lower_conv_transpose_polyphase
        model = onnx.load(path)
        lower_conv_transpose_polyphase(model)
        onnx.save(model, path)
    onnx.checker.check_model(str(path))


def export(loaded, vocoder, output, *, checkpoint, source, precision):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    model = loaded.model
    dtype = {"fp16": torch.float16, "fp32": torch.float32}[precision]
    encoder = ConditionEncoder(model)
    estimator = Estimator(model.cfm.estimator)
    def tensor(*shape):
        return torch.zeros(shape, dtype=dtype)

    stages = (
        ("decode_encp", encoder, (torch.zeros(1, 1, 7, dtype=torch.long), torch.zeros(1, 11, dtype=torch.long),
                                 tensor(1, model.gin_channels, 1)), ["codes", "phones", "ge"], "features",
         {"codes": {2: "tokens"}, "phones": {1: "phones"}, "features": {2: "frames"}}),
        ("estimator", estimator, (tensor(1, 100, 16), tensor(1, 100, 16), tensor(1, 512, 16), tensor(1)),
         ["x", "prompt", "features", "time"], "velocity",
         {name: {2: "frames"} for name in ("x", "prompt", "features", "velocity")}),
        ("vocoder", vocoder, (tensor(1, 100, 8),), ["mel"], "waveform",
         {"mel": {2: "frames"}, "waveform": {2: "samples"}}),
    )
    graphs = {}
    with torch.no_grad():
        for role, module, inputs, names, result, axes in stages:
            path = output / (role + ".onnx")
            export_graph(module.to(dtype), inputs, path, names, result, axes,
                         polyphase=role == "vocoder" and precision == "fp16")
            graphs[role] = {"file": path.name, "bytes": path.stat().st_size}
    variant = loaded.model_config["version"]
    source_info = {"checkpoint_sha256": sha256(checkpoint), "vocoder_sha256": sha256(vocoder.source_path),
                   "official_commit": "source-sha256:" + sha256(Path(source) / "GPT_SoVITS/TTS_infer_pack/TTS.py")}
    if loaded.base_path:
        source_info["base_checkpoint_sha256"] = sha256(loaded.base_path)
    manifest = {"format": "sakuratts-cfm-onnx-v1", "family": "cfm", "variant": variant,
                "dtype": str(dtype).removeprefix("torch."), "reference_format": "sakuratts-cfm-reference-v1",
                "config": {"model": loaded.model_config, "sample_rate": 48000, "semantic_hz": 25,
                           "phoneme_vocabulary": model.enc_p.text_embedding.num_embeddings,
                           "semantic_vocabulary": encoder.codebook.shape[0]},
                "graphs": graphs, "source": source_info}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(Path(source) / "LICENSE", output / "GPT-SoVITS-LICENSE")
    return manifest
