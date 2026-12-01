"""Write the three independently loadable FP32 components of a CFM package."""

import json
from pathlib import Path
import shutil

import numpy as np
import torch

if __package__:
    from .convert_sovits_mlx import CODEBOOK, module_layout, sha256
else:
    from convert_sovits_mlx import CODEBOOK, module_layout, sha256


def export(loaded, vocoder, output, *, checkpoint, source):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    model = loaded.model
    model.wns1.enc.remove_weight_norm()
    dit = model.cfm.estimator
    components = {role: role + ".npz" for role in ("decode_encp", "estimator", "vocoder")}

    def save(role, tensors):
        np.savez(output / components[role], **{
            name: tensor.detach().float().cpu().numpy() for name, tensor in tensors
        })

    def encoder_key(name):
        return (name.startswith(("enc_p.", "bridge.", "wns1.")) and not name.startswith("enc_p.proj.")) or name == CODEBOOK

    save("decode_encp", ((k, v) for k, v in model.state_dict().items() if encoder_key(k)))
    save("estimator", dit.state_dict().items())
    save("vocoder", (("dec." + k, v) for k, v in vocoder.state_dict().items()))

    modules = {name: module_layout(module) for name, module in model.named_modules()
               if encoder_key(name) and (isinstance(module, torch.nn.Conv1d)
                   or type(module).__name__ in ("MultiHeadAttention", "LayerNorm"))}
    modules.update({"dec." + name: module_layout(layer) for name, layer in vocoder.named_modules()
                    if isinstance(layer, (torch.nn.Conv1d, torch.nn.ConvTranspose1d))})
    provenance = {"checkpoint_sha256": sha256(checkpoint), "vocoder_sha256": sha256(vocoder.source_path),
                  "official_commit": "source-sha256:" + sha256(Path(source) / "GPT_SoVITS/TTS_infer_pack/TTS.py")}
    if loaded.base_path is not None:
        provenance["base_checkpoint_sha256"] = sha256(loaded.base_path)
    manifest = {
        "format": "sakuratts-cfm-mlx-v1", "family": "cfm", "variant": model.version,
        "reference_format": "sakuratts-cfm-reference-v1", "dtype": "float32",
        "config": {"model": dict(loaded.model_config, version=model.version), "sample_rate": 48000},
        "components": components, "modules": modules,
        "condition_encoder": {"wn_layers": model.wns1.n_layers},
        "estimator": {"depth": dit.depth, "heads": dit.transformer_blocks[0].attn.heads,
                      "text_layers": len(dit.text_embed.text_blocks),
                      "position_groups": dit.input_embed.conv_pos_embed.conv1d[0].groups},
        "vocoder": {"upsample_rates": [up.stride[0] for up in vocoder.ups],
                    "resblock_kernel_sizes": [block.convs1[0].kernel_size[0]
                                              for block in vocoder.resblocks[:vocoder.num_kernels]],
                    "resblock_dilation_sizes": [[conv.dilation[0] for conv in block.convs1]
                                                for block in vocoder.resblocks[:vocoder.num_kernels]],
                    "resblock": "1"},
        "source": provenance,
    }
    shutil.copy2(Path(source) / "LICENSE", output / "GPT-SoVITS-LICENSE")
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    return {"status": "converted", "package": str(output), "components": components}
