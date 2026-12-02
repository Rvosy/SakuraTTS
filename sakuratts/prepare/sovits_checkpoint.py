"""Load the shared GPT-SoVITS acoustic architecture for offline exporters.

This module belongs to the preparation environment; ordinary inference does
not import PyTorch or the upstream source tree.
"""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Optional
import sys

import torch

if __package__:
    from .v5_resources import VARIANTS, checkpoint_family, resource_path, v5_identity
else:
    from v5_resources import VARIANTS, checkpoint_family, resource_path, v5_identity


def plain(value):
    if type(value).__name__ == "HParams":
        return plain(vars(value))
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


@dataclass
class SoVITSCheckpoint:
    model: object
    config: dict
    model_config: dict
    state: dict
    missing_keys: list[str]
    base_path: Optional[Path] = None


def load_v5_full_weights(model, state):
    incompatible = model.load_state_dict(state, strict=False)
    # linear_mel is a training head; codebook EMA statistics are unused at decode.
    missing = [name for name in incompatible.missing_keys
               if not name.startswith("linear_mel.")
               and not name.endswith((".cluster_size", ".embed_avg", ".inited"))]
    if missing:
        raise ValueError(f"Missing V5 inference weights: {missing}")


def load_v5_vocoder(checkpoint, source, v5_vocoder=None):
    from module.models import Generator

    path = resource_path(checkpoint, source, "vocoder.pth", v5_vocoder, "v5_vocoder")
    model = Generator(initial_channel=100, resblock="1", resblock_kernel_sizes=[3, 7, 11],
                      resblock_dilation_sizes=[[1, 3, 5]] * 3, upsample_rates=[10, 6, 2, 2, 2],
                      upsample_initial_channel=512, upsample_kernel_sizes=[20, 12, 4, 4, 4],
                      gin_channels=0, is_bias=True)
    model.remove_weight_norm()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.source_path = path
    return model.eval()


def load_checkpoint(checkpoint, source, *, v5_base=None):
    """Identify the family from the checkpoint and require all inference tensors."""
    sys.dont_write_bytecode = True
    source = Path(source).resolve()
    sys.path[:0] = [str(source / "GPT_SoVITS"), str(source)]
    # Upstream initializes its translation table relative to the import-time cwd.
    # A source tree on another Windows drive has no relative path from the caller.
    caller_directory = Path.cwd()
    try:
        os.chdir(source)
        from process_ckpt import load_sovits_new
    finally:
        os.chdir(caller_directory)

    family, lora = checkpoint_family(checkpoint, source)
    v5 = family in VARIANTS
    if not v5 and (family not in ("v1", "v2", "v2Pro", "v2ProPlus") or lora):
        raise ValueError(f"Unsupported {family} checkpoint: expected V5 Dev/Turbo or non-LoRA V2/V2Pro/V2ProPlus")
    original = load_sovits_new(str(checkpoint))
    state = original["weight"]
    if family in ("v1", "v2"):
        # Upstream guesses legacy PK archives by size and lists stock V1 as V2.
        # TTS.init_vits_weights resolves these two architectures by phone embedding.
        if state["enc_p.text_embedding.weight"].shape[0] == 322:
            raise ValueError("Unsupported V1 SoVITS checkpoint (322 phonemes)")
        family = "v2"
    config = plain(original["config"])
    model_config = dict(config["model"], version=family, semantic_frame_rate="25hz")
    if v5:
        from module.models import SynthesizerTrnV3 as constructor
    else:
        from module.models import SynthesizerTrn as constructor
    model = constructor(config["data"]["filter_length"] // 2 + 1,
                        config["train"]["segment_size"] // config["data"]["hop_length"],
                        n_speakers=config["data"]["n_speakers"], **model_config).float().eval()
    if v5:
        base_path = None
        if lora:
            base_path = resource_path(checkpoint, source, f"s2G{family}.pth", v5_base, "v5_base")
            from peft import LoraConfig, get_peft_model
            base_variant = v5_identity(base_path)
            if base_variant is not None and base_variant != (family, False):
                raise ValueError(f"V5 LoRA {family} requires a full {family} base: {base_path}")
            load_v5_full_weights(model, load_sovits_new(str(base_path))["weight"])
            rank = original["lora_rank"]
            model.cfm = get_peft_model(model.cfm, LoraConfig(target_modules=["to_k", "to_q", "to_v", "to_out.0"],
                                                             r=rank, lora_alpha=rank, init_lora_weights=True))
            incompatible = model.load_state_dict(state, strict=False)
            missing_adapters = [key for key in incompatible.missing_keys if ".lora_" in key]
            if missing_adapters:
                raise ValueError(f"Missing V5 LoRA weights: {missing_adapters}")
            model.cfm = model.cfm.merge_and_unload()
        else:
            load_v5_full_weights(model, state)
        return SoVITSCheckpoint(model.eval(), config, model_config, {}, [], base_path)
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys or any(not key.startswith("enc_q.") for key in incompatible.missing_keys):
        raise ValueError(f"Unsupported checkpoint schema: {incompatible}")
    if len(model.quantizer.vq.layers) != 1 or not isinstance(model.quantizer.vq.layers[0].project_out, torch.nn.Identity):
        raise ValueError("Require a single codebook with identity output projection")
    for name, tensor in state.items():
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite checkpoint tensor: {name}")
    if family == "v2":
        if model.gin_channels != 512:
            raise ValueError("V2 requires 512 reference channels")
    elif model.gin_channels != 1024 or model.ge_to512.out_features != 512:
        raise ValueError("Prepared reference schema requires ge=1024 and ge512=512")
    return SoVITSCheckpoint(model, config, model_config, state, list(incompatible.missing_keys))
