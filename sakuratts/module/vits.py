"""V2Pro and V2ProPlus acoustic inputs, including deterministic replay."""

import numpy as np


def synthesize(model, semantic, phones, reference, rng, *, noise, noise_scale, speed):
    model.validate_reference(reference)
    manifest = model.manifest if hasattr(model, "manifest") else model.encoder.manifest
    config = manifest["config"]
    shape = (1, config["model"]["inter_channels"], semantic.shape[-1] * config["semantic_upsample_factor"])
    if noise is None:
        noise = rng.standard_normal(shape, dtype=np.float32)
    else:
        noise = np.asarray(noise)
        if noise.dtype != np.float32 or noise.shape != shape or not np.isfinite(noise).all():
            raise ValueError(f"Acoustic noise must be finite FP32 with generated-history shape {shape}")
    waveform = model.decode(semantic, phones, reference.ge, reference.ge512, noise,
                            noise_scale=noise_scale, speed=speed)
    return waveform, model.sample_rate
