"""GPT-SoVITS V5 windowing and Euler sampling for NumPy and MLX arrays."""

from sakuratts.runtime.cancellation import check_cancelled


def synthesize(model, semantic, phones, reference, rng, *, sample_steps, cfg_rate, joint_cache, cancel_requested):
    from sakuratts.model import cfm_parameters
    from sakuratts.module.reference_condition import JointReferenceCache

    parameters = cfm_parameters(reference.manifest["model_family"], sample_steps, cfg_rate)
    if reference.fea_ref is None:
        cache = joint_cache if joint_cache is not None else JointReferenceCache()
        reference = cache.bind(reference, model)
    waveform = model.synthesize(semantic, phones, reference, rng=rng, cancel_requested=cancel_requested, **parameters)
    return waveform, model.sample_rate


def noise_seed(rng):
    """Reserve one independent acoustic stream per fragment, including private workers."""
    return int(rng.integers(0, 1 << 63, dtype="uint64"))


def denormalize_mel(mel):
    # Upstream log-mel bounds are -12 and 2.
    return (mel + 1) / 2 * 14 - 12


def synthesize_mel(reference_features, target_features, reference_mel, *, sample_steps,
                   cfg_rate, estimate, noise, xp, cancel_requested=None):
    """Generate normalized mel. The estimator receives BCT tensors and a [B] time."""
    common = min(reference_features.shape[-1], reference_mel.shape[-1])
    reference_features = reference_features[..., :common][..., -500:]
    reference_mel = reference_mel[..., :common][..., -500:]
    reference_frames = reference_mel.shape[-1]
    chunk_frames = min(640, 1000 - reference_frames)
    mel_prompt, feature_prompt = reference_mel, reference_features
    generated = []
    dt = 1 / sample_steps
    step_size = xp.array(dt, dtype=target_features.dtype)
    guidance = xp.array(cfg_rate, dtype=target_features.dtype) if cfg_rate > 1e-5 else None
    for start in range(0, target_features.shape[-1], chunk_frames):
        check_cancelled(cancel_requested, "cfm_window")
        target = target_features[..., start:start + chunk_frames]
        features = xp.concatenate((feature_prompt, target), axis=-1)
        shape = (*mel_prompt.shape[:-1], features.shape[-1])
        # Draw the complete window just as upstream does, then discard the prompt noise.
        x = noise(shape)[..., reference_frames:] * 0.875
        prefix = xp.zeros_like(mel_prompt)
        prompt = xp.concatenate((mel_prompt, xp.zeros_like(x)), axis=-1)
        negative_prompt = xp.zeros_like(prompt) if guidance is not None else None
        for step in range(sample_steps):
            check_cancelled(cancel_requested, "cfm_step")
            state = xp.concatenate((prefix, x), axis=-1)
            time = xp.full((state.shape[0],), step * dt, dtype=state.dtype)
            velocity = estimate(state, prompt, features, time)[..., reference_frames:]
            if negative_prompt is not None:
                check_cancelled(cancel_requested, "cfm_cfg")
                negative = estimate(state, negative_prompt, features, time)[..., reference_frames:]
                velocity = velocity + (velocity - negative) * guidance
            x = x + step_size * velocity
        generated.append(x)
        if start + chunk_frames < target_features.shape[-1]:
            tail = min(32, reference_frames, target.shape[-1])
            split = reference_frames - tail
            mel_prompt = xp.concatenate((reference_mel[..., :split], x[..., x.shape[-1] - tail:]), axis=-1)
            feature_prompt = xp.concatenate((reference_features[..., :split],
                                             target[..., target.shape[-1] - tail:]), axis=-1)
    return xp.concatenate(generated, axis=-1)
