"""One supported-language request using a prepared acoustic reference.

This composition has no file or backend imports. Models and the real text
frontend are supplied by the caller. Saved target features/tokens are never an
input; explicit random draws/noise are optional hooks for controlled replay.
"""

from dataclasses import dataclass
import time

import numpy as np

from sakuratts.AR.generation import SemanticGeneration, check_cancelled, generate_semantic
from sakuratts.module.reference_condition import PreparedReference
from sakuratts.model import V5_VARIANTS, VITS_VARIANTS, acoustic_variant
from sakuratts.module import cfm, vits
from sakuratts.text.profiles import SUPPORTED_LANGUAGE_MODES, language_profile


@dataclass
class PreparedText:
    text: str
    language: str
    target: dict
    seconds: float


@dataclass
class PreparedTextRequest:
    """All selected text fragments, prepared before synthesis models are needed.

    Each fragment retains the original request text; its target contains the
    actual normalized text and language segments. Frontend time belongs to the
    request, so fragment.seconds is zero and must not be summed as frontend time.
    """
    text: str
    language: str
    fragments: tuple[PreparedText, ...]
    seconds: float


@dataclass(frozen=True)
class PreparedSemantic:
    """One request between semantic and acoustic execution, without models.

    The reference and RNG stay bound to the request, so acoustic execution
    cannot accidentally substitute another reference or restart sampling.
    Do not mutate the prepared inputs or advance this RNG between phases.
    """
    prepared: PreparedText
    reference: PreparedReference
    target_phones: np.ndarray
    generation: SemanticGeneration
    rng: np.random.Generator
    timings: dict


@dataclass
class SpeechResult:
    sample_rate: int
    pcm: np.ndarray
    waveform: np.ndarray
    target: dict
    generation: SemanticGeneration
    timings: dict


def single_fragment_pcm(waveform, sample_rate, fragment_interval=0.3):
    """Pinned official non-streaming normalization, trailing silence and cast."""
    audio = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        raise ValueError("Expected finite nonempty waveform samples")
    maximum = np.max(np.abs(audio))
    if not np.isfinite(maximum):
        raise ValueError("Expected finite nonempty waveform samples")
    if maximum > 1:
        audio = audio / maximum
    pcm = np.zeros(audio.size + int(sample_rate * fragment_interval), dtype=np.int16)
    np.multiply(audio, np.float32(32768), out=pcm[:audio.size], casting="unsafe")
    return pcm


def _validate_reference(reference, sovits=None):
    identity = reference.manifest["identity"]
    if identity["reference_language"] not in SUPPORTED_LANGUAGE_MODES:
        raise ValueError("Unsupported prepared reference language: " + identity["reference_language"])
    family = reference.manifest["model_family"]
    manifest = None
    if sovits is not None:
        manifest = sovits.manifest if hasattr(sovits, "manifest") else sovits.encoder.manifest
    if (family not in (*VITS_VARIANTS, *V5_VARIANTS)
            or manifest is not None and acoustic_variant(manifest) != family):
        raise ValueError("Reference family and acoustic architecture must match")
    if sovits is not None and family in V5_VARIANTS:
        source = manifest["source"]
        if (identity["sovits_checkpoint_sha256"] != source["checkpoint_sha256"]
                or identity.get("base_checkpoint_sha256") != source.get("base_checkpoint_sha256")):
            raise ValueError("V5 reference and acoustic checkpoint must match")


def prepare_text_request(text, language, frontend, *, split_method="cut0"):
    """Prepare the requested text fragments in order, without synthesis models.

    Complete preparation precedes generation, including validation of later
    fragments. Do not re-normalize each fragment as a new standalone request.
    The caller processes each fragment's semantic and acoustic phases in order,
    using one RNG for the whole request, and concatenates the resulting PCM.
    """
    language_profile(language)
    if split_method not in tuple("cut" + str(i) for i in range(6)):
        raise ValueError("Expected an official cut0 through cut5 text split method")
    start = time.perf_counter()
    targets = frontend.prepare_target(text, language, split_method=split_method)
    if not targets:
        raise ValueError("The request has no text fragments")
    fragments = []
    for target in targets:
        target_phones = np.asarray(target["phones"], dtype=np.int64)
        target_bert = np.asarray(target["bert_features"])
        if target_bert.dtype != np.float32 or target_bert.shape != (1024, target_phones.size):
            raise ValueError("Target BERT must be FP32 and aligned to every target phone")
        fragments.append(PreparedText(text, language, target, 0.0))
    return PreparedTextRequest(text, language, tuple(fragments), time.perf_counter() - start)


def prepare_text(text, language, frontend):
    """Prepare exactly one fragment for the existing single-fragment API.

    Use prepare_text_request for complete requests that may contain multiple
    fragments. Neither result retains frontend components or synthesis models.
    """
    request = prepare_text_request(text, language, frontend)
    if len(request.fragments) != 1:
        raise NotImplementedError("The single-fragment synthesis API requires exactly one cut0 fragment")
    fragment = request.fragments[0]
    fragment.seconds = request.seconds
    return fragment


def generate_prepared_semantic(prepared: PreparedText, reference: PreparedReference, *, gpt,
                               early_stop_num, top_k=15, top_p=1.0, temperature=1.0,
                               repetition_penalty=1.35, rng=None, semantic_random_draw=None,
                               release_gpt_state=False, cancel_requested=None):
    """Generate semantics without loading an acoustic model.

    release_gpt_state discards GPT request KV after semantic generation, also
    on semantic failure, while retaining weights. The supplied GPT must expose
    release_request_state(); subsequent decode requires a new prefill. After
    return the caller may unload GPT entirely before loading SoVITS.
    The cancellation predicate is not retained in the returned request. Pass it
    explicitly to synthesize_acoustic to keep cancellation enabled in that phase.
    """
    _validate_reference(reference)
    rng = np.random.default_rng() if rng is None else rng
    start = time.perf_counter()
    target = prepared.target
    target_phones = np.array(target["phones"], dtype=np.int64, copy=True)
    target_phones.setflags(write=False)
    prepared = PreparedText(prepared.text, prepared.language,
                            dict(target, phones=target_phones.tolist()), prepared.seconds)
    target_bert = np.asarray(target["bert_features"])
    phones = np.concatenate((reference.reference_phones, target_phones))[None, :]
    bert = np.concatenate((reference.reference_bert, target_bert), axis=1).T[None, :, :]
    frontend_done = time.perf_counter()
    try:
        generated = generate_semantic(
            gpt, phones, reference.prompt_semantic[None, :], bert, eos=gpt.config["eos"],
            top_k=top_k, top_p=top_p, temperature=temperature,
            repetition_penalty=repetition_penalty, early_stop_num=early_stop_num,
            rng=rng, random_draw=semantic_random_draw, cancel_requested=cancel_requested,
        )
    finally:
        if release_gpt_state:
            gpt.release_request_state()
    semantic_done = time.perf_counter()
    return PreparedSemantic(prepared, reference,
                            target_phones, generated, rng, {
        "frontend_seconds": prepared.seconds,
        "condition_seconds": frontend_done - start,
        "semantic_seconds": semantic_done - frontend_done,
    })


def synthesize_acoustic(request: PreparedSemantic, *, sovits, speed=1.0, noise_scale=0.5,
                        fragment_interval=0.3, acoustic_noise=None, cancel_requested=None,
                        sample_steps=None, cfg_rate=None, joint_cache=None):
    """Decode this request with its bound reference and remaining RNG state.

    Model loading/unloading and caller time between phases are excluded from
    the returned compute timings. The caller measures complete request time.
    Cancellation is checked before noise generation and after decode returns its
    evaluated waveform; a cancelled request never returns PCM, including partial PCM.
    """
    if speed != 1.0 or fragment_interval < 0:
        raise ValueError("Require speed=1 and a nonnegative fragment interval")
    reference = request.reference
    _validate_reference(reference, sovits)
    check_cancelled(cancel_requested, "before_acoustic")
    start = time.perf_counter()
    semantic = request.generation.semantic
    target = request.prepared.target
    phones = request.target_phones[None, :]
    variant = reference.manifest["model_family"]
    if variant in V5_VARIANTS:
        waveform, rate = cfm.synthesize(sovits, semantic, phones, reference, request.rng,
            sample_steps=sample_steps, cfg_rate=cfg_rate, joint_cache=joint_cache, cancel_requested=cancel_requested)
    else:
        waveform, rate = vits.synthesize(sovits, semantic, phones, reference, request.rng,
                                         noise=acoustic_noise, noise_scale=noise_scale, speed=speed)
    check_cancelled(cancel_requested, "after_acoustic")
    acoustic_done = time.perf_counter()
    waveform = np.asarray(waveform).copy()
    pcm = single_fragment_pcm(waveform, rate, fragment_interval)
    finished = time.perf_counter()
    inference_seconds = (request.timings["condition_seconds"] + request.timings["semantic_seconds"]
                         + finished - start)
    return SpeechResult(rate, pcm, waveform, target, request.generation, {
        **request.timings,
        "acoustic_seconds": acoustic_done - start,
        "output_copy_pcm_seconds": finished - acoustic_done,
        "prepared_inference_seconds": inference_seconds,
        "compute_seconds": request.prepared.seconds + inference_seconds,
    })


def synthesize_prepared(prepared: PreparedText, reference: PreparedReference, *, gpt, sovits,
                        early_stop_num, top_k=15, top_p=1.0, temperature=1.0,
                        repetition_penalty=1.35, speed=1.0, noise_scale=0.5,
                        fragment_interval=0.3, rng=None, semantic_random_draw=None, acoustic_noise=None,
                        release_gpt_state=False, cancel_requested=None, sample_steps=None, cfg_rate=None):
    """Compose both phases when the caller owns both loaded models.

    NumPy's RNG is not seed-equivalent to Torch. Explicit draws/noise support
    controlled replay. No reference encoder is loaded by either phase.
    """
    if speed != 1.0 or fragment_interval < 0:
        raise ValueError("Require speed=1 and a nonnegative fragment interval")
    _validate_reference(reference, sovits)
    request = generate_prepared_semantic(
        prepared, reference, gpt=gpt, early_stop_num=early_stop_num, top_k=top_k, top_p=top_p,
        temperature=temperature, repetition_penalty=repetition_penalty, rng=rng,
        semantic_random_draw=semantic_random_draw, release_gpt_state=release_gpt_state,
        cancel_requested=cancel_requested,
    )
    return synthesize_acoustic(request, sovits=sovits, speed=speed, noise_scale=noise_scale,
                               fragment_interval=fragment_interval, acoustic_noise=acoustic_noise,
                               cancel_requested=cancel_requested, sample_steps=sample_steps, cfg_rate=cfg_rate)


def synthesize(text, language, reference: PreparedReference, *, frontend, gpt, sovits, **parameters):
    """Convenience entry when the caller already owns all required components.

    Use prepare_text then synthesize_prepared to separate frontend-model and
    synthesis-model residency. Both paths execute the same request functions.
    """
    _validate_reference(reference, sovits)
    start = time.perf_counter()
    prepared = prepare_text(text, language, frontend)
    result = synthesize_prepared(prepared, reference, gpt=gpt, sovits=sovits, **parameters)
    result.timings["request_seconds"] = time.perf_counter() - start
    return result
