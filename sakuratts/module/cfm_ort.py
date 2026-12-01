"""Three-session V5 inference on an explicitly selected ORT provider."""

from contextlib import contextmanager
from pathlib import Path

import numpy as np

from sakuratts.runtime.cancellation import check_cancelled
from .cfm import denormalize_mel, noise_seed, synthesize_mel
from .chunked import _clear_session_tracebacks


class ORTCFM:
    def __init__(self, package, manifest, options, providers, session_policy, *,
                 acoustic_arena_shrink, device_id):
        import onnxruntime as ort

        self.package = Path(package)
        self.manifest = manifest
        self.dtype = np.dtype(manifest["dtype"])
        self.sample_rate = manifest["config"]["sample_rate"]
        self.options = options
        self.requested_providers = providers
        self.providers = [p[0] if isinstance(p, tuple) else p for p in providers]
        self.provider_options = dict(p for p in providers if isinstance(p, tuple))
        self.acoustic_session_policy = session_policy
        self.acoustic_arena_shrink = acoustic_arena_shrink
        self.runtime = {"package_format": manifest["format"], "chunk_frames": None,
                        "session_initialization": "deferred" if session_policy == "staged" else "eager"}
        self.run_options = None
        if acoustic_arena_shrink:
            self.run_options = ort.RunOptions()
            self.run_options.add_run_config_entry("memory.enable_memory_arena_shrinkage", f"gpu:{device_id}")
        self.sessions = {}
        self.closed = False
        if session_policy == "resident":
            try:
                for role in ("decode_encp", "estimator", "vocoder"):
                    self._load(role)
            except BaseException:
                self.close()
                raise

    def _load(self, role):
        import onnxruntime as ort

        graph = self.package / self.manifest["graphs"][role]["file"]
        session = None
        try:
            session = ort.InferenceSession(str(graph), sess_options=self.options,
                                           providers=self.requested_providers, enable_fallback=False)
            session.disable_fallback()  # ORT 1.19 does not expose the constructor switch.
            if session.get_providers()[0] != self.providers[0]:
                raise RuntimeError(f"{role} could not initialize {self.providers[0]}")
            # FP16 packages have FP16 public graph tensors through all three stages.
            if self.dtype == np.float16:
                tensors = session.get_inputs() + session.get_outputs()
                if any(t.type.startswith("tensor(float") and t.type != "tensor(float16)" for t in tensors):
                    raise ValueError(f"{role} requires FP16 floating tensors")
            self.sessions[role] = session
        except BaseException as error:
            session = None
            _clear_session_tracebacks(error)
            raise

    @contextmanager
    def _stage(self, role):
        if self.closed:
            raise RuntimeError("The V5 acoustic model has been unloaded")
        if self.acoustic_session_policy == "resident":
            yield
            return
        self._load(role)
        try:
            yield
        except BaseException as error:
            _clear_session_tracebacks(error)
            raise
        finally:
            del self.sessions[role]

    def verify_stages(self):
        if self.acoustic_session_policy == "staged":
            for role in ("decode_encp", "estimator", "vocoder"):
                with self._stage(role):
                    pass

    def _run(self, role, feeds):
        return self.sessions[role].run(None, feeds, self.run_options)[0]

    def encode_reference(self, codes, phones, ge):
        with self._stage("decode_encp"):
            return self._run("decode_encp", {"codes": codes, "phones": phones,
                                             "ge": np.asarray(ge, dtype=self.dtype)})

    def _estimate(self, x, prompt, features, time):
        return self._run("estimator", {"x": x, "prompt": prompt, "features": features, "time": time})

    def synthesize(self, codes, phones, reference, *, rng, sample_steps, cfg_rate, cancel_requested=None):
        return self.decode_cfm(codes, phones, reference.ge, reference.fea_ref, reference.mel_ref,
                               seed=noise_seed(rng), sample_steps=sample_steps, cfg_rate=cfg_rate,
                               cancel_requested=cancel_requested)

    def decode_cfm(self, codes, phones, ge, fea_ref, mel_ref, *, seed, sample_steps, cfg_rate,
                   cancel_requested=None):
        rng = np.random.default_rng(seed)
        check_cancelled(cancel_requested, "cfm_encode")
        features = self.encode_reference(codes, phones, ge)
        check_cancelled(cancel_requested, "cfm_estimator")
        with self._stage("estimator"):
            mel = synthesize_mel(np.asarray(fea_ref, dtype=self.dtype), features,
                np.asarray(mel_ref, dtype=self.dtype), sample_steps=sample_steps, cfg_rate=cfg_rate,
                noise=lambda shape: rng.standard_normal(shape, dtype=np.float32).astype(self.dtype, copy=False),
                estimate=self._estimate, xp=np, cancel_requested=cancel_requested)
        check_cancelled(cancel_requested, "cfm_vocoder")
        with self._stage("vocoder"):
            waveform = self._run("vocoder", {"mel": denormalize_mel(mel)})
        return waveform.astype(np.float32, copy=False)

    def release_request_state(self):
        """The window state belongs to each synthesis call."""

    def close(self):
        self.sessions.clear()
        self.closed = True
