"""Native VITS and CFM runtime for Apple silicon.

GPT prefill uses CPU FP64 and autoregressive decode uses Metal FP32.
The VITS text encoder runs on CPU; V5 acoustic stages run on Metal.
"""

from importlib import import_module
import platform

from sakuratts.TTS_infer_pack.runtime import InferenceRuntime


def _load_mlx():
    if platform.system() != "Darwin" or platform.machine().lower() not in ("arm64", "aarch64"):
        raise RuntimeError("The MLX backend requires macOS on Apple silicon (arm64)")
    try:
        mx = import_module("mlx.core")
    except ImportError as error:
        raise RuntimeError("The MLX backend requires the sakuratts[mlx] dependencies on Apple silicon") from error
    if not mx.metal.is_available():
        raise RuntimeError("The MLX backend requires an available Apple Metal device")
    return mx


class MLXEngine(InferenceRuntime):
    name = "mlx"

    def __init__(self, config, *, policy="resident", capacity=2048,
                 gpt_precision="fp32", load_references=True, acoustic_session_policy=None,
                 acoustic_chunk_frames=None):
        if policy not in ("resident", "release-state", "staged"):
            raise ValueError("Unknown model policy")
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        if gpt_precision != "fp32":
            raise ValueError("MLX currently supports only FP32 decode; FP16 is not implemented")
        self.mx = _load_mlx()
        self.policy, self.capacity = policy, capacity
        self.gpt_precision = "fp32"
        self.gpt_prefill_query_chunk_size = None
        self.allow_experimental_acoustic_fp16 = False
        self.acoustic_arena_shrink = False
        self.acoustic_chunk_frames = acoustic_chunk_frames
        if acoustic_session_policy not in (None, "resident", "staged"):
            raise ValueError("Unknown acoustic session policy")
        self.acoustic_session_policy = acoustic_session_policy
        self._prepare_model(config, load_references=load_references)

    def _validate_acoustic_package(self):
        from .sovits_package import validate_manifest
        validate_manifest(self.manifests["sovits"])
        self.acoustic_precision = "fp32"
        if self.manifests["sovits"].get("family") == "cfm":
            self.acoustic_chunk_frames = None
        elif self.acoustic_chunk_frames is not None:
            raise ValueError("The native MLX VITS decoder does not support acoustic_chunk_frames")
        if self.acoustic_session_policy is None:
            staged_cfm = self.policy == "staged" and self.manifests["sovits"].get("family") == "cfm"
            self.acoustic_session_policy = "staged" if staged_cfm else "resident"

    def _load_gpt(self):
        if self.gpt is None:
            from .gpt import MLXGPT
            with self.mx.stream(self.mx.gpu):
                self.gpt = MLXGPT.load(self.packages["gpt"], capacity=self.capacity,
                                      prefill_precision="fp64")

    def _load_sovits(self):
        if self.sovits is None:
            if self.manifests["sovits"].get("family") == "cfm":
                from .cfm import MLXCFM
                with self.mx.stream(self.mx.gpu):
                    self.sovits = MLXCFM(self.packages["sovits"], self.manifests["sovits"],
                                        session_policy=self.acoustic_session_policy)
                return
            from .sovits import MLXSoVITS
            if self.acoustic_session_policy == "staged":
                self.sovits = MLXSoVITS.staged(self.packages["sovits"], self.manifests["sovits"])
                return
            self.sovits = MLXSoVITS.load(self.packages["sovits"], device="gpu",
                encoder_device="cpu", encoder_softmax="fp32", fold_weight_norm=False)

    def synthesize(self, text, **options):
        failure = None
        try:
            with self.mx.stream(self.mx.gpu):
                pcm, report = super().synthesize(text, **options)
        except BaseException as error:
            failure = error
            raise
        finally:
            if self.policy == "release-state":
                try:
                    self.mx.synchronize(self.mx.gpu)
                    self.mx.clear_cache()
                except BaseException as cleanup_error:
                    if failure is None:
                        raise
                    failure.add_note(f"MLX allocator cleanup failed: {cleanup_error!r}")
        report["precision"] = (
            "GPT CPU FP64 prefill, Metal FP32 decode; acoustic CPU FP32 encoder, "
            "Metal FP32 flow and decoder; experimental native MLX runtime")
        if self.manifests["sovits"].get("family") == "cfm":
            report["precision"] = "GPT CPU FP64 prefill, Metal FP32 decode; Metal FP32 condition encoder, DiT and vocoder"
        return pcm, report

    def _execution_report(self):
        return {"backend": self.name, "experimental_backend": True,
                "model_family": self.manifests["sovits"]["config"]["model"]["version"],
                "gpt_device": "metal", "gpt_prefill_device": "cpu",
                "gpt_prefill_precision": "fp64", "acoustic_device": "metal",
                "acoustic_encoder_device": ("metal" if self.manifests["sovits"].get("family") == "cfm" else "cpu"),
                "acoustic_encoder_softmax": "fp32", "acoustic_format": self.manifests["sovits"]["format"]}
