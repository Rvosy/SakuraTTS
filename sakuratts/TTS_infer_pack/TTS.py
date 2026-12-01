"""Model, reference and request orchestration shared by inference entry points."""

import os
from pathlib import Path
from ..model import CFM_MLX, CFM_ONNX, Model
from ..engine import Engine
from .config import read_inference_configuration


class Inference:
    """Upstream API lifecycle, owned entirely by one service worker thread."""

    def __init__(self, model=None, *, tts_config=None, backend=None, profile=None, experimental=None, _allow_staged=False):
        import logging
        self.logger = logging.getLogger("sakuratts.engine")
        self.engine = None
        self.references = None
        self.model = None
        self.experimental = experimental
        self.reference_audio = None
        model, self.settings = read_inference_configuration(model, tts_config=tts_config, profile=profile)
        if self.settings.get("runtime_options"):
            self.experimental = {**self.settings["runtime_options"], **(experimental or {})}
        if backend is not None:
            self.settings["backend"] = backend
        from ..profiles import resolve_profile, uses_staged_policy
        if "backend" in self.settings:
            effective, _ = resolve_profile(self.settings["backend"], self.settings.get("profile"), self.experimental)
            if effective is not None:
                self.settings["profile"] = effective
        if uses_staged_policy(self.settings.get("profile"), self.experimental) and not _allow_staged:
            raise ValueError("Direct HTTP loads both models at startup; staged policy requires managed mode or the low-level Engine")
        if "backend" in self.settings:
            from ..backends import require_backend
            require_backend(self.settings["backend"])
        try:
            if model is not None:
                self._activate(model if isinstance(model, Model) else Model.load(model))
                # Explicit upstream weight paths override the prepared configuration.
                for kind in ("gpt", "sovits"):
                    if self.settings.get(kind + "_checkpoint"):
                        self.set_weights(kind, self.settings[kind + "_checkpoint"])
            elif self.settings.get("gpt_checkpoint") and self.settings.get("sovits_checkpoint"):
                self._convert_initial()
            elif tts_config:
                raise ValueError("TTS configuration requires both t2s_weights_path and vits_weights_path, or sakuratts.model")
            if self.engine is not None:
                self._log_weights()
                self.logger.info("设备  %s · GPT %s / SoVITS %s", self.engine._runtime.name.upper(),
                                 self.engine._runtime.gpt_precision.upper(),
                                 self.engine._runtime.acoustic_precision.upper())
        except BaseException:
            self.close()
            raise

    def _activate(self, model, *, cached_conversion=False, switching=False):
        from .reference import ReferenceCache
        worker_fields = ("acoustic_python", "frontend_python")
        workers = {name: os.path.abspath(self.settings[name]) for name in worker_fields
                   if self.settings.get(name)}
        if cached_conversion and any(name in model.manifest for name in worker_fields):
            # A cached conversion can have been built with different worker overrides.
            manifest = {key: value for key, value in model.manifest.items() if key not in worker_fields}
            if not workers:
                import json
                from ..prepare.converter import model_workers
                frontend = model.path.parent / manifest["frontend"] / "manifest.json"
                workers = model_workers(json.loads(frontend.read_text(encoding="utf-8")), self.settings["python"], workers)
            model = Model(model.path, dict(manifest, **workers))
        elif workers:
            model = Model(model.path, dict(model.manifest, **workers))
        self.logger.info("加载 GPT / SoVITS…")
        self.logger.debug("Loading GPT and SoVITS weights: %s", model.path)
        options = {"backend": self.settings["backend"]} if "backend" in self.settings else {}
        if "profile" in self.settings:
            options["profile"] = self.settings["profile"]
        candidate = Engine.load(model, experimental=self.experimental, load_references=False, **options)
        try:
            references = ReferenceCache(candidate, self.settings)
        except BaseException as error:
            try:
                candidate.close()
            except BaseException as cleanup_error:
                error.add_note(f"Candidate cleanup failed: {cleanup_error!r}")
            raise
        previous = self.engine
        try:
            # Keep the current frontend and reference cache until the new pair loads.
            if previous is not None:
                previous._runtime.unload()
            candidate._runtime.load()
            if switching:
                candidate._runtime.verify_switch()
        except BaseException as error:
            try:
                candidate.close()
            except BaseException as cleanup_error:
                error.add_note(f"Candidate cleanup failed: {cleanup_error!r}")
                try:
                    self.close()
                except BaseException as close_error:
                    error.add_note(f"Previous runtime cleanup failed: {close_error!r}")
                raise error
            if previous is not None:
                try:
                    previous._runtime.load()
                except BaseException as restore_error:
                    error.add_note(f"Previous model restore failed: {restore_error!r}")
                    self.logger.error("模型切换失败，旧模型也未能恢复: %s", restore_error)
                    try:
                        self.close()
                    except BaseException as cleanup_error:
                        error.add_note(f"Previous runtime cleanup failed: {cleanup_error!r}")
                else:
                    self.logger.warning("模型切换失败，已恢复原模型")
            raise
        try:
            self.close()
        except BaseException as error:
            try:
                candidate.close()
            except BaseException as cleanup_error:
                error.add_note(f"Candidate cleanup failed: {cleanup_error!r}")
            raise
        self.engine = candidate
        self.model = model
        self.references = references
        self.reference_audio = None
        self.logger.debug("Model weights loaded | %s | %s | %s", model.name,
                          candidate._runtime.name, ", ".join(model.languages))

    def _log_weights(self, *, announce=True):
        runtime = self.engine._runtime
        for kind in ("gpt", "sovits"):
            source = runtime.manifests[kind]["source"]
            path = (self.settings.get(kind + "_checkpoint") or source.get("checkpoint")
                    or runtime.packages[kind])
            self.logger.debug("当前 %s 权重 | %s | SHA256=%s", kind.upper(), path,
                              source["checkpoint_sha256"])
            if announce:
                self.logger.info("%-6s  %s", "GPT" if kind == "gpt" else "SoVITS", Path(path).name)

    def _convert_initial(self):
        from ..prepare.cache import prepare_initial_model
        self._activate(prepare_initial_model(self.settings, self.experimental), cached_conversion=True)

    def set_weights(self, kind, weights_path):
        if self.model is None:
            raise ValueError("Configure both initial model weights and frontend resources in --tts-config first")
        import json
        from ..prepare.cache import prepare_checkpoint
        from ..module.reference_condition import sha256_file
        path = Path(weights_path).resolve(strict=True)
        self.logger.debug("请求切换 %s 权重 | %s", kind.upper(), path)
        if path.is_file() and path.suffix.lower() in (".ckpt", ".pth"):
            digest = sha256_file(path)
            active = self.engine._runtime.manifests[kind] if self.engine else {}
            matches = active.get("source", {}).get("checkpoint_sha256") == digest
            if matches and active.get("family") == "cfm" and self.settings.get("official_source"):
                from ..prepare.v5_resources import conversion_resources
                source = active["source"]
                resources = conversion_resources(path, self.settings, active["variant"], "base_checkpoint_sha256" in source)
                fields = {"v5_vocoder": "vocoder_sha256", "v5_base": "base_checkpoint_sha256"}
                matches = all(sha256_file(file) == source.get(fields[key]) for key, file in resources.items())
            if matches:
                self.settings[kind + "_checkpoint"] = str(path)
                self.logger.debug("%s 权重与当前一致，继续复用", kind.upper())
                return
            backend = self.settings.get("backend", self.model.backend)
            converted = prepare_checkpoint(kind, path, digest, self.settings,
                                           backend=backend, experimental=self.experimental)
            checkpoint = str(path)
            path = converted
        else:
            if not path.is_dir():
                raise ValueError("weights_path must be an original checkpoint or a converted package directory")
            checkpoint = None
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        backend = self.settings.get("backend", self.model.backend)
        if kind == "gpt":
            accepted = {"sakuratts-gpt-fp32-v1"}
        elif backend == "mlx":
            accepted = {"sakuratts-sovits-decode-fp32-v1", CFM_MLX}
        else:
            accepted = {"sakuratts-sovits-onnx-v1", CFM_ONNX}
        if kind == "sovits" and backend in ("cpu", "cuda"):
            accepted.add("sakuratts-sovits-chunked-v1")
        if manifest.get("format") not in accepted:
            raise ValueError("Wrong model type for " + kind)
        config = self.model.runtime_config
        root = self.model.path.parent
        for field in ("gpt", "sovits", "frontend", "acoustic_python", "frontend_python", "main_dictionary"):
            if field in config:
                resource = root / config[field]
                config[field] = (os.path.abspath(resource) if field.endswith("_python")
                                 else str(resource.resolve()))
        config[kind] = str(path.resolve())
        config["references"] = {}
        config.pop("default_reference", None)
        config["format"] = "sakuratts-windows-config-v1"
        # A transient configuration avoids modifying the user's files.
        candidate = Model(self.model.path, config)
        previous = self.settings.get(kind + "_checkpoint")
        if checkpoint:
            self.settings[kind + "_checkpoint"] = checkpoint
        else:
            self.settings.pop(kind + "_checkpoint", None)
        try:
            self._activate(candidate, switching=True)
        except BaseException:
            if previous is not None:
                self.settings[kind + "_checkpoint"] = previous
            else:
                self.settings.pop(kind + "_checkpoint", None)
            raise
        self.logger.info("%s 权重切换完成", kind.upper())
        self._log_weights()

    def set_reference_audio(self, path):
        if self.references is None:
            raise ValueError("Model weights are not loaded")
        self.references.prepare_audio(path)
        self.reference_audio = str(Path(path).resolve(strict=True))

    def tts(self, request, *, on_fragment=None, cancel_requested=None):
        import time
        from ..runtime.logging import compact, log_text, request_id, set_stage
        request = dict(request)
        if request["seed"] == -1:
            import secrets
            request["seed"] = secrets.randbelow(2 ** 32)
        self.logger.info("请求 #%s  %s · %d 字 · seed=%d", request_id.get(), request["text_lang"],
                         len(request["text"]), request["seed"], extra={"block": "request"})
        self.logger.debug("请求参数: %r", request)
        if self.engine is None:
            raise ValueError("Model weights are not loaded; supply --tts-config or a prepared model configuration")
        started = time.perf_counter()
        self._log_weights(announce=False)
        set_stage("参考准备")
        self.logger.debug("参考音频 | %s", request["ref_audio_path"])
        log_text(self.logger, f"参考转写 [{request['prompt_lang']}]", request["prompt_text"])
        reference = self.references.resolve(request["ref_audio_path"], request["prompt_text"], request["prompt_lang"])
        reference_ms = (time.perf_counter() - started) * 1000
        self.logger.info("参考    %s · 已准备", compact(Path(request["ref_audio_path"]).name))
        self.logger.debug("参考条件就绪 | %.3f s | %d 个音素 | %d 个参考语义 Token",
                         reference_ms / 1000, reference.reference_phones.size, reference.prompt_semantic.size)
        result = self.engine.synthesize(request["text"], reference=reference, seed=request["seed"],
            language=request["text_lang"], split_method=request["text_split_method"], top_k=request["top_k"],
            top_p=request.get("top_p", 1.),
            temperature=request["temperature"], repetition_penalty=request["repetition_penalty"],
            fragment_interval=request["fragment_interval"], on_fragment=on_fragment,
            split_bucket=request["split_bucket"],
            sample_steps=request.get("sample_steps"), cfg_rate=request.get("cfg_rate"),
            collect_audio=on_fragment is None, cancel_requested=cancel_requested)
        result.report["reference_ms"] = reference_ms
        result.report["reference_cache"] = self.references.cache_status
        result.report["native_inference_ms"] = result.report["request_ms"]
        result.report["request_ms"] = (time.perf_counter() - started) * 1000
        return result

    def info(self):
        if self.engine is None:
            return None
        info = self.engine.model.info()
        info["backend"] = self.engine._runtime.name
        acoustic = self.engine._runtime.manifests["sovits"]
        if acoustic.get("family") == "cfm":
            info.update(acoustic_family="cfm", variant=acoustic["variant"], sample_rate=acoustic["config"]["sample_rate"])
        info.pop("references", None)
        info.pop("default_reference", None)
        return info

    def close(self):
        engine, self.engine = self.engine, None
        references, self.references = self.references, None
        try:
            if references is not None:
                references.close()
        finally:
            if engine is not None:
                engine.close()
