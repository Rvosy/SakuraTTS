"""Portable installation bindings must not retain exporter environment paths."""

import json
import importlib.util
from contextlib import nullcontext
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sakuratts.runtime.portable import model_config, preparation_settings
from sakuratts.diagnostics.resources import read_cuda_config


class PortableRuntimeTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows batch launchers")
    def test_batch_launchers_write_unicode_to_redirected_output(self):
        templates = Path(__file__).resolve().parents[1] / "scripts/portable"
        base = Path(sys.base_prefix)
        stem = "python" + str(sys.version_info.major) + str(sys.version_info.minor)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "樱花 空格"
            runtime = root / "runtime/main"
            runtime.mkdir(parents=True)
            for name in ("python.exe", stem + ".dll", "python3.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
                if (base / name).is_file():
                    shutil.copy2(base / name, runtime / name)
            (runtime / (stem + "._pth")).write_text("\n".join(str(base / name)
                for name in (stem + ".zip", "Lib", "DLLs")) + "\n", encoding="utf-8")
            (root / "launcher.py").write_text("print('樱花 🧪')\n", encoding="utf-8")
            environment = dict(os.environ, PYTHONUTF8="0", PYTHONIOENCODING="ascii")
            for name in ("sakuratts.bat", "start-server.bat", "check-runtime.bat"):
                with self.subTest(launcher=name):
                    shutil.copy2(templates / name, root / name)
                    command = '"' + os.environ["COMSPEC"] + '" /d /s /c ""' + str(root / name) + '""'
                    result = subprocess.run(command, env=environment, stdin=subprocess.DEVNULL,
                                            capture_output=True, timeout=15)
                    self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", errors="replace"))
                    self.assertIn("樱花 🧪".encode("utf-8"), result.stdout)

    def test_launcher_keeps_cuda_libraries_and_accepts_unicode_cpu_amd_root(self):
        path = Path(__file__).resolve().parents[1] / "scripts/portable/launcher.py"
        spec = importlib.util.spec_from_file_location("portable_launcher", path)
        launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher)
        with tempfile.TemporaryDirectory() as temporary:
            for backend, folder in (("cuda", "cuda"), ("directml", "cpu-amd"), ("directml", "樱花 空格")):
                root = Path(temporary).resolve() / folder
                (root / "runtime").mkdir(parents=True)
                (root / "runtime/portable.json").write_text(json.dumps({"release": {"backend": backend}}))
                external_temp = str(Path(temporary).resolve() / "中文用户/Temp")
                external_tmp = str(Path(temporary).resolve() / "另一目录/Tmp")
                with patch.object(launcher, "ROOT", root), \
                     patch.object(sys, "executable", str(root / "runtime/main/python.exe")), \
                     patch.dict(os.environ, {"TEMP": external_temp, "TMP": external_tmp}, clear=True), \
                     patch.object(launcher.os, "chdir"):
                    launcher.configure()
                    self.assertEqual(os.environ["SAKURATTS_BUNDLE_ROOT"], str(root))
                    self.assertEqual(str(root / "runtime/acoustic/cuda") in os.environ["PATH"], backend == "cuda")
                    self.assertEqual("CUDA_PATH" in os.environ, backend == "cuda")
                    if str(root).isascii():
                        self.assertTrue((root / "cache/tmp").is_dir())
                        self.assertEqual(os.environ["TEMP"], str(root / "cache/tmp"))
                        self.assertEqual(os.environ["TMP"], str(root / "cache/tmp"))
                    else:
                        self.assertEqual(os.environ["TEMP"], external_temp)
                        self.assertEqual(os.environ["TMP"], external_tmp)

    @unittest.skipUnless(importlib.util.find_spec("yaml"), "Install the server extra for YAML configurations")
    def test_cuda_path_preflight_uses_the_selected_service_configuration(self):
        from scripts.portable import launcher
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve() / "樱花 空格"
            (root / "runtime").mkdir(parents=True)
            (root / "runtime/portable.json").write_text(json.dumps({"release": {
                "backend": "cpu", "backends": ["cpu", "directml", "cuda"]}}))
            local = root / "configs/tts_infer.yaml"
            original = root / "GPT_SoVITS/configs/tts_infer.yaml"
            for path in (local, original):
                path.parent.mkdir(parents=True)
            original.write_text("custom: {device: cuda}", encoding="utf-8")
            explicit = "我的 配置.yaml"
            (root / explicit).write_text("sakuratts: {backend: cuda}\ncustom: {device: cpu}", encoding="utf-8")
            with patch.object(launcher, "ROOT", root), patch.object(launcher.os, "chdir"), \
                    patch.object(sys, "executable", str(root / "runtime/main/python.exe")), \
                    patch.dict(os.environ, {}, clear=True):
                with patch.object(sys, "argv", ["launcher.py", "serve"]), self.assertRaisesRegex(RuntimeError, "ASCII"):
                    launcher.configure()
                local.write_text("sakuratts: {backend: directml}\ncustom: {device: cuda}", encoding="utf-8")
                for args, cuda in ((["serve", "-p", "9881"], False),
                                   (["serve", "-c", explicit], True),
                                   (["serve", "--tts-config", explicit], True),
                                   (["serve", "--tts-config=" + explicit], True),
                                   (["serve", "--backend=cuda"], True),
                                   (["serve", "-c", explicit, "--backend", "cpu"], False),
                                   (["check-runtime", "--backend=cuda"], True)):
                    with self.subTest(args=args), patch.object(sys, "argv", ["launcher.py", *args]), \
                            (self.assertRaisesRegex(RuntimeError, "ASCII") if cuda else nullcontext()):
                        launcher.configure()
                local.write_text("custom: {device: cuda}", encoding="utf-8")
                with patch.object(sys, "argv", ["launcher.py", "serve"]), self.assertRaisesRegex(RuntimeError, "ASCII"):
                    launcher.configure()
                with patch.dict(sys.modules, {"yaml": None}):
                    for args in (["serve", "prepared-model"], ["serve", "--backend=cpu"], ["check-runtime"]):
                        with self.subTest(args=args), patch.object(sys, "argv", ["launcher.py", *args]):
                            launcher.configure()
                    local.unlink()
                    original.unlink()
                    with patch.object(sys, "argv", ["launcher.py", "serve"]):
                        launcher.configure()
                        (root / "runtime/portable.json").write_text(json.dumps({"release": {"backend": "cuda"}}))
                        with self.assertRaisesRegex(RuntimeError, "ASCII"):
                            launcher.configure()

    def test_unified_cpu_bundle_configures_cuda_libraries_and_external_cache(self):
        path = Path(__file__).resolve().parents[1] / "scripts/portable/launcher.py"
        spec = importlib.util.spec_from_file_location("unified_launcher", path)
        launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve() / "bundle"
            cache = Path(temporary).resolve() / "shared-cache"
            (root / "runtime").mkdir(parents=True)
            (root / "runtime/portable.json").write_text(json.dumps({"release": {
                "backend": "cpu", "backends": ["cpu", "directml", "cuda"]}}))
            with patch.object(launcher, "ROOT", root), patch.object(sys, "argv", ["launcher.py"]), \
                 patch.object(sys, "executable", str(root / "runtime/main/python.exe")), \
                 patch.dict(os.environ, {"SAKURATTS_CACHE_DIR": str(cache)}, clear=True), \
                 patch.object(launcher.os, "chdir"):
                launcher.configure()
                self.assertIn(str(root / "runtime/acoustic/cuda"), os.environ["PATH"])
                self.assertEqual(os.environ["CUPY_CACHE_DIR"], str(cache / "cupy"))
                self.assertEqual(os.environ["TEMP"], str(cache / "tmp"))
                self.assertFalse((root / "cache").exists())

    def test_in_process_bundle_drops_exporter_workers(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            (root / "runtime").mkdir()
            (root / "runtime/portable.json").write_text(json.dumps({"format": "sakuratts-portable-v1", "workers": {}}))
            with patch.dict(os.environ, SAKURATTS_BUNDLE_ROOT=str(root)):
                result = model_config({"gpt": "gpt", "frontend_python": "Z:/old/python.exe",
                                       "acoustic_python": "Z:/old/python.exe"})
            self.assertEqual(result, {"gpt": "gpt"})

    def preparation_bundle(self, root):
        preparation = root / "runtime/preparation"
        (preparation / "official/GPT_SoVITS/pretrained_models/fast_langdetect").mkdir(parents=True)
        (preparation / "python.exe").touch()
        (preparation / "official/GPT_SoVITS/pretrained_models/fast_langdetect/lid.176.bin").touch()
        config = dict(format="sakuratts-preparation-v1", python="python.exe", official_source="official",
                      language_model="official/GPT_SoVITS/pretrained_models/fast_langdetect/lid.176.bin")
        (preparation / "preparation.json").write_text(json.dumps(config))
        (root / "runtime/portable.json").write_text('{"format":"sakuratts-portable-v1","has_preparation":true}')
        return preparation, config

    def test_preparation_uses_current_bundle_without_changing_user_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            preparation, _ = self.preparation_bundle(root)
            with patch.dict(os.environ, SAKURATTS_BUNDLE_ROOT=str(root)):
                result = preparation_settings(dict(python="Z:/old/python.exe", official_source="Z:/old",
                    language_model="Z:/old/lid.bin", cache_dir="Z:/old/cache",
                    gpt_checkpoint="models/chosen.ckpt", sovits_checkpoint="D:/Models/chosen.pth",
                    cnhubert="D:/Models/custom-hubert"))
            self.assertEqual(result["python"], str(preparation / "python.exe"))
            self.assertEqual(result["official_source"], str(preparation / "official"))
            self.assertEqual(result["cache_dir"], str(root / "cache"))
            self.assertEqual(result["gpt_checkpoint"], "models/chosen.ckpt")
            self.assertEqual(result["sovits_checkpoint"], "D:/Models/chosen.pth")
            self.assertEqual(result["cnhubert"], "D:/Models/custom-hubert")

    def test_v5_vocoder_marker_and_explicit_override(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        preparation, marker = self.preparation_bundle(root)
        self.enterContext(patch.dict(os.environ, SAKURATTS_BUNDLE_ROOT=str(root)))
        self.assertNotIn("v5_vocoder", preparation_settings({}))
        relative = "official/vocoder.pth"
        (preparation / "preparation.json").write_text(json.dumps(dict(marker, v5_vocoder=relative)))
        self.assertNotIn("v5_vocoder", preparation_settings({}))
        (preparation / relative).touch()
        self.assertEqual(preparation_settings({})["v5_vocoder"], str(preparation / relative))
        self.assertEqual(preparation_settings({"v5_vocoder": "mine.pth"})["v5_vocoder"], "mine.pth")

    def test_plugin_cache_stays_outside_replaced_bundle(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve() / "version-one"
            cache = Path(temporary).resolve() / "plugin-cache"
            self.preparation_bundle(root)
            with patch.dict(os.environ, SAKURATTS_BUNDLE_ROOT=str(root), SAKURATTS_CACHE_DIR=str(cache)):
                self.assertEqual(preparation_settings({})["cache_dir"], str(cache))

    def test_incomplete_preparation_does_not_fall_back(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            preparation, _ = self.preparation_bundle(root)
            (preparation / "preparation.json").unlink()
            with patch.dict(os.environ, SAKURATTS_BUNDLE_ROOT=str(root)):
                with self.assertRaisesRegex(FileNotFoundError, "incomplete"):
                    preparation_settings({"python": sys.executable})

    def test_preparation_marker_rejects_external_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            preparation, config = self.preparation_bundle(root)
            for path in ("../main/python.exe", "C:/Python/python.exe", "..\\main\\python.exe"):
                with self.subTest(path=path), patch.dict(os.environ, SAKURATTS_BUNDLE_ROOT=str(root)):
                    (preparation / "preparation.json").write_text(json.dumps(dict(config, python=path)))
                    with self.assertRaisesRegex(ValueError, "inside runtime/preparation"):
                        preparation_settings({})

    def test_normal_installation_keeps_existing_configuration(self):
        with patch.dict(os.environ, {}, clear=True):
            config = {"acoustic_python": "custom/python.exe"}
            self.assertEqual(model_config(config), config)
            self.assertEqual(preparation_settings(config), config)

    def test_model_uses_relocated_worker_and_drops_external_dictionary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            (root / "runtime/acoustic").mkdir(parents=True)
            (root / "runtime/acoustic/python.exe").touch()
            (root / "runtime/portable.json").write_text('{"format":"sakuratts-portable-v1"}')
            with patch.dict(os.environ, SAKURATTS_BUNDLE_ROOT=str(root)):
                result = model_config({"gpt": "gpt", "acoustic_python": "Z:/developer/python.exe", "main_dictionary": "Z:/old/dict"})
                self.assertEqual(result["acoustic_python"], str(root / "runtime/acoustic/python.exe"))
                self.assertEqual(result["frontend_python"], result["acoustic_python"])
                self.assertNotIn("main_dictionary", result)
                settings = preparation_settings({"python": "Z:/old/python.exe", "official_source": "Z:/old", "gpt_checkpoint": "chosen.ckpt"})
                self.assertNotIn("python", settings)
                self.assertNotIn("official_source", settings)
                self.assertEqual(settings["gpt_checkpoint"], "chosen.ckpt")
                self.assertEqual(settings["frontend_python"], settings["acoustic_python"])
                legacy = root / "legacy.json"
                legacy.write_text(json.dumps({"format": "sakuratts-windows-config-v1", "gpt": "gpt",
                    "sovits": "sovits", "frontend": "frontend", "acoustic_python": "Z:/old/python.exe"}))
                self.assertEqual(read_cuda_config(legacy)[1]["acoustic_python"], str(root / "runtime/acoustic/python.exe"))

    def test_portable_marker_binds_frontend_and_acoustic_workers_independently(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            workers = {"frontend": "runtime/language/python.exe", "acoustic": "runtime/onnx/python.exe"}
            for name in workers.values():
                path = root / name
                path.parent.mkdir(parents=True)
                path.touch()
            (root / "runtime/portable.json").write_text(json.dumps({
                "format": "sakuratts-portable-v1", "workers": workers}))
            original = {"frontend_python": "Z:/old/frontend.exe", "acoustic_python": "Z:/old/acoustic.exe"}
            with patch.dict(os.environ, SAKURATTS_BUNDLE_ROOT=str(root)):
                configured = model_config(original)
                preparation = preparation_settings(original)
            for role, name in workers.items():
                self.assertEqual(configured[role + "_python"], str(root / name))
                self.assertEqual(preparation[role + "_python"], str(root / name))
            self.assertEqual(original["frontend_python"], "Z:/old/frontend.exe")

    def test_portable_worker_path_cannot_escape_the_installation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve() / "bundle"
            (root / "runtime").mkdir(parents=True)
            (root.parent / "outside.exe").touch()
            (root / "runtime/portable.json").write_text(json.dumps({
                "format": "sakuratts-portable-v1", "workers": {"frontend": "../outside.exe"}}))
            with patch.dict(os.environ, SAKURATTS_BUNDLE_ROOT=str(root)):
                for configure in (model_config, preparation_settings):
                    with self.subTest(configure=configure.__name__), self.assertRaisesRegex(ValueError, "inside"):
                        configure({})

    def test_acoustic_worker_discovers_shared_main_cuda_libraries(self):
        from sakuratts.backends.cuda import runtime
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            shared = root / "runtime/main/Lib/site-packages/nvidia/cublas/bin"
            shared.mkdir(parents=True)
            (root / "runtime/portable.json").write_text('{"format":"sakuratts-portable-v1"}')
            with patch.dict(os.environ, SAKURATTS_BUNDLE_ROOT=str(root)), \
                 patch.object(sys, "executable", str(root / "runtime/acoustic/python.exe")), \
                 patch.object(sys, "path", []), patch.object(runtime, "_configured_paths", set()), \
                 patch.object(runtime, "_dll_handles", []), patch.object(os, "add_dll_directory", create=True) as add:
                self.assertIn(shared, runtime.configure_cuda())
                if os.name == "nt":
                    add.assert_called_once_with(str(shared))

    def test_missing_worker_fails_without_developer_fallback(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            (root / "runtime").mkdir()
            (root / "runtime/portable.json").write_text('{"format":"sakuratts-portable-v1"}')
            with patch.dict(os.environ, SAKURATTS_BUNDLE_ROOT=str(root)):
                with self.assertRaises(FileNotFoundError):
                    model_config({"acoustic_python": sys.executable})


if __name__ == "__main__":
    unittest.main()
