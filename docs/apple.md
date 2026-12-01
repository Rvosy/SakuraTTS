# Apple M 系列推理

`backend="mlx"` 支持原生 V2、V2Pro、V2ProPlus、V5 Turbo 和 V5 Dev，声学精度均为 FP32。公共 Engine、CLI 和 HTTP 共用这条路径。原始 `.ckpt` / `.pth` 转换、新参考编码使用独立的 CPU 准备环境；日常推理不导入 PyTorch。

## 整合包

Apple silicon 整合包自带 Python、MLX、日文依赖和 FFmpeg，完整包另带准备组件。模型和参考音频由使用者提供。解压到可写目录后：

1. 运行 `check-runtime.command`，检查包内解释器和 Metal。
2. 将自己的 GPT 与 SoVITS 权重放入 `models/`，复制 `configs/tts_infer.example.yaml` 为 `configs/tts_infer.yaml`，填写权重路径。
3. 运行 `start-server.command`。首次加载转换模型，首次 `/tts` 请求编码参考，之后复用包内缓存。

请求格式见 [API V2](api-v2-guide.md)。显式启用休眠使用 `./start-server.command --runtime-mode managed`；`minimum-memory` 的 HTTP 使用要求与其他后端相同，须启用 managed 模式。

构建目标、依赖选择、打包和离线验收见 [Mac 整合包指南](portable-macos.md)。当前构建目标为 macOS 14 或更高版本的 Apple silicon；V2Pro 与 V2ProPlus 的真机范围见下文验证记录。最低系统版本由包内清单声明，Intel Mac 不使用这个 arm64 包。

## 源码安装与转换

使用原生 arm64 Python，安装主环境：

```sh
python -m pip install -e '.[mlx,japanese,server]'
sakuratts doctor --backend mlx --japanese
```

V5 转换使用 GPT-SoVITS `6d51ffce` 的声学结构。完整包带有 V5 公共 Vocoder，源码安装可将其放在上游 `GPT_SoVITS/pretrained_models/gsv-v5-pretrained/vocoder.pth`，或用 `--v5-vocoder` 指定。准备解释器的依赖、辅助权重与词典须齐全，不能仅安装主运行依赖。

```sh
sakuratts convert --backend mlx \
  --gpt /path/to/voice.ckpt --sovits /path/to/voice.pth \
  --official-source /path/to/GPT-SoVITS --python /path/to/preparation/bin/python3 \
  --language-model /path/to/lid.176.bin \
  --reference /path/to/reference.wav --reference-text '参考音声です。' \
  --output models/voice
sakuratts tts models/voice --backend mlx --text 'こんにちは。' --output outputs/hello.wav
```

已有预制资源仍可用 `sakuratts convert --config OLD --output NEW` 打包。配置声明 `backend.preferred: mlx`。V2 / Pro / Plus 使用 `sakuratts-sovits-decode-fp32-v1`，V5 使用 `sakuratts-cfm-mlx-v1`，按条件编码、DiT 和 Vocoder 分别保存权重。

```python
from sakuratts import Engine

with Engine.load("models/voice", backend="mlx", profile="low-memory") as engine:
    audio = engine.synthesize("こんにちは。")
```

HTTP 可以读取预制模型，也可通过 `--tts-config` 指定原始权重自动转换。源码安装时在 YAML 的 `sakuratts` 中填写 `backend: mlx`、`official_source`、`python` 和需要的 `language_model`；完整整合包自动绑定准备组件。新参考需保留原始权重，预制参考只作为匹配音频的缓存。

## 精度与模型限制

GPT Prefill 在 CPU 使用 FP64，decode 在 Metal 使用 FP32。V2 / Pro / Plus 声学 encoder 在 CPU 使用 FP32，flow / decoder 在 Metal 使用 FP32。V5 的条件编码、DiT 和 HiFi-GAN 均在 Metal 使用 FP32，原生采样率为 48 kHz。这些阶段写入合成报告。采用混合执行路径的数值依据见[历史真机实验](../research/notes/compatibility-evidence-20260920.md)。

`fp32` 保留模型和请求缓存。`low-memory` 在语义生成后释放 GPT 请求状态。`minimum-memory` 让 GPT 与声学模型错峰加载，同时按顺序加载 V5 条件编码器、DiT 和 Vocoder。一次合成的全部窗口和迭代步共享同一个 DiT。定义集中在[推理档位](inference-profiles.md)。选择 MLX 不会自动切换其他后端。

V2、V2Pro 与 V2ProPlus 共用转换和推理路径，按检查点配置选择声码器宽度和上采样参数。参考条件必须与声学模型家族一致。V5 参考 mel 和风格条件来自音频，参考条件编码还使用当前转写的音素。Turbo 默认 4 步、CFG 0，Dev 默认 32 步、CFG 1.30。

## 验证

`tests/test_mlx_runtime.py` 验证公共请求、切换失败恢复、取消与回收，计算部分使用替身。`tests/test_v5_mlx.py` 在 Metal 上运行小型原生网络，对照固定上游的 DiT 输出，并验证跨窗合成与三阶段权重释放。真机生命周期检查使用包内解释器运行 `scripts/verify_mlx_runtime.py`，检查三种内存策略、连续请求、处理中取消及恢复，输出音频和报告。整合包首次使用与搬迁用 `scripts/verify_portable_first_use.py` 验证。

2026-12-01 在 Apple M4 上使用官方 V5 Turbo、V5 Dev 和公共 Vocoder，与 `6d51ffce` 的 PyTorch FP32 对照。两端使用相同的 8 个参考 token、12 个目标 token、参考和目标 phones、合成的 ge、32 帧参考 mel 及初始噪声。每次生成 23,040 个 48 kHz 样点。常驻与错峰均得到下表结果。

| 官方权重 | 步数 / CFG | 参考条件最大绝对误差 | 波形最大绝对误差 | 波形均方根误差 |
| --- | --- | --- | --- | --- |
| Turbo | 4 / 0 | 9.54 × 10⁻⁷ | 4.96 × 10⁻⁶ | 4.96 × 10⁻⁷ |
| Dev | 32 / 1.30 | 1.19 × 10⁻⁶ | 1.38 × 10⁻⁶ | 1.63 × 10⁻⁷ |

同一台 M4 以官方 `s1v3.ckpt` 和 Turbo 的原始 S2 权重启动 HTTP，使用 3.86 秒的英语合成语音作参考，合成 “Good morning.”。默认参数下 MLX `fp32` 输出 41,280 个样点，CPU ORT `balanced` 输出 43,200 个样点，均为 48 kHz。更换参考转写并显式指定 2 步、CFG 0.1 后，两端都复用了音频条件，各新增一份联合条件。MLX 通过 `/set_sovits_weights` 切至 Dev 后，用默认 32 步、CFG 1.30 输出 41,280 个样点。

M4 上的 [V2Pro 完整包验收](../research/notes/macos-portable-20261004.md)与 [V2ProPlus 数值、生命周期及整合包验收](../research/notes/mlx-v2proplus-20261004.md)分别保留原始结果。功能和数值通过不代替人工听音、最低系统和其他设备测试。
