# 研究归档

这里保存推理实现的来源、测量工具和失败记录，供维护者复现。普通使用从仓库首页和 `docs/` 进入；wheel、源码包及默认产品测试均不依赖此目录。

| 目录 | 内容 |
| --- | --- |
| `notes/` | 性能、内存、兼容性总结和早期路线记录 |
| `experiments/` | 逐次实验记录、已引用 JSON 和复现配置 |
| `tools/` | 专项诊断、回放和依赖实验数据的打包工具 |
| `tests/` | 实验工具回归测试 |

在安装开发依赖的 Git checkout 中运行：

```powershell
python research/run_tests.py
python research/compare_official.py --help
```

普通完整请求基准使用 `sakuratts benchmark`，固定语料在 `benchmarks/cases/`。实验输出写入被 Git 忽略的 `outputs/`、`results/` 或 `artifacts/`。

报告中的设备、模型和绝对路径属于当时记录。归档不会使数值失败变成通过；重跑需要准备对应平台、官方源码和模型资源。

CPU / AMD 的当前入口只保留 CPU `int8` 和 DirectML `fp16`，默认参数见[推理档位](../docs/inference-profiles.md)。下列历史实验仍保留已停用配置的数据和失败记录，不作为当前可选档位。

文档中的早期方案与交接记录按日期归档：

- [Windows V2 / V5 三后端验收](notes/windows-v2-v5-20261202.md)
- [SakuraTTS 与 GPT-SoVITS 的 Mac 多语种对照](notes/macos-multilingual-comparison-20261123.md)
- [Windows 普通话合成与语言整合包](notes/windows-mandarin-20261120.md)
- [Windows 普通话前端的系统内存、冷启动与热处理耗时](notes/windows-mandarin-frontend-memory-20261120.md)
- [RTX 5070 Ti 中日英统一档位、专用显存和 HTTP 耗时](notes/windows-cuda-multilingual-20261120.md)
- [原生 GPU 初始方案](notes/native-gpu-runtime-proposal-20260919.md)
- [Mac 日文运行与部署](notes/japanese-runtime-20260920.md)
- [Windows 接续与便携验收格式](notes/windows-handoff-20260920.md)
- [兼容性证据汇总](notes/compatibility-evidence-20260920.md)
- [GPT-SoVITS 普通包与 NVIDIA 50 系包依赖对比](../docs/research/2026-09-20-gpt-sovits-package-comparison.md)
- [固定版本上游与本地整合包核查](notes/architecture-audit-20260922.md)
- [早期精简运行包压缩与运行检查](notes/portable-runtime-bundle-20260922.md)
- [Radeon 780M：CPU / DirectML 与 Genie 对照](notes/cpu-directml-780m-20260927.md)
- [CPU GPT：统一 ONNX 图与 INT8 实验](notes/cpu-gpt-ort-20260927.md)
- [Radeon 780M：声码器混合 FP16](notes/directml-mixed-vocoder-780m-20260927.md)
- [CPU / Radeon 780M：完整请求与执行档位](notes/cpu-amd-performance-20260927.md)
- [CPU 与 AMD 独立精度：完整请求和试听](notes/cpu-amd-precision-listening-20260927.md)
- [Genie 与当前 CPU / AMD 配置：同机重测和试听](notes/genie-comparison-20260927.md)
- [DirectML GPT：静态图与 GPU KV](notes/directml-gpt-static-20260927.md)
- [DirectML：显卡选择、解码调度与卸载占用](notes/directml-host-overhead-20260927.md)
- [CPU / DirectML：全图 FP16 声学实验](notes/acoustic-fp16-finite-20260927.md)
