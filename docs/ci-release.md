# GitHub Actions 整合包预览发布

工作流为 [portable-preview.yml](../.github/workflows/portable-preview.yml)，上传到 [SuzushimaArisu/SakuraTTS](https://modelscope.cn/models/SuzushimaArisu/SakuraTTS)。仓库 Secret `MODELSCOPE_TOKEN` 保存该魔搭仓库的写入令牌；令牌只交给上传步骤，不进入构建输入或产物。

Windows x64 和 Apple silicon 各构建日英、中日英两个完整包。Windows 使用 7z，macOS 使用 tar.gz。文件名以六位发布日期结尾，如 `SakuraTTS-mac-arm64-zh-ja-en-261203.tar.gz`。同一天的第二次发布使用 `261203-2`。

## 运行环境输入

`runtime-base-20261004` GitHub Release 草稿保存固定运行环境输入，来源是已完成本机联调的完整包。它不是用户发行版；Windows 输入分成两段，构建时顺序拼接。下载脚本见 [fetch_ci_base.py](../scripts/fetch_ci_base.py)。GitHub 的 Release 草稿仅向具备推送权限的调用者可见，因此构建任务使用自身令牌的 `contents: write` 权限访问草稿；任务不写入 GitHub 仓库，不公开草稿下载地址。

每次发行从检出的源码重新构建 wheel，完整替换旧产品模块和启动器，重新生成版本与源码身份；准备环境和推理依赖以固定基包为基础；英文依赖按 `pyproject.toml` 的 `english` extra 补齐，离线英文资源从基包草稿下载并校验 SHA-256。装配脚本检查完整依赖闭包，已有依赖版本不兼容时仍会失败。这不是从空环境重新编译所有第三方依赖的工作流。

FFmpeg 单独从固定的 7.1.2 源码编译，保留音频解码、PCM、AAC 和 Ogg 输出。源码、构建脚本与实际许可一同进入整合包，详见[辅助资源声明](third-party/portable-resources.md)。原基包的音频工具会被替换。编译结果按平台、FFmpeg 版本和构建脚本缓存；命中缓存后跳过编译工具安装与编译，源码和许可证仍随包分发。

更新基包时，在对应平台按[Windows 指南](portable-bundle.md)和[macOS 指南](portable-macos.md)重新准备并验收运行环境，保存为新版本输入，再修改下载脚本中的固定版本与文件名。保留原输入，避免历史构建因依赖漂移失效。

两个平台的中日英包共用[本地导出工具](chinese-frontend.md)。发布输入为根目录名为 `chinese/` 的 tar.gz，包含清单、模型、词典和来源材料；文件名为 `chinese-frontend.tar.gz`，存放在同一基包草稿中。公开上传前核对[普通话资源声明](third-party/mandarin-resources.md)。

## 触发与验收

项目统一在 `main` 维护。提交、推送代码都不会构建或上传整合包；发布只由 Actions 的手动入口触发。

发布步骤：推送需要发布的代码到 `main`，打开仓库 **Actions → 构建并发布整合包预览 → Run workflow**，选择 `main` 并运行。该操作会构建 Windows 和 macOS 包、执行检查并上传魔搭；两平台均成功后更新下载入口。未点击运行时，魔搭保持上一版。

平台任务并行构建，各自交付压缩包和压缩报告。发布任务收齐四个产物后统一上传。

- 两平台使用包内解释器比对离线英文前端与上游样例。
- Windows 在 CPU 上检查矩阵运算、原始模型转换、合成、空闲卸载和进程退出。两个 Windows 语言包共用按上游版本保存的 Actions 缓存。缓存未命中时，各 runner 将验收权重下载到本机，通过 `--gpt` 和 `--sovits` 交给验收脚本。解压包的真人参考验收见 [Windows 整合包](portable-bundle.md#验证范围)。
- macOS 使用 macOS 15 Apple silicon runner 检查包内导入、MLX CPU 运算及 managed HTTP 未加载模型启动。Mac 中日英包另用包内解释器处理普通话文本并提取 BERT 特征。FFmpeg 的最低部署版本为 macOS 14。Metal 合成仍需具备相应硬件加速的 Mac 验收。
- CUDA、DirectML 合成、峰值显存和人工听音需要独立真机证据，不以构建成功代替。

运行报告和压缩报告通过 Actions artifact 保存。整合包通过不做二次压缩的临时 artifact 交给 Ubuntu 上传任务，保留期由工作流的 `retention-days` 定义。压缩和上传进度写入 Actions 日志。原始错误与首次失败原因必须调查清楚后修复，不设置自动重跑。

## 魔搭目录与更新入口

当前四个包保存在 `previews/<发布日期>/`，由下载页直接链接。在线插件从 `latest-preview.json` 的 `packages` 按平台选取唯一的日英默认包。两个中日英包列在 `variants` 中，可从插件设置手动导入。发布任务核对四个远端文件的大小，再切换下载页和索引。两个入口通过魔搭审核且公开内容与本次发布一致后，清理旧包和配套校验文件。魔搭撤回入口时保留原下载文件。
