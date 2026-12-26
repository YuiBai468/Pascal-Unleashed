# Pascal Unleashed v3.0.0 · ComfyUI on Tesla P40

**P40 生图实测，XXX-Ray 每张采样从 23.61 秒降到 12.78 秒，Anima Turbo 从 19.31 秒降到 12.23 秒。**

On a Tesla P40, INT8 sampling reached **1.85×** on XXX-Ray and **1.58×** on Anima Turbo versus native FP32. Compare the same seeds below. The three presets trade image similarity for speed.

[下载 Windows x64 便携包 · Download](https://github.com/YuiBai468/Pascal-Unleashed/releases/download/v3.0.0/Pascal-Unleashed-v3.0.0-Windows-x64.zip) · [16 张原图与离线滑动对比 · Gallery](https://github.com/YuiBai468/Pascal-Unleashed/releases/download/v3.0.0/Pascal-Unleashed-v3.0.0-Gallery.zip) · [发布说明 · Release](https://github.com/YuiBai468/Pascal-Unleashed/releases/tag/v3.0.0) · [MIT-NOCLAUDE (MITNC-1.0)](LICENSE)

| P40 · batch 1 | FP32 原生 | Slow 低速 | Fast 高速 | INT8 | INT8 每张节省 |
| --- | ---: | ---: | ---: | ---: | ---: |
| XXX-Ray v1.1 DMD2 · 896 × 1152 · 10 步 | 23.61 s | 19.27 s | 17.10 s | **12.78 s** | **10.83 s · 45.9%** |
| Anima Turbo v1.1 · 1024 × 1024 · 8 步 | 19.31 s | 18.46 s | 14.36 s | **12.23 s** | **7.07 s · 36.6%** |

### XXX-Ray · 同一个 Seed，海面上有几只海鸥？

从左到右看灯塔下方的海面，FP32 和低速档各有两只海鸥，高速档三只，INT8 四只。再看第二行左下角的闹钟，指针也跟着变了。

![XXX-Ray on Tesla P40. Native FP32, Slow, Fast and INT8, from left to right.](gallery/xxx.png)

### Anima Turbo · 看猫毛、窗框和远处的屋顶

高速档每张少等 **4.94 秒**，橘猫图与 FP32 的 SSIM 为 **0.9402**。INT8 又省了约 2.13 秒，猫毛更蓬松，窗外的建筑和光线也有明显变化。

![Anima Turbo on Tesla P40. Same prompts, seeds and sampling settings in each row.](gallery/turbo.png)

**怎么选**　想尽量复现原图选 **Slow**，日常看效果选 **Fast**，批量试提示词选 **INT8**。需要原生计算时选 **Native**。四个场景对 FP32 的平均 SSIM 分别为 0.9864、0.8717、0.6195。SSIM 衡量同一张图的结构相似度，不能当成审美评分。

**Timing**　每格是预热后三次采样的均值，灯塔两次、橘猫一次。计入首次权重量化，排除模型加载、提示词编码、首次 PTX 编译、VAE 解码和存盘。INT8 在单次采样内缓存权重，Slow 和 Fast 关闭权重缓存。速度和构图变化取决于显卡、模型与输入。

[实测数据 · Timing](results/timing.csv) · [逐图指标 · SSIM](results/quality.csv) · [24 次原始记录 · Runs](results/comparison)


## 在 ComfyUI 里运行 · Quick start

1. 下载 **Windows-x64.zip** 并完整解压，保留相对目录。已有 v2 用户可并排使用。请关闭同进程内其他 Linear 加速补丁，避免重复加载开发版节点。
2. 用 PowerShell 在解压后的项目目录运行下方命令。将路径换成包含 `main.py` 的 ComfyUI 目录。脚本默认使用其中的 `.venv`，也可以用 `-PythonExe` 指向已有的 ComfyUI Python。
3. 打开 [本地界面](http://127.0.0.1:8197/)，拖入 [示例工作流](workflows)，选择本机模型。在 **Pascal v3 · Adaptive KSampler** 的 `backend` 下拉框中切换 `slow`、`fast`、`int8` 或 `native`。两个示例均默认选用 `slow`。对照时保持种子固定。

```powershell
.\Start-ComfyV3.ps1 -ComfyRoot 'D:\ComfyUI'
```

Extract the entire Windows x64 ZIP. Run the command above from the extracted project with your ComfyUI path, then import an example workflow. Choose **Slow** for fidelity, **Fast** for a balance or **INT8** for quick previews. **Native** runs the original sampler. The launcher starts a local FP32 instance on port 8197. Supply your own checkpoints, NVIDIA driver and CUDA 12 PyTorch environment with Pascal support.

**实测环境**　Windows x64、Tesla P40 24 GB、PyTorch 2.12.1+cu126、FP32 模型。每个进程串行采样。普通 INT8 对去噪阶段的 FP32 Linear 使用 W8A8 与 INT32 累加，其余运算沿用原有路径。测试中保留了 FP32 权重，量化缓存另占约 1.92 / 2.08 GiB。权重在单次采样期间须保持不变。低显存、动态修改权重或需要严格复现时建议选 `native`。下载包不含模型或 CUDA 库。


## 重建和验收 · Build and verify

GitHub 源码目录为 `pascal-unleashed-v3/`。下载便携包可直接使用预编译的 DLL、PTX、Python 接口和工作流。从源码重建请保留整个 v3 目录，进入该目录后运行下方命令。测试使用 Python 3.12、NumPy、Zig 0.15.2、支持 compute_61 的 CUDA 12.6 NVRTC 和 cuBLAS。默认从 PyTorch 的 `torch/lib` 查找 CUDA DLL，也可指定 `-Cuda12Directory`。

```powershell
.\src\build.ps1 -Zig zig
$env:PYTHONPATH = (Resolve-Path .\src\python).Path
$env:PASCAL_UNLEASHED_DLL = (Resolve-Path .\src\build\bin\PascalUnleashed.dll).Path
$env:PASCAL_CUDA_DLLS = python -c "import torch,pathlib; print(pathlib.Path(torch.__file__).parent/'lib')"
python .\src\tools\verify.py --output .\results\local-sdk.json
python .\lab\int8_test.py
```

在装有示例工作流所需 FP32 模型的 P40 上，可用 ComfyUI 的 Python 环境做节点测试和完整灯塔图复测。测试脚本仅用于可信的本地 safetensors，启用单 GPU 模式以降低主机内存需求。实际界面使用标准 ComfyUI 模型加载器，所需系统内存可能更高。

```powershell
$ci = 'D:\ComfyUI'
$py = Join-Path $ci '.venv\Scripts\python.exe'
& $py -B .\lab\node_test.py $ci
& $py -B .\lab\render_test.py turbo --comfy $ci
& $py -B .\lab\render_test.py xxx --comfy $ci
```

原始横评用 dev2 的 Slow、Fast 与独立的普通 W8A8 实现，测量各模式的预热采样均值。v3.0.0 编译的两份 PTX 与对应横评版本逐字节相同。正式版还用同一台机器、同一模型和种子重新调用采样节点，以下两组灯塔图共八张与对照像素哈希完全一致。复测计时包含节点初始化和关闭，单独列出。硬件、运行库和模型不同可能无法复现相同像素哈希。

[Anima 复测](results/release-turbo.json) · [XXX-Ray 复测](results/release-xxx.json) · [INT8 算子验证](results/w8a8-check.json) · [SDK 验收](results/release-sdk.json)

## 算子与接口

- `slow` 在矩形矩阵上使用分组偏移、双路 DP4A 与浮点补偿。扩展路径覆盖 M、N 至少 128 且 K 在 256–8192 范围内的合适矩阵，内部补齐不对齐尺寸。保留数值保护和 4096³ 专用路径。
- `fast` 使用向量化编码、动态分块与融合写回。两个档位均根据 Linear 的形状和近期保护结果，跳过预计不划算的计算。
- `int8` 面向 ComfyUI 和 PyTorch 推理，采用激活逐行、权重逐输出通道的对称量化，每行的绝对最大值除以 127 得到尺度。cuBLAS 执行 INT8 × INT8，INT32 累加，再恢复 FP32 并加偏置。输入应为有限值。该模式没有 Slow 和 Fast 的异常值保护。
- C/C++、NumPy 继续使用原有的 Slow 和 Fast 接口。4096³ 特定高斯输入的误差目标不能外推到任意矩阵或图片质量。其他 GPU 尚未验证。

[SDK 与 PyTorch 用法](src/API.md) · [方阵与矩形实测](DEV2.md) · [低速档排查记录](RESULTS.md) · [许可证](LICENSE)

## 许可协议 · License

本项目采用 [MIT-NOCLAUDE（MITNC-1.0）](LICENSE)，源码公开。第 2 条明确排除 Anthropic 及条款定义的相关主体。独立用户为自身目的选用工具的规定见第 2(c) 条。再分发时请保留版权声明、授权声明及第 2 条。

This project is source-available under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). Section 2 excludes Anthropic and related parties as defined in the license. See Section 2(c) for independent users. The SPDX identifier is `LicenseRef-MITNC-1.0`.
