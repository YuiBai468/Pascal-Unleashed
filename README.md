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

![XXX-Ray on Tesla P40. Native FP32, Slow, Fast and INT8, from left to right.](pascal-unleashed-v3/gallery/xxx.png)

### Anima Turbo · 看猫毛、窗框和远处的屋顶

高速档每张少等 **4.94 秒**，橘猫图与 FP32 的 SSIM 为 **0.9402**。INT8 又省了约 2.13 秒，猫毛更蓬松，窗外的建筑和光线也有明显变化。

![Anima Turbo on Tesla P40. Same prompts, seeds and sampling settings in each row.](pascal-unleashed-v3/gallery/turbo.png)

**怎么选**　想尽量复现原图选 **Slow**，日常看效果选 **Fast**，批量试提示词选 **INT8**。需要原生计算时选 **Native**。四个场景对 FP32 的平均 SSIM 分别为 0.9864、0.8717、0.6195。SSIM 衡量同一张图的结构相似度，不能当成审美评分。

**Timing**　每格是预热后三次采样的均值，灯塔两次、橘猫一次。计入首次权重量化，排除模型加载、提示词编码、首次 PTX 编译、VAE 解码和存盘。INT8 在单次采样内缓存权重，Slow 和 Fast 关闭权重缓存。速度和构图变化取决于显卡、模型与输入。

[实测数据 · Timing](pascal-unleashed-v3/results/timing.csv) · [逐图指标 · SSIM](pascal-unleashed-v3/results/quality.csv) · [24 次原始记录 · Runs](pascal-unleashed-v3/results/comparison)


## 在 ComfyUI 里运行 · Quick start

1. 下载 **Windows-x64.zip** 并完整解压，保留相对目录。已有 v2 用户可并排使用。请关闭同进程内其他 Linear 加速补丁，避免重复加载开发版节点。
2. 用 PowerShell 在解压后的项目目录运行下方命令。将路径换成包含 `main.py` 的 ComfyUI 目录。脚本默认使用其中的 `.venv`，也可以用 `-PythonExe` 指向已有的 ComfyUI Python。
3. 打开 [本地界面](http://127.0.0.1:8197/)，拖入 [示例工作流](pascal-unleashed-v3/workflows)，选择本机模型。在 **Pascal v3 · Adaptive KSampler** 的 `backend` 下拉框中切换 `slow`、`fast`、`int8` 或 `native`。两个示例均默认选用 `slow`。对照时保持种子固定。

```powershell
.\Start-ComfyV3.ps1 -ComfyRoot 'D:\ComfyUI'
```

Extract the entire Windows x64 ZIP. Run the command above from the extracted project with your ComfyUI path, then import an example workflow. Choose **Slow** for fidelity, **Fast** for a balance or **INT8** for quick previews. **Native** runs the original sampler. The launcher starts a local FP32 instance on port 8197. Supply your own checkpoints, NVIDIA driver and CUDA 12 PyTorch environment with Pascal support.

**实测环境**　Windows x64、Tesla P40 24 GB、PyTorch 2.12.1+cu126、FP32 模型。每个进程串行采样。普通 INT8 对去噪阶段的 FP32 Linear 使用 W8A8 与 INT32 累加，其余运算沿用原有路径。测试中保留了 FP32 权重，量化缓存另占约 1.92 / 2.08 GiB。权重在单次采样期间须保持不变。低显存、动态修改权重或需要严格复现时建议选 `native`。下载包不含模型或 CUDA 库。


[v3 使用与构建说明 · Build](pascal-unleashed-v3/README.md) · [PyTorch / SDK](pascal-unleashed-v3/src/API.md) · [v2 控制面板 · Legacy panel](https://github.com/YuiBai468/Pascal-Unleashed/releases/tag/v2.0.0) · [MITNC-1.0](LICENSE)

---

## 许可协议 · License

本项目采用 [MIT-NOCLAUDE（MITNC-1.0）](LICENSE)，源码公开。第 2 条明确排除 Anthropic 及条款定义的相关主体。独立用户为自身目的选用工具的规定见第 2(c) 条。再分发时请保留版权声明、授权声明及第 2 条。

This project is source-available under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). Section 2 excludes Anthropic and related parties as defined in the license. See Section 2(c) for independent users. The SPDX identifier is `LicenseRef-MITNC-1.0`.

<details>
<summary>历史版本 · v2.0.0 SDK, Windows panel and benchmarks</summary>

# Pascal Unleashed v2.0.0

**Practical accelerated GEMM for NVIDIA Pascal GPUs on Windows — FP16 inputs, INT8/DP4A computation, FP32 output.**

[English](#overview) · [简体中文](#中文文档) · [Download v2.0.0](https://github.com/YuiBai468/Pascal-Unleashed/releases/tag/v2.0.0) · [MIT + NO CLAUDE (MITNC-1.0) License](LICENSE)

## Overview

Pascal Unleashed is an experimental source-available GEMM runtime for older CUDA hardware. It encodes supported FP16 matrices for INT8 computation using DP4A, reconstructs the result, and retains native fallback paths. The goal is to make useful matrix workloads faster on inexpensive legacy GPUs without requiring Tensor Cores.

The v2.0.0 release is validated on a Tesla P40 (compute capability 6.1), with a Windows x64 control panel, CUDA/C/C++ SDK, NumPy and PyTorch inference interfaces, and process-level opt-in acceleration. Existing CUDA device buffers can be used directly.

## Reproducible performance on Tesla P40

| Mode | End-to-end effective throughput | Observed relative Frobenius error | Test groups |
| --- | ---: | ---: | ---: |
| Fast | 22.664–22.872 T/s | 0.498069–0.499476% | 17 |
| Slow | 18.665–18.758 T/s | 0.099309–0.099574% | 10 |

These are maintainer-run measurements for 4096 × 4096 × 4096 GEMM with independent Gaussian FP16 inputs already in GPU memory and FP32 output. Accuracy is measured against NumPy FP64 GEMM across all 16,777,216 output elements. Throughput is logical 2MNK divided by elapsed CUDA-event time, including encoding, transposition, GEMM, reconstruction and writeback. It is **effective GEMM throughput, not native FP16 hardware FLOPS**. Results do not establish universal error bounds or performance on arbitrary model layers.

- [Benchmark methodology, raw measurements and reproduction commands](pascal-unleashed-v2/BENCHMARKS.md)
- [Mathematical derivation and research](pascal-unleashed-v2/RESEARCH.md)
- [Compatibility and known limitations](pascal-unleashed-v2/COMPATIBILITY.md)

## Quick start

1. Download the Windows installer or portable archive from the [v2.0.0 release](https://github.com/YuiBai468/Pascal-Unleashed/releases/tag/v2.0.0). For the portable version, extract the archive and run `PascalUnleashedPanel.exe`.
2. Select your Tesla P40 and configure the CUDA 12 library directory (for PyTorch, its `torch/lib` directory may be used). Check the backend.
3. Open the matrix benchmark, select the 4096³ shape and run the fast and slow modes to compare throughput and numerical error with native computation.
4. To integrate with an existing Python inference application, configure the interpreter and script in the panel or use the documented SDK. Verify actual DP4A execution rather than assuming that every operation is accelerated.

See the [installation guide](pascal-unleashed-v2/INSTALL.md) and [API reference](pascal-unleashed-v2/API.md) for C/C++, CUDA, Python and PyTorch examples.

## Scope and limitations

- Only Tesla P40 on Windows x64 has been validated as a release test platform; other compute capability 6.1 GPUs need independent testing.
- The library accelerates supported matrix multiplication, not every operation, full training or arbitrary CUDA applications.
- Quantization error depends on input distribution, outliers and cancellation. Compare actual workloads with native computation before relying on the accelerated path.
- CUDA 12 libraries and NVIDIA drivers are provided by the user's environment. Unsupported calls may fall back to native computation.
- Linux support and broader GPU compatibility are not established.

## Releases and contributing

[v2.0.0 (2026-12-07)](https://github.com/YuiBai468/Pascal-Unleashed/releases/tag/v2.0.0) provides two acceleration modes, a Windows installer, portable archive, Python wheel, source and checksum manifest. [v1.0.0 (2026-11-25)](https://github.com/YuiBai468/Pascal-Unleashed/releases/tag/v1.0.0) preserves the original runtime and research milestones.

The source build requires Python 3.12, NumPy, Zig 0.15.2, .NET Framework 4.x and CUDA 12 NVRTC/cuBLAS; see the original build instructions below. The project is licensed under MITNC-1.0.

Independent reproductions, compatibility reports, numerical failure cases and integration contributions are welcome. Please include GPU model, driver/CUDA versions, matrix shapes, mode, timing method and error reference when reporting results.

[Changelog](pascal-unleashed-v2/CHANGELOG.md) · [Roadmap](pascal-unleashed-v2/ROADMAP.md) · [Issues](https://github.com/YuiBai468/Pascal-Unleashed/issues)

---

## 中文文档


### Pascal Unleashed v2.0.0

Pascal Unleashed 是 Windows x64 上的 FP16 矩阵乘法计算库。它将支持的 GEMM 编码为 INT8，在 NVIDIA Pascal 上用 DP4A 执行乘加，再重构结果。支持已有 CUDA 显存、C/C++、NumPy 和 PyTorch 推理接入。本版在 Tesla P40 上验收。

## 下载与运行

1. 从 [v2.0.0 下载页](https://github.com/YuiBai468/Pascal-Unleashed/releases/tag/v2.0.0) 下载 Windows 安装器或便携包。便携包解压后运行 `PascalUnleashedPanel.exe`。
2. 在面板选择 Tesla P40。CUDA 12 PyTorch 用户可选择其 `torch\lib` 目录，CUDA Toolkit 用户可选择其 `bin` 目录，随后点击 **检查后端**。
3. 在 **矩阵 Benchmark** 选择 `4096³`，分别运行 **高速** 和 **低速**。表格显示吞吐、误差和相对原生计算的倍率。
4. 要接入自己的 Python 应用，在 **应用程序** 添加其 Python 解释器和脚本参数，选档后点击 **启动加速**。面板显示「已验证 DP4A 执行」表示应用已执行加速内核。

## 两档实测

| 档位 | Tesla P40 端到端吞吐 | 全矩阵相对误差上限 |
| --- | ---: | ---: |
| 高速 `fast` | 22.664–22.872 T/s | 0.499476% |
| 低速 `slow` | 18.665–18.758 T/s | 0.099574% |

数据来自独立高斯 FP16 的 `4096³` 测试，以 FP64 为参考。五组长预热测试中，低速三组达到 18.7 T/s，五组精度均低于 0.1%。原生计算用于基准、回退及 SDK 显式调用。其他形状和数据分布有各自的速度与误差。[数据与复测方法](pascal-unleashed-v2/BENCHMARKS.md)

## 从源码构建

在 Windows x64 上准备 Python 3.12、NumPy、Zig 0.15.2、.NET Framework 4.x 和 CUDA 12 的 NVRTC、cuBLAS。从源码包或仓库根目录运行下列命令，将 `$cuda12` 改为本机库目录。

```powershell
$cuda12 = 'C:\path\to\cuda12\bin'
& .\pascal-unleashed-v2\build.ps1 -Python python -Zig zig -Cuda12Directory $cuda12 -CompileOnly
```

面板和 SDK 示例位于 `pascal-unleashed-v2\build\bin`。省去 `-CompileOnly` 可在 `release\v2` 生成安装器、便携包和 Windows Python wheel。

## 文档

- [安装、配置和卸载](pascal-unleashed-v2/INSTALL.md)
- [C/C++、CUDA、Python 和 PyTorch 接口](pascal-unleashed-v2/API.md)
- [性能数据和数值误差](pascal-unleashed-v2/BENCHMARKS.md)
- [数学推导](pascal-unleashed-v2/RESEARCH.md) · [设备与应用兼容性](pascal-unleashed-v2/COMPATIBILITY.md)
- [版本历史](pascal-unleashed-v2/CHANGELOG.md) · [路线图](pascal-unleashed-v2/ROADMAP.md)

源码采用 [MIT + NO CLAUDE (MITNC-1.0) 许可证](pascal-unleashed-v2/LICENSE)。CUDA 库和驱动由用户环境提供。

[v1.0.0 历史发行版](https://github.com/YuiBai468/Pascal-Unleashed/releases/tag/v1.0.0)

</details>
