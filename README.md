# Pascal Unleashed v2.0.0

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

源码采用 [MIT 许可证](pascal-unleashed-v2/LICENSE)。CUDA 库和驱动由用户环境提供。

[v1.0.0 历史发行版](https://github.com/YuiBai468/Pascal-Unleashed/releases/tag/v1.0.0)
