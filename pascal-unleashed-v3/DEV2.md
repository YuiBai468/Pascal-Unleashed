# Pascal Unleashed v3 dev2 · Tesla P40

验收要求为 4096³ 高精度档的相对 Frobenius 误差严格低于 0.1%，等效吞吐至少 18.7 TFLOPS。每组预热至少 1000 ms，取 39 次 CUDA 事件耗时的中位数。原始 FP16 输入已经在显存中，计时包含编码、数值保护、乘法、补偿与 FP32 写回。参考值由 NumPy 用 FP64 独立计算全部 16,777,216 项。这里的 T 按 2MNK 除以设备时间计算。

## 交付版本

| 高精度测试 | 范围（T） | 中位数（T） | 最大误差 | 双达标 |
|---|---:|---:|---:|---:|
| [标准与补充种子，双档交替](results/both.json) | 18.679–18.805 | 18.724 | 0.099300% | 6/8 |
| [八个新种子，单测高精度档](results/fresh.json) | 18.750–18.792 | 18.782 | 0.099396% | 8/8 |
| [原八个种子，单测高精度档](results/repeat-dev2.json) | 18.757–18.786 | 18.777 | 0.099300% | 8/8 |

共 16 个不同种子，24 组，无回退。合计中位数 **18.778 T**，最大误差 **0.099396%**。24/24 组精度过线，22/24 组同时过线。未同时达标的记录按测试顺序为101（18.695 T）、1709（18.679 T）。吞吐受运行状态影响，不能保证每次均达到 18.7 T。

对照测试在同一个进程加载两版 DLL，每个种子交替采样各 80 次。五组的设备中位耗时均缩短，幅度为 36.6–51.3 微秒。dev0 的五组吞吐中位数为 18.673 T，dev2 为 18.781 T。详见 [交替对照](results/pairs.json)。其中 relative_output_difference 衡量两个版本输出的差异，独立 FP64 误差请看上表。

本轮 [旧版复测](results/start.json) 和 [中间候选](results/testA.json) 单独保留。高速档不改算法，随包 DLL 的 8 组实测见 [双档记录](results/both.json)。

## 实现与限制

- 仅变更原来使用 4096³ 专用内核的高精度计算。分段表让同一小区间的 32 个位置共用一对初值、一个跳变量和一个切换位置。正负值共用表，每侧新表 10,164 字节。矩形计算仍使用原有的独立码表。使用独立合成输入拟合，构建时检查全部有效索引。
- 复用每行平方和检查非有限值。4096 个有限 FP16 的平方和远低于 FP32 上限。检查失败的行在查表前退出，由原有保护逻辑决定回退或拒算。原始同列异常值检查保持开启。
- [64 个非有限输入](results/interval-guards.json)、[跨流与批量](results/streams-dev2.json)、[SDK](results/sdk-dev2.json)、[非连续输出与缓存保护](results/guards-dev2.json) 均已通过。跨流检查把同一版 DLL 的两个独立加载实例作对照，比较默认流与非默认流的逐位结果。
- [16 种形状回归](results/rectangles-dev2.json) 的抽样误差与回退决定和上版一致。0.1% 仅为指定方阵高斯测试的验收线。K 为 5120、6144、8192 的部分矩形样本仍超过 0.1%。不保证任意输入分布、任意形状或生成图像都满足这一误差。
- 本轮验证了两个 ComfyUI 工作流的节点加载与采样后补丁恢复，未重跑完整生图。上一轮的真实模型记录中没有 4096³ 调用，不能把本次的方阵收益直接计入采样速度。[原版记录](RESULTS.md) 仅作历史对照。

## 复现

从本目录执行，直接运行 lab/summary.py 只需 Python 标准库。GPU 复测使用本机 Python、NumPy、CUDA 12 cuBLAS。若要重建，先运行 lab/interval.py 生成表，再按 [构建说明](RESULTS.md) 调用 src/build.ps1。使用完整目录，避免同时启用两个 v3 节点。

~~~powershell
python .\lab\summary.py
$env:PYTHONPATH = (Resolve-Path .\src\python).Path
$env:PASCAL_CUDA_DLLS = python -c "import torch,pathlib; print(pathlib.Path(torch.__file__).parent/'lib')"
$env:PASCAL_UNLEASHED_DLL = (Resolve-Path .\src\build\bin\PascalUnleashed.dll).Path
$env:OPENBLAS_NUM_THREADS = '4'
python .\src\tools\check_4096.py --seeds 2109 43 101 1709 20261126 713 99289 173011 --samples 39 --warmup-ms 1000 --output .\results\local-both.json
python .\src\tools\check_4096.py --modes slow --seeds 50617 251213 61347 702239 16235 72613 47877 903115 --samples 39 --warmup-ms 1000 --output .\results\local-fresh.json
~~~
