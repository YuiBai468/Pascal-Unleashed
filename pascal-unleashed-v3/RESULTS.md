> 本文为 v3 dev0 历史记录，文中“最终 DLL”指当时版本。dev2 的高精度 4096³ 验收记录请看 [本轮报告](DEV2.md)。

# P40 实测与复现

测试机为 Windows x64、Tesla P40 24 GB、驱动 582.78。ComfyUI 使用其虚拟环境的 PyTorch 2.12.1+cu126，推理启用 FP32。所有数字来自本机测试。矩阵、采样和图像指标分别计算。

## 为什么 v2 低速档会拖慢采样

在 Anima Turbo 8 步中按 FP32、v2 slow、v2 slow、FP32 的顺序运行。FP32 为 19.314 和 19.320 秒，v2 slow 为 20.964 和 21.075 秒，平均增加 8.8%。[原始记录](results/v2-turbo-1-slow.json)的 reasons 按 M、N、K、原因代码、次数排列。

- 一轮共 3,754 次 Linear，**没有一次 4096³**。只有 1,333 次走加速，1,437 次因形状走原生，984 次因数值检查回退。后者可能已经做过读取、转换、编码、检查和同步，之后还要做原生乘法。原因代码 3 汇总多条保护条件，不能进一步断言都由同一条检查触发。
- 4096×2048×8192 的 224 次全部触发值保护。4096×2048×2048 的 1,344 次中有 628 次触发，4096×8192×2048 的 224 次中有 99 次触发。这里尺寸顺序为 M×N×K。
- 加速分支也可能比原生慢。[3 步逐层记录](results/v2p-turbo-1-slow.json)中，512×2048×1024 的 168 次合计约 131 ms，其中 156 次使用加速。两次 FP32 对照分别为 52.4 和 52.1 ms。小矩阵节省的乘法时间不足以抵消额外开销。
- 情况随模型改变。XXX-Ray 的 3 步诊断中 v2 slow 为 7.045 秒，FP32 为 7.184 和 7.110 秒。2016×1280×1280 一组在 slow 中仍耗时约 1.42 秒，FP32 约 0.87 秒，其他大算子的收益抵消了它。逐层记录带计时开销，只用于定位。

v3 让 Linear 在进入 SDK 前先判断规模。min(M,N) 或 K 小于 512，或 MNK 小于 60 亿（slow）或 30 亿（fast）时直接走 PyTorch。slow 对 K≥8192 且 min(M,N)≤2048 的形状也先走原生。数值拒绝后短期跳过相同权重及尺寸。以 Anima slow 为例，686 次使用加速，2,186 次按开销跳过，761 次沿用近期拒绝决定，余下 121 次回退。减少无收益的尝试比单看加速调用数更重要。这套阈值来自本机样本，还没有在所有模型和显卡上校准。

## ComfyUI 实际采样

| 模型及设置 | FP32 前后两次均值 | v3 slow | v3 fast | slow / fast 节省的采样时间 |
|---|---:|---:|---:|---:|
| Anima Turbo v1.1，1024×1024，8 步 | 19.297 s | 18.558 s | 14.444 s | 3.83% / 25.15% |
| XXX-Ray v1.1 DMD2，896×1152，10 步 | 23.601 s | 19.351 s | 17.680 s | 18.01% / 25.09% |

两组均使用 batch 1、同一灯塔风景提示词、固定种子、不开权重缓存。Anima 为 182542122411276、euler/simple、CFG 1。XXX-Ray 为 249841237248077、lcm/exponential、CFG 1.2。每组先预热 2 步，再按 FP32、slow、fast、FP32 运行，两个加速档各一次。Anima 的两次 FP32 是 19.270 / 19.323 秒，XXX-Ray 是 23.627 / 23.575 秒。v3 slow 相对 v2 slow 在 Anima 减少约 11.7%。两次单独测试的初始化边界有差异，这个百分比只作参考。

计时覆盖实际 common_ksampler 和末尾 CUDA 同步，不含模型加载、文本编码、VAE 解码、文件保存或界面。v3 另计上下文初始化，约 0.047–0.128 秒，v2 首次引擎调用计入采样。首次编译 PTX 可能更久。8 GB 系统内存下常规加载遇到过提交失败，测试脚本仅在子进程中改用分段读入或文件映射，使用本机 ComfyUI 加载器和采样器。未改页面文件或原程序。完整模型数据来自矩形内核开发版，随后优化了 4096³ 专用路径和不足 16 项的末尾分组。两份模型加速记录中没有 4096³，K 均为 64 的倍数。原始数据见 [Anima slow](results/model-turbo-1-slow.json)、[Anima fast](results/model-turbo-2-fast.json)、[XXX-Ray slow](results/model-xxx-1-slow.json)、[XXX-Ray fast](results/model-xxx-2-fast.json)。

### 最终 DLL 换序复测

使用随包 DLL 和 PTX，按 FP32、fast、slow 各运行一次。相同模型、提示词和种子，各档加速次数与解码图像的 MSE 与首轮一致。两轮均观察到采样时间下降，Anima 的 slow 收益较小。

| 工作流 | FP32 | slow | fast | slow / fast 节省的采样时间 |
|---|---:|---:|---:|---:|
| [Anima Turbo](results/check-turbo-0-fp32.json) | 19.294 s | [18.641 s](results/check-turbo-2-slow.json) | [14.502 s](results/check-turbo-1-fast.json) | 3.39% / 24.83% |
| [XXX-Ray DMD2](results/check-xxx-0-fp32.json) | 23.615 s | [19.253 s](results/check-xxx-2-slow.json) | [17.270 s](results/check-xxx-1-fast.json) | 18.47% / 26.87% |

### 图像差异

与每组首次 FP32 的 VAE 解码张量比较，按峰值 1 计算 PSNR。未保存出图或做主观画质评审。相同种子的两次 FP32 对照 MSE 都为零。

| 模型 | slow MSE | slow PSNR | fast MSE | fast PSNR |
|---|---:|---:|---:|---:|
| Anima Turbo | 0.00007422 | 41.30 dB | 0.003019 | 25.20 dB |
| XXX-Ray | 0.0006024 | 32.20 dB | 0.010959 | 19.60 dB |

扩散采样会累积算子误差，尤其是 XXX-Ray 高速档与 FP32 的输出差异较大。固定 0.5% 指矩阵测试中的相对 Frobenius 误差，不能直接换算为成图相似度。数据只覆盖每个工作流一个提示词和种子。

## 4096³ 精度与速度

两轮共 16 组。fast 吞吐中位数为 **24.661**，16/16 达到速度和误差要求。slow 吞吐中位数为 **18.671**，距 18.7 约 0.15%，0/16 达到速度要求。

沿用 v2 的口径，显存中的原始 FP16 输入到 FP32 写回，A 行主序、B 列主序、C 行主序。含编码、检查、乘法、补偿和写回。单组预热至少 1,000 ms，再取 39 次 CUDA 事件计时的中位数。逻辑吞吐按 2MNK / 秒计算，属于等效 TFLOPS。独立高斯输入，NumPy FP64 计算全部 16,777,216 项，以差矩阵 Frobenius 范数除以参考矩阵范数。八个种子各跑两轮，无回退。

| 档位 | 首轮 5 个标准种子 | 首轮 3 个补充种子 | 8 个种子复测 | 两轮最大相对误差 |
|---|---:|---:|---:|---:|
| fast | 24.635–24.707 | 24.664–24.756 | 24.615–24.748 | 0.499476% |
| slow | 18.579–18.693 | 18.657–18.674 | 18.636–18.686 | 0.099247% |

- **fast 通过**。16/16 组均低于 0.5%，均超过 v2 已公布峰值 22.872。复测 8 组吞吐中位数 24.661，比该峰值高 7.8%。[本机 v2 对照](results/baseline4096.json)前三个种子 22.845–22.858。
- **slow 未通过 18.7**。复测 8 组吞吐中位数 18.664，距目标约 0.19%。更细的 256 档码表在独立合成数据上拟合，每个条目用一字节存两个残差。与本机 v2 相同三个种子比较，最大相对误差从 0.099492% 降至 0.099247%，改善约 0.25%。这只是精度小幅改善，未证明在固定 18.7 的条件下达成。没有把单次最快值或实验内核成绩计作通过。
- [标准组](results/final4096.json) · [补充组](results/holdout.json) · [整轮复测](results/repeat4096.json)。JSON 中 relative_frobenius 是比值，转换为百分数需乘 100。

## 矩形覆盖

[16 种形状 × 两档](results/rectangles.json)。输入为 FP32，强制走 SDK 测试，允许保护回退。每组预热 3 次，计时 13 次取中位数，FP64 对照左上角不超过 512×512 的区域。speedup 为原生时间除以 v3 时间。小于 1 表示此时原生更快。此项与前面的全矩阵 FP16 验收口径不同。

| M×N×K | slow 倍率 | fast 倍率 | slow 抽样误差 | fast 抽样误差 |
|---|---:|---:|---:|---:|
| 4096×2048×2048 | 1.39× | 1.69× | 0.09345% | 0.48508% |
| 4096×8192×2048 | 1.60× | 2.07× | 0.09359% | 0.48704% |
| 4096×2048×8192 | 1.34× | 2.05× | 0.10304% | 0.48879% |
| 512×2048×1024 | 0.64× | 0.73× | 0.08928% | 0.48083% |
| 503×517×4097 | 0.43× | 0.56× | 0.09828% | 0.37814% |

fast 的 16 形状均进入加速，slow 有 15 个进入加速，2031×2049×4096 触发数值保护并正确回退。K 为 5120、6144、8192 的 slow 样本有超过 0.1% 的情况。对不足 16 项的末尾分组保留原坐标后，503×517×4097 的 slow 误差从 [0.12073%](results/rect-before-tail.json) 降到 0.09828%。这是个例，不能外推为严格上界。面对真实模型，4096×2048×8192 可能频繁触发保护，因此 Python 的 slow 默认先走原生，即使该形状在高斯输入测试上很快。

[SDK 测试](results/sdk.json)、[流与批量回归](results/stream.json)、[异常输入与跨步写回](results/guards.json)覆盖非默认流、非连续张量、广播、α/β、缓存权重更新、同列极值碰撞、非有限输入、禁止回退时保持原输出、全零输入和显存不足恢复。流回归还比较了寻址优化前后相同输入的输出。C 与 C++ 示例已运行。测试以单卡推理为主，未认证并发补丁、训练、其他 GPU 或所有输入分布。

## 复现

在本目录的 PowerShell 运行。以下路径对应本机环境。脚本会在当前进程选择 v3，命令用新文件名保留实测结果。请按顺序运行，避免多个任务争用 P40。

~~~powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '4'
$env:PASCAL_CUDA_DLLS = python -c "import torch,pathlib; print(pathlib.Path(torch.__file__).parent/'lib')"
$env:PYTHONPATH = (Resolve-Path .\src\python).Path
$env:PASCAL_UNLEASHED_DLL = (Resolve-Path .\src\build\bin\PascalUnleashed.dll).Path
python .\src\tools\verify.py --output .\results\local-sdk.json
python .\src\tools\check_4096.py --samples 39 --warmup-ms 1000 --seeds 2109 43 101 1709 20261126 713 99289 173011 --output .\results\local-4096.json
python .\lab\rect_test.py local-rect.json

$ci = 'D:\ComfyUI'
$py = Join-Path $ci '.venv\Scripts\python.exe'
& $py -B .\lab\node_test.py $ci
& $py -B .\lab\sample.py turbo local fp32 slow fast fp32 --comfy $ci
& $py -B .\lab\sample.py xxx local fp32 slow fast fp32 --comfy $ci
~~~

如需逐层定位，在 sample.py 的命令末尾追加 --profile --steps 3 并更换 local 标签。模型文件名见 workflows。dev2 中的 lab/guards.py 会更新 results/guards-dev2.json。复现依赖本机已有的模型和运行库，压缩包不含模型权重。重建原生库还需要支持 compute_61 的 CUDA 12 NVRTC、NumPy、Python 以及 Zig 0.15.2。设置上述环境后可运行下方命令。重建会写入本目录 src/build/bin。

~~~powershell
.\src\build.ps1 -Zig zig
~~~
