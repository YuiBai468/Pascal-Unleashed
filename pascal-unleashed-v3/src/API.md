# 开发者接口

## C 和 C++

`include/pascal_unleashed.h` 是发布 ABI。链接 `PascalUnleashed.lib`，部署同目录的 `PascalUnleashed.dll` 与 `pascal_sm61.ptx`。`tools/sdk_example.c` 可独立编译，它通过 CUDA 计算一个已知的 2×2 矩阵结果。

1. 用 `pu_devices` 和 `pu_device` 枚举。`pu_open` 打开选定 CUDA 设备，可传入 cuBLAS 目录。
2. 传现有的 64 位 CUDA 显存地址，或用 `pu_alloc`、`pu_upload` 建立显存参数。
3. `pu_gemm` 计算 `C = α·A·B + β·C`。描述符约定 A 逻辑形状为 M×K，B 描述的是转置视图 N×K，C 为 M×N。行、列、批的步长以元素计。
4. 读 `PuResult` 的实际计算档位、回退原因、CUDA 事件时间及吞吐。读回或继续使用 CUDA 输出，并在结束后关闭上下文。

| 内存布局 | A 的行／列步长 | B 的行／列步长 | C 的行／列步长 |
| --- | --- | --- | --- |
| 常规行主序 A(M,K)、B(K,N)、C(M,N) | K / 1 | 1 / N | N / 1 |
| 存储 B 的转置 Bᵀ(N,K) | K / 1 | K / 1 | N / 1 |
| 列主序 A(M,K)、B(K,N)、C(M,N) | 1 / M | K / 1 | 1 / M |

输入支持 FP16 和 FP32，输出支持 FP16 和 FP32。用 `PU_CAST_FP32` 显式允许对 FP32 输入使用近似加速。矩形高精度路径直接用 FP32 读取，部分其他路径先转成 FP16。零批和零 M/N 为无操作，零 K 只执行 β 缩放。输入批步长为 0 可以广播。SDK 输出支持行主序、列主序和带行列间隔的稠密布局。调用者负责保证描述符可访问且输出不与输入重叠。

传 `CUstream` 地址可与现有 CUDA 流互操作。SDK 在所选流完成后返回，同一上下文调用串行执行。`pu_open` 会复用同设备当前 CUDA 上下文，或使用主上下文。已有自定义上下文必须在整个 SDK 上下文生命周期内有效。`PU_CACHE_WEIGHTS` 可复用 B 编码。缓存依赖调用方提交非零 `weight_version`，当 B 内容变更、释放或地址被复用时必须更新版本或清空缓存。

设置 `PU_FALLBACK` 可根据 `PuResult.reason` 看到原生回退。自定义 `tolerance > 0` 选择原生 FP32 累加。当前版本没有对任意输入的严格误差认证。对 cuBLAS 应用可按上表把现有缓冲区和流传入 SDK；原库依赖与链接保持原样。

## Python

```python
import numpy as np
from pascal_unleashed import Context

a = np.ones((64, 128), dtype=np.float16)
b = np.ones((128, 64), dtype=np.float16)
with Context(device=0) as ctx:
    output, run = ctx.numpy_gemm(a, b, mode='fast')
    print(output[0, 0], run.as_dict())
```

`numpy_gemm` 测得的 GPU 时间不含主机传输，结果始终为 FP32。`Context.gemm` 直接传显存参数。`Context.benchmark` 支持指定尺寸、种子、档位和参考比较。

v3 加速档使用 `fast` 和 `slow`，对应 C API 的 `PU_FAST` 和 `PU_SLOW`。旧调用传入的 `balanced`、`precise` 均解析到低速档。

## PyTorch

```python
import torch
from pascal_unleashed.torch import Engine, patch_linear

engine = Engine('slow', fallback=True, guard=True, adaptive=False)
try:
    with torch.inference_mode(), patch_linear(engine):
        layer = torch.nn.Linear(512, 768, device='cuda', dtype=torch.float16)
        result = layer(torch.randn(128, 512, device='cuda', dtype=torch.float16))
    print(engine.metrics)
finally:
    engine.close()
```

也可直接用 `engine.matmul(a, b)`，支持批维广播和非默认 CUDA Stream。梯度跟踪、其他设备和类型使用原调用。`patch_linear` 修改当前进程中的函数入口，适合受控推理范围。工作线程同时切换补丁的用法未认证。加载应用时可用根目录的 Start-ComfyV3.ps1 启动独立进程。

默认 adaptive=True 且允许回退时，Engine.linear 会预先筛掉开销过高的形状（reason=7），或暂时跳过已触发保护的权重及形状（reason=3）。只在 Python 侧直接走原生的调用不计入 SDK 的 logical_ops 和 milliseconds。记录完整耗时请在采样前后同步设备。

## 普通 INT8 · PyTorch 推理

```python
import torch
from pascal_unleashed.torch import Engine, patch_linear

layer = torch.nn.Linear(1024, 1536, device="cuda", dtype=torch.float32).eval()
x = torch.randn(256, 1024, device="cuda")
engine = Engine("int8", cache=True)
try:
    with torch.inference_mode(), patch_linear(engine):
        y = layer(x)
        y2 = layer(x)
    print(engine.metrics)
finally:
    engine.close()
```

`int8` 使用 Python 绑定调用 cuBLAS 12 和 `src/build/bin/plain.ptx`，需在 PyTorch 的 lib 目录提供 cublas64_12.dll。仅用于有限的 FP32 CUDA 输入，可接受不连续矩阵和非 4 对齐的维度。普通 Linear 的 K 上限是 131072，还受有符号 32 位索引限制。FP16、CPU、需要梯度的输入和不支持的形状使用原生计算。INT8 的 `engine.matmul` 只加速无额外容差要求的二维矩阵。C/C++ SDK 和 NumPy 接口沿用原有模式。

`cache=True` 时使用张量版本号和对象身份校验缓存。推理张量缺少版本号时默认跳过缓存。仅当确认整个采样过程权重固定，才可指定 `immutable_weights=True`。ComfyUI 的 INT8 节点采用此设置，采样退出后释放缓存。每个 CUDA 设备最多缓存 3 GiB 量化权重，切换流会同步并清空。普通 INT8 无额外异常值检查或误差保证。耗时请使用同步后的外部计时，INT8 路径仅统计调用、缓存与逻辑运算量。

