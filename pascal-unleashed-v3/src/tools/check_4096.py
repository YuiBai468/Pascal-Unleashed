"""Measure the two FP16 presets on the same independent, resident inputs."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import median

import numpy as np

from pascal_unleashed import (
    Context, FALLBACK, F16, F32, Gemm, Matrix, MODES, OUTLIER_GUARD, devices,
)


SIZE = 4096
TARGETS = {'fast': (22.872, .005), 'slow': (18.7, .001)}


def measure(context, seed, repetitions, warmup_ms, modes):
    rng = np.random.default_rng(seed)
    a, bt = (rng.standard_normal((SIZE, SIZE), dtype=np.float32).astype(np.float16)
             for _ in range(2))
    reference = a.astype(np.float64) @ bt.astype(np.float64).T
    reference_norm = np.linalg.norm(reference)
    output = np.empty((SIZE, SIZE), np.float32)
    with ExitStack() as buffers:
        pa, pb, pc = (buffers.enter_context(context.memory(x.nbytes)) for x in (a, bt, output))
        context.upload(pa, a.ctypes.data, a.nbytes)
        context.upload(pb, bt.ctypes.data, bt.nbytes)
        call = Gemm(Matrix(pa,SIZE,1,0,F16),Matrix(pb,SIZE,1,0,F16),Matrix(pc,SIZE,1,0,F32),
                    SIZE,SIZE,SIZE,1,1.,0.,MODES['fast'],FALLBACK | OUTLIER_GUARD)
        for mode in modes:
            minimum_tflops,maximum_error=TARGETS[mode]
            call.mode = MODES[mode]
            warmup = [context.gemm(call).milliseconds]
            while sum(warmup)<warmup_ms:
                warmup.append(context.gemm(call).milliseconds)
            runs = [context.gemm(call) for _ in range(repetitions)]
            context.download(output.ctypes.data,pc,output.nbytes)
            error = float(np.linalg.norm(output-reference)/reference_norm)
            milliseconds = median(run.milliseconds for run in runs)
            tflops = 2*SIZE**3/(milliseconds*1e9)
            accelerated = all(run.mode==call.mode and run.accelerated==1 and run.fallback==0 for run in runs)
            yield {
                'seed': seed, 'mode': mode, 'samples_ms': [run.milliseconds for run in runs],
                'first_call_ms': warmup[0], 'warmup_calls': len(warmup),
                'median_ms': milliseconds, 'tflops': tflops, 'relative_frobenius': error,
                'accelerated': accelerated, 'speed_pass': accelerated and tflops>=minimum_tflops,
                'error_pass': error<maximum_error,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int)
    parser.add_argument('--seeds', type=int, nargs='+', default=(2109,43,101,1709,20261126))
    parser.add_argument('--samples', type=int, default=9)
    parser.add_argument('--warmup-ms', type=int, default=350)
    parser.add_argument('--modes', nargs='+', choices=TARGETS, default=tuple(TARGETS))
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if not 1 <= args.samples <= 100:
        parser.error('Use 1 to 100 timing samples')
    if not 0 <= args.warmup_ms <= 5000:
        parser.error('Use a warmup between 0 and 5000 ms')
    gpus = {item['ordinal']: item for item in devices()}
    device = args.device
    if device is None:
        device = next((index for index,info in gpus.items() if info['name']=='Tesla P40'),None)
    if device not in gpus or gpus[device]['name']!='Tesla P40':
        parser.error('Select a Tesla P40')
    records = []
    with Context(device) as context:
        for seed in args.seeds:
            for row in measure(context,seed,args.samples,args.warmup_ms,args.modes):
                records.append(row)
                print(f"{seed} {row['mode']}: {row['tflops']:.3f} T/s, "
                      f"{row['relative_frobenius']:.6%}", flush=True)
    report = {
        'device': gpus[device], 'shape': [SIZE]*3, 'input': 'independent normal binary16 inputs',
        'layout': 'A row-major, B column-major, C row-major',
        'reference': 'FP64 GEMM on NumPy, all output entries',
        'timing': 'original FP16 operands resident on device through FP32 result writeback',
        'warmup_ms': args.warmup_ms,
        'records': records,
    }
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
