"""Compare two native fast-4096 builds on one P40 with interleaved timings."""
import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np

from pascal_unleashed import CACHE_WEIGHTS, Context, Error, FALLBACK, F32, Gemm, Matrix, MODES, devices
from weighted_native_fixed_regression import SEEDS, SIZE, download, input_pair, setup, upload

WORK = Path(__file__).resolve().parents[1]
STAGE = WORK / 'pascal_stage6_v2'
sys.path.insert(0, str(STAGE if STAGE.is_dir() else WORK / 'pascal_stage6'))
from cuda import Cuda


def same_bits(left, right):
    np.testing.assert_array_equal(left.view(np.uint32), right.view(np.uint32))


def check_paths(gpu, context, call, output, expected):
    a, b = input_pair(SEEDS[0])
    upload(context, call.a, a)
    upload(context, call.b, b)
    assert context.gemm(call).accelerated == 1
    download(context, call, expected)
    with Cuda(gpu) as cuda, cuda.stream() as stream, context.memory(4 * SIZE * (SIZE + 16)) as pitched:
        call.stream = stream.value
        result = context.gemm(call)
        assert result.accelerated == 1 and result.milliseconds > 0
        download(context, call, output)
        same_bits(output, expected)

        row = SIZE + 16
        matrix = Matrix(pitched, row, 1, 0, F32)
        strided = Gemm(call.a, call.b, matrix, SIZE,SIZE,SIZE,1,.5,.25,call.mode,call.flags)
        strided.stream = call.stream
        padded = np.full((SIZE, row), 4, np.float32)
        upload(context, matrix, padded)
        assert context.gemm(strided).accelerated == 1
        download(context, strided, padded)
        same_bits(padded[:, :SIZE], np.float32(.5) * expected + np.float32(1.))
        assert np.all(padded[:, SIZE:] == 4)

        original_flags = call.flags
        call.flags |= CACHE_WEIGHTS
        call.weight_version = 1
        for _ in range(2):
            assert context.gemm(call).accelerated == 1
            download(context, call, output)
            same_bits(output, expected)
        context.clear_cache()
        call.flags, call.weight_version = original_flags, 0

        for values, address in ((a, call.a), (b, call.b)):
            bad = values.copy()
            bad[9, 19] = np.inf
            upload(context, address, bad)
            call.flags = original_flags & ~FALLBACK
            try:
                context.gemm(call)
            except Error as error:
                assert error.status == 4, error
            else:
                raise AssertionError('Fast mode accepted a non-finite operand')
            call.flags = original_flags
            result = context.gemm(call)
            assert result.native == result.fallback == 1 and result.reason == 3
            download(context, call, output)
            call.mode = MODES['native']
            assert context.gemm(call).native == 1
            reference = np.empty_like(output)
            download(context, call, reference)
            same_bits(output, reference)
            call.mode = MODES['fast']
            upload(context, address, values)
        with context.memory(2 * output.nbytes) as batch_output:
            matrix = Matrix(batch_output, SIZE, 1, SIZE**2, F32)
            batched = Gemm(call.a, call.b, matrix, SIZE,SIZE,SIZE,2,1.,0.,call.mode,call.flags)
            batched.stream = call.stream
            result = context.gemm(batched)
            assert result.accelerated == 2 and result.milliseconds > 0
            for i in range(2):
                context.download(output.ctypes.data, batch_output + i * output.nbytes, output.nbytes)
                same_bits(output, expected)
        call.stream = 0
    return dict(caller_stream=True, alpha_beta_pitched=True, repeated_cache=True,
                nonfinite_both_operands=True, fallback_bit_exact=True, consecutive_batches=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=60)
    parser.add_argument('--warmup-ms', type=int, default=1000)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--speed-only', action='store_true')
    args = parser.parse_args()
    if args.samples < 2 or args.samples % 2 or args.warmup_ms < 0:
        parser.error('Use a positive even sample count and nonnegative warm-up')
    paths = [path.resolve(strict=True) for path in (args.control,args.candidate)]
    if paths[0] == paths[1]:
        parser.error('Control and candidate must be distinct builds')
    arrays = [np.empty((SIZE, SIZE), np.float32) for _ in paths]
    records = []
    with ExitStack() as stack:
        contexts = []
        for path in paths:
            os.environ['PASCAL_UNLEASHED_DLL'] = str(path)
            device = devices()[0]
            assert device['name'] == 'Tesla P40', device
            contexts.append(stack.enter_context(Context(0)))
        assert contexts[0].lib._handle != contexts[1].lib._handle
        calls = [setup(context, stack) for context in contexts]
        for call in calls:
            call.mode = MODES['fast']
        for seed in args.seeds:
            a, b = input_pair(seed)
            for context, call in zip(contexts, calls):
                upload(context, call.a, a)
                upload(context, call.b, b)
                deadline = perf_counter_ns() + args.warmup_ms * 1_000_000
                for _ in range(24):
                    context.gemm(call)
                while perf_counter_ns() < deadline:
                    context.gemm(call)
            gpu_times, wall_times = [[], []], [[], []]
            for sample in range(args.samples):
                for index in (sample % 2, 1 - sample % 2):
                    start = perf_counter_ns()
                    run = contexts[index].gemm(calls[index])
                    wall_times[index].append((perf_counter_ns() - start) / 1e6)
                    assert run.accelerated == 1 and run.fallback == 0
                    gpu_times[index].append(run.milliseconds)
            for context, call, array in zip(contexts, calls, arrays):
                download(context, call, array)
            same_bits(*arrays)
            record = dict(seed=seed, elements_compared=SIZE**2,
                          control_ms=median(gpu_times[0]), candidate_ms=median(gpu_times[1]),
                          control_wall_ms=median(wall_times[0]), candidate_wall_ms=median(wall_times[1]),
                          gpu_samples_ms=gpu_times, wall_samples_ms=wall_times, bit_exact=True)
            records.append(record)
            print({name: value for name, value in record.items() if 'samples' not in name}, flush=True)
        gpu = os.environ['CUDA_VISIBLE_DEVICES']
        regression = {} if args.speed_only else check_paths(gpu, contexts[1], calls[1], *arrays)
    report = dict(device=device, shape=[SIZE] * 3, warmup_ms=args.warmup_ms, records=records, regression=regression)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
