"""Compare two native 4096 builds on a single P40, including device guard paths."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from pascal_unleashed import CACHE_WEIGHTS, Context, Error, FALLBACK, F16, F32, Gemm, Matrix, MODES, OUTLIER_GUARD, devices


SIZE = 4096
SEEDS = (2109, 43, 101, 1709, 20261126)


def input_pair(seed):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal((SIZE, SIZE), dtype=np.float32).astype(np.float16) for _ in range(2)]


def setup(context, stack):
    a, b, c = [stack.enter_context(context.memory(size * SIZE**2)) for size in (2, 2, 4)]
    flags = FALLBACK | OUTLIER_GUARD
    return Gemm(Matrix(a,SIZE,1,0,F16),Matrix(b,SIZE,1,0,F16),Matrix(c,SIZE,1,0,F32),
                SIZE,SIZE,SIZE,1,1.,0.,MODES['slow'],flags)


def upload(context, matrix, values):
    context.upload(matrix.data, values.ctypes.data, values.nbytes)


def download(context, call, output):
    context.download(output.ctypes.data, call.c.data, output.nbytes)


def verify_guard_and_writeback(context, call, output):
    a, b = input_pair(SEEDS[0])
    upload(context, call.a, a)
    upload(context, call.b, b)
    assert context.gemm(call).accelerated == 1
    download(context, call, output)
    expected = (np.float32(.5) * output) + np.float32(1.)
    output.fill(4)
    upload(context, call.c, output)
    call.alpha, call.beta = .5, .25
    assert context.gemm(call).accelerated == 1
    download(context, call, output)
    np.testing.assert_array_equal(output, expected)
    call.alpha, call.beta = 1., 0.

    call.flags |= CACHE_WEIGHTS
    call.weight_version = 1
    assert context.gemm(call).accelerated == 1
    download(context, call, expected)
    assert context.gemm(call).accelerated == 1
    download(context, call, output)
    np.testing.assert_array_equal(output, expected)
    call.flags, call.weight_version = OUTLIER_GUARD, 0
    context.clear_cache()

    hot_a, hot_b = a.copy(), b.copy()
    hot_a[:, 29] *= 32
    hot_b[:, 29] *= 32
    special_a, special_b = a.copy(), b.copy()
    special_a[0, 0] = np.nan
    special_b[0, 0] = np.inf
    for left, right in ((hot_a, hot_b), (special_a, b), (a, special_b)):
        upload(context, call.a, left)
        upload(context, call.b, right)
        output.fill(-123)
        upload(context, call.c, output)
        try:
            context.gemm(call)
        except Error as error:
            assert error.status == 4, error
        else:
            raise AssertionError('Device guard accepted an unsafe operand')
        download(context, call, output)
        assert np.all(output == -123)

    upload(context, call.a, hot_a)
    upload(context, call.b, hot_b)
    call.flags |= FALLBACK
    check = context.gemm(call)
    assert check.fallback == check.native == 1 and check.reason == 3
    download(context, call, expected)
    call.mode = MODES['native']
    assert context.gemm(call).native == 1
    download(context, call, output)
    np.testing.assert_array_equal(output, expected)

    call.mode = MODES['slow']
    isolated_a, isolated_b = a.copy(), b.copy()
    for values in (isolated_a, isolated_b):
        values[0, :64] = 0
        values[0, 17] = 8.5
        row = values[0].astype(np.float64)
        rms = np.sqrt(np.mean(row**2))
        groups = row.reshape(-1,64)
        assert 8.5 > 7.9999*rms and np.max(np.ptp(groups,axis=1))*.5 < 4.5*rms
    call.flags = OUTLIER_GUARD
    for left,right in ((isolated_a,b),(a,isolated_b)):
        upload(context, call.a, left)
        upload(context, call.b, right)
        assert context.gemm(call).accelerated == 1
    upload(context, call.a, isolated_a)
    upload(context, call.b, isolated_b)
    output.fill(-123)
    upload(context, call.c, output)
    try:
        context.gemm(call)
    except Error as error:
        assert error.status == 4, error
    else:
        raise AssertionError('The cross-operand guard missed outliers in the same affine group')
    download(context, call, output)
    assert np.all(output == -123)

    call.flags |= FALLBACK
    upload(context, call.a, np.zeros_like(a))
    upload(context, call.b, b)
    check = context.gemm(call)
    assert check.accelerated == 1 and check.fallback == 0
    download(context, call, output)
    assert not np.any(output)
    return dict(alpha_beta=True, cache_repeated_exact=True, aligned_outlier_unmodified=True,
                nonfinite_unmodified=True, nonfinite_both_operands=True, isolated_outliers_guarded=True,
                aligned_fallback_exact=True, zero_accelerated=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control',type=Path,required=True)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--samples',type=int,default=16)
    parser.add_argument('--warmup-ms',type=int,default=0,
                        help='Minimum warm-up per seed and build, in addition to 24 minimum calls')
    parser.add_argument('--relative-output-limit',type=float,default=0.,
                        help='Permit this relative Frobenius difference when changing writeback order')
    args = parser.parse_args()
    if args.samples<2 or args.samples%2:
        parser.error('Use an even timing sample count of at least two')
    if args.warmup_ms<0:
        parser.error('Warm-up must be nonnegative')
    paths = [path.resolve(strict=True) for path in (args.control, args.candidate)]
    if paths[0] == paths[1]:
        parser.error('Control and candidate must be distinct builds')
    records = []
    output = [np.empty((SIZE,SIZE),np.float32) for _ in paths]
    with ExitStack() as stack:
        contexts = []
        for path in paths:
            os.environ['PASCAL_UNLEASHED_DLL'] = str(path)
            device = devices()[0]
            assert device['name'] == 'Tesla P40', device
            contexts.append(stack.enter_context(Context(0)))
        assert contexts[0].lib._handle != contexts[1].lib._handle
        calls = [setup(context, stack) for context in contexts]
        for seed in SEEDS:
            a, b = input_pair(seed)
            for context, call in zip(contexts, calls):
                upload(context, call.a, a)
                upload(context, call.b, b)
                deadline=perf_counter_ns()+args.warmup_ms*1_000_000
                for _ in range(24):
                    context.gemm(call)
                while perf_counter_ns()<deadline:
                    context.gemm(call)
            times = [[], []]
            wall_times = [[], []]
            for sample in range(args.samples):
                for index in (sample % 2, 1 - sample % 2):
                    start = perf_counter_ns()
                    run = contexts[index].gemm(calls[index])
                    wall_times[index].append((perf_counter_ns()-start)/1e6)
                    assert run.accelerated == 1 and run.fallback == 0
                    times[index].append(run.milliseconds)
            for context, call, result in zip(contexts, calls, output):
                download(context, call, result)
            if args.relative_output_limit:
                difference=float(np.linalg.norm(output[0]-output[1])/np.linalg.norm(output[0]))
                assert difference<=args.relative_output_limit,(seed,difference)
            else:
                np.testing.assert_array_equal(output[0].view(np.uint32), output[1].view(np.uint32))
                difference=0.
            record = dict(seed=seed, elements_compared=SIZE**2, control_ms=median(times[0]),
                          candidate_ms=median(times[1]), control_samples_ms=times[0], candidate_samples_ms=times[1],
                          control_wall_ms=median(wall_times[0]), candidate_wall_ms=median(wall_times[1]),
                          relative_output_difference=difference)
            records.append(record)
            print({name: value for name, value in record.items() if 'samples' not in name},flush=True)
        regression = verify_guard_and_writeback(contexts[1], calls[1], output[1])
    report = dict(device=device, shape=[SIZE]*3, warmup_ms=args.warmup_ms, records=records, regression=regression)
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
