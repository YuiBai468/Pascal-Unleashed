"""Check fixed-size GEMM with caller-stream producers, consumers and batches."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path

import numpy as np
import torch

from pascal_unleashed import Context, Error, F16, F32, Gemm, Matrix, MODES, OUTLIER_GUARD
from weighted_native_fixed_regression import SIZE, download, input_pair, setup, upload, verify_guard_and_writeback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    seeds = (2109, 43)
    pairs = [input_pair(seed) for seed in seeds]
    batch = len(pairs)
    area = SIZE * SIZE
    torch.cuda.set_device(0)
    assert torch.cuda.get_device_name() == "Tesla P40"

    with ExitStack() as stack:
        os.environ["PASCAL_UNLEASHED_DLL"] = str(args.control.resolve(strict=True))
        control = stack.enter_context(Context(0))
        control_call = setup(control, stack)
        reference = np.empty((batch, SIZE, SIZE), dtype=np.float32)
        for (a, b), output in zip(pairs, reference):
            upload(control, control_call.a, a)
            upload(control, control_call.b, b)
            assert control.gemm(control_call).accelerated == 1
            download(control, control_call, output)

        os.environ["PASCAL_UNLEASHED_DLL"] = str(args.candidate.resolve(strict=True))
        candidate = stack.enter_context(Context(0))
        assert candidate.lib._handle != control.lib._handle
        streams = [torch.cuda.Stream() for _ in range(2)]
        host_a = torch.from_numpy(np.stack([a for a, _ in pairs])).pin_memory()
        host_b = torch.from_numpy(np.stack([b for _, b in pairs])).pin_memory()
        result = torch.empty((batch, SIZE, SIZE), dtype=torch.float32, pin_memory=True)
        device_a = torch.empty_like(host_a, device="cuda")
        device_b = torch.empty_like(host_b, device="cuda")
        device_c = torch.empty_like(result, device="cuda")
        call = Gemm(Matrix(device_a.data_ptr(), SIZE, 1, area, F16),
                    Matrix(device_b.data_ptr(), SIZE, 1, area, F16),
                    Matrix(device_c.data_ptr(), SIZE, 1, area, F32),
                    SIZE, SIZE, SIZE, batch, 1., 0., MODES["slow"], OUTLIER_GUARD)
        records = []
        for index, stream in enumerate(streams):
            with torch.cuda.stream(stream):
                call.stream = stream.cuda_stream
                inputs = (host_a, host_b) if index == 0 else (host_a.flip(0).pin_memory(), host_b.flip(0).pin_memory())
                device_c.fill_(-123)
                torch.cuda._sleep(1_000_000)
                device_a.copy_(inputs[0], non_blocking=True)
                device_b.copy_(inputs[1], non_blocking=True)
                stats = candidate.gemm(call)
                assert stats.accelerated == batch and stats.fallback == 0
                result.copy_(device_c, non_blocking=True)
            stream.synchronize()
            expected = reference if index == 0 else reference[::-1]
            np.testing.assert_array_equal(result.numpy().view(np.uint32), expected.view(np.uint32))
            records.append(dict(seeds=list(seeds if index == 0 else reversed(seeds)), batches=batch,
                                elements_compared=batch * area, **stats.as_dict()))

        call.batches = 1
        replays = []
        poisoned = host_a[0].clone().pin_memory()
        poisoned[0, 0] = torch.nan
        for attempt, index in enumerate((0, 0, 1, None, 0)):
            stream = streams[attempt % len(streams)]
            with torch.cuda.stream(stream):
                call.stream = stream.cuda_stream
                output = device_c[0]
                output.fill_(-123)
                torch.cuda._sleep(1_000_000)
                device_a[0].copy_(poisoned if index is None else host_a[index], non_blocking=True)
                device_b[0].copy_(host_b[0 if index is None else index], non_blocking=True)
                if index is None:
                    try:
                        candidate.gemm(call)
                    except Error as error:
                        assert error.status == 4, error
                    else:
                        raise AssertionError("Reused buffers accepted a nonfinite operand")
                else:
                    stats = candidate.gemm(call)
                    assert stats.accelerated == 1 and stats.fallback == 0
                result[0].copy_(output, non_blocking=True)
            stream.synchronize()
            if index is None:
                assert np.all(result[0].numpy() == -123)
            else:
                np.testing.assert_array_equal(result[0].numpy().view(np.uint32), reference[index].view(np.uint32))
            replays.append(dict(seed=None if index is None else seeds[index], caller_stream=attempt % len(streams),
                                rejected=index is None, elements_compared=area))

        guarded_call = setup(candidate, stack)
        guarded_call.stream = streams[1].cuda_stream
        guards = verify_guard_and_writeback(candidate, guarded_call, reference[0])
    report = dict(device="Tesla P40", shape=[SIZE] * 3, nondefault_streams=records,
                  repeated_buffers=replays, guards=guards)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
