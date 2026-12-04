"""Launch cost of g6_slice in a replayed trace (host clock), next to ttnn.slice.

DEVICE KERNEL DURATION does not see what a program costs to launch: tt-metal writes the launch data once per core range of a program, about
0.8 us each, at every launch, and a short program waits for it. The NoC mix (every third core on the swapped NoC pair) put 74 + 36 cores
in two kernel groups, 76 single-core ranges: a 16 x 12 x 128 x 128 float32 slice cost 66 us per call in a trace against 5.7 us for ttnn's.
Programs whose output is smaller than NOC_MIX_MIN_BYTES (16 MiB, about 100 us of kernel time) run one kernel group on the default NoCs."""

import time

import pytest
import torch
import ttnn

from ttnn.operations.g6_slice import g6_slice

pytestmark = pytest.mark.use_module_device({"trace_region_size": 8 << 20})

CALLS = 16
REPLAYS = 5


def _us_per_call(device, call):
    call()
    ttnn.synchronize_device(device)
    trace = ttnn.begin_trace_capture(device, cq_id=0)
    outputs = [call() for _ in range(CALLS)]
    ttnn.end_trace_capture(device, trace, cq_id=0)
    ttnn.synchronize_device(device)
    ttnn.execute_trace(device, trace, cq_id=0, blocking=True)
    best = None
    for _ in range(REPLAYS):
        start = time.perf_counter()
        ttnn.execute_trace(device, trace, cq_id=0, blocking=True)
        elapsed = (time.perf_counter() - start) / CALLS * 1e6
        best = elapsed if best is None else min(best, elapsed)
    ttnn.release_trace(device, trace)
    for tensor in outputs:
        ttnn.deallocate(tensor)
    return best


# Qwen3.8-27B decode and prefill slices (bfloat16 / float32 TILE in DRAM) that ran on the mixed NoCs.
CASES = [
    pytest.param((16, 12, 128, 128), ttnn.float32, [4, 0, 0, 0], [5, 12, 128, 128], id="qwen1125-fp32-one-image"),
    pytest.param((8, 1, 4096, 256), ttnn.bfloat16, [7, 0, 0, 64], [8, 1, 4096, 256], id="qwen753-bf16-192-columns"),
    pytest.param((1, 128, 4160), ttnn.bfloat16, [0, 0, 0], [1, 128, 2560], id="qwen1968-bf16-2560-columns"),
]


@pytest.mark.parametrize("shape,dtype,starts,ends", CASES)
def test_launch_cost_close_to_ttnn(device, shape, dtype, starts, ends):
    x = ttnn.from_torch(
        torch.randn(shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    steps = [1] * len(shape)
    native_us = _us_per_call(device, lambda: ttnn.slice(x, starts, ends, steps))
    ours_us = _us_per_call(device, lambda: g6_slice(x, starts, ends, steps))
    assert ours_us <= native_us * 1.5 + 8.0, (
        f"g6_slice costs {ours_us:.1f} us per call in a trace, ttnn.slice {native_us:.1f} us: the program has too many core ranges"
    )
