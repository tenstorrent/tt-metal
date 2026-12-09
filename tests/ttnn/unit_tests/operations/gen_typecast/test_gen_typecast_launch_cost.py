"""Launch cost of gen_typecast in a replayed trace (host clock), next to ttnn.typecast.

DEVICE KERNEL DURATION does not see what a program costs to launch: tt-metal writes the launch data once per core range of a
program, about 0.8 us each, at every launch, and a short program waits for it. A small cast placed on bank-adjacent cores
(BANK_PLACEMENT) scattered over about 25 single-core ranges and cost 19 us more than ttnn's cast in a trace (22.7 against 3.6 us
per call); on row-major cores it costs the same as ttnn's (3.95 against 3.63 us)."""

import time

import pytest
import torch
import ttnn

from ttnn.operations.gen_typecast import gen_typecast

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


# The Qwen3.8-27B decode and prefill casts that were launch-bound: bfloat16 TILE in DRAM, a few dozen tiles.
CASES = [
    pytest.param((1, 1, 100, 256), ttnn.bfloat8_b, id="qwen2221-bf16-to-bf8b-25-tiles"),
    pytest.param((1, 1, 128, 256), ttnn.bfloat8_b, id="qwen2232-bf16-to-bf8b-32-tiles"),
    pytest.param((1, 1000, 12), ttnn.float32, id="qwen2210-bf16-to-fp32-32-tiles"),
    pytest.param((8, 128, 12), ttnn.float32, id="qwen2217-bf16-to-fp32-32-tiles"),
]


@pytest.mark.parametrize("shape,dtype", CASES)
def test_launch_cost_close_to_ttnn(device, shape, dtype):
    x = ttnn.from_torch(
        torch.randn(shape).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    native_us = _us_per_call(device, lambda: ttnn.typecast(x, dtype))
    ours_us = _us_per_call(device, lambda: gen_typecast(x, dtype))
    assert ours_us <= native_us * 1.3 + 4.0, (
        f"gen_typecast costs {ours_us:.1f} us per call in a trace, ttnn.typecast {native_us:.1f} us: the program has too many core ranges"
    )
