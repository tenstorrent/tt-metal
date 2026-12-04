"""Launch cost of g6_to_layout in a replayed trace (host clock), next to ttnn.to_layout.

The NoC checkerboard swaps every other core, so a launch writes one core range per core (about 0.8 us each): on Panoptic-DeepLab's
small conversions the call cost 85 to 90 us in a trace against 5 to 11 us for ttnn's. NOC_BAND_TO_ROW / NOC_BAND_TO_TILE swap a band
of whole columns (three ranges) instead; programs of NOC_BAND_TO_TILE_MIN_BYTES and more keep the parity (their kernels are 1.5x
slower on the band, and they are long enough to hide part of the launch)."""

import time

import pytest
import torch
import ttnn

from ttnn.operations.g6_to_layout import g6_to_layout

pytestmark = pytest.mark.use_module_device({"trace_region_size": 32 << 20})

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


L1 = ttnn.L1_MEMORY_CONFIG
DRAM = ttnn.DRAM_MEMORY_CONFIG
# (shape, input dtype, input layout, input memory, target layout, call kwargs): Panoptic-DeepLab's 29, 21, 45 and 16.
CASES = [
    pytest.param((1, 32, 64, 256), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, L1, ttnn.ROW_MAJOR_LAYOUT, {"memory_config": L1}, id="panoptic29-bf8b-tile-to-row-major"),
    pytest.param((1, 32, 64, 256), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, L1, ttnn.TILE_LAYOUT, {"memory_config": L1}, id="panoptic21-row-major-to-tile"),
    pytest.param((1, 32, 128, 256), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, L1, ttnn.TILE_LAYOUT, {"dtype": ttnn.bfloat16}, id="panoptic45-row-major-to-tile"),
    pytest.param((1, 1, 1, 256), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, DRAM, ttnn.TILE_LAYOUT, {"dtype": ttnn.bfloat8_b}, id="panoptic16-row-major-to-bf8b-tile"),
]


@pytest.mark.parametrize("shape,dtype,layout,memory,target,kwargs", CASES)
def test_launch_cost_close_to_ttnn(device, shape, dtype, layout, memory, target, kwargs):
    x = ttnn.from_torch(torch.randn(shape).bfloat16(), dtype=dtype, layout=layout, device=device, memory_config=memory)
    native_us = _us_per_call(device, lambda: ttnn.to_layout(x, target, **kwargs))
    ours_us = _us_per_call(device, lambda: g6_to_layout(x, target, **kwargs))
    assert ours_us <= native_us * 1.5 + 6.0, (
        f"g6_to_layout costs {ours_us:.1f} us per call in a trace, ttnn.to_layout {native_us:.1f} us: the program has too many core ranges"
    )
