# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Device-time harness for g6_zeros: the four production cases × `cores_per_bank` × `placement`.

Measurement only; correctness is the acceptance suite's job. "default" is the knob value
`make_plan` picks; the others turn `cores_per_bank` (the grid-sync lamp of the Blocking Model)
for an A/B in the same session. The descriptor is dispatched directly so the harness can also
time dtypes not yet in SUPPORTED (no validate()). Run under
`scripts/run_safe_pytest.sh --profile --no-py-zones`; one ops-CSV row per test, in collection
order (cases outer, cores_per_bank, placement inner).
"""

import pytest
import ttnn

from ttnn.operations.g6_zeros import g6_zeros_program_descriptor as pdm

CASES = [
    pytest.param((32831, 1, 32, 256), ttnn.bfloat8_b, id="p1"),
    pytest.param((16, 12, 128, 128), ttnn.float32, id="p2"),
    pytest.param((8, 12, 128, 128), ttnn.float32, id="p3"),
    pytest.param((1, 4, 256, 128), ttnn.bfloat16, id="p4"),
]


@pytest.mark.parametrize("placement", [None, "row_major", "bank_near"], ids=lambda v: f"pl_{v or 'default'}")
@pytest.mark.parametrize("cores_per_bank", [None, 1, 2, 3, 4, 8, 13], ids=lambda v: f"cpb_{v or 'default'}")
@pytest.mark.parametrize("shape, dtype", CASES)
def test_g6_zeros_device_time(shape, dtype, cores_per_bank, placement, device):
    output = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(shape)), dtype, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    plan = pdm.make_plan(
        output.buffer_num_pages(),
        output.buffer_aligned_page_size(),
        device,
        cores_per_bank=cores_per_bank,
        placement=placement,
    )
    ttnn.generic_op([output], pdm.create_program_descriptor(output, plan))
    ttnn.synchronize_device(device)
    ttnn.deallocate(output)


# Refinement 3: every model call form, ours vs stock ttnn.zeros in one profiler session.
# One test = stock call (if it launches a program) then our call; read the ops CSV in order.
MODEL_FORMS = [
    pytest.param((32831, 1, 32, 256), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, id="p1"),
    pytest.param((16, 12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT, id="p2"),
    pytest.param((8, 12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT, id="p3"),
    pytest.param((1, 4, 256, 128), ttnn.bfloat16, ttnn.TILE_LAYOUT, id="p4"),
    pytest.param((1, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, id="qwen2237"),
    pytest.param((8, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, id="qwen2239"),
    pytest.param((16, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, id="qwen2240"),
    pytest.param((1, 24, 0, 128), ttnn.bfloat16, ttnn.TILE_LAYOUT, id="flux370_empty"),
]

# Refinement 5: the device-filled forms of ttnn's own unit tests (rank > 4, ttnn.Shape, L1 interleaved).
TTNN_TEST_FORMS = [
    pytest.param((1, 2, 3, 4, 5, 6, 7, 8, 9), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, id="rank9"),
    pytest.param((1, 1, 8192, 3072), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, id="situ_glu_8192x3072"),
    pytest.param((1, 1, 512, 128), ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG, id="l1_at_gate"),
    pytest.param((1, 1, 2048, 1024), ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG, id="l1_4mib"),
    pytest.param((2, 64, 64), ttnn.bfloat8_b, ttnn.L1_MEMORY_CONFIG, id="l1_bf8b_small"),
]


@pytest.mark.parametrize("shape, dtype, memory_config", TTNN_TEST_FORMS)
def test_g6_zeros_ttnn_forms_vs_stock(shape, dtype, memory_config, device):
    from ttnn.operations.g6_zeros import g6_zeros

    for fn in (ttnn.zeros, g6_zeros):
        out = fn(list(shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)
        ttnn.synchronize_device(device)
        ttnn.deallocate(out)


@pytest.mark.parametrize("shape, dtype, layout", MODEL_FORMS)
def test_g6_zeros_vs_stock(shape, dtype, layout, device):
    from ttnn.operations.g6_zeros import g6_zeros

    stock = ttnn.zeros(list(shape), dtype=dtype, layout=layout, device=device)
    ttnn.synchronize_device(device)
    ttnn.deallocate(stock)
    ours = g6_zeros(list(shape), dtype=dtype, layout=layout, device=device)
    ttnn.synchronize_device(device)
    ttnn.deallocate(ours)


# Refinement 7: host time per call (ours always launches one program; stock host-writes the small / RM forms).
HOST_TIME_FORMS = MODEL_FORMS + [
    pytest.param((1, 1, 32, 32), ttnn.int32, ttnn.TILE_LAYOUT, id="int32_tile"),
    pytest.param((5, 96, 64), ttnn.bfloat4_b, ttnn.TILE_LAYOUT, id="bf4b"),
]


@pytest.mark.parametrize("shape, dtype, layout", HOST_TIME_FORMS)
def test_g6_zeros_host_time_vs_stock(shape, dtype, layout, device):
    """Measurement only (no assertion): host us per call, steady state (program cache warm), for stock and ours."""
    import time

    from ttnn.operations.g6_zeros import g6_zeros

    device.enable_program_cache()
    reps = 200
    result = {}
    for name, fn in (("stock", ttnn.zeros), ("ours", g6_zeros)):
        for _ in range(5):
            ttnn.deallocate(fn(list(shape), dtype=dtype, layout=layout, device=device))
        ttnn.synchronize_device(device)
        t0 = time.perf_counter()
        for _ in range(reps):
            ttnn.deallocate(fn(list(shape), dtype=dtype, layout=layout, device=device))
        ttnn.synchronize_device(device)
        result[name] = (time.perf_counter() - t0) / reps * 1e6
    print(f"HOST_US {shape} {dtype} {layout}: stock {result['stock']:.1f} us, ours {result['ours']:.1f} us")
