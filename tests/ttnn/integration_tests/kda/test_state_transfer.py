# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""KDA carry and history addressing on cache hits and captured metadata changes."""

import pytest
import torch

import ttnn
from tt_py_test_utils_common.measure.trace import TracedStep
from tt_py_test_utils_common.utility_functions import run_for_blackhole


@run_for_blackhole()
@pytest.mark.parametrize("device_params", [{"trace_region_size": 4 << 20}], indirect=True)
@pytest.mark.parametrize("heads,pages,updates", [(3, 33, 3), (24, 120, 2)])
def test_state_transfer(device, device_params, heads, pages, updates, expect_error):
    # Include more pages than workers and a non-identity mapping in the second case.
    order = list(reversed(range(pages))) if updates == 2 else []
    gen = torch.Generator().manual_seed(590)
    carry = torch.randn(1, heads, 64, 32, generator=gen)
    taps = torch.randn(1, pages, 96, generator=gen, dtype=torch.bfloat16)
    upload = lambda x, layout: ttnn.from_torch(x.contiguous(), device=device, layout=layout)
    slab = upload(carry.repeat(6, 1, 1, 1).neg(), ttnn.TILE_LAYOUT)
    history = upload(taps.repeat(6, 1, 1).neg(), ttnn.ROW_MAJOR_LAYOUT)
    data = (upload(carry, ttnn.TILE_LAYOUT), upload(taps, ttnn.ROW_MAJOR_LAYOUT))
    load, store = ttnn.experimental.kda.load_state, ttnn.experimental.kda.store_state
    opts = dict(num_layers=2, history_page_order=order)
    bounds = dict(chunk_size=256, updates_per_token=updates)

    def record(slot, start, end):
        return ttnn.from_torch(torch.tensor([[[[slot, start, end]]]]), dtype=ttnn.uint32, device=device)

    msg = record(0, 0, 256)

    def step():
        initial = load(slab, history, layer=1, metadata=msg, **opts, **bounds)
        store(slab, history, *data, layer=1, metadata=msg, **opts)
        return initial

    with TracedStep(device, step) as trace:
        trace.capture()
        for slot, start in ((1, 0), (1, 256), (2, 0), (2, 256), (2**32 - 1, 0), (3, 0)):
            if slot >= 3:
                # A stray publication to an active slot must change its bytes.
                ttnn.copy(upload(-carry, ttnn.TILE_LAYOUT), data[0])
                ttnn.copy(upload(-taps, ttnn.ROW_MAJOR_LAYOUT), data[1])
            ttnn.copy(record(slot, start, start + 128), msg)
            trace.replay()
            end = 256 if slot >= 3 else start + 128
            for got, want in zip(trace.output[:2], (taps, carry), strict=True):
                torch.testing.assert_close(
                    ttnn.to_torch(got), want if start else torch.zeros_like(want), rtol=0, atol=0
                )
            assert [ttnn.to_torch(x).item() for x in trace.output[2:]] == [start, end, start * updates, end * updates]

    # Check actual slab bytes, including other layers and the working-to-storage permutation.
    expected_carry, expected_taps = -carry.repeat(6, 1, 1, 1), -taps.repeat(6, 1, 1)
    expected_carry[1::2] = carry
    expected_taps[1::2] = taps.flip(1) if order else taps
    torch.testing.assert_close(ttnn.to_torch(slab), expected_carry, rtol=0, atol=0)
    torch.testing.assert_close(ttnn.to_torch(history), expected_taps, rtol=0, atol=0)
    for slot, layer in ((0, 0), (2, 1)):
        result = load(slab, history, layer=layer, slot=slot, start=32, end=64, **opts, **bounds)
        torch.testing.assert_close(ttnn.to_torch(result[1]), carry if layer else -carry, rtol=0, atol=0)
    with expect_error(RuntimeError, "out of range"):
        load(slab, history, layer=0, slot=3, **opts, **bounds)
    with expect_error(RuntimeError, "permutation"):
        store(slab, history, *data, layer=0, num_layers=2, history_page_order=[0] * pages)
