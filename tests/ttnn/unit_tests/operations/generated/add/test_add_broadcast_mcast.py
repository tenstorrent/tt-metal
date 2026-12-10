# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Regime `broadcast_mcast` of add: a ROW b slice shared by a group of clusters is read from DRAM once by the group's
first cluster and multicast into the others' rings.

The regime is off by default (the knob B_MCAST = False: it was slower on every shape tried), so these tests turn it
on through the private builder:

1. mcast_groups() is pinned: where it applies (one block per cluster, equal groups of two or more) and where not.
2. The default program has no multicast (byte-identical to the resident regime).
3. Correct results with the knob on, at group sizes 2, 8 and 32, at plan (1,1,1) and at a C = 4 plan, every
   element written (sentinel-filled output).
4. One device session: after softmax, before a tt-metal untilize.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import SENTINEL
from ttnn.operations.generated.add.add import _dispatch, default_compute_kernel_config
from ttnn.operations.generated.add.add_program_artifacts import (
    B_MCAST,
    core_set_for,
    create_program_artifacts,
    mcast_groups,
    split_tiles,
)


def _put(t, device, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)


def _expected(ta, tb):
    # The op adds in a 32-bit DEST and rounds once to bfloat16.
    return (ta.float() + tb.float()).to(torch.bfloat16).float()


def _run(device, a_shape, b_shape, memory_config, seed=0, **knobs):
    torch.manual_seed(seed)
    ta, tb = torch.randn(a_shape, dtype=torch.bfloat16), torch.randn(b_shape, dtype=torch.bfloat16)
    a, b = _put(ta, device, memory_config), _put(tb, device, memory_config)
    shape = tuple(torch.broadcast_shapes(a_shape, b_shape))
    out = _put(torch.full(shape, SENTINEL, dtype=torch.bfloat16), device, memory_config)
    config, core_set = default_compute_kernel_config(), core_set_for(device)
    spec, _, _ = create_program_artifacts(a, b, out, config, core_set=core_set, **knobs)
    _dispatch(a, b, out, config, core_set, **knobs)
    return spec, ta, tb, ttnn.to_torch(out).float()


def _check(got, ta, tb):
    expected = _expected(ta, tb)
    assert got.shape == expected.shape, (got.shape, expected.shape)
    assert not (got == SENTINEL).any(), f"{int((got == SENTINEL).sum())} elements were never written"
    assert torch.allclose(got, expected, rtol=2**-7, atol=1e-6), (got - expected).abs().max()


def _grid():
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 3))])


@pytest.mark.parametrize(
    "units, ht, group",
    [
        (64, 4, 2),  # Qwen's bias: wc = 1, 2 rows per cluster, 2 clusters per column chunk
        (128, 128, 32),  # [1,1,4096,32] + [32]: one column, every cluster shares it
        (128, 4, None),  # [2,4,128,512] + [2,4,1,512]: one block per cluster, nothing shared
        (96, 4, None),  # 3 units per cluster: ranges cross blocks
    ],
)
def test_mcast_groups(units, ht, group):
    _, counts, starts = split_tiles(_grid(), units)
    assert mcast_groups(counts, starts, ht) == group


def test_default_has_no_multicast(device):
    """B_MCAST is off: the default program of Qwen's bias is the resident regime's (no semaphores, reader_b
    at the plan's R)."""
    assert B_MCAST is False
    a = _put(torch.zeros(1, 1, 128, 512, dtype=torch.bfloat16), device)
    b = _put(torch.zeros(512, dtype=torch.bfloat16), device)
    out = _put(torch.zeros(1, 1, 128, 512, dtype=torch.bfloat16), device)
    spec, _, _ = create_program_artifacts(a, b, out, default_compute_kernel_config(), core_set=core_set_for(device))
    assert len(spec.semaphores) == 0


CASES = {
    "qwen_bias": ((1, 1, 128, 512), (512,), "dram"),  # groups of 2, plan (1,1,1)
    "a_is_the_row": ((1, 512), (128, 512), "dram"),  # the operands swapped, groups of 2
    "groups_of_8": ((1, 1, 2048, 128), (128,), "dram"),  # one grid row per group
    "groups_of_32": ((1, 1, 4096, 32), (1, 1, 1, 32), "dram"),  # the whole grid
    "c4_groups_of_32": ((1, 1, 4096, 128), (128,), "l1"),  # plan (2,4,2): wc = 4, slot j to NEO j % 4
}


@pytest.mark.parametrize("case", list(CASES))
def test_mcast_correct(device, case):
    a_shape, b_shape, placement = CASES[case]
    mem = ttnn.DRAM_MEMORY_CONFIG if placement == "dram" else ttnn.L1_MEMORY_CONFIG
    spec, ta, tb, got = _run(device, a_shape, b_shape, mem, b_mcast=True)
    # the multicast was built: its semaphores, and reader_b as one explicit-sync thread
    assert len(spec.semaphores) > 0
    assert dict((k.unique_id, k.num_threads) for k in spec.kernels)["reader_b"] == 1
    _check(got, ta, tb)


def test_device_session_after_and_before_tt_metal_programs(device):
    """An implicit-sync tt-metal program (softmax) before the multicast call, and an untagged one (the untilize of
    to_layout) after it, in one device session; then the multicast call once more, with a C = 4 plan."""
    torch.manual_seed(1)
    ts = torch.randn(1, 1, 64, 128, dtype=torch.bfloat16)
    soft = ttnn.to_torch(ttnn.experimental.quasar.softmax(_put(ts, device), dim=-1)).float()
    assert torch.allclose(soft, torch.softmax(ts.float(), dim=-1), atol=2e-2)
    for seed, case in enumerate(("qwen_bias", "c4_groups_of_32")):
        a_shape, b_shape, placement = CASES[case]
        mem = ttnn.DRAM_MEMORY_CONFIG if placement == "dram" else ttnn.L1_MEMORY_CONFIG
        torch.manual_seed(seed)
        ta, tb = torch.randn(a_shape, dtype=torch.bfloat16), torch.randn(b_shape, dtype=torch.bfloat16)
        a, b = _put(ta, device, mem), _put(tb, device, mem)
        out = _put(torch.zeros(tuple(torch.broadcast_shapes(a_shape, b_shape)), dtype=torch.bfloat16), device, mem)
        _dispatch(a, b, out, default_compute_kernel_config(), core_set_for(device), b_mcast=True)
        row_major = ttnn.to_torch(ttnn.from_device(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT))).float()
        assert torch.allclose(row_major, _expected(ta, tb), rtol=2**-7, atol=1e-6)
