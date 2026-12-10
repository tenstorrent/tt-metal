# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Regime valid_rows: pages that hold h <= 16 valid rows move only those rows.

The public call is checked against torch (and against the stream regime's result, bit for bit) on every h class, both
dtypes and both buffers; the knobs of the builder each once; one session that runs the op's other programs and a
tt-metal program around it (the sticky trid handed back); and the selection. In L1 such a call is added in place on
two faces of each page instead (in_place_valid_faces()).
"""

import importlib

import pytest
import torch

import ttnn
import ttnn.operations.generated.add.add_program_artifacts as art
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import activated

add_mod = importlib.import_module("ttnn.operations.generated.add.add")

CASES = {
    "1x2x8400": ((1, 2, 8400), ttnn.bfloat16),
    "1x2x400": ((1, 2, 400), ttnn.bfloat16),
    "h5": ((1, 1, 5, 64), ttnn.bfloat16),
    "lead_h7": ((2, 3, 7, 100), ttnn.bfloat16),
    "h16": ((1, 16, 1000), ttnn.bfloat16),
    "rank1": ((3000,), ttnn.bfloat16),
    "f32_8400": ((1, 2, 8400), ttnn.float32),
    "f32_h5": ((1, 1, 5, 64), ttnn.float32),
}
PLACES = {"dram": ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG}


def _inputs(device, shape, dtype, mem, seed=0):
    torch.manual_seed(seed)
    tdt = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    ta, tb = torch.randn(shape, dtype=tdt), torch.randn(shape, dtype=tdt)
    make = lambda x: ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem)
    return ta, tb, make(ta), make(tb)


def _check(got, ta, tb, stream=None):
    want = (ta.float() + tb.float()).to(ta.dtype)
    assert got.shape == want.shape
    if stream is not None:
        assert torch.equal(got, stream), f"max |valid_rows - stream| {(got.float() - stream.float()).abs().max()}"
    err = (got.float() - want.float()).abs().max().item()
    tol = 0 if ta.dtype == torch.float32 else 2**-7 * want.float().abs().max().item()
    assert err <= tol, f"max |valid_rows - torch| {err} > {tol}"


def _stream(device, a, b, **knobs):
    out = ttnn.allocate_tensor_on_device(a.spec, device)
    add_mod._dispatch(
        a,
        b,
        out,
        add_mod.default_compute_kernel_config(),
        art.core_set_for(device),
        regime="interleaved_stream",
        **knobs,
    )
    return ttnn.to_torch(out)


@pytest.mark.parametrize("place", list(PLACES))
@pytest.mark.parametrize("case", list(CASES))
def test_correct(device, case, place):
    shape, dtype = CASES[case]
    ta, tb, a, b = _inputs(device, shape, dtype, PLACES[place])
    out = ttnn.allocate_tensor_on_device(a.spec, device)
    add_mod._dispatch(a, b, out, add_mod.default_compute_kernel_config(), art.core_set_for(device), regime="valid_rows")
    _check(ttnn.to_torch(out), ta, tb, _stream(device, a, b))
    _check(ttnn.to_torch(add_mod.add(a, b)), ta, tb)  # the public call, whichever regime it takes


# The three activation lists (the sum's, a's, b's): the stream's compute chain runs on pseudo-tiles unchanged, so the
# result is the stream's bit for bit (RELU on the sum is the packer's clamp, RELU on both operands ReluAdd, a GELU
# ending the sum's list the 16-bit GELU, the others vector-unit elements on D0 / D1 / the packed slot).
ACTS = {
    "sum_relu": (("relu",), (), ()),
    "sum_gelu": (("gelu",), (), ()),
    "a_silu": ((), ("silu",), ()),
    "b_tanh": ((), (), ("tanh",)),
    "ab_relu": ((), ("relu",), ("relu",)),
    "chain": (("sigmoid", "square"), ("gelu",), ()),
}


@pytest.mark.parametrize("dtype", ["bf16", "f32"])
@pytest.mark.parametrize("acts", list(ACTS))
def test_activations(device, acts, dtype):
    dt = ttnn.float32 if dtype == "f32" else ttnn.bfloat16
    ta, tb, a, b = _inputs(device, (1, 2, 8400), dt, ttnn.DRAM_MEMORY_CONFIG)
    lists = ACTS[acts]
    out = ttnn.allocate_tensor_on_device(a.spec, device)
    add_mod._dispatch(
        a,
        b,
        out,
        add_mod.default_compute_kernel_config(),
        art.core_set_for(device),
        regime="valid_rows",
        activations=lists,
    )
    got = ttnn.to_torch(out)
    stream = _stream(device, a, b, activations=lists)
    assert torch.equal(got, stream), f"max |valid_rows - stream| {(got.float() - stream.float()).abs().max()}"
    want = activated(activated(ta.double(), lists[1]) + activated(tb.double(), lists[2]), lists[0])
    err = (got.double() - want).abs().max().item()
    assert err <= 0.05 * max(1.0, want.abs().max().item()), f"max |valid_rows - float64| {err}"
    assert art.select_regime("none", (a, b, out), art.core_set_for(device), activations=lists) == "valid_rows"


KNOBS = {
    "c1": {"threads": (1, 1, 1)},
    "q1": {"vr_inflight": 1},
    "q8_d16": {"vr_inflight": 8, "ring_depth_per_neo": 16},
    "s1": {"sync_tiles": 1},
    "slow": {"vr_fast": False, "vr_bank_runs": False},
    "slow_runs": {"vr_fast": False},
    "fast_plain": {"vr_bank_runs": False},
}


@pytest.mark.parametrize("knobs", list(KNOBS))
def test_knobs(device, knobs):
    ta, tb, a, b = _inputs(device, (1, 2, 8400), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)
    out = ttnn.allocate_tensor_on_device(a.spec, device)
    add_mod._dispatch(
        a,
        b,
        out,
        add_mod.default_compute_kernel_config(),
        art.core_set_for(device),
        regime="valid_rows",
        **KNOBS[knobs],
    )
    _check(ttnn.to_torch(out), ta, tb, _stream(device, a, b))


def test_one_core_and_mixed_placement(device):
    """sub_core_grids of one cluster (C lowered by the pseudo-tiles), and a in L1 beside b and the result in DRAM."""
    ta, tb, a, _ = _inputs(device, (1, 2, 8400), ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)
    b = ttnn.from_torch(
        tb, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    one = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    _check(ttnn.to_torch(add_mod.add(a, b, sub_core_grids=one)), ta, tb)
    _check(ttnn.to_torch(add_mod.add(a, b, memory_config=ttnn.DRAM_MEMORY_CONFIG)), ta, tb)


def test_into_first_operand(device):
    """output_tensor=a: each pseudo-tile of a is read before the writer stores the sum over it."""
    ta, tb, a, b = _inputs(device, (1, 2, 8400), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)
    got = add_mod.add(a, b, output_tensor=a)
    _check(ttnn.to_torch(got), ta, tb)


def test_session_between_programs(device):
    """One session: another program of the op, valid_rows, then a tt-metal program on its result (untagged
    transfers after the explicit-sync rings), then valid_rows again into a used tensor."""
    ta, tb, a, b = _inputs(device, (1, 2, 8400), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)
    stream = _stream(device, a, b)
    out = add_mod.add(a, b)
    _check(ttnn.to_torch(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)), ta, tb, stream)
    add_mod.add(a, b, output_tensor=out)
    _check(ttnn.to_torch(out), ta, tb, stream)


@pytest.mark.parametrize("h", [1, 2, 5, 16])
def test_valid_faces_in_l1(device, h):
    """Tensors interleaved in L1 whose tile pages hold h <= 16 valid rows are added in place on two faces of r rows a
    page (r the power of two at least h), and every element is right; so it is with full tiles (valid_faces=False);
    a call of full tiles has no valid faces."""
    ta, tb, a, b = _inputs(device, (1, h, 400), ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG, seed=3)
    core_set = art.core_set_for(device)
    assert art.select_regime("none", (a, b, a), core_set) == "sharded_in_place"
    assert art.in_place_valid_faces(a, b, a) == (2, 1 << (h - 1).bit_length())
    _check(ttnn.to_torch(add_mod.add(a, b)), ta, tb)
    out = ttnn.allocate_tensor_on_device(a.spec, device)
    add_mod._dispatch(
        a, b, out, add_mod.default_compute_kernel_config(), core_set, regime="sharded_in_place", valid_faces=False
    )
    _check(ttnn.to_torch(out), ta, tb)
    _, _, full, _ = _inputs(device, (1, 1, 64, 128), ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)
    assert art.in_place_valid_faces(full, full, full) is None


def test_selection(device):
    """The op picks valid_rows where its predicate holds and no in-place regime takes the call;
    a page with more than 16 rows keeps the regime it had; an activation list does not change the pick."""
    _, _, a, b = _inputs(device, (1, 2, 33600), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)
    core_set = art.core_set_for(device)
    assert art.select_regime("none", (a, b, a), core_set) == "valid_rows"
    assert art.select_regime("none", (a, b, a), core_set, activations=(("relu",), (), ())) == "valid_rows"
    assert art.select_regime("none", (a, b, a), core_set, activations=(("gelu",), (), ())) == "valid_rows"
    assert art.valid_rows_h(a, b, a) == 2 and art.vr_geometry(a, 2)[0] == 16  # 2 valid rows, 16 pages a pseudo-tile
    _, _, c, d = _inputs(device, (1, 17, 64), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)
    assert art.select_regime("none", (c, d, c), core_set) == "interleaved_stream"
    assert art.valid_rows_h(c, d, c) is None
