# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for gen_gather (immutable spec for the implementer).

Cases are limited to the production cases of the spec and the cases its rules
or the design's regime pinning require (BB-22):
  c1 (1,1,32,2048)  K=64  bf16  -> regime "window_lookup"
  c2 (1,1,32,32768) K=128 bf16  -> regime "window_lookup"
  c3 (1,1,1024,256) K=256 fp32  -> regime "row_group_stream" (refinement dtype)
  c3 shape in bf16              -> regime "row_group_stream" pin for Phase 0
Grading is bit equality (helpers.TOLERANCES = ("exact", None)).
"""

import pytest
import torch
import ttnn

from ttnn.operations.gen_gather import gen_gather, gen_gather_plan
from ttnn.operations.gen_gather.gen_gather import SUPPORTED
from ttnn.operations.gen_gather.gen_gather_program_descriptor import L1_BUDGET
from ttnn.operations._op_contract import UnsupportedAxisValue

_BITS = {torch.bfloat16: torch.int16, torch.float32: torch.int32}
_TORCH = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}

C1 = ((1, 1, 32, 2048), (1, 1, 32, 64))
C2 = ((1, 1, 32, 32768), (1, 1, 32, 128))
C3 = ((1, 1, 1024, 256), (1, 1, 1024, 256))


def reference(x, dim, index):
    """torch.gather on the bit pattern of x (bfloat16 NaN payloads kept)."""
    bits = _BITS[x.dtype]
    return torch.gather(x.view(bits), dim, index.to(torch.int64)).view(x.dtype)


def make_inputs(x_shape, idx_shape, torch_dtype, *, low=0, special=False):
    torch.manual_seed(42)
    W = x_shape[-1]
    x = torch.randn(x_shape, dtype=torch.float32).to(torch_dtype)
    index = torch.randint(low, W, idx_shape, dtype=torch.int32)
    if special:
        width = 16 if torch_dtype == torch.bfloat16 else 32
        pats = (
            [0x8000, 0x0001, 0x8001, 0x7F80, 0xFF80, 0x7FC1, 0x7F81]
            if width == 16
            else [0x80000000, 0x00000001, 0x80000001, 0x7F800000, 0xFF800000, 0x7FC00001, 0x7F800001]
        )
        pats = [p - (1 << width) if p >= (1 << (width - 1)) else p for p in pats]
        bits = _BITS[torch_dtype]
        vals = torch.tensor(pats, dtype=bits)[torch.arange(idx_shape[-1]) % len(pats)]
        vals = vals.expand(idx_shape).contiguous()
        x = x.view(bits).clone().scatter_(3, index.to(torch.int64), vals).view(torch_dtype)
    return x, index


def to_device(x, index, device, dtype):
    x_dev = ttnn.from_torch(
        x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    idx_dev = ttnn.from_torch(
        index, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    return x_dev, idx_dev


def assert_bit_exact(out, expected, idx_shape, dtype):
    assert out.dtype == dtype
    assert out.layout == ttnn.TILE_LAYOUT
    mc = out.memory_config()
    assert mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    assert mc.buffer_type == ttnn.BufferType.DRAM
    actual = ttnn.to_torch(out)
    assert list(actual.shape) == list(idx_shape)
    bits = _BITS[expected.dtype]
    actual = actual.to(expected.dtype)
    diff = actual.contiguous().view(bits) != expected.contiguous().view(bits)
    assert not bool(diff.any()), f"{int(diff.sum())} of {diff.numel()} elements differ in their bits"


def run_case(device, shapes, dtype, *, dim=3, low=0, special=False, regime=None, expect_error=None):
    x_shape, idx_shape = shapes
    x, index = make_inputs(x_shape, idx_shape, _TORCH[dtype], low=low, special=special)
    x_dev, idx_dev = to_device(x, index, device, dtype)
    if dtype not in SUPPORTED["dtype"]:
        with expect_error(UnsupportedAxisValue, ""):
            gen_gather(x_dev, dim, idx_dev)
        return
    if regime is not None:
        plan = gen_gather_plan(x_dev, dim, idx_dev)
        assert plan.regime == regime
        # BB-05: the plan reports its per-core footprint, inside the L1 bound, for this element size.
        assert plan.elem_bytes == x_dev.element_size()
        assert 0 < plan.footprint_bytes <= L1_BUDGET
        if regime == "window_lookup":
            assert plan.segment_elems == max(16, plan.window_bytes // plan.elem_bytes)
    out = gen_gather(x_dev, dim, idx_dev)
    assert_bit_exact(out, reference(x, 3, index), idx_shape, dtype)
    return x, x_dev, idx_dev, out


@pytest.mark.parametrize(
    "shapes, dtype, regime",
    [
        (C1, ttnn.bfloat16, "window_lookup"),
        (C2, ttnn.bfloat16, "window_lookup"),
        (C3, ttnn.bfloat16, "row_group_stream"),  # regime pin for Phase 0
        (C3, ttnn.float32, "row_group_stream"),  # refinement: refused until float32 is SUPPORTED
        (C1, ttnn.float32, "window_lookup"),  # Refinement 1 (BB-22): regime A in fp32, S = 16
    ],
    ids=["c1_bf16", "c2_bf16", "c3shape_bf16", "c3_fp32", "c1_fp32_regimeA"],
)
def test_gen_gather(device, shapes, dtype, regime, expect_error):
    run_case(device, shapes, dtype, regime=regime, expect_error=expect_error)


def test_gen_gather_dim_negative(device):
    run_case(device, C1, ttnn.bfloat16, dim=-1)


@pytest.mark.parametrize("shapes, dtype", [(C1, ttnn.bfloat16), (C3, ttnn.float32)], ids=["c1_bf16", "c3_fp32"])
def test_gen_gather_special_values(device, shapes, dtype, expect_error):
    run_case(device, shapes, dtype, special=True, expect_error=expect_error)


def test_gen_gather_top_indices(device):
    # indices in [W - 256, W): not representable in a float carrier
    run_case(device, C2, ttnn.bfloat16, low=C2[0][-1] - 256)


def test_gen_gather_new_index_same_program(device):
    # Rule 1 / BB-07: new index values on the same program, no new cache entry, new result buffer.
    x_shape, idx_shape = C2
    x, x_dev, idx_dev, out = run_case(device, C2, ttnn.bfloat16)
    n0 = device.num_program_cache_entries()
    index2 = torch.randint(0, x_shape[-1], idx_shape, dtype=torch.int32)
    idx2_dev = ttnn.from_torch(
        index2, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    out2 = gen_gather(x_dev, 3, idx2_dev)
    assert_bit_exact(out2, reference(x, 3, index2), idx_shape, ttnn.bfloat16)
    assert device.num_program_cache_entries() == n0
    assert out2.buffer_address() != out.buffer_address()


def _small(
    device, x_shape=(1, 1, 32, 64), idx_shape=(1, 1, 32, 32), idx_dtype=ttnn.uint32, idx_layout=ttnn.TILE_LAYOUT
):
    x = ttnn.from_torch(
        torch.randn(x_shape).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    raw = torch.randint(0, x_shape[-1], idx_shape, dtype=torch.int32)
    idx = ttnn.from_torch(raw, dtype=idx_dtype, layout=idx_layout, device=device)
    return x, idx


@pytest.mark.parametrize(
    "case",
    ["rank_mismatch", "idx_dtype", "idx_layout", "idx_h_mismatch", "dim_out_of_range"],
)
def test_gen_gather_validation(device, case, expect_error):
    # Call forms the native ttnn.gather rejects too (Refinement 4: same error kind, RuntimeError).
    if case == "rank_mismatch":
        x, idx = _small(device, (1, 32, 64), (1, 1, 32, 32))
        dim = 2
    elif case == "idx_dtype":
        x, idx = _small(device, idx_dtype=ttnn.int32)
        dim = 3
    elif case == "idx_layout":
        x, idx = _small(device, idx_layout=ttnn.ROW_MAJOR_LAYOUT)
        dim = 3
    elif case == "idx_h_mismatch":
        x, idx = _small(device, idx_shape=(1, 1, 64, 32))
        dim = 3
    else:
        x, idx = _small(device)
        dim = 4
    with expect_error((ValueError, RuntimeError), ""):
        gen_gather(x, dim, idx)


@pytest.mark.parametrize(
    "dtype, rows_per_group, row_quantum",
    [
        (ttnn.float32, 1, 1),
        (ttnn.float32, 8, 2),
        (ttnn.float32, 16, 1),
        (ttnn.float32, 32, 32),
        (ttnn.bfloat16, 2, 2),
        (ttnn.bfloat16, 16, 2),
        (ttnn.bfloat16, 32, 32),
    ],
    ids=["fp32_R1_Q1", "fp32_R8_Q2", "fp32_R16_Q1", "fp32_R32", "bf16_R2_Q2", "bf16_R16_Q2", "bf16_R32"],
)
def test_gen_gather_row_group_knob(device, dtype, rows_per_group, row_quantum):
    """Refinement 2: regime B's block extent R and work quantum Q are live knobs; every (R, Q) the plan
    can pick stays bit-exact — short groups at range ends and R-boundaries (Q < R), the R <= 16 collapsed
    column offset and the R = 32 two-half path of select_row_group — specials included."""
    from ttnn.operations.gen_gather.gen_gather_program_descriptor import compute_plan, create_program_descriptor

    x_shape, idx_shape = C3
    x, index = make_inputs(x_shape, idx_shape, _TORCH[dtype], special=True)
    x_dev, idx_dev = to_device(x, index, device, dtype)
    auto = gen_gather_plan(x_dev, 3, idx_dev)
    plan = compute_plan(
        x_shape,
        idx_shape,
        auto.elem_bytes,
        auto.grid,
        auto.window_bytes,
        rows_per_group=rows_per_group,
        row_quantum=row_quantum,
    )
    assert plan.regime == "row_group_stream"
    assert (plan.rows_per_group, plan.row_quantum) == (rows_per_group, row_quantum)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(idx_shape)), dtype, ttnn.TILE_LAYOUT, device, x_dev.memory_config()
    )
    out = ttnn.generic_op([x_dev, idx_dev, out], create_program_descriptor(plan, x_dev, idx_dev, out))
    assert_bit_exact(out, reference(x, 3, index), idx_shape, dtype)


@pytest.mark.parametrize(
    "dtype, rows_per_group, row_quantum, reader_select_slots, trisc_select_slots",
    [
        (ttnn.float32, 8, 2, 0, 0),
        (ttnn.float32, 8, 2, 8, 0),
        (ttnn.float32, 8, 2, 3, 5),
        (ttnn.float32, 32, 32, 2, 2),
        (ttnn.float32, 1, 1, 16, 0),
        (ttnn.bfloat16, 8, 2, 4, 4),
        (ttnn.bfloat16, 16, 2, 1, 7),
        (ttnn.bfloat16, 32, 32, 3, 1),
    ],
    ids=[
        "fp32_writer_only",
        "fp32_rd8",
        "fp32_rd3_tr5",
        "fp32_R32_rd2_tr2",
        "fp32_R1_reader_only",
        "bf16_rd4_tr4",
        "bf16_R16_rd1_tr7",
        "bf16_R32_rd3_tr1",
    ],
)
def test_gen_gather_select_split(device, dtype, rows_per_group, row_quantum, reader_select_slots, trisc_select_slots):
    """Refinement 3: regime B's select is split over reader / UNPACK+PACK TRISCs / writer by slot; every
    split (incl. writer-only, reader-only and bf16, whose out slots sit at their idx slot starts) is
    bit-exact with specials, and three repeat runs are bit-identical (BB-06: no early hand-over)."""
    from ttnn.operations.gen_gather.gen_gather_program_descriptor import compute_plan, create_program_descriptor

    x_shape, idx_shape = C3
    x, index = make_inputs(x_shape, idx_shape, _TORCH[dtype], special=True)
    x_dev, idx_dev = to_device(x, index, device, dtype)
    auto = gen_gather_plan(x_dev, 3, idx_dev)
    plan = compute_plan(
        x_shape,
        idx_shape,
        auto.elem_bytes,
        auto.grid,
        auto.window_bytes,
        rows_per_group=rows_per_group,
        row_quantum=row_quantum,
        reader_select_slots=reader_select_slots,
        trisc_select_slots=trisc_select_slots,
    )
    assert (plan.reader_select_slots, plan.trisc_select_slots) == (reader_select_slots, trisc_select_slots)
    ref = reference(x, 3, index)
    first = None
    for _ in range(3):
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape(list(idx_shape)), dtype, ttnn.TILE_LAYOUT, device, x_dev.memory_config()
        )
        out = ttnn.generic_op([x_dev, idx_dev, out], create_program_descriptor(plan, x_dev, idx_dev, out))
        assert_bit_exact(out, ref, idx_shape, dtype)
        got = ttnn.to_torch(out)
        if first is None:
            first = got
        else:
            assert torch.equal(first.view(torch.uint8), got.view(torch.uint8)), "repeat run differs"
