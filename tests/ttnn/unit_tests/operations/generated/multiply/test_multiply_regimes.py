# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tests of multiply's regimes and of the plan the host builds for a call:

- which regime the host chose, read off the plan it built, on a multi-block over_h shape and on a G > 1 shape;
  `split=` pins a regime, and one that cannot take the call is refused by name;
- row broadcast with distinct b values per column and non-constant a rows, multi-block runs, short blocks,
  and b broadcast along leading dims;
- the thread plan: kernels carry the regime's plan (`thread_plan`) as num_threads and the per-cluster work
  sums to the total; the FlatStream and RowBcastStrips kernels at other legal plans, and their plans narrowed on
  a small call (RowBcastStrips on ROW_BCAST_PLAN, NEO t a contiguous sub-run of its cluster's strips);
- partial last tile rows: a tile of an image's last tile row moves only the bytes of its logical rows, in DRAM
  and in L1, h <= 16 and h > 16, in both regimes that move tiles;
- one device session: another program before multiply, and tt-metal's to_layout after it, in both regimes.
- BankLocal: interleaved L1 calls whose operands' pages are the output's go to it (each cluster computes its
  own L1 bank's pages on borrowed rings, nothing crosses the NoC); its plan, its ring entries, its correctness on
  banks of uneven page counts and past the ring's end, `split=` pinning RowBcastStrips or FlatStream instead, and
  the calls it refuses.

Products of bfloat16 values are exact in fp32 DEST, so the output must equal torch's bfloat16 product bit
for bit.
"""

import pytest
import torch

import ttnn
from ttnn.operations.generated.multiply import multiply, validate
from ttnn.operations.generated.multiply.multiply import _dispatch
from ttnn.operations.generated.multiply.multiply_program_artifacts import (
    FLAT_STREAM_PLAN,
    BLOCK_PLAN,
    ROW_BCAST_PLAN,
    SHARDED_PLAN,
    create_program_artifacts,
    thread_plan,
    tile_span_bytes,
)


def _put(t, device, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)


def _pair(a_shape, b_shape, seed=0):
    torch.manual_seed(seed)
    return torch.randn(a_shape).to(torch.bfloat16), torch.randn(b_shape).to(torch.bfloat16)


def _expect_exact(got, ta, tb):
    expected = (ta.float() * tb.float()).to(torch.bfloat16)
    got = got.to(torch.bfloat16)
    assert got.shape == expected.shape, (got.shape, expected.shape)
    mismatch = (got.float() != expected.float()).sum().item()
    assert mismatch == 0, f"{mismatch} elements differ; max diff {(got.float() - expected.float()).abs().max()}"


def _run(device, a_shape, b_shape, **options):
    ta, tb = _pair(a_shape, b_shape)
    a, b = _put(ta, device), _put(tb, device)
    axes = validate(a, b)
    out, plan = _dispatch(a, b, axes, None, **options)
    _expect_exact(ttnn.to_torch(out), ta, tb)
    return plan


@pytest.mark.parametrize(
    "a_shape,b_shape,regime,G,block_cols,blocks_rows",
    [
        # 8 images x 16 columns = 128 strips, 4 per cluster: plan (4,4,2), one 4x1 block a NEO.
        ((2, 4, 128, 512), (2, 4, 1, 512), "RowBcastStrips", 1, 1, 4),
        # 16 strips under-fill 32 clusters: H split into G = 2 row groups, b read twice; 1 strip a cluster, 1 NEO.
        ((128, 512), (1, 512), "RowBcastStrips", 2, 1, 2),
        # 263 strips: 9 on the busiest cluster, plan (4,4,2), 3 a NEO (the last NEO 2).
        ((1, 4, 8400), (1, 1, 8400), "RowBcastStrips", 1, 3, 1),
        ((4, 8, 32, 256), (4, 8, 32, 256), "FlatStream", 1, None, None),
    ],
)
def test_regime_pinned(device, a_shape, b_shape, regime, G, block_cols, blocks_rows):
    plan = _run(device, a_shape, b_shape)
    assert plan.regime == regime
    assert plan.G == G
    if regime == "RowBcastStrips":
        assert plan.block_cols == block_cols
        assert plan.geo.ht // plan.G == blocks_rows


@pytest.mark.parametrize(
    "a_shape,b_shape,regime,other",
    [
        ((2, 4, 128, 512), (2, 4, 1, 512), "RowBcastStrips", "FlatStream"),
        ((4, 8, 32, 256), (4, 8, 32, 256), "FlatStream", "RowBcastStrips"),
    ],
)
def test_split_pins_the_regime(device, expect_error, a_shape, b_shape, regime, other):
    """The builder picks its regime through regimes.pick: `split=` names the regime the program runs, and a split
    whose predicate does not hold on the call is refused by name."""
    from ttnn.operations.generated.multiply import regimes

    ta, tb = _pair(a_shape, b_shape)
    a, b = _put(ta, device), _put(tb, device)
    axes = validate(a, b)
    assert regimes.pick(axes["broadcast"], axes["sharding"]) == regime
    assert _run(device, a_shape, b_shape).regime == regime
    assert _run(device, a_shape, b_shape, split=regime).regime == regime
    with expect_error(ValueError, "cannot take this call"):
        regimes.pick(axes["broadcast"], axes["sharding"], split=other)
    with expect_error(ValueError, "cannot take this call"):
        _dispatch(a, b, axes, None, split=other)


def test_row_bcast_distinct_columns(device):
    """b distinct in every column, a distinct in every row: a wrong b column or a wrong broadcast row shows."""
    H, W = 96, 160
    ta = (torch.arange(H).float()[:, None] / 8 + 1).expand(H, W).reshape(1, 1, H, W).to(torch.bfloat16)
    tb = (torch.arange(W).float() / 16 - 3).reshape(1, 1, 1, W).to(torch.bfloat16)
    a, b = _put(ta, device), _put(tb, device)
    _expect_exact(ttnn.to_torch(multiply(a, b)), ta, tb)


@pytest.mark.parametrize(
    "a_shape,b_shape",
    [
        ((4, 16, 64, 64), (4, 16, 1, 64)),  # 4 strips per cluster, two 2-column blocks: window ring wraps
        ((1, 40, 64, 96), (1, 40, 1, 96)),  # runs cut images mid-row: short blocks (cols < block_cols)
        ((2, 4, 64, 64), (1, 4, 1, 64)),  # b broadcast along dim 0 too
        ((2, 3, 64, 96), (1, 1, 1, 96)),  # b broadcast along both leading dims
        ((3, 64, 96), (96,)),  # b of rank 1
    ],
)
def test_row_bcast_blocks(device, a_shape, b_shape):
    plan = _run(device, a_shape, b_shape)
    assert plan.regime == "RowBcastStrips"


def test_thread_plan_carried_and_work_covers_output(device):
    """The program carries its regime's thread plan on its kernels and the clusters' work adds up to the whole
    output."""
    for a_shape, b_shape in (((2, 4, 128, 512), (2, 4, 1, 512)), ((1, 3, 320, 320), (1, 3, 320, 320))):
        ta, tb = _pair(a_shape, b_shape)
        a, b = _put(ta, device), _put(tb, device)
        axes = validate(a, b)
        out = ttnn.allocate_tensor_on_device(
            ttnn.TensorSpec(ttnn.Shape(list(a.shape)), ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.BufferType.DRAM), device
        )
        spec, _, _, plan = create_program_artifacts(
            a, b, out, broadcast=axes["broadcast"], compute_kernel_config=ttnn.ComputeConfigDescriptor()
        )
        assert plan.threads == thread_plan(plan.regime, max(plan.counts.values()))
        assert [k.num_threads for k in spec.kernels] == list(plan.threads)
        assert sum(plan.counts.values()) == plan.num_units
        tiles = plan.num_units * (plan.geo.ht // plan.G if plan.regime == "RowBcastStrips" else 1)
        assert tiles == out.buffer_num_pages()


@pytest.mark.parametrize("threads", [(2, 2, 2), (4, 4, 2), (1, 4, 1)], ids=lambda p: "R%dC%dW%d" % p)
@pytest.mark.parametrize("shape", [(1, 3, 320, 320), (2, 3, 49, 96)], ids=["aligned", "last_row_cut"])
def test_flat_stream_other_plans(device, threads, shape):
    """FlatStream deals per tile: the plan is a live knob (one constant), not a fixed (1, 1, 1); a partial last
    tile row (H % 32 = 17) is cut under every plan (the reader's and writer's running tile positions)."""
    plan = _run(device, shape, shape, threads=threads)
    assert plan.threads == threads


@pytest.mark.parametrize("threads", [(1, 1, 1), (2, 2, 1), (2, 2, 2), (4, 4, 1)], ids=lambda p: "R%dC%dW%d" % p)
@pytest.mark.parametrize(
    "a_shape,b_shape",
    [((1, 4, 8400), (1, 1, 8400)), ((2, 4, 128, 512), (2, 4, 1, 512)), ((1, 1, 96, 33 * 32), (1, 1, 1, 33 * 32))],
    ids=["yolo_8400", "multi_image", "ht3_33_strips"],
)
def test_row_bcast_other_plans(device, a_shape, b_shape, threads):
    """RowBcastStrips runs under any plan with R == C (reader hart t feeds NEO t), sub-runs of every length."""
    plan = _run(device, a_shape, b_shape, threads=threads)
    assert plan.regime == "RowBcastStrips" and plan.threads == threads


def test_flat_stream_plan_rule(device):
    """FlatStream takes FLAT_STREAM_PLAN and RowBcastStrips ROW_BCAST_PLAN where the busiest cluster has at least
    C units, and fewer NEOs where it has fewer (each thread costs its start); RowBcastStrips keeps R == C.
    ShardedLocal with b of a's shape takes SHARDED_PLAN's C NEOs, halved until C divides the shard, R and W capped at
    C; with b of size 1 along H it takes (1, 1, 1)."""
    assert thread_plan("FlatStream", 32) == FLAT_STREAM_PLAN
    assert thread_plan("FlatStream", 3) == (2, 2, 2)
    assert thread_plan("FlatStream", 1) == (1, 1, 1)
    assert thread_plan("RowBcastStrips", 64) == ROW_BCAST_PLAN == (4, 4, 2)
    assert thread_plan("RowBcastStrips", 3) == (2, 2, 2)
    assert thread_plan("RowBcastStrips", 1) == (1, 1, 1)
    assert thread_plan("ShardedLocal", 16) == SHARDED_PLAN == (4, 4, 2)
    assert thread_plan("ShardedLocal", 6) == (2, 2, 2)
    assert thread_plan("ShardedLocal", 3) == (1, 1, 1)
    assert thread_plan("ShardedLocal", 64, "over_h") == BLOCK_PLAN == (1, 1, 1)
    plan = _run(device, (1, 1, 128, 512), (1, 1, 128, 512))
    assert plan.regime == "FlatStream" and plan.threads == thread_plan("FlatStream", max(plan.counts.values()))
    plan = _run(device, (1, 1, 32, 64), (1, 1, 32, 64))  # 2 tiles: one a cluster, one NEO each
    assert plan.threads == (1, 1, 1)


def test_tile_span_bytes():
    """The bytes of a tile page that hold its first h rows: face 0 and h rows of face 1 (h <= 16), faces 0-2 and
    h - 16 rows of face 3 (h > 16), rounded to the NoC alignment; the whole page when nothing is cut."""
    assert tile_span_bytes(2048, 4, 64) == 512 + 128
    assert tile_span_bytes(2048, 1, 64) == 512 + 64
    assert tile_span_bytes(2048, 1, 16) == 512 + 32
    assert tile_span_bytes(2048, 18, 64) == 1536 + 64
    assert tile_span_bytes(2048, 31, 16) == 1536 + 15 * 32
    assert tile_span_bytes(2048, 32, 64) == tile_span_bytes(2048, 64, 64) == 2048


@pytest.mark.parametrize("placement", ["DRAM", "L1"])
@pytest.mark.parametrize(
    "a_shape,b_shape",
    [
        ((1, 4, 8400), (1, 1, 8400)),  # RowBcastStrips, h = 4, one tile row
        ((2, 4, 100, 512), (2, 4, 1, 512)),  # RowBcastStrips, Ht = 4, the last row cut (h = 4), several blocks
        ((1, 1, 50, 256), (1, 1, 1, 256)),  # RowBcastStrips, h = 18
        ((1, 1, 63, 64), (1, 1, 1, 64)),  # RowBcastStrips, h = 31
        ((1, 4, 8400), (1, 4, 8400)),  # FlatStream, h = 4
        ((2, 3, 49, 96), (2, 3, 49, 96)),  # FlatStream, h = 17, several images
        ((1, 1, 33, 17), (1, 1, 1, 17)),  # RowBcastStrips, h = 1, w_non_aligned
    ],
)
def test_partial_last_row(device, a_shape, b_shape, placement):
    """Tiles of an image's last tile row move only their logical rows; the logical elements are exact."""
    memory_config = ttnn.DRAM_MEMORY_CONFIG if placement == "DRAM" else ttnn.L1_MEMORY_CONFIG
    ta, tb = _pair(a_shape, b_shape)
    a, b = _put(ta, device, memory_config), _put(tb, device, memory_config)
    out = multiply(a, b)
    _expect_exact(ttnn.to_torch(out), ta, tb)
    # tt-metal's untilize of the result, in the same session
    _expect_exact(ttnn.to_torch(ttnn.from_device(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT))), ta, tb)


def test_one_device_session(device):
    """Another program before multiply, tt-metal's untilize after it, both regimes, in one session."""
    for seed, (a_shape, b_shape) in enumerate(
        [((1, 3, 320, 320), (1, 3, 320, 320)), ((2, 4, 128, 512), (2, 4, 1, 512)), ((1, 4, 400), (1, 1, 400))]
    ):
        ta, tb = _pair(a_shape, b_shape, seed)
        # Another program first: a tilize of b on the device.
        b_rm = ttnn.from_torch(tb, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        b = ttnn.to_layout(b_rm, ttnn.TILE_LAYOUT)
        a = _put(ta, device)
        out = multiply(a, b)
        # A program of tt-metal's own after multiply: an untilize with untagged transfers.
        got = ttnn.to_torch(ttnn.from_device(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)))
        _expect_exact(got, ta, tb)


def test_output_placement_follows_first_operand(device):
    """The output is interleaved in the first operand's buffer."""
    ta, tb = _pair((1, 4, 400), (1, 1, 400))
    a, b = _put(ta, device, ttnn.L1_MEMORY_CONFIG), _put(tb, device, ttnn.L1_MEMORY_CONFIG)
    out = multiply(a, b, dtype=ttnn.bfloat16)
    assert out.memory_config().buffer_type == ttnn.BufferType.L1
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    _expect_exact(ttnn.to_torch(out), ta, tb)


def test_refusals(device, expect_error):
    ta, tb = _pair((1, 1, 32, 64), (1, 1, 32, 50))
    a, b = _put(ta, device), _put(tb, device)
    with expect_error(ValueError, "do not broadcast"):  # the shapes differ where neither has size 1
        multiply(a, b)
    ta, tb = _pair((1, 1, 32, 64), (1, 1, 32, 64))
    a, b = _put(ta, device), _put(tb, device)
    with expect_error(NotImplementedError, "fp32_dest_acc_en"):  # a float32 result from a 16-bit accumulator
        multiply(a, b, dtype=ttnn.float32, compute_kernel_config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=False))


@pytest.mark.parametrize(
    "fidelity,approx,full_sync",
    [(ttnn.MathFidelity.HiFi4, True, True), (ttnn.MathFidelity.LoFi, False, False)],
    ids=["HiFi4-approx-fullsync", "LoFi"],
)
def test_compute_config_passed_through(device, fidelity, approx, full_sync):
    """Any math_fidelity / math_approx_mode is accepted, and the whole config reaches the compute kernel
    (math_approx_mode -> sfpu_precision_mode, dst_full_sync_en -> single-buffered DEST)."""
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=fidelity, fp32_dest_acc_en=True, math_approx_mode=approx, dst_full_sync_en=full_sync
    )
    for a_shape, b_shape in (((1, 1, 64, 128), (1, 1, 64, 128)), ((1, 4, 400), (1, 1, 400))):
        ta, tb = _pair(a_shape, b_shape)
        a, b = _put(ta, device), _put(tb, device)
        axes = validate(a, b, compute_kernel_config=cfg)
        out = ttnn.allocate_tensor_on_device(
            ttnn.TensorSpec(ttnn.Shape(list(a.shape)), ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.BufferType.DRAM), device
        )
        spec, _, _, _ = create_program_artifacts(a, b, out, broadcast=axes["broadcast"], compute_kernel_config=cfg)
        hw = spec.kernels[1].hw_config
        assert hw.fpu_math_fidelity == fidelity
        assert hw.double_buffer_dest == (not full_sync)
        assert hw.sfpu_precision_mode == (
            ttnn.experimental.Precision.Approximate if approx else ttnn.experimental.Precision.Precise
        )
        got = ttnn.to_torch(multiply(a, b, compute_kernel_config=cfg))
        if fidelity == ttnn.MathFidelity.HiFi4:
            _expect_exact(got, ta, tb)
        else:  # LoFi drops multiplier passes: close, not exact
            expected = ta.float() * tb.float()
            assert torch.corrcoef(torch.stack([got.float().flatten(), expected.flatten()]))[0, 1] > 0.99


# --- BankLocal ------------------------------------------------------------------------------------------------------

SILU = [ttnn.UnaryOpType.SILU]


@pytest.mark.parametrize(
    "a_shape,b_shape,silu,threads,entries",
    [
        # 263 pages: banks 0-6 hold 9, the rest 8; ring of 8 entries, NEO 0's third page past it (read and packed by index)
        ((1, 4, 8400), (1, 1, 8400), False, (4, 4, 2), 8),
        # 13 pages, one a bank: C halved to 1
        ((1, 4, 400), (1, 1, 400), False, (1, 1, 1), 1),
        # rank 4, leading dims equal, 120 pages: 4 a bank (24 banks), 3 (8 banks)
        ((2, 3, 4, 640), (2, 3, 1, 640), False, (4, 4, 2), 4),
        # rank 2, b of size 1 along H, H not tile-aligned, 125 pages: 4 a bank (29 banks), 3 (3 banks)
        ((20, 4000), (1, 4000), False, (4, 4, 2), 4),
        # broadcast none: FlatStream's pages, here read where they lie
        ((1, 1, 64, 2048), (1, 1, 64, 2048), False, (4, 4, 2), 4),
        # the fused SiLU loop on bank slices (b of a's shape): bit-identical to FlatStream's result of the same loop
        ((1, 1, 32, 9728), (1, 1, 32, 9728), True, (4, 4, 2), 8),
    ],
)
def test_bank_local(device, a_shape, b_shape, silu, threads, entries):
    ta, tb = _pair(a_shape, b_shape)
    a, b = _put(ta, device, ttnn.L1_MEMORY_CONFIG), _put(tb, device, ttnn.L1_MEMORY_CONFIG)
    kw = dict(input_tensor_a_activations=SILU) if silu else {}
    axes = validate(a, b, **kw)
    out, plan = _dispatch(a, b, axes, None)
    assert plan.regime == "BankLocal" and plan.threads == threads and plan.entries == entries
    assert sum(plan.counts.values()) == plan.num_units == out.buffer_num_pages()
    assert out.memory_config().buffer_type == ttnn.BufferType.L1 and not out.memory_config().is_sharded()
    got = ttnn.to_torch(out)
    if silu:  # the same fused loop on FlatStream's rings: the same bits
        ref, ref_plan = _dispatch(a, b, axes, None, split="FlatStream")
        assert ref_plan.regime == "FlatStream"
        assert torch.equal(got, ttnn.to_torch(ref))
    else:
        _expect_exact(got, ta, tb)
        # the regime the selection passed over gives the same bits
        other = "FlatStream" if axes["broadcast"] == "none" else "RowBcastStrips"
        ref, ref_plan = _dispatch(a, b, axes, None, split=other)
        assert ref_plan.regime == other
        _expect_exact(ttnn.to_torch(ref), ta, tb)


def test_bank_local_refused(device, expect_error):
    """Calls whose operands' pages are not the output's, or that are not in L1, stay with the other regimes; pinning
    BankLocal there is refused by name."""
    l1 = ttnn.L1_MEMORY_CONFIG
    for a_shape, b_shape, mc, regime in (
        ((1, 1, 64, 256), (1, 1, 1, 256), l1, "RowBcastStrips"),  # two tile rows: b's pages are not the output's
        ((4, 1, 4, 256), (1, 1, 1, 256), l1, "RowBcastStrips"),  # b broadcast along a leading dim
        ((1, 4, 8400), (1, 1, 8400), ttnn.DRAM_MEMORY_CONFIG, "RowBcastStrips"),  # DRAM
        ((1, 1, 64, 256), (1, 1, 64, 256), ttnn.DRAM_MEMORY_CONFIG, "FlatStream"),
    ):
        ta, tb = _pair(a_shape, b_shape)
        a, b = _put(ta, device, mc), _put(tb, device, mc)
        out, plan = _dispatch(a, b, validate(a, b), None)
        assert plan.regime == regime
        _expect_exact(ttnn.to_torch(out), ta, tb)
        with expect_error(ValueError, "cannot take this call"):
            _dispatch(a, b, validate(a, b), None, split="BankLocal")


def test_bank_local_one_device_session(device):
    """Another program before BankLocal and tt-metal's to_layout on its output after it, in one session."""
    for a_shape, b_shape in (((1, 4, 8400), (1, 1, 8400)), ((1, 1, 64, 2048), (1, 1, 64, 2048))):
        ta, tb = _pair(a_shape, b_shape)
        a, b = _put(ta, device, ttnn.L1_MEMORY_CONFIG), _put(tb, device, ttnn.L1_MEMORY_CONFIG)
        before = ttnn.to_layout(a, ttnn.ROW_MAJOR_LAYOUT)
        out, plan = _dispatch(a, b, validate(a, b), None)
        assert plan.regime == "BankLocal"
        _expect_exact(ttnn.to_torch(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)), ta, tb)
        assert torch.equal(ttnn.to_torch(before), ta)
