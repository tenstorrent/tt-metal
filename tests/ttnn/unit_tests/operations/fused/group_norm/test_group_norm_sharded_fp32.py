# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
L1 HEIGHT_SHARDED / BLOCK_SHARDED Float32 input, ROW_MAJOR and TILE, out of place and in place, with Float32 and bf16
ROW_MAJOR gamma / beta.

The shapes are native's GN_SHARDED_SHAPES (test_group_norm_sharded_all_config), (N, C, H, W) -> (N, 1, H*W, C), with
native's grid: shard = (N*H*W / grid_x, C / grid_y), height-sharded when grid_y = 1. Native's grid_x splits the rows
and grid_y splits C, which is this suite's "COL" placement (grid_x rows, grid_y channels).

The sharded kernels run the interleaved Float32 path on the shard: the SFPU shift (x - k in fp32, the pilot k the
full Float32 sample), the exact hi / lo moments, a lossless ROW_MAJOR tilize (UnpackToDestFp32, staged rows too)
and the centred normalize. The planner must pick that path for every sharded Float32 input (sfpu_shift).

Reference: GroupNorm in fp64 of the quantized input and gamma / beta; bar TOLERANCES[float32] as for the interleaved
Float32 tests. The large-mean bar is in test_group_norm_large_mean.py (fp32_sharded_* ids).
"""

import functools
import re

import pytest
import torch
import ttnn

from tests.ttnn.unit_tests.operations.fused.group_norm.group_norm_test_utils import (
    EPS,
    TOLERANCES,
    check_output,
    check_placement,
    group_norm_plan,
    shard_config,
    shard_memory_config,
)

pytestmark = pytest.mark.use_module_device

F32, BF16 = ttnn.float32, ttnn.bfloat16
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT

# (inputs, layouts): inputs as in group_norm_test_utils, (shape, num_groups, (grid_x, grid_y), kind).
# fmt: off
SHAPES = [
    # (1, 320, 32, 32) G16, 8 cores: shard 128 x 320, a unit of 8 cores per image.
    pytest.param(((1, 1, 1024, 320), 16, (8, 1), "HS"), (RM, TILE), id="hs_1024x320_g16_8"),
    # (1, 256, 1, 256) G16, 1 core: shard 256 x 256 (256 KB).
    pytest.param(((1, 1, 256, 256), 16, (1, 1), "HS"), (RM, TILE), id="hs_256x256_g16_1"),
    # (1, 128, 1, 512) G16, 4 cores: shard 128 x 128.
    pytest.param(((1, 1, 512, 128), 16, (4, 1), "HS"), (RM, TILE), id="hs_512x128_g16_4"),
    # (1, 1280, 1, 512) G32, 8 x 8: shard 64 x 160 (W = 5, 4 groups per column).
    pytest.param(((1, 1, 512, 1280), 32, (8, 8), "COL"), (RM, TILE), id="bs_512x1280_g32_8x8"),
    # (2, 512, 32, 32) G32, 8 x 8: shard 256 x 64, 4 cores per image.
    pytest.param(((2, 1, 1024, 512), 32, (8, 8), "COL"), (RM, TILE), id="bs_2x1024x512_g32_8x8"),
    # (1, 1280, 16, 16) G32, 8 x 4: shard 32 x 320 (one tile row per core).
    pytest.param(((1, 1, 256, 1280), 32, (8, 4), "COL"), (RM, TILE), id="bs_256x1280_g32_8x4"),
    # (2, 64, 1, 32) G2, 1 core: shard 64 x 64, two images on one core.
    pytest.param(((2, 1, 32, 64), 2, (1, 1), "HS"), (RM, TILE), id="hs_2x32x64_g2_1"),
    # (1, 800, 16, 32) G16, 8 cores: shard 64 x 800, C % 32 != 0 (ROW_MAJOR only; W = 25, 50 channels per group).
    pytest.param(((1, 1, 512, 800), 16, (8, 1), "HS"), (RM,), id="hs_512x800_g16_8"),
]
# fmt: on


def _cases():
    for p in SHAPES:
        inputs, layouts = p.values
        for layout in layouts:
            yield pytest.param(inputs, layout, id=f"{p.id}-{'rm' if layout == RM else 'tile'}")


# Ragged ROW_MAJOR block shards (test_group_norm_ragged.py's geometry): the staged k-filled tile rows (tilized from
# RM_STAGE_IN, copied back by the writer in Float32 sticks) and the COL_MASK lane select of a padded last column,
# whose Float32 pilot lanes are unspecified. The planned feature is asserted so the case cannot drift off it.
# fmt: off
RAGGED = [
    pytest.param(((1, 1, 1024, 1280), 32, (8, 7)), "stage_pages", id="rm_1024x1280_8x7_padrow"),
    pytest.param(((2, 1, 256, 1280), 32, (8, 3)), "stage_pages", id="rm_2x256x1280_8x3_straddle"),
    pytest.param(((1, 1, 4096, 640), 32, (6, 8)), "col_mask", id="rm_4096x640_6x8_padcol"),
]
# fmt: on


def _reference(x, G, gamma, beta):
    out = torch.nn.functional.group_norm(
        x.double().squeeze(1).permute(0, 2, 1), G, weight=gamma.double(), bias=beta.double(), eps=EPS
    )
    return out.permute(0, 2, 1).unsqueeze(1)


def _run(device, inputs, layout, inplace, affine_dtype, feature=None):
    shape, G = inputs[0], inputs[1]
    C = shape[-1]
    torch_affine = torch.float32 if affine_dtype == F32 else torch.bfloat16
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32)
    gamma = torch.randn(C, dtype=torch.float32).to(torch_affine)
    beta = torch.randn(C, dtype=torch.float32).to(torch_affine)
    expected = _reference(x, G, gamma, beta)

    cfg = shard_memory_config(inputs, layout=layout, dtype=F32, device=device)
    x_tt = ttnn.from_torch(x, dtype=F32, layout=layout, device=device, memory_config=cfg)
    tg = ttnn.from_torch(
        gamma.reshape(1, 1, 1, C), dtype=affine_dtype, layout=RM, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    tb = ttnn.from_torch(
        beta.reshape(1, 1, 1, C), dtype=affine_dtype, layout=RM, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    plan = group_norm_plan(x_tt, G, weight=tg, bias=tb, epsilon=EPS, inplace=inplace)
    assert not plan["sharded_fallback"], f"sharded Float32 must run the sharded kernels: {plan}"
    assert plan["exact_moments"] and plan["sfpu_shift"], f"sharded Float32 must plan the SFPU shift: {plan}"
    if feature is not None:
        assert plan[feature], f"the case must plan {feature}: {plan}"

    address = x_tt.buffer_address()
    out = ttnn.group_norm(x_tt, G, weight=tg, bias=tb, epsilon=EPS, inplace=inplace)
    check_placement(cfg, address, out, sharded=True, inplace=inplace)
    check_output(out, expected, shape=shape, dtype=F32, expected_layout=layout, tolerance=TOLERANCES[F32])


@pytest.mark.parametrize("affine_dtype", [F32, BF16], ids=["gb_fp32", "gb_bf16"])
@pytest.mark.parametrize("inplace", [False, True], ids=["oop", "inplace"])
@pytest.mark.parametrize("inputs, layout", list(_cases()))
def test_sharded_fp32(device, inputs, layout, inplace, affine_dtype):
    _run(device, inputs, layout, inplace, affine_dtype)


@pytest.mark.parametrize("inplace", [False, True], ids=["oop", "inplace"])
@pytest.mark.parametrize("inputs, feature", RAGGED)
def test_sharded_fp32_ragged_rm(device, inputs, feature, inplace):
    _run(device, inputs, RM, inplace, F32, feature)


# ---------------- Group map aliased onto the gamma map (planner Plan::map_aliased) ----------------
# The last-resort plan for a sharded input with gamma / beta and one image segment per core: the group map takes the
# first W bf16 tiles of the gamma map's CB instead of its own (W * 2 KB), and the reader builds the gamma / beta maps
# only after compute's collapse has popped the group map. Planned only when nothing else fits L1.

# Wormhole runs this cell (in place, Float32 gamma / beta) only with the alias: without it the static CBs need
# 903296 B of the 868736 B below the 512 KB shard. Blackhole has room for it and is driven there by L1 fillers.
ALIAS_CELL = ((1, 1, 4096, 1024), 32, (8, 4), "HS")
# Native group_norm runs ALIAS_CELL on Wormhole at relative RMS 0.00204; the alias changes no arithmetic, so the bar
# is native's plus ~8% for the different random draw (the Float32 bar, TOLERANCES[float32], is 0.01).
ALIAS_REL_RMS = 0.0022
# Budget step while driving a plan onto the alias: below the alias's W * 2 KB saving minus the gather pair the R = 1
# fallback saves (here 64 KB - 8 KB), so a step cannot jump over the window where only the alias fits.
ALIAS_STEP_BYTES = 16384

_REFUSAL = re.compile(r"\((\d+) B\) exceed the L1 left beside the shards \((\d+) B\)")


def _l1_filler(device, nbytes):
    """An uninitialized L1 tensor of nbytes (rounded up to 64 B) on every core of the compute grid: it lowers the L1
    budget group_norm measures (the lowest live L1 buffer) when it lands below the other buffers."""
    grid = device.compute_with_storage_grid_size()
    words = -(-nbytes // 64) * 16
    cfg = shard_config(
        (1, words), (grid.x, grid.y), ttnn.TensorMemoryLayout.HEIGHT_SHARDED, layout=RM, dtype=F32, device=device
    )
    return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, grid.x * grid.y, words]), F32, RM, device, cfg)


def _plan_or_refusal(x_tt, G, tg, tb):
    try:
        return group_norm_plan(x_tt, G, weight=tg, bias=tb, epsilon=EPS, inplace=True), None
    except NotImplementedError as e:
        return None, str(e)


def _budget(plan, refusal):
    if plan is not None:
        return plan["l1_budget"]
    m = _REFUSAL.search(refusal)
    assert m, f"expected an L1 refusal: {refusal}"
    return int(m.group(2))


def _lower_budget(device, query, target, fillers):
    """Allocate L1 fillers until the budget `query` plans against is at most target. A filler that lands in a hole
    above the lowest buffer leaves the budget unchanged; the next one goes lower."""
    for _ in range(16):
        budget = _budget(*query())
        if budget <= target:
            return budget
        fillers.append(_l1_filler(device, budget - target))
    pytest.fail(f"L1 fillers did not bring the budget to {target} B")


def _alias_cell_tensors(device, affine=True, inputs=ALIAS_CELL):
    shape, G = inputs[0], inputs[1]
    C = shape[-1]
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32)
    cfg = shard_memory_config(inputs, layout=RM, dtype=F32, device=device)
    x_tt = ttnn.from_torch(x, dtype=F32, layout=RM, device=device, memory_config=cfg)
    gamma = beta = tg = tb = None
    if affine:
        gamma = torch.randn(C, dtype=torch.float32)
        beta = torch.randn(C, dtype=torch.float32)
        tg, tb = (
            ttnn.from_torch(
                v.reshape(1, 1, 1, C), dtype=F32, layout=RM, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            for v in (gamma, beta)
        )
    return x, gamma, beta, cfg, x_tt, tg, tb


def _run_aliased(device, force):
    """ALIAS_CELL in place on the alias plan (force: L1 fillers lower the budget until the planner falls back to it),
    against the fp64 reference."""
    shape, G = ALIAS_CELL[0], ALIAS_CELL[1]
    x, gamma, beta, cfg, x_tt, tg, tb = _alias_cell_tensors(device)
    query = functools.partial(_plan_or_refusal, x_tt, G, tg, tb)
    fillers = []
    try:
        for _ in range(64):
            plan, refusal = query()
            assert refusal is None, f"refused before the alias was planned: {refusal}"
            if plan["map_aliased"] or not force:
                break
            _lower_budget(device, query, min(plan["l1_budget"], plan["footprint"]) - ALIAS_STEP_BYTES, fillers)
        assert plan["map_aliased"], f"the cell must plan the aliased group map: {plan}"
        # The alias saves enough for the preferred gathered pair (Float32 hi / lo moments).
        assert plan["gather_rows"] == 2 and plan["sfpu_shift"] and not plan["sharded_fallback"], plan
        assert plan["footprint"] <= plan["l1_budget"], plan

        address = x_tt.buffer_address()
        out = ttnn.group_norm(x_tt, G, weight=tg, bias=tb, epsilon=EPS, inplace=True)
        check_placement(cfg, address, out, sharded=True, inplace=True)
        m = check_output(
            out,
            _reference(x, G, gamma, beta),
            shape=shape,
            dtype=F32,
            expected_layout=RM,
            tolerance=(TOLERANCES[F32][0], ALIAS_REL_RMS),
        )
        print(f"\nmap_aliased: budget {plan['l1_budget']} B, footprint {plan['footprint']} B, rel RMS {m['rms']:.6f}")
    finally:
        for f in fillers:
            f.deallocate()


def test_map_aliased_wh_cell(device):
    if device.arch() != ttnn.device.Arch.WORMHOLE_B0:
        pytest.skip("only Wormhole's L1 needs the alias for this cell (test_map_aliased_forced covers other arches)")
    _run_aliased(device, force=False)


def test_map_aliased_forced(device):
    _run_aliased(device, force=True)


def _assert_refusal_unchanged(device, x_tt, G, tg, tb, saving):
    """Ineligible for the alias: at a budget in [X - saving, X), X the static-CB total of the refusal, the solve
    still refuses with X (an aliased plan would have fitted there)."""
    query = functools.partial(_plan_or_refusal, x_tt, G, tg, tb)
    fillers = []
    try:
        _lower_budget(device, query, 65536, fillers)
        plan, refusal = query()
        assert plan is None, f"the shape plans in 64 KB: {plan}"
        m = _REFUSAL.search(refusal)
        assert m, refusal
        cbs = int(m.group(1))
        for f in fillers:
            f.deallocate()
        fillers.clear()
        budget = _lower_budget(device, query, cbs - saving // 2, fillers)
        if budget < cbs - saving:
            pytest.skip(f"the L1 budget {budget} B is already below {cbs - saving} B without fillers")
        plan, refusal = query()
        assert plan is None, f"planned in [{cbs - saving}, {cbs}) B: {plan}"
        m = _REFUSAL.search(refusal)
        assert m and int(m.group(1)) == cbs, f"the refusal changed: {refusal}"
    finally:
        for f in fillers:
            f.deallocate()


def test_map_aliased_refused_without_affine(device):
    x_tt = _alias_cell_tensors(device, affine=False)[4]
    _assert_refusal_unchanged(device, x_tt, ALIAS_CELL[1], None, None, saving=32 * 2048)


def test_map_aliased_refused_multi_segment(device):
    # 2 images of 96 rows on 3 cores of 64 rows: core 1 holds the end of image 0 and the start of image 1 (NSEG = 2).
    inputs = ((2, 1, 96, 1024), 32, (3, 1), "HS")
    _, _, _, _, x_tt, tg, tb = _alias_cell_tensors(device, inputs=inputs)
    _assert_refusal_unchanged(device, x_tt, inputs[1], tg, tb, saving=32 * 2048)


# Shapes that plan without the alias: the solve tries every non-aliased choice first, so map_aliased is False and the
# plan is the one solved before the alias existed. Plan-only (uninitialized tensors, no launch).
# fmt: off
PLAN_INVARIANT = [p.values[0] for p in SHAPES] + [p.values[0][:3] + ("BS",) for p in RAGGED] + [
    ((1, 1, 1024, 320), 16),  # DRAM interleaved
    ((1, 1, 4096, 1024), 32),
]
# fmt: on


@pytest.mark.parametrize("affine_dtype", [F32, BF16], ids=["gb_fp32", "gb_bf16"])
@pytest.mark.parametrize("layout", [RM, TILE], ids=["rm", "tile"])
def test_map_aliased_plan_invariance(device, layout, affine_dtype):
    planned = 0
    for inputs in PLAN_INVARIANT:
        shape, G = inputs[0], inputs[1]
        if layout == TILE and shape[-1] % 32 != 0:
            continue
        sharded = len(inputs) > 2
        mem = (
            shard_memory_config(inputs, layout=layout, dtype=F32, device=device) if sharded else ttnn.DRAM_MEMORY_CONFIG
        )
        x = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), F32, layout, device, mem)
        g = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, shape[-1]]), affine_dtype, RM, device, ttnn.DRAM_MEMORY_CONFIG
        )
        try:
            for inplace in (False, True) if sharded else (False,):
                for weight, bias in ((g, g), (None, None)):
                    try:
                        plan = group_norm_plan(x, G, weight=weight, bias=bias, epsilon=EPS, inplace=inplace)
                    except NotImplementedError:
                        continue
                    if plan["sharded_fallback"]:
                        continue
                    assert not plan["map_aliased"], f"{inputs} inplace={inplace}: {plan}"
                    planned += 1
        finally:
            x.deallocate()
            g.deallocate()
    assert planned > 0
