# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
L1 HEIGHT_SHARDED / BLOCK_SHARDED TILE input with H*W % 32 != 0, bf16 and Float32.

A TILE image of HW rows occupies ceil(HW / 32) * 32 shard rows: its last tile row holds HR = HW % 32 valid rows and
32 - HR pad rows whose content is whatever the tensor's padding holds. The op keeps those rows out of the moments in
compute (planner flags the segment that ends an image; compute GN_PAD_HR), so the result must not depend on the pad
content at all. Covered here:

  * native's G4 cells (HS 1x1, BLOCK 2x1 / 2x2, dirty padding 7.0 on 2x1 .. 8x4, C = 1024 with G 16 / 32 / 64, HS over
    7 cores with the image's end on the last core), as the shapes our API takes;
  * HR edges 1, 8, 13, 16, 17, 31 (the predicated partial row group, both tile halves) and HW < 32;
  * geometry: two image ends on one core, an image straddling a core boundary, ROW_MAJOR and COL_MAJOR block grids,
    ragged shards, in place;
  * Float32 (the SFPU-shift walk skips the pad vectors), a large mean, bf16 / Float32 gamma and beta;
  * pad invariance: the same logical input with pad rows 0, 7.0, 1e30 and NaN gives bit-identical output;
  * the program cache keeps HW % 32 != 0 apart from its tile-aligned twin.

Inputs: the padded tensor (N, 1, ceil(HW / 32) * 32, C) is built on host with the chosen pad value, put on device as
TILE and viewed as logical (N, 1, HW, C) by ttnn.reshape(logical, padded), so its pad rows keep that value; it is then
moved to the shard. The reference is GroupNorm in fp64 of the quantized input; bars are TOLERANCES per dtype as in the
other sharded tests.
"""

import math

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
)

pytestmark = pytest.mark.use_module_device

BF16, F32 = ttnn.bfloat16, ttnn.float32
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
_TORCH = {BF16: torch.bfloat16, F32: torch.float32}


def _ceil(n, m):
    return -(-n // m)


def _hwp(HW):
    return _ceil(HW, 32) * 32


def _shard_cfg(shape, grid, kind, dtype, device):
    """L1 sharded config over the PADDED rows N * ceil(HW / 32) * 32 (a TILE image keeps its pad rows in the shard).
    kind "HS": HEIGHT_SHARDED over grid_x * grid_y cores; "COL": BLOCK_SHARDED COL_MAJOR, grid_x splits the rows and
    grid_y splits C (native's G4 grids); "BS": BLOCK_SHARDED ROW_MAJOR, grid_x splits C and grid_y the rows."""
    N, _, HW, C = shape
    rows = N * _hwp(HW)
    gx, gy = grid
    if kind == "HS":
        shard = (_ceil(_ceil(rows, gx * gy), 32) * 32, C)
        layout, orientation = ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.ShardOrientation.ROW_MAJOR
    elif kind == "COL":
        shard = (_ceil(_ceil(rows, gx), 32) * 32, _ceil(_ceil(C, gy), 32) * 32)
        layout, orientation = ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.ShardOrientation.COL_MAJOR
    else:
        shard = (_ceil(_ceil(rows, gy), 32) * 32, _ceil(_ceil(C, gx), 32) * 32)
        layout, orientation = ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.ShardOrientation.ROW_MAJOR
    return shard_config(shard, grid, layout, layout=TILE, dtype=dtype, orientation=orientation, device=device)


def _padded_input(x, pad, dtype, cfg, device):
    """x (N, 1, HW, C) on device as TILE, its pad rows HW..HWp-1 holding `pad`, in the sharded config `cfg`."""
    N, _, HW, C = x.shape
    HWp = _hwp(HW)
    buf = torch.full((N, 1, HWp, C), pad, dtype=torch.float32).to(_TORCH[dtype])
    buf[:, :, :HW, :] = x.to(_TORCH[dtype])
    t = ttnn.from_torch(buf, dtype=dtype, layout=TILE, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if HWp != HW:
        t = ttnn.reshape(t, ttnn.Shape([N, 1, HW, C]), ttnn.Shape([N, 1, HWp, C]))
    out = ttnn.to_memory_config(t, cfg)
    ttnn.deallocate(t)
    return out


def _affine(C, dtype, device, seed):
    if dtype is None:
        return None, None, None, None
    g = torch.Generator().manual_seed(seed)
    gamma = torch.randn(C, generator=g).to(_TORCH[dtype])
    beta = torch.randn(C, generator=g).to(_TORCH[dtype])
    tg = ttnn.from_torch(gamma.reshape(1, 1, 1, C), dtype=dtype, layout=RM, device=device)
    tb = ttnn.from_torch(beta.reshape(1, 1, 1, C), dtype=dtype, layout=RM, device=device)
    return gamma, beta, tg, tb


def _reference(xq, G, gamma, beta):
    """GroupNorm in fp64 of the quantized (N, 1, HW, C) input."""
    out = torch.nn.functional.group_norm(
        xq.double().squeeze(1).permute(0, 2, 1),
        G,
        weight=None if gamma is None else gamma.double(),
        bias=None if beta is None else beta.double(),
        eps=EPS,
    )
    return out.permute(0, 2, 1).unsqueeze(1)


def _run(
    device,
    shape,
    G,
    grid,
    kind,
    *,
    dtype=BF16,
    affine=BF16,
    pad=0.0,
    inplace=False,
    output_layout=None,
    use_welford=False,
    mean=0.0,
):
    N, _, HW, C = shape
    assert HW % 32 != 0, "this suite covers H*W % 32 != 0 only"
    torch.manual_seed(0)
    x = (torch.randn(shape, dtype=torch.float32) + mean).to(_TORCH[dtype])
    gamma, beta, tg, tb = _affine(C, affine, device, seed=1)
    expected = _reference(x, G, gamma, beta)

    cfg = _shard_cfg(shape, grid, kind, dtype, device)
    x_tt = _padded_input(x, pad, dtype, cfg, device)
    plan = group_norm_plan(x_tt, G, weight=tg, bias=tb, epsilon=EPS, inplace=inplace)
    assert not plan["sharded_fallback"], f"the sharded kernels must run this shape: {plan}"
    assert plan["pad_hr"] == HW % 32 and plan["Ht"] == _ceil(HW, 32), plan
    address = x_tt.buffer_address()
    kw = {}
    if output_layout is not None:
        kw["output_layout"] = output_layout
    if use_welford:
        kw["use_welford"] = True
    out = ttnn.group_norm(x_tt, G, weight=tg, bias=tb, epsilon=EPS, inplace=inplace, **kw)
    if output_layout is None:
        check_placement(cfg, address, out, sharded=True, inplace=inplace)
    else:
        # A ttnn.to_layout of the result: sharded, its shard spec is to_layout's choice.
        assert out.memory_config().is_sharded(), out.memory_config()
    check_output(
        out,
        expected,
        shape=list(shape),
        dtype=dtype,
        expected_layout=output_layout or TILE,
        tolerance=TOLERANCES[dtype],
    )
    return out


# ------------------------------------------------------------------------------------------------- native's G4 cells
# Native (N, C, H, W) -> (N, 1, H*W, C); its grid (grid_y = C splits, grid_x = row splits, COL_MAJOR, height-sharded
# when grid_y = 1) is "COL" (grid_x, grid_y) here, or "HS" (grid_x, 1).
# fmt: off
G4_CELLS = [
    pytest.param((1, 1, 200, 128), 32, (1, 1), "HS", dict(affine=BF16), id="G4-1"),
    pytest.param((1, 1, 100, 256), 32, (1, 1), "HS", dict(affine=BF16), id="G4-2"),
    pytest.param((1, 1, 100, 256), 32, (1, 2), "COL", dict(affine=BF16), id="G4-3"),
    pytest.param((1, 1, 100, 256), 32, (1, 2), "COL", dict(affine=BF16, use_welford=True), id="G4-4"),
    pytest.param((1, 1, 100, 256), 32, (1, 2), "COL", dict(affine=BF16, output_layout=RM), id="G4-5"),
    pytest.param((1, 1, 100, 256), 32, (2, 2), "COL", dict(affine=BF16), id="G4-6"),
    pytest.param((1, 1, 100, 256), 32, (2, 2), "COL", dict(affine=BF16, use_welford=True), id="G4-7"),
    pytest.param((1, 1, 100, 256), 32, (2, 2), "COL", dict(affine=BF16, output_layout=RM), id="G4-8"),
    pytest.param((1, 1, 100, 256), 32, (1, 2), "COL", dict(affine=None, pad=7.0, mean=3.0), id="G4-9"),
    pytest.param((1, 1, 100, 256), 32, (2, 2), "COL", dict(affine=None, pad=7.0, mean=3.0), id="G4-10"),
    pytest.param((1, 1, 100, 256), 32, (4, 2), "COL", dict(affine=None, pad=7.0, mean=3.0), id="G4-11"),
    pytest.param((1, 1, 100, 256), 32, (2, 4), "COL", dict(affine=None, pad=7.0, mean=3.0), id="G4-12"),
    pytest.param((1, 1, 100, 1024), 32, (1, 8), "COL", dict(affine=None, pad=7.0, mean=3.0), id="G4-13"),
    pytest.param((1, 1, 100, 1024), 32, (2, 8), "COL", dict(affine=None, pad=7.0, mean=3.0), id="G4-14"),
    pytest.param((1, 1, 100, 1024), 32, (4, 8), "COL", dict(affine=None, pad=7.0, mean=3.0), id="G4-15"),
    pytest.param((1, 1, 100, 1024), 16, (1, 8), "COL", dict(affine=None, pad=7.0, mean=3.0), id="G4-16"),
    pytest.param((1, 1, 100, 1024), 16, (2, 8), "COL", dict(affine=None, pad=7.0, mean=3.0), id="G4-17"),
    pytest.param((1, 1, 100, 1024), 16, (4, 8), "COL", dict(affine=None, pad=7.0, mean=3.0), id="G4-18"),
    pytest.param((1, 1, 100, 1024), 64, (1, 8), "COL", dict(affine=None, pad=7.0, mean=3.0), id="G4-19"),
    pytest.param((1, 1, 100, 1024), 64, (2, 8), "COL", dict(affine=None, pad=7.0, mean=3.0), id="G4-20"),
    pytest.param((1, 1, 100, 1024), 64, (4, 8), "COL", dict(affine=None, pad=7.0, mean=3.0), id="G4-21"),
    # One image over 7 cores of 32 rows: only the last core holds the image's pad rows.
    pytest.param((1, 1, 200, 128), 32, (7, 1), "HS", dict(affine=BF16), id="G4-22"),
]
# fmt: on


@pytest.mark.parametrize("shape, G, grid, kind, kw", G4_CELLS)
def test_g4_cells(device, shape, G, grid, kind, kw):
    _run(device, shape, G, grid, kind, **kw)


# --------------------------------------------------------------------------------------------------------- HR edges
# HR = HW % 32: 1 (one valid row), 8 / 13 (the partial row group, top half), 16 (the bottom half whole), 17 (the
# partial row group, bottom half), 31; HW < 32 (a single, partial tile row).
HR_HWS = [1, 8, 13, 33, 45, 48, 49, 63, 100, 200]


@pytest.mark.parametrize("dtype", [BF16, F32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("HW", HR_HWS, ids=[f"hw{h}_hr{h % 32}" for h in HR_HWS])
def test_hr_edges(device, HW, dtype):
    _run(device, (1, 1, HW, 64), 8, (1, 1), "HS", dtype=dtype, affine=dtype, pad=7.0)


# --------------------------------------------------------------------------------------------------------- geometry
# fmt: off
GEOMETRY = [
    # Two images on one core: two segments, each ending its image.
    pytest.param((2, 1, 100, 64), 8, (1, 1), "HS", id="hs_2x100x64_two_ends_one_core"),
    # 192 padded rows on 2 cores of 96: image 1 straddles the boundary; core 1 ends images 1 and 2.
    pytest.param((3, 1, 45, 64), 4, (2, 1), "HS", id="hs_3x45x64_2x1_straddle"),
    # N = 2, 96 padded rows each on 3 cores of 64: core 1 ends image 0 and starts image 1.
    pytest.param((2, 1, 72, 64), 8, (3, 1), "HS", id="hs_2x72x64_3x1_straddle"),
    # One image per 2-core band, a wrapping HS grid.
    pytest.param((2, 1, 100, 64), 8, (2, 2), "HS", id="hs_2x100x64_2x2_bands"),
    # BLOCK_SHARDED ROW_MAJOR (grid_x splits C) and COL_MAJOR with N = 2.
    pytest.param((1, 1, 100, 256), 32, (2, 2), "BS", id="bs_100x256_2x2"),
    pytest.param((2, 1, 100, 256), 32, (2, 4), "COL", id="col_2x100x256_2x4"),
    # The FS sharded cells: ragged HS rows (1024 padded rows on 8 cores) and ragged COL rows (224-row shards on 5).
    pytest.param((1, 1, 1000, 64), 8, (4, 2), "HS", id="hs_1000x64_4x2"),
    pytest.param((1, 1, 1000, 256), 16, (5, 4), "COL", id="col_1000x256_5x4_ragged"),
]
# fmt: on


@pytest.mark.parametrize("dtype", [BF16, F32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("shape, G, grid, kind", GEOMETRY)
def test_geometry(device, shape, G, grid, kind, dtype):
    _run(device, shape, G, grid, kind, dtype=dtype, affine=BF16, pad=7.0)


@pytest.mark.parametrize("dtype", [BF16, F32], ids=["bf16", "fp32"])
@pytest.mark.parametrize(
    "shape, G, grid, kind",
    [
        pytest.param((1, 1, 100, 256), 32, (1, 1), "HS", id="hs_100x256"),
        pytest.param((3, 1, 45, 64), 4, (2, 1), "HS", id="hs_3x45x64_2x1_straddle"),
        pytest.param((1, 1, 100, 256), 32, (2, 2), "COL", id="col_100x256_2x2"),
    ],
)
def test_inplace(device, shape, G, grid, kind, dtype):
    _run(device, shape, G, grid, kind, dtype=dtype, affine=dtype, pad=7.0, inplace=True)


@pytest.mark.parametrize("affine", [BF16, F32], ids=["gb_bf16", "gb_fp32"])
@pytest.mark.parametrize("dtype", [BF16, F32], ids=["bf16", "fp32"])
def test_affine_dtypes(device, dtype, affine):
    _run(device, (1, 1, 200, 128), 32, (2, 2), "COL", dtype=dtype, affine=affine, pad=7.0)


@pytest.mark.parametrize("dtype", [BF16, F32], ids=["bf16", "fp32"])
@pytest.mark.parametrize(
    "shape, grid, kind",
    [
        pytest.param((1, 1, 200, 128), (1, 1), "HS", id="hs_200x128"),
        pytest.param((3, 1, 45, 64), (2, 1), "HS", id="hs_3x45x64_2x1_straddle"),
    ],
)
def test_large_mean(device, shape, grid, kind, dtype):
    """mean 100, std 1: the pilot shift must stay exact with pad rows in the walk."""
    _run(device, shape, 4, grid, kind, dtype=dtype, affine=None, pad=7.0, mean=100.0)


# -------------------------------------------------------------------------------------------------- pad invariance
PAD_VALUES = [0.0, 7.0, 1e30, float("nan")]


@pytest.mark.parametrize("dtype", [BF16, F32], ids=["bf16", "fp32"])
@pytest.mark.parametrize(
    "shape, G, grid, kind",
    [
        pytest.param((1, 1, 100, 256), 32, (1, 1), "HS", id="hs_100x256"),
        pytest.param((1, 1, 45, 64), 8, (1, 1), "HS", id="hs_45x64_hr13"),
        pytest.param((1, 1, 100, 256), 32, (2, 2), "COL", id="col_100x256_2x2"),
        pytest.param((2, 1, 72, 64), 8, (3, 1), "HS", id="hs_2x72x64_3x1_straddle"),
    ],
)
def test_pad_invariance(device, shape, G, grid, kind, dtype):
    """The same logical input with pad rows 0, 7.0, 1e30 and NaN: the logical output must be bit-identical (the pad
    rows' own output is unspecified and not compared)."""
    N, _, HW, C = shape
    torch.manual_seed(0)
    x = (3 * torch.randn(shape, dtype=torch.float32) + 5).to(_TORCH[dtype])
    cfg = _shard_cfg(shape, grid, kind, dtype, device)
    outs = []
    for pad in PAD_VALUES:
        x_tt = _padded_input(x, pad, dtype, cfg, device)
        if pad != 0.0:
            # The shard must hold the pad value in its pad rows, or this test proves nothing.
            padded = ttnn.from_device(x_tt).to_torch_with_padded_shape()
            pad_rows = padded.reshape(N, 1, _hwp(HW), C)[:, :, HW:, :].float()
            assert torch.isnan(pad_rows).all() if math.isnan(pad) else (pad_rows != 0).all(), "pad rows were reset"
        out = ttnn.group_norm(x_tt, G, epsilon=EPS, inplace=False)
        outs.append(ttnn.to_torch(out))
        ttnn.deallocate(out)
        ttnn.deallocate(x_tt)
    for pad, got in zip(PAD_VALUES[1:], outs[1:]):
        assert bool(torch.isfinite(got.float()).all()), f"pad {pad}: non-finite logical output"
        assert torch.equal(
            got, outs[0]
        ), f"pad {pad}: output differs from pad 0 (max |d| {(got - outs[0]).abs().max()})"
    check_output(
        ttnn.from_torch(outs[0], dtype=dtype, layout=TILE),
        _reference(x, G, None, None),
        shape=list(shape),
        dtype=dtype,
        expected_layout=TILE,
        tolerance=TOLERANCES[dtype],
    )


# --------------------------------------------------------------------------------------------------- program cache
def test_program_cache_keeps_hw_apart(device):
    """(1, 1, 100, 64) and (1, 1, 128, 64) share their shard geometry (128 padded rows): HW is in the program key,
    so they are two programs, and each repeats as a hit."""
    tensors = []
    for HW in (100, 128):
        shape = (1, 1, HW, 64)
        torch.manual_seed(HW)
        x = (3 * torch.randn(shape, dtype=torch.float32) + 5).to(torch.bfloat16)
        cfg = _shard_cfg(shape, (1, 1), "HS", BF16, device)
        tensors.append((x, _padded_input(x, 7.0, BF16, cfg, device)))
    device.clear_program_cache()
    counts = []
    for _ in range(2):
        for x, x_tt in tensors:
            out = ttnn.group_norm(x_tt, 8, epsilon=EPS, inplace=False)
            counts.append(device.num_program_cache_entries())
            check_output(
                out,
                _reference(x, 8, None, None),
                shape=list(x.shape),
                dtype=BF16,
                expected_layout=TILE,
                tolerance=TOLERANCES[BF16],
            )
            ttnn.deallocate(out)
    assert counts == [1, 2, 2, 2], counts
