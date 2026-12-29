# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for the ttnn.group_norm tests on (N, 1, HW, C) channels-last inputs.

Provides:
- torch_group_norm: the torch reference (fp32 by default), returned in the input dtype.
- shard_config / block_shard_memory_config / shard_memory_config: legal L1 sharded MemoryConfigs.
- placement_of / shard_kind_of / in_buffer_of: decode an `inputs` tuple.
- create_ttnn_input_tensor: torch -> ttnn on device (DRAM by default).
- TOLERANCES and check_output: (PCC >=, relative RMS <=) gates plus the shape / dtype / layout contract.
- group_norm_plan: the planner ttnn.group_norm runs, without a launch.
- run_group_norm: build random tensors for an `inputs` tuple, run ttnn.group_norm, check placement and values.

An `inputs` tuple is `(shape, num_groups)` (DRAM interleaved), `(shape, num_groups, "L1")` (L1 interleaved),
`(shape, num_groups, (grid_x, grid_y))` (L1 BLOCK_SHARDED, ROW_MAJOR orientation) or
`(shape, num_groups, (grid_x, grid_y), kind)` with kind "BS" (BLOCK_SHARDED ROW_MAJOR), "COL" (BLOCK_SHARDED
COL_MAJOR: grid_x splits the rows, grid_y splits C) or "HS" (HEIGHT_SHARDED).

Output contract checked by run_group_norm:
- interleaved input (DRAM or L1) -> TILE, interleaved; DRAM by default, L1 for out_mem="L1_INTERLEAVED".
- sharded input (BLOCK / HEIGHT) -> the input's layout and memory layout, with the input's shard spec.
- inplace=True -> the output lives at the input's buffer address.
The output dtype always equals the input dtype.
"""

from __future__ import annotations

import math

import torch
import ttnn

group_norm_plan = ttnn._ttnn.operations.normalization._internal.group_norm_plan

# The epsilon the tests run with (ttnn.group_norm defaults to 1e-12).
EPS = 1e-5


# --- Reference -------------------------------------------------------------


def torch_group_norm(input_tensor, num_groups, *, gamma=None, beta=None, eps, compute_dtype=torch.float32):
    """GroupNorm of an (N, 1, HW, C) tensor computed in `compute_dtype`, returned in the input dtype."""
    original_dtype = input_tensor.dtype
    x = input_tensor.to(compute_dtype)
    N, _, HW, C = x.shape
    x_nchw = x.squeeze(1).permute(0, 2, 1)
    weight = gamma.to(compute_dtype).reshape(C) if gamma is not None else None
    bias = beta.to(compute_dtype).reshape(C) if beta is not None else None
    result = torch.nn.functional.group_norm(x_nchw, num_groups, weight=weight, bias=bias, eps=eps)
    return result.permute(0, 2, 1).unsqueeze(1).to(original_dtype)


_TORCH_DTYPE = {
    ttnn.float32: torch.float32,
    ttnn.bfloat16: torch.bfloat16,
    ttnn.bfloat8_b: torch.bfloat16,  # no torch bfloat8_b: the reference input is bf16
}


# --- Sharded memory configs --------------------------------------------------

_TILE = 32

# Row-major element size per dtype (drives the RM shard page alignment check).
_DTYPE_BYTES = {
    ttnn.float32: 4,
    ttnn.bfloat16: 2,
    ttnn.bfloat8_b: 1,
    ttnn.uint32: 4,
    ttnn.int32: 4,
    ttnn.uint16: 2,
    ttnn.uint8: 1,
}


def _ceil(n, m):
    return -(-n // m)


def _to_core_range_set(grid):
    """A CoreRangeSet (rectangle from (0, 0)) for a CoreRangeSet / CoreGrid / CoreCoord / (x, y)."""
    if isinstance(grid, ttnn.CoreRangeSet):
        return grid
    if isinstance(grid, (ttnn.CoreGrid, ttnn.CoreCoord)):
        x, y = grid.x, grid.y
    elif isinstance(grid, (tuple, list)) and len(grid) == 2:
        x, y = int(grid[0]), int(grid[1])
    else:
        raise TypeError(f"unsupported grid type: {type(grid)!r}")
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x - 1, y - 1))})


def assert_legal_shard(memory_config, *, layout, dtype, device=None):
    """Refuse a sharded config that from_torch accepts but a real data-movement op rejects: a shard grid larger than
    the device's compute grid (checked when `device` is given), a TILE shard that is not 32x32-aligned, or an RM shard
    page that is not L1-aligned."""
    ss = memory_config.shard_spec
    if ss is None:
        return
    sh, sw = int(ss.shape[0]), int(ss.shape[1])
    if device is not None:
        g = device.compute_with_storage_grid_size()
        gs = ss.grid.bounding_box().grid_size()
        assert gs.x <= g.x and gs.y <= g.y, f"shard grid {gs.x}x{gs.y} exceeds live compute grid {g.x}x{g.y}"
    if layout == ttnn.TILE_LAYOUT:
        assert sh % _TILE == 0 and sw % _TILE == 0, f"TILE shard {sh}x{sw} must be a multiple of {_TILE}x{_TILE}"
    else:
        al, nb = int(ttnn._ttnn.device.get_l1_alignment()), _DTYPE_BYTES[dtype]
        assert (sw * nb) % al == 0, f"RM shard page {sw * nb}B (width {sw} x {nb}B) is not {al}B L1-aligned"


def shard_config(
    shard_shape,
    grid,
    tensor_memory_layout,
    *,
    layout,
    dtype,
    orientation=ttnn.ShardOrientation.ROW_MAJOR,
    buffer_type=ttnn.BufferType.L1,
    device=None,
):
    """A sharded MemoryConfig from an explicit shard shape and grid, asserted legal."""
    spec = ttnn.ShardSpec(_to_core_range_set(grid), [int(shard_shape[0]), int(shard_shape[1])], orientation)
    cfg = ttnn.MemoryConfig(tensor_memory_layout, buffer_type, spec)
    assert_legal_shard(cfg, layout=layout, dtype=dtype, device=device)
    return cfg


def block_shard_geometry(shape, grid, layout):
    """(shard_h, shard_w) for a (grid_x, grid_y) block shard of `shape`: grid_x cores split C, grid_y cores split the
    N * HW rows; each edge is the ceil-split rounded up to the layout granule (TILE 32x32, ROW_MAJOR 1 row x 8)."""
    N, _, HW, C = shape
    gx, gy = grid
    hg, wg = (32, 32) if layout == ttnn.TILE_LAYOUT else (1, 8)
    return _ceil(_ceil(N * HW, gy), hg) * hg, _ceil(_ceil(C, gx), wg) * wg


def height_shard_geometry(shape, grid, layout):
    """(shard_h, C) for a HEIGHT_SHARDED entry: the N * HW rows ceil-split over grid_x * grid_y cores, rounded up to
    the layout granule."""
    N, _, HW, C = shape
    gx, gy = grid
    hg = 32 if layout == ttnn.TILE_LAYOUT else 1
    return _ceil(_ceil(N * HW, gx * gy), hg) * hg, C


def block_shard_memory_config(shape, grid, *, layout, dtype, device=None):
    """L1 BLOCK_SHARDED MemoryConfig, ROW_MAJOR orientation."""
    return shard_config(
        block_shard_geometry(shape, grid, layout),
        grid,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        layout=layout,
        dtype=dtype,
        device=device,
    )


def placement_of(inputs):
    """None (interleaved, DRAM or L1) or the shard grid (grid_x, grid_y)."""
    p = inputs[2] if len(inputs) > 2 else None
    return p if isinstance(p, tuple) else None


def shard_kind_of(inputs):
    """None (interleaved), "BS", "COL" or "HS"."""
    if placement_of(inputs) is None:
        return None
    return inputs[3] if len(inputs) > 3 else "BS"


def in_buffer_of(inputs):
    """ "L1" for an L1-interleaved or sharded entry, else "DRAM"."""
    return "L1" if len(inputs) > 2 and inputs[2] is not None else "DRAM"


def shard_memory_config(inputs, *, layout, dtype, device=None):
    """L1 sharded MemoryConfig for a sharded `inputs` entry (any shard kind)."""
    shape, grid, kind = inputs[0], placement_of(inputs), shard_kind_of(inputs)
    if kind == "HS":
        return shard_config(
            height_shard_geometry(shape, grid, layout),
            grid,
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            layout=layout,
            dtype=dtype,
            device=device,
        )
    if kind == "COL":
        sh, sw = block_shard_geometry(shape, (grid[1], grid[0]), layout)
        return shard_config(
            (sh, sw),
            grid,
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            layout=layout,
            dtype=dtype,
            device=device,
            orientation=ttnn.ShardOrientation.COL_MAJOR,
        )
    return block_shard_memory_config(shape, grid, layout=layout, dtype=dtype, device=device)


def create_ttnn_input_tensor(tensor, device, *, dtype, layout, memory_config=None):
    """torch -> ttnn on device, DRAM interleaved unless `memory_config` is given."""
    return ttnn.from_torch(
        tensor, dtype=dtype, layout=layout, device=device, memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG
    )


# --- Tolerances and output check ---------------------------------------------

# (PCC >=, relative RMS <=) per input dtype, about 2x the worst cell of this suite on Blackhole (relative RMS:
# float32 0.0019, bfloat16 0.0039, bfloat8_b 0.0133). The PCC half rarely binds before the RMS half; it stays at the
# usual TTNN normalization bar.
TOLERANCES = {
    ttnn.float32: (0.9999, 0.004),
    ttnn.bfloat16: (0.9999, 0.008),
    ttnn.bfloat8_b: (0.9995, 0.03),
}

# Sharded bf16 cells measure no worse than interleaved ones (worst 0.0028).
BF16_SHARDED_TOLERANCE = TOLERANCES[ttnn.bfloat16]

# bfloat8_b gamma / beta against a reference with unquantized affine: the affine quantization dominates (relative RMS
# worst 0.0082, max-abs bound below worst 0.0089, for float32 and bfloat16 inputs).
BF8B_AFFINE_TOLERANCE = (0.9995, 0.02, 0.02)

# Max |actual - expected| <= bound * max(1, max |expected|), per output dtype: about 2x the worst cell (float32 0.0033,
# bfloat16 0.0076 = one output ulp at the largest value, bfloat8_b 0.0146). Catches a localized error (one wrong tile
# or group) that the whole-tensor RMS averages away.
MAX_ABS_REL = {
    ttnn.float32: 0.008,
    ttnn.bfloat16: 0.016,
    ttnn.bfloat8_b: 0.03,
}

# Bar for large shapes and offset-heavy inputs.
LARGE_SHAPE_TOLERANCE = (0.999, 0.01)


def compute_metrics(actual, expected):
    """pcc, relative RMS (RMS error / std(expected); absolute when the reference is constant), max abs error and the
    inf / nan flags of `actual`. A constant pair (NaN correlation) counts as pcc 1.0."""
    actual = actual.to(torch.float32)
    expected = expected.to(torch.float32)
    if bool(torch.isfinite(actual).all()):
        has_inf = has_nan = False
    else:
        has_inf = bool(torch.isinf(actual).any())
        has_nan = bool(torch.isnan(actual).any())

    a = actual.flatten()
    e = expected.flatten()
    n = a.numel()
    a_c = a - (a.sum(dtype=torch.float64) / n).to(a.dtype)
    e_c = e - (e.sum(dtype=torch.float64) / n).to(e.dtype)
    cov = (a_c * e_c).sum(dtype=torch.float64)
    denom = torch.sqrt(a_c.pow(2).sum(dtype=torch.float64) * e_c.pow(2).sum(dtype=torch.float64))
    pcc = (cov / denom).item()
    if math.isnan(pcc):
        pcc = 1.0

    diff = actual - expected
    abs_rms = math.sqrt((diff.pow(2).sum(dtype=torch.float64) / n).item())
    scale = expected.std().item()
    rms = abs_rms / scale if scale > 1e-12 else abs_rms
    return dict(pcc=pcc, rms=rms, max_abs=diff.abs().max().item(), has_inf=has_inf, has_nan=has_nan)


def check_output(ttnn_output, expected, *, shape, dtype, expected_layout, tolerance):
    """Check the output's shape, dtype and layout, then PCC >= tolerance[0], relative RMS <= tolerance[1], max abs
    error <= max-abs bound * max(1, max |expected|) and no inf / nan against the torch `expected`. The max-abs bound is
    tolerance[2] when given, else MAX_ABS_REL[dtype]. Returns the measured metrics."""
    pcc_min, rms_max = tolerance[:2]
    max_abs_rel = tolerance[2] if len(tolerance) > 2 else MAX_ABS_REL.get(dtype)
    assert list(ttnn_output.shape) == list(shape), f"shape {list(ttnn_output.shape)} != expected {list(shape)}"
    assert ttnn_output.dtype == dtype, f"dtype {ttnn_output.dtype} != expected {dtype}"
    assert ttnn_output.layout == expected_layout, f"layout {ttnn_output.layout} != expected {expected_layout}"

    m = compute_metrics(ttnn.to_torch(ttnn_output), expected)
    misses = []
    if m["pcc"] < pcc_min:
        misses.append(f"pcc={m['pcc']:.6g} < target {pcc_min:.6g}")
    if m["rms"] > rms_max:
        misses.append(f"rms={m['rms']:.6g} > target {rms_max:.6g}")
    if max_abs_rel is not None:
        max_abs_max = max_abs_rel * max(1.0, expected.abs().max().item())
        if m["max_abs"] > max_abs_max:
            misses.append(f"max_abs={m['max_abs']:.6g} > target {max_abs_max:.6g}")
    if m["has_inf"]:
        misses.append("Inf in output")
    if m["has_nan"]:
        misses.append("NaN in output")
    assert not misses, f"pcc={m['pcc']:.6f} rms={m['rms']:.6f} max_abs={m['max_abs']:.6g}: " + "; ".join(misses)
    return m


def check_placement(input_cfg, input_address, ttnn_output, *, sharded, inplace, out_buffer=ttnn.BufferType.DRAM):
    """The memory-config half of the output contract."""
    out_cfg = ttnn_output.memory_config()
    if sharded:
        assert (
            out_cfg.memory_layout == input_cfg.memory_layout
        ), f"sharded input must keep its memory layout {input_cfg.memory_layout}, got {out_cfg.memory_layout}"
        assert out_cfg.buffer_type == ttnn.BufferType.L1, f"sharded output must be in L1, got {out_cfg.buffer_type}"
        in_ss, out_ss = input_cfg.shard_spec, out_cfg.shard_spec
        assert (
            list(in_ss.shape) == list(out_ss.shape)
            and in_ss.grid == out_ss.grid
            and in_ss.orientation == out_ss.orientation
        ), f"output shard spec {out_ss} differs from input shard spec {in_ss}"
    else:
        assert (
            out_cfg.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        ), f"interleaved input must give an INTERLEAVED output, got {out_cfg.memory_layout}"
        assert (
            out_cfg.buffer_type == out_buffer
        ), f"interleaved output must be in {out_buffer}, got {out_cfg.buffer_type}"
    if inplace:
        assert ttnn_output.buffer_address() == input_address, (
            f"inplace=True: output buffer {ttnn_output.buffer_address():#x} is not "
            f"the input buffer {input_address:#x}"
        )


# --- run_group_norm ----------------------------------------------------------


def run_group_norm(
    inputs,
    *,
    dtype,
    layout,
    affine,
    affine_dtype,
    affine_layout,
    device,
    inplace=False,
    out_mem="default",
    eps=EPS,
):
    """Build random tensors for an `inputs` tuple, run ttnn.group_norm, and check placement and values.

    affine is "gamma_beta", "gamma_only" or "no_affine". out_mem="L1_INTERLEAVED" passes
    memory_config=ttnn.L1_MEMORY_CONFIG; "default" passes none."""
    shape, num_groups = inputs[0], inputs[1]
    sharded = placement_of(inputs) is not None
    C = shape[-1]
    bf8b_affine_only = affine != "no_affine" and affine_dtype == ttnn.bfloat8_b and dtype != ttnn.bfloat8_b
    tolerance = BF8B_AFFINE_TOLERANCE if bf8b_affine_only else TOLERANCES[dtype]
    torch_dtype = _TORCH_DTYPE[dtype]
    torch_affine_dtype = None if affine == "no_affine" else _TORCH_DTYPE[affine_dtype]

    torch_input = torch.randn(shape, dtype=torch.float32).to(torch_dtype)
    torch_gamma = torch_beta = None
    if affine in ("gamma_beta", "gamma_only"):
        torch_gamma = torch.randn(1, 1, 1, C, dtype=torch.float32).to(torch_affine_dtype)
    if affine == "gamma_beta":
        torch_beta = torch.randn(1, 1, 1, C, dtype=torch.float32).to(torch_affine_dtype)

    expected = torch_group_norm(torch_input, num_groups, gamma=torch_gamma, beta=torch_beta, eps=eps)

    if sharded:
        input_cfg = shard_memory_config(inputs, layout=layout, dtype=dtype, device=device)
    elif in_buffer_of(inputs) == "L1":
        input_cfg = ttnn.L1_MEMORY_CONFIG
    else:
        input_cfg = ttnn.DRAM_MEMORY_CONFIG
    ttnn_gamma = (
        create_ttnn_input_tensor(torch_gamma, device, dtype=affine_dtype, layout=affine_layout)
        if torch_gamma is not None
        else None
    )
    ttnn_beta = (
        create_ttnn_input_tensor(torch_beta, device, dtype=affine_dtype, layout=affine_layout)
        if torch_beta is not None
        else None
    )
    ttnn_input = create_ttnn_input_tensor(torch_input, device, dtype=dtype, layout=layout, memory_config=input_cfg)
    input_address = ttnn_input.buffer_address()
    out_kw = {"memory_config": ttnn.L1_MEMORY_CONFIG} if out_mem == "L1_INTERLEAVED" else {}
    ttnn_output = ttnn.group_norm(
        ttnn_input, num_groups, weight=ttnn_gamma, bias=ttnn_beta, epsilon=eps, inplace=inplace, **out_kw
    )

    # memory_config=None keeps the input's buffer, as the native op did.
    out_buffer = (
        ttnn.BufferType.L1 if out_mem == "L1_INTERLEAVED" or in_buffer_of(inputs) == "L1" else ttnn.BufferType.DRAM
    )
    check_placement(input_cfg, input_address, ttnn_output, sharded=sharded, inplace=inplace, out_buffer=out_buffer)
    check_output(
        ttnn_output,
        expected,
        shape=shape,
        dtype=dtype,
        expected_layout=layout,
        tolerance=tolerance,
    )
