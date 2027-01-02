# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Calls the previous (native) group_norm accepted that only need host-side handling.

  * in place on a sharded input, memory_config is ignored: the output is the input (inplace=False keeps the
    ValueError, see test_group_norm_out_mem.py::test_sharded_memory_config_errors).
  * out of place on a sharded input, a memory_config that places every shard on the same core (the other orientation
    on a one-row height-sharded grid): the output has that config. Any other placement stays a ValueError: native ran
    a different grid but returned wrong values, and refused block sharding in the other orientation.
  * a sharded memory_config on an interleaved input: the result is computed interleaved and moved there.
  * epsilon <= 0.
  * zero-volume input: cloned to memory_config whatever inplace says, after the rank and num_groups checks native ran
    first.
  * bias without weight, plain or in native's packed layout, interleaved and sharded.
  * Float32 weight / bias on a sharded bf16 input (height and block, ROW_MAJOR and TILE), packed or plain.
  * ROW_MAJOR sharded C % 32 != 0 whose shard sticks are L1-aligned (C = 40: 80 B).
  * sharded inputs the sharded kernels cannot run, through the interleaved op on a DRAM copy: ROW_MAJOR shard sticks
    padded to the L1 alignment (C = 4: 8 B sticks; a 12-channel block-shard column), ROW_MAJOR shards smaller than
    one tile, and more than 32 groups in one shard.
  * a requested L1 interleaved output with no plan that fits beside it (Wormhole fp32 1x1x16384x1152 G=32): computed
    to DRAM and moved to L1.
"""

import pytest
import torch
import ttnn

from tt_py_test_utils_common.utility_functions import is_slow_dispatch

from tests.ttnn.unit_tests.operations.fused.group_norm.group_norm_test_utils import (
    BF16_SHARDED_TOLERANCE,
    EPS,
    TOLERANCES,
    block_shard_memory_config,
    check_output,
    compute_metrics,
    create_ttnn_input_tensor,
    group_norm_plan,
    shard_config,
    torch_group_norm,
)

pytestmark = pytest.mark.use_module_device

BF16, F32 = ttnn.bfloat16, ttnn.float32
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
HEIGHT = ttnn.TensorMemoryLayout.HEIGHT_SHARDED


def _rm_weight(t, device):
    return ttnn.from_torch(t.to(torch.bfloat16), dtype=BF16, layout=RM, device=device, memory_config=DRAM)


# --- in place ignores memory_config -------------------------------------------------------------------------------


def _height_rm_input(device):
    shape = (1, 1, 256, 64)
    return shape, 8, shard_config((32, 64), (8, 1), HEIGHT, layout=RM, dtype=BF16, device=device), RM


def _block_tile_input(device):
    shape = (1, 1, 256, 640)
    return shape, 32, block_shard_memory_config(shape, (4, 4), layout=TILE, dtype=BF16, device=device), TILE


@pytest.mark.parametrize("make_input", [_height_rm_input, _block_tile_input], ids=["height_rm", "block_tile"])
@pytest.mark.parametrize("inplace", [{}, {"inplace": True}], ids=["inplace_default", "inplace_true"])
@pytest.mark.parametrize("memory_config", [DRAM, L1], ids=["dram", "l1"])
def test_in_place_ignores_memory_config(device, make_input, inplace, memory_config):
    torch.manual_seed(0)
    shape, G, mem, layout = make_input(device)
    x = (3 * torch.randn(shape) + 5).to(torch.bfloat16)
    tt_x = create_ttnn_input_tensor(x, device, dtype=BF16, layout=layout, memory_config=mem)
    address = tt_x.buffer_address()

    out = ttnn.group_norm(tt_x, G, epsilon=EPS, memory_config=memory_config, **inplace)

    assert out.buffer_address() == address
    assert out.memory_config() == mem
    check_output(
        out,
        torch_group_norm(x, G, eps=EPS),
        shape=list(shape),
        dtype=BF16,
        expected_layout=layout,
        tolerance=BF16_SHARDED_TOLERANCE,
    )


# --- sharded input, out of place, a memory_config placed as the input -------------------------------------------

OTHER_PLACEMENT_SHAPE, OTHER_PLACEMENT_G = (1, 1, 1024, 256), 32
ROW, COL = ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR
BLOCK = ttnn.TensorMemoryLayout.BLOCK_SHARDED


def _hs_one_row(layout, orientation, device):
    return shard_config((128, 256), (8, 1), HEIGHT, layout=layout, dtype=BF16, orientation=orientation, device=device)


@pytest.mark.parametrize("layout", [TILE, RM], ids=["tile", "rm"])
@pytest.mark.parametrize("inplace", [False, None], ids=["inplace_false", "inplace_none"])
def test_sharded_input_other_orientation_one_row_output(device, layout, inplace):
    """HEIGHT_SHARDED over one row of 8 cores: COL_MAJOR orders those cores as ROW_MAJOR does, so the output is
    allocated with the requested config and holds the values the input's own config gives."""
    torch.manual_seed(0)
    shape, G = OTHER_PLACEMENT_SHAPE, OTHER_PLACEMENT_G
    x = (3 * torch.randn(shape) + 5).to(torch.bfloat16)
    in_mem = _hs_one_row(layout, ROW, device)
    out_mem = _hs_one_row(layout, COL, device)
    tt_x = create_ttnn_input_tensor(x, device, dtype=BF16, layout=layout, memory_config=in_mem)
    # The input's own config first, freed before the call under test so both plan against the same free L1.
    own = ttnn.group_norm(tt_x, G, epsilon=EPS, inplace=False)
    assert own.memory_config() == in_mem
    own_values = ttnn.to_torch(own)
    own.deallocate()

    out = ttnn.group_norm(tt_x, G, epsilon=EPS, inplace=inplace, memory_config=out_mem)

    assert out.buffer_address() != tt_x.buffer_address()
    assert out.memory_config() == out_mem
    check_output(
        out,
        torch_group_norm(x, G, eps=EPS),
        shape=list(shape),
        dtype=BF16,
        expected_layout=layout,
        tolerance=BF16_SHARDED_TOLERANCE,
    )
    assert torch.equal(ttnn.to_torch(out), own_values)


def _hs_other_grid(device):
    return shard_config((256, 256), (4, 1), HEIGHT, layout=TILE, dtype=BF16, device=device)


def _hs_shifted_row(device):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(7, 1))})
    return shard_config((128, 256), grid, HEIGHT, layout=TILE, dtype=BF16, device=device)


def _hs_two_rows(orientation, device):
    return shard_config((128, 256), (4, 2), HEIGHT, layout=TILE, dtype=BF16, orientation=orientation, device=device)


def _bs_square(orientation, device):
    return shard_config((256, 64), (4, 4), BLOCK, layout=TILE, dtype=BF16, orientation=orientation, device=device)


@pytest.mark.parametrize(
    "make_in, make_out",
    [
        (lambda d: _hs_one_row(TILE, ROW, d), _hs_other_grid),
        (lambda d: _hs_one_row(TILE, ROW, d), _hs_shifted_row),
        (lambda d: _hs_two_rows(ROW, d), lambda d: _hs_two_rows(COL, d)),
        (lambda d: _bs_square(ROW, d), lambda d: _bs_square(COL, d)),
    ],
    ids=["hs_fewer_cores", "hs_other_cores", "hs_two_rows_other_orientation", "bs_other_orientation"],
)
def test_sharded_input_other_placement_refused(device, expect_error, make_in, make_out):
    """A requested config that moves any shard to another core stays a ValueError: native ran a different grid with
    wrong values and refused block sharding in the other orientation."""
    shape, G = OTHER_PLACEMENT_SHAPE, OTHER_PLACEMENT_G
    tt_x = create_ttnn_input_tensor(
        torch.randn(shape).to(torch.bfloat16), device, dtype=BF16, layout=TILE, memory_config=make_in(device)
    )
    with expect_error(ValueError, r"(?i)inplace=False, memory_config"):
        ttnn.group_norm(tt_x, G, epsilon=EPS, inplace=False, memory_config=make_out(device))


# --- interleaved input, sharded memory_config ---------------------------------------------------------------------


@pytest.mark.parametrize("layout", [TILE, RM], ids=["tile", "rm"])
def test_interleaved_input_sharded_output(device, layout):
    torch.manual_seed(0)
    shape, G = (1, 1, 1024, 64), 8
    x = torch.randn(shape).to(torch.bfloat16)
    tt_x = create_ttnn_input_tensor(x, device, dtype=BF16, layout=layout)
    out_mem = shard_config((128, 64), (8, 1), HEIGHT, layout=layout, dtype=BF16, device=device)

    out = ttnn.group_norm(tt_x, G, epsilon=EPS, inplace=False, memory_config=out_mem)

    assert out.memory_config() == out_mem
    check_output(
        out,
        torch_group_norm(x, G, eps=EPS),
        shape=list(shape),
        dtype=BF16,
        expected_layout=layout,
        tolerance=TOLERANCES[BF16],
    )
    # A pure data move: the same values as the interleaved result.
    interleaved = ttnn.group_norm(tt_x, G, epsilon=EPS, inplace=False)
    assert torch.equal(ttnn.to_torch(out), ttnn.to_torch(interleaved))


def test_interleaved_input_block_sharded_output(device):
    torch.manual_seed(0)
    shape, G = (1, 1, 256, 640), 32
    x = torch.randn(shape).to(torch.bfloat16)
    tt_x = create_ttnn_input_tensor(x, device, dtype=BF16, layout=TILE)
    out_mem = block_shard_memory_config(shape, (4, 4), layout=TILE, dtype=BF16, device=device)

    out = ttnn.group_norm(tt_x, G, epsilon=EPS, memory_config=out_mem)

    assert out.memory_config() == out_mem
    check_output(
        out,
        torch_group_norm(x, G, eps=EPS),
        shape=list(shape),
        dtype=BF16,
        expected_layout=TILE,
        tolerance=TOLERANCES[BF16],
    )


def test_interleaved_input_sharded_output_with_output_tensor_refused(device, expect_error):
    shape = (1, 1, 1024, 64)
    tt_x = create_ttnn_input_tensor(torch.randn(shape), device, dtype=BF16, layout=TILE)
    out_mem = shard_config((128, 64), (8, 1), HEIGHT, layout=TILE, dtype=BF16, device=device)
    preallocated = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), BF16, TILE, device, DRAM)
    with expect_error(ValueError, r"(?i)sharded memory_config .*output_tensor"):
        ttnn.group_norm(tt_x, 8, epsilon=EPS, memory_config=out_mem, output_tensor=preallocated)


# --- epsilon <= 0 -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [BF16, ttnn.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("eps", [0.0, -1e-3], ids=["zero", "negative"])
def test_non_positive_epsilon(device, dtype, eps):
    """Random, non-constant groups: every group variance is ~1, so var + eps > 0 and the result is finite."""
    torch.manual_seed(0)
    shape, G = (1, 1, 64, 128), 4
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    x = torch.randn(shape).to(torch_dtype)
    tt_x = create_ttnn_input_tensor(x, device, dtype=dtype, layout=TILE)

    out = ttnn.group_norm(tt_x, G, epsilon=eps, inplace=False)

    check_output(
        out,
        torch_group_norm(x, G, eps=eps),
        shape=list(shape),
        dtype=dtype,
        expected_layout=TILE,
        tolerance=TOLERANCES[dtype],
    )


def test_zero_epsilon_constant_group(device):
    """eps=0 with one constant group: torch gives NaN there (0 * inf). The device's x * rstd - mean * rstd is 0 when
    rstd is finite and non-finite (NaN or inf) when it is not, so the group is either; the other groups match torch."""
    torch.manual_seed(0)
    shape, G = (1, 1, 64, 128), 4
    x = torch.randn(shape).to(torch.bfloat16)
    x[..., :32] = 1.5
    tt_x = create_ttnn_input_tensor(x, device, dtype=BF16, layout=TILE)

    out = ttnn.to_torch(ttnn.group_norm(tt_x, G, epsilon=0.0, inplace=False)).float()

    constant = out[..., :32]
    # rsqrt(0) is undefined: the device gives +-inf where torch gives NaN, so only a finite non-zero value is wrong.
    assert bool((~torch.isfinite(constant) | (constant == 0)).all()), constant.unique()
    expected = torch_group_norm(x, G, eps=0.0).float()
    m = compute_metrics(out[..., 32:], expected[..., 32:])
    pcc_min, rms_max = TOLERANCES[BF16]
    assert m["pcc"] >= pcc_min and m["rms"] <= rms_max and not (m["has_inf"] or m["has_nan"]), m


# --- packed weight / bias row count -------------------------------------------------------------------------------


@pytest.mark.parametrize("affine", ["weight", "bias"])
@pytest.mark.parametrize("num_rows", [2, 6], ids=["narrower", "wider"])
@pytest.mark.parametrize("placement", ["interleaved", "height_sharded", "block_sharded"])
def test_packed_affine_row_count_mismatch_refused(device, expect_error, placement, num_rows, affine):
    """(1, 1, K, 32) for C = 128 must have K = 4 on every placement here (4x4 block shards are 32 channels wide).
    Native refuses any other K; so does the op."""
    g = device.compute_with_storage_grid_size()
    if g.x < 4 or g.y < 4:
        pytest.skip("needs a 4x4 grid")
    shape, G = (1, 1, 1024, 128), 4
    memory_config = {
        "interleaved": DRAM,
        "height_sharded": shard_config((64, 128), (4, 4), HEIGHT, layout=TILE, dtype=BF16, device=device),
        "block_sharded": block_shard_memory_config(shape, (4, 4), layout=TILE, dtype=BF16, device=device),
    }[placement]
    tt_x = create_ttnn_input_tensor(torch.rand(shape), device, dtype=BF16, layout=TILE, memory_config=memory_config)
    rows = {"weight": 4, "bias": 4, affine: num_rows}
    affines = {name: _rm_weight(torch.rand((1, 1, rows[name], 32)), device) for name in ("weight", "bias")}
    gamma_beta = {"weight": "gamma", "bias": "beta"}[affine]
    with expect_error(ValueError, rf"(?i){affine} \({gamma_beta}\) .*packed .*needs K = 4"):
        ttnn.group_norm(tt_x, G, epsilon=EPS, memory_config=memory_config, inplace=False, **affines)


# --- zero volume --------------------------------------------------------------------------------------------------


def _zero_volume_input(device, shape, layout, dtype=BF16):
    torch_dtype = torch.float32 if dtype == F32 else torch.bfloat16
    try:
        return ttnn.from_torch(torch.zeros(shape, dtype=torch_dtype), dtype=dtype, layout=layout, device=device)
    except Exception as e:  # from_torch's own limits, not the op's
        pytest.skip(f"from_torch cannot place a zero-volume {shape} {layout} tensor: {e}")


@pytest.mark.parametrize("shape", [(1, 1, 0, 64), (0, 1, 32, 64)], ids=["hw0", "n0"])
@pytest.mark.parametrize("layout", [TILE, RM], ids=["tile", "rm"])
@pytest.mark.parametrize("memory_config", [None, L1], ids=["default", "l1"])
def test_zero_volume(device, shape, layout, memory_config):
    tt_x = _zero_volume_input(device, shape, layout)

    out = ttnn.group_norm(tt_x, 8, epsilon=EPS, inplace=False, memory_config=memory_config)

    assert list(out.shape) == list(shape)
    assert out.dtype == BF16
    assert out.memory_config() == (memory_config or tt_x.memory_config())


def test_zero_volume_inplace_true_clones(device):
    """Native cloned before inplace=True reached its interleaved check, so the call ran and returned a copy."""
    tt_x = _zero_volume_input(device, (1, 1, 0, 64), RM)

    out = ttnn.group_norm(tt_x, 8, epsilon=EPS, inplace=True, memory_config=L1)

    assert list(out.shape) == [1, 1, 0, 64]
    assert out.memory_config() == L1


def test_zero_volume_still_checks_num_groups(device, expect_error):
    tt_x = _zero_volume_input(device, (1, 1, 0, 64), TILE)
    with expect_error(ValueError, r"(?i)num_groups"):
        ttnn.group_norm(tt_x, 3, epsilon=EPS, inplace=False)


def test_zero_volume_returns_output_tensor(device):
    tt_x = _zero_volume_input(device, (1, 1, 0, 64), TILE)
    tt_out = _zero_volume_input(device, (1, 1, 0, 64), TILE)

    out = ttnn.group_norm(tt_x, 8, epsilon=EPS, inplace=False, output_tensor=tt_out)

    assert out.buffer_address() == tt_out.buffer_address()


@pytest.mark.parametrize("bad", ["dtype", "host", "inplace"])
def test_zero_volume_checks_output_tensor(device, expect_error, bad):
    """The zero-volume return still holds output_tensor to its dtype, placement and inplace contracts."""
    shape = (1, 1, 0, 64)
    tt_x = _zero_volume_input(device, shape, TILE)
    if bad == "dtype":
        tt_out, message = _zero_volume_input(device, shape, TILE, dtype=F32), "dtype"
    elif bad == "host":
        tt_out, message = ttnn.from_torch(torch.zeros(shape, dtype=torch.bfloat16), dtype=BF16), "device"
    else:
        tt_out, message = _zero_volume_input(device, shape, TILE), "inplace=True"
    with expect_error(RuntimeError, message):
        ttnn.group_norm(tt_x, 8, epsilon=EPS, inplace=bad == "inplace", output_tensor=tt_out)


# --- bias without weight ------------------------------------------------------------------------------------------


def _rm_affine(t, device, dtype=BF16):
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    return ttnn.from_torch(t.to(torch_dtype), dtype=dtype, layout=RM, device=device, memory_config=DRAM)


@pytest.mark.merge_gate
def test_bias_only_dram_packed(device):
    """Native test_group_norm_optional_weight_bias[bias_only]: DRAM TILE, bias packed by
    dram_group_norm_params_from_torch."""
    torch.manual_seed(0)
    N, C, H, W, G = 1, 128, 64, 1, 32
    x = torch.rand((N, 1, H * W, C), dtype=torch.bfloat16)
    b = torch.rand((C,), dtype=torch.bfloat16)
    grid = ttnn.determine_expected_group_norm_dram_grid_size(
        device=device, num_channels=C, num_groups=G, input_nhw=N * H * W
    )
    with pytest.warns(FutureWarning, match="ttnn.dram_group_norm_params_from_torch"):
        beta_t = ttnn.dram_group_norm_params_from_torch(b.float(), C, G, device, core_grid=grid, return_mask=False)
    tt_x = create_ttnn_input_tensor(x, device, dtype=BF16, layout=TILE)

    out = ttnn.group_norm(
        tt_x, num_groups=G, epsilon=EPS, bias=beta_t, memory_config=DRAM, core_grid=grid, inplace=False
    )

    check_output(
        out,
        torch_group_norm(x, G, beta=b, eps=EPS),
        shape=[N, 1, H * W, C],
        dtype=BF16,
        expected_layout=TILE,
        tolerance=TOLERANCES[BF16],
    )


@pytest.mark.merge_gate
def test_bias_only_height_sharded_packed(device):
    """Native test_group_norm_with_height_sharded_optional_weight_bias[bias_only]: RM, HEIGHT_SHARDED on 8x1 cores
    (COL_MAJOR), bias packed by create_group_norm_weight_bias_rm, the default (in place) call."""
    torch.manual_seed(0)
    N, C, H, W, G = 1, 320, 32, 32, 16
    x = torch.rand((N, 1, H * W, C), dtype=torch.bfloat16)
    b = torch.rand((C,), dtype=torch.bfloat16)
    beta_t = _rm_affine(ttnn.create_group_norm_weight_bias_rm(b, C, 1), device)
    mem = shard_config(
        (N * H * W // 8, C),
        (8, 1),
        HEIGHT,
        layout=RM,
        dtype=BF16,
        orientation=ttnn.ShardOrientation.COL_MAJOR,
        device=device,
    )
    tt_x = create_ttnn_input_tensor(x, device, dtype=BF16, layout=RM, memory_config=mem)

    out = ttnn.group_norm(tt_x, num_groups=G, epsilon=EPS, bias=beta_t, memory_config=mem)

    check_output(
        out,
        torch_group_norm(x, G, beta=b, eps=EPS),
        shape=[N, 1, H * W, C],
        dtype=BF16,
        expected_layout=RM,
        tolerance=BF16_SHARDED_TOLERANCE,
    )


def _check_bias_only(device, x, G, b, *, dtype, layout, mem, tolerance):
    """bias alone matches torch, and equals weight = ones bit for bit (the op runs the weight + bias program with a
    unit weight)."""
    tt_b = _rm_affine(b.reshape(1, 1, 1, -1), device, dtype)
    ones = _rm_affine(torch.ones_like(b).reshape(1, 1, 1, -1), device, dtype)
    tt_x = create_ttnn_input_tensor(x, device, dtype=dtype, layout=layout, memory_config=mem)

    out = ttnn.group_norm(tt_x, G, bias=tt_b, epsilon=EPS, inplace=False)
    with_ones = ttnn.group_norm(tt_x, G, weight=ones, bias=tt_b, epsilon=EPS, inplace=False)

    check_output(
        out,
        torch_group_norm(x, G, beta=b, eps=EPS),
        shape=list(x.shape),
        dtype=dtype,
        expected_layout=layout,
        tolerance=tolerance,
    )
    assert torch.equal(ttnn.to_torch(out), ttnn.to_torch(with_ones))


def test_bias_only_block_sharded(device):
    torch.manual_seed(0)
    shape, G = (1, 1, 256, 640), 32
    x = torch.randn(shape).to(torch.bfloat16)
    b = torch.randn(shape[-1]).to(torch.bfloat16)
    mem = block_shard_memory_config(shape, (4, 4), layout=TILE, dtype=BF16, device=device)
    _check_bias_only(device, x, G, b, dtype=BF16, layout=TILE, mem=mem, tolerance=BF16_SHARDED_TOLERANCE)


@pytest.mark.parametrize("dtype", [BF16, ttnn.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("C, G", [(128, 8), (96, 32)], ids=["even_groups", "odd_groups"])
def test_bias_only_rm_interleaved(device, dtype, C, G):
    """ROW_MAJOR DRAM interleaved; 96 / 32 = 3 channels per group takes the reader's per-element bf16 map build."""
    torch.manual_seed(0)
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    x = torch.randn((1, 1, 256, C)).to(torch_dtype)
    b = torch.randn(C).to(torch_dtype)
    _check_bias_only(device, x, G, b, dtype=dtype, layout=RM, mem=None, tolerance=TOLERANCES[dtype])


# --- Float32 weight / bias on a sharded input ---------------------------------------------------------------------

# Native GN_SHARDED_SHAPES: (N, C, H, W, num_groups, grid_y, grid_x). grid_y == 1 is height sharded, else block
# sharded; grid_x cores split the N * H * W rows and grid_y cores split C (COL_MAJOR shard orientation).
GN_SHARDED_SHAPES = [
    (1, 320, 32, 32, 16, 1, 8),
    (1, 256, 1, 256, 16, 1, 1),
    (1, 128, 1, 512, 16, 1, 4),
    (1, 1280, 1, 512, 32, 8, 8),
    (2, 512, 32, 32, 32, 8, 8),
    (1, 1280, 16, 16, 32, 4, 8),
    (2, 64, 1, 32, 2, 1, 1),
    (1, 800, 16, 32, 16, 1, 8),
]


def _sharded_case_id(shape):
    N, C, H, W, G, gy, gx = shape
    return f"{N}x{C}x{H}x{W}_g{G}_{'height' if gy == 1 else 'block'}_{gx}x{gy}"


def _native_sharded_input(device, shape, layout):
    """Native test_group_norm_sharded_all_config's input: torch.rand, (N, 1, HW, C) bf16, sharded COL_MAJOR."""
    N, C, H, W, G, gy, gx = shape
    torch.manual_seed(0)
    x = torch.rand((N, 1, H * W, C), dtype=torch.float32).to(torch.bfloat16)
    grid = ttnn.CoreGrid(y=gy, x=gx)
    mem = shard_config(
        (N * H * W // gx, C // gy),
        grid,
        HEIGHT if gy == 1 else ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        layout=layout,
        dtype=BF16,
        orientation=ttnn.ShardOrientation.COL_MAJOR,
        device=device,
    )
    return x, G, grid, mem


@pytest.mark.parametrize("packed", [True, False], ids=["packed", "plain"])
@pytest.mark.parametrize("layout", [RM, TILE], ids=["rm", "tile"])
@pytest.mark.parametrize("shape", GN_SHARDED_SHAPES, ids=[_sharded_case_id(s) for s in GN_SHARDED_SHAPES])
def test_sharded_fp32_affine(device, shape, layout, packed):
    """Native test_group_norm_sharded_all_config with in_dtype bfloat16, gb_dtype float32 (welford dropped: the op
    ignores it). packed: weight / bias from create_group_norm_weight_bias_rm, as native; plain: (C,) tensors."""
    x, G, grid, mem = _native_sharded_input(device, shape, layout)
    C = shape[1]
    w = torch.rand((C,), dtype=torch.float32)
    b = torch.rand((C,), dtype=torch.float32)
    if packed:
        gt = _rm_affine(ttnn.create_group_norm_weight_bias_rm(w, C, grid.y), device, F32)
        bt = _rm_affine(ttnn.create_group_norm_weight_bias_rm(b, C, grid.y), device, F32)
    else:
        gt, bt = _rm_affine(w, device, F32), _rm_affine(b, device, F32)
    tt_x = create_ttnn_input_tensor(x, device, dtype=BF16, layout=layout, memory_config=mem)
    mask = ttnn.to_device(ttnn.create_group_norm_input_mask(C, G, grid.y, ttnn.DataType.BFLOAT8_B), device)

    out = ttnn.group_norm(
        tt_x,
        num_groups=G,
        input_mask=mask,
        weight=gt,
        bias=bt,
        memory_config=mem,
        core_grid=grid,
        dtype=BF16,
        output_layout=layout,
        inplace=layout == RM,
    )

    check_output(
        out,
        torch_group_norm(x.float(), G, gamma=w, beta=b, eps=EPS),
        shape=list(x.shape),
        dtype=BF16,
        expected_layout=layout,
        tolerance=BF16_SHARDED_TOLERANCE,
    )


@pytest.mark.parametrize("layout", [RM, TILE], ids=["rm", "tile"])
@pytest.mark.parametrize(
    "shape", [GN_SHARDED_SHAPES[0], GN_SHARDED_SHAPES[3]], ids=[_sharded_case_id(GN_SHARDED_SHAPES[i]) for i in (0, 3)]
)
def test_sharded_fp32_affine_vs_bf16_affine(device, shape, layout):
    """The same Float32 weight / bias given as Float32 is no less accurate than given as bf16 (against the Float32
    reference), and the two affine dtypes compile to separate programs."""
    x, G, _, mem = _native_sharded_input(device, shape, layout)
    C = shape[1]
    w = torch.randn((C,), dtype=torch.float32)
    b = torch.randn((C,), dtype=torch.float32)
    tt_x = create_ttnn_input_tensor(x, device, dtype=BF16, layout=layout, memory_config=mem)
    expected = torch_group_norm(x.float(), G, gamma=w, beta=b, eps=EPS)
    device.clear_program_cache()

    def run(affine_dtype):
        out = ttnn.group_norm(
            tt_x,
            G,
            weight=_rm_affine(w, device, affine_dtype),
            bias=_rm_affine(b, device, affine_dtype),
            epsilon=EPS,
            inplace=False,
        )
        return check_output(
            out, expected, shape=list(x.shape), dtype=BF16, expected_layout=layout, tolerance=BF16_SHARDED_TOLERANCE
        )

    m_bf16 = run(BF16)
    entries = device.num_program_cache_entries()
    m_f32 = run(F32)
    assert device.num_program_cache_entries() == entries + 1
    assert m_f32["rms"] <= m_bf16["rms"] * 1.02, (m_f32, m_bf16)


# --- ROW_MAJOR sharded, C % 32 != 0 -------------------------------------------------------------------------------

BLOCK = ttnn.TensorMemoryLayout.BLOCK_SHARDED

# (shape, num_groups, (grid_x, grid_y), memory layout); block grids: grid_x cores split C, grid_y the rows.
C_NON_ALIGNED_SHARDED = [
    # native test_group_norm_channels_not_multiple_of_32[row_major_sharded-40-5]
    pytest.param((1, 1, 1024, 40), 5, (8, 1), HEIGHT, id="height_1024x40_g5"),
    pytest.param((2, 1, 256, 40), 5, (4, 1), HEIGHT, id="height_2x256x40_g5"),
    pytest.param((1, 1, 1024, 80), 10, (2, 4), BLOCK, id="block_1024x80_g10_2x4"),
    # 3 columns of 40 channels; 12 channels per group, so groups straddle shard columns
    pytest.param((1, 1, 512, 120), 10, (3, 2), BLOCK, id="block_512x120_g10_3x2"),
]


def _c_non_aligned_sharded_input(device, shape, G, grid, layout_kind):
    N, _, HW, C = shape
    gx, gy = grid
    shard = (N * HW // (gx * gy), C) if layout_kind == HEIGHT else (N * HW // gy, C // gx)
    mem = shard_config(shard, grid, layout_kind, layout=RM, dtype=BF16, device=device)
    torch.manual_seed(0)
    x = (3 * torch.randn(shape) + 5).to(torch.bfloat16)
    return x, create_ttnn_input_tensor(x, device, dtype=BF16, layout=RM, memory_config=mem), mem


@pytest.mark.parametrize("shape, G, grid, layout_kind", C_NON_ALIGNED_SHARDED)
@pytest.mark.parametrize("inplace", [False, True], ids=["out_of_place", "in_place"])
def test_rm_sharded_c_not_multiple_of_32(device, shape, G, grid, layout_kind, inplace):
    x, tt_x, mem = _c_non_aligned_sharded_input(device, shape, G, grid, layout_kind)

    out = ttnn.group_norm(tt_x, num_groups=G, epsilon=EPS, memory_config=mem, inplace=inplace)

    assert out.memory_config() == mem
    check_output(
        out,
        torch_group_norm(x.float(), G, eps=EPS),
        shape=list(shape),
        dtype=BF16,
        expected_layout=RM,
        tolerance=BF16_SHARDED_TOLERANCE,
    )


@pytest.mark.parametrize("shape, G, grid, layout_kind", C_NON_ALIGNED_SHARDED)
@pytest.mark.parametrize("affine_dtype", [BF16, F32], ids=["bf16", "fp32"])
def test_rm_sharded_c_not_multiple_of_32_affine(device, shape, G, grid, layout_kind, affine_dtype):
    """Weight / bias packed by create_group_norm_weight_bias_rm (each shard column's channels padded to 32) give the
    same result as plain (C,) tensors, and both match torch."""
    x, tt_x, mem = _c_non_aligned_sharded_input(device, shape, G, grid, layout_kind)
    C = shape[-1]
    chunks = grid[0] if layout_kind == BLOCK else 1
    torch_dtype = torch.float32 if affine_dtype == F32 else torch.bfloat16
    w = torch.randn(C).to(torch_dtype)
    b = torch.randn(C).to(torch_dtype)

    def run(weight, bias):
        return ttnn.group_norm(
            tt_x,
            num_groups=G,
            weight=_rm_affine(weight, device, affine_dtype),
            bias=_rm_affine(bias, device, affine_dtype),
            epsilon=EPS,
            inplace=False,
        )

    out = run(w, b)
    packed = run(
        ttnn.create_group_norm_weight_bias_rm(w, C, chunks), ttnn.create_group_norm_weight_bias_rm(b, C, chunks)
    )

    assert torch.equal(ttnn.to_torch(out), ttnn.to_torch(packed))
    check_output(
        out,
        torch_group_norm(x.float(), G, gamma=w, beta=b, eps=EPS),
        shape=list(shape),
        dtype=BF16,
        expected_layout=RM,
        tolerance=BF16_SHARDED_TOLERANCE,
    )


# --- sharded inputs the sharded kernels cannot run: interleaved fallback ------------------------------------------
#
# The op runs these on a DRAM interleaved copy of the input and moves the result back to the input's placement (in
# place: into the input's own buffer).


def _rm_shard_config(shard, grid, layout_kind):
    """A ROW_MAJOR L1 shard config from an explicit shard shape on the (grid_x, grid_y) rectangle at (0, 0). Built
    directly: shard_config refuses a stick that is not L1-aligned, which is what the padded-stick cases need."""
    gx, gy = grid
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})
    spec = ttnn.ShardSpec(cores, [int(shard[0]), int(shard[1])], ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(layout_kind, ttnn.BufferType.L1, spec)


# (shape, num_groups, shard, (grid_x, grid_y), memory layout, skip when ttnn cannot build the shard)
SHARDED_FALLBACK = [
    # native test_group_norm_channels_not_multiple_of_32[row_major_sharded-4-1]: 4 bf16 channels are an 8 B stick,
    # stored at the 16 B L1 alignment
    pytest.param((1, 1, 1024, 4), 1, (128, 4), (8, 1), HEIGHT, False, id="padded_sticks_height_1024x4_g1"),
    # 12 channels per core column: a 24 B stick
    pytest.param((1, 1, 1024, 96), 24, (256, 12), (8, 4), BLOCK, True, id="padded_sticks_block_1024x96_g24_8x4"),
    # 64 groups in one shard (a statistic unit holds at most 32)
    pytest.param((1, 1, 1024, 256), 64, (128, 256), (8, 1), HEIGHT, False, id="lanes_height_1024x256_g64"),
    pytest.param((1, 1, 1024, 512), 128, (256, 256), (2, 4), BLOCK, False, id="lanes_block_1024x512_g128_2x4"),
    # shards of 512 elements, half a tile: the sharded kernels borrow a shard as whole tile pages
    pytest.param((1, 1, 32, 64), 2, (8, 64), (4, 1), HEIGHT, False, id="sub_tile_height_32x64_g2"),
    pytest.param((1, 1, 64, 32), 1, (16, 32), (4, 1), HEIGHT, False, id="sub_tile_height_64x32_g1"),
    pytest.param((1, 1, 64, 64), 2, (16, 32), (2, 4), BLOCK, False, id="sub_tile_block_64x64_g2_2x4"),
]


def _fallback_input(device, shape, shard, grid, layout_kind, skip_unbuildable):
    torch.manual_seed(0)
    x = (3 * torch.randn(shape) + 5).to(torch.bfloat16)
    mem = _rm_shard_config(shard, grid, layout_kind)
    tt_dram = create_ttnn_input_tensor(x, device, dtype=BF16, layout=RM)
    if not skip_unbuildable:
        return x, ttnn.to_memory_config(tt_dram, mem), mem
    try:
        return x, ttnn.to_memory_config(tt_dram, mem), mem
    except Exception as e:  # noqa: BLE001 - only to tell an unbuildable shard from an op failure
        pytest.skip(f"ttnn.to_memory_config refuses the {shard} ROW_MAJOR bf16 shard: {str(e).splitlines()[0][:200]}")


@pytest.mark.parametrize("shape, G, shard, grid, layout_kind, skip_unbuildable", SHARDED_FALLBACK)
@pytest.mark.parametrize("inplace", [False, True], ids=["out_of_place", "in_place"])
def test_sharded_interleaved_fallback(device, shape, G, shard, grid, layout_kind, skip_unbuildable, inplace):
    x, tt_x, mem = _fallback_input(device, shape, shard, grid, layout_kind, skip_unbuildable)
    address = tt_x.buffer_address()
    assert group_norm_plan(tt_x, G, epsilon=EPS, inplace=inplace)["sharded_fallback"]

    out = ttnn.group_norm(tt_x, num_groups=G, epsilon=EPS, inplace=inplace)

    assert out.memory_config() == mem
    if inplace:
        assert out.buffer_address() == address
    check_output(
        out,
        torch_group_norm(x, G, eps=EPS),
        shape=list(shape),
        dtype=BF16,
        expected_layout=RM,
        tolerance=TOLERANCES[BF16],
    )


@pytest.mark.parametrize("shape, G, shard, grid, layout_kind, skip_unbuildable", SHARDED_FALLBACK)
def test_sharded_interleaved_fallback_affine(device, shape, G, shard, grid, layout_kind, skip_unbuildable):
    x, tt_x, mem = _fallback_input(device, shape, shard, grid, layout_kind, skip_unbuildable)
    C = shape[-1]
    w = torch.randn(C).to(torch.bfloat16)
    b = torch.randn(C).to(torch.bfloat16)

    out = ttnn.group_norm(
        tt_x,
        num_groups=G,
        weight=_rm_affine(w, device),
        bias=_rm_affine(b, device),
        epsilon=EPS,
        inplace=False,
    )

    assert out.memory_config() == mem
    check_output(
        out,
        torch_group_norm(x, G, gamma=w, beta=b, eps=EPS),
        shape=list(shape),
        dtype=BF16,
        expected_layout=RM,
        tolerance=TOLERANCES[BF16],
    )


def test_sharded_fallback_extra_width_padding_refused(device, expect_error):
    """A sharded input may pad its width past its layout's own. The DRAM copy of the interleaved fallback keeps that
    padding, which the interleaved kernels cannot read, so such an input is refused when it needs the fallback."""
    torch.manual_seed(0)
    full = (3 * torch.randn(1, 1, 64, 128) + 5).to(torch.bfloat16)
    tt_full = ttnn.from_torch(full, dtype=BF16, layout=TILE, device=device)
    tt_x = ttnn.to_memory_config(tt_full, _rm_shard_config((64, 64), (2, 1), BLOCK))
    tt_x = ttnn.reshape(tt_x, ttnn.Shape([1, 1, 64, 96]), ttnn.Shape([1, 1, 64, 128]))
    assert list(tt_x.padded_shape) == [1, 1, 64, 128]
    x = full[..., :96]

    # 48 groups run on the sharded kernels, which read the padded shard as it is.
    out = ttnn.group_norm(tt_x, 48, epsilon=EPS, inplace=False)
    check_output(
        out,
        torch_group_norm(x, 48, eps=EPS),
        shape=[1, 1, 64, 96],
        dtype=BF16,
        expected_layout=TILE,
        tolerance=TOLERANCES[BF16],
    )
    # 96 groups put 64 in one shard, more than a statistic unit holds, so the call needs the fallback.
    with expect_error(ValueError, "width padding"):
        ttnn.group_norm(tt_x, 96, epsilon=EPS, inplace=False)


def test_sharded_fallback_native_call(device):
    """native test_group_norm_channels_not_multiple_of_32[row_major_sharded-4-1], called as native did."""
    C = 4
    torch.manual_seed(0)
    x = (3 * torch.randn(1, 1, 1024, C) + 5).bfloat16()
    core_grid = ttnn.CoreGrid(y=1, x=8)
    sharded = ttnn.create_sharded_memory_config(
        (1024 // 8, C), core_grid, ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True
    )
    tt_x = ttnn.from_torch(x, layout=RM, device=device, memory_config=sharded)

    out = ttnn.group_norm(tt_x, num_groups=1, epsilon=EPS, memory_config=sharded, core_grid=core_grid, inplace=False)

    assert out.memory_config() == sharded
    check_output(
        out,
        torch_group_norm(x, 1, eps=EPS),
        shape=[1, 1, 1024, C],
        dtype=BF16,
        expected_layout=RM,
        tolerance=TOLERANCES[BF16],
    )


# --- requested L1 interleaved output with no plan beside it -------------------------------------------------------
#
# The planner takes the L1 output's bytes per bank off the CB budget. When no plan fits what is left, a requested L1
# output is computed to DRAM and moved to L1. On Wormhole (64 banks) the fp32 1x1x16384x1152 output is 1.18 MB per
# bank, leaving ~210 KB for the CBs; Blackhole (more banks, more L1) plans it in L1. The 3072x1760 G=2 slice (55
# tiles wide, ~1.3 MB of CBs) misses Wormhole's budget beside its 140 KB-per-bank output.

L1_OUTPUT_VIA_DRAM = [
    pytest.param((1, 1, 16384, 1152), 32, F32, False, id="fp32_16384x1152_g32_gamma"),
    pytest.param((1, 1, 16384, 1152), 32, F32, True, id="fp32_16384x1152_g32_gamma_beta"),
    pytest.param((1, 1, 3072, 1760), 2, BF16, True, id="bf16_3072x1760_g2_gamma_beta"),
]


@pytest.mark.parametrize("shape, G, dtype, with_beta", L1_OUTPUT_VIA_DRAM)
def test_l1_output_without_l1_plan(device, shape, G, dtype, with_beta):
    torch.manual_seed(0)
    C = shape[-1]
    torch_dtype = torch.float32 if dtype == F32 else torch.bfloat16
    x = torch.randn(shape).to(torch_dtype)
    w = torch.randn(C).to(torch.bfloat16)
    b = torch.randn(C).to(torch.bfloat16) if with_beta else None
    tt_x = create_ttnn_input_tensor(x, device, dtype=dtype, layout=TILE)
    weight = _rm_affine(w.reshape(1, 1, 1, C), device)
    bias = _rm_affine(b.reshape(1, 1, 1, C), device) if with_beta else None

    plan = group_norm_plan(tt_x, G, epsilon=EPS, weight=weight, bias=bias, memory_config=L1)
    # Slow dispatch leaves more cores and L1 banks, so the planner can fit the output there.
    if device.arch() == ttnn.device.Arch.WORMHOLE_B0 and not is_slow_dispatch():
        assert not plan["out_l1"], plan

    out = ttnn.group_norm(
        tt_x, G, weight=weight, bias=bias, epsilon=EPS, inplace=False, memory_config=L1, output_layout=TILE
    )

    assert out.memory_config() == L1
    check_output(
        out,
        torch_group_norm(x, G, gamma=w, beta=b, eps=EPS),
        shape=list(shape),
        dtype=dtype,
        expected_layout=TILE,
        tolerance=TOLERANCES[dtype],
    )
