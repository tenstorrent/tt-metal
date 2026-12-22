# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
ttnn.group_norm's compatibility with the previous (native) group_norm API.

  * every native argument is accepted; the ones the op no longer needs are ignored, so a call written against the
    native API returns bit-identical results to the same call without them, and each warns once per process.
  * inplace left out runs in place exactly where the native default (True) succeeded: a sharded input without
    output_tensor. An explicit inplace=None (C++ std::nullopt) stays out of place, as native's was, and warns once on
    a sharded input that it will change.
  * the native helpers the op no longer needs are still there and return what they returned before.
"""

import warnings

import pytest
import torch
import ttnn

from tests.ttnn.unit_tests.operations.fused.group_norm.group_norm_test_utils import (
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

BF16 = ttnn.bfloat16
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG

DEPRECATED_ARGS = ("input_mask", "negative_mask", "core_grid", "num_out_blocks", "use_welford", "dtype")

reset_deprecation_warnings = ttnn._ttnn.operations.normalization._internal.group_norm_reset_deprecation_warnings


def test_deprecated_args_warn_once_per_process(device, capfd):
    """Each deprecated argument logs once per process (the C++ logger writes to the process's fds), however many calls
    pass it. The once-state is reset first, so earlier tests in the process do not hide the first warning."""
    shape, G = (1, 1, 64, 128), 4
    x = create_ttnn_input_tensor(torch.randn(shape).to(torch.bfloat16), device, dtype=BF16, layout=TILE)
    mask = ttnn.to_device(ttnn.create_group_norm_input_mask(128, G, 1), device)
    packed = ttnn.from_torch(
        ttnn.create_group_norm_weight_bias_rm(torch.randn(128).to(torch.bfloat16), 128, 1),
        dtype=BF16,
        layout=RM,
        device=device,
        memory_config=DRAM,
    )
    reset_deprecation_warnings()
    capfd.readouterr()
    for _ in range(3):
        ttnn.group_norm(
            x,
            num_groups=G,
            epsilon=1e-5,
            input_mask=mask,
            negative_mask=mask,
            weight=packed,
            core_grid=ttnn.CoreGrid(y=1, x=1),
            num_out_blocks=1,
            use_welford=True,
            dtype=BF16,
            output_layout=TILE,
            compute_kernel_config=ttnn.init_device_compute_kernel_config(device.arch()),
            inplace=False,
        )
    captured = capfd.readouterr()
    log = captured.out + captured.err
    for arg in DEPRECATED_ARGS + ("output_layout",):
        assert log.count(f"'{arg}' is deprecated") == 1, f"{arg}: expected exactly one warning in\n{log[-4000:]}"
    assert log.count("'compute_kernel_config' is ignored") == 1, log[-4000:]
    assert log.count("native packed layout") == 1, log[-4000:]
    assert "#69654" in log

    # A call without the deprecated arguments logs nothing.
    ttnn.group_norm(x, G, epsilon=1e-5)
    captured = capfd.readouterr()
    assert "ttnn.group_norm:" not in captured.out + captured.err


def _affine(device, C, layout=RM):
    torch.manual_seed(1)
    g = torch.randn((1, 1, 1, C)).to(torch.bfloat16)
    b = torch.randn((1, 1, 1, C)).to(torch.bfloat16)
    return (
        ttnn.from_torch(g, dtype=BF16, layout=layout, device=device, memory_config=DRAM),
        ttnn.from_torch(b, dtype=BF16, layout=layout, device=device, memory_config=DRAM),
    )


@pytest.mark.parametrize(
    "shape, num_groups, sharded",
    [
        # SDXL VAE decoder norm_out shape (DRAM interleaved, num_out_blocks tuning on the native op).
        pytest.param((1, 1, 4096, 256), 32, False, id="vae_dram"),
        # SDXL UNet resnet norm (block sharded input, memory_config=input's own).
        pytest.param((1, 1, 1024, 640), 32, True, id="unet_block_sharded", marks=pytest.mark.merge_gate),
    ],
)
def test_native_call_matches_new_call(device, shape, num_groups, sharded):
    """The SDXL call pattern from before the switch, masks and tuning arguments included, gives bit-identical output
    to the same call with them dropped."""
    torch.manual_seed(0)
    C = shape[-1]
    x = torch.randn(shape).to(torch.bfloat16)
    mem = block_shard_memory_config(shape, (4, 4), layout=TILE, dtype=BF16, device=device) if sharded else DRAM
    tt_x = create_ttnn_input_tensor(x, device, dtype=BF16, layout=TILE, memory_config=mem)
    gamma, beta = _affine(device, C)
    cores_across_channel = 4 if sharded else 1
    input_mask = ttnn.to_device(ttnn.create_group_norm_input_mask(C, num_groups, cores_across_channel), device)
    with pytest.warns(FutureWarning, match="ttnn.create_group_norm_input_negative_mask"):
        negative_mask = ttnn.to_device(
            ttnn.create_group_norm_input_negative_mask(C, num_groups, cores_across_channel), device
        )

    native_style = ttnn.group_norm(
        tt_x,
        num_groups=num_groups,
        input_mask=input_mask,
        negative_mask=negative_mask,
        weight=gamma,
        bias=beta,
        epsilon=EPS,
        memory_config=tt_x.memory_config(),
        core_grid=ttnn.CoreGrid(y=4, x=4) if sharded else ttnn.CoreGrid(y=8, x=4),
        num_out_blocks=None if sharded else 4,
        use_welford=True,
        dtype=BF16,
        inplace=False,
        compute_kernel_config=ttnn.init_device_compute_kernel_config(
            device.arch(), math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=False
        ),
    )
    new_style = ttnn.group_norm(
        tt_x, num_groups, weight=gamma, bias=beta, epsilon=EPS, memory_config=tt_x.memory_config(), inplace=False
    )
    assert native_style.layout == new_style.layout
    assert native_style.memory_config() == new_style.memory_config()
    assert torch.equal(ttnn.to_torch(native_style), ttnn.to_torch(new_style))


def test_tt_mlir_emitpy_call(device):
    """The keyword call tt-mlir's EmitPy backend generates for its group_norm op."""
    torch.manual_seed(0)
    shape, num_groups = (1, 1, 1024, 320), 32
    C = shape[-1]
    tt_x = create_ttnn_input_tensor(torch.randn(shape).to(torch.bfloat16), device, dtype=BF16, layout=TILE)
    gamma, beta = _affine(device, C)
    input_mask = ttnn.to_device(ttnn.create_group_norm_input_mask(C, num_groups, 1), device)

    emitted = ttnn.group_norm(
        tt_x,
        input_mask=input_mask,
        weight=gamma,
        bias=beta,
        num_groups=num_groups,
        epsilon=EPS,
        memory_config=DRAM,
        core_grid=None,
        inplace=False,
        num_out_blocks=None,
    )
    plain = ttnn.group_norm(tt_x, num_groups, weight=gamma, bias=beta, epsilon=EPS, memory_config=DRAM)
    assert torch.equal(ttnn.to_torch(emitted), ttnn.to_torch(plain))


def test_dtype_must_match_input(device, expect_error):
    tt_x = create_ttnn_input_tensor(torch.randn((1, 1, 64, 128)), device, dtype=BF16, layout=TILE)
    with expect_error(RuntimeError, "dtype"):
        ttnn.group_norm(tt_x, 4, epsilon=EPS, dtype=ttnn.float32)


def test_output_layout_applied(device):
    """The native op honoured output_layout; the result is the op's TILE output converted with ttnn.to_layout."""
    torch.manual_seed(0)
    tt_x = create_ttnn_input_tensor(torch.randn((1, 1, 64, 128)), device, dtype=BF16, layout=TILE)
    tile_out = ttnn.group_norm(tt_x, 4, epsilon=EPS)
    rm_out = ttnn.group_norm(tt_x, 4, epsilon=EPS, output_layout=RM)
    assert rm_out.layout == RM
    assert torch.equal(ttnn.to_torch(rm_out), ttnn.to_torch(ttnn.to_layout(tile_out, RM)))


def test_output_layout_refused_in_place(device, expect_error):
    shape = (1, 1, 256, 640)
    mem = block_shard_memory_config(shape, (4, 4), layout=TILE, dtype=BF16, device=device)
    tt_x = create_ttnn_input_tensor(torch.randn(shape), device, dtype=BF16, layout=TILE, memory_config=mem)
    with expect_error(RuntimeError, "(?i)in-place"):
        ttnn.group_norm(tt_x, 32, epsilon=EPS, inplace=True, output_layout=RM)


def _skip_below_8x8(device):
    grid = device.compute_with_storage_grid_size()
    if grid.x < 8 or grid.y < 8:
        pytest.skip("needs an 8x8 compute grid")


def _sdxl_block_sharded_input(device, x, grid_size):
    """SDXL's block-sharded group_norm input as main built it (run_sdxl_base_group_norm_negative_mask)."""
    N, C, H, W = x.shape
    tt = ttnn.from_torch(x.permute(0, 2, 3, 1).reshape(N, 1, H * W, C), dtype=BF16, layout=RM)
    shard_grid = ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1))}
    )
    shard_spec = ttnn.ShardSpec(
        shard_grid, (N * H * W // grid_size.y, C // grid_size.x), ttnn.ShardOrientation.ROW_MAJOR
    )
    mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, shard_spec)
    return ttnn.to_device(tt, device, memory_config=mem), mem


def test_packed_affine_sdxl_block_sharded(device):
    """main's SDXL block-sharded call: weight / bias packed per channel shard (80 channels padded to 96), masks,
    core_grid and the native default inplace. The result matches the plain-weight call bit for bit."""
    _skip_below_8x8(device)
    torch.manual_seed(0)
    num_groups, grid_size = 32, ttnn.CoreGrid(y=8, x=8)
    N, C, H, W = 1, 640, 128, 128
    x = torch.rand((N, C, H, W), dtype=torch.bfloat16)
    torch_weight = torch.rand((C,), dtype=torch.bfloat16)
    torch_bias = torch.rand((C,), dtype=torch.bfloat16)

    input_mask = ttnn.to_device(
        ttnn.create_group_norm_input_mask(C, num_groups, grid_size.x, ttnn.DataType.BFLOAT8_B), device
    )
    with pytest.warns(FutureWarning, match="ttnn.create_group_norm_input_negative_mask"):
        negative_mask = ttnn.to_device(
            ttnn.create_group_norm_input_negative_mask(C, num_groups, grid_size.x, ttnn.DataType.BFLOAT8_B), device
        )
    gamma_t = ttnn.from_torch(
        ttnn.create_group_norm_weight_bias_rm(torch_weight, C, grid_size.x),
        dtype=BF16,
        layout=RM,
        device=device,
        memory_config=DRAM,
    )
    beta_t = ttnn.from_torch(
        ttnn.create_group_norm_weight_bias_rm(torch_bias, C, grid_size.x),
        dtype=BF16,
        layout=RM,
        device=device,
        memory_config=DRAM,
    )
    assert tuple(gamma_t.shape) == (1, 1, 24, 32)
    tt_input, mem = _sdxl_block_sharded_input(device, x, grid_size)
    native_style = ttnn.group_norm(
        tt_input,
        num_groups=num_groups,
        input_mask=input_mask,
        negative_mask=negative_mask,
        memory_config=mem,
        core_grid=grid_size,
        weight=gamma_t,
        bias=beta_t,
    )

    plain_input, _ = _sdxl_block_sharded_input(device, x, grid_size)
    gamma, beta = (
        ttnn.from_torch(t.reshape(1, 1, 1, C), dtype=BF16, layout=RM, device=device, memory_config=DRAM)
        for t in (torch_weight, torch_bias)
    )
    plain = ttnn.group_norm(plain_input, num_groups, weight=gamma, bias=beta, epsilon=1e-12, memory_config=mem)
    assert torch.equal(ttnn.to_torch(native_style), ttnn.to_torch(plain))


def test_packed_affine_dram_params_from_torch(device):
    """main's SDXL DRAM call: weight / bias / mask from dram_group_norm_params_from_torch with the config's core
    grid. The result matches the plain-weight call bit for bit."""
    torch.manual_seed(0)
    num_groups, core_grid = 32, ttnn.CoreGrid(y=4, x=8)
    shape = (1, 1, 4096, 512)
    C = shape[-1]
    torch_weight = torch.rand((C,), dtype=torch.bfloat16)
    torch_bias = torch.rand((C,), dtype=torch.bfloat16)
    tt_x = create_ttnn_input_tensor(torch.randn(shape).to(torch.bfloat16), device, dtype=BF16, layout=TILE)

    with pytest.warns(FutureWarning, match="ttnn.dram_group_norm_params_from_torch"):
        [gamma_t, beta_t], mask = ttnn.dram_group_norm_params_from_torch(
            [torch_weight, torch_bias], C, num_groups, device, core_grid=core_grid, return_mask=True
        )
    native_style = ttnn.group_norm(
        tt_x,
        num_groups=num_groups,
        input_mask=mask,
        weight=gamma_t,
        bias=beta_t,
        memory_config=DRAM,
        core_grid=core_grid,
        num_out_blocks=4,
        inplace=False,
    )
    gamma, beta = (
        ttnn.from_torch(t.reshape(1, 1, 1, C), dtype=BF16, layout=RM, device=device, memory_config=DRAM)
        for t in (torch_weight, torch_bias)
    )
    plain = ttnn.group_norm(tt_x, num_groups, weight=gamma, bias=beta, epsilon=1e-12, memory_config=DRAM)
    assert torch.equal(ttnn.to_torch(native_style), ttnn.to_torch(plain))


def test_packed_weight_too_short_for_shards_refused(device, expect_error):
    """A ROW_MAJOR (1, 1, K, 32) tensor is read as native-packed only if its K rows cover what native read for this
    input. Packed for one core while the input's 8 channel shards each read a padded 96-wide block (640 values < 768):
    native read past the end of the tensor, so the op refuses it."""
    _skip_below_8x8(device)
    C = 640
    packed = ttnn.create_group_norm_weight_bias_rm(torch.randn(C).to(torch.bfloat16), C, 1)
    tt_w = ttnn.from_torch(packed, dtype=BF16, layout=RM, device=device, memory_config=DRAM)
    tt_x, _ = _sdxl_block_sharded_input(
        device, torch.rand((1, C, 32, 32), dtype=torch.bfloat16), ttnn.CoreGrid(y=8, x=8)
    )
    with expect_error(ValueError, r"(?i)weight .*packed .*8 shard columns of 80 needs K = 24"):
        ttnn.group_norm(tt_x, 32, epsilon=EPS, weight=tt_w)


# --- native defaults: output memory config and layout -------------------------------------------------------------


def test_default_output_keeps_l1_interleaved(device):
    torch.manual_seed(0)
    tt_x = create_ttnn_input_tensor(
        torch.randn((1, 1, 256, 640)), device, dtype=BF16, layout=TILE, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    out = ttnn.group_norm(tt_x, 32, epsilon=EPS)
    assert out.memory_config() == ttnn.L1_MEMORY_CONFIG
    explicit = ttnn.group_norm(tt_x, 32, epsilon=EPS, memory_config=ttnn.L1_MEMORY_CONFIG)
    assert torch.equal(ttnn.to_torch(out), ttnn.to_torch(explicit))


def test_default_output_keeps_row_major_interleaved(device):
    torch.manual_seed(0)
    tt_x = create_ttnn_input_tensor(torch.randn((1, 1, 256, 640)), device, dtype=BF16, layout=RM)
    out = ttnn.group_norm(tt_x, 32, epsilon=EPS)
    assert out.layout == RM
    assert out.memory_config() == DRAM
    tile_out = ttnn.group_norm(tt_x, 32, epsilon=EPS, output_layout=TILE)
    assert tile_out.layout == TILE
    assert torch.equal(ttnn.to_torch(out), ttnn.to_torch(ttnn.to_layout(tile_out, RM)))


def test_plan_follows_call_defaults(device):
    shape = (1, 1, 256, 640)
    sharded_mem = block_shard_memory_config(shape, (4, 4), layout=TILE, dtype=BF16, device=device)
    for mem, key in ((sharded_mem, "in_place"), (ttnn.L1_MEMORY_CONFIG, "out_l1")):
        x = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), BF16, TILE, device, mem)
        try:
            assert group_norm_plan(x, 32, epsilon=EPS)[key], key
        finally:
            x.deallocate()


# --- inplace default ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("layout", [RM, TILE], ids=["rm", "tile"])
def test_default_inplace_sharded_aliases_input(device, layout):
    torch.manual_seed(0)
    shape = (1, 1, 256, 640)
    x = torch.randn(shape).to(torch.bfloat16)
    mem = block_shard_memory_config(shape, (4, 4), layout=layout, dtype=BF16, device=device)
    tt_x = create_ttnn_input_tensor(x, device, dtype=BF16, layout=layout, memory_config=mem)
    gamma, beta = _affine(device, shape[-1])
    address = tt_x.buffer_address()

    out = ttnn.group_norm(tt_x, 32, weight=gamma, bias=beta, epsilon=EPS)

    assert out.buffer_address() == address
    assert out.memory_config() == mem


def test_default_interleaved_is_out_of_place(device):
    torch.manual_seed(0)
    shape = (1, 1, 256, 640)
    x = torch.randn(shape).to(torch.bfloat16)
    tt_x = create_ttnn_input_tensor(x, device, dtype=BF16, layout=TILE)
    before = ttnn.to_torch(tt_x)

    out = ttnn.group_norm(tt_x, 32, epsilon=EPS)

    assert out.buffer_address() != tt_x.buffer_address()
    assert torch.equal(ttnn.to_torch(tt_x), before)


def test_default_sharded_with_output_tensor_writes_output(device):
    torch.manual_seed(0)
    shape = (1, 1, 256, 640)
    x = torch.randn(shape).to(torch.bfloat16)
    mem = block_shard_memory_config(shape, (4, 4), layout=TILE, dtype=BF16, device=device)
    tt_x = create_ttnn_input_tensor(x, device, dtype=BF16, layout=TILE, memory_config=mem)
    before = ttnn.to_torch(tt_x)
    preallocated = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), BF16, TILE, device, mem)

    out = ttnn.group_norm(tt_x, 32, epsilon=EPS, output_tensor=preallocated)

    assert out.buffer_address() == preallocated.buffer_address()
    assert out.buffer_address() != tt_x.buffer_address()
    assert torch.equal(ttnn.to_torch(tt_x), before)
    reference = ttnn.group_norm(tt_x, 32, epsilon=EPS, inplace=False)
    assert torch.equal(ttnn.to_torch(out), ttnn.to_torch(reference))


# --- inplace=None (C++ std::nullopt) ------------------------------------------------------------------------------

INPLACE_UNSET_WARNING = "inplace is unset"


def _sharded_input(device, layout):
    torch.manual_seed(0)
    shape = (1, 1, 256, 640)
    mem = block_shard_memory_config(shape, (4, 4), layout=layout, dtype=BF16, device=device)
    tt_x = create_ttnn_input_tensor(
        torch.randn(shape).to(torch.bfloat16), device, dtype=BF16, layout=layout, memory_config=mem
    )
    return tt_x, mem


@pytest.mark.parametrize("layout", [RM, TILE], ids=["rm", "tile"])
def test_inplace_none_sharded_out_of_place_and_warns(device, layout, capfd):
    """Native read an explicit None as C++'s nullopt, out of place; it still is, and warns once that it will change."""
    tt_x, mem = _sharded_input(device, layout)
    gamma, beta = _affine(device, 640)
    before = ttnn.to_torch(tt_x)
    reset_deprecation_warnings()
    capfd.readouterr()

    out = ttnn.group_norm(tt_x, 32, weight=gamma, bias=beta, epsilon=EPS, inplace=None)
    ttnn.group_norm(tt_x, 32, weight=gamma, bias=beta, epsilon=EPS, inplace=None)

    captured = capfd.readouterr()
    assert (captured.out + captured.err).count(INPLACE_UNSET_WARNING) == 1, captured.out + captured.err
    assert out.buffer_address() != tt_x.buffer_address()
    assert out.memory_config() == mem
    assert torch.equal(ttnn.to_torch(tt_x), before)
    reference = ttnn.group_norm(tt_x, 32, weight=gamma, bias=beta, epsilon=EPS, inplace=False)
    assert torch.equal(ttnn.to_torch(out), ttnn.to_torch(reference))


@pytest.mark.parametrize("inplace", [True, False], ids=["inplace_true", "inplace_false"])
def test_explicit_inplace_sharded_no_warning(device, inplace, capfd):
    tt_x, _ = _sharded_input(device, RM)
    address = tt_x.buffer_address()
    reset_deprecation_warnings()
    capfd.readouterr()

    out = ttnn.group_norm(tt_x, 32, epsilon=EPS, inplace=inplace)

    captured = capfd.readouterr()
    assert INPLACE_UNSET_WARNING not in captured.out + captured.err
    assert (out.buffer_address() == address) == inplace


def test_inplace_none_interleaved_no_warning(device, capfd):
    """Out of place is also what leaving inplace out gives an interleaved input, so nothing will change or warn."""
    torch.manual_seed(0)
    shape = (1, 1, 256, 640)
    tt_x = create_ttnn_input_tensor(torch.randn(shape).to(torch.bfloat16), device, dtype=BF16, layout=TILE)
    reset_deprecation_warnings()
    capfd.readouterr()

    out = ttnn.group_norm(tt_x, 32, epsilon=EPS, inplace=None)

    captured = capfd.readouterr()
    assert INPLACE_UNSET_WARNING not in captured.out + captured.err
    assert out.buffer_address() != tt_x.buffer_address()


def test_inplace_left_out_sharded_rm_in_place_no_warning(device, capfd):
    """Native's Python default (True) ran a ROW_MAJOR sharded input in place, without a warning."""
    tt_x, mem = _sharded_input(device, RM)
    address = tt_x.buffer_address()
    reset_deprecation_warnings()
    capfd.readouterr()

    out = ttnn.group_norm(tt_x, 32, epsilon=EPS)

    captured = capfd.readouterr()
    assert INPLACE_UNSET_WARNING not in captured.out + captured.err
    assert out.buffer_address() == address
    assert out.memory_config() == mem


# --- deprecated helpers -------------------------------------------------------------------------------------------


def test_cores_across_channel():
    grid = ttnn.CoreGrid(y=4, x=8)
    layouts = ttnn.types.TensorMemoryLayout
    with pytest.warns(FutureWarning, match="ttnn.get_group_norm_cores_across_channel"):
        assert ttnn.get_group_norm_cores_across_channel(layouts.BLOCK_SHARDED, grid) == 4
    with pytest.warns(FutureWarning, match="ttnn.get_group_norm_cores_across_channel"):
        assert (
            ttnn.get_group_norm_cores_across_channel(layouts.BLOCK_SHARDED, grid, ttnn.ShardOrientation.ROW_MAJOR) == 8
        )
    with pytest.warns(FutureWarning, match="ttnn.get_group_norm_cores_across_channel"):
        assert ttnn.get_group_norm_cores_across_channel(layouts.HEIGHT_SHARDED, grid) == 1
    with pytest.warns(FutureWarning, match="ttnn.get_group_norm_cores_across_channel"):
        assert ttnn.get_group_norm_cores_across_channel(layouts.INTERLEAVED, grid) == 32


def test_virtual_columns_and_dram_grid():
    from ttnn.operations.normalization import dram_group_norm_virtual_columns, _find_expected_dram_grid

    # Largest nvc <= min(grid_x, G) with (C / nvc) % 32 == 0 and G % nvc == 0.
    assert dram_group_norm_virtual_columns(ttnn.CoreGrid(y=8, x=8), 1280, 32) == 8
    assert dram_group_norm_virtual_columns(ttnn.CoreGrid(y=8, x=8), 320, 32) == 2

    def grid(*args):
        g = _find_expected_dram_grid(*args)
        return (g.x, g.y)

    # One batch: Ht = 3 tiles, so y = 3. Two batches of 48 rows pad to 2 tiles each, so Ht = 4 and y = 4.
    assert grid(8, 8, 1280, 32, 96, 1) == (8, 3)
    assert grid(8, 8, 1280, 32, 96, 2) == (8, 4)
    assert grid(8, 8, 1280, 32, 1024, 1) == (8, 8)


def test_dram_grid_size_matches_finder(device):
    from ttnn.operations.normalization import _find_expected_dram_grid

    compute_grid = device.compute_with_storage_grid_size()
    got = ttnn.determine_expected_group_norm_dram_grid_size(
        device=device, num_channels=1280, num_groups=32, input_nhw=1024
    )
    want = _find_expected_dram_grid(compute_grid.x, compute_grid.y, 1280, 32, 1024, 1)
    assert (got.x, got.y) == (want.x, want.y)


def test_dram_grid_helper_pads_each_batch():
    """[8, 256, 28, 28], G = 32: each batch's 784 rows pad to 25 tiles, 200 in all; 8x7 does not divide them."""
    from ttnn.operations.normalization import _find_expected_dram_grid

    g = _find_expected_dram_grid(8, 8, 256, 32, 8 * 28 * 28, 8)
    assert (g.x, g.y) == (8, 8)


def test_dram_grid_from_helper_accepted(device):
    torch.manual_seed(0)
    N, C, HW, G = 8, 256, 28 * 28, 32
    x = torch.rand((N, 1, HW, C), dtype=torch.bfloat16)
    tt_x = create_ttnn_input_tensor(x, device, dtype=BF16, layout=TILE)
    grid = ttnn.determine_expected_group_norm_dram_grid_size(
        device=device, num_channels=C, num_groups=G, input_nhw=N * HW, num_batches=N
    )
    out = ttnn.group_norm(tt_x, num_groups=G, epsilon=EPS, core_grid=grid, inplace=False)
    check_output(
        out,
        torch_group_norm(x, G, eps=EPS),
        shape=[N, 1, HW, C],
        dtype=BF16,
        expected_layout=TILE,
        tolerance=TOLERANCES[BF16],
    )


@pytest.mark.parametrize("grid_x, grid_y", [(1, 1), (8, 8)], ids=["1_core", "8x8_cores"])
@pytest.mark.parametrize("rows_per_core", [32, 64, 96])
@pytest.mark.parametrize("fp32_dest_acc_en", [False, True], ids=["bf16_dest", "fp32_dest"])
def test_negative_mask_short_shards(device, grid_x, grid_y, rows_per_core, fp32_dest_acc_en):
    """Native's sharded negative-mask path returned reference + input on cores holding 1-2 tile rows. That output
    still has PCC > 0.999, so max abs error is checked too."""
    g = device.compute_with_storage_grid_size()
    if g.x < grid_x or g.y < grid_y:
        pytest.skip(f"needs a {grid_x}x{grid_y} grid")
    torch.manual_seed(0)
    C, G = 128, 8
    num_cores = grid_x * grid_y
    HW = rows_per_core * num_cores
    x = torch.rand((1, 1, HW, C), dtype=torch.bfloat16)
    mem = shard_config(
        (rows_per_core, C),
        (grid_x, grid_y),
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        layout=RM,
        dtype=BF16,
        device=device,
    )
    tt_x = create_ttnn_input_tensor(x, device, dtype=BF16, layout=RM, memory_config=mem)
    input_mask = ttnn.to_device(ttnn.create_group_norm_input_mask(C, G, 1, ttnn.bfloat8_b), device)
    with pytest.warns(FutureWarning, match="ttnn.create_group_norm_input_negative_mask"):
        negative_mask = ttnn.to_device(ttnn.create_group_norm_input_negative_mask(C, G, 1, ttnn.bfloat8_b), device)
    compute_config = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=fp32_dest_acc_en
    )

    out = ttnn.group_norm(
        tt_x,
        num_groups=G,
        epsilon=EPS,
        input_mask=input_mask,
        negative_mask=negative_mask,
        memory_config=mem,
        core_grid=ttnn.CoreGrid(y=grid_y, x=grid_x),
        inplace=False,
        compute_kernel_config=compute_config,
    )

    expected = torch_group_norm(x, G, eps=EPS)
    check_output(out, expected, shape=[1, 1, HW, C], dtype=BF16, expected_layout=RM, tolerance=TOLERANCES[BF16])
    m = compute_metrics(ttnn.to_torch(out), expected)
    assert m["max_abs"] <= 0.05, m


def test_negative_mask_is_complement_of_input_mask():
    # C = 64, G = 4: 16 channels a group, two groups per tile, starting at column 0, 16, 0, 16.
    mask = ttnn.to_torch(ttnn.create_group_norm_input_mask(64, 4, 1))
    with pytest.warns(FutureWarning, match="ttnn.create_group_norm_input_negative_mask"):
        negative = ttnn.to_torch(ttnn.create_group_norm_input_negative_mask(64, 4, 1))
    assert tuple(mask.shape) == (1, 4, 32, 32)
    expected = torch.zeros((1, 4, 32, 32))
    for group, start in enumerate((0, 16, 0, 16)):
        expected[0, group, :, start : start + 16] = 1
    assert torch.equal(mask.float(), expected)
    assert torch.equal(negative.float(), 1 - expected)


def test_deprecated_helpers_future_warning_error_stops_call(device, expect_error):
    """Under -W error::FutureWarning, each deprecated helper fails before running."""
    grid = ttnn.CoreGrid(y=4, x=8)
    w = torch.ones(128, dtype=torch.bfloat16)
    with pytest.warns(FutureWarning, match="ttnn.dram_group_norm_params_from_torch"):
        ttnn.dram_group_norm_params_from_torch(w, 128, 32, device, core_grid=grid, return_mask=False)

    calls = [
        lambda: ttnn.create_group_norm_input_negative_mask(64, 4, 1),
        lambda: ttnn.dram_group_norm_params_from_torch(w, 128, 32, device, core_grid=grid, return_mask=False),
        lambda: ttnn.get_group_norm_cores_across_channel(ttnn.types.TensorMemoryLayout.BLOCK_SHARDED, grid),
    ]
    for fn in calls:
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            with expect_error(FutureWarning, "deprecated"):
                fn()


@pytest.mark.parametrize(
    "C, G, sharded",
    [
        (640, 32, True),  # 80 channels/core on 8 channel cores (not tile-aligned per shard)
        (1280, 32, True),  # 160 channels/core on 8 channel cores (tile-aligned per shard)
        (320, 32, False),  # DRAM interleaved with plain (1, 1, 1, C) ROW_MAJOR weights
    ],
    ids=["sharded_unaligned_shard_w", "sharded_aligned_shard_w", "dram_plain_weights"],
)
def test_native_rollback_accepts_plain_affine_and_omitted_masks(device, monkeypatch, C, G, sharded):
    """Migrated plain-API callers (plain (1, 1, 1, C) ROW_MAJOR weights, no masks or core_grid) keep working when
    TTNN_GROUP_NORM_IMPL=native is set for rollback."""
    g = device.compute_with_storage_grid_size()
    if sharded and (g.x < 8 or g.y < 4):
        pytest.skip("needs at least an 8x4 grid")
    torch.manual_seed(0)
    HW = 128
    x = torch.randn((1, 1, HW, C), dtype=torch.bfloat16)
    gamma = torch.randn((1, 1, 1, C), dtype=torch.bfloat16)
    beta = torch.randn((1, 1, 1, C), dtype=torch.bfloat16)
    tt_gamma = ttnn.from_torch(gamma, dtype=BF16, layout=RM, device=device, memory_config=DRAM)
    tt_beta = ttnn.from_torch(beta, dtype=BF16, layout=RM, device=device, memory_config=DRAM)
    if sharded:
        mem = shard_config(
            (HW // 4, C // 8),
            (8, 4),
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            layout=RM,
            dtype=BF16,
            device=device,
        )
        tt_x = create_ttnn_input_tensor(x, device, dtype=BF16, layout=RM, memory_config=mem)
        expected_layout = RM
    else:
        mem = DRAM
        tt_x = create_ttnn_input_tensor(x, device, dtype=BF16, layout=TILE, memory_config=DRAM)
        expected_layout = TILE

    monkeypatch.setenv("TTNN_GROUP_NORM_IMPL", "native")
    out = ttnn.group_norm(
        tt_x,
        num_groups=G,
        epsilon=EPS,
        weight=tt_gamma,
        bias=tt_beta,
        memory_config=mem,
        inplace=False,
    )
    expected = torch_group_norm(x, G, gamma=gamma, beta=beta, eps=EPS)
    check_output(
        out, expected, shape=[1, 1, HW, C], dtype=BF16, expected_layout=expected_layout, tolerance=TOLERANCES[BF16]
    )


def test_golden_takes_num_groups_positionally():
    """The binding takes num_groups positionally, and comparison mode forwards the call's arguments to the golden."""
    golden = ttnn.get_golden_function(ttnn.group_norm)
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 64)
    assert torch.equal(golden(x, 4, epsilon=EPS), golden(x, num_groups=4, epsilon=EPS))


def test_golden_affine_and_return_mean_rstd(device):
    """Golden handles plain weights, deprecated padded packed weights, return_mean_rstd, and fallback postprocessing."""
    golden = ttnn.get_golden_function(ttnn.group_norm)
    fallback = ttnn.get_fallback_function(ttnn.group_norm)
    torch.manual_seed(0)
    # C = 640 over 8 channel cores -> 80 channels/core, padded to 96 -> K = 24 rows (768 > 640 elements).
    N, HW, C, G = 2, 64, 640, 32
    x = torch.randn(N, 1, HW, C)
    w = torch.randn(1, 1, 1, C)
    b = torch.randn(1, 1, 1, C)
    plain = golden(x, G, epsilon=EPS, weight=w, bias=b)

    packed_w = ttnn.create_group_norm_weight_bias_rm(w.reshape(-1), C, 8)
    packed_b = ttnn.create_group_norm_weight_bias_rm(b.reshape(-1), C, 8)
    mem = shard_config(
        (32, 80),
        (8, 4),
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        layout=RM,
        dtype=BF16,
        device=device,
    )
    unpacked = golden(x, G, epsilon=EPS, weight=packed_w, bias=packed_b, memory_config=mem)
    assert torch.equal(unpacked, plain)

    out, mean, rstd = golden(x, G, epsilon=EPS, weight=w, bias=b, return_mean_rstd=True)
    assert torch.equal(out, plain)
    assert tuple(mean.shape) == (1, 1, N, G)
    assert tuple(rstd.shape) == (1, 1, N, G)

    tt_x = create_ttnn_input_tensor(x.bfloat16(), device, dtype=BF16, layout=TILE)
    fb_single = fallback(tt_x, G, epsilon=EPS)
    assert isinstance(fb_single, ttnn.Tensor)
    assert tuple(fb_single.shape) == (N, 1, HW, C)
    fb_list = fallback(tt_x, G, epsilon=EPS, return_mean_rstd=True)
    assert isinstance(fb_list, list) and len(fb_list) == 3
    assert all(isinstance(t, ttnn.Tensor) for t in fb_list)
    assert tuple(fb_list[0].shape) == (N, 1, HW, C)
    assert tuple(fb_list[1].shape) == (1, 1, N, G)
    assert tuple(fb_list[2].shape) == (1, 1, N, G)
