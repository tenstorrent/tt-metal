# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from tests.ttnn.nightly.unit_tests.operations.conv.test_conv2d import run_conv, torch_tensor_map, HS, WS, BS
import ttnn


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("stride", [2])
@pytest.mark.parametrize("batch_size", [2])
@pytest.mark.parametrize(
    "output_channels, input_channels, input_height, input_width, shard_layout, config",
    (
        (353, 384, 8, 8, WS, None),
        (128, 128, 32, 32, BS, None),
        (16, 16, 256, 256, HS, {"act_block_h": 32}),
    ),
)
@pytest.mark.parametrize(
    "output_dtype",
    [ttnn.bfloat8_b, ttnn.bfloat16],
)
@pytest.mark.parametrize(
    "input_dtype",
    [ttnn.bfloat8_b, ttnn.bfloat16],
)
@pytest.mark.parametrize(
    "fp32_accum",
    [True, False],
)
@pytest.mark.parametrize(
    "packer_l1_acc",
    [True, False],
)
@pytest.mark.parametrize(
    "filter, padding",
    [
        [3, (1, 2, 2, 3)],
        [5, (2, 4, 3, 5)],
    ],
)
@pytest.mark.parametrize("math_fidelity", [ttnn.MathFidelity.HiFi4])
@pytest.mark.parametrize("output_layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
def test_conv_features(
    device,
    torch_tensor_map,
    math_fidelity,
    output_dtype,
    batch_size,
    output_channels,
    input_channels,
    input_height,
    input_width,
    shard_layout,
    config,
    filter,
    stride,
    padding,
    output_layout,
    fp32_accum,
    packer_l1_acc,
    input_dtype,
):
    if output_layout == ttnn.ROW_MAJOR_LAYOUT and output_dtype == ttnn.bfloat8_b:
        pytest.skip("Row major layout not compatible with bfloat8_b")

    run_conv(
        device,
        torch_tensor_map,
        math_fidelity,
        output_dtype,
        None,
        batch_size,
        output_channels,
        input_channels,
        input_height,
        input_width,
        filter,
        filter,
        stride,
        stride,
        padding,
        config,
        shard_layout=shard_layout,
        output_layout=output_layout,
        has_bias=True,
        fp32_accum=fp32_accum,
        packer_l1_acc=packer_l1_acc,
        run_twice=True,
        input_layout=ttnn.TILE_LAYOUT if input_dtype == ttnn.bfloat8_b else None,
        input_dtype=input_dtype,
    )


@pytest.mark.parametrize("stride", [2])
@pytest.mark.parametrize("batch_size", [2])
@pytest.mark.parametrize(
    "output_channels, input_channels, input_height, input_width, shard_layout, config",
    (
        (353, 384, 8, 8, WS, None),
        (128, 128, 32, 32, BS, None),
        (16, 16, 256, 256, HS, {"act_block_h": 32}),
    ),
)
@pytest.mark.parametrize(
    "weights_dtype",
    [ttnn.bfloat16],
)
@pytest.mark.parametrize(
    "output_dtype",
    [ttnn.bfloat8_b],
)
@pytest.mark.parametrize(
    "input_dtype",
    [ttnn.bfloat8_b],
)
@pytest.mark.parametrize(
    "filter, padding",
    [
        [3, (1, 2, 2, 3)],
    ],
)
@pytest.mark.parametrize("math_fidelity", [ttnn.MathFidelity.HiFi4])
@pytest.mark.parametrize("output_layout", [ttnn.TILE_LAYOUT])
def test_conv_dram_config(
    device,
    torch_tensor_map,
    math_fidelity,
    output_dtype,
    weights_dtype,
    batch_size,
    output_channels,
    input_channels,
    input_height,
    input_width,
    shard_layout,
    config,
    filter,
    stride,
    padding,
    output_layout,
    input_dtype,
):
    if output_layout == ttnn.ROW_MAJOR_LAYOUT and output_dtype == ttnn.bfloat8_b:
        pytest.skip("Row major layout not compatible with bfloat8_b")

    run_conv(
        device,
        torch_tensor_map,
        math_fidelity,
        output_dtype,
        weights_dtype,
        batch_size,
        output_channels,
        input_channels,
        input_height,
        input_width,
        filter,
        filter,
        stride,
        stride,
        padding,
        config,
        shard_layout=shard_layout,
        output_layout=output_layout,
        has_bias=True,
        run_twice=True,
        input_layout=ttnn.TILE_LAYOUT if input_dtype == ttnn.bfloat8_b else None,
        input_dtype=input_dtype,
        config_tensors_in_dram=True,
    )


SliceHeight = ttnn.Conv2dDRAMSliceHeight
SliceWidth = ttnn.Conv2dDRAMSliceWidth


@pytest.mark.parametrize(
    "input_layout, dtype",
    [[ttnn.TILE_LAYOUT, ttnn.bfloat8_b], [ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16]],
)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 32768}], indirect=True)
@pytest.mark.parametrize(
    "batch_size, input_channels, output_channels, input_height, input_width, weights_dtype, kernel, stride, padding, dilation, act_block_h_override,  math_fidelity",
    # fmt: off
    (
        (1, 400,  528,  192,   192,    ttnn.bfloat8_b, (1, 1), (1, 1), (0, 0), (1, 1),      0,  ttnn.MathFidelity.HiFi4 ),
        (2,  13,   31,  313,    71,    ttnn.bfloat8_b, (5, 5), (1, 1), (2, 2), (2, 2), 32 * 4,  ttnn.MathFidelity.LoFi  ),
        (2,  63,  129,  981,    39,    ttnn.bfloat8_b, (3, 3), (2, 2), (2, 2), (1, 1),      0,  ttnn.MathFidelity.LoFi  ),
        (2, 512,  512,  128,   128,    ttnn.bfloat8_b, (3, 3), (1, 1), (1, 1), (1, 1), 32 * 8,  ttnn.MathFidelity.LoFi  ),
        (2, 64,   64,   384,   64,     ttnn.bfloat8_b, (4, 4), (2, 2), (1, 1), (1, 1),      0,  ttnn.MathFidelity.LoFi  ),
        (1, 4,    32,   1024,  1024,   ttnn.bfloat8_b, (5, 5), (1, 1), (0, 0), (1, 1),     32,  ttnn.MathFidelity.LoFi  ),
        (1, 2904, 2904,   48,    48,   ttnn.bfloat8_b, (3, 3), (1, 1), (0, 0), (1, 1),     32,  ttnn.MathFidelity.HiFi4 ),
    )
    # fmt: on
)
@pytest.mark.parametrize(
    "has_bias, fp32_accum, packer_l1_acc",
    [[True, True, False]],
)
def test_conv_dram(
    device,
    torch_tensor_map,
    batch_size,
    output_channels,
    input_channels,
    input_height,
    input_width,
    has_bias,
    weights_dtype,
    dtype,
    kernel,
    stride,
    padding,
    dilation,
    act_block_h_override,
    math_fidelity,
    fp32_accum,
    input_layout,
    packer_l1_acc,
):
    if device.core_grid.y == 7:
        pytest.skip("Tests have been configured for N150.")
    config = {
        "act_block_h": act_block_h_override,
    }

    run_conv(
        device,
        torch_tensor_map,
        math_fidelity,
        dtype,
        weights_dtype,
        batch_size,
        output_channels,
        input_channels,
        input_height,
        input_width,
        kernel[0],
        kernel[1],
        stride[0],
        stride[1],
        padding,
        config,
        dilation_h=dilation[0],
        dilation_w=dilation[1],
        has_bias=has_bias,
        fp32_accum=fp32_accum,
        packer_l1_acc=packer_l1_acc,
        input_dtype=dtype,
        input_layout=input_layout,
        output_layout=input_layout,
        run_twice=True,
        fast_compare=True,
        use_dram_slicing=True,
    )


_CONV_ZERO_PARAM_CASES = [
    ({"in_channels": 0}, "in_channels"),
    ({"out_channels": 0}, "out_channels"),
    ({"batch_size": 0}, "batch_size"),
    ({"kernel_size": (0, 3)}, "kernel_size"),
    ({"stride": (1, 0)}, "stride"),
    ({"groups": 0}, "groups"),
]
_CONV_ZERO_PARAM_IDS = ["in_channels", "out_channels", "batch_size", "kernel_size", "stride", "groups"]


def _conv_zero_param_kwargs(device, override):
    kwargs = dict(
        in_channels=32,
        out_channels=32,
        batch_size=1,
        input_height=8,
        input_width=8,
        kernel_size=(3, 3),
        stride=(1, 1),
        padding=(1, 1),
        dilation=(1, 1),
        groups=1,
        device=device,
    )
    kwargs.update(override)
    return kwargs


@pytest.mark.parametrize("override, field", _CONV_ZERO_PARAM_CASES, ids=_CONV_ZERO_PARAM_IDS)
def test_conv2d_rejects_zero_params(device, override, field, expect_error):
    tt_input = ttnn.from_torch(torch.randn(1, 1, 64, 32, dtype=torch.bfloat16), dtype=ttnn.bfloat16, device=device)
    tt_weight = ttnn.from_torch(torch.randn(32, 32, 3, 3, dtype=torch.bfloat16), dtype=ttnn.bfloat16)
    with expect_error(RuntimeError, f"{field}.*must be greater than 0"):
        ttnn.conv2d(input_tensor=tt_input, weight_tensor=tt_weight, **_conv_zero_param_kwargs(device, override))


@pytest.mark.parametrize("override, field", _CONV_ZERO_PARAM_CASES, ids=_CONV_ZERO_PARAM_IDS)
def test_prepare_conv_weights_rejects_zero_params(device, override, field, expect_error):
    tt_weight = ttnn.from_torch(torch.randn(32, 32, 3, 3, dtype=torch.bfloat16), dtype=ttnn.bfloat16)
    with expect_error(RuntimeError, f"{field}.*must be greater than 0"):
        ttnn.prepare_conv_weights(
            weight_tensor=tt_weight,
            input_memory_config=ttnn.DRAM_MEMORY_CONFIG,
            input_layout=ttnn.ROW_MAJOR_LAYOUT,
            weights_format="OIHW",
            has_bias=False,
            input_dtype=ttnn.bfloat16,
            **_conv_zero_param_kwargs(device, override),
        )


_FUSED_H, _FUSED_W, _FUSED_C = 16, 64, 64
_FUSED_PATHS = {
    "l1": ttnn.Conv2dSliceConfig(slice_type=ttnn.Conv2dL1Full),
    "dram_width": ttnn.Conv2dSliceConfig(slice_type=SliceWidth, num_slices=2),
    "auto": None,
}


def _conv2d_fused(device, x, h, w, padding, slice_config, fused_ops):
    torch.manual_seed(7)
    weight = ttnn.from_torch(torch.rand(_FUSED_C, _FUSED_C, 3, 3, dtype=torch.bfloat16) - 0.5, dtype=ttnn.bfloat16)
    out = ttnn.conv2d_fused(
        input_tensor=ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device),
        weight_tensor=weight,
        device=device,
        in_channels=_FUSED_C,
        out_channels=_FUSED_C,
        batch_size=1,
        input_height=h,
        input_width=w,
        kernel_size=(3, 3),
        padding=padding,
        conv_config=ttnn.Conv2dConfig(shard_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
        # fp32 dest: each tile's column sum stays fp32 before the stats accumulate (a bf16 dest rounds it)
        compute_config=ttnn.init_device_compute_kernel_config(
            device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True
        ),
        slice_config=slice_config,
        fused_ops=fused_ops,
    )
    return ttnn.to_torch(out).float().reshape(-1, _FUSED_C)


def _run_twice(device, run):
    """The second call must hit the program cache and give the same result."""
    first = run()
    entries = device.num_program_cache_entries()
    second = run()
    assert device.num_program_cache_entries() == entries
    return first, second


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("path", ["l1", "dram_width"])
def test_conv2d_fused_halo_boundary(device, path):
    """conv2d_fused of an image whose border comes from halo_boundary == conv2d (no padding) of the bordered image."""
    h, w, c = _FUSED_H, _FUSED_W, _FUSED_C
    torch.manual_seed(0)
    framed = torch.rand(1, h + 2, w + 2, c, dtype=torch.bfloat16) * 4 - 2
    # Boundary sticks: the top row, the bottom row, then the left and the right column.
    sticks = [framed[0, 0], framed[0, h + 1], framed[0, 1 : h + 1, 0], framed[0, 1 : h + 1, w + 1]]
    boundary = ttnn.from_torch(
        torch.cat(sticks).reshape(1, 1, -1, c),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    slice_config = _FUSED_PATHS[path]
    expected = _conv2d_fused(device, framed, h + 2, w + 2, (0, 0), slice_config, ttnn.Conv2dFusedOps())
    first, second = _run_twice(
        device,
        lambda: _conv2d_fused(
            device,
            framed[:, 1 : h + 1, 1 : w + 1].contiguous(),
            h,
            w,
            (1, 1),
            slice_config,
            ttnn.Conv2dFusedOps(halo_boundary=boundary),
        ),
    )
    assert torch.allclose(first, expected, atol=0.06, rtol=0.01)
    assert torch.equal(first, second)


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
def test_conv2d_fused_halo_boundary_needs_explicit_slices(device, expect_error):
    """halo_boundary on the DRAM path needs an explicit DRAM_WIDTH slice config: automatic slicing is refused."""
    h, w, c = _FUSED_H, _FUSED_W, _FUSED_C
    boundary = ttnn.from_torch(
        torch.zeros(1, 1, 2 * (w + 2 + h), c, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    with expect_error(RuntimeError, "needs an explicit DRAM_WIDTH slice config"):
        _conv2d_fused(
            device,
            torch.zeros(1, h, w, c, dtype=torch.bfloat16),
            h,
            w,
            (1, 1),
            None,
            ttnn.Conv2dFusedOps(halo_boundary=boundary),
        )


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize(
    "path, w",
    [("l1", _FUSED_W), ("dram_width", _FUSED_W), ("auto", _FUSED_W), ("l1", 65)],
    ids=["l1", "dram_width", "auto", "l1_ragged"],
)
def test_conv2d_fused_epilogue_stats(device, path, w):
    """epilogue_stats holds the per-channel sum and sum of squares of the output, and leaves the output unchanged.
    l1_ragged: 16 x 65 output pixels, so a core's last tile row is partly past the image (the masked rows)."""
    h, c = _FUSED_H, _FUSED_C
    torch.manual_seed(1)
    x = torch.rand(1, h, w, c, dtype=torch.bfloat16) * 4 - 2
    slice_config = _FUSED_PATHS[path]
    num_slices = 2 if path == "dram_width" else 1
    plain = _conv2d_fused(device, x, h, w, (1, 1), slice_config, ttnn.Conv2dFusedOps())
    stats = []

    def run():
        pages = ttnn.conv2d_epilogue_stats_num_pages(device, c, num_slices)
        stats.append(
            ttnn.from_torch(
                torch.zeros(1, 1, 32, 32 * pages),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        )
        return _conv2d_fused(device, x, h, w, (1, 1), slice_config, ttnn.Conv2dFusedOps(epilogue_stats=stats[-1]))

    first, second = _run_twice(device, run)
    assert torch.equal(first, plain) and torch.equal(second, plain)
    # Page p is tile column p: row 0 of the sum tiles, then of the square tiles, per core and slice; add them all up.
    pages = [ttnn.to_torch(s).float()[0, 0, 0].reshape(-1, 2, c) for s in stats]
    assert torch.equal(pages[0], pages[1])
    sums, squares = pages[0].sum(0)
    o = plain.double()
    assert torch.allclose(sums.double(), o.sum(0), atol=0.05, rtol=3e-3)
    assert torch.allclose(squares.double(), (o * o).sum(0), atol=0.05, rtol=3e-3)


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
def test_conv2d_fused_epilogue_stats_refuses_ragged_slices(device, expect_error):
    """A 65-column output in two DRAM width slices would sum the columns its slices are rounded up by: refused before
    any slice runs, so the stats tensor stays zero."""
    h, w, c = _FUSED_H, 65, _FUSED_C
    pages = ttnn.conv2d_epilogue_stats_num_pages(device, c, 2)
    stats = ttnn.from_torch(
        torch.zeros(1, 1, 32, 32 * pages),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    with expect_error(RuntimeError, "rounds its slices up to whole tiles"):
        _conv2d_fused(
            device,
            torch.rand(1, h, w, c, dtype=torch.bfloat16),
            h,
            w,
            (1, 1),
            _FUSED_PATHS["dram_width"],
            ttnn.Conv2dFusedOps(epilogue_stats=stats),
        )
    assert not ttnn.to_torch(stats).any()
