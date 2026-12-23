# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""conv2d with fixed 2D DRAM slices (Conv2dSliceConfig(slice_height=...,
slice_width=...)) is correct against torch at several input sizes in one
process, and after the first size it adds no program-cache entries for the same
layer.
"""

import math

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc

COMPUTE_CONFIG = dict(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False)
TILE = 32


def _run(
    device,
    x: torch.Tensor,
    weight,
    bias,
    *,
    out_channels,
    kernel,
    stride,
    dilation,
    padding,
    slice_hw,
    shard,
    slice_type=None,
    **conv_config,
):
    n, c, h, w = x.shape
    slice_config = ttnn.Conv2dSliceConfig(slice_height=slice_hw[0], slice_width=slice_hw[1])
    if slice_type is not None:
        slice_config.slice_type = slice_type
    tt_x = ttnn.from_torch(
        x.permute(0, 2, 3, 1).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out, (out_h, out_w), (weight, bias) = ttnn.conv2d(
        input_tensor=tt_x,
        weight_tensor=weight,
        bias_tensor=bias,
        in_channels=c,
        out_channels=out_channels,
        device=device,
        kernel_size=kernel,
        stride=stride,
        dilation=dilation,
        padding=padding,
        batch_size=n,
        input_height=h,
        input_width=w,
        conv_config=ttnn.Conv2dConfig(
            weights_dtype=ttnn.bfloat16,
            shard_layout=shard,
            act_block_h_override=32,
            config_tensors_in_dram=True,
            **conv_config,
        ),
        compute_config=ttnn.init_device_compute_kernel_config(device.arch(), **COMPUTE_CONFIG),
        slice_config=slice_config,
        return_output_dim=True,
        return_weights_and_bias=True,
    )
    result = ttnn.to_torch(out).reshape(n, out_h, out_w, -1)[..., :out_channels].permute(0, 3, 1, 2)
    ttnn.deallocate(out)
    ttnn.deallocate(tt_x)
    return result, weight, bias


BS = ttnn.TensorMemoryLayout.BLOCK_SHARDED
HS = ttnn.TensorMemoryLayout.HEIGHT_SHARDED
# padding is (top, bottom, left, right). Padding 0 stands for an input that
# comes padded (as after a halo exchange); with padding, the first slices along
# each axis have programs of their own.
BASE = dict(n=1, kernel=(3, 3), stride=(1, 1), dilation=(1, 1), bias=True)
CASES = {
    "64-bs-pad0": dict(BASE, c=(64, 64), shard=BS, slice_hw=(32, 64), padding=(0, 0, 0, 0)),
    "64-bs-pad1": dict(BASE, c=(64, 64), shard=BS, slice_hw=(32, 64), padding=(1, 1, 1, 1)),
    "128-bs-pad0": dict(BASE, c=(128, 128), shard=BS, slice_hw=(48, 96), padding=(0, 0, 0, 0)),
    "128-bs-pad1": dict(BASE, c=(128, 128), shard=BS, slice_hw=(48, 96), padding=(1, 1, 1, 1)),
    "64to3-hs-pad0": dict(BASE, c=(64, 3), shard=HS, slice_hw=(64, 64), padding=(0, 0, 0, 0)),
    "64to3-hs-pad1": dict(BASE, c=(64, 3), shard=HS, slice_hw=(64, 64), padding=(1, 1, 1, 1)),
    "stride2": dict(BASE, c=(64, 64), shard=BS, slice_hw=(32, 64), stride=(2, 2), padding=(1, 1, 1, 1)),
    "dilation2": dict(BASE, c=(64, 64), shard=BS, slice_hw=(32, 64), dilation=(2, 2), padding=(2, 2, 2, 2)),
    "batch2": dict(BASE, c=(64, 64), shard=BS, slice_hw=(32, 64), n=2, padding=(1, 1, 1, 1)),
    # This case has padding wider than the stride. The last slice, shifted back
    # to end at the edge, would start in the padding.
    "5x5-pad2": dict(BASE, c=(64, 64), shard=BS, slice_hw=(32, 64), kernel=(5, 5), padding=(2, 2, 2, 2)),
    "asym-pad": dict(BASE, c=(64, 64), shard=BS, slice_hw=(32, 64), padding=(2, 0, 0, 1)),
    "no-bias": dict(BASE, c=(64, 64), shard=BS, slice_hw=(32, 64), padding=(1, 1, 1, 1), bias=False),
}


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_conv2d_fixed_slices(device, case):
    torch.manual_seed(0)
    in_channels, out_channels = case["c"]
    kernel, stride, dilation, padding = case["kernel"], case["stride"], case["dilation"], case["padding"]
    slice_h, slice_w = case["slice_hw"]
    n = case["n"]
    # Output sizes. The first has at least two slices per axis and a width that
    # is not whole tiles, so it builds every program the layer has. The rest are
    # one slice exactly, one more than a slice (the last slice shifted back
    # almost to the start), rows and columns that are not whole slices or tiles,
    # and a size smaller than one slice in both axes.
    out_sizes = [
        (103, 200),
        (slice_h, slice_w),
        (slice_h + 1, slice_w + 1),
        (70, 138),
        (40, 74),
        (17, 20),
        (103, 200),
    ]
    weight = (torch.randn(out_channels, in_channels, *kernel) / (math.prod(kernel) * in_channels) ** 0.5).bfloat16()
    bias = torch.randn(1, 1, 1, out_channels).bfloat16() if case["bias"] else None
    tt_weight = ttnn.from_torch(weight, dtype=ttnn.bfloat16)
    tt_bias = ttnn.from_torch(bias, dtype=ttnn.bfloat16) if bias is not None else None

    entries = []
    for oh, ow in out_sizes:
        h = (oh - 1) * stride[0] + dilation[0] * (kernel[0] - 1) + 1 - padding[0] - padding[1]
        w = (ow - 1) * stride[1] + dilation[1] * (kernel[1] - 1) + 1 - padding[2] - padding[3]
        x = torch.randn(n, in_channels, h, w).bfloat16()
        before = device.num_program_cache_entries()
        result, tt_weight, tt_bias = _run(
            device,
            x,
            tt_weight,
            tt_bias,
            out_channels=out_channels,
            kernel=kernel,
            stride=stride,
            dilation=dilation,
            padding=padding,
            slice_hw=case["slice_hw"],
            shard=case["shard"],
        )
        entries.append(device.num_program_cache_entries() - before)
        padded = torch.nn.functional.pad(x.float(), (padding[2], padding[3], padding[0], padding[1]))
        expected = torch.nn.functional.conv2d(
            padded,
            weight.float(),
            bias.reshape(-1).float() if bias is not None else None,
            stride=stride,
            dilation=dilation,
        )
        assert result.shape == expected.shape == (n, out_channels, oh, ow)
        result = result.float()
        assert_with_pcc(expected, result, 0.999)
        # The check is elementwise, so that one wrong border row or column can't
        # hide in the PCC. The conv's own error is spread evenly, up to about
        # 1.3% of the output's largest magnitude (5x5 with 64 channels); a pixel
        # computed from the wrong window or padding is off by about the output's
        # typical magnitude, several times more.
        scale = expected.abs().max().item()
        error = (result - expected).abs()
        assert torch.all(error <= 0.02 * scale), (
            f"size {oh}x{ow}: max error {error.max().item():.4f} at {torch.nonzero(error == error.max())[0].tolist()}, "
            f"output scale {scale:.3f}"
        )
    print(f"new program-cache entries per size: {entries}")
    # The first size builds the layer's programs and prepares the weights. After
    # it, every program is reused, the final flatten's too, as its
    # RUNTIME_SHAPES mode serves every shape, also with fewer output tiles than
    # cores.
    assert entries[1:] == [0] * (len(entries) - 1), entries


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
def test_conv2d_fixed_slices_override_l1_full(device):
    """Fixed slices take the DRAM path also with slice_type=L1_FULL, which
    they ignore, so a second size adds no program-cache entries."""
    torch.manual_seed(0)
    weight = (torch.randn(64, 64, 3, 3) / (9 * 64) ** 0.5).bfloat16()
    tt_weight, tt_bias = ttnn.from_torch(weight, dtype=ttnn.bfloat16), None
    entries = []
    for h, w in [(70, 138), (40, 74)]:
        x = torch.randn(1, 64, h, w).bfloat16()
        before = device.num_program_cache_entries()
        result, tt_weight, tt_bias = _run(
            device,
            x,
            tt_weight,
            tt_bias,
            out_channels=64,
            kernel=(3, 3),
            stride=(1, 1),
            dilation=(1, 1),
            padding=(1, 1, 1, 1),
            slice_hw=(32, 64),
            shard=BS,
            slice_type=ttnn.Conv2dL1Full,
        )
        entries.append(device.num_program_cache_entries() - before)
        expected = torch.nn.functional.conv2d(x.float(), weight.float(), padding=1)
        assert_with_pcc(expected, result.float(), 0.999)
    assert entries[1] == 0, entries


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
def test_conv2d_fixed_slices_prepared_weights(device):
    """Weights prepared by prepare_conv_weights with the fixed config, and a
    bias by prepare_conv_bias, as tt_dit's Conv2d does, serve every size."""
    torch.manual_seed(0)
    c, kernel, padding, slice_hw = 64, (3, 3), (1, 1, 1, 1), (32, 64)
    weight = (torch.randn(c, c, *kernel) / (math.prod(kernel) * c) ** 0.5).bfloat16()
    bias = torch.randn(1, 1, 1, c).bfloat16()
    sizes = [(103, 200), (70, 138), (40, 74)]
    prepare_kwargs = dict(
        input_memory_config=ttnn.DRAM_MEMORY_CONFIG,
        input_layout=ttnn.ROW_MAJOR_LAYOUT,
        input_dtype=ttnn.bfloat16,
        in_channels=c,
        out_channels=c,
        batch_size=1,
        input_height=sizes[0][0],
        input_width=sizes[0][1],
        kernel_size=kernel,
        stride=(1, 1),
        padding=padding,
        dilation=(1, 1),
        groups=1,
        device=device,
        conv_config=ttnn.Conv2dConfig(weights_dtype=ttnn.bfloat16, shard_layout=BS, act_block_h_override=32),
    )
    tt_weight = ttnn.prepare_conv_weights(
        weight_tensor=ttnn.from_torch(weight, dtype=ttnn.bfloat16),
        weights_format="OIHW",
        has_bias=True,
        slice_config=ttnn.Conv2dSliceConfig(slice_height=slice_hw[0], slice_width=slice_hw[1]),
        **prepare_kwargs,
    )
    tt_weight = ttnn.to_device(tt_weight, device)
    tt_bias = ttnn.prepare_conv_bias(bias_tensor=ttnn.from_torch(bias, dtype=ttnn.bfloat16), **prepare_kwargs)
    tt_bias = ttnn.to_device(tt_bias, device)
    entries = []
    for h, w in sizes:
        x = torch.randn(1, c, h, w).bfloat16()
        before = device.num_program_cache_entries()
        result, tt_weight, tt_bias = _run(
            device,
            x,
            tt_weight,
            tt_bias,
            out_channels=c,
            kernel=kernel,
            stride=(1, 1),
            dilation=(1, 1),
            padding=padding,
            slice_hw=slice_hw,
            shard=BS,
        )
        entries.append(device.num_program_cache_entries() - before)
        expected = torch.nn.functional.conv2d(x.float(), weight.float(), bias.reshape(-1).float(), padding=1)
        assert_with_pcc(expected, result.float(), 0.999)
    assert entries[1:] == [0] * (len(entries) - 1), entries


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
def test_conv2d_fixed_slices_rejects_gap(device, expect_error):
    """With two slices and top padding wider than a slice, moving the last
    slice out of the padding would leave rows between the slices unwritten,
    so the config is rejected."""
    c, kernel, padding = 64, (7, 7), (3, 3, 3, 3)
    x = torch.randn(1, c, 4, 32).bfloat16()
    weight = ttnn.from_torch(torch.randn(c, c, *kernel, dtype=torch.bfloat16), dtype=ttnn.bfloat16)
    with expect_error(RuntimeError, "too small for the op's top padding"):
        _run(
            device,
            x,
            weight,
            None,
            out_channels=c,
            kernel=kernel,
            stride=(1, 1),
            dilation=(1, 1),
            padding=padding,
            slice_hw=(2, 32),
            shard=BS,
        )


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("hw", [(64, 64), (63, 64)], ids=["folds", "does_not_fold"])
def test_conv2d_fixed_slices_rejects_stride_equal_kernel(device, hw, expect_error):
    """With folding left on auto, a conv whose stride equals its kernel folds
    only at sizes that divide by the stride, so it is rejected at every size
    unless folding is turned off."""
    c, kernel = 32, (2, 2)
    x = torch.randn(1, c, *hw).bfloat16()
    weight = ttnn.from_torch(torch.randn(c, c, *kernel, dtype=torch.bfloat16), dtype=ttnn.bfloat16)
    with expect_error(
        RuntimeError, "need enable_kernel_stride_folding=False for a conv whose stride equals its kernel"
    ):
        _run(
            device,
            x,
            weight,
            None,
            out_channels=c,
            kernel=kernel,
            stride=kernel,
            dilation=(1, 1),
            padding=(0, 0, 0, 0),
            slice_hw=(16, 32),
            shard=BS,
        )


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
def test_conv2d_fixed_slices_rejects_folding(device, expect_error):
    """Folding turned on for a conv whose stride equals its kernel runs on the
    whole image, so fixed slices reject it."""
    c, kernel = 32, (2, 2)
    x = torch.randn(1, c, 64, 64).bfloat16()
    weight = ttnn.from_torch(torch.randn(c, c, *kernel, dtype=torch.bfloat16), dtype=ttnn.bfloat16)
    with expect_error(RuntimeError, "don't support kernel-stride folding; set enable_kernel_stride_folding=False"):
        _run(
            device,
            x,
            weight,
            None,
            out_channels=c,
            kernel=kernel,
            stride=kernel,
            dilation=(1, 1),
            padding=(0, 0, 0, 0),
            slice_hw=(16, 32),
            shard=BS,
            enable_kernel_stride_folding=True,
        )


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
def test_conv2d_fixed_slices_rejects_matmul_conv(device, expect_error):
    """A 1x1 conv with stride 1 and no padding runs as a matmul on the whole
    image, so fixed slices reject it."""
    c = 32
    x = torch.randn(1, c, 64, 64).bfloat16()
    weight = ttnn.from_torch(torch.randn(c, c, 1, 1, dtype=torch.bfloat16), dtype=ttnn.bfloat16)
    with expect_error(RuntimeError, "don't support a conv that runs as a matmul"):
        _run(
            device,
            x,
            weight,
            None,
            out_channels=c,
            kernel=(1, 1),
            stride=(1, 1),
            dilation=(1, 1),
            padding=(0, 0, 0, 0),
            slice_hw=(16, 32),
            shard=BS,
        )


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize(
    "slice_hw, output_layout, error",
    [
        ((32, 0), ttnn.TILE_LAYOUT, "need both slice_height and slice_width, got 32 and 0"),
        ((32, 48), ttnn.TILE_LAYOUT, r"The width of fixed 2D DRAM slices \(48\) must be whole tiles"),
        ((32, 64), ttnn.ROW_MAJOR_LAYOUT, "Fixed 2D DRAM slices need a tiled conv output"),
    ],
    ids=["one_side", "partial_tile_width", "row_major_output"],
)
def test_prepare_conv_weights_rejects_fixed_slices(device, slice_hw, output_layout, error, expect_error):
    """prepare_conv_weights rejects a fixed slice config that conv2d could not
    run: a single set side, a width that is not whole tiles, or a row-major
    output."""
    c = 64
    slice_config = ttnn.Conv2dSliceConfig(slice_height=32, slice_width=64)
    slice_config.slice_height, slice_config.slice_width = slice_hw
    with expect_error(RuntimeError, error):
        ttnn.prepare_conv_weights(
            weight_tensor=ttnn.from_torch(torch.randn(c, c, 3, 3, dtype=torch.bfloat16), dtype=ttnn.bfloat16),
            weights_format="OIHW",
            input_memory_config=ttnn.DRAM_MEMORY_CONFIG,
            input_layout=ttnn.ROW_MAJOR_LAYOUT,
            input_dtype=ttnn.bfloat16,
            in_channels=c,
            out_channels=c,
            batch_size=1,
            input_height=64,
            input_width=128,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1, 1, 1),
            dilation=(1, 1),
            groups=1,
            device=device,
            has_bias=False,
            conv_config=ttnn.Conv2dConfig(
                weights_dtype=ttnn.bfloat16, shard_layout=BS, act_block_h_override=32, output_layout=output_layout
            ),
            slice_config=slice_config,
        )


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("slice_type", [None, ttnn.Conv2dL1Full], ids=["auto", "l1_full"])
@pytest.mark.parametrize(
    "pool, extra", [(ttnn.max_pool2d, {"dilation": [1, 1]}), (ttnn.avg_pool2d, {})], ids=["max", "avg"]
)
def test_pool2d_rejects_fixed_slices(device, pool, extra, slice_type, expect_error):
    """Pool2D has no fixed slices, so it rejects a fixed config instead of
    slicing by the auto config."""
    n, c, h, w = 1, 64, 64, 128
    tt_x = ttnn.from_torch(
        torch.randn(1, 1, n * h * w, c, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    config = ttnn.Op2DSliceConfig(slice_height=32, slice_width=64)
    if slice_type is not None:
        config.slice_type = slice_type
    with expect_error(RuntimeError, "does not support fixed 2D DRAM slices"):
        pool(
            input_tensor=tt_x,
            batch_size=n,
            input_h=h,
            input_w=w,
            channels=c,
            kernel_size=[3, 3],
            stride=[1, 1],
            padding=[1, 1],
            dram_slice_config=config,
            **extra,
        )


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("slice_type", [None, ttnn.Conv2dL1Full], ids=["auto", "l1_full"])
def test_conv_transpose2d_rejects_fixed_slices(device, slice_type, expect_error):
    """ConvTranspose2D has no fixed slices, so it rejects a fixed config
    instead of slicing by the auto config."""
    n, c, h, w = 1, 64, 32, 64
    tt_x = ttnn.from_torch(
        torch.randn(n, h, w, c, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    tt_weight = ttnn.from_torch(torch.randn(c, c, 3, 3, dtype=torch.bfloat16), dtype=ttnn.bfloat16)
    config = ttnn.Conv2dSliceConfig(slice_height=32, slice_width=64)
    if slice_type is not None:
        config.slice_type = slice_type
    with expect_error(RuntimeError, "does not support fixed 2D DRAM slices"):
        ttnn.conv_transpose2d(
            input_tensor=tt_x,
            weight_tensor=tt_weight,
            in_channels=c,
            out_channels=c,
            device=device,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            output_padding=(0, 0),
            dilation=(1, 1),
            batch_size=n,
            input_height=h,
            input_width=w,
            groups=1,
            dram_slice_config=config,
        )
