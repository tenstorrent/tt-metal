# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""conv2d against torch.nn.functional.conv2d on the convolutions ResNet-50 and YOLOv8l make, a call that leaves the
configs to their defaults, and the calls the op refuses."""

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc
from ttnn.operations._op_contract import UnsupportedAxisValue
from ttnn.operations.generated.conv2d import conv2d

RELU = "relu"

# ResNet-50 on a batch of 16 images, as the model's op tests call each convolution: a bfloat16 input
# [1, 1, N*H*W, C_in] in row-major layout, height-sharded in L1; LoFi, approximation on, a 16-bit accumulator.
# (H, W, C_in, C_out, kernel, stride, padding, activation)
RESNET50_CALLS = [
    (14, 14, 256, 256, 3, 1, 1, RELU),  # layer3, the 3x3 of a block
    (14, 14, 256, 1024, 1, 1, 0, None),  # layer3, the 1x1 that widens a block
    (28, 28, 128, 128, 3, 1, 1, RELU),  # layer2, the 3x3 of a block
    (14, 14, 1024, 256, 1, 1, 0, RELU),  # layer3, the 1x1 that narrows a block
    (7, 7, 512, 512, 3, 1, 1, RELU),  # layer4, the 3x3 of a block
    (56, 56, 64, 64, 3, 1, 1, RELU),  # layer1, the 3x3 of a block
    (115, 115, 16, 64, 4, 1, 0, RELU),  # the stem: its 7x7 with stride 2 folded into a 4x4 with stride 1
    (56, 56, 256, 512, 1, 2, 0, None),  # layer2, the downsample: 1x1 with stride 2
    (56, 56, 64, 256, 1, 1, 0, None),  # layer1, the 1x1 that widens a block
    (28, 28, 128, 512, 1, 1, 0, None),  # layer2, the 1x1 that widens a block
]

# YOLOv8l at 640 pixels, one image, as its op tests call each convolution: a bfloat16 input [1, H, W, C_in] in
# row-major layout from the host; a 3x3 window has a padding of 1; LoFi, a 16-bit accumulator.
# (H = W, C_in, C_out, kernel, stride)
YOLOV8L_CALLS = [
    (80, 256, 256, 3, 1),
    (80, 256, 64, 3, 1),  # the head
    (160, 320, 128, 1, 1),
    (40, 256, 256, 3, 1),
    (160, 128, 256, 3, 2),
    (80, 128, 128, 3, 1),
    (80, 1024, 256, 1, 1),
    (80, 256, 512, 3, 2),
    (40, 2048, 512, 1, 1),
    (40, 512, 256, 3, 1),  # the head
    (40, 512, 64, 3, 1),  # the head
    (80, 640, 256, 1, 1),
    (80, 768, 128, 1, 1),
    (80, 256, 256, 3, 2),
    (40, 512, 512, 3, 2),
    (40, 1280, 512, 1, 1),
    (160, 128, 64, 1, 1),
    (20, 512, 256, 3, 1),  # the head
    (20, 512, 64, 3, 1),  # the head
    (20, 256, 256, 3, 1),
    (40, 1024, 256, 1, 1),
    (20, 1280, 512, 1, 1),
]


def _values(n, h, w, c_in, c_out, kernel, seed=0):
    """(images [N, H, W, C_in], weight [C_out, C_in, k, k], bias [1, 1, 1, C_out]): bfloat16 values, standard normal."""
    torch.manual_seed(seed)
    images = torch.randn(n, h, w, c_in).to(torch.bfloat16)
    weight = torch.randn(c_out, c_in, kernel, kernel).to(torch.bfloat16)
    bias = torch.randn(1, 1, 1, c_out).to(torch.bfloat16)
    return images, weight, bias


def _reference(images, weight, bias, stride, padding, activation):
    """torch's convolution in float64, as the op shapes its output: [1, 1, N*H_out*W_out, C_out]."""
    out = torch.nn.functional.conv2d(
        images.double().permute(0, 3, 1, 2), weight.double(), bias.double().reshape(-1), stride=stride, padding=padding
    )
    if activation == RELU:
        out = torch.relu(out)
    n, c, h, w = out.shape
    return out.permute(0, 2, 3, 1).reshape(1, 1, n * h * w, c)


def _height_sharded_in_l1(rows, width, device):
    """`rows` rows dealt evenly to the largest number of the device's cores that divides them."""
    grid = device.compute_with_storage_grid_size()
    cores = next(n for n in range(min(grid.x * grid.y, rows), 0, -1) if rows % n == 0)
    return ttnn.create_sharded_memory_config(
        shape=(rows // cores, width),
        core_grid=ttnn.num_cores_to_corerangeset(cores, grid, row_wise=True),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _check(result, expected, h_out, w_out, c_out, pcc):
    """The three parts of a result: the output tensor, its two sizes, the prepared weight and bias."""
    out, sizes, (prepared_weight, prepared_bias) = result
    assert tuple(out.shape) == tuple(expected.shape)
    assert out.dtype == ttnn.bfloat16 and out.layout == ttnn.TILE_LAYOUT
    assert tuple(sizes) == (h_out, w_out)
    for prepared in (prepared_weight, prepared_bias):
        assert prepared.storage_type() == ttnn.StorageType.DEVICE and prepared.layout == ttnn.TILE_LAYOUT
        assert prepared.shape[-1] >= c_out
    assert_with_pcc(expected, ttnn.to_torch(out).double(), pcc)


@pytest.mark.parametrize(
    "h, w, c_in, c_out, kernel, stride, padding, activation",
    RESNET50_CALLS,
    ids=[f"{h}x{w}_{c_in}_to_{c_out}_{k}x{k}_s{s}" for h, w, c_in, c_out, k, s, _, _ in RESNET50_CALLS],
)
def test_conv2d_resnet50(device, h, w, c_in, c_out, kernel, stride, padding, activation):
    n = 16
    images, weight, bias = _values(n, h, w, c_in, c_out, kernel)
    rows = n * h * w
    result = conv2d(
        input_tensor=ttnn.from_torch(
            images.reshape(1, 1, rows, c_in),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=_height_sharded_in_l1(rows, c_in, device),
        ),
        weight_tensor=ttnn.from_torch(weight, dtype=ttnn.bfloat16),
        bias_tensor=ttnn.from_torch(bias, dtype=ttnn.bfloat16),
        device=device,
        in_channels=c_in,
        out_channels=c_out,
        batch_size=n,
        input_height=h,
        input_width=w,
        kernel_size=(kernel, kernel),
        stride=(stride, stride),
        padding=(padding, padding),
        dilation=(1, 1),
        groups=1,
        dtype=ttnn.bfloat16,
        conv_config=ttnn.Conv2dConfig(
            weights_dtype=ttnn.bfloat16,
            activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU) if activation == RELU else None,
            shard_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            reshard_if_not_optimal=True,
            deallocate_activation=True,
            reallocate_halo_output=activation != RELU,
            act_block_h_override=32,
        ),
        compute_config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=False, math_approx_mode=True
        ),
        return_output_dim=True,
        return_weights_and_bias=True,
    )
    h_out, w_out = (h + 2 * padding - kernel) // stride + 1, (w + 2 * padding - kernel) // stride + 1
    _check(result, _reference(images, weight, bias, stride, padding, activation), h_out, w_out, c_out, pcc=0.99)
    assert result[0].memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    assert result[0].memory_config().buffer_type == ttnn.BufferType.L1


@pytest.mark.parametrize(
    "side, c_in, c_out, kernel, stride",
    YOLOV8L_CALLS,
    ids=[f"{side}x{side}_{c_in}_to_{c_out}_{k}x{k}_s{s}" for side, c_in, c_out, k, s in YOLOV8L_CALLS],
)
def test_conv2d_yolov8l(device, side, c_in, c_out, kernel, stride):
    padding = 1 if kernel == 3 else 0
    images, weight, bias = _values(1, side, side, c_in, c_out, kernel)
    result = conv2d(
        input_tensor=ttnn.from_torch(images, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
        weight_tensor=ttnn.from_torch(weight, dtype=ttnn.bfloat16),
        bias_tensor=ttnn.from_torch(bias, dtype=ttnn.bfloat16),
        device=device,
        in_channels=c_in,
        out_channels=c_out,
        batch_size=1,
        input_height=side,
        input_width=side,
        kernel_size=(kernel, kernel),
        stride=(stride, stride),
        padding=(padding, padding),
        dilation=(1, 1),
        groups=1,
        dtype=ttnn.bfloat16,
        conv_config=ttnn.Conv2dConfig(weights_dtype=ttnn.bfloat16),
        compute_config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=False, math_approx_mode=False
        ),
        return_output_dim=True,
        return_weights_and_bias=True,
    )
    side_out = (side + 2 * padding - kernel) // stride + 1
    _check(result, _reference(images, weight, bias, stride, padding, None), side_out, side_out, c_out, pcc=0.98)


# One image at HiFi4, with a 32-bit and a 16-bit accumulator: a small call, ResNet-50 layer2's and layer1's 3x3, and
# layer3's downsample (1x1 with stride 2 from 512 to 1024 channels: the deepest sum of a 1x1).
# (H, W, C_in, C_out, kernel, stride, padding, activation)
ONE_IMAGE_CALLS = {
    "8x8_32_to_32_3x3": (8, 8, 32, 32, 3, 1, 1, None),
    "28x28_128_to_128_3x3": (28, 28, 128, 128, 3, 1, 1, RELU),
    "56x56_64_to_64_3x3": (56, 56, 64, 64, 3, 1, 1, RELU),
    "28x28_512_to_1024_1x1_s2": (28, 28, 512, 1024, 1, 2, 0, None),
}

# (PCC at least, relative RMS at most) at HiFi4 by `fp32_dest_acc_en`: a 16-bit accumulator rounds at every addition.
HIFI4_LIMITS = {True: (0.995, 0.04), False: (0.99, 0.13)}


@pytest.mark.parametrize("fp32_dest_acc_en", [True, False], ids=["fp32acc", "bf16acc"])
@pytest.mark.parametrize("call", list(ONE_IMAGE_CALLS))
def test_conv2d_one_image_hifi4(device, call, fp32_dest_acc_en):
    h, w, c_in, c_out, kernel, stride, padding, activation = ONE_IMAGE_CALLS[call]
    images, weight, bias = _values(1, h, w, c_in, c_out, kernel)
    out, sizes, _ = conv2d(
        input_tensor=ttnn.from_torch(
            images.reshape(1, 1, h * w, c_in),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=_height_sharded_in_l1(h * w, c_in, device),
        ),
        weight_tensor=ttnn.from_torch(weight, dtype=ttnn.bfloat16),
        bias_tensor=ttnn.from_torch(bias, dtype=ttnn.bfloat16),
        device=device,
        in_channels=c_in,
        out_channels=c_out,
        batch_size=1,
        input_height=h,
        input_width=w,
        kernel_size=(kernel, kernel),
        stride=(stride, stride),
        padding=(padding, padding),
        conv_config=(
            ttnn.Conv2dConfig(activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)) if activation == RELU else None
        ),
        compute_config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=fp32_dest_acc_en, math_approx_mode=False
        ),
        return_output_dim=True,
        return_weights_and_bias=True,
    )
    expected = _reference(images, weight, bias, stride, padding, activation)
    assert tuple(sizes) == ((h + 2 * padding - kernel) // stride + 1, (w + 2 * padding - kernel) // stride + 1)
    got = ttnn.to_torch(out).double()
    min_pcc, max_rms = HIFI4_LIMITS[fp32_dest_acc_en]
    assert_with_pcc(expected, got, min_pcc)
    relative_rms = ((got - expected).pow(2).mean().sqrt() / expected.std()).item()
    assert relative_rms <= max_rms, relative_rms
    # A uniform scale error keeps the PCC high: where the reference is away from zero, got / expected sits on 1.
    away_from_zero = expected.abs() > 0.1 * expected.abs().max()
    ratio = (got[away_from_zero] / expected[away_from_zero]).median().item()
    assert abs(ratio - 1.0) < 0.01, ratio


def _small_call(device, **changed):
    """The arguments of a small supported call, one image of 8 x 8 positions and 32 channels under a 3x3 window, with
    `changed` in place of what it names; and the values it was built from."""
    images, weight, bias = _values(1, 8, 8, 32, 32, 3)
    arguments = dict(
        input_tensor=ttnn.from_torch(
            images.reshape(1, 1, 64, 32), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
        ),
        weight_tensor=ttnn.from_torch(weight, dtype=ttnn.bfloat16),
        bias_tensor=ttnn.from_torch(bias, dtype=ttnn.bfloat16),
        device=device,
        in_channels=32,
        out_channels=32,
        batch_size=1,
        input_height=8,
        input_width=8,
        kernel_size=(3, 3),
        stride=(1, 1),
        padding=(1, 1),
        return_output_dim=True,
        return_weights_and_bias=True,
    )
    arguments.update(changed)
    return arguments, images, weight, bias


def test_conv2d_default_configs(device):
    """No conv config and no compute config: no activation, HiFi4 and a 32-bit accumulator."""
    arguments, images, weight, bias = _small_call(device)
    _check(conv2d(**arguments), _reference(images, weight, bias, 1, 1, None), 8, 8, 32, pcc=0.995)


def test_conv2d_refuses_malformed_calls(device, expect_error):
    with expect_error(ValueError, "stride must be at least 1"):
        conv2d(**_small_call(device, stride=(0, 0))[0])
    with expect_error(TypeError, "kernel_size must be a list or tuple of two ints"):
        conv2d(**_small_call(device, kernel_size=3)[0])
    with expect_error(ValueError, "groups=3 must divide"):
        conv2d(**_small_call(device, groups=3)[0])
    with expect_error(ValueError, "input_tensor is"):
        conv2d(**_small_call(device, input_height=7, input_width=9)[0])
    with expect_error(ValueError, "weight_tensor is"):
        conv2d(**_small_call(device, kernel_size=(1, 1), padding=(0, 0))[0])
    with expect_error(ValueError, "a host weight must be in row-major layout"):
        tiled = ttnn.from_torch(torch.zeros(32, 32, 3, 3), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        conv2d(**_small_call(device, weight_tensor=tiled)[0])


# (the property refused, what the call changes of a supported one): each call differs from it in that property only.
UNSUPPORTED_CALLS = [
    ("bias=False", {"bias_tensor": None}),
    ("dilate=", {"dilation": (2, 2), "padding": (2, 2)}),
    ("groups_mode=", {"groups": 32, "weight_tensor": (32, 1, 3, 3)}),
    ("return_output_dim=False", {"return_output_dim": False}),
    ("return_weights_and_bias=False", {"return_weights_and_bias": False}),
    ("activation=", {"conv_config": "silu"}),
    ("dtype_argument=", {"dtype": ttnn.float32}),
]


@pytest.mark.parametrize("refused, changed", UNSUPPORTED_CALLS, ids=[c[0].split("=")[0] for c in UNSUPPORTED_CALLS])
def test_conv2d_refuses_unsupported_calls(device, expect_error, refused, changed):
    """A well-formed call outside what the op supports is refused by name, before anything runs on the device."""
    changed = dict(changed)
    if "weight_tensor" in changed:
        changed["weight_tensor"] = ttnn.from_torch(torch.zeros(changed["weight_tensor"]), dtype=ttnn.bfloat16)
    if "conv_config" in changed:
        changed["conv_config"] = ttnn.Conv2dConfig(activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU))
    arguments, _, _, _ = _small_call(device, **changed)
    with expect_error(UnsupportedAxisValue, f"conv2d: {refused}"):
        conv2d(**arguments)
