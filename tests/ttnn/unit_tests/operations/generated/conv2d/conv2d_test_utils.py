# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""What the conv2d tests share: the torch reference of a convolution, the accuracy limits, where an input tensor
is put, the arguments of a call, and the calls ResNet-50 and YOLOv8l make."""

import math

import torch

import ttnn
from ttnn.operations._op_placement import memory_axes, on_host
from ttnn.operations.generated.conv2d import conv2d
from ttnn.operations.generated.conv2d.axes import config_fields, padding4

TILE = 32

# (PCC at least, relative RMS at most) of a bfloat16 result at HiFi4, by `fp32_dest_acc_en`. A 16-bit accumulator
# rounds at every addition, and an output element is a sum of up to 2304 products, so its limits are looser.
# The relative RMS is the RMS error over the reference's standard deviation: the tests draw zero-mean values.
TOLERANCE = {True: (0.995, 0.04), False: (0.99, 0.13)}

# The PCC the models' own op tests ask of their calls, which run at LoFi with a 16-bit accumulator.
RESNET_PCC = 0.99
YOLO_PCC = 0.98

_ACTIVATIONS = {
    "relu": torch.relu,
    "silu": torch.nn.functional.silu,
    "sigmoid": torch.sigmoid,
    "tanh": torch.tanh,
    "gelu": torch.nn.functional.gelu,
}


# ---------------------------------------------------------------------------
# The reference and the comparison
# ---------------------------------------------------------------------------


def torch_conv2d(images, weight, bias, stride, padding, dilation=(1, 1), groups=1, activation=None, pad_mode="zeros"):
    """The convolution in float64 with torch. `images` is `[N, H, W, C_in]`, `weight` `[C_out, C_in/groups, kH, kW]`,
    `bias` C_out values or None, `padding` (h, w) or (top, bottom, left, right), `activation` None or a name
    ("relu", "silu", ...). Returns `[1, 1, N*H_out*W_out, C_out]`, the shape of the op's output."""
    top, bottom, left, right = padding4(padding)
    x = images.double().permute(0, 3, 1, 2)
    if top or bottom or left or right:
        mode = "replicate" if pad_mode == "replicate" else "constant"
        x = torch.nn.functional.pad(x, (left, right, top, bottom), mode=mode)
    # One thread: these convolutions are small, and a thread per core is far slower on a host that is busy.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        out = torch.nn.functional.conv2d(
            x,
            weight.double(),
            None if bias is None else bias.double().reshape(-1),
            stride=tuple(stride),
            padding=0,
            dilation=tuple(dilation),
            groups=groups,
        )
    finally:
        torch.set_num_threads(threads)
    if activation is not None:
        out = _ACTIVATIONS[activation](out)
    n, c, h, w = out.shape
    return out.permute(0, 2, 3, 1).reshape(1, 1, n * h * w, c)


def pcc(a, b):
    """Pearson's correlation of two tensors' values."""
    return torch.corrcoef(torch.stack([a.double().flatten(), b.double().flatten()]))[0, 1].item()


def relative_rms(got, expected):
    """The RMS error over the reference's standard deviation."""
    return ((got.double() - expected).pow(2).mean().sqrt() / expected.std()).item()


def assert_close(got, expected, fp32_dest_acc_en):
    """A bfloat16 result against its reference at TOLERANCE."""
    min_pcc, max_rms = TOLERANCE[bool(fp32_dest_acc_en)]
    p, rms = pcc(got, expected), relative_rms(got, expected)
    assert p >= min_pcc and rms <= max_rms, f"pcc={p:.6f} rel_rms={rms:.5f}"


# ---------------------------------------------------------------------------
# Where an input tensor is put
# ---------------------------------------------------------------------------


def height_sharded_l1(shape, layout, device):
    """The memory config of a tensor of `shape` height-sharded in L1, sized the way tt-metal's model tests size
    one: every dimension but the last is flattened into rows, and the rows are dealt evenly to the largest number
    of the device's cores that divides them. In tile layout the rows are those of the padded shape and a shard
    holds whole tiles."""
    shape = [1] * (2 - len(shape)) + [int(d) for d in shape]
    tile = layout == ttnn.TILE_LAYOUT
    if tile:
        shape = shape[:-2] + [-(-shape[-2] // TILE) * TILE, -(-shape[-1] // TILE) * TILE]
    rows, width, step = math.prod(shape[:-1]), shape[-1], TILE if tile else 1
    grid = device.compute_with_storage_grid_size()
    most = max(1, min(grid.x * grid.y, rows))
    count = next(n for n in range(most, 0, -1) if rows % n == 0 and (rows // n) % step == 0)
    return ttnn.create_sharded_memory_config(
        shape=(rows // count, width),
        core_grid=ttnn.num_cores_to_corerangeset(count, grid, row_wise=True),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _height_shards(cores, shard_rows, width, device):
    grid = device.compute_with_storage_grid_size()
    spec = ttnn.ShardSpec(
        ttnn.num_cores_to_corerangeset(cores, grid, True), [shard_rows, width], ttnn.ShardOrientation.ROW_MAJOR
    )
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)


def height_sharded_l1_over(shards, rows, width, device):
    """The memory config of `rows` rows of `width` height-sharded in L1 over `shards` cores, the last shard short
    where `shards` does not divide the rows (so that shards cut image rows)."""
    return _height_shards(shards, -(-rows // shards), width, device)


def height_sharded_l1_by(shard_rows, rows, width, device):
    """The same in shards of `shard_rows` rows, on as many cores as that takes."""
    return _height_shards(-(-rows // shard_rows), shard_rows, width, device)


def put(x, where, device, layout=ttnn.ROW_MAJOR_LAYOUT):
    """The bfloat16 tensor of `x` where a test wants its input: "host" (a host tensor), "DRAM" or "L1"
    (interleaved), "L1/height" (height-sharded in L1 as `height_sharded_l1` sizes it) or "L1/<n>" (height-sharded
    in L1 over n cores, a row-major tensor of rank 4) or "L1/rows=<r>" (the same in shards of r rows)."""
    if where == "host":
        return ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout)
    if where == "L1/height":
        config = height_sharded_l1(tuple(x.shape), layout, device)
    elif where.startswith("L1/rows="):
        config = height_sharded_l1_by(int(where.split("=")[1]), x.shape[2], x.shape[3], device)
    elif where.startswith("L1/"):
        config = height_sharded_l1_over(int(where.split("/")[1]), x.shape[2], x.shape[3], device)
    else:
        config = {"DRAM": ttnn.DRAM_MEMORY_CONFIG, "L1": ttnn.L1_MEMORY_CONFIG}[where]
    return ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=config)


# ---------------------------------------------------------------------------
# The arguments of a call
# ---------------------------------------------------------------------------


def random_values(n, h, w, c_in, c_out, kernel, *, nhwc=False, weight_scale=1.0, seed=0):
    """(input, weight, bias) of a convolution as torch tensors holding bfloat16 values, drawn standard normal in
    that order from `seed`. The input is `[1, 1, N*H*W, C_in]`, or `[N, H, W, C_in]` with `nhwc`."""
    torch.manual_seed(seed)
    x = torch.randn((n, h, w, c_in) if nhwc else (1, 1, n * h * w, c_in)).to(torch.bfloat16)
    weight = (torch.randn(c_out, c_in, *kernel) * weight_scale).to(torch.bfloat16)
    bias = torch.randn(1, 1, 1, c_out).to(torch.bfloat16)
    return x, weight, bias


def compute_config(fp32_dest_acc_en, math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False):
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=math_fidelity, fp32_dest_acc_en=fp32_dest_acc_en, math_approx_mode=math_approx_mode
    )


def relu_config(**fields):
    """A `Conv2dConfig` with a fused ReLU."""
    return ttnn.Conv2dConfig(activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU), **fields)


def call_arguments(
    device,
    input_tensor,
    weight,
    bias,
    n,
    h,
    w,
    stride=(1, 1),
    padding=(0, 0),
    *,
    conv_config=None,
    compute_config=None,
    dtype=None,
):
    """Every argument of a conv2d call, by keyword, as the op's `_run` and the plan rule take them. `weight` is the
    torch tensor `[C_out, C_in, kH, kW]` and `bias` `[1, 1, 1, C_out]` or None; both are passed as bfloat16 host
    tensors. The call asks for the output's sizes and for the prepared weight and bias."""
    c_out, c_in, kh, kw = weight.shape
    return dict(
        input_tensor=input_tensor,
        weight_tensor=ttnn.from_torch(weight, dtype=ttnn.bfloat16),
        device=device,
        in_channels=c_in,
        out_channels=c_out,
        batch_size=n,
        input_height=h,
        input_width=w,
        kernel_size=(kh, kw),
        stride=tuple(stride),
        padding=tuple(padding),
        dilation=(1, 1),
        groups=1,
        dtype=dtype,
        bias_tensor=None if bias is None else ttnn.from_torch(bias, dtype=ttnn.bfloat16),
        conv_config=conv_config,
        compute_config=compute_config,
        memory_config=None,
        slice_config=None,
        return_output_dim=True,
        return_weights_and_bias=True,
    )


def expected_of(arguments, x, weight, bias):
    """The reference of a call built by `call_arguments` from the torch tensors it was built from."""
    fields = config_fields(arguments["conv_config"])
    n, h, w = arguments["batch_size"], arguments["input_height"], arguments["input_width"]
    return torch_conv2d(
        x.double().reshape(n, h, w, -1),
        weight,
        bias,
        arguments["stride"],
        arguments["padding"],
        arguments["dilation"],
        arguments["groups"],
        fields["activation"],
    )


# ---------------------------------------------------------------------------
# The calls the models make
# ---------------------------------------------------------------------------


def resnet_call(
    device,
    h,
    w,
    c_in,
    c_out,
    kernel,
    stride=(1, 1),
    padding=(0, 0),
    activation="relu",
    n=16,
    *,
    layout=ttnn.ROW_MAJOR_LAYOUT,
    seed=0,
    **config,
):
    """A convolution of ResNet-50 as the model's op tests call it, on a batch of `n` images (the model runs with
    16): a bfloat16 input `[1, 1, N*H*W, C_in]` height-sharded in L1, bfloat16 weight and bias on the host, the
    model's `Conv2dConfig` (with a ReLU for the convolutions inside a block, without one for a downsample or the
    1x1 that widens a block) and its compute config (LoFi, approximation on, a 16-bit accumulator).
    `config` overrides fields of the `Conv2dConfig`. Returns `(arguments, input, weight, bias)`, the last three as
    torch tensors. The call frees its input (`deallocate_activation`): build it anew for every call."""
    x, weight, bias = random_values(n, h, w, c_in, c_out, kernel, seed=seed)
    fields = dict(
        weights_dtype=ttnn.bfloat16,
        activation=None if activation is None else ttnn.UnaryWithParam(getattr(ttnn.UnaryOpType, activation.upper())),
        shard_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        reshard_if_not_optimal=True,
        deallocate_activation=True,
        reallocate_halo_output=activation != "relu",
        act_block_h_override=32,
    )
    fields.update(config)
    arguments = call_arguments(
        device,
        put(x, "L1/height", device, layout),
        weight,
        bias,
        n,
        h,
        w,
        stride,
        padding,
        conv_config=ttnn.Conv2dConfig(**fields),
        compute_config=compute_config(False, ttnn.MathFidelity.LoFi, True),
        dtype=ttnn.bfloat16,
    )
    return arguments, x, weight, bias


def yolo_call(
    device, h, w, c_in, c_out, kernel, stride=1, *, n=1, padding=None, activation=None, fp32_dest_acc_en=False, seed=0
):
    """A convolution of YOLOv8l as its op tests call it: a bfloat16 input `[N, H, W, C_in]` on the host, a
    `kernel` x `kernel` window (3 with a padding of 1, or 1 with none, unless `padding` says otherwise) at `stride`,
    bfloat16 weight and bias on the host, a `Conv2dConfig` that states the weights' dtype and leaves the sharding to
    the op, and the tests' compute config (LoFi, a 16-bit accumulator). Returns `(arguments, input, weight, bias)`,
    the last three as torch tensors."""
    x, weight, bias = random_values(n, h, w, c_in, c_out, (kernel, kernel), nhwc=True, seed=seed)
    if padding is None:
        padding = 1 if kernel == 3 else 0
    fields = {"weights_dtype": ttnn.bfloat16}
    if activation is not None:
        fields["activation"] = ttnn.UnaryWithParam(getattr(ttnn.UnaryOpType, activation.upper()))
    arguments = call_arguments(
        device,
        put(x, "host", device),
        weight,
        bias,
        n,
        h,
        w,
        (stride, stride),
        (padding, padding),
        conv_config=ttnn.Conv2dConfig(**fields),
        compute_config=compute_config(fp32_dest_acc_en, ttnn.MathFidelity.LoFi, False),
        dtype=ttnn.bfloat16,
    )
    return arguments, x, weight, bias


def check_model_call(arguments, x, weight, bias, min_pcc):
    """Make a model's call through the public entry point and check everything it returns against what the call
    asks for: the output tensor's shape, dtype, layout, placement and values (a PCC of `min_pcc` against the torch
    reference), the output's two sizes, and the prepared weight and bias (on the device, in tile layout,
    interleaved in DRAM, at least as wide as the output channels). Returns the output tensor."""
    from_host = on_host(arguments["input_tensor"])  # read before the call: a model's call may free its input
    out, sizes, (prepared_weight, prepared_bias) = conv2d(**arguments)
    expected = expected_of(arguments, x, weight, bias)
    c_out = arguments["out_channels"]
    assert tuple(out.shape) == tuple(expected.shape)
    assert out.dtype == ttnn.bfloat16 and out.layout == ttnn.TILE_LAYOUT

    # A height-sharded input in L1 gives a height-sharded output in L1; an input from the host goes through DRAM,
    # and so does the output unless the convolution is one matrix product of the input's rows (1x1, stride 1).
    kernel, stride, padding = arguments["kernel_size"], arguments["stride"], padding4(arguments["padding"])
    is_matmul = tuple(kernel) == (1, 1) and tuple(stride) == (1, 1) and not any(padding)
    placed = memory_axes(out)
    if not from_host:
        assert placed == {"memory_config": "L1", "sharding": "height"}, placed
    elif not is_matmul:
        assert placed == {"memory_config": "DRAM", "sharding": "interleaved"}, placed

    h_out = (arguments["input_height"] + padding[0] + padding[1] - kernel[0]) // stride[0] + 1
    w_out = (arguments["input_width"] + padding[2] + padding[3] - kernel[1]) // stride[1] + 1
    assert tuple(sizes) == (h_out, w_out) and all(type(s) is int for s in sizes), sizes

    for prepared in (prepared_weight, prepared_bias):
        assert not on_host(prepared)
        assert prepared.dtype == ttnn.bfloat16 and prepared.layout == ttnn.TILE_LAYOUT
        assert memory_axes(prepared) == {"memory_config": "DRAM", "sharding": "interleaved"}, memory_axes(prepared)
        assert int(prepared.shape[-1]) >= c_out
    assert len(prepared_weight.shape) == 4 and tuple(prepared_weight.shape)[:2] == (1, 1)

    got = ttnn.to_torch(out).double()
    assert torch.isfinite(got).all()
    p = pcc(got, expected)
    assert p >= min_pcc, f"pcc={p:.6f}"
    return out
