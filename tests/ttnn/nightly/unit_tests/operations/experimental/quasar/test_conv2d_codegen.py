# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The codegen route of ttnn.experimental.quasar.conv2d: which calls go to the codegen path, that its planner decides
the recorded plan of each model call (EXPECTED_PLANS, at the end), and that a routed call gives the convolution
(against torch, the same output on every call)."""

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import is_quasar

# --- The torch reference of a convolution, the accuracy limits, where an input tensor is put, the arguments of a
# call, and the calls ResNet-50 and YOLOv8l make ---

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


def padding4(padding):
    """`padding` as (top, bottom, left, right): `(ph, pw)` is `(ph, ph, pw, pw)`."""
    padding = tuple(int(p) for p in padding)
    return (padding[0], padding[0], padding[1], padding[1]) if len(padding) == 2 else padding


def activation_name(conv_config):
    """The fused activation of a `Conv2dConfig` (or None) as the name `torch_conv2d` takes: None or "relu", ..."""
    activation = None if conv_config is None else conv_config.activation
    if activation is None:
        return None
    return str(getattr(activation.op_type, "name", activation.op_type)).rsplit(".", 1)[-1].lower()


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


def height_sharded_l1_by(shard_rows, rows, width, device, cores=None):
    """The same in shards of `shard_rows` rows, on as many cores as that takes, or on `cores` cores, the last of which
    then hold no rows."""
    return _height_shards(cores or -(-rows // shard_rows), shard_rows, width, device)


def put(x, where, device, layout=ttnn.ROW_MAJOR_LAYOUT):
    """The bfloat16 tensor of `x` where a test wants its input: "host" (a host tensor), "DRAM" or "L1"
    (interleaved), "L1/height" (height-sharded in L1 as `height_sharded_l1` sizes it) or "L1/<n>" (height-sharded
    in L1 over n cores, a row-major tensor of rank 4), "L1/rows=<r>" (the same in shards of r rows) or
    "L1/rows=<r>/<n>" (in shards of r rows on n cores, more than the rows fill)."""
    if where == "host":
        return ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout)
    if where == "L1/height":
        config = height_sharded_l1(tuple(x.shape), layout, device)
    elif where.startswith("L1/rows="):
        shard_rows, *cores = (int(v) for v in where.split("=")[1].split("/"))
        config = height_sharded_l1_by(shard_rows, x.shape[2], x.shape[3], device, *cores)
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
    """Every argument of a conv2d call, by keyword, as ttnn.experimental.quasar.conv2d takes them. `weight` is the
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
    n, h, w = arguments["batch_size"], arguments["input_height"], arguments["input_width"]
    return torch_conv2d(
        x.double().reshape(n, h, w, -1),
        weight,
        bias,
        arguments["stride"],
        arguments["padding"],
        arguments["dilation"],
        arguments["groups"],
        activation_name(arguments["conv_config"]),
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
    where="L1/height",
    weight_scale=1.0,
    seed=0,
    **config,
):
    """A convolution of ResNet-50 as the model's op tests call it, on a batch of `n` images (the model runs with
    16): a bfloat16 input `[1, 1, N*H*W, C_in]` height-sharded in L1, bfloat16 weight and bias on the host, the
    model's `Conv2dConfig` (with a ReLU for the convolutions inside a block, without one for a downsample or the
    1x1 that widens a block) and its compute config (LoFi, approximation on, a 16-bit accumulator).
    `layout` and `where` (as `put` takes it) place the input otherwise; `config` overrides fields of the
    `Conv2dConfig`; `weight_scale` scales the weight's values (the bias stays standard normal). Returns
    `(arguments, input, weight, bias)`, the last three as torch tensors. The call frees its input
    (`deallocate_activation`) unless `config` says otherwise: build it anew for every call."""
    x, weight, bias = random_values(n, h, w, c_in, c_out, kernel, weight_scale=weight_scale, seed=seed)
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
        put(x, where, device, layout),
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
    device,
    h,
    w,
    c_in,
    c_out,
    kernel,
    stride=1,
    *,
    n=1,
    padding=None,
    activation=None,
    fp32_dest_acc_en=False,
    weight_scale=1.0,
    shard_layout=None,
    seed=0,
):
    """A convolution of YOLOv8l as its op tests call it: a bfloat16 input `[N, H, W, C_in]` on the host, a
    `kernel` x `kernel` window (3 with a padding of 1, or 1 with none, unless `padding` says otherwise) at `stride`,
    bfloat16 weight and bias on the host, a `Conv2dConfig` that states the weights' dtype and leaves the sharding to
    the op (or asks for `shard_layout`), and the tests' compute config (LoFi, a 16-bit accumulator). `weight_scale`
    scales the weight's values (the bias stays standard normal). Returns `(arguments, input, weight, bias)`, the last
    three as torch tensors."""
    x, weight, bias = random_values(
        n, h, w, c_in, c_out, (kernel, kernel), nhwc=True, weight_scale=weight_scale, seed=seed
    )
    if padding is None:
        padding = 1 if kernel == 3 else 0
    fields = {"weights_dtype": ttnn.bfloat16}
    if shard_layout is not None:
        fields["shard_layout"] = shard_layout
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


# --- The tests ---

pytestmark = pytest.mark.use_module_device({"l1_small_size": 24576})

# The codegen path is validated on Quasar alone: on Wormhole and Blackhole the route leaves every call to the native op.
quasar_only = pytest.mark.skipif(not is_quasar(), reason="the codegen path runs on Quasar only")

_QUASAR = ttnn._ttnn.operations.experimental.quasar
force_native = _QUASAR.conv2d_force_native
force_codegen = _QUASAR.conv2d_force_codegen
codegen_route = _QUASAR.conv2d_codegen_route

# The designs, by the names of their plan classes (the route's query names a design so).
_DESIGNS = {
    "Plan": "Base",
    "NeoChannelsPlan": "NeoChannels",
    "KsplitPlan": "Ksplit",
    "PlanesPlan": "Planes",
    "PadPlan": "Pad",
    "LanesPlan": "Lanes",
    "SpansPlan": "Spans",
    "ColumnsPlan": "Columns",
    None: "Native",  # a call in the route's scope that no design has a plan for
}
# Why the route leaves a call to the native op whose plan would pack the output into other shards than the native op
# returns it in (the route query's `plan_refusal`).
NOT_THE_NATIVE_OPS_SHARDS = "the plan's output shards are not the native op's"
# Why the route leaves a call to the native op for which no plan of the base design fits a core's L1.
NO_PLAN_FITS = "no WS2D plan fits"


def _resnet(h, w, c_in, c_out, kernel, stride=(1, 1), padding=(0, 0), activation="relu", n=16, **fields):
    return lambda device, seed=0: resnet_call(
        device, h, w, c_in, c_out, kernel, stride, padding, activation, n, seed=seed, **fields
    )


def _yolo(side, c_in, c_out, kernel, stride=1, width=None, shard_layout=None):
    return lambda device, seed=0: yolo_call(
        device, side, width or side, c_in, c_out, kernel, stride, shard_layout=shard_layout, seed=seed
    )


# A matrix product from the host stores its output to DRAM, as the native op's, unless the call asks for a shard
# layout: height shards in L1 (the base design, NEO_CHANNELS) or block shards in L1 (the native op's: no plan packs
# the native op's blocks).
HEIGHT = ttnn.TensorMemoryLayout.HEIGHT_SHARDED
BLOCK = ttnn.TensorMemoryLayout.BLOCK_SHARDED


def _planes(h, w, c_in, c_out, **fields):
    """A 3x3 call from the host as YOLOv8's, of a size that gives the PLANES dealing of tile-rows a shape to test."""
    return lambda device, seed=0: yolo_call(device, h, w, c_in, c_out, 3, seed=seed, **fields)


# The weight's scale of the NEO_CHANNELS calls of two N groups: over their hundreds of input channels the sums are then
# no larger than the bias, so an N group whose channel tiles lack the bias (or have the other group's) fails the
# comparison.
N_GROUPS_WEIGHT_SCALE = 1.0 / 16.0


def _model_input(shard_rows, cores=None, **fields):
    """Where ResNet-50's graph puts the input of a block's convolution at batch 16 once the convolution before it runs
    on the codegen path: in tile layout, in that convolution's output shards of `shard_rows` rows (on `cores` cores
    where those are more than the rows fill). With the field of the model's `Conv2dConfig` that differs from the op
    tests' (no resharding) and `fields`."""
    where = f"L1/rows={shard_rows}" + (f"/{cores}" if cores else "")
    return dict(layout=ttnn.TILE_LAYOUT, where=where, reshard_if_not_optimal=False, **fields)


# The fields of the model's `Conv2dConfig` for a block's first convolution: its input is the block's residual.
KEPT_RESIDUAL = dict(deallocate_activation=False, reallocate_halo_output=True)


def _stem_model(**fields):
    """ResNet-50's first convolution as the model calls it at batch 16: the fold's output, row-major in the 32
    shards of 6,613 sticks the model asks the fold for, and the model's `Conv2dConfig` (no resharding, no block
    height)."""
    return _resnet(
        115,
        115,
        16,
        64,
        (4, 4),
        where="L1/32",
        reshard_if_not_optimal=False,
        reallocate_halo_output=True,
        act_block_h_override=0,
        **fields,
    )


def _native_weights(builder):
    """The call of `builder` with the weight and bias the native op prepared for it: what the model passes from its
    second forward on, having kept what its first forward's call returned (from the native op here; the route
    returns the same tensors for the model's float32 host weights). They are prepared once a seed and kept, as the
    model keeps them."""
    prepared = {}

    def build_native(device, seed=0):
        if seed not in prepared or not all(t.is_allocated() for t in prepared[seed]):
            arguments, *_ = builder(device, seed)
            arguments["compute_config"] = device_config(device, arguments["compute_config"])
            output, _, weights = force_native(**arguments)
            ttnn.deallocate(output)
            free_input(arguments)
            prepared[seed] = tuple(weights)
        arguments, x, weight, bias = builder(device, seed)
        arguments["weight_tensor"], arguments["bias_tensor"] = prepared[seed]
        return arguments, x, weight, bias

    return build_native


# The models' calls: (builder, the design the route's planner gives them).
CASES = {
    "resnet50_layer2_conv2_full": (
        _resnet(28, 28, 128, 128, (3, 3), (1, 1), (1, 1), n=1, act_block_h_override=0),
        "Pad",
    ),
    "resnet50_layer3_conv2_full": (_resnet(14, 14, 256, 256, (3, 3), (1, 1), (1, 1), n=1), "Base"),
    "resnet50_layer3_conv3_full": (
        _resnet(14, 14, 256, 1024, (1, 1), activation=None, n=1, weight_scale=N_GROUPS_WEIGHT_SCALE),
        "NeoChannels",
    ),
    "resnet50_layer3_conv1_full": (
        _resnet(14, 14, 1024, 256, (1, 1), n=1, weight_scale=N_GROUPS_WEIGHT_SCALE),
        "NeoChannels",
    ),
    "resnet50_layer4_conv2_b16": (_resnet(7, 7, 512, 512, (3, 3), (1, 1), (1, 1)), "Base"),
    # The folded stem as the op tests call it: its input in 25 shards, the output in the native op's 32. SPANS with
    # every cluster's input rows staged from the shards that hold them.
    "resnet50_stem_folded_b16": (_resnet(115, 115, 16, 64, (4, 4)), "Spans"),
    "resnet50_layer2_downsample_b16": (_resnet(56, 56, 256, 512, (1, 1), (2, 2), activation=None), "Base"),
    "yolov8l_1x1_320_128_160": (_yolo(160, 320, 128, 1), "Planes"),
    "yolov8l_1x1_768_128_80": (_yolo(80, 768, 128, 1), "Planes"),
    "yolov8l_1x1_128_64_160": (_yolo(160, 128, 64, 1), "Base"),
    "yolov8l_3x3s2_512_512_40": (_yolo(40, 512, 512, 3, 2), "Base"),
    "yolov8l_1x1_1280_512_20": (_yolo(20, 1280, 512, 1), "Planes"),
    "resnet50_layer3_conv2_b16": (_resnet(14, 14, 256, 256, (3, 3), (1, 1), (1, 1)), "Pad"),
    "resnet50_layer2_conv2_b16": (_resnet(28, 28, 128, 128, (3, 3), (1, 1), (1, 1), act_block_h_override=0), "Pad"),
    "resnet50_layer1_conv2_b16": (_resnet(56, 56, 64, 64, (3, 3), (1, 1), (1, 1)), "Pad"),
    "resnet50_layer3_conv3_b16": (
        _resnet(14, 14, 256, 1024, (1, 1), activation=None, weight_scale=N_GROUPS_WEIGHT_SCALE),
        "NeoChannels",
    ),
    "resnet50_layer3_conv1_b16": (_resnet(14, 14, 1024, 256, (1, 1)), "NeoChannels"),
    "resnet50_layer1_conv3_b16": (_resnet(56, 56, 64, 256, (1, 1), activation=None), "Lanes"),
    "resnet50_layer2_conv3_b16": (_resnet(28, 28, 128, 512, (1, 1), activation=None), "NeoChannels"),
    # The calls above as the model's graph makes them, where its op tests' form is those cases: the input is the
    # output of the convolution before it, in tile layout and in that output's shards, and the model's `Conv2dConfig`
    # leaves the resharding alone (and the block height, but for the 3x3). A block's first convolution takes the
    # block's residual, which the call keeps. The stem's input is the fold's output, row-major over every cluster,
    # and its weight the one the native op prepared: its shards are where the output's go, and the window is unpacked
    # in place (SPANS in place).
    "resnet50_stem_folded_b16_model": (_native_weights(_stem_model()), "Spans"),
    "resnet50_layer3_conv2_b16_model": (_resnet(14, 14, 256, 256, (3, 3), (1, 1), (1, 1), **_model_input(128)), "Pad"),
    # Layers 1 and 2 with the input in the native op's shards (32 of 49 tile-rows; 31 of 13, the last of them holding
    # 2), where the model's graph has it: every convolution returns those. Layer 3's (25 of 4) are the native op's too.
    "resnet50_layer1_conv2_b16_model_32x49": (
        _resnet(56, 56, 64, 64, (3, 3), (1, 1), (1, 1), **_model_input(1568)),
        "Pad",
    ),
    "resnet50_layer2_conv2_b16_model_31x13": (
        _resnet(28, 28, 128, 128, (3, 3), (1, 1), (1, 1), **_model_input(416)),
        "Pad",
    ),
    "resnet50_layer3_conv1_b16_model": (
        _resnet(
            14,
            14,
            1024,
            256,
            (1, 1),
            **_model_input(128, act_block_h_override=0),
            deallocate_activation=False,
            reallocate_halo_output=True,
        ),
        "Lanes",
    ),
    "resnet50_layer3_conv3_b16_model": (
        _resnet(
            14,
            14,
            256,
            1024,
            (1, 1),
            activation=None,
            **_model_input(128, act_block_h_override=0),
            weight_scale=N_GROUPS_WEIGHT_SCALE,
        ),
        "Lanes",
    ),
    # The first 1x1 of layer 4's first block: it narrows the block's residual, which the call keeps. Its input lies
    # in the shards of the widening 1x1 before it.
    "resnet50_layer4_m1_conv1_b16_model": (
        _resnet(14, 14, 1024, 512, (1, 1), **_model_input(128, act_block_h_override=0), **KEPT_RESIDUAL),
        "Lanes",
    ),
    # Layer 4's 1x1 calls on its 7x7 maps: 25 tile-rows (the last one half full), one a shard, as the 3x3 before
    # them leaves them on the native op; the first one narrows the block's residual.
    "resnet50_layer4_conv1_b16_model": (
        _resnet(7, 7, 2048, 512, (1, 1), **_model_input(32, act_block_h_override=0), **KEPT_RESIDUAL),
        "Lanes",
    ),
    "resnet50_layer4_conv3_b16_model": (
        _resnet(
            7,
            7,
            512,
            2048,
            (1, 1),
            activation=None,
            weight_scale=N_GROUPS_WEIGHT_SCALE,
            **_model_input(32, act_block_h_override=0),
        ),
        "Lanes",
    ),
    # The 1x1 calls of layers 1 and 2 on the shards the native op returns, where the model's graph has their inputs:
    # layer 1's tensors in 32 shards of 49 tile-rows, layer 2's in 31 shards of 13 (the last one holds two). A block's
    # first 1x1 narrows the block's residual, which the call keeps; the first 1x1 of layer 3 asks for the optimal
    # grid, which its input is on. Layer 1's and layer 2's first 1x1 have fewer output channel tiles than two a NEO of
    # each lane: their weights are scaled so that a bias tile at the wrong accumulators fails the comparison.
    "resnet50_layer1_conv1_b16_model_native": (
        _resnet(
            56,
            56,
            256,
            64,
            (1, 1),
            weight_scale=N_GROUPS_WEIGHT_SCALE,
            **_model_input(1568, act_block_h_override=0),
            **KEPT_RESIDUAL,
        ),
        "Lanes",
    ),
    "resnet50_layer1_conv3_b16_model_native": (
        _resnet(56, 56, 64, 256, (1, 1), activation=None, **_model_input(1568, act_block_h_override=0)),
        "Lanes",
    ),
    "resnet50_layer2_m1_conv1_b16_model_native": (
        _resnet(
            56,
            56,
            256,
            128,
            (1, 1),
            weight_scale=N_GROUPS_WEIGHT_SCALE,
            **_model_input(1568, act_block_h_override=0),
            **KEPT_RESIDUAL,
        ),
        "Lanes",
    ),
    "resnet50_layer2_conv1_b16_model_native": (
        _resnet(
            28,
            28,
            512,
            128,
            (1, 1),
            weight_scale=N_GROUPS_WEIGHT_SCALE,
            **_model_input(416, act_block_h_override=0),
            **KEPT_RESIDUAL,
        ),
        "Lanes",
    ),
    "resnet50_layer2_conv3_b16_model_native": (
        _resnet(28, 28, 128, 512, (1, 1), activation=None, **_model_input(416, act_block_h_override=0)),
        "Lanes",
    ),
    "resnet50_layer3_m1_conv1_b16_model_native": (
        _resnet(
            28,
            28,
            512,
            256,
            (1, 1),
            **{**_model_input(416, act_block_h_override=0), "reshard_if_not_optimal": True},
            **KEPT_RESIDUAL,
        ),
        "Lanes",
    ),
    # The model's other calls on the forms its forward gives them. Its first 1x1 takes the pool's output, row-major
    # over every cluster, which the block keeps as its residual; the first module's downsample takes the same tensor
    # and gives it up. A strided 3x3 takes the output of its layer's first 1x1; the native op returns a strided
    # call's output on its input's cores, so layer 2's 392 tile-rows come on 32 cores in shards of 13, the last shard
    # without rows, and the widening 1x1 after it takes them so. Layer 3's strided 3x3 has the one Conv2dConfig of
    # these that reshards. A LanesPlan takes the strided 3x3 calls at stride 2, as it takes the downsamples below.
    # Layer 4's 3x3 takes 25 shards of one tile-row.
    "resnet50_layer1_m1_conv1_b16_model": (
        _resnet(56, 56, 64, 64, (1, 1), reshard_if_not_optimal=False, act_block_h_override=0, **KEPT_RESIDUAL),
        "Lanes",
    ),
    "resnet50_layer1_m1_downsample_b16_model": (
        _resnet(56, 56, 64, 256, (1, 1), activation=None, reshard_if_not_optimal=False),
        "Lanes",
    ),
    "resnet50_layer2_m1_conv2_b16_model": (
        _resnet(56, 56, 128, 128, (3, 3), (2, 2), (1, 1), **_model_input(1568)),
        "Lanes",
    ),
    "resnet50_layer2_m1_conv3_b16_model": (
        _resnet(28, 28, 128, 512, (1, 1), activation=None, **_model_input(416, cores=32, act_block_h_override=0)),
        "Lanes",
    ),
    "resnet50_layer3_m1_conv2_b16_model": (
        _resnet(28, 28, 256, 256, (3, 3), (2, 2), (1, 1), **{**_model_input(416), "reshard_if_not_optimal": True}),
        "Lanes",
    ),
    "resnet50_layer4_conv2_b16_model": (
        _resnet(7, 7, 512, 512, (3, 3), (1, 1), (1, 1), **_model_input(32)),
        "Columns",
    ),
    # The 1x1 at stride 2 beside the first block of layers 2 and 3 (the downsample) as the model's graph makes it: on
    # the block's residual in tile layout, in the shards the layer before leaves it in (layer 1's 32 shards of 49
    # tile-rows; layer 2's 31 shards of 13, the last of them holding two), which the call frees; layer 3's with the
    # resharding its Conv2dConfig asks for. Their output is in other shards than their input, so a LanesPlan takes
    # them at stride 2: it gathers each core's sticks from the cores that hold them.
    "resnet50_layer2_m1_downsample_b16_model": (
        _resnet(56, 56, 256, 512, (1, 1), (2, 2), activation=None, **_model_input(1568)),
        "Lanes",
    ),
    "resnet50_layer3_m1_downsample_b16_model": (
        _resnet(
            28,
            28,
            512,
            1024,
            (1, 1),
            (2, 2),
            activation=None,
            **{**_model_input(416), "reshard_if_not_optimal": True},
        ),
        "Lanes",
    ),
    # Layer 4's, where the weights are more than a core's L1 (the native op cannot make the call at all): the
    # ColumnsPlan at stride 2, the output's channel tiles dealt to the grid's columns in four sweeps a NEO.
    "resnet50_layer4_m1_downsample_b16_model": (
        _resnet(
            14, 14, 1024, 2048, (1, 1), (2, 2), activation=None, **{**_model_input(128), "reshard_if_not_optimal": True}
        ),
        "Columns",
    ),
    # The same convolution at batch 4: seven shards of the input, two tile-rows of the output a part, so a core's band
    # is less than a group of its column's stream and the plan relays the stream down its columns.
    "columns_s2_relay_1x1_1024_2048_14_b4": (
        _resnet(
            14,
            14,
            1024,
            2048,
            (1, 1),
            (2, 2),
            activation=None,
            n=4,
            **{**_model_input(128), "reshard_if_not_optimal": True},
        ),
        "Columns",
    ),
    # Layer 4's 3x3 at stride 2 as the model's graph makes it: on the block's first 1x1's output in tile layout, in
    # layer 3's shards of four tile-rows, which the call frees, with the resharding its Conv2dConfig asks for. Its
    # weights are more than a core's L1 as well: the ColumnsPlan with its 3x3 window at stride 2, four parity bands
    # of the input on the padded output grid that come down a chain along each grid row.
    "resnet50_layer4_m1_conv2_b16_model": (
        _resnet(
            14,
            14,
            512,
            512,
            (3, 3),
            (2, 2),
            (1, 1),
            **{**_model_input(128, act_block_h_override=0), "reshard_if_not_optimal": True},
        ),
        "Columns",
    ),
    "yolov8l_3x3_256_256_80": (_yolo(80, 256, 256, 3), "Planes"),
    "yolov8l_3x3_256_64_80": (_yolo(80, 256, 64, 3), "Planes"),
    "yolov8l_3x3_256_256_40": (_yolo(40, 256, 256, 3), "Planes"),
    "yolov8l_3x3s2_128_256_160": (_yolo(160, 128, 256, 3, 2), "Planes"),
    "yolov8l_3x3_128_128_80": (_yolo(80, 128, 128, 3), "Planes"),
    "yolov8l_1x1_1024_256_80": (_yolo(80, 1024, 256, 1), "Planes"),
    "yolov8l_3x3s2_256_512_80": (_yolo(80, 256, 512, 3, 2), "Planes"),
    "yolov8l_1x1_2048_512_40": (_yolo(40, 2048, 512, 1), "Planes"),
    "yolov8l_3x3_512_256_40": (_yolo(40, 512, 256, 3), "Planes"),
    "yolov8l_3x3_512_64_40": (_yolo(40, 512, 64, 3), "Planes"),
    "yolov8l_1x1_640_256_80": (_yolo(80, 640, 256, 1), "Planes"),
    "yolov8l_3x3s2_256_256_80": (_yolo(80, 256, 256, 3, 2), "Planes"),
    "yolov8l_1x1_1280_512_40": (_yolo(40, 1280, 512, 1), "Planes"),
    "yolov8l_3x3_512_256_20": (_yolo(20, 512, 256, 3), "Planes"),
    "yolov8l_3x3_512_64_20": (_yolo(20, 512, 64, 3), "Planes"),
    "yolov8l_3x3_256_256_20": (_yolo(20, 256, 256, 3), "Planes"),
    "yolov8l_1x1_1024_256_40": (_yolo(40, 1024, 256, 1), "Planes"),
    # YOLOv8l's matrix products asking for height shards in L1,
    "yolov8l_1x1_1024_256_80_height": (_yolo(80, 1024, 256, 1, shard_layout=HEIGHT), "NeoChannels"),
    "yolov8l_1x1_640_256_80_height": (_yolo(80, 640, 256, 1, shard_layout=HEIGHT), "NeoChannels"),
    "yolov8l_1x1_768_128_80_height": (_yolo(80, 768, 128, 1, shard_layout=HEIGHT), "Base"),
    "yolov8l_1x1_320_128_160_height": (_yolo(160, 320, 128, 1, shard_layout=HEIGHT), "Base"),
    "yolov8l_1x1_128_64_160_height": (_yolo(160, 128, 64, 1, shard_layout=HEIGHT), "Base"),
    "yolov8l_1x1_1024_256_40_height": (_yolo(40, 1024, 256, 1, shard_layout=HEIGHT), "NeoChannels"),
    "yolov8l_1x1_1280_512_40_height": (_yolo(40, 1280, 512, 1, shard_layout=HEIGHT), "Base"),
    "yolov8l_1x1_2048_512_40_height": (_yolo(40, 2048, 512, 1, shard_layout=HEIGHT), "Base"),
    "yolov8l_1x1_1280_512_20_height": (_yolo(20, 1280, 512, 1, shard_layout=HEIGHT), "Base"),
    # and for block shards in L1: the native op's blocks are not the blocks a KSPLIT plan packs, so the route leaves
    # these calls to the native op.
    "yolov8l_1x1_1280_512_40_block": (_yolo(40, 1280, 512, 1, shard_layout=BLOCK), "Native"),
    "yolov8l_1x1_2048_512_40_block": (_yolo(40, 2048, 512, 1, shard_layout=BLOCK), "Native"),
}

# The merge gate's calls, on its two-core device (tt-metal's core grid override GRID_CASES_GRID): (builder, design).
# The calls after them no model makes: they need that device, where a NEO takes many tile-rows, in several passes.
GRID_ENV = "TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE"
GRID_CASES_GRID = "3,2"
# The weight's scale of the cases that deal cells: over their hundreds of input channels the sums are then no larger
# than the bias, so a bias tile at the wrong accumulators (or at none) fails the comparison.
CELLS_WEIGHT_SCALE = 1.0 / 16.0

GRID_CASES = {
    "resnet50_layer1_conv2_lofi": (_resnet(56, 56, 64, 64, (3, 3), (1, 1), (1, 1), n=1), "Pad"),
    "resnet50_layer2_conv2_lofi": (
        _resnet(28, 28, 128, 128, (3, 3), (1, 1), (1, 1), n=1, act_block_h_override=0),
        "Pad",
    ),
    # PADGRID's row pass on two clusters: the input in tile layout in the native op's two shards of 13 tile-rows (the
    # second holds 12). A NEO converts three or four of them in place, two a section.
    "resnet50_layer2_conv2_lofi_tiled": (
        _resnet(28, 28, 128, 128, (3, 3), (1, 1), (1, 1), n=1, **_model_input(416, act_block_h_override=0)),
        "Pad",
    ),
    "resnet50_layer3_downsample_lofi": (_resnet(28, 28, 512, 1024, (1, 1), (2, 2), activation=None, n=1), "Base"),
    # YOLOv8's detection head (80 classes): two tile-rows a unit over three channel tiles, an odd count.
    "yolov8s_1x1_128_80_40": (_yolo(40, 128, 80, 1), "Base"),
    "yolov8l_1x1_256_80_20": (_yolo(20, 256, 80, 1), "Planes"),
    # A 1x1 window in place over eleven tile-rows, two a NEO: the second cluster holds three, two for its first NEO,
    # one for its second, none for the other two.
    "inplace_1x1_128_64_8x44": (
        lambda device, seed=0: yolo_call(device, 8, 44, 128, 64, 1, shard_layout=HEIGHT, seed=seed),
        "Base",
    ),
    # A 1x1 window in place that deals cells, nine a NEO, over four channel tiles: seventeen tile-rows, nine in the
    # first cluster; the second cluster's last NEO has five cells of its nine, so its passes lack some of theirs;
    "cells_1x1_256_128_8x68": (
        lambda device, seed=0: yolo_call(
            device, 8, 68, 256, 128, 1, weight_scale=CELLS_WEIGHT_SCALE, shard_layout=HEIGHT, seed=seed
        ),
        "Base",
    ),
    # A strided 1x1 window, gathered into a block of the cluster's tile-rows, its cells dealt by channel tiles: nine
    # tile-rows a cluster in groups of four and of five, a strip of two channel tiles a NEO;
    "cells_1x1s2_64_256_48": (_resnet(48, 48, 64, 256, (1, 1), (2, 2), activation=None, n=1), "Base"),
    # and with a 32-bit accumulator, where a pass holds four cells: seven cells a NEO, three for the last one.
    "cells_1x1_512_128_8x52_fp32": (
        lambda device, seed=0: yolo_call(
            device,
            8,
            52,
            512,
            128,
            1,
            fp32_dest_acc_en=True,
            weight_scale=CELLS_WEIGHT_SCALE,
            shard_layout=HEIGHT,
            seed=seed,
        ),
        "Base",
    ),
    # PLANES on two clusters, 65 tile-rows: clusters of 32 and of 33 tile-rows, NEOs of 8 and of 9. Passes of two
    # tile-rows and one of three, over two channel tiles;
    "planes_3x3_32_64_45x46": (_planes(45, 46, 32, 64), "Planes"),
    # over one channel tile;
    "planes_3x3_64_32_45x46": (_planes(45, 46, 64, 32), "Planes"),
    # over four channel tiles, where DEST holds two tile-rows: the odd tile-row is a pass of its own, and the cluster
    # of 32 tile-rows has a pass fewer than the other;
    "planes_3x3_32_128_45x46": (_planes(45, 46, 32, 128), "Planes"),
    # over two runs of three channel tiles;
    "planes_3x3_32_192_45x46": (_planes(45, 46, 32, 192), "Planes"),
    # and with a 32-bit accumulator, where DEST holds two tile-rows of two channel tiles.
    "planes_3x3_32_64_45x46_fp32": (_planes(45, 46, 32, 64, fp32_dest_acc_en=True), "Planes"),
    # PADGRID's STAIR with three passes a NEO over three channel tiles: more piece tables than the writer keeps, so
    # it works one out before every pass.
    "stair_3x3_32_96_28": (_resnet(28, 28, 32, 96, (3, 3), (1, 1), (1, 1), n=2), "Pad"),
    # TAPS with spans in runs of three units, output rows of a tile-row and a half: a NEO's run takes one unit from
    # the band between two units with a tile-row that crosses to the next output row, over an input of two shards.
    "spans_4x4_16_64_26x51": (_resnet(26, 51, 16, 64, (4, 4), n=1), "Base"),
    # SPANS in place, a small folded stem whose input's shards are where the output's go (the model's `Conv2dConfig`
    # keeps them): three images over the two clusters, so both read across an image's end. Output rows of a tile-row
    # and a half (every third tile-row crosses to the next output row), fourteen tile-rows a NEO in three passes of
    # four and one of two (twelve for the last NEO), and seam rows behind the first shard's own and ahead of the
    # second's.
    "spans_in_place_4x4_16_64_27x51_b3": (
        _resnet(27, 51, 16, 64, (4, 4), n=3, where="L1/2", reshard_if_not_optimal=False, act_block_h_override=0),
        "Spans",
    ),
    # SPANS staged: the same call with its input in one shard, the output in the native op's two. Both clusters
    # stage their rows from the first cluster's shard, the first one through the NoC from its own core.
    "spans_staged_4x4_16_64_27x51_b3": (_resnet(27, 51, 16, 64, (4, 4), n=3, where="L1/1"), "Spans"),
    # NEO_CHANNELS with a cluster's single tile-rows as one pass on a single-buffered DEST, the band in place: five
    # tile-rows in each cluster;
    "neo_channels_one_pass_5_rows": (
        lambda device, seed=0: yolo_call(device, 8, 40, 256, 256, 1, shard_layout=HEIGHT, seed=seed),
        "NeoChannels",
    ),
    # six, an even count, and five in the last cluster, whose pass is shorter than the kernel's;
    "neo_channels_one_pass_6_rows": (
        lambda device, seed=0: yolo_call(device, 8, 44, 256, 256, 1, shard_layout=HEIGHT, seed=seed),
        "NeoChannels",
    ),
    # eight, the whole register, and seven in the last cluster.
    "neo_channels_one_pass_8_rows": (
        lambda device, seed=0: yolo_call(device, 8, 60, 256, 256, 1, shard_layout=HEIGHT, seed=seed),
        "NeoChannels",
    ),
    # With a 32-bit accumulator the rule does not take the one pass: four tile-rows a cluster would fit the
    # single-buffered register, and the call gets row-pairs on a double-buffered one with its band staged.
    "neo_channels_row_pairs_fp32": (
        lambda device, seed=0: yolo_call(
            device, 8, 32, 256, 256, 1, fp32_dest_acc_en=True, shard_layout=HEIGHT, seed=seed
        ),
        "NeoChannels",
    ),
}
# Calls no model makes, for what the models' calls leave out of a design: (builder, design). The matrix products from
# the host ask for height shards.
SHAPE_CASES = {
    # A 1x1 window in place over three tile-rows: one cluster, a tile-row for each of three NEOs, none for the fourth.
    "inplace_1x1_128_64_8x12": (
        lambda device, seed=0: yolo_call(device, 8, 12, 128, 64, 1, shard_layout=HEIGHT, seed=seed),
        "Base",
    ),
    # A 1x1 window in place that deals cells, thirteen a NEO, on 31 clusters: the last cluster holds two of the 392
    # tile-rows, eight cells for its first NEO, none for the other three.
    "cells_1x1_256_128_112": (
        lambda device, seed=0: yolo_call(
            device, 112, 112, 256, 128, 1, weight_scale=CELLS_WEIGHT_SCALE, shard_layout=HEIGHT, seed=seed
        ),
        "Base",
    ),
    # A strided 1x1 window gathered into a block, its cells dealt by channel tiles, five tile-rows a cluster in one
    # group: the last of the twenty clusters holds three of the 98 tile-rows, so its passes lack some of their cells.
    "cells_1x1s2_128_256_28_b16": (
        _resnet(28, 28, 128, 256, (1, 1), (2, 2), activation=None, weight_scale=CELLS_WEIGHT_SCALE),
        "Base",
    ),
    # NEO_CHANNELS dealing single tile-rows, three a cluster: a last cluster of one tile-row, idle cores in the
    # group's box, two pass groups a NEO.
    "neo_channels_3_rows_512": (_yolo(40, 64, 512, 1, width=68, shard_layout=HEIGHT), "NeoChannels"),
    # The same with a last cluster of two tile-rows and three K tiles a pass, so that a pass starts on either walk.
    "neo_channels_3_rows_256": (_yolo(32, 96, 256, 1, width=86, shard_layout=HEIGHT), "NeoChannels"),
    # NEO_CHANNELS dealing five tile-rows a cluster: a pass of four and a last pass of one in every cluster but the
    # last, which holds three; three K tiles a pass.
    "neo_channels_5_rows_256": (_yolo(40, 96, 256, 1, width=114, shard_layout=HEIGHT), "NeoChannels"),
    # A matrix product on a row-major input in eight shards of seven tile-rows, which the native op keeps for the
    # output: the LanesPlan's, which reads a row-major input in shards of whole tile-rows and is asked before
    # NEO_CHANNELS.
    "lanes_row_major_1x1_256_1024_8x7": (
        _resnet(
            14,
            8,
            256,
            1024,
            (1, 1),
            activation=None,
            where="L1/8",
            reshard_if_not_optimal=False,
            weight_scale=N_GROUPS_WEIGHT_SCALE,
        ),
        "Lanes",
    ),
    # A matrix product on a row-major input of four times its output's channels that lies in the native op's cut on
    # the native op's cores, as the convolution before it leaves it: the LanesPlan's, which reads such an input and
    # is asked before NEO_CHANNELS (the same call on an input cut otherwise, resnet50_layer3_conv1_b16, is
    # NEO_CHANNELS', whose clusters stand beside their bands and send their output).
    "lanes_row_major_1x1_1024_256_25x4": (
        _resnet(14, 14, 1024, 256, (1, 1), where="L1/rows=128", reshard_if_not_optimal=False),
        "Lanes",
    ),
    # PLANES calls of fewer tile-rows than NEOs: one tile-row (a cluster and seven NEOs without rows), and five over
    # two N groups.
    "planes_3x3_64_32_8x4": (_planes(8, 4, 64, 32), "Planes"),
    "planes_3x3_64_64_16x10": (_planes(16, 10, 64, 64), "Planes"),
    # PADGRID, in the forms the models' calls leave out.
    # STAIR with three channel tiles a cluster: a strip of two and a strip of one, and a pass that crosses from one to
    # the other.
    "stair_3x3_32_192_12": (_resnet(12, 12, 32, 192, (3, 3), (1, 1), (1, 1)), "Pad"),
    # BLOCKS (the case keeps its name from before that regime) with M groups of eleven tile-rows, the last one of
    # three, and two strips of two channel tiles: a round of two row groups of four tile-rows, then one of two and of
    # one; in the last group a block of three, and NEOs without a tile-row, which compute its last one again.
    "stair_3x3_32_256_28": (_resnet(28, 28, 32, 256, (3, 3), (1, 1), (1, 1), n=6), "Pad"),
    # PADGRID's row pass (the input tiled, in L1 shards) where the input's shards are not the output's: 31 shards of
    # 52 tile-rows, where the native op returns 31 of 51, so a cluster's band comes from two shards. The native op
    # cannot read this input (NATIVE_CANNOT_READ).
    "row_pass_3x3_64_64_56_b16_31x52": (_resnet(56, 56, 64, 64, (3, 3), (1, 1), (1, 1), **_model_input(1664)), "Pad"),
    # The row pass on a grid that goes on past the shards with rows: the native op's shards of 13 tile-rows on 32
    # cores, the last of them empty (a cluster with nothing to untilize, an output grid with an empty shard).
    "row_pass_3x3_128_128_28_b16_32x13": (
        _resnet(28, 28, 128, 128, (3, 3), (1, 1), (1, 1), **_model_input(416, cores=32)),
        "Pad",
    ),
    # The slots of whole rounds, one round a group: with the head-first wave, and with clusters that are not one
    # rectangle of the grid (the wave through the pipe).
    "slots_3x3_32_256_28": (_resnet(28, 28, 32, 256, (3, 3), (1, 1), (1, 1), n=2), "Pad"),
    "slots_3x3_32_64_28": (_resnet(28, 28, 32, 64, (3, 3), (1, 1), (1, 1), n=8), "Pad"),
    # TAPS with spans, a small folded stem: output rows of three and a half tile-rows, so units unpacked from the
    # band and units with a tile-row that crosses to the next output row, and a last tile-row of sixteen positions.
    # The NEOs' runs read four or five input rows: the cluster's band has a last step in which two of its gather
    # threads stage no row.
    "spans_4x4_16_64_12x115": (_resnet(12, 115, 16, 64, (4, 4), n=1), "Base"),
    # SPANS in place on every cluster, half an image each as the model's stem: three tile-rows a NEO in one pass, a
    # seam row or two on both sides of a shard's own.
    "spans_in_place_4x4_16_64_19x51_b16": (
        _resnet(19, 51, 16, 64, (4, 4), where="L1/32", reshard_if_not_optimal=False, act_block_h_override=0),
        "Spans",
    ),
    # SPANS in place where some shards end with a whole row that the first half of a crossing tile-row reads: that
    # half's load reads 16 sticks past the row, so the row is staged instead (three seam rows on a side).
    "spans_in_place_4x4_16_64_43x51_b8": (
        _resnet(43, 51, 16, 64, (4, 4), n=8, where="L1/32", reshard_if_not_optimal=False, act_block_h_override=0),
        "Spans",
    ),
    # SPANS staged: the input in 25 shards, the output in the native op's 32: a cluster stages its eleven input rows
    # from one shard or from two.
    "spans_staged_4x4_16_64_19x51_b16": (_resnet(19, 51, 16, 64, (4, 4), where="L1/25"), "Spans"),
    # LANES with one stream where every core holds a shard, of one tile-row: the stream's injector is the last
    # holder, which computes as well, and a NEO has one pass of one tile-row.
    "lanes_1x1_64_256_32_tiled": (
        _resnet(32, 32, 64, 256, (1, 1), activation=None, n=1, weight_scale=CELLS_WEIGHT_SCALE, **_model_input(32)),
        "Lanes",
    ),
    # LANES with one stream over shards of six tile-rows: a row group of four and one of two, so passes of both
    # heights and NEOs that share a group's parts over the row groups; the last shard holds two tile-rows.
    "lanes_1x1_256_256_14_b16_tiled": (
        _resnet(14, 14, 256, 256, (1, 1), weight_scale=CELLS_WEIGHT_SCALE, **_model_input(192)),
        "Lanes",
    ),
    # LANES with one stream on the fewest holders of the tiled cases: 14 shards of 28 tile-rows, a block's first 1x1
    # on the residual the call keeps.
    "lanes_1x1_512_128_28_b16_14x28": (
        _resnet(
            28,
            28,
            512,
            128,
            (1, 1),
            weight_scale=N_GROUPS_WEIGHT_SCALE,
            **_model_input(896, act_block_h_override=0),
            **KEPT_RESIDUAL,
        ),
        "Lanes",
    ),
    # LANES at stride 2 on an input cut that is not related to the output's: 16 shards of 26 tile-rows, where the
    # plan's cores are the native op's shards of the output (25 of 4 tile-rows) and its store is more than half a
    # core's L1.
    "lanes_s2_1x1_512_1024_28_b16_16x26": (
        _resnet(
            28, 28, 512, 1024, (1, 1), (2, 2), activation=None, **{**_model_input(832), "reshard_if_not_optimal": True}
        ),
        "Lanes",
    ),
    # A matrix product on 31 shards of 52 tile-rows, where the native op returns shards of 51: a LanesPlan packs on
    # its input's shards, which are not the native op's, so the route leaves the call to the native op.
    "native_1x1_256_64_56_b16_31x52": (
        _resnet(
            56,
            56,
            256,
            64,
            (1, 1),
            weight_scale=N_GROUPS_WEIGHT_SCALE,
            **_model_input(1664, act_block_h_override=0),
            **KEPT_RESIDUAL,
        ),
        "Native",
    ),
    # A 3x3 window at stride 2 on a tiled input that the LanesPlan computed where the input lies does not take: the
    # call goes on to the rules behind it. On 32 shards of one tile-row with resharding a shard of the output would
    # take its rows from more than three cores: the base design's call.
    "base_3x3s2_512_256_16_b4": (
        _resnet(16, 16, 512, 256, (3, 3), (2, 2), (1, 1), n=4, **{**_model_input(32), "reshard_if_not_optimal": True}),
        "Base",
    ),
    # and on one shard of four tile-rows, with 16 channel tiles of output, that plan would have more slots than a
    # mark counts: the ColumnsPlan's, with its 3x3 window at stride 2.
    "columns_s2_3x3_256_512_8_b2": (
        _resnet(8, 8, 256, 512, (3, 3), (2, 2), (1, 1), n=2, **_model_input(128)),
        "Columns",
    ),
    # A 3x3 window at stride 2 whose base plan of one N group would take, with the call's own shards, more of a
    # core's L1 than the allocator hands out: the rule takes two N groups, whose rings are smaller, and the call runs
    # that plan,
    "base_3x3s2_512_64_28_b1_4x7": (
        _resnet(28, 28, 512, 64, (3, 3), (2, 2), (1, 1), n=1, **_model_input(224, cores=4)),
        "Base",
    ),
    # and where no plan fits beside the input's shards of 16 tile-rows the route leaves the call to the native op.
    "native_3x3s2_512_64_32_b1_2x16": (
        _resnet(32, 32, 512, 64, (3, 3), (2, 2), (1, 1), n=1, **_model_input(512, cores=2)),
        "Native",
    ),
    # COLUMNS with two pairs of channel tiles a column: every NEO sums them in two sweeps along K, each following its
    # own group of the column's stream.
    "columns_two_sweeps_3x3_128_1024_7_b16": (
        _resnet(7, 7, 128, 1024, (3, 3), (1, 1), (1, 1), **_model_input(32)),
        "Columns",
    ),
}
ALL_CASES = {**CASES, **GRID_CASES, **SHAPE_CASES}

# The designs the route takes to the codegen path; a call of any other design stays on the native op.
ROUTED = {"Base", "Pad", "Planes", "NeoChannels", "Ksplit", "Lanes", "Spans", "Columns"}

BASE_CASES = [name for name, (_, design) in CASES.items() if design == "Base"]
# The calls the route takes, on the full device and on the merge gate's device.
ROUTED_CASES = [name for name, (_, design) in {**CASES, **SHAPE_CASES}.items() if design in ROUTED]
ROUTED_GRID_CASES = [name for name, (_, design) in GRID_CASES.items() if design in ROUTED]


def on_grid_device():
    return os.environ.get(GRID_ENV) == GRID_CASES_GRID


def skip_unless_device_of(name):
    """A merge-gate case runs only on its device (a session of test_on_the_merge_gate_device); a full-device case only
    on the full device."""
    if (name in GRID_CASES) != on_grid_device():
        pytest.skip("runs on the merge gate's device" if name in GRID_CASES else "runs on the full device")


def session_env(**changes):
    """The environment of a pytest session in a process of its own: not an xdist worker, not forked."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("PYTEST_XDIST")}
    env["PYTEST_ADDOPTS"] = " ".join(o for o in env.get("PYTEST_ADDOPTS", "").split() if o != "--forked")
    env.update(changes)
    return env


def run_session(node, env, *extra):
    root = Path(__file__).resolve().parents[7]
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", node, *extra],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
    )


def device_config(device, config):
    """A ComputeConfigDescriptor as the device compute kernel config the native op's binding takes."""
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=config.math_fidelity,
        math_approx_mode=config.math_approx_mode,
        fp32_dest_acc_en=config.fp32_dest_acc_en,
    )


def build(name, device, seed=0):
    """(arguments, input, weight, bias) of a case, its compute config as the native op's binding takes it."""
    arguments, x, weight, bias = ALL_CASES[name][0](device, seed)
    arguments["compute_config"] = device_config(device, arguments["compute_config"])
    return arguments, x, weight, bias


def query_arguments(arguments):
    return {k: v for k, v in arguments.items() if k not in ("return_output_dim", "return_weights_and_bias")}


def free_input(arguments):
    """Frees a call's input where it is on the device and the call has not freed it."""
    tensor = arguments["input_tensor"]
    if tensor.storage_type() == ttnn.StorageType.DEVICE and tensor.is_allocated():
        ttnn.deallocate(tensor)


# ---------------------------------------------------------------------------
# Routing and the planner
# ---------------------------------------------------------------------------


@quasar_only
@pytest.mark.parametrize("name", list(ALL_CASES))
def test_route_and_plan(device, name):
    """The route takes exactly the calls whose design it serves, and its planner decides the recorded plan."""
    skip_unless_device_of(name)
    arguments, *_ = build(name, device)
    route = codegen_route(**query_arguments(arguments))
    free_input(arguments)
    expected = ALL_CASES[name][1]
    assert route["arch"] and route["execution_controls"] and route["scope_refusal"] == "", route
    assert _DESIGNS[route["design"]] == expected, route
    assert route["routes"] == (expected in ROUTED), route
    plan = EXPECTED_PLANS[name]
    assert route["design"] == plan["design"], route
    for field, value in plan.items():
        assert route[field] == value, (field, route[field], value)


def _small_call(device, **changes):
    """A small 3x3 call from the host, every argument by keyword, with `changes` applied."""
    x, weight, bias = random_values(1, 16, 16, 32, 32, (3, 3), nhwc=True)
    arguments = call_arguments(
        device,
        put(x, "host", device),
        weight,
        bias,
        1,
        16,
        16,
        (1, 1),
        (1, 1),
        compute_config=device_config(device, compute_config(False)),
    )
    arguments.update(changes)
    return query_arguments(arguments)


@quasar_only
@pytest.mark.parametrize(
    "changes, gate",
    [
        (dict(slice_config=ttnn.Conv2dSliceConfig(slice_type=ttnn.Conv2dDRAMSliceHeight, num_slices=2)), "controls"),
        (
            dict(conv_config=ttnn.Conv2dConfig(core_grid=None, override_sharding_config=False, transpose_shards=True)),
            "controls",
        ),
        (dict(bias_tensor=None), "scope"),
        (dict(groups=2), "scope"),
        (dict(dilation=(2, 2), padding=(2, 2)), "scope"),
        (dict(padding=(1, 0)), "scope"),
        (dict(conv_config=ttnn.Conv2dConfig(shard_layout=BLOCK)), "scope"),
        (dict(conv_config=ttnn.Conv2dConfig(shard_layout=ttnn.TensorMemoryLayout.WIDTH_SHARDED)), "scope"),
        (dict(memory_config=ttnn.DRAM_MEMORY_CONFIG), "scope"),
        (dict(dtype=ttnn.float32), "scope"),
    ],
)
def test_route_refuses_calls_outside_its_gates(device, changes, gate):
    route = codegen_route(**_small_call(device, **changes))
    assert not route["routes"], route
    if gate == "controls":
        assert not route["execution_controls"], route
    else:
        assert route["execution_controls"] and route["scope_refusal"] != "", route


@quasar_only
def test_route_takes_a_small_call(device):
    route = codegen_route(**_small_call(device))
    assert route["routes"] and route["design"] == "Plan", route


@quasar_only
def test_force_codegen_raises_outside_its_scope(device, expect_error):
    with expect_error(RuntimeError, "the codegen path does not take this call: bias: none"):
        force_codegen(**_small_call(device, bias_tensor=None), return_output_dim=False, return_weights_and_bias=False)


@quasar_only
def test_route_refuses_tiles_other_than_32x32(device):
    """The planner and the kernels read 32x32 tiles only: an input of 16x32 tiles stays native."""
    x, _, _ = random_values(1, 16, 16, 32, 32, (3, 3))
    tiled = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile((16, 32)))
    route = codegen_route(**_small_call(device, input_tensor=tiled))
    assert not route["routes"] and route["scope_refusal"] == "tile: not 32x32", route


@quasar_only
def test_route_refuses_an_input_with_padded_channels(device):
    """The kernels step through a tiled input by the tiles its channels fill. An input laid out with more padded
    channels than that (64 channels in tile-rows of three tiles) lies at another pitch: the call stays native, and
    the same call on the input as its channels lay it out is the route's."""
    n, h, w, c_in, c_out = 1, 8, 8, 64, 64
    x, weight, bias = random_values(n, h, w, c_in, c_out, (1, 1))
    rows = x.shape[2]
    wide = torch.cat([x, torch.zeros(1, 1, rows, TILE, dtype=x.dtype)], dim=3)

    def route_of(values, padded_channels):
        tensor = ttnn.from_torch(
            values, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        tensor = ttnn.experimental.quasar.reshape(
            tensor, ttnn.Shape([1, 1, rows, c_in]), ttnn.Shape([1, 1, rows, padded_channels])
        )
        assert list(tensor.padded_shape) == [1, 1, rows, padded_channels], tensor.padded_shape
        arguments = call_arguments(
            device, tensor, weight, bias, n, h, w, compute_config=device_config(device, compute_config(False))
        )
        route = codegen_route(**query_arguments(arguments))
        free_input(arguments)
        return route

    route = route_of(wide, c_in + TILE)
    assert not route["routes"] and route["scope_refusal"] == "input_shape: channels padded past the call's", route
    route = route_of(x, c_in)
    assert route["routes"], route


RECORDED_LAUNCH = "the plan tells its launches apart by a nonce the host renews, and this launch is recorded for replay"
# A call of each plan whose kernels read the launch's nonce, and the design the route gives it.
NONCE_PLAN_CASES = {
    "resnet50_layer1_conv3_b16": "LanesPlan",
    "spans_in_place_4x4_16_64_19x51_b16": "SpansPlan",
    "columns_two_sweeps_3x3_128_1024_7_b16": "ColumnsPlan",
    "row_pass_3x3_128_128_28_b16_32x13": "PadPlan",
}


@quasar_only
@pytest.mark.parametrize("name", list(NONCE_PLAN_CASES))
def test_route_gives_a_recorded_launch_no_plan_with_a_nonce(device, name):
    """A replay launches recorded commands with the runtime arguments of the recording, the launch's nonce among
    them, so the words that one replay left in L1 would pass for the next one's. While a command list is recorded
    the route gives a call whose plan carries a nonce no plan (the call is the native op's), and gives it its plan
    again once the recording has ended."""
    skip_unless_device_of(name)
    design = NONCE_PLAN_CASES[name]

    def route_of():
        arguments, *_ = build(name, device)
        route = codegen_route(**query_arguments(arguments))
        free_input(arguments)
        return route

    route = route_of()
    assert route["routes"] and route["design"] == design, route
    builder = ttnn.CommandListBuilder(device)
    try:
        with builder:
            recorded = route_of()
    finally:
        builder.deallocate()
    assert not recorded["routes"] and recorded["design"] is None, recorded
    assert recorded["scope_refusal"] == "" and recorded["plan_refusal"] == RECORDED_LAUNCH, recorded
    route = route_of()
    assert route["routes"] and route["design"] == design, route


@quasar_only
def test_route_keeps_a_plan_without_a_nonce_for_a_recorded_launch(device):
    """A plan whose kernels read no nonce is the call's while a command list is recorded too."""
    route = codegen_route(**_small_call(device))
    assert route["routes"] and route["design"] == "Plan", route
    builder = ttnn.CommandListBuilder(device)
    try:
        with builder:
            recorded = codegen_route(**_small_call(device))
    finally:
        builder.deallocate()
    assert recorded["routes"] and recorded["design"] == "Plan", recorded


@quasar_only
def test_route_refuses_a_window_wider_than_the_padded_input(device):
    """A 3x3 window at stride 2 over a 2x2 input without padding has no output, not one cropped window: the call stays
    native, which reports it."""
    x, weight, bias = random_values(1, 2, 2, 32, 32, (3, 3), nhwc=True)
    arguments = call_arguments(
        device,
        put(x, "host", device),
        weight,
        bias,
        1,
        2,
        2,
        (2, 2),
        (0, 0),
        compute_config=device_config(device, compute_config(False)),
    )
    route = codegen_route(**query_arguments(arguments))
    assert not route["routes"] and route["scope_refusal"] == "the window does not fit the padded image", route


@quasar_only
def test_codegen_weight_is_refused_on_the_native_path(device, expect_error):
    """A weight the codegen path prepared in a layout of its own (16 input channels of a 3x3 window: rows padded to
    whole tiles), passed to a call the native op runs (one with an output memory_config), raises: the native op would
    read its rows in its own layout."""

    def arguments():
        x, weight, bias = random_values(1, 12, 12, 16, 64, (3, 3), nhwc=True)
        return call_arguments(
            device,
            put(x, "host", device),
            weight,
            bias,
            1,
            12,
            12,
            (1, 1),
            (1, 1),
            compute_config=device_config(device, compute_config(True)),
        )

    a = arguments()
    assert codegen_route(**query_arguments(a))["routes"]
    out, _, (weight, bias) = ttnn.experimental.quasar.conv2d(**a)
    a = arguments()
    a["weight_tensor"], a["bias_tensor"], a["memory_config"] = weight, bias, ttnn.DRAM_MEMORY_CONFIG
    assert not codegen_route(**query_arguments(a))["routes"]
    with expect_error(RuntimeError, "the weight was prepared by the codegen path"):
        ttnn.experimental.quasar.conv2d(**a)
    for t in (out, weight, bias):
        ttnn.deallocate(t)


@pytest.mark.skipif(is_quasar(), reason="checks the non-Quasar guard")
def test_route_leaves_every_call_to_native_off_quasar(device, expect_error):
    """Off Quasar the architecture gate refuses a call the route takes on Quasar, and force-codegen refuses it before
    any device work."""
    arguments = _small_call(device)
    route = codegen_route(**arguments)
    assert not route["arch"] and not route["routes"], route
    with expect_error(RuntimeError, "the codegen path does not run on this architecture"):
        force_codegen(**arguments, return_output_dim=False, return_weights_and_bias=False)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


# The accuracy a model call must have against torch (float64): its inputs are drawn standard normal and its sums run
# at LoFi with a 16-bit accumulator over up to 4608 products. The limits are about twice the largest error of the
# routed calls (PCC 0.99975, relative RMS 0.022), tighter than the models' own op tests ask (0.99 and 0.98).
MIN_PCC = 0.999
MAX_RELATIVE_RMS = 0.05
# The tile-rows of the last cluster of the cases that are there for it. Among the whole output's tiles one wrong tile
# of that cluster is within the limits, so its tile-rows, the output's last, are compared on their own too.
LAST_CLUSTER_TILE_ROWS = {"cells_1x1_256_128_112": 2, "cells_1x1s2_128_256_28_b16": 3}


def assert_convolution(name, got, expected):
    """A routed call's output `[1, 1, positions, C_out]` against torch at the models' limits; that of a case of
    LAST_CLUSTER_TILE_ROWS over its last cluster's tile-rows alone as well."""
    parts = [slice(None)]
    if name in LAST_CLUSTER_TILE_ROWS:
        parts.append(slice(-LAST_CLUSTER_TILE_ROWS[name] * TILE, None))
    for part in parts:
        assert pcc(got[:, :, part], expected[:, :, part]) >= MIN_PCC, part
        assert relative_rms(got[:, :, part], expected[:, :, part]) <= MAX_RELATIVE_RMS, part


def _output_dims(arguments):
    (kh, kw), (sh, sw), (ph, pw) = arguments["kernel_size"], arguments["stride"], arguments["padding"]
    return (
        (arguments["input_height"] + 2 * ph - kh) // sh + 1,
        (arguments["input_width"] + 2 * pw - kw) // sw + 1,
    )


@quasar_only
@pytest.mark.parametrize("name", ROUTED_CASES + ROUTED_GRID_CASES)
def test_routed_call_gives_the_convolution(device, name):
    """A routed call gives the convolution within the models' tolerance of torch, the same output bit for bit when
    made again, the output sizes of the convolution, and a prepared weight and bias kept on the device."""
    skip_unless_device_of(name)
    arguments, x, weight, bias = build(name, device)
    first, dims, (prepared_weight, prepared_bias) = ttnn.experimental.quasar.conv2d(**arguments)
    assert tuple(dims) == _output_dims(arguments)
    assert prepared_weight.storage_type() == ttnn.StorageType.DEVICE
    assert prepared_bias.storage_type() == ttnn.StorageType.DEVICE
    got = ttnn.to_torch(first)
    expected = expected_of(arguments, x, weight, bias)
    assert_convolution(name, got.double().reshape(expected.shape), expected)
    free_input(arguments)
    again_arguments, *_ = build(name, device)
    again = ttnn.experimental.quasar.conv2d(**again_arguments)[0]
    free_input(again_arguments)
    assert again.memory_config() == first.memory_config()
    assert torch.equal(ttnn.to_torch(again), ttnn.to_torch(first)), "a second call gives a different output"
    for t in (first, again, prepared_weight, prepared_bias):
        ttnn.deallocate(t)


# One of the smaller calls of each design, NEO_CHANNELS dealing single tile-rows and with two N groups, PADGRID in both
# its forms (STAIR and the slots).
CACHE_CASES = [
    "resnet50_layer3_conv2_full",
    "resnet50_layer3_conv3_full",  # NEO_CHANNELS with two N groups: the clusters of the second send their output
    "yolov8l_1x1_768_128_80_height",  # the base design with its window in place: the ring is the new input's shard
    "spans_4x4_16_64_12x115",  # the base design's TAPS with spans
    "spans_in_place_4x4_16_64_19x51_b16",  # SPANS in place: the new tensors and a store at another place
    "spans_staged_4x4_16_64_19x51_b16",  # SPANS staged: the rows staged from the new input's shards
    "cells_1x1_256_128_112",  # and dealing cells
    "cells_1x1s2_128_256_28_b16",  # a gathered block: the gather's ring and the output's blocks again
    "resnet50_layer2_conv2_full",
    "slots_3x3_32_256_28",
    "resnet50_layer3_conv1_b16",
    "neo_channels_3_rows_512",
    "neo_channels_one_pass_6_rows",  # the band in place: the ring is the new input's shard, the last cluster's too
    "yolov8l_3x3_512_64_20",
    "yolov8l_1x1_1280_512_40",
    # PADGRID with the row pass: the second call converts its own input and takes its own nonce
    "row_pass_3x3_64_64_56_b16_31x52",
    "resnet50_layer2_conv2_b16_model_31x13",
    "resnet50_layer3_conv2_b16_model",
    "resnet50_layer3_conv1_b16_model",  # LANES with the spread: a store and a nonce of its own a call, rows moved again
    # LANES with four groups a lane, a pass a group, and the spread: every group's last tile-rows moved again
    "resnet50_layer3_conv3_b16_model",
    "resnet50_layer4_m1_conv1_b16_model",  # the spread with two spread groups of 32 K tiles
    "lanes_1x1_256_256_14_b16_tiled",  # LANES with one stream
    "resnet50_layer1_conv1_b16_model_native",  # LANES with parts of both banks' tiles
    # LANES at stride 2: the second call's sources and holders take their own nonce in their READY and PROGRESS words
    "resnet50_layer3_m1_downsample_b16_model",
    "resnet50_layer3_m1_conv2_b16_model",  # and with a 3x3 window, where the input lies: its bands and home rows
    "resnet50_layer4_conv2_b16_model",  # COLUMNS: a store at another place, its twins, bands and marks again
    "columns_two_sweeps_3x3_128_1024_7_b16",  # and with two sweeps a NEO
    "resnet50_layer4_m1_downsample_b16_model",  # COLUMNS at stride 2: the twins of four tile-rows, four sweeps
    "columns_s2_relay_1x1_1024_2048_14_b4",  # and on the relayed streams: the relay's nonce too
    "resnet50_layer4_m1_conv2_b16_model",  # and with the 3x3 window: both exports of the twins, four bands, a chain
]


@quasar_only
@pytest.mark.parametrize("name", CACHE_CASES)
def test_cache_hit_binds_the_new_tensors(device, name):
    """A second call of the same shapes with other values, made while the first call's tensors are still allocated (so
    its own are at other addresses), reuses the first call's programs and gives its own convolution."""
    skip_unless_device_of(name)
    first_arguments, *_ = build(name, device)
    first, _, first_prepared = ttnn.experimental.quasar.conv2d(**first_arguments)
    entries = device.num_program_cache_entries()
    assert entries > 0
    arguments, x, weight, bias = build(name, device, seed=1)
    out, _, prepared = ttnn.experimental.quasar.conv2d(**arguments)
    assert device.num_program_cache_entries() == entries
    expected = expected_of(arguments, x, weight, bias)
    assert_convolution(name, ttnn.to_torch(out).double().reshape(expected.shape), expected)
    for t in (first, *first_prepared, out, *prepared):
        ttnn.deallocate(t)


# PADGRID with the row pass: the 3x3 convolutions of a block in the model's form, and two on other shards (an input
# in shards that are not the output's; a grid that goes on past the shards with rows).
ROW_PASS_CASES = [
    "resnet50_layer3_conv2_b16_model",
    "resnet50_layer1_conv2_b16_model_32x49",
    "resnet50_layer2_conv2_b16_model_31x13",
    "row_pass_3x3_64_64_56_b16_31x52",
    "row_pass_3x3_128_128_28_b16_32x13",
    "resnet50_layer2_conv2_lofi_tiled",  # (the merge gate's)
]


@quasar_only
@pytest.mark.parametrize("name", ROW_PASS_CASES)
def test_row_pass_takes_an_input_at_another_address(device, name):
    """The row pass converts the shards of the input it is called with: a second call on the cached program, with
    other values and with its input at another address in L1 than the first call's, gives its own convolution. Its
    clusters pack the output into the native op's shards."""
    skip_unless_device_of(name)
    first_arguments, *_ = build(name, device)
    held = [first_arguments["input_tensor"]]
    try:
        route = codegen_route(**query_arguments(first_arguments))
        assert route["row_pass"], route
        first_address = first_arguments["input_tensor"].buffer_address()
        first, _, first_prepared = ttnn.experimental.quasar.conv2d(**first_arguments)
        held += [first, *first_prepared]
        entries = device.num_program_cache_entries()
        # A tensor like the input, allocated first: it takes the place the allocator would give the second input (the
        # hole the first one left, where L1 holds nothing else), which then lies elsewhere.
        parked = build(name, device, seed=2)[0]["input_tensor"]
        held.append(parked)
        arguments, x, weight, bias = build(name, device, seed=1)
        held.append(arguments["input_tensor"])
        assert arguments["input_tensor"].buffer_address() != first_address
        out, _, prepared = ttnn.experimental.quasar.conv2d(**arguments)
        held += [out, *prepared]
        assert device.num_program_cache_entries() == entries
        expected = expected_of(arguments, x, weight, bias)
        assert_convolution(name, ttnn.to_torch(out).double().reshape(expected.shape), expected)
    finally:
        # (nothing of the two calls stays allocated behind the test, whatever it finds)
        for t in held:
            if t.is_allocated():
                ttnn.deallocate(t)


# The calls whose program keeps something in L1 from call to call at an address the op allocates for the call (LANES:
# its store, with the marks that say which weights have landed and, with the spread, the counts that say which
# tile-rows of other shards are read in and which are packed).
REPEATED_CASES = [
    "resnet50_layer3_conv1_b16_model",  # two lanes with the spread: one spread group
    "resnet50_layer3_conv3_b16_model",  # two lanes with the spread: four spread groups
    "resnet50_layer4_m1_conv1_b16_model",  # the spread with two spread groups
    "resnet50_layer2_conv3_b16_model_native",  # one stream: a group's parts serve several passes of every engine
    "resnet50_layer1_conv1_b16_model_native",  # one stream, parts of both banks' tiles
    # PADGRID with the row pass: the ready words of the call before lie where this call's do, with its nonce
    "resnet50_layer3_conv2_b16_model",
    "resnet50_layer2_conv2_b16_model_31x13",
    # LANES at stride 2: the READY and PROGRESS words, the export rows and the band of the call before lie where
    # this call's do
    "resnet50_layer3_m1_downsample_b16_model",
    "resnet50_layer3_m1_conv2_b16_model",  # (a 3x3 window: the bands, the staging and the home rows too)
    # SPANS in place: the store of the call before lies where this call's does, with its weights and its words
    "spans_in_place_4x4_16_64_19x51_b16",
    "spans_staged_4x4_16_64_19x51_b16",  # and with the call before's input rows
    # COLUMNS: the store of the call before lies where this call's does, with its marks, its ready words, its bands
    # and its staged output
    "resnet50_layer4_conv2_b16_model",
    "columns_two_sweeps_3x3_128_1024_7_b16",  # two sweeps: the second sweep's slots and staged tiles too
    "resnet50_layer4_m1_downsample_b16_model",  # COLUMNS at stride 2: the twins' and the sweeps' words too
    "columns_s2_relay_1x1_1024_2048_14_b4",  # and the relayed slots' marks
    # and with the 3x3 window: the counts of a chain's blocks, own and told, which a tap's tiles wait for
    "resnet50_layer4_m1_conv2_b16_model",
]


@quasar_only
@pytest.mark.parametrize("name", REPEATED_CASES)
def test_call_after_call_gives_its_own_convolution(device, name):
    """Calls of the same shapes made one after the other, each with other values and with every tensor of the call
    before it freed: a call's tensors, and what its program allocates for the call, then lie where the last call's
    lay, with the last call's contents. Every call reuses the first one's program and gives its own convolution, not
    the last call's weights on its input."""
    skip_unless_device_of(name)
    entries = None
    last = None
    for seed in range(3):
        arguments, x, weight, bias = build(name, device, seed=seed)
        address = arguments["input_tensor"].buffer_address()
        out, _, prepared = ttnn.experimental.quasar.conv2d(**arguments)
        if entries is not None:
            assert device.num_program_cache_entries() == entries
            assert (address, out.buffer_address()) == last[2], "the call's tensors lie elsewhere than the last call's"
        entries = device.num_program_cache_entries()
        got = ttnn.to_torch(out).double()
        expected = expected_of(arguments, x, weight, bias)
        got = got.reshape(expected.shape)
        assert_convolution(name, got, expected)
        if last is not None:
            stale = expected_of(arguments, x, last[0], last[1])
            assert pcc(got, stale) < 0.5, "the call fits the weights of the call before it"
        last = (weight, bias, (address, out.buffer_address()))
        free_input(arguments)
        for t in (out, *prepared):
            ttnn.deallocate(t)


@quasar_only
def test_on_the_merge_gate_device():
    """The merge gate's cases, in a session of their own on the merge gate's device (the core grid is fixed when the
    device opens)."""
    if on_grid_device():
        pytest.skip("this is the merge gate's session")
    result = run_session(__file__, session_env(**{GRID_ENV: GRID_CASES_GRID}), "-k", " or ".join(GRID_CASES))
    output = result.stdout + result.stderr
    assert result.returncode == 0, output[-5000:]
    assert " passed" in output, output[-3000:]


@quasar_only
def test_force_native_is_the_native_op(device):
    """force-native gives the native op's result: the result the route gives a call it leaves to the native op (a
    call of the same shape outside the codegen scope: no bias), and a result within tolerance of torch."""
    name = "resnet50_layer3_conv1_full"
    arguments, x, weight, _ = build(name, device)
    arguments["bias_tensor"] = None
    assert not codegen_route(**query_arguments(arguments))["routes"]
    native = force_native(**arguments)[0]
    arguments, *_ = build(name, device)
    arguments["bias_tensor"] = None
    routed = ttnn.experimental.quasar.conv2d(**arguments)[0]
    got = ttnn.to_torch(native)
    assert torch.equal(got, ttnn.to_torch(routed))
    expected = expected_of(arguments, x, weight, None)
    assert pcc(got.double().reshape(expected.shape), expected) >= RESNET_PCC


@quasar_only
@pytest.mark.parametrize(
    "shape, shard_layout",
    [((8, 12, 128, 64), None), ((8, 12, 128, 64), HEIGHT)],
    ids=["none", "height"],
)
def test_output_memory_follows_the_native_op(device, shape, shard_layout):
    """A matrix product from the host returns its output where the native op does: interleaved in DRAM when the call
    asks for no shard layout, and in the native op's height shards in L1 when it asks for height shards: the same
    memory config in both."""
    configs = []
    for call in (force_native, ttnn.experimental.quasar.conv2d):
        arguments, *_ = yolo_call(device, *shape, 1, shard_layout=shard_layout)
        arguments["compute_config"] = device_config(device, arguments["compute_config"])
        assert codegen_route(**query_arguments(arguments))["routes"]
        output = call(**arguments)[0]
        configs.append(output.memory_config())
        ttnn.deallocate(output)
    native, routed = configs
    if shard_layout is None:
        assert routed == ttnn.DRAM_MEMORY_CONFIG, configs
    assert routed == native, configs


# The routed call whose input the native op cannot read (shards of another height than it computes from the rows and
# the shard count), so that the native op's output shards are stated here: the input's cores, the even height.
NATIVE_CANNOT_READ = ("row_pass_3x3_64_64_56_b16_31x52",)
# The model call that the native op cannot make at all (it holds the call's weights as one ring, more than a core's
# L1): its output shards are stated the same way, a tile-row a shard on the input's cores, and are what the route
# says the native op's would be.
NATIVE_CANNOT_RUN = ("resnet50_layer4_m1_downsample_b16_model", "columns_s2_relay_1x1_1024_2048_14_b4")


@quasar_only
@pytest.mark.parametrize("name", ROUTED_CASES + ROUTED_GRID_CASES)
def test_output_shards_are_the_native_ops(device, name):
    """A routed call returns its output in the memory config in which the native op returns it for the same call: the
    ops that read a conv2d output take its shards for the native op's (an origin-anchored, row-filled grid, shards of
    ceil(tile-rows / shards) tile-rows). And as the same tensor: its logical shape, its padded shape (the rows in
    whole tiles), its layout and its dtype are the native op's. The native op is the one this file calls, without
    TT_METAL_QSR_CONV_SPLIT_PROGRAM: under that switch its split path leaves the padded rows of its matrix product,
    the whole shards, on a 3x3 or a strided call's output."""
    skip_unless_device_of(name)

    def tensor_of(t):
        return tuple(t.shape), tuple(t.padded_shape), t.layout, t.dtype

    arguments, *_ = build(name, device)
    stated = name in NATIVE_CANNOT_READ or name in NATIVE_CANNOT_RUN
    input_shards = arguments["input_tensor"].memory_config().shard_spec if stated else None
    if name in NATIVE_CANNOT_RUN:
        said = codegen_route(**query_arguments(arguments))["native_output_memory_config"]
    routed = ttnn.experimental.quasar.conv2d(**arguments)[0]
    free_input(arguments)
    config, rows, width = routed.memory_config(), routed.shape[2], routed.padded_shape[3]
    tensor = tensor_of(routed)
    ttnn.deallocate(routed)
    if stated:
        shards = input_shards.grid.num_cores()
        native = _height_shards(shards, -(-rows // (shards * TILE)) * TILE, width, device)
        native_tensor = (tensor[0], (1, 1, -(-rows // TILE) * TILE, width), ttnn.TILE_LAYOUT, ttnn.bfloat16)
        if name in NATIVE_CANNOT_RUN:
            assert config == said, (config, said)
    else:
        arguments, *_ = build(name, device)
        output = force_native(**arguments)[0]
        free_input(arguments)
        native = output.memory_config()
        native_tensor = tensor_of(output)
        ttnn.deallocate(output)
    assert config == native, (config, native)
    assert tensor == native_tensor, (tensor, native_tensor)


# The LANES cases at stride 2: the plan's cores are the native op's shards of the output, whatever the input's are.
LANES_STRIDED = (
    "resnet50_layer2_m1_conv2_b16_model",
    "resnet50_layer3_m1_conv2_b16_model",
    "resnet50_layer2_m1_downsample_b16_model",
    "resnet50_layer3_m1_downsample_b16_model",
    "lanes_s2_1x1_512_1024_28_b16_16x26",
)
LANES_CASES = [name for name in ROUTED_CASES if ALL_CASES[name][1] == "Lanes"]


@quasar_only
@pytest.mark.parametrize("name", LANES_CASES)
def test_lanes_packs_into_the_native_ops_shards(device, name):
    """A LanesPlan packs the output on its input's shards, which are the shards the native op returns the output in
    (the route gives a call on other shards no LanesPlan): the call runs one program, the plan's, and returns what its
    clusters packed. At stride 2 (LANES_STRIDED) the plan packs on the native op's shards of the output, which the
    route states."""
    skip_unless_device_of(name)
    arguments, *_ = build(name, device)
    route = codegen_route(**query_arguments(arguments))
    input_shards = arguments["input_tensor"].memory_config().shard_spec
    shard_rows = input_shards.shape[0]
    # (the input's shards with rows: a core of its grid past them holds none)
    cores = min(input_shards.grid.num_cores(), -(-arguments["input_tensor"].shape[2] // shard_rows))
    # (the count is of this call's programs alone, whatever ran on the device before; and nothing of the call stays
    # allocated behind the test, whatever it finds)
    device.clear_program_cache()
    made = []
    try:
        assert route["design"] == "LanesPlan", route
        assert name not in LANES_STRIDED or route["strided"], route
        output, _, prepared = ttnn.experimental.quasar.conv2d(**arguments)
        made = [output, *prepared]
        programs = device.num_program_cache_entries()
        config = output.memory_config()
    finally:
        free_input(arguments)
        for t in made:
            ttnn.deallocate(t)
    assert programs == 1, programs
    if name in LANES_STRIDED:
        assert config == route["native_output_memory_config"], (config, route["native_output_memory_config"])
    else:
        packed = (config.shard_spec.grid.num_cores(), config.shard_spec.shape[0])
        assert packed == (cores, shard_rows), (packed, cores, shard_rows)


# The base design's and NEO_CHANNELS' calls whose clusters pack other shards than the native op returns the output in:
# shards of whole rounds, of a group's dealt tile-rows or of row-pairs, on the clusters of a first N group that are not
# the native op's cores, or on cores beside the clusters' bands. Their writer sends every packed block to the native
# op's shards, in each way the two designs hand their output over.
THROUGH_WRITER_CASES = [
    "yolov8l_1x1_128_64_160_height",  # the window in place: a NEO's run of tile-rows
    "yolov8l_1x1_768_128_80_height",
    "inplace_1x1_128_64_8x12",  # one cluster for three shards of one tile-row
    "inplace_1x1_128_64_8x44",  # (the merge gate's)
    "cells_1x1s2_128_256_28_b16",  # a gathered block: a NEO's channel tiles of a tile-row
    "spans_4x4_16_64_12x115",  # TAPS with spans: a NEO's run
    "spans_4x4_16_64_26x51",  # (the merge gate's)
    "resnet50_layer3_conv2_full",  # several N groups: every cluster sends
    "resnet50_layer4_conv2_b16",
    "base_3x3s2_512_256_16_b4",  # a 3x3 window at stride 2 on a tiled input
    "base_3x3s2_512_64_28_b1_4x7",  # and with rings that leave the call's shards their room in a core's L1
    "resnet50_layer3_downsample_lofi",  # (the merge gate's)
    "yolov8l_1x1_1280_512_20_height",
    "yolov8l_1x1_1280_512_40_height",
    "yolov8l_1x1_2048_512_40_height",
    # NEO_CHANNELS: every cluster packs block by block for its writer, as the clusters of a second N group do
    "resnet50_layer3_conv1_full",  # two N groups of row-pairs, one channel tile a NEO
    "resnet50_layer3_conv3_full",  # and four channel tiles a NEO
    "resnet50_layer3_conv1_b16",  # one N group, the clusters beside their bands: a band outweighs its output
]


@quasar_only
@pytest.mark.parametrize("name", THROUGH_WRITER_CASES)
def test_plan_sends_its_output_to_the_native_ops_shards(device, name):
    """A base plan or a NeoChannelsPlan whose clusters pack other shards than the native op returns sends its packed
    tiles to the native op's shards through its writer: the call runs one program, the plan's, and returns its output
    in the memory config the route states for the native op. (That the output is the convolution is
    test_routed_call_gives_the_convolution's to say.)"""
    skip_unless_device_of(name)
    arguments, *_ = build(name, device)
    route = codegen_route(**query_arguments(arguments))
    native = route["native_output_memory_config"]
    # (the count is of this call's programs alone, whatever ran on the device before; and nothing of the call stays
    # allocated behind the test, whatever it finds)
    device.clear_program_cache()
    made = []
    try:
        assert route["design"] in ("Plan", "NeoChannelsPlan"), route
        assert route["output_through_writer"], route
        output, _, prepared = ttnn.experimental.quasar.conv2d(**arguments)
        made = [output, *prepared]
        programs = device.num_program_cache_entries()
        config = output.memory_config()
    finally:
        free_input(arguments)
        for t in made:
            ttnn.deallocate(t)
    assert programs == 1, programs
    assert config == native, (config, native)


# Calls for each way the native op makes a call whose input's grid, or whose output's, goes on past the shards that
# hold rows (layer 2's 392 tile-rows on 32 cores in shards of 13), as the model configures them. A 1x1 at stride 1 is
# a matmul, whose output lies on the cores its rows need. A strided call keeps its input's cores, so that its
# output's last shard holds no rows. With reshard_if_not_optimal the grid is the one the native op sizes for the rows.
# And a matrix product from the host that asks for block shards: the native op's block grid, not a plan's.
NATIVE_GRID_CASES = {
    "matmul_block_from_host": CASES["yolov8l_1x1_1280_512_40_block"][0],
    "matmul": CASES["resnet50_layer2_m1_conv3_b16_model"][0],
    "matmul_resharded": _resnet(
        28,
        28,
        512,
        256,
        (1, 1),
        **{**_model_input(416, cores=32, act_block_h_override=0), "reshard_if_not_optimal": True},
        **KEPT_RESIDUAL,
    ),
    "strided_3x3": CASES["resnet50_layer2_m1_conv2_b16_model"][0],
    "strided_3x3_resharded": _resnet(
        28, 28, 256, 256, (3, 3), (2, 2), (1, 1), **{**_model_input(416, cores=32), "reshard_if_not_optimal": True}
    ),
    "strided_1x1": CASES["resnet50_layer2_m1_downsample_b16_model"][0],
    "strided_1x1_resharded": _resnet(
        28,
        28,
        512,
        1024,
        (1, 1),
        (2, 2),
        activation=None,
        **{**_model_input(416, cores=32), "reshard_if_not_optimal": True},
    ),
}


@quasar_only
@pytest.mark.parametrize("name", list(NATIVE_GRID_CASES))
def test_native_output_memory_config_is_the_native_ops(device, name):
    """The memory config the route states for the native op's output of a call is the one the native op returns it
    in, for each of NATIVE_GRID_CASES, whether the route has a plan for the call or not."""
    if on_grid_device():
        pytest.skip("runs on the full device")
    arguments, *_ = NATIVE_GRID_CASES[name](device)
    arguments["compute_config"] = device_config(device, arguments["compute_config"])
    stated = codegen_route(**query_arguments(arguments))["native_output_memory_config"]
    output = force_native(**arguments)[0]
    free_input(arguments)
    native = output.memory_config()
    ttnn.deallocate(output)
    assert stated == native, (stated, native)


# Calls on an input in tile layout that keeps the image's shape, [N, H, W, C], height-sharded in L1: such a tensor
# pads every image row to whole tiles, so that with a W that is not whole tiles its tile-rows are not the call's rows
# back to back. (N, H, W, C_in, C_out, kernel, stride, the input's cores, their rows of the padded tensor, the design
# that takes the call.) The base design's reader steps by the padded row; a matrix product and a 1x1 at stride 2 are
# the LanesPlan's only where the rows are not padded, and no plan at stride 2 takes a call on padded rows (it takes a
# tile-row for 32 sticks).
IMAGE_ROWS_CASES = {
    "1x1_w14": (16, 14, 14, 64, 64, 1, 1, 32, 224, "Plan"),
    "1x1_w14_8_shards": (16, 14, 14, 64, 64, 1, 1, 8, 896, "Plan"),
    "1x1_w14_2_shards": (1, 4, 14, 64, 64, 1, 1, 2, 64, "Plan"),
    "1x1s2_w14": (16, 14, 14, 64, 128, 1, 2, 32, 224, "Plan"),
    "3x3_w14": (16, 14, 14, 64, 64, 3, 1, 32, 224, "Plan"),
    "3x3s2_w14": (16, 14, 14, 64, 64, 3, 2, 32, 224, "Plan"),
    "1x1_w32": (4, 8, 32, 64, 64, 1, 1, 8, 128, "LanesPlan"),
    "1x1s2_w32": (4, 8, 32, 64, 128, 1, 2, 8, 128, "LanesPlan"),
}


def _image_rows_arguments(device, x, weight, bias, kernel, stride, cores, shard_rows):
    """A call on `x`, [N, H, W, C], as a tensor in tile layout that keeps that shape, height-sharded in L1."""
    n, h, w, c_in = x.shape
    tensor = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_height_shards(cores, shard_rows, c_in, device),
    )
    return call_arguments(
        device,
        tensor,
        weight,
        bias,
        n,
        h,
        w,
        (stride, stride),
        (kernel // 2, kernel // 2),
        conv_config=ttnn.Conv2dConfig(
            weights_dtype=ttnn.bfloat16,
            shard_layout=HEIGHT,
            reshard_if_not_optimal=False,
            deallocate_activation=True,
        ),
        compute_config=device_config(device, compute_config(False, ttnn.MathFidelity.LoFi, True)),
        dtype=ttnn.bfloat16,
    )


@quasar_only
@pytest.mark.parametrize("name", list(IMAGE_ROWS_CASES))
def test_call_on_a_tiled_image_with_padded_rows(device, name):
    """A call on a tiled input that keeps the image's shape runs on the design that reads such a tensor, and gives
    what the native op gives for the same call: the convolution, in the same memory config."""
    if on_grid_device():
        pytest.skip("runs on the full device")
    n, h, w, c_in, c_out, kernel, stride, cores, shard_rows, design = IMAGE_ROWS_CASES[name]
    x, weight, bias = random_values(n, h, w, c_in, c_out, (kernel, kernel), nhwc=True)

    def arguments_of():
        return _image_rows_arguments(device, x, weight, bias, kernel, stride, cores, shard_rows)

    arguments = arguments_of()
    route = codegen_route(**query_arguments(arguments))
    free_input(arguments)
    assert route["routes"] and route["design"] == design, route
    expected = expected_of(arguments, x, weight, bias)
    configs = []
    for call in (ttnn.experimental.quasar.conv2d, force_native):
        arguments = arguments_of()
        output = call(**arguments)[0]
        free_input(arguments)
        configs.append(output.memory_config())
        got = ttnn.to_torch(output).double().reshape(expected.shape)
        ttnn.deallocate(output)
        assert pcc(got, expected) >= MIN_PCC and relative_rms(got, expected) <= MAX_RELATIVE_RMS, call
    routed, native = configs
    assert routed == native, configs


@quasar_only
@pytest.mark.parametrize("shards", [31, 32])
def test_matrix_product_on_an_input_padded_past_its_rows(device, shards):
    """A flat input may hold more padded rows than its rows need, as a conv2d output whose padded shape is its whole
    shards does. The native op's matrix product puts its output on the cores those padded rows need, and so does a
    routed call: layer 2's 392 tile-rows in shards of 13, padded to 31 shards (the cores the rows need) and to 32
    (one more)."""
    if on_grid_device():
        pytest.skip("runs on the full device")
    n, h, w, c_in, c_out, shard_rows = 16, 28, 28, 128, 512, 13 * TILE
    x, weight, bias = random_values(n, h, w, c_in, c_out, (1, 1))
    rows, padded_rows = x.shape[2], shards * shard_rows
    whole = torch.cat([x, torch.zeros(1, 1, padded_rows - rows, c_in, dtype=x.dtype)], dim=2)

    def arguments_of():
        tensor = ttnn.from_torch(
            whole,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=_height_shards(shards, shard_rows, c_in, device),
        )
        tensor = ttnn.experimental.quasar.reshape(
            tensor, ttnn.Shape([1, 1, rows, c_in]), ttnn.Shape([1, 1, padded_rows, c_in])
        )
        assert list(tensor.padded_shape) == [1, 1, padded_rows, c_in], tensor.padded_shape
        return call_arguments(
            device,
            tensor,
            weight,
            bias,
            n,
            h,
            w,
            conv_config=ttnn.Conv2dConfig(
                weights_dtype=ttnn.bfloat16,
                shard_layout=HEIGHT,
                reshard_if_not_optimal=False,
                deallocate_activation=True,
                reallocate_halo_output=True,
            ),
            compute_config=device_config(device, compute_config(False, ttnn.MathFidelity.LoFi, True)),
            dtype=ttnn.bfloat16,
        )

    arguments = arguments_of()
    route = codegen_route(**query_arguments(arguments))
    free_input(arguments)
    assert route["routes"], route
    # The LanesPlan packs into the native op's grid, past whose shards with rows no cluster packs.
    assert route["design"] == "LanesPlan", route
    expected = expected_of(arguments, x, weight, bias)
    configs = []
    for call in (ttnn.experimental.quasar.conv2d, force_native):
        arguments = arguments_of()
        output = call(**arguments)[0]
        free_input(arguments)
        configs.append(output.memory_config())
        got = ttnn.to_torch(output).double().reshape(expected.shape)
        ttnn.deallocate(output)
        assert pcc(got, expected) >= MIN_PCC and relative_rms(got, expected) <= MAX_RELATIVE_RMS, call
    routed, native = configs
    assert native.shard_spec.grid.num_cores() == shards, native
    assert route["native_output_memory_config"] == native, (route["native_output_memory_config"], native)
    assert routed == native, configs


def _shards_off_the_row_walk(order, cores, shard_rows, width):
    """Height shards in L1 on the grid's first `cores` cores taken in an order that is not the row walk from the
    origin: "reversed", or "shifted" (the walk one grid row down)."""
    walk = [(i % 8, i // 8) for i in range(cores)]
    places = list(reversed(walk)) if order == "reversed" else [(x, y + 1) for x, y in walk]
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in places])
    spec = ttnn.ShardSpec(grid, [shard_rows, width], ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)


def _call_off_the_row_walk(device, order, kernel, stride, c_out=64):
    n, h, w, c_in = 4, 8, 32, 64
    x, weight, bias = random_values(n, h, w, c_in, c_out, (kernel, kernel))
    tensor = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_shards_off_the_row_walk(order, 8, n * h * w // 8, c_in),
    )
    arguments = call_arguments(
        device,
        tensor,
        weight,
        bias,
        n,
        h,
        w,
        (stride, stride),
        (kernel // 2, kernel // 2),
        conv_config=ttnn.Conv2dConfig(
            weights_dtype=ttnn.bfloat16, shard_layout=HEIGHT, reshard_if_not_optimal=False, deallocate_activation=True
        ),
        compute_config=device_config(device, compute_config(False, ttnn.MathFidelity.LoFi, True)),
        dtype=ttnn.bfloat16,
    )
    return arguments, x, weight, bias


@quasar_only
@pytest.mark.parametrize("order", ["reversed", "shifted"])
@pytest.mark.parametrize("kernel, stride", [(3, 1), (1, 2), (3, 2)])
def test_route_leaves_a_window_call_off_the_row_walk_to_the_native_op(device, expect_error, order, kernel, stride):
    """A call that is not a matrix product goes through the native op's halo, which addresses the input's shards by
    the row walk from the origin and refuses any other grid. The route leaves such a call to the native op, and the
    call raises what the native op raises."""
    if on_grid_device():
        pytest.skip("runs on the full device")
    arguments, *_ = _call_off_the_row_walk(device, order, kernel, stride)
    try:
        route = codegen_route(**query_arguments(arguments))
        assert not route["routes"], route
        assert route["scope_refusal"] == "sharding: a window call on shards that are not the row walk from the origin"
        with expect_error(RuntimeError, "origin-anchored"):
            ttnn.experimental.quasar.conv2d(**arguments)
    finally:
        free_input(arguments)


@quasar_only
@pytest.mark.parametrize("order", ["reversed", "shifted"])
def test_matrix_product_off_the_row_walk_gives_the_convolution(device, order):
    """A matrix product has no halo: the route takes it on any grid, gives the convolution, and returns it in the
    memory config it states for the native op (the row walk of the grid's bounding box)."""
    if on_grid_device():
        pytest.skip("runs on the full device")
    arguments, x, weight, bias = _call_off_the_row_walk(device, order, 1, 1)
    route = codegen_route(**query_arguments(arguments))
    try:
        assert route["routes"], route
        output = ttnn.experimental.quasar.conv2d(**arguments)[0]
    finally:
        free_input(arguments)
    expected = expected_of(arguments, x, weight, bias)
    got = ttnn.to_torch(output).double().reshape(expected.shape)
    config = output.memory_config()
    ttnn.deallocate(output)
    assert pcc(got, expected) >= MIN_PCC and relative_rms(got, expected) <= MAX_RELATIVE_RMS
    assert config == route["native_output_memory_config"], (config, route["native_output_memory_config"])


@quasar_only
def test_a_block_height_the_native_op_refuses(device):
    """The codegen path does not read act_block_h_override: a call with one the native op refuses (not whole tiles)
    runs, and gives the convolution in its plan's shards."""
    arguments, x, weight, bias = resnet_call(
        device, 14, 14, 256, 256, (3, 3), (1, 1), (1, 1), n=1, act_block_h_override=16
    )
    arguments["compute_config"] = device_config(device, arguments["compute_config"])
    try:
        assert codegen_route(**query_arguments(arguments))["routes"]
        output = ttnn.experimental.quasar.conv2d(**arguments)[0]
    finally:
        # (the session's device goes on to the next test: an input left in L1 would fail that one too)
        free_input(arguments)
    expected = expected_of(arguments, x, weight, bias)
    got = ttnn.to_torch(output).double().reshape(expected.shape)
    ttnn.deallocate(output)
    assert pcc(got, expected) >= MIN_PCC and relative_rms(got, expected) <= MAX_RELATIVE_RMS


# A call whose plan puts its clusters on other cores than the native op's shards, and one whose plan cuts the output
# into shards of another height than the native op's.
NEXT_OP_CASES = ["resnet50_layer2_conv2_full", "resnet50_layer4_conv2_b16"]


@quasar_only
@pytest.mark.parametrize("name", NEXT_OP_CASES)
def test_the_next_op_reads_a_routed_output(device, name):
    """The ops that follow a convolution in a model read a routed call's output: a native 1x1 convolution that keeps
    its input's shards (the model's Conv2dConfig), max_pool2d, and to_layout to row-major. Each is compared with torch
    on the output read back."""
    skip_unless_device_of(name)
    arguments, *_ = build(name, device)
    output = ttnn.experimental.quasar.conv2d(**arguments)[0]
    free_input(arguments)
    n, channels = arguments["batch_size"], arguments["out_channels"]
    h, w = _output_dims(arguments)
    read = ttnn.to_torch(output)
    images = read.double().reshape(n, h, w, channels)

    row_major = ttnn.to_layout(output, ttnn.ROW_MAJOR_LAYOUT)
    assert torch.equal(ttnn.to_torch(row_major), read)
    ttnn.deallocate(row_major)

    pooled = ttnn.experimental.quasar.max_pool2d(
        input_tensor=output,
        batch_size=n,
        input_h=h,
        input_w=w,
        channels=channels,
        kernel_size=[3, 3],
        stride=[2, 2],
        padding=[1, 1],
        dilation=[1, 1],
    )
    expected = torch.nn.functional.max_pool2d(images.permute(0, 3, 1, 2), 3, 2, 1).permute(0, 2, 3, 1)
    assert pcc(ttnn.to_torch(pooled).double().reshape(expected.shape), expected) >= MIN_PCC
    ttnn.deallocate(pooled)

    _, weight, bias = random_values(n, h, w, channels, channels, (1, 1), weight_scale=N_GROUPS_WEIGHT_SCALE, seed=1)
    after = call_arguments(
        device,
        output,
        weight,
        bias,
        n,
        h,
        w,
        conv_config=ttnn.Conv2dConfig(
            weights_dtype=ttnn.bfloat16, shard_layout=HEIGHT, reshard_if_not_optimal=False, deallocate_activation=True
        ),
        compute_config=device_config(device, compute_config(False, ttnn.MathFidelity.LoFi, True)),
        dtype=ttnn.bfloat16,
    )
    got = ttnn.to_torch(force_native(**after)[0])
    expected = torch_conv2d(images, weight, bias, (1, 1), (0, 0))
    assert pcc(got.double().reshape(expected.shape), expected) >= MIN_PCC


@quasar_only
@pytest.mark.parametrize("name", ["resnet50_layer3_conv2_full", "yolov8l_1x1_1280_512_20", "spans_4x4_16_64_12x115"])
def test_returned_weights_and_bias_round_trip(device, name):
    """The prepared weight and bias a routed call returns, passed back in, give the same output on the codegen path
    (the last call's weight holds the window twice, as dense K tiles and as padded taps: its rows tell the form)."""
    arguments, *_ = build(name, device)
    first, _, (weight, bias) = ttnn.experimental.quasar.conv2d(**arguments)
    arguments, *_ = build(name, device)
    arguments["weight_tensor"], arguments["bias_tensor"] = weight, bias
    second = force_codegen(**arguments)[0]
    assert torch.equal(ttnn.to_torch(first), ttnn.to_torch(second))


@quasar_only
@pytest.mark.parametrize("name", ["resnet50_stem_folded_b16_model", "resnet50_stem_folded_b16"])
def test_the_pool_reads_the_stem_as_it_reads_the_native_ops(device, name):
    """ResNet-50's first convolution, as the model calls it (the weight the native op prepared, the input on the
    output's cores) and as the op tests do (host weights, the input in other shards): the routed call returns its
    output in the native op's memory config without moving it, and max_pool2d, the model's next op, reads both
    outputs the same way: each pooled tensor is the pool of the output it was given, read back, and the two agree as
    the two convolutions do."""

    def pooled_of(call):
        arguments, *_ = build(name, device)
        output = call(**arguments)[0]
        free_input(arguments)
        n, channels = arguments["batch_size"], arguments["out_channels"]
        h, w = _output_dims(arguments)
        config = output.memory_config()
        images = ttnn.to_torch(output).double().reshape(n, h, w, channels)
        pooled = ttnn.experimental.quasar.max_pool2d(
            input_tensor=output,
            batch_size=n,
            input_h=h,
            input_w=w,
            channels=channels,
            kernel_size=[3, 3],
            stride=[2, 2],
            padding=[1, 1],
            dilation=[1, 1],
        )
        expected = torch.nn.functional.max_pool2d(images.permute(0, 3, 1, 2), 3, 2, 1).permute(0, 2, 3, 1)
        got = ttnn.to_torch(pooled).double().reshape(expected.shape)
        ttnn.deallocate(pooled)
        if output.is_allocated():
            ttnn.deallocate(output)
        assert torch.equal(got, expected), "the pool is not the pool of the output it was given"
        return config, got

    arguments, *_ = build(name, device)
    route = codegen_route(**query_arguments(arguments))
    assert route["design"] == "SpansPlan", route
    free_input(arguments)
    routed_config, routed = pooled_of(ttnn.experimental.quasar.conv2d)
    native_config, native = pooled_of(force_native)
    assert routed_config == native_config, (routed_config, native_config)
    assert pcc(routed, native) >= MIN_PCC and relative_rms(routed, native) <= MAX_RELATIVE_RMS


# A model passes its own weight and bias on its first forward: float32 on the host, with a `Conv2dConfig` that has
# them prepared in bfloat16. One case of each design the model's calls take, with its input as the model places it.
FLOAT32_CASES = [
    "resnet50_stem_folded_b16",  # SPANS
    "lanes_1x1_64_256_32_tiled",  # LANES
    "resnet50_layer2_conv2_b16_model_31x13",  # PADGRID with the row pass
    "resnet50_layer3_conv2_full",  # the base design
]


def float32_weights(arguments, weight, bias, converted=False):
    """Puts the weight and bias into `arguments` as float32 host tensors whose values are not bfloat16 ones: about
    half of them lie nearer the bfloat16 value above than the one below, so that rounding to the nearest and
    truncating give different tensors. `converted`: the same tensors converted to bfloat16 on the host first, by the
    call the native op's preparation makes (`to_dtype`)."""
    w = ttnn.from_torch(weight.float() * 1.37, dtype=ttnn.float32)
    b = ttnn.from_torch(bias.float() * 1.37, dtype=ttnn.float32)
    if converted:
        w, b = ttnn.to_dtype(w, ttnn.bfloat16), ttnn.to_dtype(b, ttnn.bfloat16)
    arguments["weight_tensor"], arguments["bias_tensor"] = w, b


@quasar_only
@pytest.mark.parametrize("name", FLOAT32_CASES)
def test_float32_host_weights_are_prepared_as_the_native_op_prepares_them(device, name):
    """The route takes a float32 host weight and bias and converts them while it prepares them, as the native op
    does. The weight and bias it returns equal, bit for bit, the ones it returns for the same tensors converted on
    the host first, and the native op's own prepared ones; the output equals the converted tensors' bit for bit.
    What the call returns goes back in: the route takes it with the same plan and program, and the native op reads
    it, so a later call that has to run on the native op can."""
    skip_unless_device_of(name)

    def run(call, converted=False, weights=None):
        arguments, _, weight, bias = build(name, device)
        float32_weights(arguments, weight, bias, converted)
        if weights is not None:
            arguments["weight_tensor"], arguments["bias_tensor"] = weights
        route = dict(codegen_route(**query_arguments(arguments)))
        output, _, prepared = call(**arguments)
        got = ttnn.to_torch(output)
        free_input(arguments)
        ttnn.deallocate(output)
        return route, got, prepared

    def values(prepared):
        return tuple(ttnn.to_torch(t) for t in prepared)

    route, out, kept = run(ttnn.experimental.quasar.conv2d)
    assert route["routes"] and _DESIGNS[route["design"]] == ALL_CASES[name][1], route
    converted_route, converted_out, converted_kept = run(ttnn.experimental.quasar.conv2d, converted=True)
    assert converted_route["design"] == route["design"], (converted_route, route)
    weight, bias = values(kept)
    converted_weight, converted_bias = values(converted_kept)
    assert torch.equal(weight, converted_weight), "the weight is not the converted tensor's"
    assert torch.equal(bias, converted_bias), "the bias is not the converted tensor's"
    assert torch.equal(out, converted_out), "the output is not the converted tensors'"

    # The call's own weight and bias again: the same plan, no new program, the same output.
    entries = device.num_program_cache_entries()
    again_route, again_out, _ = run(ttnn.experimental.quasar.conv2d, weights=kept)
    assert again_route["routes"] and again_route["design"] == route["design"], again_route
    assert device.num_program_cache_entries() == entries, "the returned weight ran another program"
    assert torch.equal(again_out, out)

    # The native op: its prepared weight and bias are the route's, and it reads the route's.
    _, native_out, native_kept = run(force_native)
    native_weight, native_bias = values(native_kept)
    assert tuple(kept[0].shape) == tuple(native_kept[0].shape), (kept[0].shape, native_kept[0].shape)
    assert torch.equal(weight, native_weight), "the prepared weight is not the native op's"
    channels = native_bias.numel()
    assert torch.equal(bias.flatten()[:channels], native_bias.flatten()), "the prepared bias is not the native op's"
    _, read_out, _ = run(force_native, weights=kept)
    assert torch.equal(read_out, native_out), "the native op does not read the route's weight as its own"
    for t in (*kept, *converted_kept, *native_kept):
        if t.is_allocated():
            ttnn.deallocate(t)


@quasar_only
@pytest.mark.parametrize(
    "weight_dtype, config_dtype, c_out, refusal",
    [
        (ttnn.float32, ttnn.bfloat16, 32, ""),  # a model's own weights
        (ttnn.float32, ttnn.bfloat16, 40, "weight_form: converted"),  # the prepared weight is not the native op's
        (ttnn.float32, None, 32, "weight_dtype: not bfloat16"),  # prepared in its own dtype
        (ttnn.float32, ttnn.float32, 32, "weight_dtype: not bfloat16"),
        (ttnn.float32, ttnn.bfloat8_b, 32, "weight_dtype: not bfloat16"),
        (ttnn.bfloat16, ttnn.bfloat8_b, 32, "weight_dtype: not bfloat16"),
        (ttnn.int32, ttnn.bfloat16, 32, "weight_form: converted"),
    ],
)
def test_route_takes_float32_host_weights_prepared_in_bfloat16(device, weight_dtype, config_dtype, c_out, refusal):
    """Of the host weights that are not bfloat16 the route takes a float32 one that the config has prepared in
    bfloat16, where the prepared weight is the native op's own (whole tiles); every other combination stays with the
    native op, for the reason the route gives."""
    x, weight, bias = random_values(1, 16, 16, 32, c_out, (3, 3), nhwc=True)
    arguments = call_arguments(
        device,
        put(x, "host", device),
        weight,
        bias,
        1,
        16,
        16,
        (1, 1),
        (1, 1),
        compute_config=device_config(device, compute_config(False)),
    )
    if weight_dtype != ttnn.bfloat16:
        source = weight.int() if weight_dtype == ttnn.int32 else weight.float()
        arguments["weight_tensor"] = ttnn.from_torch(source, dtype=weight_dtype)
    if config_dtype is not None:
        arguments["conv_config"] = ttnn.Conv2dConfig(weights_dtype=config_dtype)
    route = codegen_route(**query_arguments(arguments))
    assert route["scope_refusal"] == refusal, route
    assert route["routes"] == (refusal == ""), route


SPANS_IN_PLACE_CASES = [name for name in ALL_CASES if name.startswith("spans_in_place_")] + [
    "resnet50_stem_folded_b16_model"
]


@quasar_only
@pytest.mark.parametrize("name", SPANS_IN_PLACE_CASES)
def test_spans_in_place_reads_inside_its_shard(device, name):
    """SPANS in place unpacks the first half of a tile-row that crosses to the next output row as a whole tile, which
    reads 16 sticks past the half's input row. A row such a half reads is a cluster's own only with that many sticks
    of its shard behind it, so no load reads past the shard; a row without them is staged, with as much room behind
    it. In `spans_in_place_4x4_16_64_43x51_b8` some shards end with such a row, with no stick behind it. The route
    states the fewest sticks that any cluster's own such row has behind it (`own_slack_sticks`, counted from the
    plan's deal of the rows), and the test holds that count against the 16."""
    skip_unless_device_of(name)
    arguments, *_ = build(name, device)
    route = codegen_route(**query_arguments(arguments))
    free_input(arguments)
    assert route["design"] == "SpansPlan" and not route["staged"], route
    assert route["own_slack_sticks"] >= 16, route


@quasar_only
def test_the_native_op_takes_the_weight_the_stems_plan_takes(device):
    """The weight of ResNet-50's first convolution as the model passes it from its second forward on is the native
    op's own, and SPANS in place reads it as it is: the call that the route leaves to the native op (as it does where
    no plan has room in L1) gets a weight the native op takes, and gives the convolution."""
    name = "resnet50_stem_folded_b16_model"
    arguments, x, weight, bias = build(name, device)
    assert codegen_route(**query_arguments(arguments))["design"] == "SpansPlan"
    assert arguments["weight_tensor"].storage_type() == ttnn.StorageType.DEVICE
    output, _, (kept_weight, _) = force_native(**arguments)
    expected = expected_of(arguments, x, weight, bias)
    assert pcc(ttnn.to_torch(output).double().reshape(expected.shape), expected) >= RESNET_PCC
    # The native op hands the weight back as it got it: the caller keeps passing the same tensor.
    assert kept_weight.shape == arguments["weight_tensor"].shape
    free_input(arguments)
    ttnn.deallocate(output)


@quasar_only
@pytest.mark.parametrize(
    "c_in, c_out, kernel, padding, routes",
    [
        (16, 64, 4, 0, True),  # tap-major rows of whole tiles: the native layout is the codegen DENSE layout
        (8, 32, 4, 0, True),
        (32, 64, 3, 0, False),  # the native weight carries row padding: told apart, stays native
        (16, 64, 3, 1, False),  # rows not whole tiles
        (48, 40, 3, 1, False),  # columns not whole tiles
    ],
)
def test_native_prepared_weights(device, c_in, c_out, kernel, padding, routes):
    """A weight and bias the native op prepared go to the codegen path only where their shape is the codegen layout's,
    and give the convolution there."""

    def arguments():
        x, weight, bias = random_values(1, 12, 12, c_in, c_out, (kernel, kernel), nhwc=True)
        a = call_arguments(
            device,
            put(x, "host", device),
            weight,
            bias,
            1,
            12,
            12,
            (1, 1),
            (padding, padding),
            compute_config=device_config(device, compute_config(True)),
        )
        return a, x, weight, bias

    a, *_ = arguments()
    _, _, (weight_n, bias_n) = force_native(**a)
    a, x, weight, bias = arguments()
    a["weight_tensor"], a["bias_tensor"] = weight_n, bias_n
    assert codegen_route(**query_arguments(a))["routes"] == routes
    out = ttnn.experimental.quasar.conv2d(**a)[0]
    expected = expected_of(a, x, weight, bias)
    assert pcc(ttnn.to_torch(out).double().reshape(expected.shape), expected) >= 0.999


# ---------------------------------------------------------------------------
# A call under what L1 holds
# ---------------------------------------------------------------------------

# tt-metal lays a program's rings from the L1 allocator's base up, deals tensors from the top of L1 down, and refuses a
# program whose rings reach a tensor. The route's plan fits an L1 that holds the call's own tensors: where L1 holds a
# tensor lower down, the call takes another plan or the native op.

# The page of the tensors parked in L1: a row of 32 bfloat16 values.
L1_PAGE_BYTES = 64


def l1_pages(device, bank_bytes):
    """A tensor that takes `bank_bytes` of every L1 bank, allocated and not written: interleaved pages of
    L1_PAGE_BYTES."""
    banks = ttnn.get_memory_view(device, ttnn.BufferType.L1).num_banks
    spec = ttnn.TensorSpec(
        shape=[1, 1, banks * bank_bytes // L1_PAGE_BYTES, L1_PAGE_BYTES // 2],
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        buffer_type=ttnn.BufferType.L1,
    )
    return ttnn.allocate_tensor_on_device(spec, device)


def park_in_l1(device, address):
    """A one-page tensor at `address` of an L1 that holds nothing else: a filler takes the L1 above it first, and is
    freed."""
    base = ttnn.get_allocator_base_address(device, ttnn.BufferType.L1)
    top = base + ttnn.get_memory_view(device, ttnn.BufferType.L1).total_bytes_per_bank
    filler = l1_pages(device, top - address - L1_PAGE_BYTES)
    parked = l1_pages(device, L1_PAGE_BYTES)
    ttnn.deallocate(filler)
    assert device.lowest_occupied_compute_l1_address() == address
    return parked


# One call of each design, the base design's also with TAPS and spans (its program has a word beside its rings), on
# the full device and on the merge gate's: (name, the call is also made with the tensor below the end of its plan's
# program). Below that end the call needs another plan or the native op to fit under the tensor: the calls marked
# False have small programs, which the native op's is larger than. A LanesPlan's program has no ring: the tensor is
# parked at the allocator's base itself.
UNDER_L1_CASES = [
    ("resnet50_layer3_conv2_full", True),  # a smaller plan one page down, the native op halfway down
    ("spans_4x4_16_64_12x115", True),
    ("planes_3x3_64_32_8x4", True),
    ("neo_channels_3_rows_256", False),
    ("slots_3x3_32_64_28", False),
    ("resnet50_layer1_conv2_lofi", True),
    ("spans_4x4_16_64_26x51", True),
    ("yolov8l_1x1_256_80_20", True),
    ("neo_channels_one_pass_5_rows", False),
    ("resnet50_layer3_conv1_b16_model", False),  # LANES with two lanes
    ("lanes_1x1_256_256_14_b16_tiled", False),  # LANES with one stream
    ("resnet50_layer3_m1_downsample_b16_model", False),  # LANES at stride 2
    # SPANS in place has no program below the tensors: it runs under a tensor at the very base of L1.
    ("spans_in_place_4x4_16_64_19x51_b16", False),
    ("spans_in_place_4x4_16_64_27x51_b3", False),
    ("spans_staged_4x4_16_64_19x51_b16", False),
    ("spans_staged_4x4_16_64_27x51_b3", False),
    ("resnet50_layer4_conv2_b16_model", False),  # COLUMNS has no program below the tensors either
    ("resnet50_layer4_m1_downsample_b16_model", False),  # nor at stride 2
    ("resnet50_layer4_m1_conv2_b16_model", False),  # with either window
]


@quasar_only
@pytest.mark.parametrize("name, lower", UNDER_L1_CASES)
def test_call_under_a_tensor_in_l1(device, name, lower):
    """A call gives the convolution whatever L1 holds under its tensors. With a tensor parked at the end of the
    route's plan's program (static_l1_bytes above the allocator's base) the call runs that plan: no new program, the
    same output bit for bit, so the plan's count of its program's L1 is not short of what tt-metal lays out. With
    the tensor one page lower, and halfway down (as a model's residual sits once what was above it is freed), the
    route's plan cannot run, and the call gives the convolution by another plan or by the native op."""
    skip_unless_device_of(name)

    def call():
        arguments, x, weight, bias = build(name, device)
        output, _, prepared = ttnn.experimental.quasar.conv2d(**arguments)
        expected = expected_of(arguments, x, weight, bias)
        got = ttnn.to_torch(output)
        assert_convolution(name, got.double().reshape(expected.shape), expected)
        free_input(arguments)
        for t in (output, *prepared):
            ttnn.deallocate(t)
        return got

    arguments, *_ = build(name, device)
    static = codegen_route(**query_arguments(arguments))["static_l1_bytes"]
    free_input(arguments)
    alone = call()
    entries = device.num_program_cache_entries()
    end = ttnn.get_allocator_base_address(device, ttnn.BufferType.L1) + static
    above = -(-end // L1_PAGE_BYTES) * L1_PAGE_BYTES  # the lowest page that is not below the program's end
    halfway = above - static // 2 // L1_PAGE_BYTES * L1_PAGE_BYTES
    for address in (above, above - L1_PAGE_BYTES, halfway) if lower else (above,):
        parked = park_in_l1(device, address)
        try:
            got = call()
            if address == above:
                assert device.num_program_cache_entries() == entries, "another program than the route's plan's ran"
                assert torch.equal(got, alone)
        finally:
            ttnn.deallocate(parked)


@quasar_only
def test_lanes_leaves_a_tiled_input_with_padded_image_rows(device):
    """A tiled [N, H, W, C] input whose width is not whole tiles has padded sticks inside every image row: its
    tile-rows are not 32 positions of the call each. A LanesPlan computes a tile-row where it lies and packs the
    output's tile-row beside it, so the route gives such a call to another plan, and the call gives the convolution."""
    n, h, w, c_in, c_out = 16, 14, 14, 256, 256
    x, weight, bias = random_values(n, h, w, c_in, c_out, (1, 1), nhwc=True)
    given = put(x, "L1/height", device, ttnn.TILE_LAYOUT)
    shard = given.memory_config().shard_spec
    assert shard.shape[0] % TILE == 0 and shard.shape[0] * shard.num_cores() == n * h * TILE
    arguments = call_arguments(
        device,
        given,
        weight,
        bias,
        n,
        h,
        w,
        (1, 1),
        (0, 0),
        conv_config=ttnn.Conv2dConfig(
            weights_dtype=ttnn.bfloat16,
            shard_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            reshard_if_not_optimal=False,
            deallocate_activation=True,
            act_block_h_override=0,
        ),
        compute_config=compute_config(False, ttnn.MathFidelity.LoFi, True),
        dtype=ttnn.bfloat16,
    )
    arguments["compute_config"] = device_config(device, arguments["compute_config"])
    route = dict(codegen_route(**query_arguments(arguments)))
    output, _, prepared = ttnn.experimental.quasar.conv2d(**arguments)
    expected = expected_of(arguments, x, weight, bias)
    assert_convolution("a padded width", ttnn.to_torch(output).double().reshape(expected.shape), expected)
    assert route["design"] != "LanesPlan", route
    free_input(arguments)
    for t in (output, *prepared):
        ttnn.deallocate(t)


@quasar_only
@pytest.mark.parametrize("name", ["resnet50_layer1_m1_conv1_b16_model", "resnet50_layer1_m1_downsample_b16_model"])
def test_lanes_reads_a_row_major_input_in_shards_of_whole_tile_rows(device, name):
    """A LanesPlan reads a row-major input where it lies (an engine tilizes a tile of it as it unpacks it) when every
    shard is whole tile-rows, and only then: the same sticks in shards of 49 tile-rows and a half go to another plan.
    The plan only reads the input: a call that keeps its input finds it as it was."""
    skip_unless_device_of(name)
    arguments, x, weight, bias = build(name, device)
    given = arguments["input_tensor"]
    assert given.layout == ttnn.ROW_MAJOR_LAYOUT and given.memory_config().shard_spec.shape[0] % TILE == 0
    route = codegen_route(**query_arguments(arguments))
    assert route["design"] == "LanesPlan", route
    before = ttnn.to_torch(given)
    output, _, prepared = ttnn.experimental.quasar.conv2d(**arguments)
    expected = expected_of(arguments, x, weight, bias)
    assert_convolution(name, ttnn.to_torch(output).double().reshape(expected.shape), expected)
    if given.is_allocated():  # the call kept its input
        assert torch.equal(ttnn.to_torch(given), before)
    free_input(arguments)
    for t in (output, *prepared):
        ttnn.deallocate(t)
    # The same call on shards that end inside a tile-row.
    arguments, *_ = build(name, device)
    free_input(arguments)
    rows = given.memory_config().shard_spec.shape[0] + TILE // 2
    arguments["input_tensor"] = put(x, f"L1/rows={rows}", device)
    other = codegen_route(**query_arguments(arguments))
    assert other["design"] != "LanesPlan", other
    free_input(arguments)


@quasar_only
@pytest.mark.parametrize(
    "name",
    [
        "resnet50_layer4_conv3_b16_model",  # the largest store of the cases: most of a core's L1
        "lanes_s2_1x1_512_1024_28_b16_16x26",  # LANES at stride 2: the store with its export rows and band
    ],
)
def test_lanes_call_without_room_for_its_store(device, name):
    """A LanesPlan's store is a tensor that the call allocates on every core, beside what L1 holds then. The route's
    answer does not depend on what L1 holds. Where L1 has no free block of the store's size, the call gives the
    convolution by another plan or by the native op; with the room back it runs the LanesPlan again, from the cache."""
    skip_unless_device_of(name)

    def route():
        arguments, *_ = build(name, device)
        answer = dict(codegen_route(**query_arguments(arguments)))
        free_input(arguments)
        return answer

    def call():
        arguments, x, weight, bias = build(name, device)
        output, _, prepared = ttnn.experimental.quasar.conv2d(**arguments)
        expected = expected_of(arguments, x, weight, bias)
        got = ttnn.to_torch(output)
        assert_convolution(name, got.double().reshape(expected.shape), expected)
        free_input(arguments)
        for t in (output, *prepared):
            ttnn.deallocate(t)
        return got

    roomy = route()
    assert roomy["design"] == "LanesPlan" and roomy["static_l1_bytes"] == 0, roomy
    store = roomy["store_tiles"] * TILE * TILE * 2
    # The programs are counted from an empty cache: the program that runs where the store has no room (another
    # plan's, or the native op's) may be one that an earlier test of the session has made for the same call.
    device.clear_program_cache()
    alone = call()
    entries = device.num_program_cache_entries()
    # A page with less than the store free on either side of it.
    bank = ttnn.get_memory_view(device, ttnn.BufferType.L1).total_bytes_per_bank
    assert store > bank - store, "the store is under half a core's L1: one page cannot leave it without room"
    parked = park_in_l1(device, ttnn.get_allocator_base_address(device, ttnn.BufferType.L1) + store - L1_PAGE_BYTES)
    try:
        assert route() == roomy
        call()
        crowded_entries = device.num_program_cache_entries()
        assert crowded_entries > entries, "no other program ran: the LanesPlan's, without room for its store?"
    finally:
        # (the session's device goes on to the next test: a page left here would crowd its L1 too)
        ttnn.deallocate(parked)
    again = call()
    assert device.num_program_cache_entries() == crowded_entries, "another program than the LanesPlan's ran"
    assert torch.equal(again, alone)


# A call that passes the weight and bias an earlier call returned, where L1 holds a tensor that leaves the route's
# plan no room: (the case, whether the native op reads the returned weight). The base design's weight for a 3x3 window
# on whole channel tiles is the native op's own; the stem's from the host (TAPS with spans) has rows that only the
# codegen path reads.
KEPT_WEIGHT_CASES = [("resnet50_layer3_conv2_full", True), ("spans_4x4_16_64_12x115", False)]


@quasar_only
@pytest.mark.parametrize("name, native_reads", KEPT_WEIGHT_CASES)
def test_call_with_a_kept_weight_under_a_tensor_in_l1(device, expect_error, name, native_reads):
    """With a tensor parked halfway down the route's plan's program the plan cannot run. A call that passes a weight
    the native op reads then gives the convolution by another plan or by the native op, as a call with host weights
    does. One that passes a weight in a layout of the codegen path's own has no other path: it raises, and the error
    names what the plans take of L1 and what L1 has, and what the caller can do. With the room back the same weight
    runs the route's plan again."""
    skip_unless_device_of(name)
    arguments, x, weight, bias = build(name, device)
    static = codegen_route(**query_arguments(arguments))["static_l1_bytes"]
    first, _, kept = ttnn.experimental.quasar.conv2d(**arguments)
    expected = expected_of(arguments, x, weight, bias)
    alone = ttnn.to_torch(first)
    assert_convolution(name, alone.double().reshape(expected.shape), expected)
    free_input(arguments)
    ttnn.deallocate(first)

    def call_with_the_kept_weight():
        arguments, *_ = build(name, device)
        arguments["weight_tensor"], arguments["bias_tensor"] = kept
        try:
            output = ttnn.experimental.quasar.conv2d(**arguments)[0]
        finally:
            free_input(arguments)
        got = ttnn.to_torch(output)
        ttnn.deallocate(output)
        return got

    try:
        end = ttnn.get_allocator_base_address(device, ttnn.BufferType.L1) + static
        above = -(-end // L1_PAGE_BYTES) * L1_PAGE_BYTES  # the lowest page that is not below the program's end
        parked = park_in_l1(device, above - static // 2 // L1_PAGE_BYTES * L1_PAGE_BYTES)
        try:
            if native_reads:
                got = call_with_the_kept_weight()
                assert_convolution(name, got.double().reshape(expected.shape), expected)
            else:
                with expect_error(RuntimeError, "no plan of the codegen path fits L1 as it is") as raised:
                    call_with_the_kept_weight()
                text = str(raised.value)
                assert f"its program takes {static} B of L1 below the tensors" in text, text
                assert "pass the host weight instead, or free L1" in text, text
        finally:
            ttnn.deallocate(parked)
        assert torch.equal(call_with_the_kept_weight(), alone)
    finally:
        for t in kept:
            ttnn.deallocate(t)


# ---------------------------------------------------------------------------
# Exact values
# ---------------------------------------------------------------------------

# The comparison with torch has a tolerance, and one channel tile with another tile's bias row, one weight tile read
# from another place or one tile-row taken from a neighbour stays within it. The two tests below give a call values
# that its sums keep, and compare its output value for value.
#
# What a sum keeps, at the cases' fidelity (LoFi) and with either accumulator: a product is exact where it is a
# bfloat16 value, and so is a sum where it and all it adds up are (8 significant bits; LoFi does not cut a bfloat16
# operand short). So a product with a weight of 0 is 0, a product with a weight of 1 is the input's value, and an
# accumulator to which only zeros are added keeps what it holds. With a zero weight a call's output is its bias,
# whatever bfloat16 values that has; with a weight of ones and zeros and a zero bias it is the sum of the inputs under
# a channel's ones, exactly where the inputs are whole numbers above zero and the sum is 255 at most.

# Every case of the LanesPlan (LANES_CASES: one stream and two lanes from one sender, with the spread and without, a
# tiled input and a row-major one, at stride 1 and at stride 2 with a 1x1 window and with a 3x3 one), and of every other
# design one case at least in each of the forms its plan tells apart (EXPECTED_PLANS), the smaller calls of a form
# where it has several.
EXACT_CASES = LANES_CASES + [
    # COLUMNS: the 3x3 at stride 1 on relayed streams, one sweep a NEO and two; the 1x1 at stride 2 with 64 channel
    # tiles, on multicast streams and on relayed ones, its band down a chain; the 3x3 at stride 2: four parity bands
    # of the input down a chain, the taps in the order of their bands.
    "resnet50_layer4_conv2_b16_model",
    "columns_two_sweeps_3x3_128_1024_7_b16",
    "resnet50_layer4_m1_downsample_b16_model",
    "columns_s2_relay_1x1_1024_2048_14_b4",
    "resnet50_layer4_m1_conv2_b16_model",
    # PADGRID with the row pass (a tiled input): one pass a NEO (STAIR), and in blocks two, two on a grid whose last
    # core is empty, and four; on the merge gate's device.
    "resnet50_layer3_conv2_b16_model",
    "resnet50_layer2_conv2_b16_model_31x13",
    "row_pass_3x3_128_128_28_b16_32x13",
    "resnet50_layer1_conv2_b16_model_32x49",
    "resnet50_layer2_conv2_lofi_tiled",
    # PADGRID on a row-major input: STAIR (one channel tile a cluster, one pass a NEO over two strips, a strip of two
    # and a strip of one), BLOCKS (M groups whose last one is short), the slots with the head-first wave and with the
    # wave through the pipe; the merge gate's.
    "resnet50_layer2_conv2_full",
    "resnet50_layer3_conv2_b16",
    "stair_3x3_32_192_12",
    "stair_3x3_32_256_28",
    "slots_3x3_32_256_28",
    "slots_3x3_32_64_28",
    "resnet50_layer1_conv2_lofi",
    "stair_3x3_32_96_28",
    # SPANS, in place (also where a row at a shard's end is staged) and staged; both on the merge gate's device; and
    # in place at the size of the model's own stem.
    "spans_in_place_4x4_16_64_19x51_b16",
    "spans_in_place_4x4_16_64_43x51_b8",
    "spans_staged_4x4_16_64_19x51_b16",
    "spans_in_place_4x4_16_64_27x51_b3",
    "spans_staged_4x4_16_64_27x51_b3",
    "resnet50_stem_folded_b16_model",
    # The base design: a 3x3 window through the ring, in single tile-rows and in row-pairs; a 1x1 window in place, by
    # tile-rows and by cells; a strided 1x1 gathered into a block; TAPS with spans; an output to DRAM, from a 1x1 and
    # from a strided 3x3; several N groups of a matrix product.
    "resnet50_layer3_conv2_full",
    "resnet50_layer4_conv2_b16",
    "inplace_1x1_128_64_8x12",
    "yolov8l_1x1_768_128_80_height",
    "cells_1x1_256_128_112",
    "cells_1x1s2_128_256_28_b16",
    "spans_4x4_16_64_12x115",
    "yolov8l_1x1_128_64_160",
    "yolov8l_3x3s2_512_512_40",
    "yolov8l_1x1_1280_512_20_height",
    "yolov8l_1x1_1280_512_40_height",
    # and on the merge gate's device: the same forms, an odd count of channel tiles, a 32-bit accumulator.
    "inplace_1x1_128_64_8x44",
    "cells_1x1_256_128_8x68",
    "cells_1x1_512_128_8x52_fp32",
    "cells_1x1s2_64_256_48",
    "resnet50_layer3_downsample_lofi",
    "spans_4x4_16_64_26x51",
    "yolov8s_1x1_128_80_40",
    # NEO_CHANNELS: two N groups, whose clusters send their output through their writers, with four channel tiles a
    # NEO and with one; one N group packing in place, with the weights in slots; clusters beside their bands; single
    # tile-rows; the band in place as one pass; row-pairs with a staged band, also with a 32-bit accumulator.
    "resnet50_layer3_conv3_full",
    "resnet50_layer3_conv1_full",
    "resnet50_layer3_conv3_b16",
    "resnet50_layer3_conv1_b16",
    "neo_channels_3_rows_256",
    "yolov8l_1x1_640_256_80_height",
    "yolov8l_1x1_1024_256_40_height",
    "neo_channels_one_pass_5_rows",
    "neo_channels_row_pairs_fp32",
    # PLANES: the wave through the pipe (one tile-row, two N groups) and the head-first wave, with the bias in the
    # head's rows and without; a 1x1 window and a strided 3x3; on the merge gate's device, passes of two heights over
    # two runs of channel tiles, a 32-bit accumulator, an odd count of channel tiles.
    "planes_3x3_64_32_8x4",
    "planes_3x3_64_64_16x10",
    "yolov8l_3x3_512_64_20",
    "yolov8l_3x3_512_256_20",
    "yolov8l_1x1_1280_512_20",
    "yolov8l_3x3s2_256_256_80",
    "planes_3x3_32_192_45x46",
    "planes_3x3_32_64_45x46_fp32",
    "yolov8l_1x1_256_80_20",
]


def with_values(device, arguments, weight, bias, x=None):
    """Gives a case's call other values than its own: `weight` and `bias` (torch tensors of the case's shapes) as
    bfloat16 host tensors, which the route prepares (where a case passes the native op's preparation of its own
    weight, the route's preparation of a host weight is the same tensor); and `x`, where one is given, for its input,
    in the layout and at the place the case has its own."""
    arguments["weight_tensor"] = ttnn.from_torch(weight, dtype=ttnn.bfloat16)
    arguments["bias_tensor"] = ttnn.from_torch(bias, dtype=ttnn.bfloat16)
    if x is not None:
        given = arguments["input_tensor"]
        place = dict(layout=given.layout)
        if given.storage_type() == ttnn.StorageType.DEVICE:
            place.update(device=device, memory_config=given.memory_config())
            ttnn.deallocate(given)
        arguments["input_tensor"] = ttnn.from_torch(x, dtype=ttnn.bfloat16, **place)


def _runs(numbers, most=32):
    """Ascending integers as text, a run of them as its ends: 0-3, 7, 9-12; of more than `most` runs the first ones
    and the count of all."""
    runs = []
    for n in numbers:
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    text = ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in runs[:most])
    return text if len(runs) <= most else f"{text}, ... ({len(runs)} runs)"


def tiles_of(matrix):
    """A matrix cut into tiles of 32 by 32, as `[tile-rows, tile columns, a tile's values]`: a tile at an edge is
    filled up with zeros."""
    rows, columns = -(-matrix.shape[0] // TILE), -(-matrix.shape[1] // TILE)
    whole = torch.zeros(rows * TILE, columns * TILE, dtype=matrix.dtype)
    whole[: matrix.shape[0], : matrix.shape[1]] = matrix
    return whole.reshape(rows, TILE, columns, TILE).transpose(1, 2).reshape(rows, columns, TILE * TILE)


def assert_every_value(got, expected, detail=None):
    """A call's output against its reference, both `[positions, C_out]`, value for value. A failure names the tiles of
    the output that differ, by the tile-rows (of 32 positions) and the channel tiles they lie in, says of the first of
    them which tile of the reference it holds, if it holds one, and gives its first wrong value, with what
    `detail(position, channel)` says of that value where a test gives one."""
    if torch.equal(got, expected):
        return
    got_tiles, expected_tiles = tiles_of(got), tiles_of(expected)
    wrong = (got_tiles != expected_tiles).any(dim=2)
    row, column = wrong.nonzero()[0].tolist()
    # The reference's tiles that the first wrong tile equals: one of its own tile-row first, then of its channel tile.
    held = (expected_tiles == got_tiles[row, column]).all(dim=2).nonzero().tolist()
    held.sort(key=lambda at: (at[0] != row, at[1] != column))
    source = f"the reference's tile ({held[0][0]}, {held[0][1]})" if held else "no tile of the reference"
    position, channel = (got != expected).nonzero()[0].tolist()
    raise AssertionError(
        f"{int(wrong.sum())} of {wrong.numel()} tiles differ, in tile-rows "
        f"{_runs(wrong.any(dim=1).nonzero().flatten().tolist())} and channel tiles "
        f"{_runs(wrong.any(dim=0).nonzero().flatten().tolist())}; tile ({row}, {column}) (tile-row, channel tile) "
        f"holds {source}; position {position}, channel {channel}: {got[position, channel].item()} "
        f"for {expected[position, channel].item()}" + ("" if detail is None else f"; {detail(position, channel)}")
    )


def output_with_values(name, device, arguments, weight, bias, x=None):
    """The output `[positions, C_out]` of a case's call with the values `weight`, `bias` and, where one is given, the
    input `x`: the call runs on the design the case is there for."""
    with_values(device, arguments, weight, bias, x)
    try:
        route = codegen_route(**query_arguments(arguments))
        assert route["routes"] and _DESIGNS[route["design"]] == ALL_CASES[name][1], route
        output, _, prepared = ttnn.experimental.quasar.conv2d(**arguments)
        got = ttnn.to_torch(output).double().reshape(-1, arguments["out_channels"])
        for t in (output, *prepared):
            ttnn.deallocate(t)
    finally:
        free_input(arguments)  # (nothing of the call stays in L1 behind the test, whatever it finds)
    return got


@quasar_only
@pytest.mark.parametrize("name", EXACT_CASES)
def test_routed_call_gives_every_channel_its_bias(device, name):
    """With a zero weight a routed call's output is the bias in every position, whatever the input: every channel's
    own value, exactly, or zero where the call has a ReLU and the value is negative. No two channels have one value:
    a channel's last seven bits are its value's mantissa and the bits above them its exponent, so each is a bfloat16
    value whatever the count of channels, and every third channel's is negative, so a channel tile holds both signs.
    (The value test's tolerance does not see one channel tile with another one's bias row.)"""
    skip_unless_device_of(name)
    arguments, _, weight, _ = build(name, device)
    c_out = arguments["out_channels"]
    channel = torch.arange(c_out)
    values = torch.ldexp(1 + (channel % 128).double() / 128, channel // 128)
    values = torch.where(channel % 3 == 1, -values, values)
    bias = values.reshape(1, 1, 1, c_out).to(torch.bfloat16)
    assert torch.equal(bias.double().flatten(), values), "the bias is not the values: they are not bfloat16 ones"
    assert values.unique().numel() == c_out, "two channels have one value"
    got = output_with_values(name, device, arguments, torch.zeros_like(weight), bias)
    activation = activation_name(arguments["conv_config"])
    assert activation in (None, "relu"), activation
    expected = values if activation is None else values.clamp(min=0)
    assert_every_value(got, expected.expand(got.shape))


def selecting_weight(c_out, c_in, kernel):
    """A weight `[C_out, C_in, kH, kW]` of ones and zeros with a one in every tile of the weight as the convolution's
    matrix has it: K (the window's taps by its input channels, tap-major) by C_out, in tiles of 32 by 32. Of the K
    tiles of an output channel tile, channel j has its ones in those whose number is j modulo the tile's channels (K
    tiles j, j + 32, ... of a whole tile), or, where the K tiles are fewer than the channels, in the one whose number
    is j modulo their count: one a channel where the K tiles are no more than the tile's channels, as many as it takes
    otherwise. Inside its tile a one stands in the channel's column, in a row 1 to 31 on from the column's number but
    not 16 on, a step that moves on from one channel tile to the next and from one 32 K tiles to the next: a tile is
    no other tile near it, and not its own transpose.
    Every tile holds one more one, in the first half of its first row: the 16 values a kernel writes a second time
    where it hands a weight tile's register back by unpacking the tile's first row again. Its column moves on by one
    from a K tile to the next and by seven from a channel tile to the next: those 16 values are no other tile's near
    it either."""
    taps = kernel[0] * kernel[1]
    k_len = taps * c_in
    k_tiles = -(-k_len // TILE)
    weight = torch.zeros(c_out, k_len)
    for t in range(-(-c_out // TILE)):
        channels = min(TILE, c_out - t * TILE)
        for place in range(max(k_tiles, channels)):
            j, r = place % channels, place % k_tiles
            step = 1 + (t + 5 * (place // TILE)) % 30
            step += step >= 16
            # (K tile r's rows are the K indices 32 r and up; the last K tile may hold fewer than 32)
            weight[t * TILE + j, r * TILE + (j + step) % min(TILE, k_len - r * TILE)] = 1
        for r in range(k_tiles):
            weight[t * TILE + (r + 7 * t) % min(TILE // 2, channels), r * TILE] = 1
    return weight.reshape(c_out, taps, c_in).permute(0, 2, 1).reshape(c_out, c_in, *kernel).to(torch.bfloat16)


def term_at_fault(arguments, x, weight, got, expected, position, channel):
    """What a wrong value of a selecting weight's output says of its channel's terms, over the value's tile-row of
    positions: a term is missing where the output is the reference less that term, and another's where the output is
    the reference with another input of the window (a tap, an input channel) in that term's place. Names the term's
    tile of the weight as (K tile, channel tile)."""
    n, h, w = arguments["batch_size"], arguments["input_height"], arguments["input_width"]
    (kh, kw), (sh, sw) = arguments["kernel_size"], arguments["stride"]
    top, bottom, left, right = padding4(arguments["padding"])
    c_in = weight.shape[1]
    padded = torch.nn.functional.pad(x.double().reshape(n, h, w, c_in), (0, 0, left, right, top, bottom))
    h_out, w_out = _output_dims(arguments)
    first = position // TILE * TILE
    positions = torch.arange(first, min(first + TILE, n * h_out * w_out))
    image, y, column = positions // (h_out * w_out), positions % (h_out * w_out) // w_out, positions % w_out
    # [taps, positions, C_in]: what each tap of the window reads at the positions
    window = torch.stack([padded[image, y * sh + a, column * sw + b] for a in range(kh) for b in range(kw)])
    difference = got[positions, channel] - expected[positions, channel]
    for c, tap in weight[channel].flatten(1).nonzero().tolist():
        term = window[tap, :, c]
        tile = f"weight tile ({(tap * c_in + c) // TILE}, {channel // TILE}) (K tile, channel tile)"
        if torch.equal(difference, -term):
            return f"the term of {tile}, input channel {c} at tap {tap}, is missing"
        others = (window == (difference + term)[None, :, None]).all(dim=1).nonzero().tolist()
        if others:
            tap2, c2 = others[0]
            return (
                f"in the place of the term of {tile}, input channel {c} at tap {tap}, stands input channel {c2} at "
                f"tap {tap2} (K tile {(tap2 * c_in + c2) // TILE})"
            )
    return "no one term of the channel is missing or another input's"


@quasar_only
@pytest.mark.parametrize("name", EXACT_CASES)
def test_routed_call_gives_the_inputs_its_weight_selects(device, name):
    """With a weight of ones and zeros and a zero bias a routed call's output is, channel by channel, the sum of the
    inputs under the channel's ones: as many as it takes for every tile of the weight to hold one, and for every
    tile's first row to hold one in its first half (selecting_weight). The input is whole numbers drawn from a seed,
    from 1 to 255 over the most ones a channel has: bfloat16 values, none of them zero, their sums exact, and no two
    tiles of them alike. So the output is the reference's value for value, with zeros where a tap lies past the
    image's edge, and a tile of it that comes from another place of the input, or through another tile of the weight
    or another tile's first row, is not the reference's: a failure names the tile, and the weight tile whose term is
    missing or another input's. Before the device is asked: every tile of the weight holds a one, every tap and every
    input channel tile is under one, and the reference is whole numbers up to 255."""
    skip_unless_device_of(name)
    arguments, x, weight, bias = build(name, device)
    c_out, c_in, *kernel = weight.shape
    weight = selecting_weight(c_out, c_in, kernel)
    ones = int(weight.flatten(1).sum(dim=1).max())
    generator = torch.Generator().manual_seed(0)
    x = torch.randint(1, 255 // ones + 1, tuple(x.shape), generator=generator).to(torch.bfloat16)
    bias = torch.zeros_like(bias)
    expected = expected_of(arguments, x, weight, bias)[0, 0]
    held = tiles_of(weight.double().flatten(2).permute(2, 1, 0).reshape(-1, c_out)).sum(dim=2)
    assert held.min() > 0, f"tiles of the weight without a one (K tile, channel tile): {(held == 0).nonzero().tolist()}"
    assert weight.flatten(2).sum(dim=(0, 1)).min() > 0, "a tap of the window under no one"
    read = tiles_of(weight.double().sum(dim=(0, 2, 3)).reshape(1, c_in)).sum(dim=2)
    assert read.min() > 0, "an input channel tile under no one"
    assert expected.max() <= 255 and torch.equal(expected, expected.round()), "the reference's sums are not exact"
    got = output_with_values(name, device, arguments, weight, bias, x)
    assert_every_value(
        got, expected, lambda position, channel: term_at_fault(arguments, x, weight, got, expected, position, channel)
    )


# What L1 has free under its lowest tensor at the two calls of ResNet-50 at batch 16 that take the ColumnsPlan
# (layer4_module2.conv2 and layer4_module3.conv2, once the plan's output is placed): the block's residual lies above.
COLUMNS_MODEL_FREE_L1 = (3179968, 3409344)


@quasar_only
@pytest.mark.parametrize("free", COLUMNS_MODEL_FREE_L1)
def test_columns_call_under_the_models_residual(device, free):
    """A ColumnsPlan's program has nothing in L1 but its store, a tensor that the call allocates on every core. With
    a tensor where the model's residual ends, as much of L1 free under it as at the model's call, the store lies
    under that tensor and the call runs the plan: no new program, the plan's own shards, the same output bit for
    bit."""
    name = "resnet50_layer4_conv2_b16_model"
    skip_unless_device_of(name)

    def call():
        arguments, x, weight, bias = build(name, device)
        output, _, prepared = ttnn.experimental.quasar.conv2d(**arguments)
        expected = expected_of(arguments, x, weight, bias)
        got = ttnn.to_torch(output)
        assert_convolution(name, got.double().reshape(expected.shape), expected)
        free_input(arguments)
        for t in (output, *prepared):
            ttnn.deallocate(t)
        return got

    arguments, *_ = build(name, device)
    route = codegen_route(**query_arguments(arguments))
    free_input(arguments)
    assert route["design"] == "ColumnsPlan" and route["static_l1_bytes"] == 0, route
    store = route["store_tiles"] * TILE * TILE * 2
    alone = call()
    entries = device.num_program_cache_entries()
    base = ttnn.get_allocator_base_address(device, ttnn.BufferType.L1)
    bank = ttnn.get_memory_view(device, ttnn.BufferType.L1).total_bytes_per_bank
    assert bank - free - L1_PAGE_BYTES < store <= free, "the store has room under the tensor only"
    parked = park_in_l1(device, base + free)
    try:
        got = call()
        assert device.num_program_cache_entries() == entries, "another program than the ColumnsPlan's ran"
        assert torch.equal(got, alone)
    finally:
        ttnn.deallocate(parked)


# What L1 holds when ResNet-50 at batch 16 calls layer4_module1.downsample: the block's residual, which is the call's
# input (its lowest tensor), and above it the output of the block's first 1x1, which the model has just made and its
# 3x3 takes next: so many bytes a bank at the top of L1.
COLUMNS_S2_MODEL_L1_ABOVE_THE_INPUT = 131072


@quasar_only
def test_columns_stride_2_call_as_the_model_makes_it(device):
    """The one call of ResNet-50 that the native op cannot make (layer4_module1.downsample: its weights as one ring are
    more than a core's L1) runs its ColumnsPlan as the model makes it: L1 holding the first 1x1's output at the top and
    the call's input under it, the plan's output and store allocated below, and the weight and bias float32 on the
    host. The route gives the plan, no other program runs, and the output equals the call's in an empty L1 bit for bit;
    with the model's float32 weights it equals the output for the same tensors converted on the host first."""
    name = "resnet50_layer4_m1_downsample_b16_model"
    skip_unless_device_of(name)

    def call(float32=None):
        arguments, x, weight, bias = build(name, device)
        if float32 is not None:
            float32_weights(arguments, weight, bias, converted=float32 == "converted")
        route = codegen_route(**query_arguments(arguments))
        assert route["routes"] and route["design"] == "ColumnsPlan" and route["strided"], route
        assert route["static_l1_bytes"] == 0, route
        output, _, prepared = ttnn.experimental.quasar.conv2d(**arguments)
        got = ttnn.to_torch(output)
        if float32 is None:
            expected = expected_of(arguments, x, weight, bias)
            assert_convolution(name, got.double().reshape(expected.shape), expected)
        free_input(arguments)
        for t in (output, *prepared):
            ttnn.deallocate(t)
        return got

    alone = call()
    entries = device.num_program_cache_entries()
    # The first 1x1's output first: it takes the top of every bank, and the call's input comes under it.
    above = l1_pages(device, COLUMNS_S2_MODEL_L1_ABOVE_THE_INPUT)
    try:
        base = ttnn.get_allocator_base_address(device, ttnn.BufferType.L1)
        bank = ttnn.get_memory_view(device, ttnn.BufferType.L1).total_bytes_per_bank
        assert device.lowest_occupied_compute_l1_address() == base + bank - COLUMNS_S2_MODEL_L1_ABOVE_THE_INPUT
        got = call()
        assert device.num_program_cache_entries() == entries, "another program than the ColumnsPlan's ran"
        assert torch.equal(got, alone)
        model = call(float32="model")
        converted = call(float32="converted")
        assert device.num_program_cache_entries() == entries, "the model's weights ran another program"
        assert torch.equal(model, converted), "the output is not the converted tensors'"
    finally:
        ttnn.deallocate(above)


# What ResNet-50's L1 holds beside layer4_module1.conv2's input when the model makes that call at batch 16: the
# downsample's output, which the model has moved under the input (the first 1x1's output, at the top of every bank).
COLUMNS_WINDOW_S2_MODEL_L1_UNDER_THE_INPUT = 131072


@quasar_only
def test_columns_window_stride_2_call_as_the_model_makes_it(device):
    """ResNet-50's 3x3 at stride 2 of layer 4 runs its ColumnsPlan as the model makes the call: L1 holding the call's
    input at the top of every bank and the downsample's output under it, the plan's output and its store allocated
    below, and the weight and bias float32 on the host. The route gives the plan, no other program runs, and the
    output equals the call's in an empty L1 bit for bit; with the model's float32 weights it equals the output for
    the same tensors converted on the host first."""
    name = "resnet50_layer4_m1_conv2_b16_model"
    skip_unless_device_of(name)

    def call(float32=None, under=0):
        arguments, x, weight, bias = build(name, device)
        parked = l1_pages(device, under) if under else None
        try:
            if under:
                base = ttnn.get_allocator_base_address(device, ttnn.BufferType.L1)
                bank = ttnn.get_memory_view(device, ttnn.BufferType.L1).total_bytes_per_bank
                shard = arguments["input_tensor"].memory_config().shard_spec.shape
                held = shard[0] * shard[1] * 2 + under
                assert device.lowest_occupied_compute_l1_address() == base + bank - held
            if float32 is not None:
                float32_weights(arguments, weight, bias, converted=float32 == "converted")
            route = codegen_route(**query_arguments(arguments))
            assert route["routes"] and route["design"] == "ColumnsPlan" and route["strided"], route
            assert route["chain"] and route["static_l1_bytes"] == 0, route
            output, _, prepared = ttnn.experimental.quasar.conv2d(**arguments)
            got = ttnn.to_torch(output)
            if float32 is None:
                expected = expected_of(arguments, x, weight, bias)
                assert_convolution(name, got.double().reshape(expected.shape), expected)
            for t in (output, *prepared):
                ttnn.deallocate(t)
        finally:
            free_input(arguments)
            if parked is not None:
                ttnn.deallocate(parked)
        return got

    device.clear_program_cache()
    alone = call()
    entries = device.num_program_cache_entries()
    got = call(under=COLUMNS_WINDOW_S2_MODEL_L1_UNDER_THE_INPUT)
    assert device.num_program_cache_entries() == entries, "another program than the ColumnsPlan's ran"
    assert torch.equal(got, alone)
    model = call(float32="model", under=COLUMNS_WINDOW_S2_MODEL_L1_UNDER_THE_INPUT)
    converted = call(float32="converted", under=COLUMNS_WINDOW_S2_MODEL_L1_UNDER_THE_INPUT)
    assert device.num_program_cache_entries() == entries, "the model's weights ran another program"
    assert torch.equal(model, converted), "the output is not the converted tensors'"


@quasar_only
def test_columns_call_without_room_for_its_store(device, expect_error):
    """Where L1 has no free block of the size of a ColumnsPlan's store, the plan does not run and leaves nothing in
    L1: the call is the native op's. For this call the native op's own program needs more of L1 under the tensors
    than the store's size, so it refuses the call there as it does when it is asked directly: no L1 in which the
    native op runs this call lacks the room for the store. The route's answer does not depend on what L1 holds, and
    with the room back the call runs the ColumnsPlan again, from the cache."""
    name = "resnet50_layer4_conv2_b16_model"
    skip_unless_device_of(name)

    def route():
        arguments, *_ = build(name, device)
        answer = dict(codegen_route(**query_arguments(arguments)))
        free_input(arguments)
        return answer

    def call():
        arguments, x, weight, bias = build(name, device)
        output, _, prepared = ttnn.experimental.quasar.conv2d(**arguments)
        expected = expected_of(arguments, x, weight, bias)
        got = ttnn.to_torch(output)
        assert_convolution(name, got.double().reshape(expected.shape), expected)
        free_input(arguments)
        for t in (output, *prepared):
            ttnn.deallocate(t)
        return got

    def allocated():
        return ttnn.get_memory_view(device, ttnn.BufferType.L1).total_bytes_allocated_per_bank

    roomy = route()
    assert roomy["design"] == "ColumnsPlan" and roomy["static_l1_bytes"] == 0, roomy
    store = roomy["store_tiles"] * TILE * TILE * 2
    # (the programs counted are this test's: an earlier test of the session may have cached the native op's)
    device.clear_program_cache()
    alone = call()
    entries = device.num_program_cache_entries()
    # Pages a store's size apart from the allocator's base up: less than the store free under, between and above them.
    base = ttnn.get_allocator_base_address(device, ttnn.BufferType.L1)
    bank = ttnn.get_memory_view(device, ttnn.BufferType.L1).total_bytes_per_bank
    parked = [park_in_l1(device, base + store - L1_PAGE_BYTES)]
    try:
        for address in range(base + 2 * store - L1_PAGE_BYTES, base + bank - L1_PAGE_BYTES, store):
            filler = l1_pages(device, base + bank - address - L1_PAGE_BYTES)
            parked.append(l1_pages(device, L1_PAGE_BYTES))
            ttnn.deallocate(filler)
            assert parked[-1].buffer_address() == address
        assert ttnn.get_memory_view(device, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank < store
        assert route() == roomy
        crowded = allocated()
        for conv in (force_native, ttnn.experimental.quasar.conv2d):
            arguments, *_ = build(name, device)
            try:
                with expect_error(RuntimeError, "clash with L1 buffers"):
                    conv(**arguments)
            finally:
                free_input(arguments)
        # (the native op's program is cached before L1 is checked for it)
        crowded_entries = device.num_program_cache_entries()
        assert (
            crowded_entries == entries + 1
        ), "more than the native op's program: one of the route's, without its store?"
        assert allocated() == crowded, "the call left something in L1"
    finally:
        for t in parked:
            ttnn.deallocate(t)
    again = call()
    assert device.num_program_cache_entries() == crowded_entries, "another program than the ColumnsPlan's ran"
    assert torch.equal(again, alone)


@quasar_only
def test_columns_stride_2_call_without_room_for_its_store(device, expect_error):
    """Where L1 has no free block of the size of its store, the ColumnsPlan at stride 2 does not run and leaves
    nothing in L1: the call is the native op's. This call the native op cannot make in any L1 (it holds the weights as
    one ring, more than a core's L1), so there the caller gets the native op's own refusal, the one that
    `conv2d_force_native` gives. The route's answer does not depend on what L1 holds, and with the room back the call
    runs the plan again, from the cache."""
    name = "resnet50_layer4_m1_downsample_b16_model"
    skip_unless_device_of(name)

    def route():
        arguments, *_ = build(name, device)
        answer = dict(codegen_route(**query_arguments(arguments)))
        free_input(arguments)
        return answer

    def call():
        arguments, x, weight, bias = build(name, device)
        output, _, prepared = ttnn.experimental.quasar.conv2d(**arguments)
        expected = expected_of(arguments, x, weight, bias)
        got = ttnn.to_torch(output)
        assert_convolution(name, got.double().reshape(expected.shape), expected)
        free_input(arguments)
        for t in (output, *prepared):
            ttnn.deallocate(t)
        return got

    def allocated():
        return ttnn.get_memory_view(device, ttnn.BufferType.L1).total_bytes_allocated_per_bank

    roomy = route()
    assert roomy["design"] == "ColumnsPlan" and roomy["strided"] and roomy["static_l1_bytes"] == 0, roomy
    store = roomy["store_tiles"] * TILE * TILE * 2
    alone = call()
    # Pages a store's size apart from the allocator's base up: less than the store free under, between and above them.
    base = ttnn.get_allocator_base_address(device, ttnn.BufferType.L1)
    bank = ttnn.get_memory_view(device, ttnn.BufferType.L1).total_bytes_per_bank
    parked = [park_in_l1(device, base + store - L1_PAGE_BYTES)]
    try:
        for address in range(base + 2 * store - L1_PAGE_BYTES, base + bank - L1_PAGE_BYTES, store):
            filler = l1_pages(device, base + bank - address - L1_PAGE_BYTES)
            parked.append(l1_pages(device, L1_PAGE_BYTES))
            ttnn.deallocate(filler)
            assert parked[-1].buffer_address() == address
        assert ttnn.get_memory_view(device, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank < store
        assert route() == roomy
        crowded = allocated()
        for conv in (force_native, ttnn.experimental.quasar.conv2d):
            arguments, *_ = build(name, device)
            with expect_error(RuntimeError, "ring size"):
                conv(**arguments)
            free_input(arguments)
            assert allocated() == crowded, "the call left something in L1"
    finally:
        for t in parked:
            ttnn.deallocate(t)
    entries = device.num_program_cache_entries()
    again = call()
    assert device.num_program_cache_entries() == entries, "another program than the ColumnsPlan's ran"
    assert torch.equal(again, alone)


@quasar_only
def test_columns_stride_2_rule_refuses_a_tiled_image_with_padded_rows(device):
    """The ColumnsPlan at stride 2 takes a tile-row for 32 sticks, as the LanesPlan at stride 2 does (IMAGE_ROWS_CASES
    has that plan's two calls): layer4_module1.downsample's shapes on a tensor that keeps the image's shape (W = 14:
    padded rows), in 25 shards whose output the native op would put a tile-row a shard on the same cores, are not its
    call. Only the route is asked: nothing else makes this call (the native op holds its weights as one ring, more
    than a core's L1)."""
    if on_grid_device():
        pytest.skip("runs on the full device")
    x, weight, bias = random_values(16, 14, 14, 1024, 2048, (1, 1), nhwc=True)
    arguments = _image_rows_arguments(device, x, weight, bias, 1, 2, 25, 288)
    route = codegen_route(**query_arguments(arguments))
    free_input(arguments)
    assert route["design"] != "ColumnsPlan", route


# A 1x1 window at stride 2 whose input's channel tiles are no whole units of the pass that the plans at stride 2 start
# with: the engines of a core that holds a shard copy them in units of eight (half of DEST), and ten or twelve channel
# tiles are neither one unit nor whole units. The calls are layer 4's downsample with such an input: asked for height
# shards the LanesPlan's rule at stride 2 meets them, asked for no shard layout the ColumnsPlan's does. (C_in, C_out,
# the call asks for height shards.)
PASS_UNIT_CASES = {
    "320_height": (320, 512, True),
    "384_height": (384, 512, True),
    "320": (320, 512, False),
    "384": (384, 2048, False),
}


@quasar_only
@pytest.mark.parametrize("name", list(PASS_UNIT_CASES))
def test_stride_2_plans_leave_channel_tiles_that_are_no_whole_pass_units(device, name):
    """Neither plan at stride 2 has a kernel for an input whose channel tiles are no whole units of its pass (the
    kernel does not build). The route gives such a call to another design or to the native op, and the call gives the
    convolution."""
    if on_grid_device():
        pytest.skip("runs on the full device")
    c_in, c_out, height = PASS_UNIT_CASES[name]
    asked = dict(reshard_if_not_optimal=True) if height else dict(shard_layout=None)
    builder = _resnet(14, 14, c_in, c_out, (1, 1), (2, 2), activation=None, **{**_model_input(128), **asked})
    arguments, x, weight, bias = builder(device)
    arguments["compute_config"] = device_config(device, arguments["compute_config"])
    route = dict(codegen_route(**query_arguments(arguments)))
    assert route["design"] not in ("LanesPlan", "ColumnsPlan"), route
    output, _, prepared = ttnn.experimental.quasar.conv2d(**arguments)
    expected = expected_of(arguments, x, weight, bias)
    got = ttnn.to_torch(output).double().reshape(expected.shape)
    free_input(arguments)
    for t in (output, *prepared):
        ttnn.deallocate(t)
    assert pcc(got, expected) >= MIN_PCC and relative_rms(got, expected) <= MAX_RELATIVE_RMS, route


# The ColumnsPlan's 3x3 window: the core of a shard of the output reads its tile-row's real rows home from the cores of
# the parts they lie in, and has room for two parts. A part is a share of the padded grid's tile-rows; on small images
# at a small batch it is a tile-row or two, and the 32 positions of one tile-row of the output, with the grid's zero
# columns and rows between them, then lie in three parts. (The window's stride, the image's side, the batch, the rows
# of a shard of the input, and whether the call is the ColumnsPlan's.)
COLUMNS_HOME_PARTS_CASES = {
    # the padded grid's 6 tile-rows are 2, 2, 1 and 1 a part: the fourth tile-row of the output lies in three
    "3x3_7_b3": (1, 7, 3, 32, False),
    # the same grid, as the output's of the window at stride 2
    "3x3s2_14_b3": (2, 14, 3, 128, False),
    # 8 tile-rows, 2 a part: every tile-row of the output lies in two parts at most
    "3x3_7_b4": (1, 7, 4, 32, True),
}


@quasar_only
@pytest.mark.parametrize("name", list(COLUMNS_HOME_PARTS_CASES))
def test_columns_plan_takes_a_call_whose_rows_come_home_from_two_parts(device, name):
    """The ColumnsPlan takes a 3x3 call only where the real rows of every tile-row of the output lie in two parts at
    most: the route gives a call where they lie in three to another design or to the native op, the call next to it
    in size stays the plan's, and each gives the convolution."""
    if on_grid_device():
        pytest.skip("runs on the full device")
    stride, side, n, shard_rows, columns = COLUMNS_HOME_PARTS_CASES[name]
    if stride == 1:
        where = _model_input(shard_rows)
    else:
        where = {**_model_input(shard_rows, act_block_h_override=0), "reshard_if_not_optimal": True}
    builder = _resnet(side, side, 512, 512, (3, 3), (stride, stride), (1, 1), n=n, **where)
    arguments, x, weight, bias = builder(device)
    arguments["compute_config"] = device_config(device, arguments["compute_config"])
    route = dict(codegen_route(**query_arguments(arguments)))
    assert (route["design"] == "ColumnsPlan") == columns, route
    output, _, prepared = ttnn.experimental.quasar.conv2d(**arguments)
    expected = expected_of(arguments, x, weight, bias)
    got = ttnn.to_torch(output).double().reshape(expected.shape)
    free_input(arguments)
    for t in (output, *prepared):
        ttnn.deallocate(t)
    assert pcc(got, expected) >= MIN_PCC and relative_rms(got, expected) <= MAX_RELATIVE_RMS, route


# --- The plan the codegen route decides for each case (the models' calls, the merge gate's and SHAPE_CASES): its
# design and the fields of the plan that decide the program (the route query's fields beside its gates). A change to
# the planner that changes one of these changes the program a call runs; update the table only with a reason ---

EXPECTED_PLANS = {
    "resnet50_layer2_conv2_full": {
        "design": "PadPlan",
        "g_m": 7,
        "g_n": 4,
        "rounds_per_group": 1,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 28,
        "wp": 32,
        "grid_cores": 32,
        "group_rows": 4,
        "stair": True,
        "stair_len": 1,
        "stair_passes": 1,
        "blocks": False,
        "head_wave": True,
    },
    "resnet50_layer3_conv2_full": {
        "design": "Plan",
        "g_m": 2,
        "g_n": 4,
        "rounds_per_group": 1,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 7,
        "window_in_place": False,
    },
    "resnet50_layer3_conv3_full": {
        "design": "NeoChannelsPlan",
        "g_m": 4,
        "g_n": 2,
        "rounds_per_group": 1,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 7,
        "head_wave": True,
        "head_share_rows": [1, 3, 4],
        "wmc_shares": 3,
        "wmc_bias_inject": True,
        "head_bias_rows": True,
        "n_neo": 4,
        "pass_rows": 2,
        "n_sub": 4,
        "wslot": False,
        "cores": [
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 0),
            (0, 1),
            (1, 1),
            (2, 1),
            (3, 1),
        ],
        "output_through_writer": True,
    },
    "resnet50_layer3_conv1_full": {
        "design": "NeoChannelsPlan",
        "g_m": 4,
        "g_n": 2,
        "rounds_per_group": 1,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 7,
        "head_wave": True,
        "head_share_rows": [6, 10, 16],
        "wmc_shares": 3,
        "wmc_bias_inject": True,
        "head_bias_rows": False,
        "n_neo": 1,
        "pass_rows": 2,
        "n_sub": 1,
        "wslot": False,
        "cores": [
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 0),
            (0, 1),
            (1, 1),
            (2, 1),
            (3, 1),
        ],
        "output_through_writer": True,
    },
    "resnet50_layer4_conv2_b16": {
        "design": "Plan",
        "g_m": 4,
        "g_n": 4,
        "rounds_per_group": 1,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 28,
        "window_in_place": False,
    },
    "base_3x3s2_512_256_16_b4": {
        "design": "Plan",
        "g_m": 2,
        "g_n": 4,
        "rounds_per_group": 1,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 32,
        "window_in_place": False,
    },
    "base_3x3s2_512_64_28_b1_4x7": {
        "design": "Plan",
        "g_m": 2,
        "g_n": 2,
        "rounds_per_group": 1,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 224,
        "window_in_place": False,
    },
    "native_3x3s2_512_64_32_b1_2x16": {
        "design": None,
        "plan_refusal": NO_PLAN_FITS,
    },
    "resnet50_stem_folded_b16": {
        "design": "SpansPlan",
        "g_m": 32,
        "g_n": 1,
        "rounds_per_group": 196,
        "m_b": 1,
        "out_dram": False,
        "taps_regime": False,
        "spans_regime": False,
        "host_upload": "",
        "in_shard_rows": 8464,
        "static_l1_bytes": 0,
        "rows": 196,
        "neo_rows": 49,
        "seam_head_rows": 59,
        "seam_tail_rows": 0,
        "store_tiles": 129,
        "staged": True,
    },
    "resnet50_layer2_downsample_b16": {
        "design": "Plan",
        "g_m": 31,
        "g_n": 1,
        "rounds_per_group": 2,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 1568,
        "window_in_place": False,
        "group_rows": 13,
        "pass_rows": 4,
        "n_sub": 2,
    },
    "yolov8l_1x1_320_128_160": {
        "design": "PlanesPlan",
        "g_m": 16,
        "g_n": 2,
        "rounds_per_group": 50,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 1600,
        "wave": "head",
        "head_share_rows": [3, 7],
        "wmc_shares": 2,
        "wmc_bias_inject": True,
        "head_bias_rows": True,
        "neo_rows": 13,
        "neo_passes": [2, 2, 2, 2, 2, 3],
        "block_rows": 3,
        "n_sub": 2,
    },
    "yolov8l_1x1_768_128_80": {
        "design": "PlanesPlan",
        "g_m": 8,
        "g_n": 4,
        "rounds_per_group": 25,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 800,
        "wave": "head",
        "head_share_rows": [8, 16],
        "wmc_shares": 2,
        "wmc_bias_inject": True,
        "head_bias_rows": True,
        "neo_rows": 7,
        "neo_passes": [1, 1, 1, 1, 1, 1, 1],
        "block_rows": 1,
        "n_sub": 1,
    },
    "yolov8l_1x1_128_64_160": {
        "design": "Plan",
        "g_m": 25,
        "g_n": 1,
        "rounds_per_group": 4,
        "m_b": 2,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 1024,
        "window_in_place": False,
        "group_rows": 0,
        "pass_rows": 2,
        "n_sub": 2,
    },
    "inplace_1x1_128_64_8x12": {
        "design": "Plan",
        "g_m": 1,
        "g_n": 1,
        "rounds_per_group": 1,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 96,
        "window_in_place": True,
        "group_rows": 4,
        "pass_rows": 4,
        "n_sub": 2,
    },
    "yolov8l_3x3s2_512_512_40": {
        "design": "Plan",
        "g_m": 2,
        "g_n": 4,
        "rounds_per_group": 1,
        "m_b": 2,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 256,
        "window_in_place": False,
    },
    "yolov8l_1x1_1280_512_20": {
        "design": "PlanesPlan",
        "g_m": 7,
        "g_n": 4,
        "rounds_per_group": 2,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 64,
        "wave": "head",
        "head_share_rows": [4, 6, 6, 6, 6, 6, 6],
        "wmc_shares": 7,
        "wmc_bias_inject": True,
        "head_bias_rows": False,
        "neo_rows": 1,
        "neo_passes": [1],
        "block_rows": 1,
        "n_sub": 4,
    },
    "resnet50_layer3_conv2_b16": {
        "design": "PadPlan",
        "g_m": 16,
        "g_n": 2,
        "rounds_per_group": 1,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 98,
        "wp": 16,
        "grid_cores": 32,
        "group_rows": 7,
        "stair": True,
        "stair_len": 7,
        "stair_passes": 1,
        "blocks": False,
        "head_wave": True,
    },
    "resnet50_layer2_conv2_b16": {
        "design": "PadPlan",
        "g_m": 32,
        "g_n": 1,
        "rounds_per_group": 2,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 392,
        "wp": 32,
        "grid_cores": 32,
        "group_rows": 14,
        "stair": True,
        "stair_len": 8,
        "stair_passes": 2,
        "blocks": True,
        "block_rows": 4,
        "block_late_rows": 3,
        "block_late_round": 1,
        "head_wave": True,
    },
    "resnet50_layer1_conv2_b16": {
        "design": "PadPlan",
        "g_m": 32,
        "g_n": 1,
        "rounds_per_group": 7,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 1568,
        "wp": 60,
        "grid_cores": 32,
        "group_rows": 53,
        "stair": True,
        "stair_len": 8,
        "stair_passes": 4,
        "blocks": True,
        "block_rows": 4,
        "block_late_rows": 3,
        "block_late_round": 2,
        "head_wave": True,
    },
    "resnet50_layer3_conv3_b16": {
        "design": "NeoChannelsPlan",
        "g_m": 25,
        "g_n": 1,
        "rounds_per_group": 2,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 98,
        "head_wave": True,
        "head_share_rows": [4, 4, 8, 8, 8],
        "wmc_shares": 5,
        "wmc_bias_inject": True,
        "head_bias_rows": True,
        "n_neo": 8,
        "pass_rows": 4,
        "n_sub": 2,
        "wslot": True,
        "cores": [
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 0),
            (4, 0),
            (5, 0),
            (6, 0),
            (7, 0),
            (0, 1),
            (1, 1),
            (2, 1),
            (3, 1),
            (4, 1),
            (5, 1),
            (6, 1),
            (7, 1),
            (0, 2),
            (1, 2),
            (2, 2),
            (3, 2),
            (4, 2),
            (5, 2),
            (6, 2),
            (7, 2),
            (0, 3),
        ],
        "output_through_writer": False,
    },
    "resnet50_layer3_conv1_b16": {
        "design": "NeoChannelsPlan",
        "g_m": 25,
        "g_n": 1,
        "rounds_per_group": 2,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 98,
        "head_wave": True,
        "head_share_rows": [1, 2, 4, 6, 10, 9],
        "wmc_shares": 6,
        "wmc_bias_inject": True,
        "head_bias_rows": True,
        "n_neo": 2,
        "pass_rows": 4,
        "n_sub": 2,
        "wslot": False,
        "cores": [
            (0, 0),
            (1, 0),
            (2, 0),
            (6, 0),
            (5, 0),
            (7, 0),
            (0, 1),
            (1, 1),
            (2, 1),
            (6, 1),
            (5, 1),
            (7, 1),
            (0, 2),
            (1, 2),
            (2, 2),
            (3, 3),
            (5, 2),
            (6, 2),
            (0, 3),
            (1, 3),
            (2, 3),
            (4, 3),
            (5, 3),
            (6, 3),
            (7, 3),
        ],
        "output_through_writer": True,
    },
    "resnet50_layer1_conv3_b16": {
        "design": "LanesPlan",
        "g_m": 32,
        "g_n": 1,
        "rounds_per_group": 49,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 1568,
        "rows": 49,
        "mode": "one_stream",
        "groups": 1,
        "part_tiles": 4,
        "part_banks": 1,
        "store_tiles": 36,
        "read_window": 8,
        "send_window": 4,
        "spread": False,
        "spread_groups": 0,
    },
    "resnet50_layer2_conv3_b16": {
        "design": "NeoChannelsPlan",
        "g_m": 31,
        "g_n": 1,
        "rounds_per_group": 13,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 392,
        "head_wave": True,
        "head_share_rows": [2, 2, 4],
        "wmc_shares": 3,
        "wmc_bias_inject": True,
        "head_bias_rows": True,
        "n_neo": 4,
        "pass_rows": 4,
        "n_sub": 2,
        "wslot": True,
        "cores": [
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 0),
            (4, 0),
            (5, 0),
            (6, 0),
            (7, 0),
            (0, 1),
            (1, 1),
            (2, 1),
            (3, 1),
            (4, 1),
            (5, 1),
            (6, 1),
            (7, 1),
            (0, 2),
            (1, 2),
            (2, 2),
            (3, 2),
            (4, 2),
            (5, 2),
            (6, 2),
            (7, 2),
            (0, 3),
            (1, 3),
            (2, 3),
            (3, 3),
            (4, 3),
            (5, 3),
            (6, 3),
        ],
    },
    "resnet50_stem_folded_b16_model": {
        "design": "SpansPlan",
        "g_m": 32,
        "g_n": 1,
        "rounds_per_group": 196,
        "m_b": 1,
        "out_dram": False,
        "taps_regime": False,
        "spans_regime": False,
        "host_upload": "",
        "in_shard_rows": 6613,
        "static_l1_bytes": 0,
        "rows": 196,
        "neo_rows": 49,
        "seam_head_rows": 2,
        "seam_tail_rows": 2,
        "store_tiles": 30,
        "staged": False,
        "own_slack_sticks": 58,
    },
    "row_pass_3x3_64_64_56_b16_31x52": {
        "design": "PadPlan",
        "g_m": 32,
        "g_n": 1,
        "rounds_per_group": 7,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 1664,
        "wp": 60,
        "grid_cores": 32,
        "group_rows": 53,
        "stair": True,
        "stair_len": 8,
        "stair_passes": 4,
        "blocks": True,
        "block_rows": 4,
        "block_late_rows": 3,
        "block_late_round": 2,
        "head_wave": True,
        "row_pass": True,
    },
    "resnet50_layer2_m1_downsample_b16_model": {
        "design": "LanesPlan",
        "g_m": 31,
        "g_n": 1,
        "rounds_per_group": 13,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 1568,
        "rows": 13,
        "strided": True,
        "export_rows": 800,
        "band_rows": 416,
        "mode": "one_stream",
        "groups": 2,
        "part_tiles": 4,
        "part_banks": 1,
        "store_tiles": 491,
        "read_window": 5,
        "send_window": 4,
    },
    "resnet50_layer3_m1_downsample_b16_model": {
        "design": "LanesPlan",
        "g_m": 25,
        "g_n": 1,
        "rounds_per_group": 4,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 416,
        "rows": 4,
        "strided": True,
        "export_rows": 224,
        "band_rows": 128,
        "mode": "one_sender",
        "groups": 4,
        "part_tiles": 4,
        "part_banks": 1,
        "store_tiles": 868,
        "read_window": 6,
        "send_window": 4,
    },
    "lanes_s2_1x1_512_1024_28_b16_16x26": {
        "design": "LanesPlan",
        "g_m": 25,
        "g_n": 1,
        "rounds_per_group": 4,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 832,
        "rows": 4,
        "strided": True,
        "export_rows": 416,
        "band_rows": 128,
        "mode": "one_sender",
        "groups": 4,
        "part_tiles": 4,
        "part_banks": 1,
        "store_tiles": 964,
        "read_window": 6,
        "send_window": 4,
    },
    "resnet50_layer3_conv2_b16_model": {
        "design": "PadPlan",
        "g_m": 16,
        "g_n": 2,
        "rounds_per_group": 1,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 128,
        "wp": 16,
        "grid_cores": 32,
        "group_rows": 7,
        "stair": True,
        "stair_len": 7,
        "stair_passes": 1,
        "blocks": False,
        "head_wave": True,
        "row_pass": True,
    },
    "resnet50_layer1_conv2_b16_model_32x49": {
        "design": "PadPlan",
        "g_m": 32,
        "g_n": 1,
        "rounds_per_group": 7,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 1568,
        "wp": 60,
        "grid_cores": 32,
        "group_rows": 53,
        "stair": True,
        "stair_len": 8,
        "stair_passes": 4,
        "blocks": True,
        "block_rows": 4,
        "block_late_rows": 3,
        "block_late_round": 2,
        "head_wave": True,
        "row_pass": True,
    },
    "resnet50_layer2_conv2_b16_model_31x13": {
        "design": "PadPlan",
        "g_m": 32,
        "g_n": 1,
        "rounds_per_group": 2,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 416,
        "wp": 32,
        "grid_cores": 32,
        "group_rows": 14,
        "stair": True,
        "stair_len": 8,
        "stair_passes": 2,
        "blocks": True,
        "block_rows": 4,
        "block_late_rows": 3,
        "block_late_round": 1,
        "head_wave": True,
        "row_pass": True,
    },
    "row_pass_3x3_128_128_28_b16_32x13": {
        "design": "PadPlan",
        "g_m": 32,
        "g_n": 1,
        "rounds_per_group": 2,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 416,
        "wp": 32,
        "grid_cores": 32,
        "group_rows": 14,
        "stair": True,
        "stair_len": 8,
        "stair_passes": 2,
        "blocks": True,
        "block_rows": 4,
        "block_late_rows": 3,
        "block_late_round": 1,
        "head_wave": True,
        "row_pass": True,
    },
    "resnet50_layer3_conv1_b16_model": {
        "design": "LanesPlan",
        "g_m": 25,
        "g_n": 1,
        "rounds_per_group": 4,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 128,
        "rows": 4,
        "mode": "one_sender",
        "groups": 1,
        "part_tiles": 4,
        "part_banks": 1,
        "store_tiles": 461,
        "read_window": 6,
        "send_window": 4,
        "spread": True,
        "spread_groups": 1,
    },
    "resnet50_layer3_conv3_b16_model": {
        "design": "LanesPlan",
        "g_m": 25,
        "g_n": 1,
        "rounds_per_group": 4,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 128,
        "rows": 4,
        "mode": "one_sender",
        "groups": 4,
        "part_tiles": 4,
        "part_banks": 1,
        "store_tiles": 461,
        "read_window": 6,
        "send_window": 4,
        "bias_rows": True,
        "spread": True,
        "spread_groups": 4,
    },
    "resnet50_layer1_m1_conv1_b16_model": {
        "design": "LanesPlan",
        "g_m": 32,
        "g_n": 1,
        "rounds_per_group": 49,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 1568,
        "rows": 49,
        "mode": "one_stream",
        "groups": 1,
        "part_tiles": 2,
        "part_banks": 2,
        "store_tiles": 13,
        "read_window": 8,
        "send_window": 4,
        "spread": False,
        "spread_groups": 0,
    },
    "resnet50_layer1_m1_downsample_b16_model": {
        "design": "LanesPlan",
        "g_m": 32,
        "g_n": 1,
        "rounds_per_group": 49,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 1568,
        "rows": 49,
        "mode": "one_stream",
        "groups": 1,
        "part_tiles": 4,
        "part_banks": 1,
        "store_tiles": 36,
        "read_window": 8,
        "send_window": 4,
        "spread": False,
        "spread_groups": 0,
    },
    "resnet50_layer2_m1_conv2_b16_model": {
        "design": "LanesPlan",
        "g_m": 31,
        "g_n": 1,
        "rounds_per_group": 13,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 1568,
        "rows": 13,
        "strided": True,
        "local": True,
        "cap_rows": 14,
        "export_rows": 800,
        "band_tiles": 60,
        "mode": "one_stream",
        "groups": 1,
        "part_tiles": 4,
        "part_banks": 2,
        "store_tiles": 744,
        "read_window": 5,
        "send_window": 4,
    },
    "resnet50_layer2_m1_conv3_b16_model": {
        "design": "LanesPlan",
        "g_m": 31,
        "g_n": 1,
        "rounds_per_group": 13,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 416,
        "rows": 13,
        "mode": "one_stream",
        "groups": 2,
        "part_tiles": 4,
        "part_banks": 1,
        "store_tiles": 106,
        "read_window": 8,
        "send_window": 4,
        "spread": False,
        "spread_groups": 0,
    },
    "resnet50_layer3_m1_conv2_b16_model": {
        "design": "LanesPlan",
        "g_m": 25,
        "g_n": 1,
        "rounds_per_group": 4,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 416,
        "rows": 4,
        "strided": True,
        "local": True,
        "cap_rows": 4,
        "export_rows": 224,
        "band_tiles": 40,
        "mode": "one_sender",
        "groups": 1,
        "part_tiles": 4,
        "part_banks": 1,
        "store_tiles": 1086,
        "read_window": 6,
        "send_window": 4,
    },
    "resnet50_layer4_conv2_b16_model": {
        "design": "ColumnsPlan",
        "chain": False,
        "chain_block_sticks": 0,
        "g_m": 4,
        "g_n": 8,
        "rounds_per_group": 8,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 32,
        "delivery": "relay",
        "sweeps": 1,
        "column_tiles": 2,
        "padded_tile_rows": 32,
        "part_rows": 8,
        "slots": 146,
        "stream_tiles": 439,
        "band_tiles": 137,
        "store_tiles": 608,
        "read_window": 5,
        "send_window": 2,
        "static_l1_bytes": 0,
    },
    "columns_s2_relay_1x1_1024_2048_14_b4": {
        "design": "ColumnsPlan",
        "chain": True,
        "chain_block_sticks": 8,
        "g_m": 4,
        "g_n": 8,
        "rounds_per_group": 2,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 128,
        "delivery": "relay",
        "strided": True,
        "sweeps": 4,
        "column_tiles": 8,
        "padded_tile_rows": 7,
        "part_rows": 2,
        "slots": 133,
        "stream_tiles": 400,
        "band_tiles": 64,
        "twin_tiles": 64,
        "store_tiles": 544,
        "read_window": 5,
        "send_window": 2,
        "static_l1_bytes": 0,
    },
    "resnet50_layer4_m1_downsample_b16_model": {
        "design": "ColumnsPlan",
        "chain": True,
        "chain_block_sticks": 8,
        "g_m": 4,
        "g_n": 8,
        "rounds_per_group": 7,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 128,
        "delivery": "multicast",
        "strided": True,
        "sweeps": 4,
        "column_tiles": 8,
        "padded_tile_rows": 25,
        "part_rows": 7,
        "slots": 133,
        "stream_tiles": 400,
        "band_tiles": 224,
        "twin_tiles": 64,
        "store_tiles": 744,
        "read_window": 5,
        "send_window": 4,
        "static_l1_bytes": 0,
    },
    "resnet50_layer4_m1_conv2_b16_model": {
        "design": "ColumnsPlan",
        "g_m": 4,
        "g_n": 8,
        "rounds_per_group": 8,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 128,
        "delivery": "multicast",
        "strided": True,
        "chain": True,
        "chain_block_sticks": 16,
        "sweeps": 1,
        "column_tiles": 2,
        "padded_tile_rows": 32,
        "part_rows": 8,
        "slots": 146,
        "stream_tiles": 439,
        "band_tiles": 541,
        "twin_tiles": 64,
        "store_tiles": 1060,
        "read_window": 5,
        "send_window": 4,
        "static_l1_bytes": 0,
    },
    "columns_s2_3x3_256_512_8_b2": {
        "design": "ColumnsPlan",
        "g_m": 4,
        "g_n": 8,
        "rounds_per_group": 1,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 128,
        "delivery": "multicast",
        "strided": True,
        "chain": True,
        "chain_block_sticks": 32,
        "sweeps": 1,
        "column_tiles": 2,
        "padded_tile_rows": 2,
        "part_rows": 1,
        "slots": 74,
        "stream_tiles": 223,
        "band_tiles": 58,
        "twin_tiles": 32,
        "store_tiles": 315,
        "read_window": 5,
        "send_window": 4,
        "static_l1_bytes": 0,
    },
    "columns_two_sweeps_3x3_128_1024_7_b16": {
        "design": "ColumnsPlan",
        "chain": False,
        "chain_block_sticks": 0,
        "g_m": 4,
        "g_n": 8,
        "rounds_per_group": 8,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 32,
        "delivery": "relay",
        "sweeps": 2,
        "column_tiles": 4,
        "padded_tile_rows": 32,
        "part_rows": 8,
        "slots": 75,
        "stream_tiles": 226,
        "band_tiles": 35,
        "store_tiles": 297,
        "read_window": 5,
        "send_window": 2,
        "static_l1_bytes": 0,
    },
    "yolov8l_3x3_256_256_80": {
        "design": "PlanesPlan",
        "g_m": 8,
        "g_n": 4,
        "rounds_per_group": 25,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 2880,
        "wave": "head",
        "head_share_rows": [2, 10, 10, 10, 10, 10, 10, 10],
        "wmc_shares": 8,
        "wmc_bias_inject": True,
        "head_bias_rows": True,
        "neo_rows": 7,
        "neo_passes": [2, 2, 3],
        "block_rows": 3,
        "n_sub": 2,
    },
    "yolov8l_3x3_256_64_80": {
        "design": "PlanesPlan",
        "g_m": 16,
        "g_n": 2,
        "rounds_per_group": 13,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 1728,
        "wave": "head",
        "head_share_rows": [9, 12, 15, 18, 18],
        "wmc_shares": 5,
        "wmc_bias_inject": True,
        "head_bias_rows": True,
        "neo_rows": 4,
        "neo_passes": [2, 2],
        "block_rows": 2,
        "n_sub": 1,
    },
    "yolov8l_3x3_256_256_40": {
        "design": "PlanesPlan",
        "g_m": 7,
        "g_n": 4,
        "rounds_per_group": 8,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 1008,
        "wave": "head",
        "head_share_rows": [6, 11, 11, 11, 11, 11, 11],
        "wmc_shares": 7,
        "wmc_bias_inject": True,
        "head_bias_rows": False,
        "neo_rows": 2,
        "neo_passes": [2],
        "block_rows": 2,
        "n_sub": 2,
    },
    "yolov8l_3x3s2_128_256_160": {
        "design": "PlanesPlan",
        "g_m": 8,
        "g_n": 4,
        "rounds_per_group": 25,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 5040,
        "wave": "head",
        "head_share_rows": [4, 8, 8, 8, 8],
        "wmc_shares": 5,
        "wmc_bias_inject": True,
        "head_bias_rows": True,
        "neo_rows": 7,
        "neo_passes": [2, 2, 3],
        "block_rows": 3,
        "n_sub": 2,
    },
    "yolov8l_3x3_128_128_80": {
        "design": "PlanesPlan",
        "g_m": 8,
        "g_n": 4,
        "rounds_per_group": 25,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 2880,
        "wave": "head",
        "head_share_rows": [6, 15, 15],
        "wmc_shares": 3,
        "wmc_bias_inject": True,
        "head_bias_rows": True,
        "neo_rows": 7,
        "neo_passes": [1, 1, 1, 1, 1, 1, 1],
        "block_rows": 1,
        "n_sub": 1,
    },
    "yolov8l_1x1_1024_256_80": {
        "design": "PlanesPlan",
        "g_m": 8,
        "g_n": 4,
        "rounds_per_group": 25,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 800,
        "wave": "head",
        "head_share_rows": [2, 10, 10, 10],
        "wmc_shares": 4,
        "wmc_bias_inject": True,
        "head_bias_rows": True,
        "neo_rows": 7,
        "neo_passes": [2, 2, 3],
        "block_rows": 3,
        "n_sub": 2,
    },
    "yolov8l_3x3s2_256_512_80": {
        "design": "PlanesPlan",
        "g_m": 8,
        "g_n": 4,
        "rounds_per_group": 7,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 1464,
        "wave": "head",
        "head_share_rows": [2, 10, 10, 10, 10, 10, 10, 10],
        "wmc_shares": 8,
        "wmc_bias_inject": True,
        "head_bias_rows": True,
        "neo_rows": 2,
        "neo_passes": [2],
        "block_rows": 2,
        "n_sub": 4,
    },
    "yolov8l_1x1_2048_512_40": {
        "design": "PlanesPlan",
        "g_m": 8,
        "g_n": 4,
        "rounds_per_group": 7,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 224,
        "wave": "head",
        "head_share_rows": [1, 9, 9, 9, 9, 9, 9, 9],
        "wmc_shares": 8,
        "wmc_bias_inject": True,
        "head_bias_rows": True,
        "neo_rows": 2,
        "neo_passes": [2],
        "block_rows": 2,
        "n_sub": 4,
    },
    "yolov8l_3x3_512_256_40": {
        "design": "PlanesPlan",
        "g_m": 8,
        "g_n": 4,
        "rounds_per_group": 7,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 912,
        "wave": "head",
        "head_share_rows": [4, 20, 20, 20, 20, 20, 20, 20],
        "wmc_shares": 8,
        "wmc_bias_inject": True,
        "head_bias_rows": True,
        "neo_rows": 2,
        "neo_passes": [2],
        "block_rows": 2,
        "n_sub": 2,
    },
    "yolov8l_3x3_512_64_40": {
        "design": "PlanesPlan",
        "g_m": 14,
        "g_n": 2,
        "rounds_per_group": 4,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 624,
        "wave": "head",
        "head_share_rows": [10, 14, 17, 21, 20, 21, 20, 21],
        "wmc_shares": 8,
        "wmc_bias_inject": True,
        "head_bias_rows": False,
        "neo_rows": 1,
        "neo_passes": [1],
        "block_rows": 1,
        "n_sub": 1,
    },
    "yolov8l_1x1_640_256_80": {
        "design": "PlanesPlan",
        "g_m": 8,
        "g_n": 4,
        "rounds_per_group": 25,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 800,
        "wave": "head",
        "head_share_rows": [4, 8, 8],
        "wmc_shares": 3,
        "wmc_bias_inject": True,
        "head_bias_rows": True,
        "neo_rows": 7,
        "neo_passes": [2, 2, 3],
        "block_rows": 3,
        "n_sub": 2,
    },
    "yolov8l_3x3s2_256_256_80": {
        "design": "PlanesPlan",
        "g_m": 7,
        "g_n": 4,
        "rounds_per_group": 8,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 1656,
        "wave": "head",
        "head_share_rows": [6, 11, 11, 11, 11, 11, 11],
        "wmc_shares": 7,
        "wmc_bias_inject": True,
        "head_bias_rows": False,
        "neo_rows": 2,
        "neo_passes": [2],
        "block_rows": 2,
        "n_sub": 2,
    },
    "yolov8l_1x1_1280_512_40": {
        "design": "PlanesPlan",
        "g_m": 7,
        "g_n": 4,
        "rounds_per_group": 8,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 256,
        "wave": "head",
        "head_share_rows": [4, 6, 6, 6, 6, 6, 6],
        "wmc_shares": 7,
        "wmc_bias_inject": True,
        "head_bias_rows": False,
        "neo_rows": 2,
        "neo_passes": [2],
        "block_rows": 2,
        "n_sub": 4,
    },
    "yolov8l_3x3_512_256_20": {
        "design": "PlanesPlan",
        "g_m": 8,
        "g_n": 4,
        "rounds_per_group": 2,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 312,
        "wave": "head",
        "head_share_rows": [4, 20, 20, 20, 20, 20, 20, 20],
        "wmc_shares": 8,
        "wmc_bias_inject": True,
        "head_bias_rows": True,
        "neo_rows": 1,
        "neo_passes": [1],
        "block_rows": 1,
        "n_sub": 2,
    },
    "yolov8l_3x3_512_64_20": {
        "design": "PlanesPlan",
        "g_m": 4,
        "g_n": 2,
        "rounds_per_group": 4,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 504,
        "wave": "head",
        "head_share_rows": [24, 32, 40, 48],
        "wmc_shares": 4,
        "wmc_bias_inject": True,
        "head_bias_rows": False,
        "neo_rows": 1,
        "neo_passes": [1],
        "block_rows": 1,
        "n_sub": 1,
    },
    "yolov8l_3x3_256_256_20": {
        "design": "PlanesPlan",
        "g_m": 7,
        "g_n": 4,
        "rounds_per_group": 2,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 312,
        "wave": "head",
        "head_share_rows": [6, 11, 11, 11, 11, 11, 11],
        "wmc_shares": 7,
        "wmc_bias_inject": True,
        "head_bias_rows": False,
        "neo_rows": 1,
        "neo_passes": [1],
        "block_rows": 1,
        "n_sub": 2,
    },
    "yolov8l_1x1_1024_256_40": {
        "design": "PlanesPlan",
        "g_m": 7,
        "g_n": 4,
        "rounds_per_group": 8,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 256,
        "wave": "head",
        "head_share_rows": [2, 10, 10, 10],
        "wmc_shares": 4,
        "wmc_bias_inject": True,
        "head_bias_rows": True,
        "neo_rows": 2,
        "neo_passes": [2],
        "block_rows": 2,
        "n_sub": 2,
    },
    "stair_3x3_32_192_12": {
        "design": "PadPlan",
        "g_m": 16,
        "g_n": 2,
        "rounds_per_group": 1,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 72,
        "wp": 16,
        "grid_cores": 32,
        "group_rows": 6,
        "stair": True,
        "stair_len": 5,
        "stair_passes": 1,
        "blocks": False,
        "head_wave": True,
    },
    "stair_3x3_32_256_28": {
        "design": "PadPlan",
        "g_m": 16,
        "g_n": 2,
        "rounds_per_group": 2,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 147,
        "wp": 32,
        "grid_cores": 32,
        "group_rows": 11,
        "stair": True,
        "stair_len": 8,
        "stair_passes": 2,
        "blocks": True,
        "block_rows": 4,
        "block_late_rows": 2,
        "block_late_round": 1,
        "head_wave": True,
    },
    "slots_3x3_32_256_28": {
        "design": "PadPlan",
        "g_m": 7,
        "g_n": 4,
        "rounds_per_group": 1,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 49,
        "wp": 32,
        "grid_cores": 32,
        "group_rows": 0,
        "stair": False,
        "head_wave": True,
    },
    "slots_3x3_32_64_28": {
        "design": "PadPlan",
        "g_m": 28,
        "g_n": 1,
        "rounds_per_group": 1,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 196,
        "wp": 32,
        "grid_cores": 32,
        "group_rows": 0,
        "stair": False,
        "head_wave": False,
    },
    "spans_4x4_16_64_12x115": {
        "design": "Plan",
        "g_m": 4,
        "g_n": 1,
        "rounds_per_group": 1,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": True,
        "spans_regime": True,
        "host_upload": "",
        "in_shard_rows": 46,
        "window_in_place": False,
    },
    "spans_in_place_4x4_16_64_27x51_b3": {
        "design": "SpansPlan",
        "g_m": 2,
        "g_n": 1,
        "rounds_per_group": 54,
        "m_b": 1,
        "out_dram": False,
        "taps_regime": False,
        "spans_regime": False,
        "host_upload": "",
        "in_shard_rows": 2066,
        "static_l1_bytes": 0,
        "rows": 54,
        "neo_rows": 14,
        "seam_head_rows": 2,
        "seam_tail_rows": 2,
        "store_tiles": 26,
        "staged": False,
        "own_slack_sticks": 26,
    },
    "spans_in_place_4x4_16_64_19x51_b16": {
        "design": "SpansPlan",
        "g_m": 32,
        "g_n": 1,
        "rounds_per_group": 12,
        "m_b": 1,
        "out_dram": False,
        "taps_regime": False,
        "spans_regime": False,
        "host_upload": "",
        "in_shard_rows": 485,
        "static_l1_bytes": 0,
        "rows": 12,
        "neo_rows": 3,
        "seam_head_rows": 2,
        "seam_tail_rows": 2,
        "store_tiles": 26,
        "staged": False,
        "own_slack_sticks": 26,
    },
    "spans_in_place_4x4_16_64_43x51_b8": {
        "design": "SpansPlan",
        "g_m": 32,
        "g_n": 1,
        "rounds_per_group": 15,
        "m_b": 1,
        "out_dram": False,
        "taps_regime": False,
        "spans_regime": False,
        "host_upload": "",
        "in_shard_rows": 549,
        "static_l1_bytes": 0,
        "rows": 15,
        "neo_rows": 4,
        "seam_head_rows": 3,
        "seam_tail_rows": 3,
        "store_tiles": 28,
        "staged": False,
        "own_slack_sticks": 18,
    },
    "spans_staged_4x4_16_64_27x51_b3": {
        "design": "SpansPlan",
        "g_m": 2,
        "g_n": 1,
        "rounds_per_group": 54,
        "m_b": 1,
        "out_dram": False,
        "taps_regime": False,
        "spans_regime": False,
        "host_upload": "",
        "in_shard_rows": 4131,
        "static_l1_bytes": 0,
        "rows": 54,
        "neo_rows": 14,
        "seam_head_rows": 42,
        "seam_tail_rows": 0,
        "store_tiles": 56,
        "staged": True,
    },
    "spans_staged_4x4_16_64_19x51_b16": {
        "design": "SpansPlan",
        "g_m": 32,
        "g_n": 1,
        "rounds_per_group": 12,
        "m_b": 1,
        "out_dram": False,
        "taps_regime": False,
        "spans_regime": False,
        "host_upload": "",
        "in_shard_rows": 621,
        "static_l1_bytes": 0,
        "rows": 12,
        "neo_rows": 3,
        "seam_head_rows": 11,
        "seam_tail_rows": 0,
        "store_tiles": 32,
        "staged": True,
    },
    "spans_4x4_16_64_26x51": {
        "design": "Plan",
        "g_m": 2,
        "g_n": 1,
        "rounds_per_group": 3,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": True,
        "spans_regime": True,
        "host_upload": "",
        "in_shard_rows": 663,
        "window_in_place": False,
    },
    "resnet50_layer1_conv2_lofi": {
        "design": "PadPlan",
        "g_m": 2,
        "g_n": 1,
        "rounds_per_group": 7,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 1568,
        "wp": 60,
        "grid_cores": 2,
        "group_rows": 53,
        "stair": True,
        "stair_len": 8,
        "stair_passes": 4,
        "blocks": True,
        "block_rows": 4,
        "block_late_rows": 3,
        "block_late_round": 2,
        "head_wave": False,
    },
    "resnet50_layer2_conv2_lofi": {
        "design": "PadPlan",
        "g_m": 2,
        "g_n": 1,
        "rounds_per_group": 2,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 392,
        "wp": 32,
        "grid_cores": 2,
        "group_rows": 14,
        "stair": True,
        "stair_len": 8,
        "stair_passes": 2,
        "blocks": True,
        "block_rows": 4,
        "block_late_rows": 3,
        "block_late_round": 1,
        "head_wave": False,
    },
    "resnet50_layer2_conv2_lofi_tiled": {
        "design": "PadPlan",
        "g_m": 2,
        "g_n": 1,
        "rounds_per_group": 2,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 416,
        "wp": 32,
        "grid_cores": 2,
        "group_rows": 14,
        "stair": True,
        "stair_len": 8,
        "stair_passes": 2,
        "blocks": True,
        "block_rows": 4,
        "block_late_rows": 3,
        "block_late_round": 1,
        "head_wave": False,
        "row_pass": True,
    },
    "stair_3x3_32_96_28": {
        "design": "PadPlan",
        "g_m": 2,
        "g_n": 1,
        "rounds_per_group": 4,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 784,
        "wp": 32,
        "grid_cores": 2,
        "group_rows": 28,
        "stair": True,
        "stair_len": 7,
        "stair_passes": 3,
        "blocks": False,
        "head_wave": False,
    },
    "resnet50_layer3_downsample_lofi": {
        "design": "Plan",
        "g_m": 1,
        "g_n": 2,
        "rounds_per_group": 1,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 392,
        "window_in_place": False,
    },
    "yolov8s_1x1_128_80_40": {
        "design": "Plan",
        "g_m": 2,
        "g_n": 1,
        "rounds_per_group": 4,
        "m_b": 2,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 1024,
        "window_in_place": False,
        "group_rows": 0,
        "pass_rows": 2,
        "n_sub": 3,
    },
    "cells_1x1s2_64_256_48": {
        "design": "Plan",
        "g_m": 2,
        "g_n": 1,
        "rounds_per_group": 2,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 1152,
        "window_in_place": False,
        "group_rows": 9,
        "pass_rows": 4,
        "n_sub": 2,
    },
    "cells_1x1s2_128_256_28_b16": {
        "design": "Plan",
        "g_m": 20,
        "g_n": 1,
        "rounds_per_group": 1,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 392,
        "window_in_place": False,
        "group_rows": 5,
        "pass_rows": 4,
        "n_sub": 2,
    },
    "cells_1x1_256_128_8x68": {
        "design": "Plan",
        "g_m": 2,
        "g_n": 1,
        "rounds_per_group": 2,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 288,
        "window_in_place": True,
        "group_rows": 9,
        "pass_rows": 3,
        "n_sub": 2,
    },
    "cells_1x1_512_128_8x52_fp32": {
        "design": "Plan",
        "g_m": 2,
        "g_n": 1,
        "rounds_per_group": 1,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 224,
        "window_in_place": True,
        "group_rows": 7,
        "pass_rows": 2,
        "n_sub": 2,
    },
    "cells_1x1_256_128_112": {
        "design": "Plan",
        "g_m": 31,
        "g_n": 1,
        "rounds_per_group": 2,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 416,
        "window_in_place": True,
        "group_rows": 13,
        "pass_rows": 4,
        "n_sub": 2,
    },
    "inplace_1x1_128_64_8x44": {
        "design": "Plan",
        "g_m": 2,
        "g_n": 1,
        "rounds_per_group": 1,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 256,
        "window_in_place": True,
        "group_rows": 8,
        "pass_rows": 2,
        "n_sub": 2,
    },
    "yolov8l_1x1_256_80_20": {
        "design": "PlanesPlan",
        "g_m": 2,
        "g_n": 1,
        "rounds_per_group": 7,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 224,
        "wave": "pipe",
        "head_share_rows": [],
        "wmc_shares": 1,
        "wmc_bias_inject": False,
        "head_bias_rows": False,
        "neo_rows": 2,
        "neo_passes": [2],
        "block_rows": 2,
        "n_sub": 3,
    },
    "neo_channels_3_rows_512": {
        "design": "NeoChannelsPlan",
        "g_m": 29,
        "g_n": 1,
        "rounds_per_group": 3,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 96,
        "head_wave": True,
        "head_share_rows": [1, 1, 2],
        "wmc_shares": 3,
        "wmc_bias_inject": True,
        "head_bias_rows": True,
        "n_neo": 4,
        "pass_rows": 3,
        "n_sub": 2,
        "wslot": True,
        "cores": [
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 0),
            (4, 0),
            (5, 0),
            (6, 0),
            (7, 0),
            (0, 1),
            (1, 1),
            (2, 1),
            (3, 1),
            (4, 1),
            (5, 1),
            (6, 1),
            (7, 1),
            (0, 2),
            (1, 2),
            (2, 2),
            (3, 2),
            (4, 2),
            (5, 2),
            (6, 2),
            (7, 2),
            (0, 3),
            (1, 3),
            (2, 3),
            (3, 3),
            (4, 3),
        ],
    },
    "neo_channels_3_rows_256": {
        "design": "NeoChannelsPlan",
        "g_m": 29,
        "g_n": 1,
        "rounds_per_group": 3,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 96,
        "head_wave": True,
        "head_share_rows": [1, 2],
        "wmc_shares": 2,
        "wmc_bias_inject": True,
        "head_bias_rows": True,
        "n_neo": 2,
        "pass_rows": 3,
        "n_sub": 2,
        "wslot": False,
        "cores": [
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 0),
            (4, 0),
            (5, 0),
            (6, 0),
            (7, 0),
            (0, 1),
            (1, 1),
            (2, 1),
            (3, 1),
            (4, 1),
            (5, 1),
            (6, 1),
            (7, 1),
            (0, 2),
            (1, 2),
            (2, 2),
            (3, 2),
            (4, 2),
            (5, 2),
            (6, 2),
            (7, 2),
            (0, 3),
            (1, 3),
            (2, 3),
            (3, 3),
            (4, 3),
        ],
    },
    "neo_channels_5_rows_256": {
        "design": "NeoChannelsPlan",
        "g_m": 29,
        "g_n": 1,
        "rounds_per_group": 5,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 160,
        "head_wave": True,
        "head_share_rows": [1, 2],
        "wmc_shares": 2,
        "wmc_bias_inject": True,
        "head_bias_rows": True,
        "n_neo": 2,
        "pass_rows": 4,
        "n_sub": 2,
        "wslot": False,
        "cores": [
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 0),
            (4, 0),
            (5, 0),
            (6, 0),
            (7, 0),
            (0, 1),
            (1, 1),
            (2, 1),
            (3, 1),
            (4, 1),
            (5, 1),
            (6, 1),
            (7, 1),
            (0, 2),
            (1, 2),
            (2, 2),
            (3, 2),
            (4, 2),
            (5, 2),
            (6, 2),
            (7, 2),
            (0, 3),
            (1, 3),
            (2, 3),
            (3, 3),
            (4, 3),
        ],
    },
    "lanes_row_major_1x1_256_1024_8x7": {
        "design": "LanesPlan",
        "g_m": 8,
        "g_n": 1,
        "rounds_per_group": 7,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 224,
        "rows": 7,
        "mode": "one_stream",
        "groups": 4,
        "part_tiles": 4,
        "part_banks": 1,
        "store_tiles": 366,
        "read_window": 8,
        "send_window": 4,
        "spread": False,
        "spread_groups": 0,
    },
    "lanes_row_major_1x1_1024_256_25x4": {
        "design": "LanesPlan",
        "g_m": 25,
        "g_n": 1,
        "rounds_per_group": 4,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 128,
        "rows": 4,
        "mode": "one_sender",
        "groups": 1,
        "part_tiles": 4,
        "part_banks": 1,
        "store_tiles": 341,
        "read_window": 6,
        "send_window": 4,
        "spread": False,
        "spread_groups": 0,
    },
    "planes_3x3_64_32_8x4": {
        "design": "PlanesPlan",
        "g_m": 2,
        "g_n": 1,
        "rounds_per_group": 1,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 120,
        "wave": "pipe",
        "head_share_rows": [],
        "wmc_shares": 1,
        "wmc_bias_inject": False,
        "head_bias_rows": False,
        "neo_rows": 1,
        "neo_passes": [1],
        "block_rows": 1,
        "n_sub": 1,
    },
    "planes_3x3_64_64_16x10": {
        "design": "PlanesPlan",
        "g_m": 2,
        "g_n": 2,
        "rounds_per_group": 3,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 348,
        "wave": "pipe",
        "head_share_rows": [],
        "wmc_shares": 1,
        "wmc_bias_inject": False,
        "head_bias_rows": False,
        "neo_rows": 1,
        "neo_passes": [1],
        "block_rows": 1,
        "n_sub": 1,
    },
    "planes_3x3_32_64_45x46": {
        "design": "PlanesPlan",
        "g_m": 2,
        "g_n": 1,
        "rounds_per_group": 33,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 3444,
        "wave": "pipe",
        "head_share_rows": [],
        "wmc_shares": 1,
        "wmc_bias_inject": False,
        "head_bias_rows": False,
        "neo_rows": 9,
        "neo_passes": [2, 2, 2, 3],
        "block_rows": 3,
        "n_sub": 2,
    },
    "planes_3x3_32_128_45x46": {
        "design": "PlanesPlan",
        "g_m": 2,
        "g_n": 1,
        "rounds_per_group": 33,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 3444,
        "wave": "pipe",
        "head_share_rows": [],
        "wmc_shares": 2,
        "wmc_bias_inject": False,
        "head_bias_rows": False,
        "neo_rows": 9,
        "neo_passes": [2, 2, 2, 2, 1],
        "block_rows": 2,
        "n_sub": 4,
    },
    "planes_3x3_32_64_45x46_fp32": {
        "design": "PlanesPlan",
        "g_m": 2,
        "g_n": 1,
        "rounds_per_group": 33,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 3444,
        "wave": "pipe",
        "head_share_rows": [],
        "wmc_shares": 1,
        "wmc_bias_inject": False,
        "head_bias_rows": False,
        "neo_rows": 9,
        "neo_passes": [2, 2, 2, 2, 1],
        "block_rows": 2,
        "n_sub": 2,
    },
    "planes_3x3_64_32_45x46": {
        "design": "PlanesPlan",
        "g_m": 2,
        "g_n": 1,
        "rounds_per_group": 33,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 3444,
        "wave": "pipe",
        "head_share_rows": [],
        "wmc_shares": 1,
        "wmc_bias_inject": False,
        "head_bias_rows": False,
        "neo_rows": 9,
        "neo_passes": [2, 2, 2, 2, 1],
        "block_rows": 2,
        "n_sub": 1,
    },
    "planes_3x3_32_192_45x46": {
        "design": "PlanesPlan",
        "g_m": 2,
        "g_n": 1,
        "rounds_per_group": 33,
        "m_b": 1,
        "out_dram": True,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 3444,
        "wave": "pipe",
        "head_share_rows": [],
        "wmc_shares": 2,
        "wmc_bias_inject": False,
        "head_bias_rows": False,
        "neo_rows": 9,
        "neo_passes": [2, 2, 2, 2, 1],
        "block_rows": 2,
        "n_sub": 3,
    },
    "neo_channels_one_pass_5_rows": {
        "design": "NeoChannelsPlan",
        "g_m": 2,
        "g_n": 1,
        "rounds_per_group": 5,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 160,
        "head_wave": True,
        "head_share_rows": [8],
        "wmc_shares": 1,
        "wmc_bias_inject": True,
        "head_bias_rows": False,
        "n_neo": 2,
        "pass_rows": 5,
        "dest_whole": True,
        "band_in_place": True,
        "n_sub": 2,
        "wslot": False,
        "cores": [(0, 0), (1, 0)],
    },
    "neo_channels_one_pass_6_rows": {
        "design": "NeoChannelsPlan",
        "g_m": 2,
        "g_n": 1,
        "rounds_per_group": 6,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 192,
        "head_wave": True,
        "head_share_rows": [8],
        "wmc_shares": 1,
        "wmc_bias_inject": True,
        "head_bias_rows": False,
        "n_neo": 2,
        "pass_rows": 6,
        "dest_whole": True,
        "band_in_place": True,
        "n_sub": 2,
        "wslot": False,
        "cores": [(0, 0), (1, 0)],
    },
    "neo_channels_one_pass_8_rows": {
        "design": "NeoChannelsPlan",
        "g_m": 2,
        "g_n": 1,
        "rounds_per_group": 8,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 256,
        "head_wave": True,
        "head_share_rows": [8],
        "wmc_shares": 1,
        "wmc_bias_inject": True,
        "head_bias_rows": False,
        "n_neo": 2,
        "pass_rows": 8,
        "dest_whole": True,
        "band_in_place": True,
        "n_sub": 2,
        "wslot": False,
        "cores": [(0, 0), (1, 0)],
    },
    "neo_channels_row_pairs_fp32": {
        "design": "NeoChannelsPlan",
        "g_m": 2,
        "g_n": 1,
        "rounds_per_group": 2,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 128,
        "head_wave": True,
        "head_share_rows": [8],
        "wmc_shares": 1,
        "wmc_bias_inject": True,
        "head_bias_rows": False,
        "n_neo": 2,
        "pass_rows": 2,
        "dest_whole": False,
        "band_in_place": False,
        "n_sub": 2,
        "wslot": False,
        "cores": [(0, 0), (1, 0)],
    },
    "yolov8l_1x1_1024_256_40_height": {
        "design": "NeoChannelsPlan",
        "g_m": 25,
        "g_n": 1,
        "rounds_per_group": 1,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 64,
        "head_wave": True,
        "head_share_rows": [1, 2, 4, 6, 10, 9],
        "wmc_shares": 6,
        "wmc_bias_inject": True,
        "head_bias_rows": True,
        "n_neo": 2,
        "pass_rows": 2,
        "dest_whole": False,
        "band_in_place": False,
        "n_sub": 2,
        "wslot": False,
        "cores": [
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 0),
            (4, 0),
            (5, 0),
            (6, 0),
            (7, 0),
            (0, 1),
            (1, 1),
            (2, 1),
            (3, 1),
            (4, 1),
            (5, 1),
            (6, 1),
            (7, 1),
            (0, 2),
            (1, 2),
            (2, 2),
            (3, 2),
            (4, 2),
            (5, 2),
            (6, 2),
            (7, 2),
            (0, 3),
        ],
    },
    "yolov8l_1x1_640_256_80_height": {
        "design": "NeoChannelsPlan",
        "g_m": 29,
        "g_n": 1,
        "rounds_per_group": 7,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 224,
        "head_wave": True,
        "head_share_rows": [1, 2, 4, 6, 4, 3],
        "wmc_shares": 6,
        "wmc_bias_inject": True,
        "head_bias_rows": True,
        "n_neo": 2,
        "pass_rows": 7,
        "dest_whole": True,
        "band_in_place": True,
        "n_sub": 2,
        "wslot": False,
        "cores": [
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 0),
            (4, 0),
            (5, 0),
            (6, 0),
            (7, 0),
            (0, 1),
            (1, 1),
            (2, 1),
            (3, 1),
            (4, 1),
            (5, 1),
            (6, 1),
            (7, 1),
            (0, 2),
            (1, 2),
            (2, 2),
            (3, 2),
            (4, 2),
            (5, 2),
            (6, 2),
            (7, 2),
            (0, 3),
            (1, 3),
            (2, 3),
            (3, 3),
            (4, 3),
        ],
    },
    "yolov8l_1x1_128_64_160_height": {
        "design": "Plan",
        "g_m": 25,
        "g_n": 1,
        "rounds_per_group": 4,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 1024,
        "window_in_place": True,
        "group_rows": 32,
        "pass_rows": 4,
        "n_sub": 2,
    },
    "yolov8l_1x1_1280_512_40_height": {
        "design": "Plan",
        "g_m": 13,
        "g_n": 2,
        "rounds_per_group": 1,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 64,
        "window_in_place": False,
        "group_rows": 0,
        "pass_rows": 1,
        "n_sub": 8,
    },
    "yolov8l_1x1_1280_512_40_block": {
        "design": None,
        "plan_refusal": NOT_THE_NATIVE_OPS_SHARDS,
    },
    "yolov8l_1x1_1024_256_80_height": {
        "design": "NeoChannelsPlan",
        "g_m": 29,
        "g_n": 1,
        "rounds_per_group": 7,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 224,
        "head_wave": True,
        "head_share_rows": [1, 2, 4, 6, 5, 5, 5, 4],
        "wmc_shares": 8,
        "wmc_bias_inject": True,
        "head_bias_rows": True,
        "n_neo": 2,
        "pass_rows": 7,
        "dest_whole": True,
        "band_in_place": True,
        "n_sub": 2,
        "wslot": False,
        "cores": [
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 0),
            (4, 0),
            (5, 0),
            (6, 0),
            (7, 0),
            (0, 1),
            (1, 1),
            (2, 1),
            (3, 1),
            (4, 1),
            (5, 1),
            (6, 1),
            (7, 1),
            (0, 2),
            (1, 2),
            (2, 2),
            (3, 2),
            (4, 2),
            (5, 2),
            (6, 2),
            (7, 2),
            (0, 3),
            (1, 3),
            (2, 3),
            (3, 3),
            (4, 3),
        ],
    },
    "yolov8l_1x1_1280_512_20_height": {
        "design": "Plan",
        "g_m": 4,
        "g_n": 4,
        "rounds_per_group": 1,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 32,
        "window_in_place": False,
    },
    "yolov8l_1x1_768_128_80_height": {
        "design": "Plan",
        "g_m": 25,
        "g_n": 1,
        "rounds_per_group": 1,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 256,
        "window_in_place": True,
        "group_rows": 8,
        "pass_rows": 2,
        "n_sub": 4,
    },
    "yolov8l_1x1_2048_512_40_height": {
        "design": "Plan",
        "g_m": 7,
        "g_n": 4,
        "rounds_per_group": 2,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 64,
        "window_in_place": False,
        "group_rows": 0,
        "pass_rows": 1,
        "n_sub": 4,
    },
    "yolov8l_1x1_320_128_160_height": {
        "design": "Plan",
        "g_m": 32,
        "g_n": 1,
        "rounds_per_group": 4,
        "m_b": 2,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "l1_shards",
        "in_shard_rows": 800,
        "window_in_place": True,
        "group_rows": 25,
        "pass_rows": 4,
        "n_sub": 2,
    },
    "yolov8l_1x1_2048_512_40_block": {
        "design": None,
        "plan_refusal": NOT_THE_NATIVE_OPS_SHARDS,
    },
    "lanes_1x1_64_256_32_tiled": {
        "design": "LanesPlan",
        "g_m": 32,
        "g_n": 1,
        "rounds_per_group": 1,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 32,
        "rows": 1,
        "mode": "one_stream",
        "groups": 1,
        "part_tiles": 4,
        "part_banks": 1,
        "store_tiles": 36,
        "read_window": 8,
        "send_window": 4,
        "spread": False,
        "spread_groups": 0,
    },
    "lanes_1x1_256_256_14_b16_tiled": {
        "design": "LanesPlan",
        "g_m": 17,
        "g_n": 1,
        "rounds_per_group": 6,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 192,
        "rows": 6,
        "mode": "one_stream",
        "groups": 1,
        "part_tiles": 4,
        "part_banks": 1,
        "store_tiles": 96,
        "read_window": 8,
        "send_window": 4,
        "spread": False,
        "spread_groups": 0,
    },
    "native_1x1_256_64_56_b16_31x52": {
        "design": None,
        "plan_refusal": NOT_THE_NATIVE_OPS_SHARDS,
    },
    "lanes_1x1_512_128_28_b16_14x28": {
        "design": "LanesPlan",
        "g_m": 14,
        "g_n": 1,
        "rounds_per_group": 28,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 896,
        "rows": 28,
        "mode": "one_stream",
        "groups": 1,
        "part_tiles": 4,
        "part_banks": 2,
        "store_tiles": 91,
        "read_window": 8,
        "send_window": 4,
        "spread": False,
        "spread_groups": 0,
    },
    "resnet50_layer4_m1_conv1_b16_model": {
        "design": "LanesPlan",
        "g_m": 25,
        "g_n": 1,
        "rounds_per_group": 4,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 128,
        "rows": 4,
        "mode": "one_sender",
        "groups": 2,
        "part_tiles": 4,
        "part_banks": 1,
        "store_tiles": 805,
        "read_window": 6,
        "send_window": 4,
        "bias_rows": True,
        "spread": True,
        "spread_groups": 2,
    },
    "resnet50_layer4_conv1_b16_model": {
        "design": "LanesPlan",
        "g_m": 25,
        "g_n": 1,
        "rounds_per_group": 1,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 32,
        "rows": 1,
        "mode": "one_sender",
        "groups": 2,
        "part_tiles": 4,
        "part_banks": 1,
        "store_tiles": 1301,
        "read_window": 6,
        "send_window": 4,
        "bias_rows": True,
        "spread": False,
        "spread_groups": 0,
    },
    "resnet50_layer4_conv3_b16_model": {
        "design": "LanesPlan",
        "g_m": 25,
        "g_n": 1,
        "rounds_per_group": 1,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 32,
        "rows": 1,
        "mode": "one_sender",
        "groups": 8,
        "part_tiles": 4,
        "part_banks": 1,
        "store_tiles": 1301,
        "read_window": 6,
        "send_window": 4,
        "bias_rows": True,
        "spread": False,
        "spread_groups": 0,
    },
    "resnet50_layer1_conv1_b16_model_native": {
        "design": "LanesPlan",
        "g_m": 32,
        "g_n": 1,
        "rounds_per_group": 49,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 1568,
        "rows": 49,
        "mode": "one_stream",
        "groups": 1,
        "part_tiles": 2,
        "part_banks": 2,
        "store_tiles": 31,
        "read_window": 8,
        "send_window": 4,
        "spread": False,
        "spread_groups": 0,
    },
    "resnet50_layer1_conv3_b16_model_native": {
        "design": "LanesPlan",
        "g_m": 32,
        "g_n": 1,
        "rounds_per_group": 49,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 1568,
        "rows": 49,
        "mode": "one_stream",
        "groups": 1,
        "part_tiles": 4,
        "part_banks": 1,
        "store_tiles": 36,
        "read_window": 8,
        "send_window": 4,
        "spread": False,
        "spread_groups": 0,
    },
    "resnet50_layer2_m1_conv1_b16_model_native": {
        "design": "LanesPlan",
        "g_m": 32,
        "g_n": 1,
        "rounds_per_group": 49,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 1568,
        "rows": 49,
        "mode": "one_stream",
        "groups": 1,
        "part_tiles": 4,
        "part_banks": 2,
        "store_tiles": 51,
        "read_window": 8,
        "send_window": 4,
        "spread": False,
        "spread_groups": 0,
    },
    "resnet50_layer2_conv1_b16_model_native": {
        "design": "LanesPlan",
        "g_m": 31,
        "g_n": 1,
        "rounds_per_group": 13,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 416,
        "rows": 13,
        "mode": "one_stream",
        "groups": 1,
        "part_tiles": 4,
        "part_banks": 2,
        "store_tiles": 91,
        "read_window": 8,
        "send_window": 4,
        "spread": False,
        "spread_groups": 0,
    },
    "resnet50_layer2_conv3_b16_model_native": {
        "design": "LanesPlan",
        "g_m": 31,
        "g_n": 1,
        "rounds_per_group": 13,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 416,
        "rows": 13,
        "mode": "one_stream",
        "groups": 2,
        "part_tiles": 4,
        "part_banks": 1,
        "store_tiles": 106,
        "read_window": 8,
        "send_window": 4,
        "spread": False,
        "spread_groups": 0,
    },
    "resnet50_layer3_m1_conv1_b16_model_native": {
        "design": "LanesPlan",
        "g_m": 31,
        "g_n": 1,
        "rounds_per_group": 13,
        "m_b": 1,
        "out_dram": False,
        "weight_mcast": True,
        "taps_regime": False,
        "host_upload": "",
        "in_shard_rows": 416,
        "rows": 13,
        "mode": "one_stream",
        "groups": 1,
        "part_tiles": 4,
        "part_banks": 1,
        "store_tiles": 176,
        "read_window": 8,
        "send_window": 4,
        "spread": False,
        "spread_groups": 0,
    },
}
