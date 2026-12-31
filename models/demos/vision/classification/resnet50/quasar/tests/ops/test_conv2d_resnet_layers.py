# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Wider per-op conv2d coverage: the layer2 / layer3 / layer4 bottleneck convs that test_conv2d.py omits. These
mirror what models/.../tt/ttnn_functional_resnet50.py actually issues:

  conv2 = 3x3 (stride 2 on the downsample/module1 block, else 1)                           -> TILIZE path
  conv1 / conv3 / downsample = 1x1                                                          -> MATMUL path
  sharding: layer1/2 HEIGHT_SHARDED; layer3/4 BLOCK_SHARDED on Quasar (+ reshard_if_not_optimal), like WH.
  spatial: 56 (L1) -> 28 (L2) -> 14 (L3) -> 7 (L4).
  height block: one tile row (act_block_h_override=32) height-sharded; block-sharded the model's BS_ABH, one
  height block per node on Quasar, with the model's double-buffered weights for the downsample and conv2 shapes.
  Two block-sharded cases keep one tile row (ONE_TILE_ROW below).

Inputs are pre-sharded to L1 height-sharded (as the model feeds conv1 the fold output and each block the L1
residual) so conv2d takes the L1 path — NOT the DRAM path, whose single-slice writeback hits the unported
Quasar slice_write (UNPAD_INPUT_WIDTH). Golden = torch.nn.functional.conv2d (+bias).

EXPECTATIONS:
  * Every case runs to a PCC check, is a check of the host L1 error, or is skipped with the reason; none is an
    expected fail.
  * Host L1 error (_MIN_NODES): weights that do not fit a node's L1 on a small grid. HEIGHT_SHARDED keeps the
    whole output width N on every node; BLOCK_SHARDED splits N over the grid columns.
  * Skip: a 56x56 activation of 256 channels does not fit one node's L1.
  * Skip on one node: the block-sharded 1x1 512 -> 2048, whose weights block (16 x 64 tiles) is more than one
    compute buffer op moves. Nothing on the host checks that: the device assert stops it in a build with asserts,
    and without them the program does not finish.
  * The bias is as large as the outputs and every conv has the model's ReLU, so a wrong or mis-ordered bias
    fails the PCC.

Run (craq-sim / emulator, slow dispatch + forced JIT):
  TT_METAL_SIMULATOR=~/sim/libttsim.so TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_FORCE_JIT_COMPILE=1 \
    pytest -s models/demos/vision/classification/resnet50/quasar/tests/ops/test_conv2d_resnet_layers.py
  # add -k "conv2" for just the tilize (3x3) cases, or -k "1x1" for the matmul cases.
"""

import math

import pytest
import torch

import ttnn
from models.common.utility_functions import is_quasar
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc

PCC = 0.97  # bf16 + MathFidelity.LoFi (matches the model's batch-1 LoFi config)

HS = ttnn.TensorMemoryLayout.HEIGHT_SHARDED
BS = ttnn.TensorMemoryLayout.BLOCK_SHARDED

# act_block_h_override of the model's block-sharded convs: 0 (one height block per node) on Quasar, else one tile row.
BS_ABH = 0 if is_quasar() else 32
# Kept on purpose for two block-sharded cases, one 3x3 and one 1x1 stride 2: several height blocks per node, so the
# weights stay resident in the node's L1 after the first height block instead of being read again.
ONE_TILE_ROW = 32

L1_ERROR = "exceeds Tensix unreserved L1 size"
# Case id -> smallest number of compute nodes whose L1 holds the conv's weights. Below it the host rejects the conv.
_MIN_NODES = {
    "3x3_512to512_s2_14x14_asHS": 2,  # one node runs several height blocks: all three kernel rows stay resident
    "3x3_512to512_s1_7x7_asHS": 2,
    "1x1_1024to2048_s2_14x14_B": 2,  # one node holds all of N: 32 x 64 weight tiles, 4 MB
}


def _run_conv2d_l1(
    mesh_device,
    *,
    in_channels,
    out_channels,
    input_height,
    input_width,
    kernel_size,
    stride,
    padding,
    shard_layout,
    reshard_if_not_optimal,
    act_block_h_override,
    min_nodes=1,
    pcc=PCC,
    output_layout=ttnn.TILE_LAYOUT,
):
    torch.manual_seed(0)
    device = mesh_device
    batch_size = 1
    kh, kw = kernel_size
    # ttnn.experimental.quasar.conv2d's binding takes stride/padding as Sequence[int] (no int overload),
    # so normalize the scalar cfg values to 2-tuples (matching the other quasar conv tests). torch.conv2d
    # accepts the tuple form too.
    stride = (stride, stride) if isinstance(stride, int) else stride
    padding = (padding, padding) if isinstance(padding, int) else padding

    n_tiles = math.ceil(out_channels / 32)
    is_1x1 = tuple(kernel_size) == (1, 1)
    grid = device.compute_with_storage_grid_size()
    max_cores = grid.x * grid.y
    nhw = batch_size * input_height * input_width

    act_bytes_per_node = nhw * in_channels * 2 // max_cores  # bfloat16
    if act_bytes_per_node > 1_500_000:
        pytest.skip(
            f"activation of {act_bytes_per_node} B per node on {max_cores} node(s): input and output shards do not "
            "fit one node's L1; run on a larger grid."
        )

    torch_input_nchw = torch.randn((batch_size, in_channels, input_height, input_width), dtype=torch.bfloat16).float()
    torch_weight = torch.randn((out_channels, in_channels, kh, kw), dtype=torch.bfloat16).float()
    # As large as the outputs (std sqrt(fan-in)), so a missing, misplaced or mis-ordered bias fails the PCC.
    torch_bias = torch.randn((1, 1, 1, out_channels), dtype=torch.bfloat16).float() * math.sqrt(in_channels * kh * kw)
    torch_golden = torch.relu(
        torch.nn.functional.conv2d(
            torch_input_nchw, torch_weight, bias=torch_bias.reshape(-1), stride=stride, padding=padding
        )
    )

    # --- pre-shard activation into L1 (height-sharded) so conv2d takes the L1 path (not DRAM slicing) ---
    flat = torch.permute(torch_input_nchw, (0, 2, 3, 1)).reshape(1, 1, nhw, in_channels).contiguous()
    num_cores = max(c for c in range(1, max_cores + 1) if nhw % c == 0)
    shard_h = nhw // num_cores
    core_grid = ttnn.num_cores_to_corerangeset(num_cores, grid, True)
    in_mem = ttnn.create_sharded_memory_config(
        shape=(1, 1, shard_h, in_channels),
        core_grid=core_grid,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    tt_input = ttnn.from_torch(flat, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT).to(device, in_mem)
    if is_1x1 and shard_layout == BS and stride == (1, 1):
        # The block-sharded 1x1 stride-1 conv runs as a matmul straight from its input shards, so give it what the
        # model gives it: the tile-layout, BLOCK_SHARDED tensor the model builds before layer 4 with
        # to_memory_config (ttnn_functional_resnet50.py, block_mem_config: shard =
        # [nearest_32(NHW // grid.y), C // grid.x]) and that every conv after it hands on. A row-major shard
        # that is not tile high (the height-sharded input above) cannot be tilized by the original
        # ttnn.to_layout either.
        in_mem = ttnn.create_sharded_memory_config_(
            [32 * math.ceil(nhw / grid.y / 32), in_channels // grid.x],
            ttnn.CoreGrid(x=grid.x, y=grid.y),
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            ttnn.ShardOrientation.ROW_MAJOR,
            tile_layout=True,
            use_height_and_width_as_shard_shape=True,
        )
        tt_input = ttnn.from_torch(flat, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT).to(device, in_mem)
    tt_weight = ttnn.from_torch(torch_weight, dtype=ttnn.bfloat16)
    tt_bias = ttnn.from_torch(torch_bias, dtype=ttnn.bfloat16)

    conv_config = ttnn.Conv2dConfig(
        weights_dtype=ttnn.bfloat16,
        shard_layout=shard_layout,
        reshard_if_not_optimal=reshard_if_not_optimal,
        act_block_h_override=act_block_h_override,
        # As the model: its block-sharded downsample and conv2 configs pair one height block with double-buffered
        # weights. Not on a one-node grid, where the model does not run and two weights blocks of all of N do not
        # fit L1.
        enable_weights_double_buffer=(
            is_quasar()
            and shard_layout == BS
            and act_block_h_override == 0
            and not (is_1x1 and stride == (1, 1))
            and max_cores > 1
        ),
        activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU),
        output_layout=output_layout,
    )
    compute_config = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.LoFi, packer_l1_acc=True
    )

    conv_kwargs = dict(
        input_tensor=tt_input,
        weight_tensor=tt_weight,
        bias_tensor=tt_bias,
        in_channels=in_channels,
        out_channels=out_channels,
        batch_size=batch_size,
        input_height=input_height,
        input_width=input_width,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=(1, 1),
        groups=1,
        device=device,
        conv_config=conv_config,
        compute_config=compute_config,
        return_output_dim=True,
        return_weights_and_bias=True,
        dtype=ttnn.bfloat16,
    )
    if max_cores < min_nodes:
        with pytest.raises(RuntimeError, match=L1_ERROR):
            ttnn.experimental.quasar.conv2d(**conv_kwargs)
        return
    out, [oh, ow], [tt_weight, tt_bias] = ttnn.experimental.quasar.conv2d(**conv_kwargs)

    tt_out = ttnn.to_torch(ttnn.from_device(out)).reshape(batch_size, oh, ow, -1)[:, :, :, :out_channels]
    tt_out = torch.permute(tt_out, (0, 3, 1, 2))
    assert_with_pcc(torch_golden, tt_out.float(), pcc=pcc)


# (in_ch, out_ch, H, W, kernel, stride, pad, shard, reshard, act_block_h_override)
# fmt: off
_LAYER_CONV2_3x3 = [
    (128, 128, 56, 56, (3, 3), 2, 1, HS, True, 32),  # layer2_module1.conv2 (56->28)
    (128, 128, 28, 28, (3, 3), 1, 1, HS, True, 32),  # layer2.conv2
    (256, 256, 28, 28, (3, 3), 2, 1, BS, True, ONE_TILE_ROW),  # layer3_module1.conv2 (28->14)
    (256, 256, 14, 14, (3, 3), 1, 1, BS, True, BS_ABH),  # layer3.conv2
    (512, 512, 14, 14, (3, 3), 2, 1, BS, True, BS_ABH),  # layer4_module1.conv2 (14->7)
    (512, 512, 7,  7,  (3, 3), 1, 1, BS, True, BS_ABH),  # layer4.conv2
]
_LAYER_CONV_1x1 = [
    (256, 128, 56, 56, (1, 1), 1, 0, HS, True, 32),   # layer2 conv1 (reduce)
    (128, 512, 28, 28, (1, 1), 1, 0, HS, True, 32),   # layer2 conv3 (expand)
    (256, 512, 56, 56, (1, 1), 2, 0, HS, True, 32),   # layer2 downsample (56->28)
    (512, 256, 28, 28, (1, 1), 1, 0, BS, True, BS_ABH),   # layer3 conv1
    (256, 1024, 14, 14, (1, 1), 1, 0, BS, True, BS_ABH),  # layer3 conv3
    (512, 1024, 28, 28, (1, 1), 2, 0, BS, True, ONE_TILE_ROW),  # layer3 downsample (28->14)
    (1024, 512, 14, 14, (1, 1), 1, 0, BS, True, BS_ABH),  # layer4 conv1
    (512, 2048, 7,  7,  (1, 1), 1, 0, BS, True, BS_ABH),   # layer4 conv3
    (1024, 2048, 14, 14, (1, 1), 2, 0, BS, True, BS_ABH),  # layer4 downsample (14->7)
]
# fmt: on


def _id(cfg):
    ic, oc, h, w, k, s, p, shard, _, _ = cfg
    tag = "H" if shard == HS else "B"
    return f"{k[0]}x{k[1]}_{ic}to{oc}_s{s}_{h}x{w}_{tag}"


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
@pytest.mark.parametrize("cfg", _LAYER_CONV2_3x3, ids=[_id(c) for c in _LAYER_CONV2_3x3])
def test_quasar_conv2d_layer_conv2_3x3(mesh_device, cfg):
    """layer2/3/4 conv2 (3x3) — the conv kernel (tilize + matmul)."""
    ic, oc, h, w, k, s, p, shard, reshard, abh = cfg
    _run_conv2d_l1(
        mesh_device,
        in_channels=ic,
        out_channels=oc,
        input_height=h,
        input_width=w,
        kernel_size=k,
        stride=s,
        padding=p,
        shard_layout=shard,
        reshard_if_not_optimal=reshard,
        act_block_h_override=abh,
        min_nodes=_MIN_NODES.get(_id(cfg), 1),
    )


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
def test_quasar_conv2d_untilized_out_relu(mesh_device):
    """layer2.conv2 with a row-major output: the conv kernel untilizes from Dest with the packer ReLU."""
    ic, oc, h, w, k, s, p, shard, reshard, abh = _LAYER_CONV2_3x3[1]
    _run_conv2d_l1(
        mesh_device,
        in_channels=ic,
        out_channels=oc,
        input_height=h,
        input_width=w,
        kernel_size=k,
        stride=s,
        padding=p,
        shard_layout=shard,
        reshard_if_not_optimal=reshard,
        act_block_h_override=abh,
        output_layout=ttnn.ROW_MAJOR_LAYOUT,
    )


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
@pytest.mark.parametrize("cfg", _LAYER_CONV_1x1, ids=[_id(c) for c in _LAYER_CONV_1x1])
def test_quasar_conv2d_layer_conv_1x1(mesh_device, cfg):
    """layer2/3/4 conv1 / conv3 / downsample (1x1) — the MATMUL path (no tilize)."""
    ic, oc, h, w, k, s, p, shard, reshard, abh = cfg
    grid = mesh_device.compute_with_storage_grid_size()
    if _id(cfg) == "1x1_512to2048_s1_7x7_B" and grid.x * grid.y < 2:
        pytest.skip("one node holds all of N: a weights block of 16 x 64 tiles is more than one buffer op moves")
    _run_conv2d_l1(
        mesh_device,
        in_channels=ic,
        out_channels=oc,
        input_height=h,
        input_width=w,
        kernel_size=k,
        stride=s,
        padding=p,
        shard_layout=shard,
        reshard_if_not_optimal=reshard,
        act_block_h_override=abh,
        min_nodes=_MIN_NODES.get(_id(cfg), 1),
    )


# ---------------------------------------------------------------------------------------------------------
# Layer 3/4 shapes forced to HEIGHT_SHARDED instead of the model's BLOCK_SHARDED. The layer 4 downsample
# (1x1 1024->2048 stride 2) is not here: height-sharded it fits no grid, and test_conv2d_layer4_l1_fit.py checks
# that host error.
# Run just these:  -k as_hs
# fmt: off
_LAYER34_AS_HS_3x3 = [
    (256, 256, 28, 28, (3, 3), 2, 1, HS, True, 32),  # layer3_module1.conv2 (28->14)
    (256, 256, 14, 14, (3, 3), 1, 1, HS, True, 32),  # layer3.conv2
    (512, 512, 14, 14, (3, 3), 2, 1, HS, True, 32),  # layer4_module1.conv2 (14->7)
    (512, 512, 7,  7,  (3, 3), 1, 1, HS, True, 32),  # layer4.conv2
]
_LAYER34_AS_HS_1x1 = [
    (512, 256, 28, 28, (1, 1), 1, 0, HS, True, 32),   # layer3 conv1
    (256, 1024, 14, 14, (1, 1), 1, 0, HS, True, 32),  # layer3 conv3
    (512, 1024, 28, 28, (1, 1), 2, 0, HS, True, 32),  # layer3 downsample (28->14)
    (1024, 512, 14, 14, (1, 1), 1, 0, HS, True, 32),  # layer4 conv1
    (512, 2048, 7,  7,  (1, 1), 1, 0, HS, True, 32),   # layer4 conv3
]
# fmt: on


def _id_hs(cfg):
    ic, oc, h, w, k, s, p, _shard, _, _ = cfg
    return f"{k[0]}x{k[1]}_{ic}to{oc}_s{s}_{h}x{w}_asHS"


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
@pytest.mark.parametrize("cfg", _LAYER34_AS_HS_3x3, ids=[_id_hs(c) for c in _LAYER34_AS_HS_3x3])
def test_quasar_conv2d_layer34_as_hs_3x3(mesh_device, cfg):
    """layer3/4 conv2 (3x3) forced HEIGHT_SHARDED (vs the model's BLOCK_SHARDED)."""
    ic, oc, h, w, k, s, p, shard, reshard, abh = cfg
    _run_conv2d_l1(
        mesh_device,
        in_channels=ic,
        out_channels=oc,
        input_height=h,
        input_width=w,
        kernel_size=k,
        stride=s,
        padding=p,
        shard_layout=shard,
        reshard_if_not_optimal=reshard,
        act_block_h_override=abh,
        min_nodes=_MIN_NODES.get(_id_hs(cfg), 1),
    )


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
@pytest.mark.parametrize("cfg", _LAYER34_AS_HS_1x1, ids=[_id_hs(c) for c in _LAYER34_AS_HS_1x1])
def test_quasar_conv2d_layer34_as_hs_1x1(mesh_device, cfg):
    """layer3/4 conv1/conv3/downsample (1x1) forced HEIGHT_SHARDED (vs BLOCK_SHARDED) -> matmul path."""
    ic, oc, h, w, k, s, p, shard, reshard, abh = cfg
    _run_conv2d_l1(
        mesh_device,
        in_channels=ic,
        out_channels=oc,
        input_height=h,
        input_width=w,
        kernel_size=k,
        stride=s,
        padding=p,
        shard_layout=shard,
        reshard_if_not_optimal=reshard,
        act_block_h_override=abh,
        min_nodes=_MIN_NODES.get(_id_hs(cfg), 1),
    )
