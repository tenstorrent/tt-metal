# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Layer 4 convs forced HEIGHT_SHARDED on Quasar: which fit one node's L1, and that the ones that fit are correct.

HEIGHT_SHARDED keeps the whole output width N on every node, so the weights a node holds do not shrink with the
grid. Per case:
  - 1x1 stride-1 convs run as a matmul and fit on any grid.
  - 3x3 convs (K = 144 tiles) take the weights one kernel row at a time. They fit when a node runs one height
    block; on a one-node grid a node runs several, all kernel rows stay resident and the host rejects the ring.
  - The 1x1 stride-2 downsample (1024 -> 2048: 32 x 64 = 2048 weight tiles, 4 MB) fits no grid: the host rejects
    it. The model runs it BLOCK_SHARDED.
A case that does not fit is a check of the host error, not an expected fail.

Run (ttsim or emulator, slow dispatch):
  pytest -q models/demos/vision/classification/resnet50/quasar/tests/ops/test_conv2d_layer4_l1_fit.py
"""

import pytest
import torch

import ttnn
from models.common.utility_functions import is_wormhole_b0
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc

# bf16 + LoFi accumulation over a deep K (up to 144) is noisy -> 0.98.
PCC = 0.98
HS = ttnn.TensorMemoryLayout.HEIGHT_SHARDED


def _golden(torch_input_nchw, torch_weight, torch_bias, stride, padding):
    return torch.nn.functional.conv2d(
        torch_input_nchw, torch_weight, bias=torch_bias.reshape(-1), stride=stride, padding=padding
    )


def _make_conv_tensors(in_channels, out_channels, input_height, input_width, kh, kw):
    torch.manual_seed(0)
    torch_input_nchw = torch.randn((1, in_channels, input_height, input_width), dtype=torch.bfloat16).float()
    torch_weight = torch.randn((out_channels, in_channels, kh, kw), dtype=torch.bfloat16).float()
    torch_bias = torch.randn((1, 1, 1, out_channels), dtype=torch.bfloat16).float()
    return torch_input_nchw, torch_weight, torch_bias


def _run_conv(
    device,
    *,
    in_channels,
    out_channels,
    input_height,
    input_width,
    kernel_size,
    stride,
    padding,
    act_block_h_override=32,
    pcc=PCC,
):
    """Run a single layer4 conv HEIGHT_SHARDED and PCC-check vs torch."""
    kh, kw = kernel_size
    stride = (stride, stride) if isinstance(stride, int) else stride
    padding = (padding, padding) if isinstance(padding, int) else padding

    torch_input_nchw, torch_weight, torch_bias = _make_conv_tensors(
        in_channels, out_channels, input_height, input_width, kh, kw
    )
    torch_golden = _golden(torch_input_nchw, torch_weight, torch_bias, stride, padding)

    nhw = input_height * input_width
    flat = torch.permute(torch_input_nchw, (0, 2, 3, 1)).reshape(1, 1, nhw, in_channels).contiguous()

    # Pre-shard the activation into L1 (height-sharded) so conv2d takes the in-L1 (non-DRAM-slicing) path.
    # conv2d re-shards to its own optimal grid (reshard_if_not_optimal=True), so this shard split is only the
    # ingress layout, not the conv's compute grid.
    grid = device.compute_with_storage_grid_size()
    max_cores = grid.x * grid.y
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

    tt_weight = ttnn.from_torch(torch_weight, dtype=ttnn.bfloat16)
    tt_bias = ttnn.from_torch(torch_bias, dtype=ttnn.bfloat16)

    conv_config = ttnn.Conv2dConfig(
        weights_dtype=ttnn.bfloat16,
        shard_layout=HS,
        reshard_if_not_optimal=True,
        act_block_h_override=act_block_h_override,
    )
    compute_config = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.LoFi, packer_l1_acc=True
    )

    out, [oh, ow], [tt_weight, tt_bias] = ttnn.experimental.quasar.conv2d(
        input_tensor=tt_input,
        weight_tensor=tt_weight,
        bias_tensor=tt_bias,
        in_channels=in_channels,
        out_channels=out_channels,
        batch_size=1,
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

    tt_out = ttnn.to_torch(ttnn.from_device(out)).reshape(1, oh, ow, -1)[:, :, :, :out_channels]
    tt_out = torch.permute(tt_out, (0, 3, 1, 2))
    assert_with_pcc(torch_golden, tt_out.float(), pcc=pcc)


# ---------------------------------------------------------------------------
# Every distinct layer4 conv shape (ResNet50 layer4 = 3 bottleneck modules).
#   (in_ch, out_ch, H, W, kernel, stride, pad, min_nodes)
#   min_nodes: smallest number of compute nodes whose L1 holds the conv; None = fits no grid.
# ---------------------------------------------------------------------------
# fmt: off
_LAYER4 = [
    # 1x1 stride 1 (matmul)
    (1024, 512,  14, 14, (1, 1), 1, 0, 1),     # module1.conv1     (K=32)
    (2048, 512,  7,  7,  (1, 1), 1, 0, 1),     # modules2-3.conv1  (K=64)
    (512,  2048, 7,  7,  (1, 1), 1, 0, 1),     # conv3 expand      (N=64)
    (1024, 2048, 14, 14, (1, 1), 2, 0, None),  # module1.downsample (14->7, N=64): 4 MB of weights per node
    # 3x3 (K=144 tiles, one kernel row of weights at a time)
    (512,  512,  14, 14, (3, 3), 2, 1, 2),     # module1.conv2 (14->7)
    (512,  512,  7,  7,  (3, 3), 1, 1, 2),     # modules2-3.conv2 (7x7)
]
# fmt: on

L1_ERROR = "exceeds Tensix unreserved L1 size"


def _id4(cfg):
    ic, oc, h, w, k, s, p, _ = cfg
    tag = "conv2" if k == (3, 3) else ("downsample" if (ic, oc, s) == (1024, 2048, 2) else "conv1x1")
    return f"{tag}_{k[0]}x{k[1]}_{ic}to{oc}_s{s}_{h}x{w}_HS"


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
@pytest.mark.parametrize("cfg", _LAYER4, ids=[_id4(c) for c in _LAYER4])
def test_quasar_conv2d_layer4_l1_fit(mesh_device, cfg):
    """Each distinct layer4 conv HEIGHT_SHARDED: PCC against torch where it fits, the host L1 error where not."""
    # Sized for Quasar's L1 (about 3.7 MB per node); the weights do not fit Wormhole's 1.5 MB.
    if is_wormhole_b0():
        pytest.skip("Sized for Quasar L1; the layer4 weights overflow Wormhole's 1.5 MB per core.")
    ic, oc, h, w, k, s, p, min_nodes = cfg
    conv = dict(in_channels=ic, out_channels=oc, input_height=h, input_width=w, kernel_size=k, stride=s, padding=p)
    grid = mesh_device.compute_with_storage_grid_size()
    if min_nodes is None or grid.x * grid.y < min_nodes:
        with pytest.raises(RuntimeError, match=L1_ERROR):
            _run_conv(mesh_device, **conv)
        return
    _run_conv(mesh_device, **conv)
