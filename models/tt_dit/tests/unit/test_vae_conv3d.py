# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn

from ...models.vae.vae import VaeContext, VaeConv2d, _prepare_conv3d_weight
from ...parallel.manager import CCLManager
from ...utils import tensor
from ...utils.check import assert_quality
from ...utils.tensor import local_device_to_torch


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
def test_prepare_conv3d_weight_matches_ttnn(*, mesh_device: ttnn.MeshDevice) -> None:
    weight = torch.randn(64, 96, 3, 3)
    c_in_block = 32

    expected = ttnn.experimental.prepare_conv3d_weights(
        weight_tensor=ttnn.from_torch(weight.unsqueeze(2), dtype=ttnn.bfloat16),
        C_in_block=c_in_block,
        device=mesh_device,
    )

    prepared = _prepare_conv3d_weight(weight.to(torch.bfloat16), c_in_block=c_in_block)
    assert torch.equal(prepared, local_device_to_torch(expected))


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "l1_small_size": 32768}], indirect=True
)
@pytest.mark.parametrize(
    ("height", "width", "in_channels", "out_channels", "stride", "padding", "tensor_parallel", "shard_input"),
    [
        (64, 64, 32, 512, 1, 1, True, False),
        (64, 64, 128, 256, 1, 1, True, True),
        (64, 64, 512, 256, 1, 1, True, True),
        (64, 64, 128, 128, 1, 1, True, True),
        (64, 64, 128, 128, 2, (0, 1, 0, 1), True, True),
        (64, 64, 128, 3, 1, 1, False, False),
    ],
    ids=["out_tp_replicated", "out_tp_sharded", "in_tp", "in_tp_square", "in_tp_downsample", "no_tp"],
)
def test_vae_conv2d_conv3d_tp(
    *,
    mesh_device: ttnn.MeshDevice,
    height: int,
    width: int,
    in_channels: int,
    out_channels: int,
    stride: int,
    padding: int | tuple[int, int, int, int],
    tensor_parallel: bool,
    shard_input: bool,
) -> None:
    tp_axis = 1
    ctx = VaeContext(
        device=mesh_device,
        tp_axis=tp_axis,
        ccl_manager=CCLManager(mesh_device, topology=ttnn.Topology.Linear),
        use_conv3d=True,
    )
    tt_model = VaeConv2d(
        in_channels,
        out_channels,
        kernel_size=3,
        stride=stride,
        padding=padding,
        tensor_parallel=tensor_parallel,
        ctx=ctx,
    )

    torch_model = torch.nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride)
    torch_model.eval()
    tt_model.load_torch_state_dict(torch_model.state_dict())

    torch_input = torch.randn(1, height, width, in_channels)
    tt_input = tensor.from_torch(
        torch_input, device=mesh_device, mesh_axes=[None, None, None, tp_axis if shard_input else None]
    )
    tt_output = tt_model.forward(tt_input)

    top, bottom, left, right = (padding,) * 4 if isinstance(padding, int) else padding
    padded = torch.nn.functional.pad(torch_input.permute(0, 3, 1, 2), (left, right, top, bottom))
    with torch.no_grad():
        expected = torch_model(padded).permute(0, 2, 3, 1)

    output = tensor.to_torch(tt_output, mesh_axes=[None, None, None, tp_axis if tensor_parallel else None])
    assert_quality(expected, output, pcc=0.999)
