# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn

from ...parallel.manager import CCLManager
from ...utils.check import assert_quality
from ...utils.tensor import from_torch, to_torch


@pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [((2, 4), {"fabric_config": ttnn.FabricConfig.FABRIC_1D})],
    ids=["2x4"],
    indirect=True,
)
@pytest.mark.parametrize("mesh_axis", [0, 1])
@pytest.mark.parametrize("output_only_first", [True, False], ids=["output_only_first", "full_first"])
def test_rs_ping_pong_buffer_with_and_without_intermediate(
    mesh_device: ttnn.MeshDevice, mesh_axis: int, output_only_first: bool
) -> None:
    """An output-only request (fused matmul + reduce-scatter) and a plain reduce-scatter can share a shape."""
    torch.manual_seed(0)
    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear)
    num_devices = mesh_device.shape[mesh_axis]
    shape = (1, 1, 64, 128 * num_devices)
    dim = 3

    def output_only_request():
        intermediate, output = ccl_manager.get_rs_ping_pong_buffer(shape, dim, mesh_axis, return_intermediate=False)
        assert intermediate is None
        assert tuple(output.shape) == (1, 1, 64, 128)

    def reduce_scatter():
        torch_input = torch.randn((num_devices, *shape[1:]), dtype=torch.bfloat16)
        tt_input = from_torch(torch_input, device=mesh_device, mesh_axes=[mesh_axis, None, None, None])
        # Twice, to use both buffers of the pair.
        for _ in range(2):
            tt_output = ccl_manager.reduce_scatter(tt_input, dim=dim, mesh_axis=mesh_axis, use_persistent_buffer=True)
            output = to_torch(tt_output, mesh_axes=[None, None, None, mesh_axis])
            assert_quality(torch_input.float().sum(dim=0, keepdim=True), output.float(), pcc=0.9999)

    if output_only_first:
        output_only_request()
        reduce_scatter()
    else:
        reduce_scatter()
        output_only_request()
