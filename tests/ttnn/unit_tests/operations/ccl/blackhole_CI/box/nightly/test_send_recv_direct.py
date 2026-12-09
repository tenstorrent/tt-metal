# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn

DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG
TILE = ttnn.TILE_LAYOUT
ROW_MAJOR = ttnn.ROW_MAJOR_LAYOUT

# Page sizes are chosen against the default 4352 B fabric payload: one page per packet (fp32 tiles,
# row-major rows of 2208 B and 4352 B), two per packet (bf16 tiles, 2176 B rows) and none (4416 B rows).
CASES = {
    "fp32_tile_5_pages": ((1, 1, 32, 160), ttnn.float32, TILE, DRAM, 1),
    "fp32_tile_63_pages": ((1, 3, 96, 224), ttnn.float32, TILE, DRAM, 1),
    "fp32_tile_480_pages": ((2, 3, 256, 320), ttnn.float32, TILE, DRAM, 1),
    "fp32_tile_63_pages_two_cores": ((1, 3, 96, 224), ttnn.float32, TILE, DRAM, 2),
    "fp32_tile_5_pages_two_cores": ((1, 1, 32, 160), ttnn.float32, TILE, DRAM, 2),
    "fp32_tile_1_page_two_cores": ((1, 1, 32, 32), ttnn.float32, TILE, DRAM, 2),
    "bf16_tile_63_pages": ((1, 3, 96, 224), ttnn.bfloat16, TILE, DRAM, 1),
    "fp32_tile_l1": ((1, 3, 96, 224), ttnn.float32, TILE, L1, 1),
    "fp32_row_over_half_packet": ((1, 1, 37, 552), ttnn.float32, ROW_MAJOR, DRAM, 1),
    "fp32_row_half_packet": ((1, 1, 37, 544), ttnn.float32, ROW_MAJOR, DRAM, 1),
    "fp32_row_full_packet": ((1, 1, 37, 1088), ttnn.float32, ROW_MAJOR, DRAM, 1),
    "fp32_row_over_packet": ((1, 1, 37, 1104), ttnn.float32, ROW_MAJOR, DRAM, 1),
}

ORIGIN = ttnn.MeshCoordinate(0, 0)


def _random_input(shape, dtype):
    if dtype == ttnn.bfloat16:
        return torch.randn(shape, dtype=torch.bfloat16)
    return torch.randn(shape, dtype=torch.float32)


def _make_socket_pair(sender, receiver, num_connections):
    connections = [
        ttnn.SocketConnection(
            ttnn.MeshCoreCoord(ORIGIN, ttnn.CoreCoord(i, 0)),
            ttnn.MeshCoreCoord(ORIGIN, ttnn.CoreCoord(i, 1)),
        )
        for i in range(num_connections)
    ]
    socket_config = ttnn.SocketConfig(connections, ttnn.SocketMemoryConfig(ttnn.BufferType.L1, 1024))
    return ttnn.create_socket_pair(sender, receiver, socket_config)


def _send_recv_and_compare(sender, receiver, send_socket, recv_socket, shape, dtype, layout, memory_config):
    torch_input = _random_input(shape, dtype)
    input_tensor = ttnn.from_torch(torch_input, dtype=dtype, layout=layout, device=sender, memory_config=memory_config)
    output_tensor = ttnn.allocate_tensor_on_device(input_tensor.spec, receiver)

    ttnn.experimental.send_direct_async(input_tensor, send_socket)
    ttnn.experimental.recv_direct_async(output_tensor, recv_socket)
    ttnn.synchronize_device(sender)
    ttnn.synchronize_device(receiver)

    torch_output = ttnn.to_torch(output_tensor, mesh_composer=ttnn.ConcatMeshToTensor(receiver, dim=0))
    assert torch.equal(torch_output.to(torch_input.dtype), torch_input)
    return input_tensor, output_tensor


@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_2D}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 2)], indirect=True)
@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_send_recv_direct_bit_exact(mesh_device, case):
    shape, dtype, layout, memory_config, num_connections = case
    if mesh_device.arch() == ttnn.device.Arch.WORMHOLE_B0 and memory_config == DRAM:
        pytest.skip("send_direct_async hangs on Wormhole for DRAM tensors (#68744, #68745)")
    sender = mesh_device.create_submesh(ttnn.MeshShape(1, 1), ttnn.MeshCoordinate(0, 0))
    receiver = mesh_device.create_submesh(ttnn.MeshShape(1, 1), ttnn.MeshCoordinate(0, 1))
    links = ttnn.get_forwarding_link_indices(
        mesh_device, sender.get_fabric_node_id(ORIGIN), receiver.get_fabric_node_id(ORIGIN)
    )
    if len(links) < num_connections:
        pytest.skip(f"Needs {num_connections} fabric links between the two chips")

    send_socket, recv_socket = _make_socket_pair(sender, receiver, num_connections)
    args = (sender, receiver, send_socket, recv_socket, shape, dtype, layout, memory_config)
    send_cache_entries = sender.num_program_cache_entries() + 1
    recv_cache_entries = receiver.num_program_cache_entries() + 1
    # Earlier tensors stay allocated, so each cached run gets new input and output addresses.
    kept = [_send_recv_and_compare(*args)]
    assert sender.num_program_cache_entries() == send_cache_entries
    assert receiver.num_program_cache_entries() == recv_cache_entries
    for _ in range(2):
        kept.append(_send_recv_and_compare(*args))
        assert sender.num_program_cache_entries() == send_cache_entries
        assert receiver.num_program_cache_entries() == recv_cache_entries
