# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# Simple TTNN example demonstrating the ability to interface with multiple MeshDevices across multiple processes.
# We also demonstrate how a user can setup a pipeline across MeshDevices using sockets.
# Run this on a Tenstorrent Galaxy system as follows:
# python3 tests/tt_metal/tt_fabric/utils/generate_rank_bindings.py (this generates the rank binding file)
# tt-run --rank-binding 4x4_multi_mesh_rank_binding.yaml python3 tests/ttnn/distributed/test_multi_mesh.py

# The rank binding file initializes a single physical 4x4 mesh per process.
# The mesh graph descriptor used for this workload is: tests/tt_metal/tt_fabric/custom_mesh_descriptors/wh_galaxy_split_4x4_multi_mesh.textproto

# Debug build of this test: when the receiver's data is wrong, it reports which socket connection
# (sender chip -> receiver chip) carried bad data and what the bad data looks like. Every report line
# starts with "MMDBG" so CI logs can be grepped. A failure no longer hangs the job: both ranks always
# reach the barrier and close the device, and the receiver exits non-zero afterwards.

import os
import sys

import torch
import ttnn

MESH_ROWS = 4
MESH_COLS = 4
TILE = 32
ITERATION = os.environ.get("TT_MMDBG_ITER", "0")


def log(rank, message):
    print(f"MMDBG iter={ITERATION} rank={rank} {message}", flush=True)


def split_into_shards(full_tensor):
    """Split a [1, 1, H, W] tensor into the per-device blocks ShardTensor2dMesh(dims=(2, 3)) produces."""
    height, width = full_tensor.shape[-2], full_tensor.shape[-1]
    shard_h, shard_w = height // MESH_ROWS, width // MESH_COLS
    return {
        (row, col): full_tensor[0, 0, row * shard_h : (row + 1) * shard_h, col * shard_w : (col + 1) * shard_w]
        for row in range(MESH_ROWS)
        for col in range(MESH_COLS)
    }


def describe_connection(device, socket, row, col):
    """Name the chips at both ends of the socket connection for mesh coordinate (row, col)."""
    coord = ttnn.MeshCoordinate(row, col)
    parts = []
    try:
        parts.append(f"sender={socket.get_fabric_node_id(ttnn.SocketEndpoint.SENDER, coord)}")
        parts.append(f"receiver={socket.get_fabric_node_id(ttnn.SocketEndpoint.RECEIVER, coord)}")
    except Exception as error:  # report what we can, never fail the test on bookkeeping
        parts.append(f"fabric_node_lookup_failed={error!r}")
    try:
        parts.append(f"local_physical_chip={device.get_device_id(coord)}")
    except Exception as error:
        parts.append(f"physical_chip_lookup_failed={error!r}")
    return " ".join(parts)


def find_tile_source(tile, expected_tiles):
    """Return the (shard, tile) location of an expected tile that equals this tile exactly, if any."""
    for location, candidate in expected_tiles.items():
        if torch.equal(tile, candidate):
            return location
    return None


def describe_shard_mismatch(received, expected, expected_tiles):
    """Summarize how a received shard differs bit-for-bit from the expected shard. None if identical."""
    bits_type = torch.int32 if received.element_size() == 4 else torch.int16
    received_bits = received.contiguous().view(bits_type).to(torch.int64)
    expected_bits = expected.contiguous().view(bits_type).to(torch.int64)
    bad = received_bits != expected_bits
    bad_count = int(bad.sum())
    if bad_count == 0:
        return None

    tiles_h, tiles_w = received.shape[0] // TILE, received.shape[1] // TILE
    bad_tiles = bad.reshape(tiles_h, TILE, tiles_w, TILE).any(dim=3).any(dim=1).nonzero().tolist()

    bad_received = received[bad]
    flipped = (received_bits[bad] ^ expected_bits[bad]).tolist()
    width = received.element_size() * 8
    mask = (1 << width) - 1
    flipped = [value & mask for value in flipped]
    flipped_bit_counts = [bin(value).count("1") for value in flipped]
    bit_position_histogram = {}
    for value in flipped:
        for bit in range(width):
            if (value >> bit) & 1:
                bit_position_histogram[bit] = bit_position_histogram.get(bit, 0) + 1
    top_bits = sorted(bit_position_histogram.items(), key=lambda item: -item[1])[:6]

    first_row, first_col = bad.nonzero()[0].tolist()
    lines = [
        f"bad_elements={bad_count}/{bad.numel()} bad_tiles={len(bad_tiles)}/{tiles_h * tiles_w}",
        f"bad_tile_coords(first 16)={bad_tiles[:16]}",
        f"first_bad=({first_row},{first_col}) got={received[first_row, first_col].item()!r} "
        f"want={expected[first_row, first_col].item()!r}",
        f"bad_values: zeros={int((bad_received == 0).sum())} nan={int(torch.isnan(bad_received).sum())} "
        f"inf={int(torch.isinf(bad_received).sum())}",
        f"flipped_bits_per_bad_element: one={flipped_bit_counts.count(1)} two={flipped_bit_counts.count(2)} "
        f"more={sum(1 for count in flipped_bit_counts if count > 2)} top_bit_positions={top_bits}",
    ]
    # Does a bad tile hold some other tile's correct data (misrouted / stale / wrong offset) or garbage?
    for tile_row, tile_col in bad_tiles[:8]:
        tile = received[tile_row * TILE : (tile_row + 1) * TILE, tile_col * TILE : (tile_col + 1) * TILE]
        source = find_tile_source(tile, expected_tiles)
        tile_bad = int(bad[tile_row * TILE : (tile_row + 1) * TILE, tile_col * TILE : (tile_col + 1) * TILE].sum())
        lines.append(
            f"tile({tile_row},{tile_col}) bad_elements={tile_bad} "
            + (f"equals_expected_tile_at shard{source[0]} tile{source[1]}" if source else "matches_no_expected_tile")
        )
    return lines


def index_expected_tiles(expected_shards):
    tiles = {}
    for shard_coord, shard in expected_shards.items():
        for tile_row in range(shard.shape[0] // TILE):
            for tile_col in range(shard.shape[1] // TILE):
                tiles[(shard_coord, (tile_row, tile_col))] = shard[
                    tile_row * TILE : (tile_row + 1) * TILE, tile_col * TILE : (tile_col + 1) * TILE
                ].contiguous()
    return tiles


def compare_shards(rank, label, received_full, expected_full, device, socket):
    """Compare per device; log every mismatching connection. Returns the number of bad shards."""
    received_shards = split_into_shards(received_full)
    expected_shards = split_into_shards(expected_full)
    expected_tiles = None
    bad_shards = 0
    for (row, col), expected in expected_shards.items():
        if expected_tiles is None:
            expected_tiles = index_expected_tiles(expected_shards)
        mismatch = describe_shard_mismatch(received_shards[(row, col)], expected, expected_tiles)
        if mismatch is None:
            continue
        bad_shards += 1
        log(rank, f"{label} MISMATCH coord=({row},{col}) {describe_connection(device, socket, row, col)}")
        for line in mismatch:
            log(rank, f"{label}   coord=({row},{col}) {line}")
    log(rank, f"{label} summary bad_shards={bad_shards}/{MESH_ROWS * MESH_COLS}")
    return bad_shards


def to_full_torch(tensor, device, mesh_shape):
    return ttnn.to_torch(
        ttnn.from_device(tensor),
        mesh_composer=ttnn.ConcatMesh2dToTensor(device, mesh_shape=mesh_shape, dims=(2, 3)),
    )


def run_multiprocess_workload():
    torch.manual_seed(0)
    # Initialize TT-Fabric to route data over Ethernet
    # Use Fabric 2D mode in this case, to route date between meshes
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D)
    # Each process interfaces with a single 4x4 MeshDevice
    # Sockets are used to route data between meshes
    mesh_shape = ttnn.MeshShape(MESH_ROWS, MESH_COLS)
    device = ttnn.open_mesh_device(mesh_shape=mesh_shape)

    # The distributed context gets initialized once a device is opened.
    # This allows the user to use Multi-Host APIs without having to explicitly initialize the distributed context.
    if not ttnn.distributed_context_is_initialized():
        raise ValueError("Distributed context not initialized")
    if int(ttnn.distributed_context_get_size()) != 2:
        raise ValueError("This test requires 2 processes to run")
    rank = int(ttnn.distributed_context_get_rank())

    # Setup the sender and receiver sockets
    # Each socket endpoint is bound to a single core (0, 0)
    # The socket connects each physical device in the sender mesh
    # to a corresponding physical device in the receiver mesh (as specified by the socket connections)
    sender_logical_coord = ttnn.CoreCoord(0, 0)
    recv_logical_coord = ttnn.CoreCoord(0, 0)
    socket_connections = []
    for coord in ttnn.MeshCoordinateRange(mesh_shape):
        socket_connections.append(
            ttnn.SocketConnection(
                ttnn.MeshCoreCoord(coord, sender_logical_coord), ttnn.MeshCoreCoord(coord, recv_logical_coord)
            )
        )
    # Setup the socket intermediate buffer in L1 and initialize its size to 4KB
    socket_mem_config = ttnn.SocketMemoryConfig(ttnn.BufferType.L1, 4096)
    # Process 0 is the sender and process 1 is the receiver. Reflect this in the socket config
    sender_rank = 0
    receiver_rank = 1
    socket_config = ttnn.SocketConfig(socket_connections, socket_mem_config, sender_rank, receiver_rank)

    # Initialize random input tensor and move it to the device
    torch_input = torch.randn(1, 1, 1024, 1024, dtype=torch.float32)
    ttnn_input = ttnn.from_torch(
        torch_input,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(device, dims=(2, 3), mesh_shape=mesh_shape),
    )

    def torch_op_chain(tensor):
        return torch.exp(torch.nn.functional.relu(tensor))

    failed = False
    try:
        if rank == sender_rank:
            # Create send socket, run the first op on the input tensor and forward the result to the receiver
            send_socket = ttnn.MeshSocket(device, socket_config)
            for row in range(MESH_ROWS):
                for col in range(MESH_COLS):
                    log(rank, f"connection coord=({row},{col}) {describe_connection(device, send_socket, row, col)}")
            sent = ttnn.relu(ttnn_input)
            ttnn.experimental.send_async(sent, send_socket)
            # The data that went into the socket, read back locally (no fabric involved).
            sent_torch = to_full_torch(sent, device, mesh_shape)
            compare_shards(
                rank, "sender_relu_vs_torch", sent_torch, torch.nn.functional.relu(torch_input), device, send_socket
            )
        else:
            # Create the recv socket and allocate a tensor on the device to receive the result from the sender
            recv_socket = ttnn.MeshSocket(device, socket_config)
            upstream_input = ttnn.allocate_tensor_on_device(ttnn_input.spec, device)
            ttnn.experimental.recv_async(upstream_input, recv_socket)

            # Raw socket payload vs. the same relu computed on this mesh: isolates the transfer itself.
            received_raw = to_full_torch(upstream_input, device, mesh_shape)
            local_relu = to_full_torch(ttnn.relu(ttnn_input), device, mesh_shape)
            raw_bad = compare_shards(rank, "received_vs_local_relu", received_raw, local_relu, device, recv_socket)

            # Run the second op on the received tensor and convert it to a torch tensor
            torch_tensor = to_full_torch(ttnn.exp(upstream_input), device, mesh_shape)
            # Compare the result with the expected result (the original pass/fail criterion)
            end_to_end_ok = torch.allclose(torch_tensor, torch_op_chain(torch_input))
            log(rank, f"end_to_end_allclose={end_to_end_ok} raw_bad_shards={raw_bad}")
            if end_to_end_ok and raw_bad == 0:
                print("Test passed: Output tensor matches expected tensor")
            else:
                failed = True
                print("Test failed: Output tensor does not match expected tensor", flush=True)
    except Exception as error:
        failed = True
        log(rank, f"EXCEPTION {error!r}")
    finally:
        # Always reach the barrier and close the device so a failure on one rank cannot hang the other.
        ttnn.distributed_context_barrier()
        ttnn.close_device(device)
    return failed


if __name__ == "__main__":
    sys.exit(1 if run_multiprocess_workload() else 0)
