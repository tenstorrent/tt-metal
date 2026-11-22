# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Galaxy validation of persistent slot-prefill QSA metadata."""

import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tt.slot_attention import PrefillChunk


def _device_values(tensor):
    """Read all device shards in mesh order."""
    return [ttnn.to_torch(device_tensor).cpu() for device_tensor in ttnn.get_device_tensors(tensor)]


def _buffer_addresses(tensor):
    """Physical addresses of every shard on the Galaxy mesh."""
    addresses = []
    for device_tensor in ttnn.get_device_tensors(tensor):
        if not hasattr(device_tensor, "buffer_address"):
            raise AssertionError(
                "TTNN tensor does not expose buffer_address(); " "cannot validate trace-address stability"
            )
        addresses.append(int(device_tensor.buffer_address()))
    return tuple(addresses)


def _assert_values(chunk, start, valid, ends, ratio):
    expected = PrefillChunk._values(start, chunk.length, valid, ends, ratio)
    _, _, rows, blocks, tail, keep = expected

    expected_tensors = {
        "rows": rows,
        "blocks": blocks,
        "tail": tail,
        "keep": keep,
    }

    for name, host in expected_tensors.items():
        actual = _device_values(getattr(chunk, name))
        expected_values = host.reshape(-1, *host.shape[2:])

        assert len(actual) == valid.numel(), f"{name}: expected {valid.numel()} device shards, got {len(actual)}"

        for i, device_value in enumerate(actual):
            expected_value = expected_values[i]

            # The mesh helpers may add singleton dimensions.
            actual_flat = device_value.flatten()
            expected_flat = expected_value.flatten().to(actual_flat.dtype)

            assert actual_flat.numel() >= expected_flat.numel(), f"{name}: device {i} has insufficient elements"

            torch.testing.assert_close(
                actual_flat[: expected_flat.numel()],
                expected_flat,
                rtol=0,
                atol=0,
                msg=f"{name}: device {i}",
            )


@parametrize_galaxy()
def test_slot_prefill_chunk_persistent_updates(mesh_device):
    rows, cols = 8, 4
    ratio = 4
    length = 128

    valid = torch.full((rows, cols), 128, dtype=torch.long)
    ends = torch.zeros((rows, cols), dtype=torch.bool)

    chunk = PrefillChunk.build(mesh_device, 0, length, valid, ends, ratio)

    try:
        original = {name: getattr(chunk, name) for name in ("rows", "blocks", "tail", "keep")}

        addresses = {name: _buffer_addresses(getattr(chunk, name)) for name in ("rows", "blocks", "tail", "keep")}

        _assert_values(chunk, 0, valid, ends, ratio)

        # Second chunk: mixed active, inactive, and ending users.
        valid2 = torch.full((rows, cols), 128, dtype=torch.long)
        valid2[0, 0] = 65
        valid2[1, 1] = 0
        valid2[2, 2] = 96
        valid2[3, 3] = 1

        ends2 = torch.zeros((rows, cols), dtype=torch.bool)
        ends2[0, 0] = True
        ends2[2, 2] = True
        ends2[3, 3] = True

        chunk.update(mesh_device, 128, valid2, ends2, ratio)

        for name, tensor in original.items():
            assert getattr(chunk, name) is tensor, f"{name}: persistent tensor object changed"

        for name, before in addresses.items():
            assert (
                _buffer_addresses(getattr(chunk, name)) == before
            ), f"{name}: physical device-buffer addresses changed"

        _assert_values(chunk, 128, valid2, ends2, ratio)

        # Reuse the same buffers for another compatible chunk.
        valid3 = torch.full((rows, cols), 128, dtype=torch.long)
        ends3 = torch.zeros((rows, cols), dtype=torch.bool)
        ends3[0, 1] = True

        chunk.update(mesh_device, 256, valid3, ends3, ratio)
        for name, before in addresses.items():
            assert (
                _buffer_addresses(getattr(chunk, name)) == before
            ), f"{name}: physical device-buffer addresses changed"

        _assert_values(chunk, 256, valid3, ends3, ratio)

    finally:
        chunk.free()
