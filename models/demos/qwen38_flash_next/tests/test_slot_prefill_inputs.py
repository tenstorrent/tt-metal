# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Persistent slot-prefill device-input tests."""

import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tt.slot_prefill_inputs import PersistentSlotPrefillInputs, buffer_addresses


def _shards(tensor):
    return [ttnn.to_torch(shard).cpu() for shard in ttnn.get_device_tensors(tensor)]


def _assert_same(a, b):
    lhs = _shards(a)
    rhs = _shards(b)

    assert len(lhs) == len(rhs)

    for x, y in zip(lhs, rhs):
        torch.testing.assert_close(x, y, rtol=0, atol=0)


@parametrize_galaxy()
def test_persistent_slot_prefill_inputs(mesh_device):
    shape = (1, 1, 128, 64)

    def make(value):
        return ttnn.from_torch(
            torch.full(shape, value, dtype=torch.bfloat16),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )

    ids = ttnn.from_torch(
        torch.zeros((1, 128), dtype=torch.int32),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )

    inputs = PersistentSlotPrefillInputs(
        ids_device=ids,
        cos=make(1),
        sin=make(0),
    )

    try:
        addresses = {name: buffer_addresses(getattr(inputs, name)) for name in ("ids_device", "cos", "sin")}

        ids2 = ttnn.from_torch(
            torch.full((1, 128), 7, dtype=torch.int32),
            device=mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )

        cos2 = make(2)
        sin2 = make(3)

        try:
            inputs.update(ids2, cos2, sin2)

            _assert_same(inputs.ids_device, ids2)
            _assert_same(inputs.cos, cos2)
            _assert_same(inputs.sin, sin2)

            for name, before in addresses.items():
                assert buffer_addresses(getattr(inputs, name)) == before

        finally:
            ttnn.deallocate(ids2)
            ttnn.deallocate(cos2)
            ttnn.deallocate(sin2)

    finally:
        inputs.free()
