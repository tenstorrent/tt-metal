# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Per-device shard helpers shared by the KDA sequence-parallel mesh tests."""

import torch

import ttnn
from tests.ttnn.unit_tests.operations.experimental.kda.kda_test_utils import assert_bit_identical


def device_shards(tensor: ttnn.Tensor) -> list[torch.Tensor]:
    return [ttnn.to_torch(t).clone() for t in ttnn.get_device_tensors(tensor)]


def sp_rank(index: int, mesh_device: ttnn.MeshDevice, axis: int) -> int:
    return index // tuple(mesh_device.shape)[1] if axis == 0 else index % tuple(mesh_device.shape)[1]


def assert_immutable(tensors: list[ttnn.Tensor], before: list[list[torch.Tensor]]) -> None:
    for tensor, snapshots in zip(tensors, before, strict=True):
        for expected, actual in zip(snapshots, device_shards(tensor), strict=True):
            assert_bit_identical(expected, actual, name="immutable SP input")
