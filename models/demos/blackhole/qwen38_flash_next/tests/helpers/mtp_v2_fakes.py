# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""A torch-backed ``ttnn`` for the MTP v2 no-device tests: fake tensors with a mesh topology, the fake ops over them,
the chunk kernel fakes and the source-pinning helpers."""

from __future__ import annotations

from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]  # the model package
GDN_SOURCE = ROOT / "ttnn" / "gdn.py"
PLE_SOURCE = ROOT / "ttnn" / "ple.py"
LAYER_SOURCE = ROOT / "ttnn" / "layer.py"
ROWS = 5


# --------------------------------------------------------------------------- torch-backed ttnn


class FakePLEStage:
    """Stands in for ``mtp_v2._PLEHostStage``: the fake tensors have no ``host_buffer`` (which the persistent host stage
    addresses shard by shard), so this keeps the written row blocks and builds the host tensor with the fake
    ``from_torch``."""

    def __init__(self, fake_ttnn, mesh_shape, model) -> None:
        self.fake_ttnn, self.mesh_shape, self.model, self.blocks = fake_ttnn, mesh_shape, model, {}

    def write(self, offset, rows) -> None:
        self.blocks[offset] = rows

    @property
    def host(self):
        rows = torch.cat([self.blocks[key] for key in sorted(self.blocks)], dim=2)
        return self.fake_ttnn.from_torch(
            rows.contiguous(),
            dtype=self.fake_ttnn.bfloat16,
            layout=self.fake_ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=self.fake_ttnn.ShardTensor2dMesh(
                self.model.mesh_device, mesh_shape=self.mesh_shape, dims=(None, 3)
            ),
        )


def install_fake_ple_stage(monkeypatch, fake_ttnn) -> None:
    from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2

    monkeypatch.setattr(mtp_v2, "_ple_stage", lambda model, verify: FakePLEStage(fake_ttnn, mtp_v2.MESH_SHAPE, model))


# --------------------------------------------------------------------------- GDN under the fake
