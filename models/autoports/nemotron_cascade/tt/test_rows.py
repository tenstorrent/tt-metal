# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Replay each golden input in every tile row and verify rank-local projection bits."""

import torch

import ttnn

from . import mamba
from .layer import Weights, run, upload


def verify(mesh):
    data = torch.load("/tmp/cascade-reference/short.pt", mmap=True, weights_only=True)
    gamma, weights = Weights().layer(0)
    up = upload(mesh, mamba.pack_in(weights), True)
    scale = upload(mesh, gamma.expand(32, -1))
    out = upload(mesh, torch.zeros(4, 32, 2592), True)
    violations = torch.zeros(32, dtype=torch.int64)
    maximum = 0
    for j, row in enumerate(data["hidden"][0]):
        x = upload(mesh, row.expand(32, -1))
        run(mesh, 32, "PROJECTION_ONLY", 81, x, scale, up, None, out)
        output = torch.cat([ttnn.to_torch(t).view(32, -1) for t in ttnn.get_device_tensors(out)], 1)
        assert output.isfinite().all()
        diff = output != output[:1]
        if diff.any():
            violations += diff.sum(-1)
            maximum = max(maximum, (output - output[:1]).abs().max().item())
        if (j + 1) % 32 == 0:
            print("rows", j + 1, "violations", violations.tolist(), "max", maximum, flush=True)
    assert not violations.any()


if __name__ == "__main__":
    torch.set_num_threads(3)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=16000000,
    )
    try:
        verify(dev)
    finally:
        ttnn.close_mesh_device(dev)
