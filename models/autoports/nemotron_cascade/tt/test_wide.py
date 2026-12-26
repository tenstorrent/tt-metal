# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check merged 128-row prompt calculations and the next page handoff."""

import time

import torch

import ttnn

from .model import Model
from .test_prompt import compare


def test(mesh):
    data = torch.load("/tmp/cascade-reference/short.pt", mmap=True, weights_only=True)
    m = Model(mesh, 16, 1048576, grouped=True, prefix_slots=2)
    try:
        m.allocate_cache(8208, 128)
        t = data["tokens"]
        table = torch.tensor([5, 3, 6], dtype=torch.int32)
        m._table(table.view(1, -1))
        p = m.prompt.wide
        p.inputs(t, 0, 9)

        def observe(i, y):
            ranks = [ttnn.to_torch(d).view(128, -1).float() for d in ttnn.get_device_tensors(y)]
            assert all(torch.equal(ranks[0], r) for r in ranks)
            gold = data["hidden"][i + 1]
            err = (ranks[0] - gold).norm(dim=1) / gold.norm(dim=1)
            print("layer", i, "mean/max", err.mean().item(), err.max().item(), flush=True)
            assert err.isfinite().all()

        p.forward(True, observe)
        logits = m.read(32)
        compare(logits, data["logits"][96:])
        m.prompt.warmup()
        m.warmup(1)
        for i in range(6):
            tic = time.perf_counter()
            actual = m.prompt.prefill(t, 0, 9, table, save=18, save_at=128)
            print("T128 ms", 1000 * (time.perf_counter() - tic), flush=True)
            torch.testing.assert_close(logits[-1], actual, atol=0, rtol=0)
        resumed = m.prompt.prefill(t, 128, 8, table, restore=18)
        cold = m.prompt.prefill(torch.cat([t, t]), 0, 9, table)
        torch.testing.assert_close(cold, resumed, atol=0, rtol=0)
    finally:
        m.close()


if __name__ == "__main__":
    torch.set_num_threads(6)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=192000000,
    )
    try:
        test(dev)
    finally:
        ttnn.close_mesh_device(dev)
