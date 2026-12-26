# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Verify matching logits across prompt chunking and an interior prefix hit."""

import time

import torch

import ttnn

from .model import Model


def test(mesh):
    data = torch.load("/tmp/cascade-reference/long.pt", mmap=True, weights_only=True)
    tokens = data["tokens"].flatten()[:1152]
    table = torch.tensor([5, 7, 1, 12, 2, 4, 3, 11, 9, 8], dtype=torch.int32)
    m = Model(mesh, 16, 1048576, bulk=True, prefix_slots=128)
    try:
        m.allocate_cache(8208, 128)
        m.warmup(1, sample=True)
        m.prompt.warmup()
        for p in (m.prompt, m.prompt.wide, m.prompt.bulk, *m.prompt.intermediate):
            p.trace(False)
            p.trace(True)
        m._trace(1, True, True)
        group = m.prompt.bulk
        middle = m.prompt.intermediate
        for i in range(5):
            start = time.perf_counter()
            saved = m.prompt.prefill(tokens[:1024], 0, 2, table, save=18, save_at=896)
            print("T1024 saved ms", 1000 * (time.perf_counter() - start), flush=True)
        m.prompt.bulk = None
        m.prompt.intermediate = ()
        for i in range(3):
            start = time.perf_counter()
            ref = m.prefill(tokens[:1024], 0, 2, table)
            print("eight T128 ms", 1000 * (time.perf_counter() - start), flush=True)
        torch.testing.assert_close(saved, ref, atol=0, rtol=0)
        m.prompt.bulk = group
        m.prompt.intermediate = middle
        resume = m.prompt.prefill(tokens[896:], 896, 7, table, restore=18)
        cold = m.prefill(tokens, 0, 1, table)
        torch.testing.assert_close(resume, cold, atol=0, rtol=0)
        for i in range(6):
            start = time.perf_counter()
            m.prefill(tokens[:128], 0, 1, table)
            print("T128 ms", 1000 * (time.perf_counter() - start), flush=True)
        print("T1024 exact vs eight T128. Interior prefix hit exact.", flush=True)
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
