# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A masked wide prompt must equal T32 plus all following decode tokens."""

import statistics
import time

import torch

import ttnn

from .model import Model


def test(mesh):
    tokens = torch.load("/tmp/cascade-reference/long.pt", mmap=True, weights_only=True)["tokens"].flatten()
    m = Model(mesh, 16, 1048576, bulk=False, prefix_slots=128)
    try:
        m.allocate_cache(8208, 128)
        group = m.prompt.wide
        group.tail_min = 33
        m.warmup(1, sample=True)
        m.prompt.warmup()
        for p in (m.prompt, group):
            p.trace(False)
            p.trace(True)
        m._trace(1, True)
        table = torch.tensor([7, 5, 3, 1], dtype=torch.int32)
        m.prompt.prefill(tokens[:128], 0, 2, table, save=18, save_at=128)

        def run(pos, n, wide):
            m.prompt.wide = group if wide else None
            times = []
            for trial in range(3):
                start = time.perf_counter()
                out = m.prompt.prefill(tokens[pos : pos + n], pos, 0, table, restore=18 if pos else 0)
                times.append((time.perf_counter() - start) * 1000)
            chain = [out]
            for i in range(pos + n, pos + n + 3):
                chain.append(m.decode(tokens[i : i + 1], torch.tensor([i]), [0], table.view(1, -1))[0])
            return torch.stack(chain), statistics.median(times)

        for pos in (128, 0):
            for n in (33, 48, 64, 65, 80, 95, 96, 97, 111, 126, 127, 128):
                ref, slow = run(pos, n, False)
                actual, fast = run(pos, n, True)
                delta = (actual - ref).abs().amax(1)
                print("partial", pos, n, round(slow, 3), round(fast, 3), "max", delta.tolist(), flush=True)
                torch.testing.assert_close(actual, ref, atol=0, rtol=0)
    finally:
        m.close()


if __name__ == "__main__":
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=192000000,
    )
    try:
        test(mesh)
    finally:
        ttnn.close_mesh_device(mesh)
