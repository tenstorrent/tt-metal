# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check intermediate prompt lengths against a chain of independent T128 calls."""

import os
import statistics
import time

import torch

import ttnn

from .model import Model


def test(mesh):
    tokens = torch.load("/tmp/cascade-reference/long.pt", mmap=True, weights_only=True)["tokens"].int().flatten()
    table = torch.randperm(32, generator=torch.Generator().manual_seed(1729), dtype=torch.int32) + 1
    m = Model(mesh, 16, 1048576, bulk=True, prefix_slots=128)
    try:
        m.allocate_cache(8208, 128)
        p = m.prompt
        middle = p.intermediate
        assert [g.length for g in middle] == [512, 256]
        for batch in (1, 16):
            m.warmup(batch, sample=True)
        p.warmup()
        for group in (p, p.wide, *middle, p.bulk):
            for head in (False, True):
                group.trace(head)
        for batch in (1, 16):
            m._trace(batch, True)
            m._trace(batch, True, True)

        def run(start, size, schedule):
            p.intermediate = schedule
            elapsed = []
            end = start + size
            for _ in range(3 if size in (256, 512, 768) else 1):
                tick = time.perf_counter()
                output = p.prefill(tokens[start:end], start, 0, table, restore=18 if start else 0)
                elapsed.append(1e3 * (time.perf_counter() - tick))
            chain = [output]
            for i in range(end, end + 3):
                chain.append(m.decode(tokens[i : i + 1], torch.tensor([i]), [0], table.view(1, -1))[0])
            return statistics.median(elapsed), torch.stack(chain)

        for start in (0, 128):
            if start:
                p.prefill(tokens[:start], 0, 2, table, save=18, save_at=start)
            for size in (256, 257, 383, 384, 512, 545, 700, 768, 1023, 1536, 1792):
                control, gold = run(start, size, ())
                ms, current = run(start, size, middle)
                torch.testing.assert_close(current, gold, atol=0, rtol=0)
                print("prompt", start, size, "control and grouped ms", round(control, 3), round(ms, 3), flush=True)
        # Validate boundary states from inside the group as well as the tail
        # of each group. Restore into a different physical recurrent slot.
        for size in (256, 512, 768):
            for split in sorted({128, size - 128, size}):
                p.intermediate = ()
                expected = p.prefill(tokens[: size + 128], 0, 0, table)
                p.intermediate = middle
                p.prefill(tokens[:size], 0, 2, table, save=19, save_at=split)
                actual = p.prefill(tokens[split : size + 128], split, 5, table, restore=19)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                print("snapshot", size, split, "exact", flush=True)
    finally:
        m.close()


if __name__ == "__main__":
    os.environ["CASCADE_INTERMEDIATE"] = "both"
    torch.set_num_threads(6)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    device = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=192000000,
    )
    try:
        test(device)
    finally:
        ttnn.close_mesh_device(device)
