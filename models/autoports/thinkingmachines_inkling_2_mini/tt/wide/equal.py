# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Replay an unaligned sequence of variable-length chunks against a separate narrow page table."""

import argparse
import logging
import os
from pathlib import Path
from time import perf_counter

import torch

import ttnn

from ...reference.weights import Checkpoint
from ...serving.launch import CHECKPOINT
from ..decoder.graph import Backbone, Plan, cache_pages
from ..generator import VARIANT
from ..roofline import VISITS
from .graph import Prompt


def check(mesh, variant):
    root = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/short"
    ids = torch.load(root / "ids.pt", map_location="cpu", weights_only=True)
    net = Backbone(
        mesh, Checkpoint(CHECKPOINT), scaled="INK_MOE_OUTER" in variant, direct=True, paired="INK_LOW_REL" in variant
    )
    pages = (len(ids) + 127) // 128
    cache = [cache_pages(mesh, 2 * pages, variant=variant, visit=v) for v in range(len(VISITS))]
    tables = torch.randperm(2 * pages, generator=torch.Generator().manual_seed(719)).int().view(2, pages)
    small = Plan(net, cache, 16, 65536, chunk=True, variant=variant)
    wide = Prompt(net, cache, 128, 65536, dynamic=True, variant=variant)

    def get(t):
        return ttnn.to_torch(ttnn.get_device_tensors(t)[0])

    def upload_small(i):
        part = ids[i : i + 16]
        small.update(part, torch.arange(i, i + len(part)), tables[:1])
        return len(part)

    try:
        upload_small(0)
        small.eager()
        wide.update(ids[:128], 0, tables[1])
        wide.run(exact=True, project_last=False)
        probe = net.tail.project(wide.final, 32, last_indices=list(range(32)))
        ttnn.synchronize_device(mesh)
        small.capture()
        wide.capture(exact=True, project_last=False)
        narrow = []
        first = []
        for i in range(0, len(ids), 16):
            n = upload_small(i)
            small.execute()
            narrow.append(net.tail.to_host(small.logits)[:n])
            if i == 0:
                first = [(get(a), get(b)) for a, b in zip(small.residuals, small.outputs)]
        narrow = torch.cat(narrow)
        mismatches = []

        def observe(visit, residual, out):
            for key, d, e in zip(("residual", "output"), (residual, out), first[visit]):
                a = get(d)[:16]
                if not torch.equal(a, e):
                    mismatches.append((visit, key))
                    print(
                        "difference",
                        visit,
                        key,
                        "count",
                        int((a != e).sum()),
                        "max",
                        float((a - e).abs().max()),
                        "rel",
                        float((a - e).norm() / e.norm()),
                        flush=True,
                    )

        wide.run(exact=True, project_last=False, observe=observe)
        print("warm first differing layer", mismatches[:1], flush=True)
        at = 0
        # 579 positions, crossing several shuffled page boundaries.
        for n in (111, 128, 97, 121, 122):
            stop = at + n
            wide.update(ids[at:stop], at, tables[1])
            t0 = perf_counter()
            wide.replay()
            ttnn.synchronize_device(mesh)
            elapsed = perf_counter() - t0
            logits = []
            for offset in range(0, n, 32):
                count = min(32, n - offset)
                out = net.tail.project(wide.final, 32, out=probe, last_indices=range(offset, offset + 32))
                logits.append(net.tail.to_host(out)[:count])
            x = torch.cat(logits)
            y = narrow[at:stop]
            bad = (x != y).any(-1).nonzero().flatten()
            print(
                "dynamic chunk",
                at,
                stop,
                "ms",
                elapsed * 1000,
                "different",
                len(bad),
                "first",
                at + int(bad[0]) if len(bad) else None,
                "max",
                float((x - y).abs().max()),
                flush=True,
            )
            if len(bad):
                mismatches.append((at, stop))
            at = stop
        assert at == len(ids)
        assert not mismatches, mismatches
    finally:
        wide.close()
        small.close()


if __name__ == "__main__":
    from ..decoder.variants import VARIANTS

    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", nargs="+", choices=VARIANTS, default=VARIANT)
    opts = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(3)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=384 << 20
    )
    try:
        check(mesh, opts.variant)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
