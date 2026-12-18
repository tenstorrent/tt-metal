# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Cold replay with a fixed number of visits using high-precision products."""

import argparse
import json
import logging
import os
from pathlib import Path
from time import perf_counter

import torch

import ttnn

from ..reference.metrics import compare
from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt.controller.planes import configure as dense
from ..tt.decoder.graph import Backbone, cache_pages
from ..tt.decoder.variants import VARIANTS, paired_visits, schedule, worker_l1_bytes
from ..tt.hybrid_layout import BUFFER_COUNT, GROUPS
from ..tt.moe.planes import configure as routers
from ..tt.roofline import VISITS
from ..tt.tail import LOCAL
from ..tt.wide.graph import Prompt, Workspace
from ..tt.wide.routes import allocate_records, read_records
from .agent_drift import load


class Split:
    """Route entire layers, retaining the same residual and refinement states."""

    def __init__(self, workspace, ordinary, weights, cache):
        assert workspace.rows == ordinary.rows
        self.precise = workspace
        self.ordinary = ordinary
        self.rows = workspace.rows
        self.bank = weights
        self.cache = cache
        self.variant = workspace.variant
        self.count = len(VISITS)

    def layer(self, visit, weights, states, prior, cache, *args, **kwargs):
        if visit < self.count:
            self.precise.layer(visit, weights, states, prior, cache, *args, **kwargs)
            self.residual = self.precise.residual
        else:
            self.ordinary.layer(
                visit, self.bank[VISITS[visit]], states, prior, self.cache[visit // GROUPS], *args, **kwargs
            )
            self.residual = self.ordinary.residual


def trial(net, weights, fixture, opts):
    mesh = net.mesh
    root = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts" / fixture
    ids, pos, mask, ref = (load(root / f"{s}.pt") for s in ("ids", "positions", "mask", "logits"))
    n = len(ids)
    rows = (n + 31) // 32 * 32
    assert torch.equal(pos, torch.arange(n)) and rows <= 2048
    chunks = (n + 127) // 128
    table = (
        torch.randperm(GROUPS * chunks, generator=torch.Generator().manual_seed(1)).int().add_(1).view(GROUPS, chunks)
    )

    def cache(variant):
        return [cache_pages(mesh, 1 + GROUPS * chunks, visit=i * GROUPS, variant=variant) for i in range(BUFFER_COUNT)]

    banks = cache(opts.variant)
    earlier = schedule(opts.variant, 16)
    later = schedule(opts.late, 16)
    prompt = Prompt(
        net, [banks[i // GROUPS] for i in range(len(VISITS))], rows, 2048, dynamic=True, hybrid=True, variant=earlier
    )
    prompt.update(ids.int(), 0, table)
    split = Split(prompt.workspace, Workspace(mesh, rows, later), weights, cache(later))
    prompt.workspace = split
    records = allocate_records(mesh, rows)
    proj = {k: net.tail.allocate(k, LOCAL) for k in {32, n % 32} if k}
    if fixture == "agent_first":
        where = opts.layers
        start = json.loads((root / "origin.json").read_text())["prompt"] - 1
        subsets = {"prompt": mask & (pos < start), "generated": mask & (pos >= start)}
    else:
        where = root
        subsets = None
    expected = torch.stack(
        [load(where / f"layer_{v:02d}.pt")["router_ids"][:n].long().sort().values for v in range(len(VISITS))]
    )
    assert expected.shape == (len(VISITS), n, 8)
    baseline = None
    try:
        for boundary in (48, *opts.boundaries, 48):
            split.count = boundary
            print("checking", fixture, boundary, flush=True)
            if boundary in (0, 48):
                prompt.run(exact=True, project_last=False)
                ttnn.synchronize_device(mesh)
            begin = perf_counter()
            prompt.run(exact=True, project_last=False)
            ttnn.synchronize_device(mesh)
            seconds = perf_counter() - begin
            prompt.run(exact=True, project_last=False, records=records)
            got = read_records(records, n).long().sort().values
            changed = (got != expected).any(dim=2)
            logits = []
            for i in range(0, n, 32):
                end = min(i + 32, n)
                out = net.tail.project(prompt.final, end - i, out=proj[end - i], last_indices=list(range(i, end)))
                logits.append(net.tail.to_host(out).clone())
            actual = torch.cat(logits)
            assert torch.isfinite(actual).all()
            if baseline is None:
                baseline = actual, got
            elif boundary == 48:
                torch.testing.assert_close(actual, baseline[0], rtol=0, atol=0)
                torch.testing.assert_close(got, baseline[1], rtol=0, atol=0)
                print("restored", fixture, flush=True)
            elif boundary:
                torch.testing.assert_close(got[:boundary], baseline[1][:boundary], rtol=0, atol=0)
            print(
                "boundary",
                fixture,
                boundary,
                round(seconds, 5),
                int(changed.sum()),
                changed.any(1).nonzero().flatten()[:1].tolist(),
                json.dumps(compare(ref, actual, pos, mask, subsets=subsets)),
                flush=True,
            )
    finally:
        prompt.close()


def run(mesh, args):
    assert paired_visits(args.variant) == 48 and paired_visits(args.late) == 0
    assert all("INK_LOW_REL" in v and "INK_MOE_OUTER" in v for v in [args.variant, args.late])
    ckpt = Checkpoint(CHECKPOINT)
    net = Backbone(mesh, ckpt, scaled=True, direct=True, paired=True)
    weights = [dict(w) for w in net.weights]
    routers(net, ckpt, 8)
    dense(net, ckpt, 8)
    for fixture in args.fixtures:
        trial(net, weights, fixture, args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", nargs="+", required=True, choices=VARIANTS)
    p.add_argument("--late", nargs="+", required=True, choices=VARIANTS)
    p.add_argument("--layers", type=Path, required=True)
    p.add_argument("--boundaries", type=int, nargs="+", choices=range(0, 48, 6), default=[0, 18, 24, 30, 36, 42])
    p.add_argument("--fixtures", nargs="+", choices=("short", "agent_first"), default=["agent_first", "short"])
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        worker_l1_size=worker_l1_bytes(args.variant),
        trace_region_size=128 << 20,
    )
    try:
        run(mesh, args)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
