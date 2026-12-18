# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Hold attention arithmetic and schedules fixed while varying activation precision."""

import argparse
import logging
import os
from pathlib import Path
from time import perf_counter

import torch

import ttnn

from ..reference.metrics import compare
from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt.decoder.bench import point, warm
from ..tt.decoder.graph import Backbone, Plan, cache_pages
from ..tt.decoder.variants import VARIANTS
from ..tt.roofline import VISITS

PLANES = {
    "G": "INKLING_LOW_GATE",
    "Q": "INK_LOW_QKV",
    "O": "INKLING_LOW_WO",
    "X": "INK_MOE_LOW_X",
    "A": "INK_MOE_LOW_A",
}


def run(mesh, opts):
    folder = Path(os.environ["INKLING_LOCAL"]) / "scores"
    folder.mkdir(exist_ok=True)
    root = folder.parent.parent / "reference/artifacts/short"

    def load(k):
        return torch.load(root / (k + ".pt"), weights_only=True, map_location="cpu")

    ids = load("ids")
    target = load("logits")
    positions = load("positions")
    mask = load("mask")
    net = Backbone(mesh, Checkpoint(CHECKPOINT), scaled=True, direct=True)
    cache = [cache_pages(mesh, 17) for _ in VISITS]
    table = torch.randperm(17, generator=torch.Generator().manual_seed(972)).int()[None, :5].contiguous()
    base = None
    for tag in opts.planes:
        variant = (*opts.variant, *(PLANES[k] for k in tag if k != "S"))
        print("case", tag, variant, flush=True)
        t0 = perf_counter()
        p = Plan(net, cache, 16, 65536, chunk=True, variant=variant)
        logits = []
        try:
            p.update(ids[:16], torch.arange(16), table)
            p.eager()
            p.capture()
            t1 = perf_counter()
            for start in range(0, len(ids), 16):
                part = ids[start : start + 16]
                p.update(part, start + torch.arange(len(part)), table)
                p.execute()
                logits.append(net.tail.to_host(p.logits)[: len(part)].clone())
        finally:
            p.close()
        del p
        print("time", tag, "compile", t1 - t0, "replay", perf_counter() - t1, flush=True)
        actual = torch.cat(logits)
        if not torch.isfinite(actual).all():
            raise ValueError(tag)
        print("quality", tag, compare(target, actual, positions, mask), flush=True)
        if base is None:
            base = actual
        print("vs first", tag, compare(base, actual, positions, mask)["overall"], flush=True)
        torch.save(actual, folder / f"{Path.cwd().name[:10]}_{tag}_short.pt")
        if tag in opts.bench:
            print("benchmark", tag, flush=True)
            warm(net, cache, ids, variant)
            for batch in (1, 16):
                point(net, cache, ids, batch, [32768, 128], variant)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", nargs="+", choices=VARIANTS, required=True)
    parser.add_argument("--planes", nargs="+", default=["S", "QOXA", "QO", "XA", "X", "Q", "O", "QOX"])
    parser.add_argument("--bench", nargs="*", default=["S", "QOXA", "QO"])
    opts = parser.parse_args()
    if "INK_MOE_OUTER" not in opts.variant or set(PLANES.values()).intersection(opts.variant):
        parser.error("Base variant must be scaled without residual terms")
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=192 << 20
    )
    try:
        run(mesh, opts)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
