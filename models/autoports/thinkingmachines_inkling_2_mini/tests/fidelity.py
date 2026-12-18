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
from ..tt.decoder.planes import split_qkv
from ..tt.decoder.variants import VARIANTS
from ..tt.moe.planes import configure
from ..tt.roofline import VISITS

PLANES = {
    "C": "INK_CORRECT_CTRL",
    "G": "INKLING_LOW_GATE",
    "Q": "INK_LOW_QKV",
    "O": "INKLING_LOW_WO",
    "X": "INK_MOE_LOW_X",
    "A": "INK_MOE_LOW_A",
}


def snapshot(plan, n):
    def shard(t):
        return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).clone()

    return (
        torch.stack([shard(t)[:n] for t in plan.residuals]),
        torch.stack([shard(t)[:n] for t in plan.outputs]),
        torch.stack([shard(t)[0, 256 : 256 + 16 * n].long().view(n, 16)[:, :8] for t in plan.stats]),
    )


def drift(samples, root, folder, tag):
    """Save per-token drift and the first mismatch of the selected expert set."""
    residual, output, ids = (torch.cat(parts, dim=1) for parts in zip(*samples))
    n = ids.shape[1]
    assert ids.shape == (48, n, 8) and ids.min() >= 0 and ids.max() < 128
    assert (ids.sort().values.diff(dim=-1) > 0).all()
    data = []

    def relative(x, y):
        return (x - y).norm(dim=1) / y.norm(dim=1).clamp_min(1.0e-12)

    for i, layer in enumerate(VISITS):
        g = torch.load(root / f"layer_{i:02d}.pt", map_location="cpu", mmap=True, weights_only=True)
        read = ids[i].sort().values
        truth = g["router_ids"][:n].sort().values
        replaced = (~(read[:, :, None] == truth[:, None, :]).any(-1)).sum(1)
        attn = residual[i] if layer % 6 == 0 else residual[i] - output[i - 1]
        post = output[i] - residual[i]
        data.append(
            torch.stack(
                [
                    relative(attn, g["attn_conv"][:n]),
                    relative(residual[i], g["residual"][:n]),
                    replaced,
                    relative(post, g["mlp_conv"][:n]),
                    relative(output[i], g["output"][:n]),
                ],
                dim=-1,
            )
        )
    path = folder / f"{Path.cwd().name[:10]}_{tag}_drift.pt"
    table = torch.stack(data)
    if not torch.isfinite(table).all():
        raise ValueError("Nonfinite intermediate error")
    torch.save(dict(errors=table, experts=ids), path)
    print(
        "visit_drift",
        tag,
        "rows",
        n,
        "replaced",
        int(table[:, :, 2].sum()),
        "changed_sets",
        int(table[:, :, 2].count_nonzero()),
        flush=True,
    )
    for r in (64, 67, 70, 76, 79, 80, 94):
        if r >= n:
            continue
        row = table[:, r]
        first = torch.where(row[:, 2] > 0)[0]
        print(
            "position_drift",
            tag,
            r,
            "first_change",
            int(first[0]) if len(first) else None,
            "sets",
            int(first.numel()),
            "worst_residual",
            int(row[:, 1].argmax()),
            "peak",
            round(float(row[:, 1].max()), 5),
            "last",
            round(float(row[-1, 4]), 5),
            flush=True,
        )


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
    net = Backbone(mesh, Checkpoint(CHECKPOINT), scaled=True, direct=True, paired="INK_LOW_REL" in opts.variant)
    configure(net, Checkpoint(CHECKPOINT), opts.route_planes)
    split_qkv(net, Checkpoint(CHECKPOINT), opts.qkv_planes)
    cache = [cache_pages(mesh, 17, variant=opts.variant, visit=v) for v in range(len(VISITS))]
    table = torch.randperm(17, generator=torch.Generator().manual_seed(972)).int()[None, :5].contiguous()
    base = None
    for tag in opts.planes:
        variant = (*opts.variant, *(PLANES[k] for k in tag if k != "S"))
        print("case", tag, variant, flush=True)
        t0 = perf_counter()
        p = Plan(net, cache, 16, 65536, chunk=True, variant=variant, profile=bool(opts.trace_prefix))
        logits = []
        samples = []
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
                if start < opts.trace_prefix:
                    samples.append(snapshot(p, min(len(part), opts.trace_prefix - start)))
        finally:
            p.close()
        del p
        print("time", tag, "compile", t1 - t0, "replay", perf_counter() - t1, flush=True)
        if samples:
            drift(samples, root, folder, tag)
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
    parser.add_argument("--qkv-planes", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--route-planes", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--variant", nargs="+", choices=VARIANTS, required=True)
    parser.add_argument(
        "--trace-prefix", type=int, default=0, help="Collect layer outputs and routes for this many early positions"
    )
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
