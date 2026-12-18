# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Replay two independent page tables and find the first mismatching activation."""

import argparse
import logging
import os
from pathlib import Path

import torch

import ttnn

from ..reference.metrics import compare
from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt.decoder.graph import Backbone, Plan, cache_pages
from ..tt.roofline import VISITS


def run(mesh, opts):
    root = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/short"

    def load(name):
        return torch.load(root / (name + ".pt"), map_location="cpu", weights_only=True)

    ids = load("ids")
    net = Backbone(mesh, Checkpoint(CHECKPOINT), scaled="INK_MOE_OUTER" in opts.variant, direct=opts.direct_load)
    n = (len(ids) + 127) // 128
    cache = [cache_pages(mesh, max(17, 2 * n)) for _ in VISITS]
    one = Plan(net, cache, 1, 65536, variant=opts.variant)
    chunk = Plan(net, cache, 16, 65536, chunk=True, variant=opts.variant)
    tables = torch.randperm(2 * n, generator=torch.Generator().manual_seed(218)).reshape(2, n).int()
    a, b = [], []
    first = None
    try:
        for p in (one, chunk):
            p.update(ids[:1], torch.tensor([0]), tables[0:1])
            p.eager()
        for p in (one, chunk):
            p.capture()
        for start in range(0, len(ids), 16):
            stop = min(start + 16, len(ids))
            chunk.update(ids[start:stop], torch.arange(start, stop), tables[1:])
            chunk.execute()
            multi = net.tail.to_host(chunk.logits)[: stop - start]
            b.append(multi)
            for i in range(start, stop):
                one.update(ids[i : i + 1], torch.tensor([i]), tables[:1])
                one.execute()
                single = net.tail.to_host(one.logits)
                a.append(single)
                if first is None and not torch.equal(single[0], multi[i - start]):
                    first = i
                    print("first difference", i, "logit delta", float((single[0] - multi[i - start]).abs().max()))
                    for v in range(48):
                        for name in ("residuals", "outputs"):

                            def get(plan, row):
                                y = ttnn.get_device_tensors(getattr(plan, name)[v])[0]
                                return ttnn.to_torch(y)[row]

                            x = get(one, 0)
                            y = get(chunk, i - start)
                            if not torch.equal(x, y):
                                print(
                                    "mismatch",
                                    i,
                                    v,
                                    name,
                                    int((x != y).sum()),
                                    float((x - y).norm() / x.norm()),
                                    float((x - y).abs().max()),
                                )
            if start % 128 == 0:
                print("position", start, "first", first)
        a, b = torch.cat(a), torch.cat(b)
        ref = load("logits")
        for name, t in (("single", a), ("chunk", b)):
            print(name, compare(ref, t, load("positions"), load("mask")))
        print("different positions", int((a != b).any(dim=1).sum()), "maximum", float((a - b).abs().max()))
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    finally:
        one.close()
        chunk.close()
    if opts.bench:
        from ..tt.decoder.bench import point, warm

        del one, chunk
        warm(net, cache, ids, opts.variant)
        for batch in (1, 16):
            point(net, cache, ids, batch, opts.contexts, opts.variant)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", nargs="+", default=())
    parser.add_argument("--direct-load", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--contexts", nargs="+", type=int, default=[32768, 4096, 128, 1048448])
    opts = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=128 << 20
    )
    try:
        run(mesh, opts)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
