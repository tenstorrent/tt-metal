# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""tt/sampler.py on the boards against tt/sampling_ref.py, token for token on every chip, and its time in a trace.

  tools/devjob.sh -n sampler -- python -m models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_sampler_device
"""
import sys
import time

import numpy as np
import torch

import ttnn

from ..tt import layout, placement
from ..tt import sampling_ref as ref
from ..tt.device import close_mesh, open_mesh
from ..tt.sampler import Sampler
from .test_sampler_core import logits

KINDS = ["normal", "sharp", "negative", "ties", "flat", "clustered", "wide"]
RECIPES = [(1.0, 64, 0.95), (0.0, 1, 1.0), (0.7, 20, 0.8), (1.5, 64, 1.0), (0.05, 64, 0.95), (1.0, 5, 0.01), (1.0, 1, 1.0)]


class Bench:
    def __init__(self, mesh, rows):
        self.mesh, self.rows = mesh, rows
        place = placement.place()
        streams = [place["streams"][s] for s in range(layout.STREAMS)]
        free = place["free"]
        self.tiles = [layout.head_cols(s) for s in range(layout.STREAMS)]
        self.first = [32 * layout.head_first_col(s) for s in range(layout.STREAMS)]
        self.sampler = Sampler(mesh, logits_cores=streams, tiles=self.tiles, first_id=self.first,
                               vocab_chip=layout.VOCAB_CHIP, vocab=layout.VOCAB, owners=free[1 : rows + 1], hub=free[0])  # fmt: skip
        self.order = self.sampler._shard_order(streams)
        self.words = 64 * 512
        self.logits = self.sampler._l1(streams, 4 * self.words)
        self.program = self.sampler.program(self.logits.buffer_address())

    def load(self, x):
        """x [rows, vocab] fp32 -> tiles of 16 rows, two faces each, on the cores of every chip."""
        full = np.full((16, 4 * layout.VOCAB_CHIP), 1e30, np.float32)  # padding ids and idle rows must never win
        full[: self.rows, : layout.VOCAB] = x
        host = np.zeros((4, 1, layout.STREAMS, self.words), np.float32)
        for c in range(4):
            for s, (n, f) in enumerate(zip(self.tiles, self.first)):
                a = c * layout.VOCAB_CHIP + f
                t = full[:, a : a + 32 * n].reshape(16, n, 2, 16).transpose(1, 2, 0, 3)
                host[c, 0, self.order[s], : n * 512] = t.reshape(-1)
        t = ttnn.from_torch(torch.from_numpy(host.view(np.int32)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))  # fmt: skip
        ttnn.copy_host_to_device_tensor(t, self.logits)

    def read(self):
        out = [ttnn.to_torch(t).reshape(-1)[: self.rows].tolist() for t in ttnn.get_device_tensors(self.sampler.tokens)]
        if any(o != out[0] for o in out):
            print("the chips disagree:", *out, sep="\n  ")
            self.dump()
            raise SystemExit(1)
        return out[0]

    def dump(self):
        """Where the candidates went astray: the hubs' packets, and the lists every owner got, at rest."""
        s, W = self.sampler, 128
        get = lambda t, n: [x.numpy().astype(np.uint32) for x in  # noqa: E731
                            (ttnn.to_torch(d).reshape(n, -1) for d in ttnn.get_device_tensors(t))]  # fmt: skip
        hub, own = get(s.hub_mem, 1), get(s.owner_mem, self.rows)
        run, order = int(hub[0][0, 0]), s._shard_order(s.owners)
        at = 128 + (run & 1) * 4 * self.rows * W
        packets = [h[0, at : at + 4 * self.rows * W].reshape(4, self.rows, W) for h in hub]
        start = (512 + len(s.cores) * 256 + 128 * 64 + 512) // 4
        lists = [np.stack([o[order[r], start : start + 4 * W].reshape(4, W) for r in range(self.rows)], 1) for o in own]
        print("run", [int(h[0, 0]) for h in hub], "counters", [h[0, 16:32:4].tolist() for h in hub])
        for c in range(4):
            print(f"  chip {c}: packets unlike their sender's (sender, row):",
                  [(p, r) for p in range(4) for r in range(self.rows) if (packets[c][p, r] != packets[p][p, r]).any()],
                  "lists unlike the packets (sender, row):",
                  [(p, r) for p in range(4) for r in range(self.rows) if (packets[c][p, r] != lists[c][p, r]).any()])  # fmt: skip


def check(b, rng, cases):
    bad = 0
    for i in range(cases):
        x = np.stack([logits(KINDS[(i + r) % len(KINDS)], rng) for r in range(b.rows)])
        par = [ref.RowParams.make(*RECIPES[(i // 2 + r) % len(RECIPES)], int(rng.integers(0, 2**63))) for r in range(b.rows)]
        pos = rng.integers(0, 2**20, b.rows)
        if b.rows > 1:
            pos[rng.integers(0, b.rows)] = -1
        b.load(x)
        b.sampler.set_params(par)
        b.sampler.set_positions(pos)
        for step in range(3):  # the positions advance on the device
            b.sampler.run(b.program)
            want = [ref.sample(x[r], par[r], int(pos[r]) + step + 1) if pos[r] >= 0 else 0 for r in range(b.rows)]
            print("want", want) if i == 0 else None
            got = b.read()
            bad += sum(g != w for g, w in zip(got, want))
            if got != want:
                print("DIFF", i, step, [(r, g, w, KINDS[(i + r) % 7]) for r, (g, w) in enumerate(zip(got, want)) if g != w])
    print(f"SAMPLER rows={b.rows} cases={cases} x 3 steps: {bad} wrong tokens", flush=True)
    return bad


def speed(b, rng):
    for kind in ("normal", "sharp", "negative"):
        for recipe in ((1.0, 64, 0.95), (0.0, 1, 1.0)):
            b.load(np.stack([logits(kind, rng) for _ in range(b.rows)]))
            b.sampler.set_params([ref.RowParams.make(*recipe, r) for r in range(b.rows)])
            b.sampler.set_positions(range(b.rows))
            b.sampler.run(b.program)
            tid = ttnn.begin_trace_capture(b.mesh, cq_id=0)
            for _ in range(10):
                b.sampler.run(b.program)
            ttnn.end_trace_capture(b.mesh, tid, cq_id=0)
            ttnn.execute_trace(b.mesh, tid, cq_id=0, blocking=True)
            t0 = time.perf_counter()
            for _ in range(20):
                ttnn.execute_trace(b.mesh, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(b.mesh)
            us = (time.perf_counter() - t0) / 200 * 1e6
            ttnn.release_trace(b.mesh, tid)
            hub = [ttnn.to_torch(t).reshape(-1)[72:76] / 1350 for t in ttnn.get_device_tensors(b.sampler.hub_mem)]
            parts = " / ".join(f"{max(h[i].item() for h in hub):.1f}" for i in range(4))
            own = np.stack([ttnn.to_torch(t).reshape(b.rows, -1)[:, 72:76].numpy() for t in ttnn.get_device_tensors(b.sampler.owner_mem)])
            own = " / ".join(f"{x / 1350:.1f}" for x in own.reshape(-1, 4).max(0))
            print(f"SPEED rows={b.rows:2d} {kind:8s} t,k,p={recipe}: {us:6.1f} us per step in a trace; hub: rows in / "
                  f"exchanged / tokens in / closed {parts} us; slowest owner: tiles / values / sorted {own.rsplit(' / ', 1)[0]}, draw {own.rsplit(' / ', 1)[1]} us", flush=True)  # fmt: skip


if __name__ == "__main__":
    mesh, bad = open_mesh(), 0
    try:
        for rows in (16, 1):
            b, rng = Bench(mesh, rows), np.random.default_rng(rows)
            bad += check(b, rng, 14 if rows == 16 else 28)
            speed(b, rng)
            del b
    finally:
        close_mesh(mesh)
    sys.exit(bad != 0)
