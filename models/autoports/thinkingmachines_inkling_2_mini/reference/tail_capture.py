# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Capture per-visit continuation goldens and the FP32 keys/values visible to these queries."""

import argparse
import json
import resource
import time
from pathlib import Path

import torch

from .model import Reference
from .weights import Checkpoint


def collect(snapshot, corpus, destination):
    info = json.loads((corpus / "manifest.json").read_text())
    torch.set_num_threads(info["threads"])
    if snapshot.name != info["snapshot"]:
        raise ValueError("Wrong checkpoint revision")

    def load(name):
        return torch.load(corpus / (name + ".pt"), weights_only=True, map_location="cpu", mmap=True)

    ids, positions = load("ids"), load("positions")
    start = int(positions[0]) + 1
    assert start > 0 and torch.equal(positions, torch.arange(start - 1, len(ids)))
    destination.mkdir(parents=True, exist_ok=False)
    net = Reference(Checkpoint(snapshot))
    t = time.monotonic()

    def layer(visit, index, p, values):
        # Copy slices so torch.save does not retain the full prompt's storage.
        row = dict(visit=visit, layer=index, pass_index=p, start=start)
        for k, x in values.items():
            if x is not None and len(x) == len(ids):
                row[k] = x[start:].clone()
        first = max(0, start - net.cfg.sliding_window_size + 1) if index in net.cfg.local_layer_ids else 0
        row.update(
            history_start=first, history_k=values["k"][first:start].clone(), history_v=values["v"][first:start].clone()
        )
        torch.save(row, destination / f"layer_{visit:02d}.pt")
        print(
            "visit",
            visit,
            "saved",
            time.monotonic() - t,
            "peak GiB",
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
            flush=True,
        )

    h, logits = net.forward(ids, positions, save_layer=layer)
    torch.testing.assert_close(h, load("hidden"), rtol=0, atol=0)
    torch.testing.assert_close(logits, load("logits"), rtol=0, atol=0)
    print("Continuation and logits reproduced exactly", time.monotonic() - t, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("snapshot", "corpus", "destination"):
        ap.add_argument(name, type=Path)
    opts = ap.parse_args()
    collect(opts.snapshot, opts.corpus, opts.destination)
