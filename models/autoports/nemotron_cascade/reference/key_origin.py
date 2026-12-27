# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Trace residual amplification upstream of implicated attention source positions.

Run this on two complete prompt histories. Probe positions are selected by
reference.trajectory_attention using changes in attention scores alone.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors import safe_open

from .trajectory_layers import load


def relative(e, y):
    return e.norm(dim=1) / y.norm(dim=1).clamp_min(1e-12)


def metrics(e, y, rows):
    r = relative(e, y)
    assert r.isfinite().all()
    return dict(
        rms=float(e.norm() / y.norm()),
        p95=float(r.quantile(0.95)),
        p999=float(r.quantile(0.999)),
        worst=float(r.max()),
        positions=r[rows].tolist(),
        larger=[int((r > value).sum()) for value in r[rows]],
    )


def route(index, weights, paths, x, y, error, rows):
    def get(suffix):
        key = f"backbone.layers.{index}." + suffix
        with safe_open(weights / paths[key], framework="pt") as f:
            return f.get_tensor(key).float()

    g = get("norm.weight")
    w = get("mixer.gate.weight").T
    bias = get("mixer.gate.e_score_correction_bias")

    def score(z):
        out = []
        for chunk in z.split(1024):
            normalized = chunk * torch.rsqrt(chunk.square().mean(-1, keepdim=True) + 1e-5) * g
            out.append((normalized @ w).sigmoid() + bias)
        return torch.cat(out)

    teacher = score(x)
    replay = score(y)
    true, candidates = teacher.topk(7)
    proposed = replay.topk(6).indices.sort(1).values
    chosen = candidates[:, :6].sort(1).values
    changed = (proposed != chosen).any(1)
    energy = error.square().sum(1)
    # The signed margin on identical pairs of expert IDs measures
    # sensitivity to earlier-layer error, even on rows whose set is stable.
    pair = candidates[:, 5:]
    signed = replay.gather(1, pair)
    return dict(
        changed=int(changed.sum()),
        affected_energy=float(energy[changed].sum() / energy.sum().clamp_min(1e-25)),
        changed_probes=changed[rows].tolist(),
        teacher_margin=(true[:, 5] - true[:, 6])[rows].tolist(),
        inherited_margin=(signed[:, 0] - signed[:, 1])[rows].tolist(),
        teacher_ids=chosen[rows].tolist(),
        inherited_ids=proposed[rows].tolist(),
    )


@torch.inference_mode()
def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("weights", type=Path)
    a.add_argument("teacher", type=Path)
    a.add_argument("observed", type=Path)
    a.add_argument("positions", type=int, nargs="+")
    a.add_argument("--stop", type=int, default=12)
    a.add_argument("--threads", type=int, default=2)
    args = a.parse_args()
    start = time.monotonic()
    torch.set_num_threads(args.threads)
    paths = json.loads((args.weights / "model.safetensors.index.json").read_text())["weight_map"]
    base = load(args.teacher / "-1.pt")
    assert len(base) == len(load(args.observed / "residual-0.pt"))
    rows = torch.tensor(args.positions)
    assert rows.min() >= 0 and rows.max() < len(base)
    assert 1 <= args.stop <= 52
    device = base
    print(json.dumps(dict(rows=len(base), positions=rows.tolist())), flush=True)
    for i in range(args.stop):
        new = load(args.teacher / f"{i}.pt")
        tt = load(args.observed / f"residual-{i}.pt")
        assert base.shape == device.shape == new.shape == tt.shape and new.dtype == tt.dtype == torch.float32
        branch = new - base
        err = (tt - device) - branch
        record = dict(layer=i, residual=metrics(tt - new, new, rows), branch=metrics(err, branch, rows))
        if f"backbone.layers.{i}.mixer.gate.weight" in paths:
            record["gate"] = route(i, args.weights, paths, base, device, err, rows)
        print(json.dumps(dict(**record, elapsed=time.monotonic() - start)), flush=True)
        base, device = new, tt


if __name__ == "__main__":
    main()
