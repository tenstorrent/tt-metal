# SPDX-License-Identifier: Apache-2.0
"""Compare every real prompt residual with fixed tokens and a shared allocation."""

import argparse
from pathlib import Path

import torch

import ttnn

from ..reference.fp32 import Checkpoint, snapshot_path
from .dispatch import DEFAULT_RING_KIB, worker_l1_size
from .model import Model
from .prefill import Prefill


def collect(model, prompt, programs, data, n, rank):
    windows = []
    for start in range(0, len(data), n):
        tokens = data[start : start + n]
        prompt.inputs(tokens, start, 0)
        if start == 0:
            print(f"collect {n} mode {prompt.gdp_mode}", flush=True)
        layers = []
        for i, program in enumerate(programs):
            program()
            x = ttnn.get_device_tensors(prompt.residuals[i % 3])[rank]
            y = ttnn.to_torch(x).view(-1, 3, 3072)
            layers.append(y[: len(tokens)].clone())
        windows.append(torch.stack(layers))
    return torch.cat(windows, dim=1)


def compare(model, before, after, names):
    unequal = (before != after).view(len(before), len(after[0]), -1).sum(-1)
    count = int(unequal.sum())
    bad = unequal.bool().any(-1).nonzero().flatten()
    print(f"{names} mismatch {count} elements over {len(bad)} layers", flush=True)
    if not count:
        return True
    for i in bad[:4].tolist() + bad[4::10].tolist():
        rows = unequal[i].nonzero().flatten()
        delta = (before[i] - after[i]).float()
        rel = (delta.norm() / before[i].float().norm()).item()
        kind = model.pattern[i - 1] if i else "embedding"
        print(
            f"layer {i-1} {kind} affected {len(rows)} rows first {rows[:6].tolist()} rel {rel:.8g} max {float(delta.abs().max())}",
            flush=True,
        )
        if i == int(bad[0]):
            subset = rows[:4]
            torch.save({"rows": subset, "before": before[i, subset], "after": after[i, subset]}, f"first_{names}.pt")
    return False


def run(mesh, args):
    data = torch.load(args.folder / "tokens.pt", weights_only=True)["input_ids"][: args.rows]
    assert len(data) == args.rows
    cases = [tuple(int(t) for t in c.split("/")) for c in args.cases]
    m = Model(mesh, Checkpoint(snapshot_path()), 16, 33792, cache_dir=args.cache)
    cache = m.allocate_kv_cache(1057, 32)
    sizes = sorted({n for n, mode in cases})
    prompt = Prefill(m, cache, sizes=sizes)
    table = 1 + torch.randperm(1056, generator=torch.Generator().manual_seed(173), dtype=torch.int32)
    prompt.rt.put(prompt.table, table[None])
    previous = None
    passed = True
    for n, mode in cases:
        prompt.gdp_mode = mode
        programs = prompt.bind(m, cache, n).programs
        current = collect(m, prompt, programs, data, n, args.rank)
        if previous is not None:
            passed &= compare(m, previous, current, f"{prior_n}_{prior_mode}_vs_{n}_{mode}")
        previous, prior_n, prior_mode = current, n, mode
    assert passed, "Prompt segmentation or kernel schedule changed layer residuals"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--rows", type=int, default=512)
    p.add_argument("--rank", type=int, choices=range(4), default=0)
    p.add_argument("--cases", nargs="+", default=["128/27", "128/2043", "512/2043", "512/16379"])
    args = p.parse_args()
    torch.set_num_threads(6)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 4),
        trace_region_size=64000000,
        l1_small_size=24576,
        worker_l1_size=worker_l1_size(DEFAULT_RING_KIB),
    )
    try:
        run(mesh, args)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
