# SPDX-License-Identifier: Apache-2.0
"""Diagnostic replay of the exact single-user sweep prompts, separate from timed HTTP serving."""

import argparse
import json
from pathlib import Path

import torch

import ttnn

from ..tt.cache_size import CacheSize
from ..tt.dispatch import ring_option, worker_l1_size
from .accuracy import admit, initialize, load
from .grading import unique_experts
from .sweep import make_prompt
from .trajectory import digest


def selected_ids(selected, count):
    # The router stores ten int32 IDs followed by scores in a BF16 scratch
    # allocation. Ignore unfilled rows and padding. Compare all TP replicas.
    replicas = [ttnn.to_torch(t)[:count].view(torch.int32)[:, :10].clone() for t in ttnn.get_device_tensors(selected)]
    assert len(replicas) == 4 and all(torch.equal(t, replicas[0]) for t in replicas)
    return replicas[0]


def capture(model, tokens, table, chunk):
    g = model.generator
    rt = g.runtime
    p = g.model.prompt
    rt.put(p.table, g._table(table, 1, 1))
    answer = []
    for start in range(0, len(tokens), chunk):
        group = tokens[start : start + chunk]
        for offset in range(0, len(group), p.sizes[-1]):
            piece = group[offset : offset + p.sizes[-1]]
            size = next(n for n in p.sizes if n >= len(piece))
            selected = p.exchange.scratch("moe/selected", size, 64)
            p.inputs(piece, start + offset, 0)
            columns = []
            for kind, op in zip("I" + g.model.pattern, p.bindings[size].programs, strict=True):
                op()
                if kind == "E":
                    # The next routed layer would overwrite this workspace.
                    rt.sync()
                    columns.append(selected_ids(selected, len(piece)))
            answer.append(torch.stack(columns, 1))
    p.head()
    host, _ = rt.read(p.logits, tokens=False, asynchronous=False)
    actual = rt.to_host(host, tokens=False, count=1).flatten()
    for start in range(0, len(tokens), chunk):
        end = min(len(tokens), start + chunk)
        reference = admit(model, tokens, table, start, end, end == len(tokens))
    model.release_request(0)
    assert torch.isfinite(actual).all() and torch.equal(reference, actual), (
        len(tokens),
        (reference - actual).abs().max().item(),
    )
    return torch.cat(answer)


def run(model, args, ids):
    g = model.generator
    table = (1 + torch.randperm(g.pages - 1, generator=torch.Generator().manual_seed(173), dtype=torch.int32))[None]
    for length in args.lengths:
        routes = []
        for repeat in range(1, args.repeats + 1):
            prompt = make_prompt(ids, length, repeat)
            tensor = capture(model, torch.tensor(prompt, dtype=torch.int32), table, args.chunk)
            record = dict(
                length=length,
                repeat=repeat,
                prompt_sha256=digest(prompt),
                expert_union=unique_experts(tensor, length),
                exact_trace_logits=True,
            )
            routes.append(tensor)
            print("routes", json.dumps(record), flush=True)
            with Path("routes.jsonl").open("a") as f:
                print(json.dumps(record), file=f)
        torch.save(torch.stack(routes), f"routes_{length}.pt")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("goldens", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--capacity", type=int, default=16)
    p.add_argument("--lengths", type=int, nargs="+", default=[128, 2048])
    p.add_argument("--context", type=int)
    p.add_argument("--kv-tokens", type=int)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--trace-bytes", type=int, default=128000000)
    p.add_argument("--repeats", type=int, default=3)
    ring_option(p)
    args = p.parse_args()
    args.context = args.context or max(4096, max(args.lengths) + 128)
    if not 1 <= args.capacity <= 16 or not 0 < args.repeats or args.chunk < 32 or args.chunk % 32:
        p.error("Use positive repeats, 1–16 lanes and a whole-page chunk")
    if any(n <= 0 or n % 32 for n in args.lengths) or not max(args.lengths) <= args.context <= 1048576:
        p.error("Use whole-page prompts within the supported context")
    pool = CacheSize(args.kv_tokens or args.context, args.capacity).slots // 32 - 1
    if pool * 32 < args.context:
        p.error("Insufficient KV capacity")
    torch.set_num_threads(5)
    ids = load(args.goldens, "tokens")["input_ids"].tolist()
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 4),
        trace_region_size=args.trace_bytes,
        l1_small_size=24576,
        worker_l1_size=worker_l1_size(args.ring_kib),
    )
    try:
        model = initialize(mesh, args.capacity, args.context, args.cache, pool=pool)
        try:
            run(model, args, ids)
        finally:
            model.release_persistent_capture()
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
