# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced embedding and output projection isolation on all four chips."""

import argparse
import faulthandler
import logging
import os
from pathlib import Path

import torch

import ttnn

from ...reference.metrics import compare
from ...serving.launch import CHECKPOINT
from ..platform_probe import traced_us
from . import LOCAL, Tail


def probe(mesh, tail, root, rows, repeats):
    def load(name):
        return torch.load(root / f"{name}.pt", weights_only=True)

    def replicated(name, tensor, expected):
        got = ttnn.to_torch(tensor, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).reshape(4, rows, 2304)
        target = expected[:rows].unsqueeze(0).expand_as(got)
        print(f"{rows=} {name} max_abs={(got-target).abs().max().item():.7g}", flush=True)
        torch.testing.assert_close(got, target, rtol=1e-5, atol=1e-4)
        assert torch.equal(got, got[0].expand_as(got))

    ids = tail.replicate(load("ids").reshape(1, 32).int(), ttnn.int32)
    last = load("layer_47")
    states = [tail.replicate(x[:rows]) for x in (*last["blocks"].unbind(1), last["output"])]
    hidden = tail.allocate(rows)
    embedded = tail.allocate(rows)
    logits = tail.allocate(rows, LOCAL)
    x = load("layer_00")["input"]
    y = load("hidden")
    ref = load("logits")[:rows]

    def embed():
        return tail.embed(ids, rows, out=embedded)

    def project():
        return tail.project(states, rows, out=logits, hidden=hidden)

    def verify():
        replicated("hidden", hidden, y)
        out = tail.to_host(logits)
        scores = compare(ref, out, torch.arange(rows), torch.ones(rows, dtype=torch.bool))["overall"]
        print(f"{rows=} logits max_abs={(out-ref).abs().max().item():.7g} {scores}", flush=True)
        assert scores["kl_p95"] < 0.01 and scores["top1"] >= 0.97
        return out

    print(f"Running embedding {rows=}", flush=True)
    embed()
    replicated("embed", embedded, x)
    print(f"Running projection {rows=}", flush=True)
    project()
    eager = verify()
    fast = tail.to_host(tail.project(states, rows, out=logits))
    assert torch.equal(eager, fast)
    embed_us = traced_us(mesh, embed, repeats=repeats)
    project_us = traced_us(mesh, project, repeats=repeats)
    replicated("embed", embedded, x)
    assert torch.equal(verify(), eager)
    print(f"{rows=} {embed_us=:.3f} {project_us=:.3f} {230473728/project_us/1e3:.2f} GB/s", flush=True)
    return eager


def wide(mesh, tail, root, repeats, golden):
    def load(name):
        return torch.load(root / f"{name}.pt", weights_only=True)

    ids = load("ids").int().reshape(1, 32)
    x = load("layer_00")["input"]
    for rows in (131, 2048):
        tokens = tail.replicate(ids.repeat(1, (rows + 31) // 32), ttnn.int32)
        out = tail.allocate(rows)
        elapsed = traced_us(mesh, lambda: tail.embed(tokens, rows, out=out), repeats=repeats)
        got = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).reshape(4, rows, 2304)
        target = x[torch.arange(rows) % 32].unsqueeze(0).expand_as(got)
        torch.testing.assert_close(got, target, rtol=1e-5, atol=1e-4)
        assert torch.equal(got, got[0].expand_as(got))
        print(f"wide embedding {rows=} {elapsed=:.3f} us max_abs={(target-got).abs().max().item():.7g}", flush=True)
    last = load("layer_47")
    states = [tail.replicate(x.repeat(5, 1)) for x in (*last["blocks"].unbind(1), last["output"])]
    for indices in ([0, 1, 2, 3], [159, 32, 73, 121], [121, 121, 2, 3], [159]):
        result = tail.to_host(tail.project(states, len(indices), last_indices=indices))
        assert torch.equal(result, golden[torch.tensor(indices) % 32])
    print("Selected final rows in wide projection matched narrow logits", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, nargs="+", default=[1, 16, 32])
    p.add_argument("--repeats", type=int, default=64)
    p.add_argument(
        "--artifact", type=Path, default=Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/micro_fp32"
    )
    args = p.parse_args()
    torch.set_num_threads(8)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=33554432)
    try:
        print("Loading embedding and output weights", flush=True)
        logging.basicConfig(level=logging.INFO)
        faulthandler.dump_traceback_later(20)
        tail = Tail(mesh, CHECKPOINT)
        faulthandler.cancel_dump_traceback_later()
        previous = None
        for rows in sorted(args.rows):
            current = probe(mesh, tail, args.artifact, rows, args.repeats)
            if previous is not None:
                assert torch.equal(previous, current[: len(previous)])
            previous = current
        if 32 in args.rows:
            wide(mesh, tail, args.artifact, args.repeats, previous)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
