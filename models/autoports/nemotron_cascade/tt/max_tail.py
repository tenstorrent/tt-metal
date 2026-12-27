# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Replay a suffix of layers from a full-sequence FP32 checkpoint."""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch

import ttnn

from ..reference.compare import compare
from . import model, prompt_projection
from .collective import Collective
from .layer import run, upload
from .max_suffix import tiles


def inject(m, data):
    host = ttnn.from_torch(
        data.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(m.mesh)
    )
    ttnn.copy_host_to_device_tensor(host, m.embeddings[0])


class Observer:
    """Optional same-format capture for comparison with tt.max_suffix."""

    def __init__(self, m, x):
        self.m = m
        self.first = len(x) - 16384
        self.begin = 52 - len(m.layers)
        self.rows = torch.empty(len(m.layers), 16384, 2688, dtype=torch.float32)
        torch.save(x[-16384:].clone(), f"residual-{self.begin - 1}.pt")

    def states(self, name):
        ttnn.synchronize_device(self.m.mesh)
        for i, l in enumerate(self.m.layers, start=self.begin):
            if l["mode"] == "MAMBA":
                pairs = [
                    tiles(t, size)[:, 1].clone()
                    for t, size in zip(l["aux"][-2:], (48 * 96, 32 * 4 * 1024), strict=True)
                ]
                torch.save(pairs, f"{name}-{i}.pt")

    def record(self, start, n):
        if start == self.first:
            self.states("state")
        part = slice(start - self.first, start - self.first + n)

        def observe(i, tensor):
            self.rows[i, part].copy_(ttnn.to_torch(ttnn.get_device_tensors(tensor)[0]).view(-1, 2688)[:n])

        return observe

    def save(self):
        self.states("end")
        for i, tensor in enumerate(self.rows, start=self.begin):
            assert torch.isfinite(tensor).all()
            torch.save(tensor.clone(), f"residual-{i}.pt")


def read_decode(m, observe=None):
    x = m.embeddings[0]
    for i, layer in enumerate(m.layers):
        y = m.buffers[i % 2]
        run(m.mesh, 1, x=x, output=y, metadata=m.meta, pages=m.table, collective=m.rings[1], site=i % 2, **layer)
        x = y
        if observe is not None:
            observe(i, x)
    run(m.mesh, 1, "LM_HEAD", 1024, x, m.norm, m.head, None, m.logits, logit_center=m.logit_center)


def without_embedding(fn):
    def project(*args, **kwargs):
        # At an attention boundary the first layer normally reads token IDs.
        # Its source is already the FP32 residual, just as on later layers.
        kwargs.pop("ids", None)
        kwargs.pop("embeddings", None)
        return fn(*args, **kwargs)

    return project


def tail(m, x, capture, after):
    m.layers = m.layers[after + 1 :]
    if after == 42:
        assert [l["mode"] for l in m.layers] == ["MOE", "MAMBA"] * 4 + ["MOE"]
    assert len(m.layers) == 51 - after
    observer = Observer(m, x) if capture else None
    pages = torch.arange(1, len(x) // 128 + 1, dtype=torch.int32).view(1, -1)
    m.allocate_cache(pages.numel() + 1, 128)
    m.handoff = 0
    m.rings[1] = Collective(m.mesh, 1, m.ring_pool)
    inputs = {n: upload(m.mesh, torch.zeros((n, 2688)), dtype=ttnn.float32) for n in (32, 128, 512, 1024)}
    m.embeddings = [inputs[1024], *inputs.values()]
    prompt = m.prompt
    groups = {v.length: v for v in (prompt.bulk, *prompt.intermediate, prompt.wide)}
    used = 0
    for n, end, project in ((1024, 1047552, False), (512, 1048064, False), (128, 1048192, True)):
        m.embeddings[0] = inputs[n]
        group = groups[n]
        trace = group.trace(project)
        m._table(pages)
        tokens = torch.zeros(n, dtype=torch.int32)
        while used < end:
            inject(m, x[used : used + n])
            group.inputs(tokens, used, 0)
            if observer and used >= observer.first:
                group.forward(project, observe=observer.record(used, n))
            else:
                ttnn.execute_trace(m.mesh, trace, cq_id=0, blocking=False)
            used += n
            if not used % 65536:
                ttnn.synchronize_device(m.mesh)
                print("Injected through", used, flush=True)
        assert used == end
    rows = [m.read(1, first=31)]
    m.embeddings[0] = inputs[32]
    zeros = torch.zeros((1,), dtype=torch.int32)
    m._inputs(zeros, torch.full_like(zeros, -1), [0])
    read_decode(m)
    ttnn.synchronize_device(m.mesh)
    trace = ttnn.begin_trace_capture(m.mesh, cq_id=0)
    try:
        read_decode(m)
    finally:
        ttnn.end_trace_capture(m.mesh, trace, cq_id=0)
    m.traces[(1, True)] = trace
    batch = torch.zeros(32, 2688)
    for i in range(used, len(x)):
        batch[0] = x[i]
        inject(m, batch)
        m._inputs(zeros, torch.tensor([i], dtype=torch.int32), [0])
        if observer:
            read_decode(m, observer.record(i, 1))
        else:
            ttnn.execute_trace(m.mesh, trace, cq_id=0, blocking=False)
        rows.append(m.read(1))
        if not (i + 1) % 64:
            print("Decoded through", i + 1, flush=True)
    if observer:
        observer.save()
    return torch.cat(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--after", type=int, choices=(0, 1, 2, 3, 4, 5, 11, 12, 18, 42), default=42)
    p.add_argument("--early", type=Path, help="Directory containing full<N>.pt from reference.max_layers")
    p.add_argument("--capture", action="store_true", help="Collect the final 16384 layer outputs and Mamba states")
    p.add_argument("--expert-precision", choices=("tail", "bf16", "up", "down", "both"), default="tail")
    args = p.parse_args()
    os.environ["CASCADE_EXPERT_PRECISION"] = args.expert_precision
    torch.set_num_threads(3)
    s = torch.load(args.directory / "resume.pt", weights_only=True, mmap=True)
    g = torch.load(args.directory / "max.pt", weights_only=True, mmap=True)
    assert s["resume"] == 43 and torch.equal(s["tokens"], g["tokens"])
    assert s["x"].shape == (1048576, 2688) and s["x"].dtype == torch.float32
    assert torch.equal(g["positions"], torch.arange(1048191, 1048576))
    assert Path(s["snapshot"]).resolve() == model.Weights().path.resolve()
    x = s["x"]
    if args.after < 42:
        if args.early is None:
            p.error("Need the corresponding FP32 checkpoint via --early")
        x = torch.load(args.early / f"full{args.after}.pt", weights_only=True, mmap=True)
        assert x.shape == s["x"].shape and x.dtype == torch.float32
        ref = torch.load(args.early / f"{args.after}.pt", weights_only=True, mmap=True)
        assert torch.equal(x[-len(ref) :], ref)
    load = model.load_layer

    def load_tail(mesh, weights, index, kind, capacity):
        return load(mesh, weights, index, kind, capacity) if index > args.after else dict(mode="OMITTED")

    print("Injected after layer", args.after, "with expert precision", args.expert_precision, flush=True)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=192000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        with patch.object(model, "load_layer", load_tail):
            m = model.Model(mesh, 16, 1048576)
        try:
            with (
                patch.object(prompt_projection, "project", without_embedding(prompt_projection.project)),
                patch.object(prompt_projection, "post", without_embedding(prompt_projection.post)),
            ):
                logits = tail(m, x, args.capture, args.after)
            torch.save(logits, "tail.pt")
            print(json.dumps(compare(logits, g, aggregate=True)), flush=True)
        finally:
            m.close()
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
