# SPDX-License-Identifier: Apache-2.0
"""Bitwise comparison of sharded decode endpoints with contiguous decode."""

import argparse

import torch

import ttnn

from ...reference.fp32 import Checkpoint, snapshot_path
from ..batch.wide import Boundary
from ..dense import HIDDEN, flat
from ..probe import traced_us
from ..runtime import Runtime
from . import Embedding, Head
from .check import flat_ranks


def check(mesh, emb, head, weights, b, scratch, n):
    print("sharded endpoint check", n, flush=True)
    rt = Runtime(mesh, sampler=False)
    tokens = rt.zeros(1, 32, unsigned=True)
    res = b.residuals[0]
    lookup = emb.bind(tokens, res, n, boundary=b)
    project, logits = head.bind(res, n, boundary=b, scratch=scratch)
    contiguous = flat(mesh, 9 * n)
    baseline = emb.bind(tokens, contiguous, n)
    direct, expected = head.bind(contiguous, n, scratch=scratch)

    def compare(ids):
        values = weights[ids].unsqueeze(1).expand(n, 3, HIDDEN).flatten()
        for v in flat_ranks(res, values.numel()):
            torch.testing.assert_close(v, values, rtol=0, atol=0)
        for t, ref in zip(ttnn.get_device_tensors(logits), ttnn.get_device_tensors(expected), strict=True):
            assert torch.equal(ttnn.to_torch(t), ttnn.to_torch(ref))

    for step in (0, 1):
        ids = (torch.arange(n) * (16384 + step * 71) + step * 16383) % 262144
        page = torch.zeros(1, 32, dtype=torch.int32)
        page[0, :n] = ids
        rt.put(tokens, page)
        baseline()
        direct()
        if step:
            us = traced_us(mesh, lookup, group=4)
            head_us = traced_us(mesh, project, group=4)
        else:
            lookup()
            project()
        compare(ids)
    print(f"B{n} sharded endpoints exact, embedding {us:.3f} us, head {head_us:.3f} us", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batches", type=int, nargs="+", default=[2, 4, 8, 16])
    args = p.parse_args()
    torch.set_num_threads(4)
    ckpt = Checkpoint(snapshot_path())
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        emb = Embedding(mesh, ckpt)
        head = Head(mesh, ckpt)
        b = Boundary(mesh)
        scratch = flat(mesh, 80)
        for n in args.batches:
            check(mesh, emb, head, ckpt.raw("tok_embeddings.weight"), b, scratch, n)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
