# SPDX-License-Identifier: Apache-2.0
"""Validate query and key indexer LayerNorms on the decode parameter layout."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

import ttnn

from ....reference.fp32 import Checkpoint, snapshot_path
from ...attention import upload
from ...probe import traced_us
from ..check import compare, projections
from .stage import DSA, allocate, norm_strip


def check(mesh, w, gold, n, workers):
    stage = DSA(mesh, w)
    stage.allocate(n)
    x = gold["attention_input"][:n].bfloat16().float()
    assert len(x) == n
    residual = upload(mesh, x)
    control = None
    for count in workers:
        stage.norm_cores = norm_strip(count)
        kernels, cbs, sems, tensors = stage.qnorm(residual, n, None)
        program = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
        us = traced_us(mesh, lambda p=program, t=tensors: ttnn.generic_op([residual, *t], p), group=4)
        print("qnorm", n, "workers", count, "us", us, "us/token", us / n, flush=True)
        for rank in ttnn.get_device_tensors(stage.normalized_x):
            y = ttnn.to_torch(rank)
            if control is None:
                control = y.clone()
            assert torch.equal(y, control)

    def ln(t, key):
        return F.layer_norm(t, (t.shape[-1],), w(f"indexer.{key}.weight"), w(f"indexer.{key}.bias"), 1e-6)

    expected = ln(x, "q_input_norm")
    passed = True
    for rank in ttnn.get_device_tensors(stage.normalized_x):
        passed &= compare("Q LayerNorm", ttnn.to_torch(rank), expected)
    q, kv, iq, _, mix = projections(x, w)
    raw = F.linear(x, w("indexer.wk.weight")).bfloat16().float()
    keys = ln(raw, "k_norm")
    packed = torch.cat([q[:, :4].flatten(1), kv, F.pad(iq.flatten(1), (0, 64)), raw, F.pad(mix, (0, 60))], 1)
    projected = upload(mesh, packed)
    mixed = allocate(mesh, n, 1024)
    slot_count = -(-n // 32) * 32
    key_cache = allocate(mesh, slot_count, 128)
    stage.cache = (
        upload(mesh, torch.zeros((1, 16), dtype=torch.int32)),
        upload(mesh, torch.arange(-(-slot_count // 512) * 16, dtype=torch.int32)[None]),
        allocate(mesh, slot_count, 512),
        key_cache,
        32,
    )
    op = stage.bind(projected, mixed, n)
    op()
    outputs = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(mixed)]
    for rank in ttnn.get_device_tensors(key_cache):
        passed &= compare("K LayerNorm", ttnn.to_torch(rank)[:n], keys)
    op()
    for actual, prev in zip(ttnn.get_device_tensors(mixed), outputs):
        torch.testing.assert_close(ttnn.to_torch(actual), prev, rtol=0, atol=0)
    assert passed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("goldens", type=Path)
    parser.add_argument("--layer", type=int, default=5)
    parser.add_argument("--tokens", type=int, default=257)
    parser.add_argument("--workers", type=int, nargs="+", default=[8], choices=range(8, 49, 8))
    a = parser.parse_args()
    torch.set_num_threads(4)
    ckpt = Checkpoint(snapshot_path())
    gold = torch.load(a.goldens / f"layer_{a.layer:02d}.pt", weights_only=True, map_location="cpu")

    def w(k):
        return ckpt(f"layers.{a.layer}.attention." + k)

    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        check(mesh, w, gold, a.tokens, a.workers)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
