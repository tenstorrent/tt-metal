# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Validate every projected residual and history word with changing rows and tables."""

import argparse

import torch

import ttnn

from ...reference.weights import Checkpoint
from ...serving.launch import CHECKPOINT
from ..conv import pack
from ..decoder.weights import put
from ..packing import output
from ..platform_probe import traced_us
from ..wide.output import project
from . import WideReduce


def host(mesh, data, *, shards=False):
    mapper = ttnn.ShardTensorToMesh(mesh, dim=0) if shards else ttnn.ReplicateTensorToMesh(mesh)
    return ttnn.from_torch(
        data,
        layout=ttnn.TILE_LAYOUT if shards else ttnn.ROW_MAJOR_LAYOUT,
        dtype=ttnn.bfloat16 if shards else ttnn.int32,
        mesh_mapper=mapper,
    )


def check(mesh, groups, rows, index, weights, tensors):
    print("probe", rows, index, flush=True)
    rng = torch.Generator().manual_seed(2113 + index + rows)

    def fresh():
        x = torch.randn(4 * rows, 768, generator=rng)
        hi = x.bfloat16()
        return host(mesh, hi, shards=True), host(mesh, (x - hi.float()).bfloat16(), shards=True)

    hi, lo = (ttnn.to_device(t, mesh) for t in fresh())
    partial = put(mesh, [torch.zeros(rows, 2304) for _ in range(4)], tile=True)
    base = put(mesh, torch.randn(rows, 2304, generator=rng))
    before = torch.randn(192, 2304, generator=rng)

    def setup():
        return put(mesh, torch.zeros(rows, 2304)), put(mesh, before.clone())

    def metadata(start, valid):
        table = torch.zeros(1, 80, dtype=torch.int32)
        table[0, :64] = torch.randperm(64, generator=rng)
        table[0, -2:] = torch.tensor([start, valid])
        return host(mesh, table)

    pages = ttnn.to_device(metadata(0, rows), mesh)
    shared = dict(base=base, taps=tensors, pages=pages, dynamic=True, add_base=index % 6 != 0)
    expect, expected_ring = setup()
    reduced, ring = setup()

    def previous():
        project(mesh, hi, weights, partial, low=lo)
        groups[0].run(partial, expect, history=expected_ring, **shared)

    def verify():
        for a, b in [(reduced, expect), (ring, expected_ring)]:
            for x, y in zip(ttnn.get_device_tensors(a), ttnn.get_device_tensors(b)):
                torch.testing.assert_close(ttnn.to_torch(x), ttnn.to_torch(y), atol=0, rtol=0)

    previous()

    def fused():
        groups[1].run(partial, reduced, history=ring, projection=(weights, hi, lo), **shared)

    fused()
    verify()
    separate_us = traced_us(mesh, previous, repeats=16)
    fused_us = traced_us(mesh, fused, repeats=16)
    verify()
    print("projection sum us", rows, index, round(separate_us, 2), round(fused_us, 2), flush=True)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        fused()
    finally:
        ttnn.end_trace_capture(mesh, trace)
    try:
        for start, trim in ((4096, 0), (127, 5), (2047, 28), (1, 1)):
            inputs = fresh()
            ttnn.copy_host_to_device_tensor(inputs[0], hi)
            ttnn.copy_host_to_device_tensor(inputs[1], lo)
            ttnn.copy_host_to_device_tensor(metadata(start, rows - trim), pages)
            previous()
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            verify()
            print("identical", rows, index, start, trim, flush=True)
    finally:
        ttnn.release_trace(mesh, trace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--coalesce", action="store_true")
    parser.add_argument("--block", action="store_true")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--group", type=int, choices=(4, 8), default=4)
    options = parser.parse_args()
    torch.set_num_threads(3)
    ckpt = Checkpoint(CHECKPOINT)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=32 << 20
    )
    try:
        groups = (
            WideReduce(mesh, group=options.group, coalesce=options.coalesce),
            WideReduce(mesh, group=options.group, coalesce=options.coalesce, block=options.block, share=options.share),
        )
        for i in (0, 5):
            data = ckpt.layer(i, experts=None)
            w = put(mesh, [output(data, r).bfloat16() for r in range(4)], tile=True)
            taps = put(mesh, pack(data["attn_sconv.weight"]))
            for rows in (128, 512, 1024, 2048):
                check(mesh, groups, rows, i, w, taps)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
