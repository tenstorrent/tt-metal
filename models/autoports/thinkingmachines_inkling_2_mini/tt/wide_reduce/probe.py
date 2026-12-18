# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Verify all ranks and every output row across fresh-input trace replays."""

import argparse

import torch

import ttnn

from ..platform_probe import traced_us
from . import WideReduce


def probe(mesh, reduction, rows, stress):
    rng = torch.Generator().manual_seed(2026)
    values = torch.randn((4, rows, 2304), generator=rng)
    mapper = ttnn.ShardTensorToMesh(mesh, dim=0)

    def host():
        return ttnn.from_torch(values.flatten(0, 1), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)

    x = ttnn.to_device(host(), mesh)
    out = ttnn.allocate_tensor_on_device(x.shape, ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)

    def verify():
        actual = torch.stack([ttnn.to_torch(t) for t in ttnn.get_device_tensors(out)])
        expected = (values[0] + values[1]) + (values[2] + values[3])
        print("max abs", (actual - expected).abs().max().item(), flush=True)
        assert torch.equal(actual, expected.expand_as(actual))

    print("TP4 rows", rows, "local shape", x.shape, flush=True)
    reduction.run(x, out)
    verify()
    program = reduction.program(x, out)

    def launch():
        ttnn.generic_op([x, out], program)

    us = traced_us(mesh, launch, repeats=16)
    print(f"rows {rows}, {us:.3f} us, one hop payload floor {rows*2304*4/2/50000:.3f} us at 50 GB/s")
    verify()
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        launch()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    try:
        for _ in range(stress):
            values.normal_(generator=rng)
            ttnn.copy_host_to_device_tensor(host(), x)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            verify()
    finally:
        ttnn.release_trace(mesh, trace)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--coalesce", action="store_true")
    p.add_argument("--rows", type=int, nargs="+", default=[128, 512, 1024, 2048])
    p.add_argument("--stress", type=int, default=4)
    p.add_argument("--groups", type=int, nargs="+", default=[0])
    args = p.parse_args()
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        worker_l1_size=1368 * 1024,
        trace_region_size=33554432,
    )
    try:
        print("fabric maximum bytes", ttnn.get_tt_fabric_max_payload_size_bytes(), flush=True)
        for group in args.groups:
            reduction = WideReduce(mesh, group=group, coalesce=args.coalesce)
            if group == args.groups[0]:
                nodes = reduction.fabric.nodes
                print(
                    "link choices",
                    [
                        [int(link) for link in ttnn.get_forwarding_link_indices(mesh, nodes[a], nodes[a ^ hop])]
                        for a in range(4)
                        for hop in (1, 3)
                    ],
                    flush=True,
                )
            print("group", group, "coalesce", args.coalesce, flush=True)
            for n in args.rows:
                probe(mesh, reduction, n, args.stress)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
