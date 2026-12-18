# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Independent TP4 in-program transport correctness and timing probe."""

import argparse

import torch

import ttnn

from .fabric import Fabric, fp32_cb, fp32_compute_config
from .layer import kernel, workers
from .platform_probe import traced_us


def probe(mesh, rows, phases, repeats, stress, variant=()):
    print(f"Building transport {rows=} {phases=} {variant=}", flush=True)
    fabric = Fabric(mesh, rows, phases)
    coords, cores = workers(72)
    rng = torch.Generator().manual_seed(314)
    tiles = torch.randn((4, phases, 72, 32, 32), generator=rng)
    expected = (tiles[0] + tiles[1]) + (tiles[2] + tiles[3])
    mapper = ttnn.ShardTensorToMesh(mesh, dim=0)
    x = ttnn.from_torch(
        tiles.reshape(-1, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=mapper
    )
    y = ttnn.allocate_tensor_on_device(x.shape, ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
    flags = [("PHASES", str(phases)), *((v, "1") for v in variant)]
    if rows in (2, 4, 8):
        flags.append(("INK_HALF_FACES", "1"))
    compute = fp32_compute_config(
        unpack_to_dest_fp32=(0,), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False
    )

    def kernels(rank):
        def dm(tensor, config):
            runtime = [(c, [tensor.buffer_address(), i, *fabric.worker_args(rank, i)]) for i, c in enumerate(coords)]
            return kernel("fabric_probe.cpp", cores, [tensor], config, runtime, flags)

        return [
            dm(x, ttnn.ReaderConfigDescriptor()),
            dm(y, ttnn.WriterConfigDescriptor()),
            kernel("fabric_probe.cpp", cores, [], compute, defines=flags),
        ]

    program = fabric.program(
        kernels,
        [fp32_cb(i) for i in (0, 16, 17)],
        [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(3)],
        variant=variant,
    )

    def launch():
        return ttnn.generic_op([x, y], program)

    def verify():
        result = ttnn.to_torch(y, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).reshape_as(tiles)
        actual = result[..., :rows, :]
        golden = expected[..., :rows, :].expand_as(actual)
        error = (actual - golden).abs().max().item()
        print(f"All {phases} phases across all 4 chips, valid {rows=}, max_abs={error}", flush=True)
        torch.testing.assert_close(actual, golden, rtol=1e-6, atol=1e-6)
        assert torch.equal(actual, actual[0].expand_as(actual))
        if "INK_TP_LOCAL" in variant:
            torch.testing.assert_close(actual, golden, rtol=0, atol=0)

    print("Launching transport", flush=True)
    launch()
    verify()
    us = traced_us(mesh, launch, repeats=repeats)
    verify()
    if stress:
        # Reusing the same inputs can mask stale data on replay. Replace all
        # ranks together and check every phase after each fresh transfer.
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        try:
            launch()
        finally:
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
        try:
            for _ in range(stress):
                tiles.normal_(generator=rng)
                expected = (tiles[0] + tiles[1]) + (tiles[2] + tiles[3])
                host = ttnn.from_torch(
                    tiles.reshape(-1, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper
                )
                ttnn.copy_host_to_device_tensor(host, x)
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                verify()
        finally:
            ttnn.release_trace(mesh, trace)
    print(f"{rows=} {phases=} {us:.3f} us/program with input read, FP32 copy, all-reduce, output write", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rows", nargs="+", type=int, default=[1, 16, 32])
    p.add_argument("--phases", type=int, default=2)
    p.add_argument("--repeats", type=int, default=64)
    p.add_argument("--stress", type=int, default=4)
    p.add_argument("--compare", action="store_true")
    p.add_argument("--handoff", action="store_true")
    p.add_argument("--staged", action="store_true")
    p.add_argument("--forward", action="store_true", help="Relay each priority half before the other half is needed")
    p.add_argument("--local", action="store_true", help="Retain each worker's own partial in the gather buffer")
    args = p.parse_args()
    if args.repeats < 8 or args.repeats % 8:
        p.error("Timing requires a positive multiple of eight replays")
    torch.set_num_threads(2)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=33554432)
    try:
        for rows in args.rows:
            variants = [()]
            if args.compare:
                variants += [("INK_TP_PHASES",), ("INK_TP_BURST",), ("INK_TP_PHASES", "INK_TP_BURST")]
            if args.handoff:
                base = ("INK_TP_PHASES", "INK_TP_BURST")
                variants.extend(
                    [(*base, *v) for v in [(), ("INK_TP_ACK",), ("INK_TP_FANOUT",), ("INK_TP_ACK", "INK_TP_FANOUT")]]
                )
            if args.staged:
                for ack in ((), ("INK_TP_ACK",)):
                    base = ("INK_TP_PHASES", "INK_TP_BURST", "INK_TP_FANOUT", *ack)
                    variants.extend([base, (*base, "INK_TP_EARLY"), (*base, "INK_TP_LATE")])
            if args.local:
                base = ("INK_TP_PHASES", "INK_TP_BURST")
                for more in ((), ("INK_TP_ACK", "INK_TP_FANOUT"), ("INK_TP_ACK", "INK_TP_FANOUT", "INK_TP_EARLY")):
                    variants.extend([(*base, *more), (*base, *more, "INK_TP_LOCAL")])
            if args.forward:
                base = ("INK_TP_PHASES", "INK_TP_BURST")
                for more in ((), ("INK_TP_ACK", "INK_TP_FANOUT"), ("INK_TP_ACK", "INK_TP_FANOUT", "INK_TP_LOCAL")):
                    variants.extend([(*base, *more), (*base, *more, "INK_TP_FORWARD")])
            for flags in variants:
                probe(mesh, rows, args.phases, args.repeats, args.stress, flags)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
