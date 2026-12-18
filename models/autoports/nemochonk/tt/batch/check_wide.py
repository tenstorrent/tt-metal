# SPDX-License-Identifier: Apache-2.0
"""Check batched wide fusion with synthetic projection peers and real FP32 residuals."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

import ttnn

from ...reference.fp32 import Checkpoint, rms, snapshot_path
from ..check_dense import check
from ..dense import BF16, Wide, coords, flat, ring, stream
from ..probe import traced_us
from .wide import HERE, Boundary


def partials(b, rows):
    """Interleave the target channels across ranks so dropping any send changes each row."""
    columns = rows.reshape(-1, 32)
    ranks = torch.arange(len(columns)) % 4
    packed = torch.stack(
        [ring.flat_to_tile_rows(columns * (ranks == i)[:, None], 4 * b.capacity) for i in range(4)]
    ).unsqueeze(1)
    host = ttnn.from_torch(
        packed, layout=ttnn.TILE_LAYOUT, dtype=BF16, mesh_mapper=ttnn.ShardTensorToMesh(b.mesh_device, dim=0)
    )
    return ttnn.to_device(host, b.mesh_device, memory_config=b.partial.memory_config())


def bind(b, wide, batch, site, res, out, observed, mixer, gamma):
    peers = stream._BankStreamOp(b.mesh_device, 3, exclude=b.exclude)
    workers = [a[0] for a in peers.assignments]
    destinations = coords(b.mesh_device, workers)
    rt = ttnn.RuntimeArgs()
    for i, c in enumerate(workers):
        rt[c.x][c.y] = [i, b.x.buffer_address(), observed.buffer_address(), *b.rows[:batch]]
    moe = gamma is not None

    def build():
        mix = destinations[:1] if mixer else []
        cbs, kernels = b.program(wide, site, destinations, res, out, batch, mix, len(mix), gamma)
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(HERE / "wide_probe.cpp"),
                core_ranges=peers.cores,
                compile_time_args=[batch, int(mixer), int(moe)],
                runtime_args=rt,
                config=ttnn.ReaderConfigDescriptor(),
            )
        )
        cbs.append(peers._cb(0, BF16, 2048, 2))
        cores = peers.cores.merge(b.cores)
        sems = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0) for i in range(1, 8)]
        return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)

    program = b.sending_program(build, site, peers.cores, batch, moe)
    tensors = [res, wide.gamma, *b.tensors(site, moe), observed]
    if moe:
        tensors.append(gamma)
    return lambda: ttnn.generic_op([*tensors, out], program)


def case(b, ckpt, goldens, branch, batches):
    mesh = b.mesh_device
    moe = branch == "moe"
    mixer = branch == "mixer"
    layer = 5 if moe else 0
    weight = 5 if moe else (0 if mixer else 1)
    gold = torch.load(goldens / f"layer_{layer:02d}.pt", map_location="cpu", mmap=True, weights_only=True)
    prefix = "attention" if mixer else "ffn"
    wide = Wide(mesh, lambda k: ckpt(f"layers.{weight}." + k), prefix)
    pos = torch.tensor([0, 17, 235, 511, *range(1, 13)])[: b.capacity]
    before = gold["input" if mixer else "post_attention"][pos]
    after = gold["post_attention" if mixer else "output"][pos]
    x = gold[prefix + "_input"][pos]
    update = gold[prefix + "_output"][pos]
    res = b.alloc(9, before)
    out = b.residuals[1]
    if mixer:
        # The first mixer reads the leader edge, and MoE separately tests writing it.
        host = ring.flat_to_tile_rows(before, 9 * b.capacity).reshape(list(b.edge.shape))
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(host, layout=ttnn.TILE_LAYOUT, dtype=BF16, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)),
            b.edge,
        )
        res = b.edge
    elif moe:
        out = b.edge
    gamma = None
    partial = torch.zeros(b.capacity, 4096)
    partial[:, :3072] = gold["shared_output"][pos] if moe else update
    if moe:
        b.routed = b.alloc(3, gold["routed_output"][pos])
        scale = ckpt("layers.5.routed_expert_norm.weight")
        gamma = flat(mesh, 1, F.pad(scale, (0, 256)))
        latent = torch.randn(b.capacity, 768, generator=torch.Generator().manual_seed(123))
        partial[:, 3072:3840] = latent
        expected = F.pad(rms(latent, scale), (0, 256))
    b.partial = partials(b, partial)
    observed = b.scratch("probe-copy", 3)
    for batch in batches:
        print("checking", branch, batch, flush=True)
        one, two = [bind(b, wide, batch, i, res, out, observed, mixer, gamma) for i in (0, 1)]
        one()
        assert check("normalized", b.x, x[:batch])
        assert check("gather", observed, x[:batch])
        if moe:
            assert check("routed norm", b.normed, expected[:batch])
        assert check("update", b.update, update[:batch])
        assert check("output", out, after[:batch])
        us = traced_us(mesh, lambda: (two(), one()), group=8) / 2
        assert check("replay output", out, after[:batch])
        print(f"{branch} B{batch} {us:.3f} us including synthetic peers", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("goldens", type=Path)
    p.add_argument("--batches", nargs="+", type=int, default=[2, 4, 8, 16])
    p.add_argument("--branches", nargs="+", choices=["dense", "mixer", "moe"], default=["dense", "mixer", "moe"])
    p.add_argument("--links", type=int, choices=[1, 2], default=2)
    a = p.parse_args()
    torch.set_num_threads(4)
    ckpt = Checkpoint(snapshot_path())
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        b = Boundary(mesh, links=a.links)
        print("wide placement", b.exclude, "links", b.links, flush=True)
        for readers in (3, 4):
            assert len(stream._BankStreamOp(mesh, readers, exclude=b.exclude).assignments) == readers * 8
        for branch in a.branches:
            case(b, ckpt, a.goldens, branch, a.batches)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
