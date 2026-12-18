# SPDX-License-Identifier: Apache-2.0
"""Isolate the grouped matmuls using fixed fp32 routing, then check their contribution."""

import argparse
from itertools import product
from pathlib import Path

import torch
import torch.nn.functional as F

import ttnn

from ....reference.fp32 import Checkpoint, rms, snapshot_path, unpack
from ...gdp.check_connection import upload
from ...probe import traced_us
from ...runtime import Runtime
from .. import MoE, layout
from .grouped import Pipeline, bind_experts


def run(mesh, layer, gold, w, rows, raw, group_rows):
    rt = Runtime(mesh, sampler=False)
    take = torch.arange(rows) % len(gold["expert_ids"])
    ids = gold["expert_ids"][take]
    data = torch.zeros(rows, 32, dtype=torch.int32)
    data[:, :10] = ids
    data[:, 16:26] = gold["expert_weights"][take].view(torch.int32)
    selected = rt.zeros(rows, 32)
    rt.put(selected, data)
    x = F.linear(gold["shortcut"][take], w("routed_expert_down_proj.weight"))
    op, out = bind_experts(layer, rows, selected, upload(mesh, x), group_rows)
    print("launch", rows, flush=True)
    op()
    rt.sync()

    def get():
        return torch.stack([ttnn.to_torch(s)[:, :768].float() for s in ttnn.get_device_tensors(out)])

    d = ttnn.to_torch(ttnn.get_device_tensors(out)[0])
    print("routes", ids[0].tolist(), d[:10, 832:834].view(torch.int16).tolist())
    print(
        "latent",
        x[0, :8].tolist(),
        d[0, 768:776].tolist(),
        (d[:, 768:800].reshape(rows, 10, -1) != x.bfloat16()[:, None, :32]).sum().item(),
    )
    print("W1", d[:5, 800:806].float().tolist())
    print(
        "W2",
        d[:5, :6].float().tolist(),
        "peaks",
        d[:, :768].reshape(-1, 24, 32).float().abs().amax((1, 2))[:16].tolist(),
        flush=True,
    )
    parts = get()
    assert torch.isfinite(parts).all()
    combined = (parts.sum(0).reshape(rows, 10, 768) * gold["expert_weights"][take, :, None]).sum(1)
    reduced = rms(combined, w("routed_expert_norm.weight"))
    actual = F.linear(reduced, w("routed_expert_up_proj.weight"))
    expected = gold["routed_output"][take]
    relative = (actual - expected).norm() / expected.norm()
    print(
        "rank norms",
        parts.flatten(1).norm(dim=1).tolist(),
        "relative",
        relative.item(),
        "first",
        actual[0, :4].tolist(),
        expected[0, :4].tolist(),
        flush=True,
    )
    if relative >= 0.02:
        print("by row", ((actual - expected).norm(dim=1) / expected.norm(dim=1)).tolist())
        print("maxabs", d[:, :768].abs().amax(1).tolist()[:160])
        torch.save(dict(out=d, parts=parts), "diagnose.pt")
        lib = layout.native()
        for expert in ids.flatten().unique():
            ix = (ids.flatten() == expert).nonzero().flatten()
            if len(ix) < 2:
                continue

            def get_matrix(n):
                key = f"experts.{expert.item()}.w{n}.weight"
                return unpack(raw(key), raw(key + "_scale"), lib)

            z = F.linear(x[ix // 10], get_matrix(1)[:1024])
            act = (z / 16).tanh().relu().square() * 256
            exp = F.linear(act, get_matrix(2)[:, :1024])
            print(
                "id",
                expert.item(),
                ix.tolist(),
                "up",
                (d[ix, 800:832].float() - act[:, :32]).norm(dim=1).tolist(),
                "down",
                ((parts[0, ix] - exp).norm(dim=1) / exp.norm(dim=1)).tolist(),
            )
    assert relative < 0.02
    elapsed = traced_us(mesh, op, group=3)
    assert torch.equal(parts, get())
    counts = ids.flatten().bincount(minlength=512)
    distinct = (counts > 0).sum().item()
    groups = ((counts + group_rows - 1) // group_rows).sum().item()
    floor = distinct * 2 * 768 * 1024 * 17 / 16 / 512000
    print(
        f"{rows} rows, M{group_rows}, lead {Pipeline.ahead}, rotate {Pipeline.rotate}, issue {Pipeline.issue}, multicast {Pipeline.multicast}, partition {Pipeline.partition}, stages {Pipeline.stages}, pairs {Pipeline.pairs}, assemble {Pipeline.assemble_up}, networks {Pipeline.networks}, block {Pipeline.block}, packed {Pipeline.packed(group_rows)}, burst {Pipeline.burst}, bulk {Pipeline.combined_writes}, {distinct} experts, {groups} blocks, {floor:.3f} us weight floor, {elapsed:.3f} us traced",
        flush=True,
    )

    return parts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--rows", type=int, nargs="+", default=[16, 128])
    p.add_argument("--layer", type=int, default=5)
    p.add_argument("--groups", type=int, nargs="+", default=[8])
    p.add_argument("--assemble-up", type=int, nargs="+", choices=(0, 1), default=[int(Pipeline.assemble_up)])
    p.add_argument("--lane-networks", nargs="+", type=int, choices=range(8), default=[Pipeline.lane_networks])
    p.add_argument("--asymmetric", nargs="+", type=int, choices=range(1024), default=[Pipeline.asymmetric])
    p.add_argument(
        "--column-reads", nargs="+", type=int, choices=(0, 1, 2, 3, 5, 6, 7), default=[Pipeline.column_reads]
    )
    p.add_argument("--networks", nargs="+", type=int, choices=range(4), default=[Pipeline.networks])
    p.add_argument("--input-groups", action=argparse.BooleanOptionalAction, default=MoE.input_groups)
    p.add_argument("--phases", type=int, nargs="+", choices=(2, 3, 4), default=[Pipeline.phases])
    p.add_argument("--latent-push", type=int, nargs="+", choices=range(8), default=[Pipeline.latent_push])
    p.add_argument("--lanes", type=int, nargs="+", choices=range(2, 7), default=[Pipeline.lanes])
    p.add_argument("--block", nargs="+", type=int, choices=range(16), default=[Pipeline.block])
    p.add_argument("--pairs", nargs="+", type=int, choices=range(7), default=[int(Pipeline.pairs)])
    p.add_argument("--pack-rows", nargs="+", type=int, choices=(0, 1), default=[Pipeline.pack_rows])
    p.add_argument("--stages", nargs="+", type=int, choices=range(4), default=[Pipeline.stages])
    p.add_argument("--partition", nargs="+", type=int, choices=(0, 1), default=[0])
    p.add_argument("--ahead", nargs="+", type=int, default=[Pipeline.ahead])
    p.add_argument("--rotate", nargs="+", type=int, default=[Pipeline.rotate])
    p.add_argument("--issue", nargs="+", type=int, choices=(1, 2, 4), default=[Pipeline.issue])
    p.add_argument("--multicast", nargs="+", type=int, choices=(0, 1), default=[0])
    p.add_argument("--burst", nargs="+", type=int, choices=(2, 4, 8, 16), default=[Pipeline.burst])
    p.add_argument("--combined-writes", nargs="+", type=int, choices=(0, 1), default=[0])
    p.add_argument("--lead-groups", type=int, help="Hold lead distance constant across burst widths")
    a = p.parse_args()
    MoE.input_groups = a.input_groups
    torch.set_num_threads(4)
    ckpt = Checkpoint(snapshot_path())
    gold = torch.load(a.folder / f"layer_{a.layer:02d}.pt", weights_only=True, mmap=True)

    def w(k):
        return ckpt(f"layers.{a.layer}." + k)

    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        layer = MoE(mesh, ckpt, a.layer, a.cache)
        for rows in a.rows:
            prior = None
            for (
                group,
                lead,
                rotation,
                issue,
                multicast,
                burst,
                writes,
                partition,
                stages,
                pack,
                pairs,
                assemble,
                networks,
                block,
                phases,
                lanes,
                lane_networks,
                asymmetric,
                column_reads,
                latent_push,
            ) in product(
                a.groups,
                a.ahead,
                a.rotate,
                a.issue,
                a.multicast,
                a.burst,
                a.combined_writes,
                a.partition,
                a.stages,
                a.pack_rows,
                a.pairs,
                a.assemble_up,
                a.networks,
                a.block,
                a.phases,
                a.lanes,
                a.lane_networks,
                a.asymmetric,
                a.column_reads,
                a.latent_push,
            ):
                Pipeline.assemble_up = bool(assemble)
                Pipeline.networks = networks
                Pipeline.lane_networks = lane_networks
                Pipeline.asymmetric = asymmetric
                Pipeline.column_reads = column_reads
                Pipeline.latent_push = latent_push
                print("latent push", latent_push, flush=True)
                print("lane networks", lane_networks, flush=True)
                print("asymmetric", asymmetric, flush=True)
                print("column reads", column_reads, flush=True)
                Pipeline.block = block
                Pipeline.phases = phases
                Pipeline.lanes = lanes
                print("lanes", lanes, flush=True)
                print("expert phases", phases, flush=True)
                Pipeline.pairs = pairs
                Pipeline.pack_rows = None if pack is None else bool(pack)
                Pipeline.stages = stages
                Pipeline.partition = bool(partition)
                Pipeline.burst = burst
                Pipeline.combined_writes = bool(writes)
                if a.lead_groups is not None:
                    assert a.lead_groups % burst == 0
                    lead = a.lead_groups // burst
                Pipeline.multicast = bool(multicast)
                Pipeline.ahead, Pipeline.rotate, Pipeline.issue = lead, rotation, issue
                actual = run(mesh, layer, gold, w, rows, lambda name: ckpt.raw(f"layers.{a.layer}." + name), group)
                if prior is not None:
                    assert torch.equal(prior, actual)
                prior = actual
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
