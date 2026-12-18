# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Single-step attention diagnostic from FP32 layer inputs, with a populated history ring."""

import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from ..layer import buffer, kernel, workers
from .packing import coefficients, history, injected_projections, paged_kv, relative_bank


def attention_buffers(cores):
    return (
        [
            buffer(cores, i, ttnn.bfloat16, n)
            for i, n in ((18, 5), (21, 32), (22, 32), (23, 8), (25, 4), (26, 5), (31, 4))
        ]
        + [buffer(cores, i, ttnn.float32, n) for i, n in ((19, 6), (24, 8), (27, 4), (28, 1), (30, 7))]
        + [buffer(cores, 20, ttnn.uint32, 9)]
    )


def build(mesh, batch, full, x, coeff, raw, pos, pages, kv, out, profiles, gated, sdpa):
    coords, cores = workers(72)
    physical = [mesh.worker_core_from_logical_core(c) for c in coords]
    xy = [p.x | (p.y << 8) for p in physical]
    compute = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4)
    compute.enable_trisc2_rvv = True

    def stage(name, cfg, tensors):
        args = [t.buffer_address() for t in tensors]
        if name != "compute":
            args.extend(xy)
        runtime = [(c, [i, batch, int(full), *args]) for i, c in enumerate(coords)]
        return kernel(
            f"../attention/probe_{name}.cpp",
            cores,
            tensors,
            cfg,
            runtime,
            defines=[("INKLING_SDPA", "1")] if sdpa else [],
        )

    return ttnn.ProgramDescriptor(
        kernels=[
            stage("reader", ttnn.ReaderConfigDescriptor(), [x, coeff, raw, pos, pages, kv, profiles]),
            stage("writer", ttnn.WriterConfigDescriptor(), [raw, kv, out, gated]),
            stage("compute", compute, []),
        ],
        cbs=[
            buffer(cores, 16, ttnn.float32, 1),
            buffer(cores, 3, ttnn.bfloat16, 24),
            *attention_buffers(cores),
        ],
        semaphores=[ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0) for i in range(2)],
    )


def check(mesh, checkpoint, directory, visit, tokens, sdpa):
    g = torch.load(directory / f"layer_{visit:02d}.pt", weights_only=True, map_location="cpu")
    w = checkpoint.layer(g["layer"], experts=None)
    full = "attn.k_sconv.static_w" in w
    batch = len(tokens)
    print("probe", visit, "positions", tokens, flush=True)
    positions = torch.full((1, 16), -1, dtype=torch.int32)
    positions[0, :batch] = torch.tensor(tokens)
    n_pages = batch * 8
    pages = torch.arange(n_pages, dtype=torch.int32).flip(0).view(batch, 8)

    def upload(values, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT):
        if isinstance(values, list):
            mapper = ttnn.ShardTensorToMesh(mesh, dim=0)
            values = torch.cat(values)
        else:
            mapper = ttnn.ReplicateTensorToMesh(mesh)
        return ttnn.to_device(
            ttnn.from_torch(values.contiguous(), dtype=dtype, layout=layout, mesh_mapper=mapper), mesh
        )

    x = upload([injected_projections(g, w, r, tokens) for r in range(4)], ttnn.float32, ttnn.TILE_LAYOUT)
    coeff = upload([coefficients(w, r) for r in range(4)])
    rings = [history(g, r, tokens, pages, n_pages) for r in range(4)]
    raw = upload(rings)
    pos = upload(positions, ttnn.int32)
    table = upload(pages, ttnn.int32)
    kv = upload([paged_kv(g, r, tokens, pages, n_pages) for r in range(4)], layout=ttnn.TILE_LAYOUT)
    profiles = upload(relative_bank(w["attn.rel_logits_proj.proj"]), layout=ttnn.TILE_LAYOUT)
    gated = upload(torch.zeros(72 * 24, 32, 32, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT)
    out = upload(torch.zeros(22 * batch, 128, dtype=torch.bfloat16))
    tensors = [x, coeff, raw, pos, table, kv, out, profiles, gated]
    desc = build(mesh, batch, full, *tensors, sdpa)
    ttnn.generic_op(tensors, desc)
    ttnn.synchronize_device(mesh)

    def host(t):
        return torch.stack([ttnn.to_torch(a).float() for a in ttnn.get_device_tensors(t)])

    values = host(out).view(4, 22, batch, 128)
    cached = host(kv).view(4, n_pages, 4, 128, 128)
    updated = host(raw).view(4, n_pages, 4, 3, 128)
    mask = cached.abs().sum((0, 2, 4)) > 0
    locations = mask.nonzero().tolist()
    print("cache pages and rows", locations[: batch + 1], flush=True)
    print(
        "raw history norms",
        updated[0, int(pages[0, 0]), 0].norm(dim=-1),
        rings[0].view(n_pages, 4, 3, 128)[int(pages[0, 0]), 0].float().norm(dim=-1),
        flush=True,
    )
    print("qkv0", values[0, 12, 0, :8], g["k"][tokens[0], 0, :8], flush=True)
    for name, start, count, width in [
        ("q", 0, 6, 128),
        ("rel", 6, 6, 16),
        ("k", 12, 2, 128),
        ("v", 14, 2, 128),
        ("gate", 16, 6, 128),
    ]:
        result = values[:, start : start + count, :, :width].permute(2, 0, 1, 3).reshape(batch, -1)
        expected = g[name][tokens].reshape(batch, -1)
        relative = ((result - expected).norm() / expected.norm()).item()
        gain = ((result * expected).sum() / expected.square().sum()).item()
        print(name, "relative", relative, "gain", gain, flush=True)
        assert relative < 0.015 and abs(gain - 1) < 0.006
    for u, p in enumerate(tokens):
        physical = int(pages[u, p // 128])
        torch.testing.assert_close(cached[:, physical, :, p % 128], values[:, 12:16, u], atol=0, rtol=0)
        for start, kind in [(0, "k"), (2, "v")]:
            actual = updated[:, physical, start : start + 2, (p % 128) % 3].reshape(-1)
            expected = g[kind + "_raw"][p].flatten()
            assert (actual - expected).norm() / expected.norm() < 0.005

    if sdpa:
        outputs = host(gated).view(4, 72, 24, 32, 32)
        torch.testing.assert_close(outputs, outputs[:, :1].expand_as(outputs), rtol=0, atol=0)
        result = outputs[:, 0, :, :batch].permute(2, 0, 1, 3).reshape(batch, -1)
        expected = g["context"][tokens].flatten(1) * g["gate"][tokens]
        relative = ((result - expected).norm() / expected.norm()).item()
        gain = ((result * expected).sum() / expected.square().sum()).item()
        print("gated context", relative, gain, flush=True)
        assert relative < 0.04 and abs(gain - 1) < 0.015


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--sdpa", action="store_true")
    sdpa = p.parse_args().sdpa
    torch.set_num_threads(2)
    root = Path(os.environ["TT_METAL_HOME"])
    checkpoint = Checkpoint(next((root.parent / "hf/hub").glob("models--thinkingmachines--Inkling-2-Mini/snapshots/*")))
    directory = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/short"
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=33554432)
    try:
        for visit in (0, 5, 18, 23, 47):
            check(mesh, checkpoint, directory, visit, [31], sdpa)
            check(
                mesh,
                checkpoint,
                directory,
                visit,
                [0, 1, 2, 3, 4, 16, 31, 32, 127, 128, 129, 130, 131, 255, 256, 578],
                sdpa,
            )
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
