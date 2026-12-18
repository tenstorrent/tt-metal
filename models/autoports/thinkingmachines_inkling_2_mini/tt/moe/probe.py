# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Isolate routing, weight streaming and the local MoE partial on each TP rank."""

import argparse
import os
from pathlib import Path

import torch

from ...reference.weights import Checkpoint
from ..roofline import VISITS
from .program import buffers, pack, semaphores


def program(mesh, tensors, rows):
    import ttnn

    from ..layer import buffer, kernel, workers

    x, *weights, out = tensors
    coords, cores = workers(72)
    origin = mesh.worker_core_from_logical_core(coords[0])
    for i, coord in enumerate(coords):
        noc = mesh.worker_core_from_logical_core(coord)
        assert (noc.x, noc.y) == (origin.x + i % 9, origin.y + i // 9)
    assert 1 <= rows <= 32
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    addresses = [w.buffer_address() for w in weights]
    return ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "../moe/probe_reader.cpp",
                cores,
                weights,
                ttnn.ReaderConfigDescriptor(),
                [(c, [*addresses, i]) for i, c in enumerate(coords)],
            ),
            kernel(
                "../moe/probe_writer.cpp",
                cores,
                [x, out],
                ttnn.WriterConfigDescriptor(),
                [(c, [x.buffer_address(), out.buffer_address(), i, rows]) for i, c in enumerate(coords)],
            ),
            kernel("../moe/probe_compute.cpp", cores, [], compute, [(c, [i]) for i, c in enumerate(coords)]),
        ],
        cbs=[
            buffer(cores, 0, ttnn.bfloat16, 72),
            buffer(cores, 1, ttnn.bfloat16, 16),
            buffer(cores, 16, ttnn.float32, 1),
            *buffers(cores),
        ],
        semaphores=semaphores(cores),
    )


def upload(mesh, host, shard=False):
    import ttnn

    mapper = ttnn.ShardTensorToMesh(mesh, dim=0) if shard else ttnn.ReplicateTensorToMesh(mesh)
    dtype = {torch.float32: ttnn.float32, torch.bfloat16: ttnn.bfloat16}[host.dtype]
    values = ttnn.from_torch(host.contiguous(), layout=ttnn.TILE_LAYOUT, dtype=dtype, mesh_mapper=mapper)
    return ttnn.to_device(values, mesh)


def cpu_packed(packed, x, ids, scale):
    """Run the same TP partition and BF16 round points in torch using the kernel layouts."""
    result = []
    for _, _, pair, down in packed:
        y = torch.zeros_like(x)
        for expert in ids.unique():
            rows, slots = torch.where(ids == expert)
            a = pair.view(128, 9, 2, 2304, 32)[expert].float()
            gate, up = (x[rows] @ a).permute(1, 2, 0, 3).flatten(2).unbind()
            act = (gate / 4).tanh() * gate.sigmoid() * (up / 25).tanh() * 100
            weighted = (act * scale[rows, slots, None]).bfloat16().float()
            b = down.view(128, 72, 288, 32)[expert].float()
            y[rows] += (weighted @ b).transpose(0, 1).flatten(1)
        result.append(y)
    return torch.stack(result)


def stats(y, ref):
    return (float((y - ref).norm() / ref.norm()), float((y * ref).sum() / ref.square().sum()))


def check(mesh, visit, batches, root):
    golden = root / "models/autoports/thinkingmachines_inkling_2_mini/reference/artifacts/micro_fp32"
    g = torch.load(golden / f"layer_{visit:02d}.pt", weights_only=True)
    ckpt = Checkpoint(next((root.parent / "hf/hub").glob("models--thinkingmachines--Inkling-2-Mini/snapshots/*")))
    w = ckpt.layer(VISITS[visit], dtype=torch.bfloat16)
    w["mlp.gate.bias"] = ckpt.tensor(f"layers.{VISITS[visit]}.mlp.gate.bias")
    packed = [pack(w, rank) for rank in range(4)]
    del w
    x = g["mlp_input"].bfloat16().float()
    router, bias = packed[0][:2]
    scores = (x @ router.float()).transpose(0, 1).flatten(1).sigmoid()
    ids = (scores + bias[:, 0].flatten()).topk(8).indices
    weights = scores.gather(1, ids)
    weights = weights / weights.sum(1, keepdim=True) * 8
    assert torch.equal(ids.sort(dim=1).values, g["router_ids"].sort(dim=1).values)
    expected = cpu_packed(packed, x, ids, weights)
    err, gain = stats(expected.sum(0), g["moe"])
    print(f"visit {visit} packed CPU vs FP32 rel {err:.6g} gain {gain:.7g}", flush=True)
    assert err < 0.015 and abs(gain - 1) < 0.005
    if mesh is None:
        return
    import ttnn

    from ..platform_probe import traced_us

    tensors = [upload(mesh, x.bfloat16()), upload(mesh, router), upload(mesh, bias)]
    for column in (2, 3):
        tensors.append(upload(mesh, torch.cat([p[column] for p in packed]), shard=True))
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([73, 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    tensors.append(out)
    previous = None
    for rows in batches:
        desc = program(mesh, tensors, rows)
        union = ids[:rows].unique().numel()
        floor = (2304 * 128 + 3 * 2304 * 288 * union) * 2 / 512000
        print(f"launch rows {rows} union {union} useful DRAM floor {floor:.2f} us", flush=True)
        us = traced_us(mesh, lambda: ttnn.generic_op(tensors, desc), repeats=16)
        data = torch.stack([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(out)])
        device = data[:, :72].transpose(1, 2).reshape(4, 32, 2304)[:, :rows]
        record = data[:, 72].reshape(4, 2, 16, 2, 16).transpose(2, 3).reshape(4, 64, 16)[:, 16 : 16 + rows]
        device_ids, device_weights = record[:, :, :8].view(torch.int32), record[:, :, 8:]
        output = device.sum(0)
        err, gain = stats(output, g["moe"][:rows])
        rank_err, _ = stats(device, expected[:, :rows])
        delta = float((device_weights - weights[:rows]).abs().max())
        print(f"{us:.2f} us rel {err:.6g} gain {gain:.7g} per-rank rel {rank_err:.6g} max route delta {delta:.5g}")
        print("first row", device_ids[0, 0].tolist(), device_weights[0, 0].tolist(), flush=True)
        assert torch.equal(device_ids.long(), ids[:rows].expand_as(device_ids))
        assert delta < 0.005
        assert err < 0.015 and abs(gain - 1) < 0.005 and rank_err < 0.007
        if previous is not None:
            n = min(len(previous), rows)
            print("batch overlap", n, "max abs", float((previous[:n] - output[:n]).abs().max()))
            torch.testing.assert_close(previous[:n], output[:n], atol=1e-6, rtol=1e-5)
        previous = output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--visits", nargs="+", type=int, default=[0, 5, 18, 23, 47])
    ap.add_argument("--rows", nargs="+", type=int, default=[1, 16, 32])
    args = ap.parse_args()
    torch.set_num_threads(4)
    root = Path(os.environ.get("TT_METAL_HOME", Path.cwd()))
    if args.cpu:
        for visit in args.visits:
            check(None, visit, args.rows, root)
        return
    import ttnn

    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=33554432)
    try:
        for visit in args.visits:
            check(mesh, visit, args.rows, root)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
