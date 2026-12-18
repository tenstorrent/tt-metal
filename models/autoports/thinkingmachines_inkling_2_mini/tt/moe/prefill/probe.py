# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Grouped diagnostic, including prefix-invariance and a comparison with CPU TP partials."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ....reference.weights import Checkpoint
from ...platform_probe import traced_us
from ...roofline import VISITS
from ..probe import cpu_packed
from ..probe import program as decoder_program
from ..probe import stats, upload, validate_grid
from ..program import pack
from .program import program


def check(mesh, root, visit, sizes, failures, exact):
    golden = root / "models/autoports/thinkingmachines_inkling_2_mini/reference/artifacts/short"
    g = torch.load(golden / f"layer_{visit:02d}.pt", weights_only=True)
    ckpt = Checkpoint(next((root.parent / "hf/hub").glob("models--thinkingmachines--Inkling-2-Mini/snapshots/*")))
    w = ckpt.layer(VISITS[visit], dtype=torch.bfloat16)
    w["mlp.gate.bias"] = ckpt.tensor(f"layers.{VISITS[visit]}.mlp.gate.bias")
    packed = [pack(w, rank) for rank in range(4)]
    del w
    router, bias = packed[0][:2]
    weights = [upload(mesh, router), upload(mesh, bias)]
    for column in (2, 3):
        weights.append(upload(mesh, torch.cat([p[column] for p in packed]), shard=True))

    x = g["mlp_input"][: max(sizes)].bfloat16().float()
    scores = (x @ router.float()).transpose(0, 1).flatten(1).sigmoid()
    ids = (scores + bias[:, 0].flatten()).topk(8).indices
    scale = scores.gather(1, ids)
    scale = scale / scale.sum(1, keepdim=True) * 8
    expected = cpu_packed(packed, x, ids, scale)
    stable = ids.sort(1).values.eq(g["router_ids"][: len(ids)].sort(1).values).all(1)
    print("visit", visit, "BF16 changed routes", int((~stable).sum()), "of", len(x))
    decode_count = min(32, len(x))
    decode_input = torch.zeros(32, 2304, dtype=torch.bfloat16)
    decode_input[:decode_count] = x[:decode_count]
    decode_out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([144, 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    tensors = [upload(mesh, decode_input), *weights, decode_out]
    ttnn.generic_op(tensors, decoder_program(tensors, decode_count))
    data = torch.stack([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(decode_out)])
    decoder = data[:, :72].transpose(1, 2).reshape(4, 32, 2304)
    previous = None
    for rows in sizes:
        padded = (rows + 31) // 32 * 32
        # Repeat the 579-token corpus to vary length without changing the prefix.
        select = torch.arange(rows) % len(x)
        dense = torch.zeros(padded, 2304, dtype=torch.bfloat16)
        dense[:rows] = x[select]
        host = ttnn.from_torch(
            dense, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
        )
        inputs = ttnn.to_device(host, mesh)
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape(list(dense.shape)), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        records = ttnn.allocate_tensor_on_device(
            ttnn.Shape([padded // 32, 32, 32]), ttnn.uint32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        desc = program(inputs, weights, out, rows, records=records, exact=exact)
        counts = ids[select].flatten().bincount(minlength=128)
        waves = int((((counts + 31) // 32).sum() + 7) // 8)
        floor = ((counts > 0).sum().item() * 3 * 288 * 2304 + 128 * 2304) * 2 / 512000
        print(f"rows {rows} waves {waves} useful weight floor {floor:.2f} us")
        us = traced_us(mesh, lambda: ttnn.generic_op([inputs, *weights, records, out], desc), repeats=8)
        device = torch.stack([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(out)])
        n = min(rows, decode_count)
        delta = device[:, :n] - decoder[:, :n]
        print("decoder delta", float(delta.abs().max()), "rank rel", stats(device[:, :n], decoder[:, :n])[0])
        assert stats(device[:, :n], decoder[:, :n])[0] < 1e-4
        if exact:
            torch.testing.assert_close(device[:, :n], decoder[:, :n], rtol=0, atol=0)
        routes = torch.stack([ttnn.to_torch(t).view(torch.int32) for t in ttnn.get_device_tensors(records)])
        actual = routes.reshape(4, -1, 2, 16, 2, 16).transpose(3, 4).reshape(4, -1, 64, 16)[:, :, :32]
        actual = actual.reshape(4, -1, 16)[:, :rows]
        assert torch.equal(actual, actual[0].expand_as(actual))
        weights_tt = actual[0, :, 8:].view(torch.float32)
        actual = actual[:, :, :8].long()
        weights_cpu = scores[select].gather(1, actual[0])
        weights_cpu = weights_cpu / weights_cpu.sum(1, keepdim=True) * 8
        print("route weight max abs", float((weights_tt - weights_cpu).abs().max()))
        assert torch.equal(actual, actual[0].expand_as(actual))
        differences = (actual[0].sort(1).values != ids[select].sort(1).values).any(1).nonzero().flatten()
        if len(differences):
            logits = (scores + bias[:, 0].flatten()).topk(9).values
            margin = logits[:, 7] - logits[:, 8]
            for j in differences[:8].tolist():
                i = int(select[j])
                print(
                    "router change",
                    j,
                    "margin",
                    float(margin[i]),
                    "TP",
                    actual[0, j].tolist(),
                    "CPU packed",
                    ids[i].tolist(),
                    "FP32",
                    g["router_ids"][i].tolist(),
                )
            # Isolate the arithmetic error while keeping the independent
            # packed-CPU route check below on all rows and all sizes.
            aligned = expected[:, select]
            aligned[:, differences] = cpu_packed(
                packed, x[select[differences]], actual[0, differences], weights_cpu[differences]
            )
            aligned_err, aligned_gain = stats(device[:, :rows], aligned)
            print("rank rel with TT choices", aligned_err, "gain", aligned_gain)
            assert aligned_err < 0.007 and abs(aligned_gain - 1) < 0.005
        err, gain = stats(device[:, :rows], expected[:, select])
        output = device[:, :rows].sum(0)
        full = stats(output, g["moe"][select])
        ok = stable[select]
        matching = stats(output[ok], g["moe"][select[ok]])
        print(f"{us:.2f} us rank rel {err:.6g} gain {gain:.7g} FP32 {full} same-route FP32 {matching}", flush=True)
        # Complete all sizes and visits, then fail the probe if any size exceeded the threshold.
        try:
            assert err < 0.007 and abs(gain - 1) < 0.005
        except AssertionError:
            failures.append((visit, rows, err, gain))
        assert matching[0] < 0.015 and abs(matching[1] - 1) < 0.005
        assert not torch.count_nonzero(device[:, rows:])
        if previous is not None:
            n = min(len(previous), rows)
            print("overlap", n, "max abs", (previous[:n] - output[:n]).abs().max().item())
            assert torch.equal(previous[:n], output[:n])
        previous = output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--visits", nargs="+", type=int, default=[0])
    ap.add_argument("--rows", nargs="+", type=int, default=[32, 128, 512, 579, 2048])
    ap.add_argument("--exact", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(4)
    root = Path(os.environ["TT_METAL_HOME"])
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=33554432
    )
    try:
        validate_grid(mesh, root)
        failures = []
        for visit in args.visits:
            check(mesh, root, visit, args.rows, failures, args.exact)
        assert not failures, failures
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
