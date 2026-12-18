# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Verify an independent CPU sampler against eager and traced device draws."""

import argparse
from types import SimpleNamespace

import numpy as np
import torch

import ttnn

from ..platform_probe import traced_us
from . import LOCAL, VOCAB, Sampler


def gumbel(seed, pos):
    mask = (1 << 32) - 1
    x = np.arange(VOCAB, dtype=np.uint64)
    y = np.uint64((seed >> 32) & mask) ^ np.uint64(pos)
    k = seed & mask
    for _ in range(10):
        product = x * 0xD256D193
        x, y = (product >> 32) ^ y ^ k, product & mask
        k = (k + 0x9E3779B9) & mask
    return torch.from_numpy(-np.log(-np.log1p(-(x.astype(np.float64) + 0.5) / (1 << 32))))


def reference(z, position, seed, t, k, p):
    values = z[:VOCAB].double()
    if t == 0 or k == 1:
        return int(values.argmax())
    if k <= 0:
        k = VOCAB
    if k < VOCAB or p < 1:
        indices = values.argsort(descending=True, stable=True)[:k]
        if p < 1:
            cumulative = (values[indices] / t).softmax(-1).cumsum(-1)
            indices = indices[: int((cumulative < p).sum()) + 1]
        keep = values[indices]
        values.fill_(-torch.inf)
        values[indices] = keep
    return int((values + t * gumbel(seed, position)).argmax())


def probe(mesh, rows, repeats):
    sampler = Sampler(mesh, rows)
    replica = ttnn.ReplicateTensorToMesh(mesh)
    shard = ttnn.ShardTensorToMesh(mesh, dim=0)

    def host(x, mapper=replica):
        return ttnn.from_torch(
            x.contiguous(),
            dtype=ttnn.float32 if x.dtype == torch.float32 else ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=mapper,
        )

    def read(t):
        got = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))
        assert torch.equal(got, got[0].expand_as(got))
        return got[:1]

    pos = torch.full((1, 16), -1, dtype=torch.int32)
    pos[0, :rows] = torch.arange(rows) + 72003
    if rows > 1:
        pos[0, 7] = -1
    ids = torch.arange(32, dtype=torch.int32).reshape(1, 32) + 100
    positions = ttnn.to_device(host(pos), mesh)
    tokens = ttnn.to_device(host(ids), mesh)
    rng = torch.Generator().manual_seed(9510)
    z = torch.randn((rows, 4 * LOCAL), generator=rng) * 1.5
    z[:, VOCAB:] = 999
    z[:, 19] = z[:, 2 * LOCAL + 7] = 6.5
    if rows > 1:
        z[1, 19] = z[1, 2 * LOCAL + 7] = 12.0
    if rows >= 4:
        z[3, :VOCAB] = 0
    if rows == 16:
        z[15] = z[0]
        pos[0, 15] = pos[0, 0]
    rearranged = z.reshape(rows, 4, LOCAL).transpose(0, 1).reshape(-1, LOCAL)
    logits = ttnn.to_device(host(rearranged, shard), mesh)
    seeds = [(1 << 55) + 121, -(1 << 62) + 121, 121, 0, 1 << 48, 2**63 - 1, -(2**63), 31337] * 2
    seeds[-1] = seeds[0]
    greedy = SimpleNamespace(temperature=[0.0] * rows, top_k=[-1] * rows, top_p=[1.0] * rows, seed=seeds[:rows])
    full = SimpleNamespace(
        temperature=([1.0, 0.0, 0.85, 1.0, 0.3, 2.0, 1.0, 1.0] * 2)[:rows],
        top_k=([0, -1, 1, VOCAB, VOCAB, 0, -1, VOCAB] * 2)[:rows],
        top_p=[1.0] * rows,
        seed=seeds[:rows],
    )
    filtered = SimpleNamespace(
        temperature=([1.0, 0.9, 0.8, 1.0, 1.0, 1.0, 0.6, 0.7] * 2)[:rows],
        top_k=([64, 32, 1, 16, 0, 2048, 4, -1] * 2)[:rows],
        top_p=([0.9, 1.0, 0.1, 0.5, 0.95, 0.25, 0.7, 1.0] * 2)[:rows],
        seed=seeds[:rows],
    )
    if rows == 16:
        filtered.temperature[15] = 1.0
        full.temperature[15] = 1.0
        filtered.top_k[15] = 0
        filtered.top_p[15] = 1.0

    def reset():
        ttnn.copy_host_to_device_tensor(host(pos), positions)
        ttnn.copy_host_to_device_tensor(host(ids), tokens)

    def validate(params, step, advance=True):
        expected = ids.clone()
        active = pos >= 0
        for i in range(rows):
            if active[0, i]:
                expected[0, i] = reference(
                    z[i], int(pos[0, i]) + step, params.seed[i], params.temperature[i], params.top_k[i], params.top_p[i]
                )
        actual = read(tokens)
        current = read(positions)
        print(f"{rows=} {step=} {advance=} sample={actual[0,:rows].tolist()}", flush=True)
        if not torch.equal(actual, expected):
            print(
                "expected",
                expected[0, :rows].tolist(),
                "positions",
                current,
                "params",
                read(sampler.params)[0, :8],
                flush=True,
            )
            if sampler.mode == "full":
                idx = int((actual != expected).nonzero()[0, 1])
                cpu = z[idx, :VOCAB].double() + params.temperature[idx] * gumbel(
                    params.seed[idx], int(pos[0, idx]) + step
                )
                packed = (
                    ttnn.to_torch(sampler.votes, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))
                    .reshape(4, 288, rows, 32)[0, :, idx, :2]
                    .contiguous()
                    .view(torch.int32)
                )
                scores = (packed[:, 0].long() ^ 0x80000000).int().view(torch.float32)
                best = scores.argsort(descending=True)[:10]
                print(
                    "top votes", [(int(j), int(packed[j, 1]), float(scores[j]), float(cpu[packed[j, 1]])) for j in best]
                )
                failed = 0
                for j, (score, token) in enumerate(zip(scores, packed[:, 1])):
                    offset = (j // 72) * LOCAL + (j % 72) * 704
                    block = cpu[offset : min((j // 72 + 1) * LOCAL, offset + 704)]
                    ideal = int(block.argmax()) + offset
                    if ideal != int(token) or abs(float(score) - float(cpu[ideal])) > 1e-3:
                        failed += 1
                        if failed < 9:
                            print(
                                "vote mismatch",
                                j,
                                ideal,
                                int(token),
                                float(score),
                                float(cpu[ideal]),
                                float(cpu[token]),
                            )
                print("failed votes", failed, flush=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(current, pos + active.int() * (step + int(advance)), rtol=0, atol=0)
        return actual[0, :rows]

    first = []
    for params in (greedy, full, filtered):
        reset()
        mode = sampler.configure(params)
        print(f"Running {rows=} {mode=} T={params.temperature[0]}", flush=True)
        sampler.sample(logits, positions, tokens, mode=mode, advance=False)
        eager = validate(params, 0, advance=False)
        first.append(int(eager[0]))
        if params is greedy:
            continue

        def launch():
            return sampler.sample(logits, positions, tokens, mode=mode)

        launch()
        validate(params, 0)
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        try:
            launch()
        finally:
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
        try:
            reset()
            for step in range(3):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                validate(params, step)
            if params is full:
                sampler.configure(greedy)
                reset()
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                validate(greedy, 0)
                sampler.configure(full)
        finally:
            ttnn.release_trace(mesh, trace)
        if repeats:
            us = traced_us(mesh, launch, repeats=repeats)
            print(f"{rows=} {mode=} {us=:.3f}", flush=True)
    full.seed = [None] * rows
    sampler.configure(full)
    a = read(sampler.params)
    sampler.configure(full)
    b = read(sampler.params)
    assert (a.reshape(16, 8)[:rows, :2] != b.reshape(16, 8)[:rows, :2]).any(-1).all()
    return first


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, nargs="+", default=[1, 16])
    p.add_argument("--repeats", type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=67108864)
    try:
        results = [probe(mesh, rows, args.repeats) for rows in args.rows]
        assert all(row == results[0] for row in results)
        print("All sampler comparisons passed", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
