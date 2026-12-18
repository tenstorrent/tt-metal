# SPDX-License-Identifier: Apache-2.0
"""Compare a fused GDP prefill plus both projections to the serial CPU baseline."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.fp32 import Checkpoint, snapshot_path
from ..mixer import Mixer
from ..probe import traced_us
from .cases import fixtures, state_tiles
from .check import verify
from .check_connection import upload
from .connection import Exchange
from .mixer import ProjectionPair, allocate


def check_prefix(name, tensor, expected, limit):
    rows = expected.shape[0]
    actual = torch.stack([ttnn.to_torch(t).float()[:rows] for t in ttnn.get_device_tensors(tensor)])
    denom = expected.norm().clamp_min(1.0e-12)
    rel = (actual - expected).flatten(1).norm(dim=1) / denom
    print(f"{name} worst rank rel={rel.max():.6f}")
    return bool(rel.max() <= limit)


def report(tape, n, rows, helper_down):
    # Sample every worker. Cross-core differences use clocks on the same chip.
    for rank, tensor in enumerate(ttnn.get_device_tensors(tape)):
        raw = ttnn.to_torch(tensor).long()
        us = ((raw - raw[0, 0] + 2**31) % 2**32 - 2**31).double() / 1350
        p = us[:n].clone()
        if helper_down:
            p[:, 7:] = us[96 : 96 + n, 7:]
            print("overlap between up and down us", round(float(p[:, 5].max() - p[:, 7].max()), 2))
        w = us[48 : 48 + min(32, rows)]
        end = torch.stack(
            (
                w[:, 0].min(),
                p[:, 1].max(),
                p[:, 5].max(),
                torch.maximum(p[:, 5].max(), p[:, 7].max()),
                p[:, 11].max(),
                w[:, 2].max(),
                w[:, 3].max(),
            )
        )
        print(
            f"rank {rank} critical intervals us [input,up,GDP,down,TP,output]",
            (end.diff() * 100).round().div(100).tolist(),
        )
        clear = us[88:94, : min(16, (rows + 7) // 8)].amax(0)
        gaps = torch.cat([clear[:1] - p[:, 4].max(), clear.diff()])
        print("scan completion gaps after first up panel us", gaps.mul(10).round().div(10).tolist())
        for tag, offset in (("up", 1), ("down", 7)):
            panel = p[:, offset + 1 : offset + 4] - p[:, offset : offset + 3]
            print(
                tag,
                "first panel [input,first column,rest] us median/max",
                (panel.median(0).values * 100).round().div(100).tolist(),
                (panel.amax(0) * 100).round().div(100).tolist(),
            )


def check(layer, gold, w, start, rows, timing, exchange, lane, mode, profile):
    mesh = layer.mesh_device
    print("GDP prefill start", start, "rows", rows, flush=True)
    inputs = gold["attention_input"]
    if start + rows > len(inputs):
        print("Microbenchmark using cycled input rows beyond the short corpus.")
        inputs = inputs.repeat(((start + rows + len(inputs) - 1) // len(inputs), 1))
    p, h, s, y, nh, ns = fixtures(w, inputs, range(start, start + rows), endpoints=True)
    target = [torch.nn.functional.linear(a.flatten(1), b) for a, b in zip(y.chunk(4, 1), w("wo.weight").chunk(4, 1))]
    # Fill all other slots with sentinels. Position zero must also clear
    # stale carry in the selected slot, including partial history updates.
    history = torch.full((lane + 1, *h.shape), 0.25)
    states = torch.full((lane + 1, *s.shape), -0.125)
    if start:
        history[lane], states[lane] = h, s
    layer.stage.reset(history, states)
    tape = None
    if profile:
        assert exchange is not None
        tape = ttnn.empty(
            [128, 16],
            device=mesh,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    pair = ProjectionPair(layer, mode=mode, profile=tape)
    if exchange is None:
        x = upload(mesh, inputs[start : start + rows])
        op, projected, mixed, partial = pair.bind(x, rows, start=start, lane=lane)
        op()
        good = verify("projected", projected, p.chunk(4, 1), 0.01)
        good &= verify("gated", mixed, y.chunk(4, 1), 0.04)
        good &= verify("partial", partial, target, 0.04)
    else:
        sl = slice(start, start + rows)
        assert start + rows <= len(gold["input"])
        res = upload(mesh, gold["input"][sl].reshape(-1, 3072))
        out = allocate(mesh, 3 * rows, 3072)
        print("uploaded", flush=True)
        op, x, update = pair.bind_wide(exchange, res, out, rows, start=start, lane=lane)
        print("launch", flush=True)
        op()
        ttnn.synchronize_device(mesh)
        print("synchronized", flush=True)
        good = check_prefix("normalized", x, inputs[sl], 0.01)
        good &= check_prefix("update", update, gold["attention_output"][sl], 0.04)
        good &= verify("out", out, [gold["post_attention"][sl]] * 4, 0.02)
    for name, buf, ref, guard, limit in (
        ("history", layer.stage.history, nh.chunk(4), 0.25, 0.02),
        ("state", layer.stage.state, [state_tiles(a) for a in ns.chunk(4)], -0.125, 0.03),
    ):
        selected = []
        for rank in ttnn.get_device_tensors(buf):
            slots = ttnn.to_torch(rank).float().reshape(lane + 1, -1)
            assert torch.all(slots[:lane] == guard), f"unexpected change to another slot in {name}"
            selected.append(slots[lane])
        actual = torch.cat(selected)
        expected = torch.cat([r.flatten() for r in ref])
        rel = (actual - expected).norm() / expected.norm().clamp_min(1.0e-12)
        print(f"{name} lane {lane} relative error {rel:.6f}")
        good &= bool(rel <= limit)
    if good and timing:
        us = traced_us(mesh, op, group=2)
        print(f"prefill pair {rows} rows {us:.3f} us, {us/rows:.3f} us/token")
    if profile:
        report(tape, len(pair.workers), rows, 64 < rows <= 512 and mode & 8184 == 8184)
    return good


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 70])
    parser.add_argument("--rows", type=int, nargs="+", default=[128])
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--links", type=int, default=1)
    parser.add_argument("--mode", nargs="+", type=int, default=[0])
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    ckpt = Checkpoint(snapshot_path())
    goldens = Path(os.environ["TT_METAL_HOME"]) / "models/autoports/nemochonk/reference/_local/short"
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        exchange = Exchange(mesh, links=args.links) if args.wide else None
        for i in args.layers:
            print("GDP mixer", i, flush=True)
            gold = torch.load(goldens / f"layer_{i:02d}.pt", weights_only=True, mmap=True)
            layer = Mixer(mesh, ckpt, i)

            def w(key):
                return ckpt(f"layers.{i}.attention." + key)

            for rows in args.rows:
                for mode in args.mode:
                    print("projection mode", mode, flush=True)
                    assert check(layer, gold, w, args.start, rows, args.timing, exchange, args.lane, mode, args.profile)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
