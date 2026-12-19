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
from . import history as history_format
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
        up = us[:n]
        down = us[96:128] if helper_down else up
        if helper_down:
            print("last W1 end minus last W2 start us", round(float(up[:, 5].max() - down[:, 7].max()), 2))
        w = us[48 : 48 + min(32, rows)]
        end = torch.stack(
            (
                w[:, 0].min(),
                up[:, 1].max(),
                up[:, 5].max(),
                torch.maximum(up[:, 5].max(), down[:, 7].max()),
                down[:, 11].max(),
                w[:, 2].max(),
                w[:, 3].max(),
            )
        )
        print(
            f"rank {rank} intervals us [first entry,W1,wait for W2,W2 incl. scan tail,TP,output]",
            (end.diff() * 100).round().div(100).tolist(),
        )
        clear = us[88:94, : min(16, (rows + 7) // 8)].amax(0)
        gaps = torch.cat([clear[:1] - up[:, 4].max(), clear.diff()])
        print("scan completion gaps after first W1 writes us", gaps.mul(10).round().div(10).tolist())
        for tag, p, offset in (("W1", up, 1), ("W2", down, 7)):
            panel = p[:, offset + 1 : offset + 4] - p[:, offset : offset + 3]
            print(
                tag,
                "first panel [input issued,wait for first packed stripe,remaining writes] us median/max",
                (panel.median(0).values * 100).round().div(100).tolist(),
                (panel.amax(0) * 100).round().div(100).tolist(),
            )


def check(
    layer,
    gold,
    w,
    start,
    rows,
    timing,
    exchange,
    lane,
    mode,
    profile,
    short_depth=0,
    pipeline="control",
    reference=None,
):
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
    pair.short_w1_depth = short_depth
    pair.short_pipeline = pipeline
    if exchange is None:
        x = upload(mesh, inputs[start : start + rows])
        op, projected, mixed, partial = pair.bind(x, rows, start=start, lane=lane)
        op()
        good = verify("projected", projected, p.chunk(4, 1), 0.01, unpack=history_format.unpack)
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
            stored = ttnn.to_torch(rank)
            slots = (history_format.unpack(stored) if name == "history" else stored).float().reshape(lane + 1, -1)
            assert torch.all(slots[:lane] == guard), f"unexpected change to another slot in {name}"
            selected.append(slots[lane])
        actual = torch.cat(selected)
        expected = torch.cat([r.flatten() for r in ref])
        rel = (actual - expected).norm() / expected.norm().clamp_min(1.0e-12)
        print(f"{name} lane {lane} relative error {rel:.6f}")
        good &= bool(rel <= limit)
    if reference is not None:
        for name, buf, active in (
            ("normalized", x, rows),
            ("update", update, rows),
            ("out", out, 3 * rows),
            ("history", layer.stage.history, None),
            ("state", layer.stage.state, None),
        ):
            shards = ttnn.get_device_tensors(buf)
            assert len(shards) == 4
            for rank, shard in enumerate(shards):
                b = ttnn.to_torch(shard)[:active].contiguous().view(torch.uint8).clone()
                key = (name, rank)
                if key not in reference:
                    assert pipeline == "control" and short_depth == 8
                    reference[key] = b
                assert torch.equal(reference[key], b), (pipeline, key)
        print("T128 normalized, update, out, history and state match depth 8", pipeline, flush=True)
    if good and timing:
        us = traced_us(mesh, op, group=2)
        print(f"prefill pair {rows} rows {us:.3f} us, {us/rows:.3f} us/token")
    if profile:
        layout, _ = pair.up_plan(rows)
        n = len(layout.assignments) if layout else len(pair.workers)
        helper_down = rows > 64 and (rows <= 512 or mode & 65536) and not mode & 4 and mode & 8184 == 8184
        report(tape, n, rows, helper_down)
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
    parser.add_argument(
        "--short-w1-depths",
        type=int,
        nargs="+",
        choices=ProjectionPair.short_w1_choices,
        default=[ProjectionPair.short_w1_depth],
    )
    parser.add_argument("--short-pipelines", nargs="+", choices=ProjectionPair.short_pipelines)
    parser.add_argument("--precise", action="store_true")
    args = parser.parse_args()
    if args.short_pipelines and (
        args.short_w1_depths != [8]
        or args.links != 2
        or args.short_pipelines[0] != "control"
        or args.short_pipelines[-1] != "control"
        or args.mode != [5658840892669947]
    ):
        parser.error("Short pipelines need release mode and depth 8 on two links with control on both sides")
    if args.precise:
        Exchange.precise = True
    if any(args.short_w1_depths) and (not args.wide or args.rows != [128]):
        parser.error("Short W1 sweeps require --wide --rows 128")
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
                    case = layer, gold, w, args.start, rows, args.timing, exchange, args.lane, mode, args.profile
                    for depth in args.short_w1_depths:
                        print("projection mode", mode, "short W1 depth", depth, flush=True)
                        reference = {} if args.short_pipelines else None
                        for pipeline in args.short_pipelines or ("control",):
                            if reference is not None:
                                print("T128 pipeline", pipeline, flush=True)
                            assert check(*case, short_depth=depth, pipeline=pipeline, reference=reference)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
