# SPDX-License-Identifier: Apache-2.0
"""Replay variable-length GDP prompt chunks, interleaving independently reset state lanes."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.fp32 import Checkpoint, snapshot_path
from ..mixer import Mixer
from ..runtime import Runtime
from .cases import fixtures, state_tiles
from .connection import Exchange
from .mixer import ProjectionPair, allocate


def compare(name, actual, expected, limit):
    error = (actual - expected).norm() / expected.norm().clamp_min(1.0e-12)
    print(f"{name} rel={error:.6f}", end=" ", flush=True)
    assert error < limit, (name, error)


def check(mesh, ckpt, gold, index, capacity, links, mode, *, depth=0, record=False, pipeline="control"):
    assert 32 <= capacity <= 256
    rt = Runtime(mesh, sampler=False)
    exchange = Exchange(mesh, links=links).reserve(capacity)
    layer = Mixer(mesh, ckpt, index)
    pair = ProjectionPair(layer, mode=mode)
    pair.short_w1_depth = depth
    pair.short_pipeline = pipeline
    snapshots = []
    ports = 4
    layer.stage.reset(torch.full((ports, 24, 3, 704), 0.25), torch.full((ports, 24, 128, 64), -0.125))
    cache = (layer.stage.history, layer.stage.state)
    res, out = (allocate(mesh, 3 * capacity, 3072) for _ in range(2))
    meta = rt.zeros(1, 32)
    rt.put(res, torch.zeros(3 * capacity, 3072))
    sizes = sorted({32, capacity})
    ops = {}
    for n in sizes:
        op, _, update = pair.bind_wide(exchange, res, out, n, metadata=meta, cache=cache)
        op()
        ops[n] = op, update
    rt.sync()
    traces = {}

    def slots():
        values = []
        for buf in cache:
            raw = torch.stack([ttnn.to_torch(t).view(ports, -1) for t in ttnn.get_device_tensors(buf)], dim=1)
            if record:
                snapshots.append(raw.view(torch.uint8))
            values.append(raw.float())
        return values

    def w(key):
        return ckpt(f"layers.{index}.attention." + key)

    before = slots()
    assert (before[0] == 0.25).all() and (before[1] == -0.125).all()
    sequence = [
        (capacity, 2, 0, 1),
        (32, 3, 0, 17),
        (capacity, 2, 1, capacity - 1),
        (capacity, 3, 17, 0),
        (32, 3, 17, 32),
        (capacity, 2, capacity, capacity),
        (capacity, 3, 49, capacity - 7),
        (32, 2, 0, 7),
        (capacity, 2, 7, 1),
    ]
    try:
        for n, (op, _) in ops.items():
            traces[n] = rt.capture(op)
        for n, lane, start, count in sequence:
            print("capacity", n, "lane", lane, "start", start, "count", count, flush=True)
            block = torch.full((capacity, 3, 3072), 0.7)
            if count:
                block[:count] = gold["input"][start : start + count]
            data = torch.zeros(1, 32, dtype=torch.int32)
            data[0, :3] = torch.tensor([start, lane, count])
            rt.put(meta, data)
            rt.put(res, block.reshape(-1, 3072))
            rt.replay(traces[n])
            rt.sync()
            after = slots()
            guard = torch.arange(ports) != lane if count else torch.ones(ports, dtype=torch.bool)
            for old, new in zip(before, after):
                assert torch.equal(old[guard], new[guard]), "unselected carry changed"
            before = after
            if count:
                _, _, _, _, h, s = fixtures(w, gold["attention_input"], range(start, start + count), endpoints=True)
                compare("history", after[0][lane].flatten(), h.flatten(), 0.02)
                compare("state", after[1][lane].flatten(), state_tiles(s).flatten(), 0.03)
                expected = gold["post_attention"][start : start + count]
                if record:
                    for t in ttnn.get_device_tensors(ops[n][1]):
                        snapshots.append(ttnn.to_torch(t)[:count].contiguous().view(torch.uint8).clone())
                for t in ttnn.get_device_tensors(out):
                    actual = ttnn.to_torch(t).reshape(capacity, 3, 3072)[:count]
                    if record:
                        snapshots.append(actual.contiguous().view(torch.uint8).clone())
                    compare("output", actual.float(), expected, 0.025)
            print("OK", flush=True)
    finally:
        for trace in traces.values():
            rt.release(trace)
    return snapshots


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", nargs="+", type=int, default=[0, 70])
    parser.add_argument("--capacity", type=int, default=128)
    parser.add_argument("--links", type=int, default=1)
    parser.add_argument("--mode", type=int, default=0)
    parser.add_argument("--short-pipeline", choices=ProjectionPair.short_pipelines, default="control")
    parser.add_argument("--precise", action="store_true")
    args = parser.parse_args()
    if args.precise:
        Exchange.precise = True
    depth = ProjectionPair.short_w1_depth
    if args.short_pipeline != "control" and (args.links != 2 or depth != 8 or args.mode != 5658840892669947):
        parser.error("Short pipelines require both links, depth 8 and release mode")
    if depth and args.capacity != 128:
        parser.error("Short W1 comparison requires --capacity 128")
    torch.set_num_threads(2)
    ckpt = Checkpoint(snapshot_path())
    goldens = Path(os.environ["TT_METAL_HOME"]) / "models/autoports/nemochonk/reference/_local/short"
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        for i in args.layers:
            print("GDP mixer", i, flush=True)
            gold = torch.load(goldens / f"layer_{i:02d}.pt", mmap=True, weights_only=True)
            run = (mesh, ckpt, gold, i, args.capacity, args.links, args.mode)
            reference = check(*run, record=bool(depth))
            if depth:
                trial = check(*run, depth=depth, record=True)
                assert len(reference) == len(trial)
                for step, (a, b) in enumerate(zip(reference, trial)):
                    assert torch.equal(a, b), ("short W1 byte mismatch", i, depth, step)
                print("T128 history, state and live update/output bytes match depth 0", i, depth, flush=True)
                if args.short_pipeline != "control":
                    other = check(*run, depth=depth, record=True, pipeline=args.short_pipeline)
                    assert len(other) == len(trial)
                    for step, (a, b) in enumerate(zip(trial, other, strict=True)):
                        assert torch.equal(a, b), ("short pipeline byte mismatch", i, args.short_pipeline, step)
                    print("T128 dynamic history, state and live update/output match depth 8", args.short_pipeline)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
