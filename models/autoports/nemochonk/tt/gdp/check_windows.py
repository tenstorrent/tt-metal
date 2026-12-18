# SPDX-License-Identifier: Apache-2.0
"""Compare a large GDP trace and equivalent separate window replays bit for bit."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.fp32 import Checkpoint, gdp, snapshot_path, write
from ..mixer import Mixer
from ..probe import traced_us
from ..runtime import Runtime
from .check import verify
from .check_connection import upload
from .connection import Exchange
from .mixer import WINDOW, ProjectionPair, allocate


@torch.inference_mode()
def check(mesh, ckpt, layer_id, rows, mode, piece, piece_mode=None):
    folder = Path(os.environ["TT_METAL_HOME"]) / "models/autoports/nemochonk/reference/_local/short"
    gold = torch.load(folder / f"layer_{layer_id:02d}.pt", weights_only=True, mmap=True)
    assert rows >= WINDOW
    index = torch.arange(rows)
    index = (index + 17 * (index // WINDOW)) % len(gold["input"])
    residual = gold["input"][index]
    normalized = gold["attention_input"][index]

    def weight(name):
        return ckpt(f"layers.{layer_id}." + name)

    expected = gdp(normalized, weight, {})
    final = write(residual, expected, weight, "attention")
    layer = Mixer(mesh, ckpt, layer_id)
    layer.stage.reset(torch.zeros(2, 24, 3, 704), torch.zeros(2, 24, 128, 64))
    cache = layer.stage.history, layer.stage.state
    exchange = Exchange(mesh, links=2).reserve(rows)
    pair = ProjectionPair(layer, mode=mode)
    rt = Runtime(mesh, sampler=False)
    meta = rt.zeros(1, 32)

    def set_meta(start, lane, count):
        value = torch.zeros(1, 32, dtype=torch.int32)
        value[0, :3] = torch.tensor([start, lane, count])
        rt.put(meta, value)

    src = upload(mesh, residual.flatten(0, 1))
    dst = allocate(mesh, 3 * rows, 3072)
    run, x, update = pair.bind_wide(exchange, src, dst, rows, metadata=meta, cache=cache)
    control = pair if piece_mode is None else ProjectionPair(layer, mode=piece_mode)
    pieces = []
    for offset in range(0, rows, piece):
        n = min(rows - offset, piece)
        part = upload(mesh, residual[offset : offset + n].flatten(0, 1))
        out = allocate(mesh, 3 * n, 3072)
        op, _, _ = control.bind_wide(exchange, part, out, n, metadata=meta, cache=cache)
        pieces.append((offset, n, op, out))
    print("warm", layer_id, rows, mode, piece, "piece_mode", control.mode, flush=True)
    run()
    for _, _, op, _ in pieces:
        op()
    rt.sync()
    trace = rt.capture(run)
    try:
        for start, valid in [(0, rows), (rows, rows - 7), (0, min(rows, 513)), (0, 511), (511, 0)]:
            set_meta(start, 0, valid)
            rt.replay(trace)
            rt.sync()
            if start == 0 and valid == rows:
                assert verify("normalized", x, [normalized] * 4, 0.01)
                assert verify("update", update, [expected] * 4, 0.04)
                assert verify("residual", dst, [final] * 4, 0.025)
            full = [ttnn.to_torch(t).clone() for t in ttnn.get_device_tensors(dst)]
            for offset, n, op, out in pieces:
                if offset >= valid:
                    break
                count = min(valid - offset, n)
                set_meta(start + offset, 1, count)
                op()
                rt.sync()
                for big, small in zip(full, ttnn.get_device_tensors(out)):
                    part = big[3 * offset : 3 * (offset + count)]
                    assert torch.equal(ttnn.to_torch(small)[: 3 * count], part), (offset, count)
            for buf in cache:
                for t in ttnn.get_device_tensors(buf):
                    a, b = ttnn.to_torch(t).chunk(2)
                    assert torch.equal(a, b), "state or history differs across chunking"
            print("identical", rows, start, valid, flush=True)
    finally:
        rt.release(trace)
    set_meta(0, 0, rows)
    us = traced_us(mesh, run, group=2)
    print(f"GDP {rows} rows {us:.3f} us, {us/rows:.3f} us/token", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--piece", type=int, choices=(128, 256, 512), default=WINDOW)
    parser.add_argument("--mode", type=int, default=251)
    parser.add_argument("--piece-mode", type=int, help="Control mode used for separate smaller replays")
    args = parser.parse_args()
    torch.set_num_threads(2)
    ckpt = Checkpoint(snapshot_path())
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        check(mesh, ckpt, args.layer, args.rows, args.mode, args.piece, args.piece_mode)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
