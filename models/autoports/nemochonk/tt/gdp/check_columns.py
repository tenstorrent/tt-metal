# SPDX-License-Identifier: Apache-2.0
"""Localize byte differences across GDP prompt chunk sizes on the same input."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.fp32 import Checkpoint, snapshot_path
from ..mixer import Mixer
from ..runtime import Runtime
from .check_connection import upload
from .connection import Exchange
from .mixer import ProjectionPair, allocate


class RecordingExchange(Exchange):
    """Retain each window's private projection scratch for readback.

    Same page widths, lengths and programs as Exchange. The only difference
    is that later windows use fresh scratch to preserve intermediate results.
    """

    def begin(self):
        self.windows = {"projected": [], "mixer_partial": []}

    def scratch(self, role, rows, width, pages=1, *, limit=None):
        if role not in self.windows:
            return super().scratch(role, rows, width, pages, limit=limit)
        buf = allocate(self.mesh_device, rows * pages, width)
        self.windows[role].append(buf)
        return buf

    def bind(self, pair, data, rows, metadata, cache):
        self.begin()
        src = upload(self.mesh_device, data.flatten(0, 1))
        dst = allocate(self.mesh_device, rows * 3, 3072)
        op, x, update = pair.bind_wide(self, src, dst, rows, metadata=metadata, cache=cache)
        outputs = {"normalized": [x], **self.windows, "update": [update], "residual": [dst]}

        def snapshot():
            return {
                name: torch.stack(
                    [
                        torch.cat([ttnn.to_torch(t) for t in rank]).reshape(-1, width)[:rows].clone()
                        for rank in zip(*(ttnn.get_device_tensors(b) for b in buffers))
                    ]
                )
                for (name, buffers), width in zip(outputs.items(), (3072, 4704, 3072, 3072, 9216))
            }

        return op, snapshot


def compare(name, large, small):
    assert large.shape == small.shape
    mismatches = large.contiguous().view(torch.uint8) != small.contiguous().view(torch.uint8)
    per_rank = mismatches.reshape(4, -1).sum(1).tolist()
    first = ""
    if sum(per_rank):
        row = mismatches.any(0).flatten(1).any(1).nonzero()[0].item()
        first = f" first row {row} max abs {float((large.float()-small.float()).abs().max()):.8g}"
    print(f"  {name} byte mismatches {per_rank} of {mismatches[0].numel()} per rank{first}", flush=True)
    return sum(per_rank) == 0


@torch.inference_mode()
def check(mesh, layer, rt, data, mode, rows, piece, control_mode):
    assert rows % piece == 0 and rows >= piece
    layer.stage.reset(torch.zeros(2, 24, 3, 704), torch.zeros(2, 24, 128, 64))
    cache = layer.stage.history, layer.stage.state
    exchange = RecordingExchange(mesh, links=2).reserve(rows)
    metadata = rt.zeros(1, 32)

    def select(offset, lane, count):
        word = torch.zeros(1, 32, dtype=torch.int32)
        word[0, :3] = torch.tensor([offset, lane, count], dtype=torch.int32)
        rt.put(metadata, word)

    run, snapshot = exchange.bind(ProjectionPair(layer, mode=mode), data[:rows], rows, metadata, cache)
    control = ProjectionPair(layer, mode=control_mode)
    small = [exchange.bind(control, data[i : i + piece], piece, metadata, cache) for i in range(0, rows, piece)]
    print(f"mode {mode} T{rows} vs mode {control_mode} T{piece}", flush=True)
    run()
    small[0][0]()
    rt.sync()
    trace = rt.capture(run)
    try:
        select(0, 0, rows)
        rt.replay(trace)
        rt.sync()
        large = snapshot()
        reference = []
        for i, (run_piece, read_piece) in enumerate(small):
            select(i * piece, 1, piece)
            run_piece()
            rt.sync()
            reference.append(read_piece())
        good = True
        for name, buf in large.items():
            good &= compare(name, buf, torch.cat([s[name] for s in reference], 1))
        for name, buf in zip(("history", "state"), cache):
            full = torch.stack([ttnn.to_torch(t) for t in ttnn.get_device_tensors(buf)])
            good &= compare(name, *full.chunk(2, 1))
        return good
    finally:
        rt.release(trace)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layers", nargs="+", type=int, default=[0])
    p.add_argument("--mode", nargs="+", type=int, default=[16379, 32763, 81915])
    p.add_argument("--rows", nargs="+", type=int, default=[512, 2048])
    p.add_argument("--piece", nargs="+", type=int, default=[128, 512])
    p.add_argument("--piece-mode", type=int)
    args = p.parse_args()
    assert len(args.rows) == len(args.piece)
    torch.set_num_threads(2)
    ckpt = Checkpoint(snapshot_path())
    folder = Path(os.environ["TT_METAL_HOME"]) / "models/autoports/nemochonk/reference/_local/short"
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        rt = Runtime(mesh, sampler=False)
        good = True
        for i in args.layers:
            print("layer", i, flush=True)
            layer = Mixer(mesh, ckpt, i)
            gold = torch.load(folder / f"layer_{i:02d}.pt", weights_only=True, mmap=True)
            idx = torch.arange(max(args.rows))
            data = gold["input"][(idx + 17 * (idx // 512)) % len(gold["input"])]
            for mode in args.mode:
                for rows, piece in zip(args.rows, args.piece):
                    good &= check(
                        mesh, layer, rt, data, mode, rows, piece, mode if args.piece_mode is None else args.piece_mode
                    )
    finally:
        ttnn.close_mesh_device(mesh)
    assert good


if __name__ == "__main__":
    main()
