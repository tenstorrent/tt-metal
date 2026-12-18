# SPDX-License-Identifier: Apache-2.0
"""Bound recurrent drift by repeating a fixed layer input with a live state."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.fp32 import Checkpoint, snapshot_path
from ...reference.gdp_drift import Repeat
from ..mixer import Mixer
from ..runtime import Runtime
from .cases import state_tiles
from .check_connection import upload
from .connection import Exchange
from .mixer import ProjectionPair, allocate


def relative(actual, reference):
    return ((actual - reference).norm() / reference.norm().clamp_min(1e-12)).item()


@torch.inference_mode()
def check(mesh, ckpt, layer_id, mode, lengths):
    folder = Path(os.environ["TT_METAL_HOME"]) / "models/autoports/nemochonk/reference/_local/short"
    gold = torch.load(folder / f"layer_{layer_id:02d}.pt", mmap=True, weights_only=True)
    rows = len(gold["input"])
    assert rows == 512
    layer = Mixer(mesh, ckpt, layer_id)
    exchange = Exchange(mesh, links=2).reserve(rows)
    pair = ProjectionPair(layer, mode=mode)
    rt = Runtime(mesh, sampler=False)
    metadata = rt.zeros(1, 32)
    residual = upload(mesh, gold["input"].flatten(0, 1))
    out = allocate(mesh, 3 * rows, 3072)
    run, _, update = pair.bind_wide(exchange, residual, out, rows, metadata=metadata)
    projected = exchange.scratch("projected", rows, 784, 6)

    def w(name):
        return ckpt(f"layers.{layer_id}.attention." + name)

    p = Repeat.project(w, gold["attention_input"])
    reference = Repeat(w, p)
    run()
    rt.sync()
    trace = rt.capture(run)
    count = 0
    isolated = None
    try:
        for target in sorted({rows, *lengths}):
            assert target % rows == 0 and target > count
            while count < target:
                word = torch.zeros(1, 32, dtype=torch.int32)
                word[0, :3] = torch.tensor([count, 0, rows], dtype=torch.int32)
                rt.put(metadata, word)
                rt.replay(trace)
                count += rows
            rt.sync()
            if isolated is None:
                # Use the actual BF16 result of the TT input projection to
                # distinguish recurrent error from errors already in Q/K/V.
                px = torch.cat(
                    [ttnn.to_torch(t).float().view(rows, 6, 784) for t in ttnn.get_device_tensors(projected)], 1
                )
                isolated = Repeat(w, px)
                print(f"layer {layer_id} projected rel {relative(px,p):.7f}", flush=True)
            y, s = reference.step(target)
            y_device_input, s_device_input = isolated.step(target)
            if target == rows:
                assert relative(y, gold["attention_output"]) < 1e-5
                assert relative(s, gold["state"].mT) < 1e-5
            actual = torch.cat(
                [ttnn.to_torch(t).float().view(6, -1) for t in ttnn.get_device_tensors(layer.stage.state)]
            )
            updates = [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(update)]
            assert all(torch.equal(t, updates[0]) for t in updates[1:])
            actual_update = updates[0]
            e_state = relative(actual, state_tiles(s).reshape(24, -1))
            e_output = relative(actual_update, y)
            fixed = state_tiles(s_device_input).reshape(24, -1)
            e_scan = relative(actual, fixed)
            e_output_scan = relative(actual_update, y_device_input)
            heads = (actual - fixed).norm(dim=1) / fixed.norm(dim=1).clamp_min(1e-12)
            print(
                f"{layer_id=} {target=} state={e_state:.7f} update={e_output:.7f} "
                f"isolated_state={e_scan:.7f} isolated_update={e_output_scan:.7f} "
                f"worst_isolated_head={int(heads.argmax())} rel={float(heads.max()):.7f}",
                flush=True,
            )
            assert e_state < 0.03 and e_output < 0.04
            assert e_scan < 0.03 and e_output_scan < 0.04
    finally:
        rt.release(trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", nargs="+", type=int, default=[0, 2, 70])
    parser.add_argument("--lengths", nargs="+", type=int, default=[4096, 32768])
    parser.add_argument("--mode", type=int, default=2043)
    args = parser.parse_args()
    torch.set_num_threads(2)
    ckpt = Checkpoint(snapshot_path())
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        for layer_id in args.layers:
            check(mesh, ckpt, layer_id, args.mode, args.lengths)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
