# SPDX-License-Identifier: Apache-2.0
"""Compare one live token per lane across GDP B1, B16 and prompt schedules."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.fp32 import Checkpoint, snapshot_path
from ..attention import upload
from ..batch.mixer import bind_mixer
from ..batch.wide import Boundary
from ..dense import Exchange as Single
from ..dense import flat, ring
from ..mixer import GDP, Mixer
from . import history as history_format
from .cases import fixtures, state_tiles
from .check_columns import RecordingExchange
from .check_connection import upload as upload_rows
from .connection import Exchange
from .mixer import ProjectionPair, allocate


def snapshot(layer, normalized, projected, update, residual, *, users=1, prompt=False, lane=0):
    stage = layer.stage

    def read(buf, width, tiled=False):
        def rows(t):
            x = ttnn.to_torch(t)
            if tiled and not prompt:
                x = ring.tile_rows_to_flat(x, width * users)
            return x.reshape(-1, width)[:users]

        return torch.stack([rows(t) for t in ttnn.get_device_tensors(buf)], 1).contiguous()

    captured = {
        "normalized": read(normalized, 3072, True),
        "projected": read(projected, 4704, True),
        "history": read(stage.history, 6 * 2112) if not prompt else carry(stage.history, lane, 6 * 2112),
        "state": read(stage.state, 6 * 8192) if not prompt else carry(stage.state, lane, 6 * 8192),
        "update": read(update, 3072, True),
        "residual": read(residual, 9216, True),
    }
    for field in ("history", "projected"):
        captured[field] = history_format.unpack(captured[field])
    return captured


def carry(buf, lane, width):
    return torch.stack([ttnn.to_torch(t).reshape(-1, width)[lane] for t in ttnn.get_device_tensors(buf)]).unsqueeze(0)


def combine(samples):
    return {name: torch.cat([s[name] for s in samples]) for name in samples[0]}


def decode(mesh, layer, inputs, history, state, positions, batch, overlap):
    stage = layer.stage
    stage.compact = True
    stage.early_gate = stage.pipelined = stage.batch_overlap = overlap
    stage.routing = ()
    count = len(positions)
    if batch:
        idx = torch.arange(16) % count
        positions_word = torch.zeros(1, 32, dtype=torch.int32)
        positions_word[0, :16] = positions[idx]
        lanes = torch.arange(32, dtype=torch.int32).reshape(1, 32)
        stage.routing = (upload(mesh, lanes), upload(mesh, positions_word))
        b = Boundary(mesh)
        src = b.alloc(9, inputs[idx])
        dst = b.residuals[1]
        stage.reset(history[idx], state[idx])
        run, normalized, update = bind_mixer(layer, b, 0, src, dst, 16)
        run()
        result = snapshot(layer, normalized, b.projection, update, dst, users=16)
        stage.routing = ()
        return {name: value[:count] for name, value in result.items()}
    b = Single(mesh)
    dst = flat(mesh, 9)
    result = []
    for i, x in enumerate(inputs):
        stage.reset(history[i], state[i])
        src = flat(mesh, 9, x)
        run, normalized, update = layer.bind(b, 0, src, dst)
        run()
        projected = b.scratch(3, 3, 3, 5, 1)[3]
        result.append(snapshot(layer, normalized, projected, update, dst))
    return combine(result)


def prompt(mesh, layer, inputs, history, state, positions, rows, mode):
    layer.stage.reset(history, state)
    exchange = RecordingExchange(mesh, links=2).reserve(rows)
    pair = ProjectionPair(layer, mode=mode)
    dst = allocate(mesh, 3 * rows, 3072)
    result = []
    for i, x in enumerate(inputs):
        metadata = torch.zeros(1, 32, dtype=torch.int32)
        metadata[0, :3] = torch.tensor([int(positions[i]), i, 1])
        exchange.begin()
        src = upload_rows(mesh, x.repeat(rows, 1))
        run, normalized, update = pair.bind_wide(exchange, src, dst, rows, metadata=upload(mesh, metadata))
        run()
        projected = exchange.windows["projected"][0]
        result.append(snapshot(layer, normalized, projected, update, dst, prompt=True, lane=i))
    return combine(result)


def compare(label, baseline, candidate, gold, exact):
    print(label, flush=True)
    good = True
    for name, ref in baseline.items():
        actual = candidate[name]
        assert actual.shape == ref.shape == gold[name].shape
        diffs = (actual != ref).flatten(1).sum(1)
        delta = actual.float() - ref.float()
        rel = float(delta.norm() / ref.float().norm().clamp_min(1e-12))
        target = gold[name]
        scale = target.norm().clamp_min(1e-12)
        a = float((ref.float() - target).norm() / scale)
        b = float((actual.float() - target).norm() / scale)
        print(
            f"  {name} changed={diffs.tolist()} max={float(delta.abs().max()):.8g} rel={rel:.7g} fp32 B1={a:.7g} trial={b:.7g}",
            flush=True,
        )
        good &= a < 0.04 and b < 0.04
        if exact and name in ("normalized", "projected", "history"):
            good &= torch.equal(actual, ref)
            if history_format.enabled() and name in ("projected", "history"):
                # The power-of-two rescale is exact. Check the sign of zero too.
                good &= torch.equal(actual.view(torch.int32), ref.view(torch.int32))
    return good


@torch.inference_mode()
def check(mesh, ckpt, i, args):
    print("GDP alignment", i, args.positions, flush=True)
    folder = Path(os.environ["TT_METAL_HOME"]) / "models/autoports/nemochonk/reference/_local/short"
    saved = torch.load(folder / f"layer_{i:02d}.pt", weights_only=True, mmap=True)
    layer = Mixer(mesh, ckpt, i)

    def weight(name):
        return ckpt(f"layers.{i}.attention." + name)

    pos = torch.tensor(args.positions, dtype=torch.int32)
    projected, history, state, _, hist_out, state_out = fixtures(weight, saved["attention_input"], args.positions)

    def common(name):
        return saved[name][pos].flatten(1)[:, None, :].expand(-1, 4, -1)

    targets = {
        "normalized": common("attention_input"),
        "projected": projected.reshape(len(pos), 4, -1),
        "history": hist_out.reshape(len(pos), 4, -1),
        "state": state_tiles(state_out).reshape(len(pos), 4, -1),
        "update": common("attention_output"),
        "residual": common("post_attention"),
    }
    data = mesh, layer, saved["input"][pos], history, state, pos
    baseline = decode(*data, False, args.overlap)
    batch = decode(*data, True, args.overlap)
    good = compare("B16 vs B1", baseline, batch, targets, args.exact)
    for mode in args.mode:
        trial = prompt(*data, args.rows, mode)
        good &= compare(f"T{args.rows} mode {mode} vs B1", baseline, trial, targets, args.exact)
    assert good


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layers", nargs="+", type=int, default=[0])
    p.add_argument("--positions", nargs="+", type=int, default=[0, 17, 235, 511])
    p.add_argument("--mode", nargs="+", type=int, default=[2043, 212987])
    p.add_argument("--rows", type=int, choices=(128, 512, 2048), default=512)
    p.add_argument("--head-waves", action="store_true")
    p.add_argument("--overlap", action="store_true")
    p.add_argument("--exact", action="store_true", help="Require exact normalized input, projected values and history")
    p.add_argument(
        "--precise", action="store_true", help="Enable decode precision for prompt normalization and TP sums"
    )
    args = p.parse_args()
    if args.precise:
        Exchange.precise = True
    GDP.head_waves = args.head_waves
    assert 1 <= len(args.positions) <= 16 and min(args.positions) >= 0
    torch.set_num_threads(2)
    ckpt = Checkpoint(snapshot_path())
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        for i in args.layers:
            check(mesh, ckpt, i, args)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
