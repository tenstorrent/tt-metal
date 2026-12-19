# SPDX-License-Identifier: Apache-2.0
"""Inspect long GDP state on an isolated prompt layer or a live teacher request."""

import argparse
import time
from pathlib import Path

import torch

import ttnn

from ...reference.fp32 import Checkpoint, snapshot_path
from ..dispatch import DEFAULT_RING_KIB, worker_l1_size
from ..mixer import Mixer
from ..prefill import Prefill
from ..runtime import Runtime
from . import history as history_format
from .cases import state_tiles
from .connection import Exchange
from .mixer import ProjectionPair, allocate


def lanes(tensor, lane, width):
    """Concatenate six local heads per rank at a single physical slot."""
    shards = []
    for t in ttnn.get_device_tensors(tensor):
        data = ttnn.to_torch(t)
        if width == 2112:
            data = history_format.unpack(data)
        shards.append(data.float().reshape(-1, 6, width)[lane])
    return torch.cat(shards)


def relative(actual, expected):
    if not torch.isfinite(actual).all():
        raise FloatingPointError("Nonfinite GDP carry")
    return float((actual - expected).norm() / expected.norm().clamp_min(1e-12))


def report(path, cache, lane, *, update=None):
    ref = torch.load(path, map_location="cpu", weights_only=True)
    state = lanes(cache[1], lane, 8192)
    history = lanes(cache[0], lane, 2112)
    expected = state_tiles(ref["state"]).reshape(24, 8192)
    head = (state - expected).norm(dim=1) / expected.norm(dim=1).clamp_min(1e-12)
    metrics = dict(
        state=relative(state, expected),
        history=relative(history, ref["history"].reshape(24, 2112)),
        worst_head=int(head.argmax()),
        head_error=float(head.max()),
    )
    if update is not None:
        metrics["update"] = relative(update, ref["update"])
    print(
        "GDP carry",
        "isolated" if update is not None else "teacher",
        path.parent.name,
        path.stem,
        "lane",
        lane,
        metrics,
        flush=True,
    )


class Observer:
    """Optional diagnostics for an actual request. Missing checkpoints are skipped."""

    def __init__(self, directory, tokens):
        ids = torch.load(directory / "tokens.pt", map_location="cpu", weights_only=True)
        if not torch.equal(tokens, ids):
            raise ValueError("GDP state probes and teacher must use the same token sequence")
        # reference/carry.py stores layer_NN/<consumed tokens>.pt, with FP32
        # state [24,128,64] and history [24,3,704]. Only available layers
        # at reached boundaries are read. All other steps require no device I/O.
        self.paths = {}
        for path in sorted(directory.glob("layer_*/*.pt")):
            self.paths.setdefault(int(path.stem), []).append(path)

    def at(self, model, end):
        if end not in self.paths:
            return
        model.generator.runtime.sync()
        lane = model.generator.lanes[0]
        for path in self.paths[end]:
            layer = int(path.parent.name.split("_")[-1])
            report(path, model.cache[layer], lane)


@torch.inference_mode()
def isolated(mesh, ckpt, root, tokens, layer_id, ends, mode, rows):
    directory = root / f"layer_{layer_id:02d}"
    if not ends:
        ends = sorted(int(p.stem) for p in directory.glob("*.pt"))
    assert ends and ends == sorted(set(ends)) and 0 < ends[0] <= ends[-1] <= len(tokens)
    if layer_id:
        n = ends[-1] * 3 * 3072
        file = directory / "input.bf16"
        if file.stat().st_size < n * 2:
            raise ValueError(f"Missing BF16 residuals at {ends[-1]} in {file}")
        residual = torch.from_file(str(file), size=n, dtype=torch.bfloat16).reshape(-1, 3, 3072)
    else:
        embedding = ckpt.raw("tok_embeddings.weight")
    layer = Mixer(mesh, ckpt, layer_id)
    exchange = Exchange(mesh, links=2).reserve(rows)
    pair = ProjectionPair(layer, mode=mode)
    rt = Runtime(mesh, sampler=False)
    meta = rt.zeros(1, 32)
    src, dst = (allocate(mesh, 3 * rows, 3072) for _ in range(2))
    host = torch.empty((rows, 3, 3072), dtype=torch.bfloat16)
    word = torch.zeros(1, 32, dtype=torch.int32)

    def load(start, count):
        if layer_id:
            host[:count] = residual[start : start + count]
        else:
            host[:count] = embedding[tokens[start : start + count]][:, None]
        host[count:].zero_()
        word[0, 0], word[0, 2] = start, count
        rt.put(src, host.flatten(0, 1))
        rt.put(meta, word)

    run, _, update = pair.bind_wide(exchange, src, dst, rows, metadata=meta)
    load(0, min(rows, ends[0]))
    run()
    rt.sync()
    trace = rt.capture(run)
    start = 0
    t0 = time.monotonic()
    try:
        for end in ends:
            while start < end:
                count = min(rows, end - start)
                load(start, count)
                rt.replay(trace)
                # Finish all uploads before reusing the host buffers.
                rt.sync()
                start += count
                if start % 65536 == 0:
                    print("layer", layer_id, "rows", start, "elapsed", round(time.monotonic() - t0, 2), flush=True)
            values = [ttnn.to_torch(t).reshape(-1, 3072)[count - 1].float() for t in ttnn.get_device_tensors(update)]
            assert all(torch.equal(v, values[0]) for v in values[1:])
            report(directory / f"{end}.pt", (layer.stage.history, layer.stage.state), 0, update=values[0])
    finally:
        rt.release(trace)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--layers", type=int, nargs="+", default=[23, 0])
    p.add_argument("--ends", type=int, nargs="+")
    p.add_argument("--mode", type=int, default=Prefill.gdp_mode)
    p.add_argument("--rows", type=int, choices=(128, 512, 2048), default=2048)
    p.add_argument("--precise", action="store_true")
    args = p.parse_args()
    if args.precise:
        Exchange.precise = True
    torch.set_num_threads(2)
    tokens = torch.load(args.directory / "tokens.pt", weights_only=True)
    ckpt = Checkpoint(snapshot_path())
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 4),
        trace_region_size=64000000,
        l1_small_size=24576,
        worker_l1_size=worker_l1_size(DEFAULT_RING_KIB),
    )
    try:
        for layer in args.layers:
            isolated(mesh, ckpt, args.directory, tokens, layer, args.ends, args.mode, args.rows)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
