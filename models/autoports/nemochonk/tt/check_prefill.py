# SPDX-License-Identifier: Apache-2.0
"""Cross-check prompt replay, continuation and last-token logits against fp32."""

import argparse
import time
from pathlib import Path

import torch

import ttnn

from ..reference.fp32 import Checkpoint, snapshot_path
from .dispatch import ring_option, worker_l1_size
from .model import Model
from .prefill import Prefill
from .runtime import Runtime


def test(mesh, args):
    def load(name):
        return torch.load(args.folder / f"{name}.pt", weights_only=True, mmap=True)

    data = load("tokens")["input_ids"]
    ref = load("logits")["logits"]
    ckpt = Checkpoint(snapshot_path())
    if args.prefix_layers:
        ckpt.config["hybrid_layer_pattern"] = ckpt.config["hybrid_layer_pattern"][:7]
    expected = load("layer_05" if args.prefix_layers else "layer_70")["output"]
    m = Model(mesh, ckpt, args.capacity, 1024, cache_dir=args.cache)
    cache = m.allocate_kv_cache(33, 32)
    rt = Runtime(mesh)
    table = torch.arange(32, 0, -1, dtype=torch.int32)[None]
    # Reserve decode workspaces as they will be resident at serving time.
    tokens = rt.zeros(1, 32, unsigned=True)
    pos = rt.zeros(1, 32)
    ids = rt.zeros(1, 32)
    bindings = []
    for batch in {1, m.bucket}:
        bindings.append(m.bind_decode(cache, tokens, pos, rt.zeros(batch, 32), ids, batch))
    print("L1 free", ttnn.get_memory_view(mesh, ttnn.BufferType.L1).total_bytes_free_per_bank, flush=True)
    m.warmup_prefill(cache)
    m.capture_prefill()
    try:
        if args.profile:
            profile(m, rt, data, table, args.profile)
        cold = {}
        for lengths in ((128, 128, 128, 128), (17, 111, 1, 127), (256, 256), (512,)):
            start = 0
            for n in lengths:
                begin = time.perf_counter_ns()
                logits = m.prefill(cache, [data[start : start + n]], [start], table, [args.capacity - 1], [True])
                rt.sync()
                elapsed = (time.perf_counter_ns() - begin) * 1e-6
                h, _ = rt.read(logits, tokens=False, asynchronous=False)
                y = rt.to_host(h, tokens=False, count=1).float().flatten()
                end = start + n
                target = ref[end - 1]
                kl = torch.nn.functional.kl_div(y.log_softmax(0), target.softmax(0), reduction="sum")
                print(
                    "chunk",
                    start,
                    n,
                    f"{elapsed:.4f} ms",
                    "top",
                    y.argmax().item(),
                    target.argmax().item(),
                    "kl",
                    float(kl),
                    flush=True,
                )
                assert torch.isfinite(y).all()
                if n > 4:
                    residual = ttnn.to_torch(ttnn.get_device_tensors(m.prompt.last)[0]).view(-1, 3, 3072).float()
                    count = (n - 1) % m.prompt.sizes[-1] + 1
                    gold = expected[end - count : end]
                    rel = (residual[:count] - gold).norm() / gold.norm()
                    print("residual", rel.item(), flush=True)
                    if args.prefix_layers:
                        assert rel < 0.04
                if not args.prefix_layers:
                    assert kl < 0.1
                if end in cold:
                    print(
                        "repeat logits", end, torch.equal(y, cold[end]), (y - cold[end]).abs().max().item(), flush=True
                    )
                    if n in (256, 512):
                        assert torch.equal(y, cold[end])
                else:
                    cold[end] = y
                start = end
    finally:
        m.release_prefill()


def profile(m, rt, data, table, steps):
    # Each program is replayed on real inputs. Position zero clears GDP
    # history, page insertions are idempotent and the scratch never aliases
    # either residual consumed by the same (possibly shortcut) sublayer.
    prompt = m.prompt
    rt.put(prompt.table, table)
    for n, run in prompt.bindings.items():
        prompt.inputs(data[:n], 0, 0)
        kinds = "I" + m.pattern + "O"
        samples = {}
        for i, (kind, op) in enumerate(zip(kinds, (*run.programs, prompt.head), strict=True)):
            trace = rt.capture(op)
            try:
                rt.replay(trace)
                rt.sync()
                begin = time.perf_counter_ns()
                for _ in range(steps):
                    rt.replay(trace)
                rt.sync()
                elapsed = (time.perf_counter_ns() - begin) * 1e-6 / steps
                samples.setdefault(kind, []).append(elapsed)
                print("program", n, i - 1, kind, round(elapsed, 4), flush=True)
            finally:
                rt.release(trace)
        for kind, values in samples.items():
            print(
                "part",
                n,
                kind,
                len(values),
                "total_ms",
                round(sum(values), 4),
                "mean_ms",
                round(sum(values) / len(values), 4),
                flush=True,
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--capacity", type=int, default=16)
    p.add_argument("--prefix-layers", action="store_true")
    p.add_argument("--sizes", type=int, nargs="+", default=Prefill.buckets)
    p.add_argument("--mode", type=int, default=Prefill.gdp_mode)
    p.add_argument("--profile", type=int, default=0)
    ring_option(p)
    args = p.parse_args()
    Prefill.buckets = tuple(args.sizes)
    Prefill.gdp_mode = args.mode
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 4),
        trace_region_size=256000000,
        l1_small_size=24576,
        worker_l1_size=worker_l1_size(args.ring_kib),
    )
    try:
        test(mesh, args)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
