# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Prefill hyper-connections alone on the Galaxy, timed with host timers (no device profiler: at 4096 tokens per
row its host buffers grow past 250 GB): the real Flash-Next dims (4 streams x 2560, rank 320), random weights.

One layer runs two hyper-connections: attention (block output y in fp32, as the GDN returns it) and MoE (y in bf16),
each forward_pre then forward_post. For each --tokens N (rows per chip) it prints
- the layer's wall time (median of --reps, synchronized), and per 4 layers and per 48,
- each top-level TT-NN op of the layer timed alone, with its host part (until the call returned) (synchronize before and after: device time plus a fixed ~0.3 ms
  of dispatch and synchronization, so compare across --tokens: what grows with N is device work), by op and input
  shape, slowest first. Pipelined, the layer's 59 ops cost ~0.12 ms each at small N (2026-11-25: 7.3 ms per layer at
  1024 and 2048 rows, 12.8 ms at 4096).
Writes the numbers to --out/hc_prefill_timing.json.

    python models/demos/qwen38_flash_next/perf/hc_prefill_timing.py --tokens 4096 --out generated/hc_prefill_timing
"""

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch

import ttnn
from models.demos.qwen38_flash_next.perf.bench import close_mesh, open_mesh
from models.demos.qwen38_flash_next.perf.instrument import HOST_ONLY_OPS
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import to_rows
from models.demos.qwen38_flash_next.tt.hyper_connection import HyperConnection

STREAM_SCALES = (0.5, 1.0, 2.0, 4.0)


def _hc(mesh, cfg, seed, fused):
    torch.manual_seed(seed)
    return HyperConnection(
        mesh,
        cfg.hidden_size,
        cfg.hc_count,
        cfg.hc_lowrank,
        ref.state_dict(ref.hyper_connection(cfg)),
        eps=cfg.rms_norm_eps,
        fused=fused,
        fused_prefill=fused,
    )


def _inputs(mesh, cfg, tokens, seed):
    rows = mesh.shape[0]
    g = torch.Generator().manual_seed(seed)
    scales = torch.tensor(STREAM_SCALES).repeat_interleave(cfg.hidden_size)
    h = (torch.randn(rows, 1, tokens, cfg.hc_count * cfg.hidden_size, generator=g) * scales).to(torch.bfloat16)
    y = torch.randn(rows, 1, tokens, cfg.hidden_size, generator=g)
    return to_rows(mesh, h), to_rows(mesh, y, dtype=ttnn.float32), to_rows(mesh, y.to(torch.bfloat16))


def _layer(attn_hc, mlp_hc, h, y_fp32, y_bf16):
    """One decoder layer's hyper-connections; the blocks themselves are left out (y stands for their output)."""
    _, gains = attn_hc.forward_pre(h)
    h1 = attn_hc.forward_post(h, y_fp32, gains)
    _, gains = mlp_hc.forward_pre(h1)
    h2 = mlp_hc.forward_post(h1, y_bf16, gains)
    for t in (h1, h2):
        ttnn.deallocate(t)


class OpTimer:
    """While installed, every top-level TT-NN op runs alone between two device synchronizations; its wall time is
    recorded by (op name, shape of its first tensor argument)."""

    def __init__(self, mesh):
        self.mesh = mesh
        self.times = defaultdict(list)
        self.host = defaultdict(list)  # until the op returned, before the synchronization
        self._depth = 0
        self._originals = []

    def __enter__(self):
        import ttnn.decorators as decorators

        timer = self
        for cls in (decorators.FastOperation, decorators.Operation):
            original = cls.__call__
            self._originals.append((cls, original))

            def wrapped(op, *args, _original=original, **kwargs):
                if timer._depth or op.python_fully_qualified_name in HOST_ONLY_OPS:
                    return _original(op, *args, **kwargs)
                shape = next((tuple(a.shape) for a in args if isinstance(a, ttnn.Tensor)), None)
                if shape is None:
                    lists = (a for a in args if isinstance(a, (list, tuple)) and a and isinstance(a[0], ttnn.Tensor))
                    shape = next((tuple(a[0].shape) for a in lists), ())  # concat: its first input
                ttnn.synchronize_device(timer.mesh)
                timer._depth += 1
                key = (op.python_fully_qualified_name, shape)
                t0 = time.perf_counter()
                try:
                    result = _original(op, *args, **kwargs)
                    timer.host[key].append(time.perf_counter() - t0)  # returned: the host's part of the launch
                    return result
                finally:
                    ttnn.synchronize_device(timer.mesh)
                    timer.times[key].append(time.perf_counter() - t0)
                    timer._depth -= 1

            cls.__call__ = wrapped
        return self

    def __exit__(self, *exc):
        for cls, original in self._originals:
            cls.__call__ = original
        return False


def measure(mesh, cfg, tokens, reps, fused):
    attn_hc, mlp_hc = _hc(mesh, cfg, 1, fused), _hc(mesh, cfg, 2, fused)
    h, y_fp32, y_bf16 = _inputs(mesh, cfg, tokens, seed=3)
    _layer(attn_hc, mlp_hc, h, y_fp32, y_bf16)  # compile
    ttnn.synchronize_device(mesh)
    walls = []
    for _ in range(reps):
        t0 = time.perf_counter()
        _layer(attn_hc, mlp_hc, h, y_fp32, y_bf16)
        ttnn.synchronize_device(mesh)
        walls.append(time.perf_counter() - t0)
    with OpTimer(mesh) as timer:
        for _ in range(reps):
            _layer(attn_hc, mlp_hc, h, y_fp32, y_bf16)
    # Per layer: an op called k times per layer appears k * reps times.
    ops = []
    for (name, shape), ts in timer.times.items():
        calls = len(ts) // reps
        ops.append(
            {
                "op": name.removeprefix("ttnn."),
                "shape": "x".join(map(str, shape[-2:])),
                "calls": calls,
                "ms": statistics.median(ts) * calls * 1e3,
                "host_ms": statistics.median(timer.host[(name, shape)]) * calls * 1e3,
            }
        )
    ops.sort(key=lambda o: -o["ms"])
    layer_ms = statistics.median(walls) * 1e3
    return {"tokens": tokens, "fused": fused, "layer_ms": layer_ms, "walls_ms": [w * 1e3 for w in walls], "ops": ops}


def report(r):
    ms = r["layer_ms"]
    op_sum = sum(o["ms"] for o in r["ops"])
    print(f"\nN={r['tokens']} rows per chip, fused={r['fused']}")
    print(f"  layer (2 hyper-connections): {ms:.2f} ms; per 4 layers {4 * ms:.1f} ms; per 48 layers {48 * ms:.0f} ms")
    print(f"  ops timed alone (sum {op_sum:.2f} ms per layer, {4 * op_sum:.1f} per 4 layers):")
    print(f"  {'op':<28}{'input':>14}{'calls':>7}{'ms/layer':>10}{'host ms':>9}{'ms/4 layers':>13}{'share':>8}")
    for o in r["ops"]:
        share = 100 * o["ms"] / op_sum if op_sum else 0
        print(
            f"  {o['op']:<28}{o['shape']:>14}{o['calls']:>7}{o['ms']:>10.2f}{o['host_ms']:>9.2f}{4 * o['ms']:>13.2f}"
            f"{share:>7.1f}%"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokens", type=int, nargs="+", default=[4096], help="rows per chip (the prefill length per row)")
    p.add_argument("--reps", type=int, default=5)
    p.add_argument(
        "--fused", action="store_true", help="the fused programs where they take the shape (prefill: the write)"
    )
    p.add_argument("--out", default="generated/hc_prefill_timing")
    a = p.parse_args()
    cfg = ref.text_config()
    mesh = open_mesh()
    try:
        results = [measure(mesh, cfg, n, a.reps, a.fused) for n in a.tokens]
    finally:
        close_mesh(mesh)
    for r in results:
        report(r)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "hc_prefill_timing.json").write_text(json.dumps(results, indent=2))
    print(f"\nwritten: {out / 'hc_prefill_timing.json'}")


if __name__ == "__main__":
    main()
