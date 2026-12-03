# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""S512 prefill latency harness for pplx-embed-v2-context-0.6b (text path, task "query", one device).

Per (shape, path) it builds the inputs of prefill_common.make_features, runs one eager forward
(compiles kernels, uploads weights), captures the forward in a trace exactly like perf.py
(PplxContextualModelTT.forward: embedding, 12 layers, final norm, pooling, projection, int8),
checks the replayed output equals the eager output bit for bit, then times trace replays:

  burst      W warmup replays, then N replays, each `execute_trace(blocking=True)` timed with
             perf_counter on the host (perf.py's loop); reports median, min, max, mean.
  sustained  (--sustained R, optional) R back-to-back non-blocking replays in windows of
             --window replays, one synchronize per window; reports per-replay ms of each window
             (median, first, last). Run after the burst loop of the same shape.

The device is opened once for all shapes; the model is built once (weights load on first forward).
Results go to a JSON file (--out). Shapes: b8/b16/b32 at S512, paths "full" (all rows 512 valid
tokens, unmasked) and "padded" (fixed seeded lengths in [64, 512], masked).

Profile mode (--profile SHAPE_ID): no trace. One eager warmup forward, then one forward between the
Tracy signposts "start" / "stop", with nested signposts "<site>_begin" / "<site>_end" around each
model call site (set from this file, the model code is unchanged). The device opens with a 104 KiB
kernel config buffer (default ~69 KiB; the extra comes out of worker L1): with profiler zones
compiled in, chunk_gated_delta_rule's kernels exceed the default buffer. Run it under Tracy:

  python -m tracy -p -r -v --no-web-server -t <port> \
      models/demos/pplx_embed_v2_context/tests/perf/bench_prefill.py --profile b32_s512_full

Examples (tt-metal root, env sourced):

  python models/demos/pplx_embed_v2_context/tests/perf/bench_prefill.py --out /tmp/r.json
  python models/demos/pplx_embed_v2_context/tests/perf/bench_prefill.py --shapes b32_s512_full \
      --sustained 300 --out /tmp/s.json
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

import ttnn
from models.demos.pplx_embed_v2_context.tests.perf.prefill_common import (
    BATCH_SIZES,
    PATHS,
    SEQ_LEN,
    TRACE_REGION_SIZE,
    build_model,
    make_features,
    open_device,
    padded_lengths,
    shape_id,
)

ALL_SHAPES = [shape_id(b, p) for b in BATCH_SIZES for p in PATHS]


def parse_shape(sid: str) -> tuple[int, str]:
    b, s, path = sid.split("_")
    if s != f"s{SEQ_LEN}" or not b.startswith("b"):
        raise ValueError(f"bad shape id {sid!r}; expected e.g. b32_s512_full")
    return int(b[1:]), path


def summarize(times_ms: list[float]) -> dict:
    return {
        "n": len(times_ms),
        "median_ms": statistics.median(times_ms),
        "min_ms": min(times_ms),
        "max_ms": max(times_ms),
        "mean_ms": statistics.fmean(times_ms),
        "spread_pct": 100.0 * (max(times_ms) - min(times_ms)) / statistics.median(times_ms),
        "samples_ms": times_ms,
    }


def time_shape(device, model, batch: int, path: str, n: int, warmup: int, sustained: int, window: int) -> dict:
    feats = make_features(batch, path)
    inputs = model.prepare(feats, task="query")

    eager = model(inputs)
    ttnn.synchronize_device(device)
    eager_torch = ttnn.to_torch(eager)
    ttnn.deallocate(eager)

    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    output = model(inputs)
    ttnn.end_trace_capture(device, trace_id, cq_id=0)
    ttnn.synchronize_device(device)
    result = {"shape": shape_id(batch, path), "batch": batch, "seq": SEQ_LEN, "path": path}
    if path == "padded":
        result["lengths"] = padded_lengths(batch)
    try:
        ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
        if not torch.equal(ttnn.to_torch(output), eager_torch):
            raise AssertionError(f"{result['shape']}: traced output differs from the eager output")
        result["trace_equals_eager"] = True

        for _ in range(warmup):
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
            times.append((time.perf_counter() - t0) * 1000.0)
        result["burst"] = summarize(times)
        result["burst"]["warmup"] = warmup
        result["tokens_per_s"] = batch * SEQ_LEN / (result["burst"]["median_ms"] / 1000.0)

        if sustained:
            windows = []
            for _ in range(max(1, sustained // window)):
                t0 = time.perf_counter()
                for _ in range(window):
                    ttnn.execute_trace(device, trace_id, cq_id=0, blocking=False)
                ttnn.synchronize_device(device)
                windows.append((time.perf_counter() - t0) * 1000.0 / window)
            result["sustained"] = {
                "replays": len(windows) * window,
                "window": window,
                "median_ms": statistics.median(windows),
                "first_window_ms": windows[0],
                "last_window_ms": windows[-1],
                "min_ms": min(windows),
                "max_ms": max(windows),
                "windows_ms": windows,
            }
            # a burst window right after the sustained run (hot), same loop as above
            hot = []
            for _ in range(n):
                t0 = time.perf_counter()
                ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
                hot.append((time.perf_counter() - t0) * 1000.0)
            result["burst_after_sustained"] = summarize(hot)
    finally:
        ttnn.release_trace(device, trace_id)
        ttnn.deallocate(output)
        inputs.deallocate()
    return result


# ---- profile mode ------------------------------------------------------------------------------
class _Signposted:
    """Calls the wrapped callable between Tracy signposts '<name>_begin' / '<name>_end'."""

    def __init__(self, inner, name):
        self._inner = inner
        self._name = name

    def __call__(self, *args, **kwargs):
        from tracy import signpost

        signpost(f"{self._name}_begin")
        out = self._inner(*args, **kwargs)
        signpost(f"{self._name}_end")
        return out

    def __getattr__(self, attr):
        return getattr(self._inner, attr)


def install_signposts(model) -> None:
    """Wrap model call sites (instance attributes only; classes and model files are untouched)."""
    tm = model.text_model
    model.rope = _Signposted(model.rope, "rope")
    tm.embedding = _Signposted(tm.embedding, "embed")
    for i, layer in enumerate(tm.layers):
        kind = "gdn" if layer.layer_type == "linear_attention" else "attn"
        tag = f"L{i:02d}.{kind}"
        mixer = layer.mixer
        if kind == "gdn":
            mixer.causal_conv_silu = _Signposted(mixer.causal_conv_silu, f"{tag}.conv")
        else:
            mixer._attention_matmul = _Signposted(mixer._attention_matmul, f"{tag}.core")
        layer.input_norm = _Signposted(layer.input_norm, f"{tag}.input_norm")
        layer.mixer = _Signposted(mixer, f"{tag}.mixer")
        layer.post_norm = _Signposted(layer.post_norm, f"{tag}.post_norm")
        layer.mlp = _Signposted(layer.mlp, f"{tag}.mlp")
    tm.norm = _Signposted(tm.norm, "final_norm")
    head = model.head
    head.pool = _Signposted(head.pool, "head.pool")
    head.project = _Signposted(head.project, "head.project")
    head.quantize = _Signposted(head.quantize, "head.quantize")


def profile_shape(device, model, batch: int, path: str) -> None:
    from tracy import signpost

    inputs = model.prepare(make_features(batch, path), task="query")
    warm = model(inputs)  # compile + weight upload, outside the profiled region
    ttnn.synchronize_device(device)
    ttnn.deallocate(warm)
    ttnn.ReadDeviceProfiler(device)  # drain the warmup's device records before the profiled forward
    install_signposts(model)
    signpost("start")
    out = model(inputs)
    ttnn.synchronize_device(device)
    signpost("stop")
    ttnn.ReadDeviceProfiler(device)
    ttnn.deallocate(out)
    inputs.deallocate()


# ---- main --------------------------------------------------------------------------------------
def git_rev() -> str:
    try:
        root = Path(__file__).resolve().parents[5]
        sha = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.call(["git", "-C", str(root), "diff", "--quiet", "--", "models/demos/pplx_embed_v2_context"])
        return sha + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="default", help="named PrecisionConfig (prefill_common.CONFIGS)")
    ap.add_argument("--shapes", default=",".join(ALL_SHAPES), help="comma list of shape ids")
    ap.add_argument("--n", type=int, default=20, help="timed trace replays per shape")
    ap.add_argument("--warmup", type=int, default=5, help="untimed trace replays before timing")
    ap.add_argument("--sustained", type=int, default=0, help="back-to-back replays after the burst loop (0 = off)")
    ap.add_argument("--window", type=int, default=20, help="replays per sustained window")
    ap.add_argument("--out", type=Path, help="JSON result file")
    ap.add_argument("--profile", metavar="SHAPE_ID", help="profile mode: one signposted forward of this shape")
    args = ap.parse_args(argv)

    device = open_device(TRACE_REGION_SIZE) if not args.profile else open_device(0, kernel_config_bytes=104 * 1024)
    try:
        model = build_model(device, args.config)
        if args.profile:
            profile_shape(device, model, *parse_shape(args.profile))
            return 0
        results = []
        for sid in args.shapes.split(","):
            batch, path = parse_shape(sid)
            r = time_shape(device, model, batch, path, args.n, args.warmup, args.sustained, args.window)
            b = r["burst"]
            line = (
                f"RESULT {r['shape']} config={args.config} median={b['median_ms']:.3f} ms "
                f"min={b['min_ms']:.3f} max={b['max_ms']:.3f} spread={b['spread_pct']:.2f}% n={b['n']} "
                f"tok/s={r['tokens_per_s']:.0f}"
            )
            if "sustained" in r:
                s = r["sustained"]
                line += (
                    f" | sustained median={s['median_ms']:.3f} first={s['first_window_ms']:.3f} "
                    f"last={s['last_window_ms']:.3f} replays={s['replays']} "
                    f"| hot burst median={r['burst_after_sustained']['median_ms']:.3f}"
                )
            print(line, flush=True)
            results.append(r)
    finally:
        ttnn.close_device(device)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "harness": "bench_prefill.py",
            "argv": sys.argv,
            "config": args.config,
            "commit": git_rev(),
            "host": platform.node(),
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        args.out.write_text(json.dumps({"meta": meta, "results": results}, indent=1))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
