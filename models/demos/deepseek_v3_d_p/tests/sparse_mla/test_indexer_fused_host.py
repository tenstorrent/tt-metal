# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host cost of the indexer stem: indexer_fused against the chain of ops it replaces, untraced.

Same layer, inputs and meshes as test_indexer_fused_bench.test_indexer_stem. Per stem call, with the device idle at the
start (synchronized), it records:
  - dispatch: host time from each ttnn op's call to its return, per op in call order (the chain's 7 / 11 programs and
    the tensor bookkeeping around them, or the one indexer_fused call);
  - glue: the stem's host time not spent inside those ops (Python between them);
  - host: the stem call's host time, call to return;
  - e2e: call to the end of ttnn.synchronize_device (host dispatch plus whatever device time it does not hide);
  - burst: BURST stem calls back to back, then one synchronize, per call (steady eager throughput: host and device
    overlap).
Medians over ITERS calls after WARMUP, at every rows-per-SP-chip size of test_indexer_stem; a size the chain refuses
records the refusal. INDEXER_BENCH_LABEL names the build in the JSON file name (e.g. generic,
native).
"""

import json
import os
import statistics as st
import time

import pytest

import ttnn
from models.demos.deepseek_v3_d_p.tests.sparse_mla.test_indexer_fused_bench import (
    OUT,
    _case,
    _hold_clock,
    _params,
    _position_tensors,
    _sizes,
)

WARMUP = 5
ITERS = 50
BURST = 20
LABEL = os.environ.get("INDEXER_BENCH_LABEL", "build")

_TARGETS = [
    (lambda: ttnn.experimental, "matmul_reduce_scatter_prefill"),
    (lambda: ttnn.experimental, "high_bw_all_gather"),
    (lambda: ttnn.experimental, "nlp_create_qkv_heads"),
    (lambda: ttnn.experimental.deepseek_prefill, "rotary_embedding_indexed"),
    (lambda: ttnn.experimental.deepseek_prefill, "update_padded_kv_cache"),
    (lambda: ttnn, "linear"),
    (lambda: ttnn, "matmul"),
    (lambda: ttnn, "layer_norm"),
    (lambda: ttnn, "typecast"),
    (lambda: ttnn, "mesh_partition"),
    (lambda: ttnn, "to_memory_config"),
    (lambda: ttnn, "deallocate"),
]


class _Recorder:
    """Wraps the ttnn entry points the stems call; records (name, host seconds) per call, outermost calls only."""

    def __init__(self):
        self.calls, self.depth, self.saved = [], 0, []

    def _wrap(self, name, fn):
        def wrapped(*args, **kwargs):
            if self.depth:
                return fn(*args, **kwargs)
            self.depth += 1
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                self.calls.append((name, time.perf_counter() - t0))
                self.depth -= 1

        return wrapped

    def __enter__(self):
        for owner, attr in _TARGETS + [(lambda: ttnn.experimental, "indexer_fused")]:
            mod = owner()
            fn = getattr(mod, attr, None)
            if fn is not None:
                self.saved.append((mod, attr, fn))
                setattr(mod, attr, self._wrap(attr, fn))
        return self

    def __exit__(self, *exc):
        for mod, attr, fn in reversed(self.saved):
            setattr(mod, attr, fn)


def _us(seconds):
    return seconds * 1e6


def _measure(mesh, stem, args):
    def call():
        q, w = stem(*args)
        ttnn.deallocate(q)
        ttnn.deallocate(w)

    for _ in range(WARMUP):
        call()
    ttnn.synchronize_device(mesh)

    host, e2e, per_call = [], [], []
    with _Recorder() as rec:
        for _ in range(ITERS):
            ttnn.synchronize_device(mesh)
            rec.calls.clear()
            t0 = time.perf_counter()
            q, w = stem(*args)
            t1 = time.perf_counter()
            ttnn.synchronize_device(mesh)
            t2 = time.perf_counter()
            calls = list(rec.calls)
            ttnn.deallocate(q)
            ttnn.deallocate(w)
            host.append(t1 - t0)
            e2e.append(t2 - t0)
            per_call.append(calls)

    names = [n for n, _ in per_call[0]]
    assert all([n for n, _ in c] == names for c in per_call), "the stem's op sequence changed between calls"
    ops = [
        {"op": n, "dispatch_us": _us(st.median(c[i][1] for c in per_call))}
        for i, n in enumerate(names)
        if n != "deallocate"
    ]
    dealloc = [st.median(sum(d for n, d in c if n == "deallocate") for c in per_call)]
    in_ops = [sum(d for _, d in c) for c in per_call]

    ttnn.synchronize_device(mesh)
    t0 = time.perf_counter()
    for _ in range(BURST):
        call()
    ttnn.synchronize_device(mesh)
    burst = (time.perf_counter() - t0) / BURST

    return {
        "ops": ops,
        "programs": sum(1 for o in ops if o["op"] not in ("to_memory_config", "mesh_partition")),
        "dispatch_sum_us": sum(o["dispatch_us"] for o in ops),
        "deallocate_us": _us(dealloc[0]),
        "glue_us": _us(st.median(h - s for h, s in zip(host, in_ops))),
        "host_us": _us(st.median(host)),
        "host_p10_p90_us": [_us(sorted(host)[ITERS // 10]), _us(sorted(host)[ITERS * 9 // 10])],
        "e2e_us": _us(st.median(e2e)),
        "e2e_p10_p90_us": [_us(sorted(e2e)[ITERS // 10]), _us(sorted(e2e)[ITERS * 9 // 10])],
        "burst_per_call_us": _us(burst),
    }


@pytest.mark.timeout(0)
@pytest.mark.parametrize(
    "mesh_device, device_params, variant, rows",
    _params(("1x4", "2x2", "8x4"), sweep=True),
    indirect=["mesh_device", "device_params", "variant"],
)
def test_indexer_host(request, mesh_device, device_params, variant, rows, config_only):
    case = _case(mesh_device, device_params, variant, config_only, rows)
    clock = _hold_clock(request, variant)
    mla, idx = case.mla, case.mla._indexer
    qr = mla._q_a_norm_rows(mla._q_a_latent_tp_rows(case.x))
    chunk, cache = _sizes(mesh_device, rows)
    start, end = cache, cache + chunk
    meta = _position_tensors(mesh_device, (0, start, end))
    args = (
        case.x,
        qr,
        True,
        case.x.shape[2],
        start,
        case.rope,
        0,
        case.cache_layer_idx,
        case.index_kv_cache,
        end,
        meta,
    )

    mesh = "x".join(map(str, mesh_device.shape))
    result = {
        "variant": variant.name,
        "mesh": mesh,
        "build": LABEL,
        "host_clock": clock.status,
        "rows_per_sp_chip": rows,
        "chunk": chunk,
        "cache": cache,
        "iters": ITERS,
        "burst": BURST,
    }
    for name, stem in (("chain", idx._chain_stem), ("fused", idx._fused_stem)):
        try:
            result[name] = _measure(mesh_device, stem, args)
        except RuntimeError as e:
            assert name == "chain", e
            result["chain_refused"] = str(e).split("\n")[0]
            print(f"\n{variant.name} chain refused at {rows} rows: {result['chain_refused']}")
            continue
        print(f"\n{variant.name} {mesh} {LABEL} {name}: {json.dumps(result[name])}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"host_{mesh}_{variant.name}_{rows}_{LABEL}.json").write_text(json.dumps(result, indent=1))
