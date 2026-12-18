# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Prefill outcome table (REPORT.md "### 2. Prefill"): wall time, host enqueue, FPU util per case "L@start", then a
separate pass with a device sync after every op (parts; eager even when tracing).

  scripts/devjob.sh 900 LOG -- env GEMMA4_KV_DTYPE=bf16 [GEMMA4_PREFILL_TRACE=1] OUTJ=out.json REPS=2 \
      python -m models.autoports.google_gemma_4_12b_it.scripts.prefill_parts 128@0,512@0,512@32768,4096@0,32768@0

With GEMMA4_PREFILL_TRACE=1 the traced passes are captured first (warmup), so the timed runs replay. NOPARTS=1 skips
the synchronized pass.
"""
import json
import os
import sys
import time

import torch

import ttnn
from models.autoports.google_gemma_4_12b_it.tests.test_prefill import log, make_kv, open_dev, tile_mms
from models.autoports.google_gemma_4_12b_it.tt.prefill import Gemma4Prefill
from models.autoports.google_gemma_4_12b_it.tt.weights import Gemma4Config, Gemma4Weights

PART = dict(
    qkv_mm="matmuls",
    o_mm="matmuls",
    gate_up_mm="matmuls",
    down_mm="matmuls",
    lm_head_select="lm_head+final norm",
    sdpa_full="sdpa",
    sdpa_sliding="sdpa",
    kv_cast="kv_write",
    kv_fill="kv_write",
)


def main():
    cases = [(int(a), int(b)) for a, b in (c.split("@") for c in sys.argv[1].split(","))]
    reps = int(os.environ.get("REPS", "1"))
    dev = open_dev()
    cfg = Gemma4Config.from_snapshot()
    w = Gemma4Weights(dev, cfg)
    pre = Gemma4Prefill(dev, w, cfg)
    maxlen = max(L + s for L, s in cases) + 256
    ring = (cfg.window + pre.chunk + 256) if maxlen > 8192 else 0
    layout, tables, kv, bufs = make_kv(dev, cfg, cfg.n_layers, maxlen, ring=ring)
    log(f"KV dtype {kv[0][0].dtype}; traced {pre.tracer is not None}")
    if pre.tracer is not None:
        t0 = time.time()
        pre.warmup(kv, layout, capture_now=True)
        log(f"trace warmup {time.time() - t0:.1f}s")
    res = {}
    for L, s0 in cases:
        tokens = torch.randint(10, 200000, (1, s0 + L), dtype=torch.int32)
        if s0:  # fill the prefix once
            ttnn.deallocate(pre.forward(tokens[:, :s0], [0], [s0], tables, kv, layout))
        walls, hosts = [], []
        for r in range(reps + (1 if L <= 32768 else 0)):
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            lg = pre.forward(tokens, [s0], [s0 + L], tables, kv, layout)
            t1 = time.perf_counter()
            ttnn.synchronize_device(dev)
            t2 = time.perf_counter()
            ttnn.deallocate(lg)
            walls.append(t2 - t0)
            hosts.append(t1 - t0)
            log(f"  {L}@{s0} run {r}: {walls[-1]:.4f}s host {hosts[-1]:.4f}s")
        wall = min(walls[1:]) if len(walls) > 1 else walls[0]
        host = min(hosts[1:]) if len(hosts) > 1 else hosts[0]
        mm = tile_mms(cfg, L, start=s0)
        fl = {k: v * 32 / (110 * 1350e6) for k, v in mm.items()}
        ftot = sum(fl.values())
        r_ = dict(wall=wall, host_enqueue=host, fpu_floor=ftot, fpu_util=ftot / wall, walls=walls, hosts=hosts)
        log(f"RESULT {L}@{s0}: wall {wall:.4f}s host enqueue {host:.4f}s FPU floor {ftot:.3f}s util {ftot / wall:.3f}")
        if os.environ.get("NOPARTS") != "1":
            acc, last = {}, [None]

            def timer(name):
                ttnn.synchronize_device(dev)
                now = time.perf_counter()
                acc[name] = acc.get(name, 0.0) + now - last[0]
                last[0] = now

            pre.timer = timer
            ttnn.synchronize_device(dev)
            last[0] = time.perf_counter()
            t0 = last[0]
            lg = pre.forward(tokens, [s0], [s0 + L], tables, kv, layout)
            timer("lm_head_select")
            synced = time.perf_counter() - t0
            pre.timer = None
            ttnn.deallocate(lg)
            parts, pfl = {}, {}
            for k, v in acc.items():
                p = PART.get(k, "norms/eltwise")
                parts[p] = parts.get(p, 0) + v
                pfl[p] = pfl.get(p, 0) + fl.get("lm_head" if k == "lm_head_select" else k, 0)
            r_.update(synced_total=synced, parts={p: dict(s=v, floor_s=pfl[p]) for p, v in parts.items()}, ops=acc)
            log(f"RESULT   synced {synced:.3f}s")
            for p, v in sorted(parts.items(), key=lambda x: -x[1]):
                log(f"RESULT   {p:20s} {v:8.4f}s floor {pfl[p]:7.4f}s util {pfl[p] / v if v else 0:.3f}")
            for k, v in sorted(acc.items(), key=lambda x: -x[1]):
                log(f"RESULT     op {k:16s} {v * 1e3:8.2f} ms")
        res[f"{L}@{s0}"] = r_
        if os.environ.get("OUTJ"):
            json.dump(res, open(os.environ["OUTJ"], "w"), indent=1)
    if pre.tracer is not None:
        log(f"tracer stats {pre.tracer.stats}")
        pre.tracer.release()
    ttnn.close_device(dev)


if __name__ == "__main__":
    main()
