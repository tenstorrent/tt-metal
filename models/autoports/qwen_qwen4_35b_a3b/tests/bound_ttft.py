#!/usr/bin/env python3
"""Bound for a traced short prefill: for T in --lengths (warm, programs cached) measure
  wall      : P.prefill wall time (ends with the logits readback)
  ops       : ttnn calls per prefill (count only, no sync), host->device uploads, device->host readbacks
  route     : wall time inside the per-layer MoE routing readback (P.chip0: device drain + read)
  replay    : wall with the routing readback replaced by the ids of the previous run (no mid-prefill sync)
  enqueue   : in replay mode, host time until the final logits readback starts (= host dispatch of the whole prefill)
  drain     : replay wall - enqueue (device work left when the host is done)
Run through tools/devjob.sh: python -u tests/bound_ttft.py [--lengths 1,128,512]"""
import argparse
import json
import os
import sys
import time
from collections import Counter

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tt"))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))
sys.path.insert(0, os.path.join(HERE, ".."))

from prefill import Qwen4Prefill, Qwen4State  # noqa: E402
from tt.fused.common import open_q4_mesh  # noqa: E402
from weights import Qwen4Weights  # noqa: E402

import ttnn  # noqa: E402

GOLD = "/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/long2304.pt"
CNT = Counter()
MARK = {}


def count_wrap(mod, prefix):
    for n in dir(mod):
        if n.startswith("_") or n[0].isupper():
            continue
        try:
            f = getattr(mod, n)
        except Exception:
            continue
        if not callable(f) or isinstance(f, type) or getattr(f, "_cnt", False):
            continue

        def mk(f, key):
            def g(*a, **k):
                CNT[key] += 1
                if key == "to_torch" and "t_first_read" not in MARK:
                    MARK["t_first_read"] = time.perf_counter()
                return f(*a, **k)

            g._cnt = True
            return g

        try:
            setattr(mod, n, mk(f, prefix + n))
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", default="1,128,512")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    lengths = [int(x) for x in a.lengths.split(",")]
    base = torch.load(GOLD)["tokens"].tolist()
    md = open_q4_mesh()
    res = {}
    try:
        W = Qwen4Weights(md)
        W.load_all()
        mb = 64
        st = Qwen4State(md, W.cfg, num_blocks=mb + 8, max_blocks_per_user=mb)
        st.page_table[0] = np.arange(mb)
        P = Qwen4Prefill(md, W, st, max_chunk=4096)
        chip0 = P.chip0
        RT = {"t": 0.0, "n": 0, "replay": None, "rec": [], "i": 0}

        def chip0_timed(t):
            if RT["replay"] is not None:
                r = RT["replay"][RT["i"] % len(RT["replay"])]
                RT["i"] += 1
                return r
            t0 = time.perf_counter()
            r = chip0(t)
            RT["t"] += time.perf_counter() - t0
            RT["n"] += 1
            RT["rec"].append(r)
            return r

        P.chip0 = chip0_timed
        for T in lengths:
            toks = base[:T]
            for _ in range(2):  # compile + settle
                P.prefill(toks, 0, 0)
            ttnn.synchronize_device(md)
            walls = []
            for _ in range(a.reps):
                RT.update(t=0.0, n=0, rec=[])
                t = time.perf_counter()
                P.prefill(toks, 0, 0)
                walls.append(time.perf_counter() - t)
            route_s, route_n = RT["t"], RT["n"]
            rec = list(RT["rec"])
            # op counts (one more run, counting)
            CNT.clear()
            saved = {}
            for m, p in ((ttnn, ""), (ttnn.experimental, "experimental."), (ttnn.transformer, "transformer.")):
                saved[p] = {n: getattr(m, n) for n in dir(m) if not n.startswith("_")}
                count_wrap(m, p)
            RT.update(rec=[])
            P.prefill(toks, 0, 0)
            ops = dict(CNT)
            for m, p in ((ttnn, ""), (ttnn.experimental, "experimental."), (ttnn.transformer, "transformer.")):
                for n, f in saved[p].items():
                    try:
                        setattr(m, n, f)
                    except Exception:
                        pass
            # replay: no mid-prefill readback
            RT["replay"], RT["i"] = rec, 0
            rw, enq = [], []
            for _ in range(a.reps):
                RT["i"] = 0
                ttnn.synchronize_device(md)
                MARK.clear()
                orig_tt = ttnn.to_torch

                def tt_mark(*x, **k):
                    MARK.setdefault("t", time.perf_counter())
                    return orig_tt(*x, **k)

                ttnn.to_torch = tt_mark
                t = time.perf_counter()
                P.prefill(toks, 0, 0)
                t1 = time.perf_counter()
                ttnn.to_torch = orig_tt
                rw.append(t1 - t)
                enq.append(MARK.get("t", t1) - t)
            RT["replay"] = None
            nops = sum(v for k, v in ops.items() if k not in ("to_torch", "from_torch", "get_device_tensors"))
            r = dict(
                wall_s=min(walls),
                route_readback_s=route_s,
                route_readbacks=route_n,
                replay_wall_s=min(rw),
                replay_enqueue_s=min(enq),
                replay_drain_s=min(rw) - min(enq),
                ttnn_calls=nops,
                uploads=ops.get("from_torch", 0),
                readbacks=ops.get("to_torch", 0),
                top_ops=dict(Counter(ops).most_common(25)),
            )
            res[f"T{T}"] = r
            print(
                f"[bound] T={T}: wall {r['wall_s']*1e3:.1f} ms; routing readbacks {route_n} take {route_s*1e3:.1f} ms; "
                f"replay wall {r['replay_wall_s']*1e3:.1f} ms = enqueue {r['replay_enqueue_s']*1e3:.1f} + drain "
                f"{r['replay_drain_s']*1e3:.1f} ms; ttnn calls {nops} ({nops and r['replay_enqueue_s']/nops*1e6:.0f} us "
                f"host each), uploads {r['uploads']}, readbacks {r['readbacks']}",
                flush=True,
            )
            print("   top ops", r["top_ops"], flush=True)
    finally:
        if a.out:
            json.dump(res, open(a.out, "w"), indent=1)
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
