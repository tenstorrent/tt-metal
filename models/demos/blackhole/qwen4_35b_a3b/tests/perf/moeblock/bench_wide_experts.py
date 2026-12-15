# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G-C1 chip bench (K-C, D-714): the stock moe_compute block of ONE chip at the active-expert counts of the wide verify round, with REPLAYED routing.

``--src replay --routing-npz F``: F = ids int16 [U, n, L, 8] (``kc_model.py proxy`` now: tap-A hidden states through the real routers; a real recorded routing of the same layout later).  For every width W the
sampler draws B users x W consecutive tokens (compact rows j B + u, ``kc_model.sample_rows``), pads rows >= B W with row 0's routing (what the front fold does), takes the layer's BUSIEST chip and remaps its
experts onto THIS chip's expert range (every other id lands outside it), so the op sees exactly the busiest-chip active set of that layer; one trace-timed ``se.block()`` per sample (LoFi, the production recipe).
``--src synthetic``: exactly A active experts (``es.route_active``), the G-M0 curve in the same process (sanity: must agree with D-702: 107 us at A = 14, 236 at 45).
Records (jsonl): ``ev = wide_op`` {src, W, T, A, A_all, us, layer}, ``pcc`` {W, pcc_dev_weights, gain, finite}.  Readout: ``python kc_model.py readout --jsonl <out>`` (G-C1 verdict).
``--dry-run``: no device; the same sampling, ``us`` from the G-M0 fit (records tagged dry), so the whole chain (sampler -> jsonl -> readout) is checkable on the host.

Run ONLY through the window script ``gc1_window.sh`` (chip claim, load check, CPU rules).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kc_model as km  # noqa: E402


def remap_to_chip(ids: np.ndarray, busiest: int, local_lo: int) -> np.ndarray:
    """Global ids of one layer -> ids in which chip ``busiest``'s experts [64 b, 64 b + 64) sit at ``local_lo`` .. + 63 (identity preserved, every other id lands outside the local range)."""
    return ((ids.astype(np.int64) - km.EL * busiest + local_lo) % km.E_GLOBAL).astype(np.int32)


def pad_with_row0(rows: np.ndarray, tokens: int = 32) -> np.ndarray:
    """[B W, 8] -> [32, 8]: padded rows route like compact row 0 (the fold; ``moe_front.wide.source_rows``)."""
    out = np.empty((tokens, rows.shape[1]), rows.dtype)
    out[: rows.shape[0]] = rows
    out[rows.shape[0] :] = rows[0]
    return out


def sample_cases(npz: str, B: int, widths, samples: int, seed: int, users=None):
    """Yield (W, sample, layer_index, idx_global [32, 8] int32, A_all [4]) for every width."""
    d = np.load(npz, allow_pickle=True)
    if (
        "rounds_ids" in d
    ):  # a real recorded wide-round log (kc_model.dump_expert_log): every (round, layer) is a case, W fixed by the file
        arr, Bf, Wf = d["rounds_ids"].astype(np.int64), int(d["B"]), int(d["W"])
        for r in range(arr.shape[0]):
            for li in range(arr.shape[1]):
                rows = arr[r, li, : Bf * Wf]
                yield Wf, r, li, pad_with_row0(rows).astype(np.int32), km.active_per_chip(rows)
        return
    ids, n = d["ids"], d["n"]
    users = list(range(ids.shape[0])) if users is None else list(users)
    rng = np.random.default_rng(seed)
    for w in widths:
        for s in range(samples):
            r = km.sample_rows(ids, n, rng, B, w, False, users)  # [L, B W, 8]
            li = s % r.shape[0]
            rows = r[li]
            yield w, s, li, pad_with_row0(rows).astype(np.int32), km.active_per_chip(rows)


def rec_writer(path):
    fo = open(path, "a")

    def rec(**k):
        line = json.dumps(k, default=float)
        print(line, flush=True)
        fo.write(line + "\n")
        fo.flush()

    return rec


def run(a) -> int:
    rec = rec_writer(a.out)
    users = [int(v) for v in a.users.split(",")] if a.users else None
    widths = [int(v) for v in a.widths.split(",")]
    mesh = se = geo = None
    if not a.dry_run:
        import ttnn
        from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es

        mesh = open_dev(96)
    else:
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
    rc = 0
    try:
        geo = es.Geo.from_config(es.load_config(), ep=4, chip=a.chip)
        rec(
            ev="open",
            chip=a.chip,
            B=a.B,
            widths=widths,
            src=a.src,
            dry=a.dry_run,
            fidelity=a.fidelity,
            local_lo=geo.local_lo,
        )
        if not a.dry_run:
            se = es.StockExperts(
                mesh, geo, tail="lean", route="pinned", sharded_out=True, ohsd=8, fp32_dest_acc_en=True,
                math_fidelity=getattr(ttnn.MathFidelity, a.fidelity),
            )  # fmt: skip
        g = torch.Generator().manual_seed(11)
        x = torch.randn(geo.tokens, geo.hidden, generator=g).bfloat16()

        def timed(idx, sc):
            if a.dry_run:
                A = es.active_local(idx, geo)
                return dict(us=round(km.op_us(A), 2), dry=True)
            se.set_inputs(x, idx, sc)
            first_ms, med, lo, hi = es.time_trace(mesh, lambda: se.block(), reps=10, windows=a.windows, inner=5)
            return dict(us=round(med, 2), min_us=round(lo, 2), max_us=round(hi, 2), first_ms=round(first_ms, 1))

        if a.src == "synthetic":
            gen = torch.Generator().manual_seed(9)
            for A in [int(v) for v in a.actives.split(",")]:
                idx, sc = es.route_active(gen, geo, A)
                rec(ev="synthetic_op", A=A, rows=es.routed_rows(idx, geo), **timed(idx, sc))
        else:
            if not a.routing_npz:
                raise SystemExit("--routing-npz is required for --src replay")
            pcc_done = set()
            for w, s, li, idx_g, a_all in sample_cases(a.routing_npz, a.B, widths, a.samples, a.seed, users):
                b = int(np.argmax(a_all))
                idx = torch.from_numpy(remap_to_chip(idx_g, b, geo.local_lo))
                sc = torch.softmax(torch.randn(geo.tokens, geo.top_k, generator=g), -1).bfloat16()
                sc[a.B * w :] = sc[0]
                A = es.active_local(idx, geo)
                assert A == int(a_all[b]), (A, a_all, b)  # the remap kept the busiest chip's active set
                rec(
                    ev="wide_op",
                    src=a.src_tag,
                    W=w,
                    T=a.B * w,
                    sample=s,
                    layer_index=li,
                    A=A,
                    A_all=a_all.tolist(),
                    rows=es.routed_rows(idx, geo),
                    **timed(idx, sc),
                )
                if a.pcc and not a.dry_run and w not in pcc_done:
                    pcc_done.add(w)
                    for r in es.run_pcc(se, [(f"W{w}", idx, sc)], repeats=1):
                        rec(
                            ev="pcc",
                            W=w,
                            pcc_dev_weights=r["pcc_dev_weights"],
                            pcc_orig=r["pcc_orig"],
                            gain=r["gain"],
                            finite=r["finite"],
                            active=r["active"],
                        )
    except Exception as e:  # noqa: BLE001
        import traceback

        rc = 1
        rec(ev="exception", type=type(e).__name__, text=str(e)[:2000], tb=traceback.format_exc()[-1500:])
    finally:
        rec(ev="closing")
        if mesh is not None:
            import ttnn

            ttnn.close_mesh_device(mesh)
    return rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", choices=["replay", "synthetic"], default="replay")
    ap.add_argument(
        "--src-tag", dest="src_tag", default="proxy"
    )  # the routing source label in the records (proxy | real)
    ap.add_argument("--routing-npz", default="")
    ap.add_argument("--chip", type=int, default=0)
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--widths", default="2,4,5,6,8")
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--users", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--actives", default="14,18,26,32,41,45")
    ap.add_argument("--fidelity", default="LoFi")
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--pcc", type=int, default=1)
    ap.add_argument("--dry-run", dest="dry_run", action="store_true")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
