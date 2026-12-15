# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G-G1 host half (K-G, D-715): PCC of the DECODE taps (``hc_taps``) against the PREFILL taps of the same tokens (``g0_tap`` files, ``g0/taps_A/u{user:02d}.pt`` = ``{"ids": Long[n], "A": bf16[5, n, 2048], "B": bf16[5, n, 2048]}``).

Decode dump (written by ``g1_decode_taps.py``): ``{"B", "W", "source": "A"|"B", "rounds": [{"x": Long[B], "d": Long[B] or [B, K], "pos": Long[B], "taps": bf16[5, W B, 2048]}]}``; row ``j B + u`` of round r = the tap of token
``[x, d][j][u]`` at position ``pos[u] + j`` (``dfl/iface.compact_row``).  A row is COMPARED only when its token and every earlier row's token of the round equals the prefill ids at that position (a rejected draft row, or a
diverged stream, has different context: not a tap error); the counts of skipped rows are reported so a window that compared nothing cannot pass.

Gate (DFLASH2_PLAN K-G): per tap, PCC over all compared values >= 0.999 and >= MIN_ROWS rows compared per tap.  Also reported: the mean / p05 / min per-row PCC and the median relative L2 error.
    python g1_pcc.py compare --prefill g0/taps_A --dump taps_dump.pt [--source A] [--min-pcc 0.999] [--min-rows 200] [--json out.json]     (exit 0 pass, 1 fail, 2 bad input)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface


def pcc(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else (1.0 if np.array_equal(a, b) else 0.0)


def compare(
    prefill_dir: str, dump: dict, source: str | None = None, min_pcc: float = 0.999, min_rows: int = 200
) -> dict:
    source = source or dump.get("source", "A")
    B, W = int(dump["B"]), int(dump.get("W", 2))
    cfg = iface.Cfg(B, W - 1)
    pre: dict = {}

    def prefill(u):
        if u not in pre:
            f = torch.load(os.path.join(prefill_dir, f"u{u:02d}.pt"), map_location="cpu", weights_only=False)
            pre[u] = (f["ids"].numpy(), f[source].float().numpy())  # ids [n], taps [5, n, 2048]
        return pre[u]

    got = [[] for _ in range(iface.NUM_TAPS)]
    ref = [[] for _ in range(iface.NUM_TAPS)]
    skipped = dict(beyond=0, id_mismatch=0, after_mismatch=0)
    for rnd in dump["rounds"]:
        taps = rnd["taps"].float().numpy()  # [5, 2B, 2048]
        x, pos = (np.asarray(rnd[k]).astype(np.int64).reshape(-1) for k in ("x", "pos"))
        d = np.asarray(rnd["d"]).astype(np.int64).reshape(B, W - 1)  # [B] (the V2 round) or [B, K]
        for u in range(B):
            ids, ptap = prefill(u)
            toks = [int(x[u])] + [int(t) for t in d[u]]
            ok = True
            for j in range(W):
                p = int(pos[u]) + j
                if p >= len(ids):
                    skipped["beyond"] += 1
                    ok = False
                    continue
                if not ok:
                    skipped["after_mismatch"] += 1
                    continue
                if int(ids[p]) != toks[j]:
                    skipped["id_mismatch"] += 1
                    ok = False
                    continue
                r = iface.compact_row(cfg, u, j)
                for k in range(iface.NUM_TAPS):
                    got[k].append(taps[k, r])
                    ref[k].append(ptap[k, p])
    taps_out, passed = [], True
    for k in range(iface.NUM_TAPS):
        n = len(got[k])
        if n == 0:
            taps_out.append(dict(tap=k, target_layer=iface.TAP_TARGET_LAYERS[k], rows=0, pcc=None, ok=False))
            passed = False
            continue
        g, r_ = np.stack(got[k]), np.stack(ref[k])
        rows = np.array([pcc(g[i], r_[i]) for i in range(n)])
        rel = np.linalg.norm(g - r_, axis=1) / np.maximum(np.linalg.norm(r_, axis=1), 1e-12)
        pooled = pcc(g, r_)
        ok = pooled >= min_pcc and n >= min_rows
        passed &= ok
        taps_out.append(dict(tap=k, target_layer=iface.TAP_TARGET_LAYERS[k], read_layer=iface.TAP_READ_LAYERS[k], rows=n, pcc=round(pooled, 6), row_mean=round(float(rows.mean()), 6),
                             row_p05=round(float(np.percentile(rows, 5)), 6), row_min=round(float(rows.min()), 6), rel_l2_median=round(float(np.median(rel)), 5), ok=bool(ok)))  # fmt: skip
    return dict(
        source=source,
        B=B,
        W=W,
        rounds=len(dump["rounds"]),
        min_pcc=min_pcc,
        min_rows=min_rows,
        skipped=skipped,
        taps=taps_out,
        passed=bool(passed),
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--prefill", required=True)
    c.add_argument("--dump", required=True)
    c.add_argument("--source", choices=("A", "B"))
    c.add_argument("--min-pcc", type=float, default=0.999)
    c.add_argument("--min-rows", type=int, default=200)
    c.add_argument("--json")
    a = ap.parse_args(argv)
    try:
        dump = torch.load(a.dump, map_location="cpu", weights_only=False)
        res = compare(a.prefill, dump, a.source, a.min_pcc, a.min_rows)
    except (OSError, KeyError, ValueError) as e:
        print(f"g1_pcc: bad input: {e}", file=sys.stderr)
        return 2
    for t in res["taps"]:
        print(f"tap {t['tap']} (target {t['target_layer']}): " + (f"rows {t['rows']} pcc {t['pcc']} row mean {t['row_mean']} p05 {t['row_p05']} min {t['row_min']} rel_l2 {t['rel_l2_median']} {'OK' if t['ok'] else 'FAIL'}" if t["rows"] else "no rows compared FAIL"))  # fmt: skip
    print(
        f"skipped {res['skipped']} rounds {res['rounds']} source {res['source']} -> {'PASS' if res['passed'] else 'FAIL'}"
    )
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
