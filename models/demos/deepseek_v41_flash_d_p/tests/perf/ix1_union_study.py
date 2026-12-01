# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""IX.1 step 1 (OWNER 2026-12-01, CPU only): how many distinct compressed rows the queries of one chip (256 query rows
of a packed segment) and of one 8-chip segment (2048 rows) select from layers 2 / 8 / 14's history (the union of their
top-512), as a fraction of the history; the same restricted to the newest part of the history (the part GE.1's engine
has not sent yet at layer 2's deadline: each owner sends its local rows in order and a local row order is the global
order, so the un-arrived remainder is the newest rows).

Source: the reference's own indexer outputs, the s56320 golden (native numerics; tale-of-two-cities, 56320 tokens):
``kv_cache/layer_{2,8,14}.safetensors`` topk_idx [56320, 512] (compressed rows, ratio 2, -1 = none). The longest
history there is 28160 rows; the serving rungs are 131k (262k tokens) .. 512k (1M) rows. Scaling: every 256-query
block's union U(H) over the golden's histories H >= 4096 (>= 12288 as the second fit) fitted as U = c H^a (log-log
least squares), evaluated at the rungs' histories. Bounds: the union stopping where the golden ends (lower) and the
measured fraction at 28k rows held constant (upper).

    PYTHONPATH=$PWD python -m models.demos.deepseek_v41_flash_d_p.tests.perf.ix1_union_study [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import math

GOLDEN = "/data/dnijemcevic/bringup/deepseek_v41_flash_d_p/golden_full/galaxy_8x4/s56320_c5120"
RUNGS = {"262k": 131072, "524k": 262144, "786k": 393216, "1M": 512000}  # tokens -> compressed rows (ratio 2)


def _union(t, q0: int, n: int, lo: int = 0, hi: int | None = None) -> int:
    v = t[q0 : q0 + n].flatten()
    v = v[v >= lo] if hi is None else v[(v >= lo) & (v < hi)]
    return int(v.unique().numel())


def _fit(xs, ys):
    import numpy as np

    a, b = np.polyfit(np.log(np.asarray(xs, float)), np.log(np.asarray(ys, float)), 1)
    return float(a), float(b)


def study(golden: str = GOLDEN) -> dict:
    from safetensors.torch import load_file

    out = {}
    for L in (2, 8, 14):
        t = load_file(f"{golden}/kv_cache/layer_{L}.safetensors")[f"topk_idx_cache_layer_{L}"]
        S = t.shape[0]
        r = {}
        # per chip: 256 query rows
        blocks = [((q0 + 256) // 2, _union(t, q0, 256)) for q0 in range(2048, S - 255, 256)]
        last = blocks[-8:]
        r["chip_measured"] = dict(H=last[-1][0], U=sum(u for _, u in last) / len(last))
        r["chip_measured"]["frac"] = r["chip_measured"]["U"] / r["chip_measured"]["H"]
        for name, hmin in (("fit4k", 4096), ("fit12k", 12288)):
            sel = [(h, u) for h, u in blocks if h >= hmin]
            a, b = _fit([h for h, _ in sel], [u for _, u in sel])
            r[f"chip_{name}"] = dict(a=a, **{k: math.exp(b) * H**a / H for k, H in RUNGS.items()})
        r["chip_lower"] = {k: r["chip_measured"]["U"] / H for k, H in RUNGS.items()}
        r["chip_upper"] = {k: r["chip_measured"]["frac"] for k in RUNGS}
        # per segment: 2048 query rows
        segs = [((q0 + 2048) // 2, _union(t, q0, 2048)) for q0 in range(8192, S - 2047, 1024)]
        a, b = _fit([h for h, _ in segs if h >= 8192], [u for h, u in segs if h >= 8192])
        r["seg_measured"] = dict(H=segs[-1][0], U=segs[-1][1], frac=segs[-1][1] / segs[-1][0])
        r["seg_fit"] = dict(a=a, **{k: math.exp(b) * H**a / H for k, H in RUNGS.items()})
        # the newest rho of the history (the un-arrived remainder), per chip
        for rho in (0.27, 0.5):
            rows = []
            for q0 in range(8192, S - 255, 256):
                H = q0 // 2
                lo = int((1 - rho) * H)
                rows.append((H, _union(t, q0, 256, lo, H)))
            a, b = _fit([h for h, _ in rows], [u for _, u in rows])
            lastr = rows[-8:]
            r[f"rem{int(rho * 100)}"] = dict(
                a=a,
                measured=sum(u / (rho * h) for h, u in lastr) / len(lastr),
                **{k: math.exp(b) * H**a / (rho * H) for k, H in RUNGS.items()},
            )
        out[L] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    res = study()
    for L, r in res.items():
        m = r["chip_measured"]
        print(f"layer {L}: chip (256 q) at H {m['H']}: union {m['U']:.0f} rows ({m['frac']:.3f} of the history)")
        for k in RUNGS:
            print(
                f"  {k:>4}: chip fit {r['chip_fit4k'][k]:.3f} / {r['chip_fit12k'][k]:.3f} (bounds "
                f"{r['chip_lower'][k]:.3f} .. {r['chip_upper'][k]:.3f}); segment {r['seg_fit'][k]:.3f}; newest 27 % "
                f"{r['rem27'][k]:.3f}, newest 50 % {r['rem50'][k]:.3f}"
            )
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
