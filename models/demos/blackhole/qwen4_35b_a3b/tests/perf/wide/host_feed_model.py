# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-724): the host timing MODEL of the W-row round's host phase, before / after ``QWEN4_WIDE_FEED`` (host | dev).  Host-only, no device: ``python host_feed_model.py [--json] [--micro host_feed_micro.json]``.

Method (be honest about what it is): the BEFORE column is the silicon measurement (median per phase, mean of the three G1 v2 / K-A windows of 2026-12-15: dfl_kh/g1/base_v2, dfl_ka/wc/serial, dfl_ka/wc/chunk).
The AFTER columns subtract what the new feed removes, priced two ways:
  * python / ttnn-API time: measured by ``host_feed_micro.py`` on a MOCK device (1 thread, no PCIe): the old method vs the new one, per width (``MOCK`` below, us);
  * device-write time of the writes that disappear: a small replicated mask write costs ``DELTA_MASK_US`` (the silicon ``ple_taps`` phase minus the same calls on the mock, / 18 uploads), a PLE row buffer
    (128 KB x 4 chips) costs ``ROW_BYTES / R_BW`` with R_BW fitted from the silicon ``ple_rows`` slope (7.7 GB/s).
Not modelled: the ~0.12 ms fixed cost of ``accept_masks`` the mock does not show (kept in every mode), the first-write-after-read latency, run-to-run noise (+-0.1 ms on a phase; the three runs differ by that).
Device side of ``dev`` (an ESTIMATE, nothing measured): +9 ``eq`` + 2 (W - 1) ``ge`` / ``multiply`` + W selection matmuls + W reshards per round, at ``OP_US`` / ``MM_US`` per op.
"""
import argparse
import json
import os

import numpy as np

from models.demos.blackhole.qwen4_35b_a3b.ttnn import wide_feed as WF

WIDTHS = (4, 5, 6, 8)
PHASES = ("ids", "lane_pos", "ple_rows", "ple_taps", "stages_launch", "accept_masks", "commit_launch")
# silicon, ms: mean over the 3 windows of the per-phase medians (read_wait excluded)
SILICON = {
    4: dict(
        ids=0.054,
        lane_pos=0.467,
        ple_rows=0.398,
        ple_taps=0.263,
        stages_launch=0.014,
        accept_masks=0.222,
        commit_launch=0.006,
    ),
    5: dict(
        ids=0.060,
        lane_pos=0.502,
        ple_rows=0.452,
        ple_taps=0.308,
        stages_launch=0.015,
        accept_masks=0.286,
        commit_launch=0.007,
    ),
    6: dict(
        ids=0.054,
        lane_pos=0.465,
        ple_rows=0.490,
        ple_taps=0.340,
        stages_launch=0.014,
        accept_masks=0.291,
        commit_launch=0.006,
    ),
    8: dict(
        ids=0.059,
        lane_pos=0.489,
        ple_rows=0.730,
        ple_taps=0.390,
        stages_launch=0.015,
        accept_masks=0.381,
        commit_launch=0.006,
    ),
}
# mock-device micro-benchmark (host_feed_micro.py, 1 thread, nice 19, us): old / host / dev method per width
MOCK = {
    4: dict(
        taps_old=174.8,
        taps_host=99.2,
        taps_dev=13.0,
        writes_old=63.5,
        writes_host=29.1,
        writes_dev=8.4,
        rows_old=76.9,
        rows_host=67.0,
        rows_dev=19.9,
    ),
    5: dict(
        taps_old=208.9,
        taps_host=104.3,
        taps_dev=13.2,
        writes_old=95.3,
        writes_host=45.9,
        writes_dev=8.3,
        rows_old=89.8,
        rows_host=88.1,
        rows_dev=21.0,
    ),
    6: dict(
        taps_old=242.3,
        taps_host=106.0,
        taps_dev=13.0,
        writes_old=127.7,
        writes_host=54.7,
        writes_dev=8.0,
        rows_old=110.4,
        rows_host=96.7,
        rows_dev=20.4,
    ),
    8: dict(
        taps_old=263.2,
        taps_host=110.4,
        taps_dev=13.1,
        writes_old=209.7,
        writes_host=42.7,
        writes_dev=8.4,
        rows_old=151.3,
        rows_host=131.6,
        rows_dev=20.8,
    ),
}
DELTA_MASK_US = 7.0  # device write of one small replicated mask (72 KB over 4 chips), fitted
ROW_BYTES = 128 * 1024 * 4  # one [32, 2048] bf16 PLE row buffer written to 4 chips
R_BW = 7.7e9  # B/s, fitted from the ple_rows slope
OP_US, MM_US = 3.0, 8.0  # ASSUMED device time of a small eltwise op / of a selection matmul + reshard in a trace


def uploads(mode: str, w: int) -> dict:
    """Host -> device writes per round of the PLE feed (what the mode issues), by phase."""
    ring = len(WF.ring_taps(w))
    if mode == "dev":
        return dict(ple_rows=1, ple_taps=1, accept_masks=2 + 1)  # compact rows; slot row; adv_ring + adv_state + adv32
    return dict(ple_rows=w, ple_taps=ring + 1, accept_masks=2 + (w - 1))


def device_ops(mode: str, w: int) -> dict:
    """Ops the traces gain (``dev`` only): the round trace (taps + rows) and the commit trace (write masks)."""
    if mode != "dev":
        return dict(round_ops=0, commit_ops=0, round_us=0.0, commit_us=0.0)
    r, c = 9, 2 * (w - 1)
    return dict(round_ops=r + 2 * w, commit_ops=c, round_us=r * OP_US + w * MM_US, commit_us=c * OP_US)


def model(w: int, mode: str, mock=MOCK, silicon=SILICON) -> dict:
    s, m = silicon[w], mock[w]
    old, new = uploads("off", w), uploads(mode, w)
    if mode == "off":
        return dict(s)
    key = "host" if mode == "host" else "dev"
    out = dict(s)
    out["ple_taps"] = max(
        s["ple_taps"]
        - (m["taps_old"] - m[f"taps_{key}"]) / 1e3
        - DELTA_MASK_US * (old["ple_taps"] - new["ple_taps"]) / 1e3,
        m[f"taps_{key}"] / 1e3,
    )
    out["accept_masks"] = max(
        s["accept_masks"]
        - (m["writes_old"] - m[f"writes_{key}"]) / 1e3
        - DELTA_MASK_US * (old["accept_masks"] - new["accept_masks"]) / 1e3,
        m[f"writes_{key}"] / 1e3,
    )
    out["ple_rows"] = max(
        s["ple_rows"]
        - (m["rows_old"] - m[f"rows_{key}"]) / 1e3
        - (old["ple_rows"] - new["ple_rows"]) * ROW_BYTES / R_BW * 1e3,
        m[f"rows_{key}"] / 1e3,
    )
    return {k: round(v, 3) for k, v in out.items()}


def total(d: dict) -> float:
    return round(sum(d.values()), 3)


def slope(ws, ys) -> float:
    return round(float(np.polyfit(np.asarray(ws, float), np.asarray(ys, float), 1)[0]), 4)


def report(mock=MOCK) -> dict:
    res = {}
    for mode in ("off", "host", "dev"):
        per = {w: model(w, mode, mock) for w in WIDTHS}
        tot = {w: total(per[w]) for w in WIDTHS}
        res[mode] = dict(
            phases=per, total=tot, slope_ms_per_row=slope(WIDTHS, [tot[w] for w in WIDTHS]), device=device_ops(mode, 8)
        )
    return res


def table(res: dict) -> str:
    rows = ["phase (ms)            " + "".join(f"| W={w} off  host  dev   " for w in (8, 4))]
    for ph in PHASES:
        cells = []
        for w in (8, 4):
            cells.append("| " + " ".join(f"{res[m]['phases'][w][ph]:5.3f}" for m in ("off", "host", "dev")) + "   ")
        rows.append(f"{ph:<22}" + "".join(cells))
    rows.append(
        f"{'TOTAL':<22}"
        + "".join("| " + " ".join(f"{res[m]['total'][w]:5.3f}" for m in ("off", "host", "dev")) + "   " for w in (8, 4))
    )
    rows.append(
        "slope ms/row (W=4..8): " + "  ".join(f"{m} {res[m]['slope_ms_per_row']:.3f}" for m in ("off", "host", "dev"))
    )
    d = res["dev"]["device"]
    rows.append(
        f"dev device side (W=8, ESTIMATE): +{d['round_ops']} ops / +{d['round_us']:.0f} us in the round trace, +{d['commit_ops']} ops / +{d['commit_us']:.0f} us in the commit trace (hidden behind the host feed)"
    )
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--micro", help="host_feed_micro.json to use instead of the embedded mock numbers")
    a = ap.parse_args()
    mock = MOCK
    if a.micro and os.path.exists(a.micro):
        mock = {int(k): v for k, v in json.load(open(a.micro)).items()}
    res = report(mock)
    print(json.dumps(res, indent=1) if a.json else table(res))


if __name__ == "__main__":
    main()
