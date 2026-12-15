# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-724) G1 v3: ``g1_run_v2.py`` (frozen) + the CROSS-FEED token gate and the host-feed comparison.  The runner itself is v2's: the in-process gate (every width's zero-draft and oracle-corrupted run == the narrowest width's
zero-draft ids) cannot see a feed bug that changes the ids the same way at every width, so v3 adds
  --tokens-out FILE   write the reference ids (narrowest width, zero drafts) of THIS run (the ``off`` cell: the D-720 feed)
  --tokens-ref FILE   the reference ids of an earlier run: they must equal this run's first ``--new-tokens`` ids per user, else ``{"ev": "feed_gate", "ok": false}`` and rc 4
``QWEN4_WIDE_FEED`` (off | host | dev; the model reads it) selects the feed; the window script runs one cell per mode.
  g1_run_v3.py --feed-compare off=<jsonl> host=<jsonl> dev=<jsonl> [--target-ms 0.8] [--target-slope 0.05]   host only: per-phase table (ms) of the width cells + the gate / target lines (exit 0 ok, 1 dev slower than off, 4 a token gate failed)
"""
from __future__ import annotations

import importlib.util
import json
import os
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASES = ("ids", "lane_pos", "ple_rows", "ple_taps", "stages_launch", "accept_masks", "commit_launch")
SHOW = ("ids", "lane_pos", "ple_rows", "ple_taps", "accept_masks")  # the phases the table prints


def _load_v2():
    spec = importlib.util.spec_from_file_location("g1_run_v2_frozen", HERE / "g1_run_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pop(argv: list, flag: str):
    if flag not in argv:
        return None
    i = argv.index(flag)
    val = argv[i + 1]
    del argv[i : i + 2]
    return val


def feed_gate(ref: list, ref_file: str, n: int) -> dict:
    """This run's reference ids vs the saved ones: the first ``n`` ids of every user."""
    saved = json.load(open(ref_file))
    bad = []
    for u, (got, want) in enumerate(zip(ref, saved)):
        m = min(len(got), len(want), n)
        first = next((i for i in range(m) if got[i] != want[i]), None)
        if first is None and m < n:
            first = m
        if first is not None:
            bad.append(dict(user=u, first=first, got=list(got[first : first + 4]), want=list(want[first : first + 4])))
    return dict(ok=not bad and len(ref) == len(saved), users=len(ref), n=n, mismatches=bad)


def run(argv: list) -> int:
    argv = list(argv)
    out_file, ref_file = _pop(argv, "--tokens-out"), _pop(argv, "--tokens-ref")
    v2 = _load_v2()
    state = dict(bad=False)
    orig = v2.info_compare

    def patched(ref_run, files, n):
        feed = os.environ.get("QWEN4_WIDE_FEED", "") or "off"
        recs = []
        if out_file:
            Path(out_file).write_text(json.dumps([list(map(int, t)) for t in ref_run]))
            recs.append(dict(ev="feed_ref", feed=feed, file=out_file, users=len(ref_run)))
        if ref_file:
            g = feed_gate(ref_run, ref_file, n)
            state["bad"] |= not g["ok"]
            recs.append(dict(ev="feed_gate", feed=feed, ref_file=ref_file, **g))
        outp = _arg_value(argv, "--out")
        for r in recs:
            print(json.dumps(r), flush=True)
            if outp:
                with open(outp, "a") as f:
                    f.write(json.dumps(r) + "\n")
        return orig(ref_run, files, n)

    v2.info_compare = patched
    rc = v2.main(argv)
    return 4 if state["bad"] and rc == 0 else rc


def _arg_value(argv: list, flag: str):
    return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else None


# ---- the comparison (host only) ---------------------------------------------------------------------------------------------------------------------------
def load_cells(path: str) -> dict:
    cells, gates = {}, []
    for line in open(path):
        r = json.loads(line)
        if r.get("ev") == "width":
            cells[r["width"]] = r
        elif r.get("ev") == "feed_gate":
            gates.append(r)
    return dict(cells=cells, gates=gates)


def host_sum(cell: dict) -> float | None:
    ph = cell.get("host_phase_ms")
    return None if not ph else round(sum(v for k, v in ph.items() if k != "read_wait"), 3)


def fit_slope(xs, ys) -> float | None:
    if len(xs) < 2:
        return None
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return None if den == 0 else round(sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den, 4)


def compare(files: dict, target_ms: float = 0.8, target_slope: float = 0.05) -> dict:
    """``files`` = {feed: jsonl path}.  Returns the table rows, the lines and the exit code."""
    data = {f: load_cells(p) for f, p in files.items()}
    widths = sorted(set.intersection(*[set(d["cells"]) for d in data.values()]), reverse=True)
    lines, rc = [], 0
    for f, d in data.items():
        bad_tok = [
            w
            for w, c in d["cells"].items()
            if c.get("tokens_zero_ok") is not True or c.get("tokens_mixed_ok") is not True
        ]
        bad_gate = [g for g in d["gates"] if not g.get("ok")]
        if bad_tok or bad_gate:
            lines.append(f"{f}: TOKEN GATE FAILED (widths {bad_tok}{', cross-feed ids differ' if bad_gate else ''})")
            rc = 4
    hdr = "W  feed   " + " ".join(f"{p:>13}" for p in SHOW) + "  host_sum  loop_ms  host_ms"
    lines.append(hdr)
    sums = {f: {} for f in data}
    for w in widths:
        for f, d in data.items():
            c = d["cells"][w]
            ph = c.get("host_phase_ms") or {}
            sums[f][w] = host_sum(c)
            cols = " ".join(f"{ph.get(p, float('nan')):13.3f}" for p in SHOW)
            lines.append(
                f"{w:<2} {f:<6} {cols}  {sums[f][w] if sums[f][w] is not None else float('nan'):8.3f}  {c.get('loop_ms') or float('nan'):7.3f}  {c.get('host_ms') or float('nan'):7.3f}"
            )
    for f in data:
        xs = [w for w in widths if sums[f][w] is not None]
        sl = fit_slope(xs, [sums[f][w] for w in xs])
        top = sums[f].get(max(widths)) if widths else None
        lines.append(
            f"{f}: host phases W={max(widths) if widths else '-'} {top} ms (target <= {target_ms}: {'MET' if top is not None and top <= target_ms else 'MISSED'}), slope {sl} ms/row (target <= {target_slope}: {'MET' if sl is not None and sl <= target_slope else 'MISSED'})"
        )
    if "off" in data:
        for f in data:
            if f == "off":
                continue
            slower = [
                w
                for w in widths
                if (data[f]["cells"][w].get("loop_ms") or 0) > (data["off"]["cells"][w].get("loop_ms") or 0) + 0.3
            ]
            gain = {
                w: round((data["off"]["cells"][w].get("loop_ms") or 0) - (data[f]["cells"][w].get("loop_ms") or 0), 3)
                for w in widths
            }
            lines.append(
                f"{f} vs off: loop wall gain per width (ms) {gain}" + (f"  SLOWER at {slower}" if slower else "")
            )
            if slower and rc == 0:
                rc = 1
    return dict(lines=lines, rc=rc, widths=widths, host_sums=sums)


def compare_main(argv: list) -> int:
    argv = list(argv)
    argv.remove("--feed-compare")
    tm, ts = _pop(argv, "--target-ms"), _pop(argv, "--target-slope")
    files = dict(a.split("=", 1) for a in argv)
    res = compare(files, float(tm) if tm else 0.8, float(ts) if ts else 0.05)
    for line in res["lines"]:
        print(line)
    print(json.dumps(dict(ev="feed_compare", rc=res["rc"], host_sums=res["host_sums"])))
    return res["rc"]


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    return compare_main(argv) if "--feed-compare" in argv else run(argv)


if __name__ == "__main__":
    sys.exit(main())
