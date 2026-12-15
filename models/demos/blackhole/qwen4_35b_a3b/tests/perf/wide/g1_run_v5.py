# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-732) G1 v5: ``g1_run_v4.py`` (frozen; every flag and gate of a cell is its) + the stage table of ``QWEN4_WIDE_PLE_BATCH`` 0 vs 1.

A cell is ``g1_run_v4.main`` (the flag is read by the model from the environment; the cross-flag id gate is v4's ``--tokens-ref`` of the first cell's ``--tokens-out``: STRICT, exit 4).  What v5 adds is the host-only table:

    python g1_run_v5.py --stage-compare off_b0=<jsonl> off_b1=<jsonl> [dev_b0=<jsonl> dev_b1=<jsonl>] [off_b0d=<jsonl>] [--ids <v5 ref json> --ids-vs <v4 ref json>]

labels = ``<feed>_b<0|1>`` (``off_b0d`` = a later repeat of ``off_b0``: the drift of the box between the cells).  Per feed and width: the stage traces' replay-only microseconds ``stage_us`` = [A (layer 0), P (the PLE stage), B (layers 1..)] of both flags,
the commit trace, the loop wall (mean of the cell's two runs; the 1 ms quantum), the stage-time model's band for the batched P (``ple_batch_model.predict``) and the verdicts: P slope per row, the saving at the widest width, the ids gate of every cell.
Exit: 0 | 1 the batched P is not faster than the per-call P at some width | 4 a strict gate failed (a cell's ``strict``, or a cell without the id gate) | 5 a final cell contaminated (and nothing else failed)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import importlib.util  # noqa: E402


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v4 = _load("g1_run_v4_frozen5", "g1_run_v4.py")
M = _load("ple_batch_model_v5", "ple_batch_model.py")
NAN = float("nan")


def stage(c: dict, k: int):
    s = c.get("stage_us")
    return s[k] if isinstance(s, (list, tuple)) and len(s) == 3 else None


def loop_mean(c: dict):
    xs = [x for x in (c.get("loop_ms"), c.get("loop_ms_rep")) if x is not None]
    return sum(xs) / len(xs) if xs else None


def split_label(lab: str) -> tuple:
    """``dev_b1`` -> ("dev", "b1"); ``off_b0d`` -> ("off", "b0d")."""
    feed, _, tag = lab.rpartition("_")
    if not feed or tag not in ("b0", "b1", "b0d"):
        raise ValueError(f"label '{lab}' must be <feed>_b0 | <feed>_b1 | <feed>_b0d")
    return feed, tag


def f(x, w=7, nd=1):
    return f"{x:{w}.{nd}f}" if x is not None else f"{'-':>{w}}"


def gate_lines(data: dict) -> tuple:
    """(lines, failed): every cell must carry ``strict`` ok; every cell but the one that wrote the reference ids (``feed_ref``) must carry an ``feed_gate`` ok."""
    lines, failed = [], []
    for lab, d in data.items():
        st = d["strict"]
        if st is None or not st.get("ok", False):
            failed.append(
                f"{lab}: STRICT GATE FAILED ({'; '.join((st or {}).get('failed') or ['no strict event: the cell did not finish'])})"
            )
        gates = d["gates"]
        if d.get("wrote_ref"):
            lines.append(f"ids {lab}: wrote the reference ids")
        elif not gates:
            failed.append(f"{lab}: NO ID GATE (the cell ran without --tokens-ref)")
        elif not all(g.get("ok") for g in gates):
            failed.append(f"{lab}: IDS DIFFER from the reference cell")
        else:
            lines.append(f"ids {lab}: == the reference cell at {','.join(gates[-1].get('compared') or ['?'])}")
    return lines, failed


def stage_compare(files: list, ids: tuple | None = None) -> dict:
    """``files`` = [(label, jsonl)] in run order."""
    data, feeds = {}, {}
    for lab, path in files:
        d = v4.load_feed(path)
        d["wrote_ref"] = any(json.loads(ln).get("ev") == "feed_ref" for ln in open(path))
        data[lab] = d
        feed, tag = split_label(lab)
        feeds.setdefault(feed, {})[tag] = lab
    lines = [
        "feed   W |  P0_us  P1_us   dP_us  P1/W | model P1 [lo mid hi]   in band | A0_us  A1_us |  B0_us  B1_us | com0_us com1_us | loop0_ms loop1_ms  dloop | replay0 replay1  dreplay"
    ]
    gl, failed = gate_lines(data)
    rc, slower, bad_model = 0, [], []
    summary = {}
    for feed, tags in feeds.items():
        if "b0" not in tags or "b1" not in tags:
            continue
        c0, c1 = data[tags["b0"]]["cells"], data[tags["b1"]]["cells"]
        widths = sorted(set(c0) & set(c1), reverse=True)
        for w in widths:
            a, b = c0[w], c1[w]
            p0, p1 = stage(a, 1), stage(b, 1)
            pr = M.predict(w, dev=(feed == "dev"))
            inband = None if p1 is None else p1 <= pr["hi"] * 1.25
            if p0 is not None and p1 is not None and p1 >= p0:
                slower.append(f"{feed} W={w}")
            if inband is False:
                bad_model.append(f"{feed} W={w}")
            l0, l1 = loop_mean(a), loop_mean(b)
            r0, r1 = a.get("replay_total_ms"), b.get("replay_total_ms")
            lines.append(
                f"{feed:<5} {w:>2} | {f(p0, 7)} {f(p1, 6)} {f(None if p0 is None or p1 is None else p1 - p0, 7)} {f(None if p1 is None else p1 / w, 5)} | {pr['lo']:7.0f} {pr['mid']:5.0f} {pr['hi']:5.0f}   {'yes' if inband else ('NO' if inband is False else '-'):>5} "
                f"| {f(stage(a, 0), 6)} {f(stage(b, 0), 6)} | {f(stage(a, 2), 7)} {f(stage(b, 2), 6)} | {f(a.get('replay_commit_us'), 7)} {f(b.get('replay_commit_us'), 7)} | {f(l0, 8, 3)} {f(l1, 8, 3)} {f(None if l0 is None or l1 is None else l1 - l0, 6, 3)} | {f(r0, 7, 3)} {f(r1, 7, 3)} {f(None if r0 is None or r1 is None else r1 - r0, 8, 3)}"
            )  # fmt: skip
        xs = [w for w in widths if stage(c0[w], 1) is not None and stage(c1[w], 1) is not None]
        s0 = v4.v3.fit_slope(xs, [stage(c0[w], 1) for w in xs]) if len(xs) > 1 else None
        s1 = v4.v3.fit_slope(xs, [stage(c1[w], 1) for w in xs]) if len(xs) > 1 else None
        top = max(widths) if widths else None
        if top is not None and top in xs:
            d_us = stage(c0[top], 1) - stage(c1[top], 1)
            ld = None
            if loop_mean(c0[top]) is not None and loop_mean(c1[top]) is not None:
                ld = loop_mean(c0[top]) - loop_mean(c1[top])
            pr = M.predict(top, dev=(feed == "dev"))
            summary[feed] = dict(
                slope_b0=s0,
                slope_b1=s1,
                p_saving_us=round(d_us, 1),
                loop_saving_ms=None if ld is None else round(ld, 3),
            )
            lines.append(
                f"{feed}: P slope us/row per-call {s0 if s0 is None else round(s0, 1)} (model {M.p_per_call(top) / top:.0f}/call) batched {s1 if s1 is None else round(s1, 1)} (model ~{(M.p_batched(top, 8.35) - M.p_batched(min(c0), 8.35)) / (top - min(c0)):.0f});"
                f" at W={top}: P saving {d_us:.0f} us (model {pr['saving_lo']:.0f}..{pr['saving_hi']:.0f}), loop saving {'-' if ld is None else f'{ld:.2f}'} ms (1 ms quantum; drift of the box ~0.9 ms at W=8: see the drift cell)"
            )  # fmt: skip
        if "b0d" in tags:
            dd = data[tags["b0d"]]["cells"]
            lines.append(
                f"{feed} drift cell (b0 repeated last): loop ms "
                + ", ".join(f"W={w} {f(loop_mean(c0[w]), 6, 3).strip()} -> {f(loop_mean(dd[w]), 6, 3).strip()}" for w in widths if w in dd)
                + "; P us "
                + ", ".join(f"W={w} {stage(c0[w], 1)} -> {stage(dd[w], 1)}" for w in widths if w in dd)
            )  # fmt: skip
    lines += gl
    if ids:
        try:
            a, b = (json.load(open(p)) for p in ids)
            if not isinstance(a, dict) or not {"prompts", "ref", "zero", "mixed"} <= set(a):
                raise ValueError("this window's reference file is not a v4 tokens doc")
            g = v4.feed_gate_v4(a, b, a.get("n", 0))
            lines.append(
                f"ids (this window's reference vs the v4 window's): {'EQUAL' if g['ok'] else 'DIFFER (informational)'} at {','.join(g.get('compared') or [])}{' ' + g['reason'] if g.get('reason') else ''}"
            )
        except (OSError, KeyError, ValueError, TypeError) as e:
            lines.append(f"ids vs v4: not compared ({type(e).__name__}: {e})")
    contaminated = [lab for lab, d in data.items() if (d["contamination"] or {}).get("contaminated")]
    for lab in contaminated:
        ct = data[lab]["contamination"]
        lines.append(
            f"{lab}: TIMING CONTAMINATED (load1 max {ct.get('max_load1')} > {ct.get('limit')}, {'after the rerun' if ct.get('rerun') else 'no rerun'})"
        )
    lines += failed
    if slower:
        lines.append(f"PLE BATCH NOT FASTER (stage P) at {slower}")
    if bad_model:
        lines.append(f"INFO: batched P above the model's band (x1.25 of the high end) at {bad_model}")
    rc = 4 if failed else 1 if slower else 5 if contaminated else 0
    return dict(lines=lines, rc=rc, summary=summary, slower=slower, failed=failed, contaminated=contaminated)


def stage_main(argv: list) -> int:
    argv = list(argv)
    argv.remove("--stage-compare")
    ids = (v4.v3._pop(argv, "--ids"), v4.v3._pop(argv, "--ids-vs"))
    res = stage_compare([tuple(a.split("=", 1)) for a in argv], ids if all(ids) else None)
    print("\n".join(res["lines"]))
    print(
        json.dumps(
            dict(
                ev="stage_compare",
                rc=res["rc"],
                summary=res["summary"],
                slower=res["slower"],
                contaminated=res["contaminated"],
            )
        )
    )
    return res["rc"]


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if "--stage-compare" in argv:
        return stage_main(argv)
    return v4.main(argv)


if __name__ == "__main__":
    sys.exit(main())
