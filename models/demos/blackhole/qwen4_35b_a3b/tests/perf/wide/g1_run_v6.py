# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-734) G1 v6: ``g1_run_v5.py`` -> ``g1_run_v4.py`` (frozen; every flag and gate of a cell is theirs) + the commit table of ``QWEN4_WIDE_COMMIT_BATCH`` 0 vs 1 (the batched PLE pass is the default now: every cell runs it).

A cell is ``g1_run_v4.main`` (the flag is read by the model from the environment; the cross-flag id gate is v4's ``--tokens-ref`` of the first cell's ``--tokens-out``: STRICT, exit 4).  The host-only table:

    python g1_run_v6.py --commit-compare off_c0=<jsonl> off_c1=<jsonl> [dev_c0=<jsonl> dev_c1=<jsonl>] [off_c0d=<jsonl>] [--ids <v6 ref json> --ids-vs <v5 ref json>]

labels = ``<feed>_c<0|1>`` (``off_c0d`` = a later repeat of ``off_c0``: the drift of the box).  Per feed and width: the commit trace's replay-only microseconds (``replay_commit_us``) of both flags against the model (``commit_batch_model``), the PLE stage P (it gets cheaper too: no stash
matmuls, no ``derive_taps`` in the dev feed), B, the loop wall, the replay total; the commit slope per row, the saving at the widest width, the ids gate of every cell.
Exit: 0 | 1 the batched commit is not faster than the where chain at some width | 4 a strict gate failed (a cell's ``strict``, or a cell without the id gate) | 5 a final cell contaminated (and nothing else failed)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v5 = _load("g1_run_v5_frozen6", "g1_run_v5.py")
v4 = v5.v4
CM = _load("commit_batch_model_v6", "commit_batch_model.py")
f, stage, loop_mean = v5.f, v5.stage, v5.loop_mean


def split_label(lab: str) -> tuple:
    """``dev_c1`` -> ("dev", "c1"); ``off_c0d`` -> ("off", "c0d")."""
    feed, _, tag = lab.rpartition("_")
    if not feed or tag not in ("c0", "c1", "c0d"):
        raise ValueError(f"label '{lab}' must be <feed>_c0 | <feed>_c1 | <feed>_c0d")
    return feed, tag


def commit_compare(files: list, ids: tuple | None = None) -> dict:
    """``files`` = [(label, jsonl)] in run order."""
    data, feeds = {}, {}
    for lab, path in files:
        d = v4.load_feed(path)
        d["wrote_ref"] = any(json.loads(ln).get("ev") == "feed_ref" for ln in open(path))
        data[lab] = d
        feed, tag = split_label(lab)
        feeds.setdefault(feed, {})[tag] = lab
    lines = [
        "feed   W | com0_us com1_us  dcom_us | model com1 [lo..hi]  saving (lo..hi)  in band | P0_us  P1_us  dP_us | B0_us  B1_us | loop0_ms loop1_ms  dloop | replay0 replay1  dreplay"
    ]
    gl, failed = v5.gate_lines(data)
    slower, bad_model, summary = [], [], {}
    for feed, tags in feeds.items():
        if "c0" not in tags or "c1" not in tags:
            continue
        c0, c1 = data[tags["c0"]]["cells"], data[tags["c1"]]["cells"]
        widths = sorted(set(c0) & set(c1), reverse=True)
        for w in widths:
            a, b = c0[w], c1[w]
            k0, k1 = a.get("replay_commit_us"), b.get("replay_commit_us")
            pr = CM.predict(w, dev=(feed == "dev"))
            inband = None if k1 is None else pr["lo"] - 40 <= k1 <= pr["hi"] + 40
            if k0 is not None and k1 is not None and k1 >= k0:
                slower.append(f"{feed} W={w}")
            if inband is False:
                bad_model.append(f"{feed} W={w}")
            l0, l1 = loop_mean(a), loop_mean(b)
            r0, r1 = a.get("replay_total_ms"), b.get("replay_total_ms")
            p0, p1 = stage(a, 1), stage(b, 1)
            lines.append(
                f"{feed:<5} {w:>2} | {f(k0, 7)} {f(k1, 7)} {f(None if k0 is None or k1 is None else k1 - k0, 8)} | {pr['lo']:9.0f}..{pr['hi']:<5.0f} {pr['saving_lo']:7.0f}..{pr['saving_hi']:<5.0f} {'yes' if inband else ('NO' if inband is False else '-'):>7} "
                f"| {f(p0, 6)} {f(p1, 6)} {f(None if p0 is None or p1 is None else p1 - p0, 6)} | {f(stage(a, 2), 7)} {f(stage(b, 2), 6)} | {f(l0, 8, 3)} {f(l1, 8, 3)} {f(None if l0 is None or l1 is None else l1 - l0, 6, 3)} | {f(r0, 7, 3)} {f(r1, 7, 3)} {f(None if r0 is None or r1 is None else r1 - r0, 8, 3)}"
            )  # fmt: skip
        xs = [
            w for w in widths if c0[w].get("replay_commit_us") is not None and c1[w].get("replay_commit_us") is not None
        ]
        s0 = v4.v3.fit_slope(xs, [c0[w]["replay_commit_us"] for w in xs]) if len(xs) > 1 else None
        s1 = v4.v3.fit_slope(xs, [c1[w]["replay_commit_us"] for w in xs]) if len(xs) > 1 else None
        top = max(widths) if widths else None
        if top is not None and top in xs:
            d_us = c0[top]["replay_commit_us"] - c1[top]["replay_commit_us"]
            dp = (
                None
                if stage(c0[top], 1) is None or stage(c1[top], 1) is None
                else stage(c0[top], 1) - stage(c1[top], 1)
            )
            ld = (
                None
                if loop_mean(c0[top]) is None or loop_mean(c1[top]) is None
                else loop_mean(c0[top]) - loop_mean(c1[top])
            )
            pr = CM.predict(top, dev=(feed == "dev"))
            summary[feed] = dict(
                slope_c0=s0,
                slope_c1=s1,
                commit_saving_us=round(d_us, 1),
                p_saving_us=None if dp is None else round(dp, 1),
                loop_saving_ms=None if ld is None else round(ld, 3),
            )
            lines.append(
                f"{feed}: commit slope us/row where-chain {s0 if s0 is None else round(s0, 1)} (model {CM.S_WHERE}) batched {s1 if s1 is None else round(s1, 1)} (model ~0); at W={top}: commit saving {d_us:.0f} us (model {pr['saving_lo']:.0f}..{pr['saving_hi']:.0f}), "
                f"P saving {'-' if dp is None else f'{dp:.0f}'} us (model {pr['p_saving']:.0f}), loop saving {'-' if ld is None else f'{ld:.2f}'} ms (1 ms quantum: see the drift cell)"
            )  # fmt: skip
        if "c0d" in tags:
            dd = data[tags["c0d"]]["cells"]
            lines.append(
                f"{feed} drift cell (c0 repeated last): loop ms "
                + ", ".join(f"W={w} {f(loop_mean(c0[w]), 6, 3).strip()} -> {f(loop_mean(dd[w]), 6, 3).strip()}" for w in widths if w in dd)
                + "; commit us "
                + ", ".join(f"W={w} {c0[w].get('replay_commit_us')} -> {dd[w].get('replay_commit_us')}" for w in widths if w in dd)
            )  # fmt: skip
    lines += gl
    if ids:
        try:
            a, b = (json.load(open(p)) for p in ids)
            if not isinstance(a, dict) or not {"prompts", "ref", "zero", "mixed"} <= set(a):
                raise ValueError("this window's reference file is not a v4 tokens doc")
            g = v4.feed_gate_v4(a, b, a.get("n", 0))
            lines.append(
                f"ids (this window's reference vs the v5 window's): {'EQUAL' if g['ok'] else 'DIFFER (informational)'} at {','.join(g.get('compared') or [])}{' ' + g['reason'] if g.get('reason') else ''}"
            )
        except (OSError, KeyError, ValueError, TypeError) as e:
            lines.append(f"ids vs v5: not compared ({type(e).__name__}: {e})")
    contaminated = [lab for lab, d in data.items() if (d["contamination"] or {}).get("contaminated")]
    for lab in contaminated:
        ct = data[lab]["contamination"]
        lines.append(
            f"{lab}: TIMING CONTAMINATED (load1 max {ct.get('max_load1')} > {ct.get('limit')}, {'after the rerun' if ct.get('rerun') else 'no rerun'})"
        )
    lines += failed
    if slower:
        lines.append(f"COMMIT BATCH NOT FASTER (commit trace) at {slower}")
    if bad_model:
        lines.append(f"INFO: batched commit outside the model's band (+-40 us) at {bad_model}")
    rc = 4 if failed else 1 if slower else 5 if contaminated else 0
    return dict(lines=lines, rc=rc, summary=summary, slower=slower, failed=failed, contaminated=contaminated)


def compare_main(argv: list) -> int:
    argv = list(argv)
    argv.remove("--commit-compare")
    ids = (v4.v3._pop(argv, "--ids"), v4.v3._pop(argv, "--ids-vs"))
    res = commit_compare([tuple(a.split("=", 1)) for a in argv], ids if all(ids) else None)
    print("\n".join(res["lines"]))
    print(
        json.dumps(
            dict(
                ev="commit_compare",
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
    if "--commit-compare" in argv:
        return compare_main(argv)
    return v5.main(argv)


if __name__ == "__main__":
    sys.exit(main())
