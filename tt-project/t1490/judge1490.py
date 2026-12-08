#!/usr/bin/env python3
"""Task 1490: the rows of Addendum 16 of /home/smarton/fasth3/private/head-dip/RULE.txt (written 2026-12-08 00:20 PST,
before the job's clips existed), arm C against as served on record. Run after look1490.py; its sheets are opened
before a number here is used.

  judge1490.py <out folder> <cell>=<clip.mp4>[=<clip.yuv>] ...

Cells as look1490.py: C-s<seed> (arm C: the raw export, the lossless frames, the record <name>.json beside them) and
served-s<seed> (as served, task 1485 job 001, tree 1159a1ab1349: the raw export). Any subset of the clips runs.
Check first: an arm-C clip whose record does not carry comfy_draws_ok true, or carries another seed, is printed and
no line is read for arm C.
Rows: per arm-C clip D (look1490.read, the code of task 1485: measure1324.reading r24, the head window of the clip's
own frame 0, largest downward shift over frames 1-8) on the export and on the lossless frames, and the job's own
seconds of the clip (record field render_s); per clip (both arms) on the raw export: the sign-text flicker
(measure1431.flicker, window 1150,300,192,192, frames 24..end) and the fur detail at frames 8, 24, 120
(/home/smarton/chat-run/perframe.py through measure1431.tool, python -I, BOX=100,330,320,240, MARGIN=16); the
control clips' D measured now beside the D on record (0 | 9 | 15 at seeds 42 | 43 | 44). Seeds 45-47: beside, no line.
Lines, on the export's D (the lossless D's beside; the two on different lines -> 'as measured, no verdict'):
  'no effect'        2 or more arm-C clips read 6 px or more (may be read from fewer than 6 clips)
  'removes the dip'  all 6 kept, D under 3 px on at least 5, and the as-served rows hold: the sign flicker's 3-seed
                     mean not more than 3 % above as served's, the fur detail's mean (3 frames x 3 seeds) not more
                     than 3 % below as served's
  'as measured, no verdict'  anything else
Writes <out>/rows1490.json and <out>/rows1490.txt; prints the table and `JUDGE {json}`.
"""
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import look1490 as lk  # noqa: E402  (also puts t1324 and t1431 on the path)
import measure1431 as m31  # noqa: E402

SEEDS = (42, 43, 44, 45, 46, 47)
SERVED = (42, 43, 44)
ON_RECORD = {42: 0, 43: 9, 44: 15}  # as served D, task 1485 job 001 (rows1485.json; RULE.txt Addendum 16)
FR = m31.FR  # 8, 24, 120
KEEP = ("token", "warmup", "render_s", "step_s", "sections_s", "noise_sha256", "warnings", "error", "request_env")


def fin(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def mean(v):
    return sum(v) / len(v) if v and all(fin(x) for x in v) else None


def job_of(rec, folder, name):
    """the record's job, else the job of the clip's last line in the job's renders.jsonl beside it."""
    if rec.get("job"):
        return rec["job"]
    job, p = None, folder / "renders.jsonl"
    if p.exists():
        for ln in p.read_text().splitlines():
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if r.get("name") == name and "error" not in r:
                job = r.get("job") or job
    return job


def raw_rows(mp4):
    g = m31.grey(mp4)
    sign = round(m31.flicker(g, m31.WIN["sign"]), 4)
    n = len(g)
    del g
    pf = m31.parse_perframe(m31.tool("perframe", mp4, m31.WIN["fur"]))
    return {"frames": n, "sign_flicker": sign, "fur_detail": {str(f): pf.get("detail", {}).get(str(f)) for f in FR},
            "perframe_fur": pf}  # fmt: skip


def served_rows(rows):
    c, a = [rows.get(f"C-s{s}") for s in SERVED], [rows.get(f"served-s{s}") for s in SERVED]
    if not all(c) or not all(a):
        return {"hold": None, "why": "seeds 42-44 not all measured in both arms"}
    sc, sa = mean([r["sign_flicker"] for r in c]), mean([r["sign_flicker"] for r in a])
    fc, fa = (mean([r["fur_detail"].get(str(f)) for r in x for f in FR]) for x in (c, a))
    if None in (sc, sa, fc, fa) or not sa or not fa:
        return {"hold": None, "why": "a sign flicker or fur detail number is missing"}
    sign_ok, fur_ok = sc <= 1.03 * sa + 1e-9, fc >= 0.97 * fa - 1e-9  # 1e-9: float rounding at exactly 3 %
    return {"sign_flicker_mean": {"C": round(sc, 4), "served": round(sa, 4), "change_pct": round(100 * (sc / sa - 1), 2), "holds": sign_ok},
            "fur_detail_mean": {"C": round(fc, 4), "served": round(fa, 4), "change_pct": round(100 * (fc / fa - 1), 2), "holds": fur_ok},
            "hold": sign_ok and fur_ok}  # fmt: skip


def line(d, hold):
    """the addendum's line for arm C on one source's D (seed -> px)."""
    big, low = sorted(s for s, v in d.items() if v >= 6), sorted(s for s, v in d.items() if v < 3)
    why = {"clips": len(d), "under_3px": low, "6px_or_more": big}
    if len(big) >= 2:
        return "no effect", why
    if len(d) == 6 and len(low) >= 5 and hold is True:
        return "removes the dip", why
    return "as measured, no verdict", why


def f2(v, fmt):
    return format(v, fmt) if fin(v) else "-"


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rows, bad = {}, []
    for arg in sys.argv[2:]:
        cell, mp4, *yuv = arg.split("=", 2)
        seed, armc = lk.seed_of(cell), cell.startswith("C-")
        r = {"clip": mp4, "seed": seed, "arm": "C" if armc else "as served", "export": lk.read(lk.decode(mp4, "yuv420p"))}
        if armc:
            recp = Path(yuv[0] if yuv else mp4).with_suffix(".json")
            rec = json.loads(recp.read_text()) if recp.exists() else {}
            r.update(name=recp.stem, record=str(recp) if rec else None, record_seed=rec.get("seed"), record_arm=rec.get("arm"),
                     comfy_draws_ok=rec.get("comfy_draws_ok"), comfy={k: v for k, v in rec.items() if k.startswith("comfy")},
                     job=job_of(rec, recp.parent, recp.stem), **{k: rec.get(k) for k in KEEP})  # fmt: skip
            if rec.get("comfy_draws_ok") is not True:
                bad.append(f"{cell}: comfy_draws_ok is {rec.get('comfy_draws_ok')!r} ({recp if rec else 'no record ' + str(recp)})")
            if rec.get("seed") != seed:
                bad.append(f"{cell}: the record's seed is {rec.get('seed')!r}")
            r["lossless"] = None
            if yuv:
                with open(yuv[0], "rb") as f:
                    r["lossless"] = lk.read(f.read(lk.N * lk.W * lk.H * 3 // 2))
        else:
            r["D_on_record"] = ON_RECORD.get(seed)
        r.update(raw_rows(mp4))
        rows[cell] = r
    C = {c: rows[c] for c in sorted(rows, key=lk.order) if rows[c]["arm"] == "C"}
    S = {c: rows[c] for c in sorted(rows, key=lk.order) if rows[c]["arm"] != "C"}
    served = served_rows(rows)
    d = {src: {r["seed"]: r[src]["D"] for r in C.values() if r.get(src)} for src in ("export", "lossless")}
    judge = {"clips": len(C), "check": "ok" if not bad else bad, "as_served_rows": served,
             "D": {src: {str(s): v for s, v in sorted(d[src].items())} for src in d},
             "under_3px": {src: f"{sum(v < 3 for v in d[src].values())} of {len(d[src])}" for src in d},
             "served_D_now": {str(r["seed"]): r["export"]["D"] for r in S.values()}}  # fmt: skip
    if bad:
        judge["outcome"] = "check failed: no line read for arm C"
    elif not C:
        judge["outcome"] = "no arm-C clip kept: no line read"
    else:
        (le, we), (ll, wl) = line(d["export"], served["hold"]), line(d["lossless"], served["hold"])
        judge.update(export_line=le, lossless_line=ll, why={"export": we, "lossless": wl},
                     outcome=le if le == ll else "as measured, no verdict")  # fmt: skip
        if judge["outcome"] == "removes the dip":
            judge["outcome_holds_only_if"] = "the 3x fur crops (look-fur-3x.jpg) do not contradict the fur number"

    L = ["task 1490, RULE.txt Addendum 16: arm C (noise drawn as ComfyUI draws it) against as served",
         f"(task 1485 job 001, tree 1159a1ab1349), judge1490.py {time.strftime('%Y-%m-%d %H:%M')}, out {out}",
         "Open look-head-f0-8.jpg before a D is read and look-fur-3x.jpg before a fur number is used.", ""]  # fmt: skip
    if bad:
        L += ["CHECK FAILED, no line read for arm C:"] + [f"  {b}" for b in bad] + [""]
    L.append("arm C        comfy_draws_ok  D export  D lossless  dy 1-8 export | lossless                  render_s  warmup  job")
    for c, r in C.items():
        lo = r["lossless"] or {}
        edge = " (search edge)" if r["export"]["edge"] or lo.get("edge") else ""
        L.append(f"{c:12} {str(r['comfy_draws_ok']):15} {r['export']['D']:8}  {str(lo.get('D', '-')):10}  "
                 f"{r['export']['dy_1_12'][:8]} | {lo.get('dy_1_12', [])[:8]}  {r.get('render_s')}  {r.get('warmup')}  {r.get('job')}{edge}")  # fmt: skip
    if not C:
        L.append("  (no arm-C clip)")
    L += ["  seconds: the record's render_s (the driver's own clock for the clip); no speed line is read", ""]
    L.append("as served    D export now  D on record  dy 1-8 export")
    for c, r in S.items():
        L.append(f"{c:12} {r['export']['D']:12}  {str(r['D_on_record']):11}  {r['export']['dy_1_12'][:8]}"
                 + (" (search edge)" if r["export"]["edge"] else ""))  # fmt: skip
    L += ["", "raw export   sign flicker   fur detail f8    f24   f120   mean"]
    for c, r in sorted({**C, **S}.items(), key=lambda kv: lk.order(kv[0])):
        fd = [r["fur_detail"].get(str(f)) for f in FR]
        L.append(f"{c:12} {f2(r['sign_flicker'], '12.4f')}   {'  '.join(f2(v, '9.2f') for v in fd)}  {f2(mean(fd), '5.2f')}"
                 + ("   (beside, no line)" if r["seed"] not in SERVED else ""))  # fmt: skip
    if served["hold"] is None:
        L.append(f"as-served rows: not read ({served['why']})")
    else:
        s, f = served["sign_flicker_mean"], served["fur_detail_mean"]
        L.append(f"seeds 42-44: sign flicker arm C {s['C']:.4f} as served {s['served']:.4f} ({s['change_pct']:+.2f} %, "
                 f"holds at <= +3 %: {s['holds']}); fur detail arm C {f['C']:.3f} as served {f['served']:.3f} "
                 f"({f['change_pct']:+.2f} %, holds at >= -3 %: {f['holds']}) -> as-served rows hold: {served['hold']}")  # fmt: skip
    L += ["", f"arm C under 3 px: export {judge['under_3px']['export']}, lossless {judge['under_3px']['lossless']} "
          "(as served on record: 1 of 3, D 0 | 9 | 15 at seeds 42 | 43 | 44; task 1485's redraws: 2 of 6)"]  # fmt: skip
    if "export_line" in judge:
        L.append(f"line on the export: '{judge['export_line']}' {judge['why']['export']}; on the lossless frames: "
                 f"'{judge['lossless_line']}' {judge['why']['lossless']}")  # fmt: skip
    L.append(f"OUTCOME: {judge['outcome']}")
    L.append("Reminder: open the crop sheets (look-head-f0-8.jpg, look-fur-3x.jpg) before a fur number is used; a fur "
             "number the 3x crops contradict decides nothing and the outcome is then 'as measured, no verdict'.")  # fmt: skip
    text = "\n".join(L) + "\n"
    for name, body in (("rows1490.txt", text), ("rows1490.json", json.dumps(
            {"rule": "RULE.txt Addendum 16", "perframe_picture": m31.PIC, "cells": rows, "judge": judge}, indent=1) + "\n")):
        tmp = out / f".{name}.tmp"
        tmp.write_text(body)
        tmp.replace(out / name)
    print(text, end="")
    print("JUDGE " + json.dumps(judge))


if __name__ == "__main__":
    main()
