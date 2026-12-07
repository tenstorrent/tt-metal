# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""oqie.22: tabulate the op-alone plugin's JSON records per (variant, case).

Usage: python oqie22/summarize.py <log-dir> [--variants a,b,...] [--json out.json]

Runs are found through the OQIE22_RECORD lines of the run logs in <log-dir> (run-<variant>-*.log); each record gets
the plan line (OQIE22_PLAN ...) printed between the preceding OQIE22_PLAN_BEGIN/END markers. Per run:
  untraced = fastest of the test's 10 timed forwards (ms), traced = the timed replay (ms),
  op = op-alone per-call time (us), median(T_2) - median(T_1) (the record's per_call_us).
Per (variant, case) over runs: median and range (min-max) of each, and the run count.
"""

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

CASE_RE = re.compile(r"(kimi_k3_1|glm_5_3)-(L\d+)-\w+-(\d+k)")
PLAN_RE = re.compile(r"OQIE22_PLAN (free_l1=.*)$")


def runs_from_logs(log_dir: Path):
    for log in sorted(log_dir.glob("run-*.log")):
        plan_lines, in_plan, plan = [], False, None
        for line in log.read_text(errors="replace").splitlines():
            if "OQIE22_PLAN_BEGIN" in line:
                in_plan, plan_lines = True, []
            elif "OQIE22_PLAN_END" in line:
                in_plan, plan = False, plan_lines[-1] if plan_lines else None
            elif in_plan and (m := PLAN_RE.search(line)):
                plan_lines.append(m.group(1).strip())
            elif "OQIE22_RECORD" in line:
                path = Path(line.split("OQIE22_RECORD", 1)[1].strip())
                if path.exists():
                    rec = json.loads(path.read_text())
                    rec["plan"], rec["log"], rec["record"] = plan, str(log), str(path)
                    yield rec
                plan = None


def case_key(nodeid: str) -> str:
    m = CASE_RE.search(nodeid)
    return f"{m.group(1)} {m.group(2)} {m.group(3)}" if m else nodeid


def stats(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs), "n": len(xs), "values": xs}


def fmt(s, unit_fmt):
    if s is None:
        return "-"
    return f"{unit_fmt.format(s['median'])} [{unit_fmt.format(s['min'])}–{unit_fmt.format(s['max'])}] n={s['n']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log_dir", type=Path)
    ap.add_argument("--variants")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    want = set(a.variants.split(",")) if a.variants else None
    groups = defaultdict(list)
    for rec in runs_from_logs(a.log_dir):
        if want and rec["variant_label"] not in want:
            continue
        groups[(rec["variant_label"], case_key(rec["nodeid"]))].append(rec)
    out = {}
    print("| variant | case | untraced ms | traced ms | op alone us | plan (last run) | heads |")
    print("|---|---|---|---|---|---|---|")
    for (variant, case), recs in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        unt = stats([min(r["layer"]["untraced_ms"]) for r in recs if r["layer"].get("untraced_ms")])
        trc = stats([r["layer"]["traced_ms"][0] for r in recs if r["layer"].get("traced_ms")])
        op = stats([r["opalone"]["per_call_us"] for r in recs if r.get("opalone")])
        heads = sorted({(r["head"][:11], r["dirty_diff_sha1"][:8]) for r in recs})
        plans = sorted({r["plan"] for r in recs if r["plan"]})
        out[f"{variant}|{case}"] = {
            "untraced_ms": unt,
            "traced_ms": trc,
            "op_us": op,
            "plans": plans,
            "heads": heads,
            "records": [r["record"] for r in recs],
            "logs": sorted({r["log"] for r in recs}),
        }
        plan = (plans[-1] if plans else "-").replace("free_l1=", "L1=")
        if len(plans) > 1:
            plan += f" (+{len(plans) - 1} other)"
        print(
            f"| {variant} | {case} | {fmt(unt, '{:.3f}')} | {fmt(trc, '{:.3f}')} | {fmt(op, '{:.1f}')} | {plan} | "
            f"{' '.join(h + '/' + d for h, d in heads)} |"
        )
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
