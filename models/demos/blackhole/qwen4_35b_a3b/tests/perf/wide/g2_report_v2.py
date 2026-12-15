# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G2 window v2 report (D-733): the numbers of one ``g2_run.py --out`` jsonl, as the lines ``g2_window_v2.sh`` prints and logs:

    python g2_report_v2.py <label> <g2.jsonl> [<g2.jsonl> ...]

in-loop AL (pooled / per lane), the steady round = verify + commit + draft + host (medians), the drafter's D (``draft_ms``), loop wall, tok/s/user (pooled / per lane), the projection at the plan Ds, the token gates (TI arm A/B,
the reference cell), the cold-ring loss and the trace errors. Exit 0 when every file has a verdict."""
from __future__ import annotations

import json
import sys


def load(path: str) -> list:
    out = []
    for l in open(path):
        l = l.strip()
        if l.startswith("{"):
            try:
                out.append(json.loads(l))
            except ValueError:
                pass
    return out


def _mean_lists(rows: list) -> list:
    rows = [r for r in rows if r]
    return [round(sum(c) / len(c), 3) for c in zip(*rows)] if rows else []


def report(label: str, recs: list) -> list:
    """The report lines of one run (``recs`` = the parsed jsonl); a run without a verdict says so."""
    built = next((r for r in recs if r["ev"] == "built"), {})
    v = next((r for r in reversed(recs) if r["ev"] == "verdict"), None)
    batches = [r for r in recs if r["ev"] == "batch"]
    head = (
        f"{label}: drafter={built.get('drafter')} trace_draft={built.get('trace_draft')} gdn={built.get('gdn')} kernel_real={built.get('kernel_real')} plan_env={built.get('plan_env')} "
        f"quartets={len(batches)} build_s={built.get('build_s')}"
    )
    if v is None:
        return [head, f"{label}: NO VERDICT (the run did not finish: see its log)"]
    p = v.get("pooled", {})
    lines = [head]
    lines.append(
        f"{label}: in-loop AL {p.get('al')} (gate >= {v.get('al_gate')}: {'ok' if v.get('al_ok') else 'BELOW'}) over {p.get('rounds')} rounds; "
        f"steady round {p.get('loop_ms')} ms = verify {p.get('verify_ms')} + commit {p.get('commit_ms')} + draft {p.get('draft_ms')} (D of the {v.get('drafter')} drafter as run) + host {p.get('host_ms')} {'(the two quiesce hand-offs of the lockstep drafter: ' + str(p.get('sync_ms')) + ' ms, inside draft / host)' if v.get('drafter') == 'lockstep' else ''}; tok/s/user {p.get('tok_s_user')}"
    )
    lines.append(
        f"{label}: per lane (mean over the {len(batches)} batches): AL {_mean_lists([b.get('al_users') for b in batches])}  tok/s/user {_mean_lists([b.get('tok_s_users') for b in batches])}"
    )
    for d, pr in (v.get("projection") or {}).items():
        lines.append(
            f"{label}: PROJECTED with D = {d} ms: round {pr['round_ms']} ms, tok/s/user {pr['tok_s_user']}  (loop - draft + D; the measured draft_ms is {p.get('draft_ms')})"
        )
    gates = [g for b in batches for g in b.get("token_gate", []) if g.get("ok") is not None]
    lines.append(
        f"{label}: tokens vs TI arm A/B ({v.get('token_gate')}): {'n/a' if v.get('tokens_ok') is None else ('equal on ' + str(len(gates)) + ' prompts' if v['tokens_ok'] else 'DIFFER on ' + str([g['prompt'] for g in gates if g['ok'] is False]))}; "
        f"ids vs the reference cell: {'n/a' if v.get('ids_ref_ok') is None else ('equal' if v['ids_ref_ok'] else 'DIFFER')} ({v.get('ids_ref_prompts')} prompts)"
    )
    cl = next((r for r in recs if r["ev"] == "cold_loss"), None)
    if cl:
        lines.append(
            f"{label}: cold ring: AL {cl['al_cold']} vs {cl['al_main']} on the same {cl['quartets']} quartets ({cl['loss_pct']} % loss)"
        )
    tu = v.get("trace_unsafe") or [0, []]
    lines.append(
        f"{label}: trace_error={v.get('trace_error')} trace_unsafe_replays={tu[0]} draft_split_ms={v.get('draft_split_ms')}"
        + ("".join(f"\n{label}:   tracker HAZARD: {str(r)[:400]}" for r in tu[1][:3]))
        + (
            "".join(
                f"\n{label}:   tracker known (verify model, by design): {str(r)[:300]}"
                for r in (v.get("trace_known") or [])[:4]
            )
        )
    )
    lines.append(f"{label}: {v.get('line')}")
    return lines


def smoke_check(path: str, traced: bool = False) -> int:
    """D-738 smoke gate of one ``g2_run`` smoke jsonl: a verdict, two batches, and (``traced``) the drafter's traces captured and replaying with no trace error, no tracker flag and the committed ids equal to the eager cell's."""
    recs = load(path)
    v = next((r for r in reversed(recs) if r["ev"] == "verdict"), None)
    batches = [r for r in recs if r["ev"] == "batch"]
    bad = []
    if v is None:
        bad.append("no verdict")
    else:
        if len(batches) < 2:
            bad.append(f"{len(batches)} batch(es): the second-batch reset is not exercised")
        if v.get("merge_mismatch"):
            bad.append(f"device merge != host merge on {v['merge_mismatch']} round(s): {v.get('merge_diff')}")
        if traced:
            if v.get("trace_error"):
                bad.append(f"trace_error {v['trace_error']}")
            tu = v.get("trace_unsafe") or [0, []]
            if tu[0]:
                bad.append(
                    f"{tu[0]} replay(s) with a hazard buffer by the allocation tracker: {' | '.join(str(x) for x in tu[1][:3])[:900]}"
                )
            if (v.get("traces_live") or 0) < 2:
                bad.append(f"traces_live={v.get('traces_live')} (< 2: the traces never captured: the smoke is vacuous)")
            if v.get("ids_ref_ok") is False:
                bad.append("committed ids differ from the eager cell's")
            if v.get("ids_ref_ok") is None:
                bad.append("ids were not compared with the eager cell")
    print(
        f"smokechk {'traced' if traced else 'eager'}: {'OK' if not bad else 'FAIL: ' + '; '.join(bad)} ({len(batches)} batches, traces_live={None if v is None else v.get('traces_live')})"
    )
    return 1 if bad else 0


def cmp_rounds(a: str, b: str) -> int:
    """D-738 smoke gate: two ``g2_run --rounds-out`` files (eager vs traced drafter, same prompts): the per-round ``adv`` / ``acc`` of every (batch, round) must be identical (traced == eager numerics, no clobbered state across the second batch).
    Exit 0 identical, 1 not."""
    ra, rb = load(a), load(b)
    key = lambda r: (r["batch"], r["round"])
    da, db = {key(r): (r["adv"], r["acc"]) for r in ra}, {key(r): (r["adv"], r["acc"]) for r in rb}
    bad = sorted(k for k in set(da) | set(db) if da.get(k) != db.get(k))
    batches = sorted({k[0] for k in da})
    if not da or not db:
        print(f"cmp: EMPTY rounds file(s) ({len(da)} / {len(db)} rounds)")
        return 1
    if bad:
        k = bad[0]
        print(
            f"cmp: DIFFER on {len(bad)} of {len(set(da) | set(db))} rounds; first (batch {k[0]}, round {k[1]}): eager {da.get(k)} vs traced {db.get(k)}"
        )
        return 1
    print(f"cmp: {len(da)} rounds in {len(batches)} batches identical (adv / acc per lane)")
    return 0


def main(argv: list) -> int:
    if argv and argv[0] == "cmp":
        return cmp_rounds(argv[1], argv[2])
    if argv and argv[0] == "smokechk":
        return smoke_check(argv[1], len(argv) > 2 and argv[2] == "traced")
    label, files = argv[0], argv[1:]
    ok = True
    for f in files:
        lines = report(label, load(f))
        ok &= "NO VERDICT" not in lines[-1]
        print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
