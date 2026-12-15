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
        f"steady round {p.get('loop_ms')} ms = verify {p.get('verify_ms')} + commit {p.get('commit_ms')} + draft {p.get('draft_ms')} (D of the {v.get('drafter')} drafter as run) + host {p.get('host_ms')} (the two quiesce hand-offs of the lockstep drafter: {p.get('sync_ms')} ms, inside draft / host); tok/s/user {p.get('tok_s_user')}"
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
    lines.append(f"{label}: trace_error={v.get('trace_error')} draft_split_ms={v.get('draft_split_ms')}")
    lines.append(f"{label}: {v.get('line')}")
    return lines


def main(argv: list) -> int:
    label, files = argv[0], argv[1:]
    ok = True
    for f in files:
        lines = report(label, load(f))
        ok &= "NO VERDICT" not in lines[-1]
        print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
