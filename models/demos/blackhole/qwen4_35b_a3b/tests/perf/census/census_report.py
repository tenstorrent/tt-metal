#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Merge the logs of ``census.py`` (``census_{eager,replay,time}_B<B>.jsonl`` in DIR) into DIR/census.jsonl (one line per program + one summary per B) and DIR/census.md (ranked tables).

    python census_report.py DIR            # needs no ttnn, no chip: families / op types are recomputed from (sub, kind, name), so the rules can change after the run
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[7]))
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.census import census_tables as CT  # noqa: E402


def last_run(path: Path) -> list[dict]:
    """The events of the last process that wrote ``path`` (a ``start`` event begins a run; the files are appended to)."""
    runs: list[list[dict]] = []
    for line in open(path, errors="replace"):
        if not line.startswith("{"):
            continue
        try:
            e = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        if e.get("ev") == "start":
            runs.append([])
        if runs:
            runs[-1].append(e)
    return runs[-1] if runs else []


def main(d: Path) -> None:
    sets, lines = {}, []
    for ef in sorted(d.glob("census_eager_B*.jsonl")):
        B = int(ef.stem.rsplit("B", 1)[1])
        ev = last_run(ef)
        rows = [
            {k: v for k, v in e.items() if k != "ev"} for e in ev if e.get("ev") == "row" and e.get("seg") != "rest"
        ]
        for r in rows:  # recompute the classification from the raw facts
            r["block"] = CT.block_of(r)
            r["optype"] = CT.op_type(r["name"])
            r["family"] = CT.family_of(r["block"], r["name"])
        done = next((e for e in ev if e.get("ev") == "eager_done"), {})
        s = dict(rows=rows, host=done.get("host"), mismatch=done.get("mismatch", []))
        rf = d / f"census_replay_B{B}.jsonl"
        if rf.exists():
            replay = {e["stage"]: e["progs"] for e in last_run(rf) if e.get("ev") == "replay_stage"}
            s["slots"] = CT.attach_slots(rows, replay)
            s["replay_errors"] = [e for e in last_run(rf) if e.get("ev") == "replay_error"]
        tf = d / f"census_time_B{B}.jsonl"
        if tf.exists():
            s["timing"] = next((e for e in last_run(tf) if e.get("ev") == "timing"), None)
        sets[B] = s
        lines += [json.dumps(dict(ev="program", **r)) for r in rows]
        lines.append(
            json.dumps(
                dict(
                    ev="summary",
                    B=B,
                    rest_programs=done.get("rest_programs"),
                    by_layer_kind=CT.layer_kind_table(rows),
                    **CT.step_summary(rows, s.get("timing"), s.get("host")),
                ),
                default=str,
            )
        )
    (d / "census.jsonl").write_text("\n".join(lines) + "\n")
    (d / "census.md").write_text(CT.render_md(sets))
    print(f"wrote {d / 'census.md'} and {d / 'census.jsonl'} for B = {sorted(sets)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
