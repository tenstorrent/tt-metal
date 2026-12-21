# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""F340 (owner 2026-12-05: "There needs to be a probe before doing long accuracy runs and full perf ladders"): a perf
pick probes its change before anything long runs, and the probe record decides what may run next.

The probe (the perf agent's, minutes, on the resident runner):
  op     the changed op / section timed on and off at the model's real shapes, both sides in one load through the
         call-time switch;
  model  a short model-level on / off timing: a few ladder cells' steady wall and device time, one load.
The record, ``<ledger>/results/probes/<task>.json`` (not ``results/<task>_*.json``: the gate deletes those as its own
outputs, F55), is written only through this module, which checks its format:

    python -m models.demos.common.bringup.core.probe write --task P.3 --spec S --verdict pays|no_gain \\
        --evidence "<one paragraph: what the numbers say>" \\
        --op "<case>" <off ms> <on ms>  [--op ...] \\
        --cell "<cell>" <off wall ms> <on wall ms> <off device ms> <on device ms>  [--cell ...]  ('-' = not measured) \\
        [--test <the probe test file>]  [--report <the task's report>]
    python -m models.demos.common.bringup.core.probe show --task P.3 --spec S

``pays`` lets the agent go on (accuracy, its gate --check) and the orchestrator measure the A/B; it needs op rows and
model cells, with at least one model metric faster on than off. ``no_gain`` ends the pick: the orchestrator reverts the
change (results/, the probe tests and the knowledge files stay), marks it REJECTED "no gain at probe: <evidence>" and
commits the records, with no A/B and no gate. ``waived`` (owner / overseer only: --why, --by) lets a pick that cannot be
probed on / off in one load (a merge, ab.before) through. A record holds for the task's current agent attempt and
brief / switch (tasks.yaml) only; a new attempt archives it (probes/<task>.attempt<n>.json).
Judges records only: no device, nothing a measurement reads (stamps NO_MEASURE)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

PROBE_DIR = "probes"
VERDICTS = ("pays", "no_gain", "waived")
METRICS = ("wall_ms", "device_ms")
CLI = "python -m models.demos.common.bringup.core.probe"


def is_perf_pick(task: dict) -> bool:
    """F57: an agent's perf task measured on vs off on the device. F302: a perf-step task marked `device: false` (a
    CPU-only design / analysis task) changes nothing to measure on the device: it is gated like any task (DeepSeek-V4.1
    PS.1, 2026-11-23). F304: `ab_mode: none` says the same of a device task whose own gate measures what it needs (an
    op-level probe, an off == on check before the A/B task): gated, no on / off device measurement (WA.2)."""
    return (
        task.get("step") == "perf"
        and bool(task.get("role"))
        and task.get("device") is not False
        and task.get("ab_mode") != "none"
    )


def pick_key(task: dict) -> str:
    """What a report, a decision and a probe are about: the pick's brief and switch. An edit of the gate (the owner
    dropping a frozen test) keeps them; a new brief is a new change."""
    keep = {k: task.get(k) for k in ("brief", "ab", "ab_rungs", "ab_positions")}
    if task.get("ab_nonlast"):  # F248: only when set, so the reports of tasks without it keep their key
        keep["ab_nonlast"] = True
    if isinstance(keep["ab"], dict) and "keep_default" in keep["ab"]:  # F241: what the accept ships, not measured
        keep["ab"] = {k: v for k, v in keep["ab"].items() if k != "keep_default"}
    return hashlib.sha256(json.dumps(keep, sort_keys=True, default=str).encode()).hexdigest()[:16]


def probe_key(task: dict) -> str:
    """F372 (DeepSeek-V4.1 KC.1, 2026-12-21): what a probe is about: the change (brief and switch). Where the
    orchestrator's A/B measures (ab_rungs, ab_positions, ab_nonlast) does not change what the probe measured, so
    dropping a position no longer voids a probe that pays (it did: the A/B refused to start)."""
    keep = {k: task.get(k) for k in ("brief", "ab")}
    if isinstance(keep["ab"], dict) and "keep_default" in keep["ab"]:
        keep["ab"] = {k: v for k, v in keep["ab"].items() if k != "keep_default"}
    return hashlib.sha256(json.dumps(keep, sort_keys=True, default=str).encode()).hexdigest()[:16]


def path(led, tid: str) -> Path:
    return Path(led.results_dir) / PROBE_DIR / f"{tid}.json"


def attempt_of(led, tid: str) -> int:
    return int((led.state().get(tid) or {}).get("attempt") or 0)


def command(spec, tid: str) -> str:
    sp = str(getattr(spec, "path", None) or "<spec>")
    try:
        sp = str(Path(sp).resolve().relative_to(Path(spec.repo).resolve()))
    except (ValueError, TypeError, AttributeError):
        pass
    return f"{CLI} write --task {tid} --spec {sp}"


def _num(v):
    if v is None or v == "-":
        return None
    x = float(v)
    if not x > 0:
        raise ValueError(f"{v}: a time in ms must be > 0")
    return x


def problems(rec: dict, repo: Path | None = None) -> list[str]:
    """Why a record is not a valid probe record ([] if it is)."""
    out = []
    if not isinstance(rec, dict):
        return ["not a JSON object"]
    if rec.get("verdict") not in VERDICTS:
        out.append(f"verdict must be one of {', '.join(VERDICTS)} (got {rec.get('verdict')!r})")
    if not str(rec.get("evidence") or "").strip():
        out.append("evidence: the text saying what the numbers show is missing")
    for k in ("task", "key"):
        if not isinstance(rec.get(k), str) or not rec.get(k):
            out.append(f"{k} missing")
    if not isinstance(rec.get("attempt"), int):
        out.append("attempt missing")
    ops, cells = rec.get("op") or [], rec.get("model") or []
    for i, r in enumerate(ops):
        if not isinstance(r, dict) or not str(r.get("case") or "").strip():
            out.append(f"op row {i}: no case")
            continue
        for side in ("off_ms", "on_ms"):
            if not isinstance(r.get(side), (int, float)) or not r[side] > 0:
                out.append(f"op row {r['case']}: {side} must be a time in ms > 0")
    tot = {m: [0.0, 0.0, 0] for m in METRICS}
    for i, c in enumerate(cells):
        if not isinstance(c, dict) or not str(c.get("cell") or "").strip():
            out.append(f"model cell {i}: no cell name")
            continue
        both = [m for m in METRICS if all(isinstance((c.get(s) or {}).get(m), (int, float)) for s in ("off", "on"))]
        if not both:
            out.append(f"model cell {c['cell']}: needs wall_ms or device_ms on both sides")
        for m in both:
            tot[m][0] += c["off"][m]
            tot[m][1] += c["on"][m]
            tot[m][2] += 1
    faster = any(n and on < off for off, on, n in tot.values())
    for t in rec.get("tests") or []:
        if not isinstance(t, str) or "tests/" not in t or not t.endswith(".py"):
            out.append(f"test {t!r}: a probe test is a .py file under a tests/ folder")
        elif repo is not None and not (Path(repo) / t).is_file():
            out.append(f"test {t}: no such file")
    v = rec.get("verdict")
    if v == "pays":
        if not ops:
            out.append("verdict pays needs op-level rows (--op): the changed op / section on and off")
        if not cells:
            out.append("verdict pays needs model-level cells (--cell): a few ladder cells' wall / device on and off")
        if cells and not faster:
            out.append("verdict pays, but no model-level metric is faster on than off over the cells: that is no_gain")
    elif v == "no_gain" and not ops and not cells:
        out.append("verdict no_gain needs the numbers it rests on (--op rows or --cell cells)")
    elif v == "waived" and not (str(rec.get("why") or "").strip() and str(rec.get("by") or "").strip()):
        out.append("verdict waived (owner / overseer only) needs --why and --by")
    return out


def load(led, tid: str) -> dict | None:
    p = path(led, tid)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return {"invalid": True}


def current(spec, led, task: dict) -> tuple[dict | None, str]:
    """The task's probe record when it holds (format, this attempt, this brief / switch): (record, ""), else
    (None, why)."""
    tid = task["id"]
    rec = load(led, tid)
    where = path(led, tid)
    if rec is None:
        return None, f"no probe record ({where})"
    bad = problems(rec, getattr(spec, "repo", None))
    if bad:
        return None, f"the probe record {where} is not valid: " + "; ".join(bad)
    if rec["task"] != tid:
        return None, f"the probe record {where} is for {rec['task']}"
    if rec["key"] not in (probe_key(task), pick_key(task)):  # F372: either key (records before it: pick_key)
        return None, f"the probe record {where} is for an earlier brief or switch of {tid} (tasks.yaml changed)"
    want = attempt_of(led, tid)
    if rec["attempt"] != want:
        return None, f"the probe record {where} is from attempt {rec['attempt']}, not the current attempt {want}"
    return rec, ""


def how(spec, tid: str) -> str:
    return (
        f"probe first (owner 2026-12-05, F340): time the changed op / section on and off at the model's real shapes "
        f"(one load, the call-time switch), then 2-3 ladder cells' steady wall and device time on and off (one load), "
        f"and record it: `{command(spec, tid)} --verdict pays|no_gain --evidence ... --op ... --cell ...`. "
        "Accuracy runs, gate --check and the A/B start only after a probe with verdict pays; no_gain ends the pick "
        "(the change reverted, REJECTED, no A/B)"
    )


def refusal(spec, led, task: dict) -> str | None:
    """Why a perf pick may not start a long run (its gate --check, the A/B) yet, or None. Other tasks: None."""
    if not is_perf_pick(task):
        return None
    rec, why = current(spec, led, task)
    if rec is not None and rec["verdict"] in ("pays", "waived"):
        return None
    if rec is not None:
        why = f"its probe says {rec['verdict']} ({path(led, task['id'])}): the pick ends at the probe, no long run"
        return f"{task['id']}: {why}"
    return f"{task['id']}: {why}. {how(spec, task['id'])}"


def archive(led, tid: str) -> Path | None:
    """A new agent attempt starts: an earlier attempt's record is kept beside it (named by its own attempt), never read
    as this one's (a rerun may number its attempts from 1 again)."""
    p = path(led, tid)
    if not p.exists():
        return None
    rec = load(led, tid) or {}
    n = rec.get("attempt") if isinstance(rec.get("attempt"), int) else "x"
    dst = p.with_name(f"{tid}.attempt{n}.json")
    k = 1
    while dst.exists():
        dst = p.with_name(f"{tid}.attempt{n}.{k}.json")
        k += 1
    p.replace(dst)
    return dst


def write(
    spec,
    led,
    task: dict,
    verdict: str,
    evidence: str,
    ops: list[dict] = (),
    cells: list[dict] = (),
    tests: list[str] = (),
    report: str | None = None,
    why: str | None = None,
    by: str | None = None,
) -> Path:
    """Write the task's probe record for its current attempt and brief; ValueError (nothing written) if it is not
    valid."""
    tid = task["id"]
    rec = {
        "task": tid,
        "attempt": attempt_of(led, tid),
        "key": probe_key(task),
        "verdict": verdict,
        "evidence": evidence,
        "op": list(ops),
        "model": list(cells),
        "tests": list(tests),
        "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if report:
        rec["report"] = report
    if why:
        rec["why"] = why
    if by:
        rec["by"] = by
    bad = problems(rec, getattr(spec, "repo", None))
    if bad:
        raise ValueError("; ".join(bad))
    p = path(led, tid)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1) + "\n")
    return p


def op_row(case: str, off, on) -> dict:
    return {"case": case, "off_ms": _num(off), "on_ms": _num(on)}


def model_cell(cell: str, off_wall, on_wall, off_dev, on_dev) -> dict:
    return {
        "cell": cell,
        "off": {"wall_ms": _num(off_wall), "device_ms": _num(off_dev)},
        "on": {"wall_ms": _num(on_wall), "device_ms": _num(on_dev)},
    }


def main(argv=None) -> int:
    import os

    from models.demos.common.bringup.core.ledger import Ledger
    from models.demos.common.bringup.core.spec import Spec

    ap = argparse.ArgumentParser(prog=CLI, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["write", "show"])
    ap.add_argument("--task", required=True)
    ap.add_argument("--spec", default=os.environ.get("BRINGUP_SPEC"))
    ap.add_argument("--verdict", choices=VERDICTS)
    ap.add_argument("--evidence", help="what the numbers show (one paragraph)")
    ap.add_argument("--op", nargs=3, action="append", default=[], metavar=("CASE", "OFF_MS", "ON_MS"))
    ap.add_argument(
        "--cell",
        nargs=5,
        action="append",
        default=[],
        metavar=("CELL", "OFF_WALL", "ON_WALL", "OFF_DEVICE", "ON_DEVICE"),
        help="a ladder cell's steady wall and device ms, off and on ('-' = not measured)",
    )
    ap.add_argument("--test", action="append", default=[], help="the probe test file (repo-relative); kept on no_gain")
    ap.add_argument("--report", help="the task's report (repo-relative), if any")
    ap.add_argument("--why", help="waived: why the pick cannot be probed on / off")
    ap.add_argument("--by", help="waived: who waives it (owner / overseer)")
    a = ap.parse_args(argv)
    if not a.spec:
        ap.error("no spec: pass --spec or set BRINGUP_SPEC")
    spec = Spec.load(a.spec)
    led = Ledger(spec.ledger_dir)
    task = led.task(a.task)
    if a.command == "show":
        rec, why = current(spec, led, task)
        print(json.dumps(load(led, a.task), indent=1) if path(led, a.task).exists() else "(no record)")
        print("holds for the current attempt and brief" if rec else f"does not hold: {why}")
        return 0 if rec else 1
    if not a.verdict or not a.evidence:
        ap.error("write needs --verdict and --evidence")
    try:
        ops = [op_row(*r) for r in a.op]
        cells = [model_cell(*c) for c in a.cell]
        p = write(spec, led, task, a.verdict, a.evidence, ops, cells, a.test, a.report, a.why, a.by)
    except ValueError as e:
        print(f"probe record not written: {e}", file=sys.stderr)
        return 1
    print(f"wrote {p} (verdict {a.verdict}, attempt {attempt_of(led, a.task)})")
    if not is_perf_pick(task):
        print(f"note: {a.task} is not a perf pick; nothing reads its probe record")
    return 0


if __name__ == "__main__":
    sys.exit(main())
