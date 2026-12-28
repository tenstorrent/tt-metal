# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Verdict of one device step (PLAN.md section 5) from what the step left: pytest exit code and log, triage CSV,
chip_map.json and load.json. The test only measures and logs; every threshold is applied here.

Log lines the test prints, one per line, from the line start:

  FDC iteration n=<i> elapsed_s=<s>          after each iteration; elapsed from the start of iteration 0
  FDC pcc value=<pcc>                        optional: iteration 0 vs a host reference, where one exists
  FDC determinism n=<i> result=match         iteration i vs iteration 0, every iteration after 0
  FDC determinism n=<i> result=differ mesh=<r>,<c>;<r>,<c> elements=<e>;<e> max_abs=<d>;<d>
                                             per differing chip: elements whose bits differ, max abs difference
  FDC done iterations=<n> duration_s=<s>     last line of a run that reached its end

load.json: {"requested": <load_plan.plan()>, "achieved": [{"iteration": i, "moe_rows": [[r, c, rows], ...],
"idx_picks": [[r, c, picks], ...]}]}, one entry for iteration 0 and, in soak, one for the last iteration.
chip_map.json: [{"mesh": [r, c], "bdf": ..., "tray": ..., "asic": ...}] as the process opened the mesh.
"""

import re
from dataclasses import dataclass

from tests.didt.runner.checks import Result, Status, classify_pytest
from tests.didt.runner.devices import triage_hang_devices
from tests.didt.runner.steps import TIMEOUT_RC

# metal_context.cpp on_dispatch_timeout_detected() logs this before it runs the tt-triage hook.
DISPATCH_TIMEOUT = "Timeout detected"


@dataclass
class Limits:
    mode: str
    duration_s: float
    timeout_s: float
    determinism_reps: int
    pcc_min: float | None
    hot_share_min: float
    avg_max_over_mean: float
    pattern: str
    hot_mesh: list | None
    indexer: str
    chips: int

    @property
    def steered(self) -> bool:
        return self.indexer != "none"


def fdc_lines(text: str, kind: str) -> list[dict[str, str]]:
    return [
        dict(re.findall(r"(\w+)=(\S+)", rest)) for rest in re.findall(rf"^FDC {kind}((?: \w+=\S+)*)\s*$", text, re.M)
    ]


def _mesh_list(text: str) -> list[tuple[int, int]]:
    return [(int(r), int(c)) for r, c in re.findall(r"(\d+),(\d+)", text)]


def _total(rows: list) -> int:
    return sum(n for _, _, n in rows)


def _share(rows: list, hot: set) -> float | None:
    total = _total(rows)
    return sum(n for r, c, n in rows if (r, c) in hot) / total if total else None


def _max_over_mean(rows: list) -> float | None:
    total = _total(rows)
    return max(n for _, _, n in rows) / (total / len(rows)) if total else None


def _max_over_min(rows: list) -> float | None:
    counts = [n for _, _, n in rows]
    return max(counts) / min(counts) if counts and min(counts) else None


def load_check(doc: dict, lim: Limits, last: int) -> tuple[dict, str | None]:
    """(metrics.load_check, None), or ({}, why) when load.json lacks what the check needs."""
    by_iter = {e.get("iteration"): e for e in doc.get("achieved", [])}
    want = [0] + ([last] if lim.mode == "soak" and last > 0 else [])
    if missing := [i for i in want if i not in by_iter]:
        return {}, f"load.json has no achieved load for iteration {', '.join(map(str, missing))}"
    entries = [by_iter[i] for i in want]
    if bad := [len(e.get("moe_rows", [])) for e in entries if len(e.get("moe_rows", [])) != lim.chips]:
        return {}, f"load.json moe_rows has {bad[0]} chips, the stage has {lim.chips}"
    misses = []
    if lim.pattern == "average":
        ratios = [_max_over_mean(e["moe_rows"]) for e in entries]
        worst = None if None in ratios else max(ratios)
        out = {"max_over_mean": None if worst is None else round(worst, 4), "limit": lim.avg_max_over_mean}
        if worst is None:
            misses.append("no MoE rows")
        elif worst > lim.avg_max_over_mean:
            misses.append(f"max/mean {worst:.3f} > {lim.avg_max_over_mean:g}")
        idx = [_max_over_min(e["idx_picks"]) for e in entries if "idx_picks" in e]
        if lim.steered and idx and None not in idx:
            out["idx_max_over_min"] = round(max(idx), 4)
    else:
        hot = {tuple(m) for m in (lim.hot_mesh or doc.get("requested", {}).get("hot_mesh", []))}
        if not hot:
            return {}, "load.json names no hot chips"
        shares = [_share(e["moe_rows"], hot) for e in entries]
        moe = None if None in shares else min(shares)
        out = {"moe_hot_share": None if moe is None else round(moe, 4), "limit": lim.hot_share_min}
        if moe is None or moe < lim.hot_share_min:
            misses.append("no MoE rows" if moe is None else f"moe_hot_share {moe:.4f} < {lim.hot_share_min:g}")
        if lim.steered:
            if all("idx_picks" in e for e in entries):
                shares = [_share(e["idx_picks"], hot) for e in entries]
                idx = None if None in shares else min(shares)
                out["idx_hot_share"] = None if idx is None else round(idx, 4)
                if idx is None or idx < lim.hot_share_min:
                    misses.append(
                        "no indexer picks" if idx is None else f"idx_hot_share {idx:.4f} < {lim.hot_share_min:g}"
                    )
            else:
                misses.append("no indexer picks in load.json")
    out = {"result": "miss" if misses else "ok", **out}
    if misses:
        out["miss"] = misses
    return out, None


def _differ_detail(d: dict[str, str]) -> str:
    text = f"iteration {d['n']} differs on mesh {d.get('mesh', '?')}"
    if "elements" in d:
        text += f" (elements {d['elements']}, max abs {d.get('max_abs', '?')})"
    return text


def _differ_devices(mesh: list[tuple[int, int]], chip_map: list | None, chips: dict) -> list[dict]:
    """Host identity joined on BDF from the step's own chip map; a mesh coord alone when the map lacks it."""
    by_mesh = {tuple(e["mesh"]): e for e in chip_map or [] if "mesh" in e}
    by_bdf = {c.bdf: c for c in chips.values()}
    out = []
    for m in mesh:
        e = by_mesh.get(m, {})
        hit = by_bdf.get(e.get("bdf"))
        out.append({**(hit.as_dict() if hit else {}), "mesh": list(m), "differs": True})
    return out


def classify(
    rc: int,
    log_text: str,
    csv_text: str | None,
    load_doc: dict | None,
    chip_map: list | None,
    chips: dict,
    lim: Limits,
) -> tuple[Result, list[dict], dict]:
    """(result, devices[], metrics). chips: identity by the process's own device ids, so a narrowed stage's
    triage device 0 joins to the first visible host chip."""
    if csv_text:
        devices, warnings = triage_hang_devices(csv_text, chips)
        return Result(Status.HANG, "triage crash_triage.csv", warnings), devices, {}
    if DISPATCH_TIMEOUT in log_text:
        return Result(Status.FAIL, "timeout, no triage data"), [], {}
    if rc == TIMEOUT_RC:
        return Result(Status.FAIL, f"timeout after {lim.timeout_s:g} s"), [], {}
    r = classify_pytest(log_text, 1)
    if r.status != Status.PASS:
        return Result(Status.FAIL, r.reason, r.details), [], {}

    done = fdc_lines(log_text, "done")
    if not done:
        return Result(Status.FAIL, "no FDC done line"), [], {}
    iterations, duration = int(done[-1]["iterations"]), float(done[-1]["duration_s"])
    metrics = {"iterations": iterations, "duration_s": duration}
    if duration < lim.duration_s:
        return Result(Status.FAIL, f"stopped at {duration:g} s of {lim.duration_s:g} s"), [], metrics

    # Machines without a host reference print no pcc line; determinism is the gate there.
    pcc = fdc_lines(log_text, "pcc")
    if lim.pcc_min is not None and pcc:
        metrics["pcc"] = float(pcc[-1]["value"])
        if metrics["pcc"] < lim.pcc_min:
            return Result(Status.FAIL, f"pcc {metrics['pcc']:.4f} < {lim.pcc_min:g}"), [], metrics

    det = fdc_lines(log_text, "determinism")
    differ = [d for d in det if d.get("result") != "match"]
    metrics |= {"determinism_checks": len(det), "deterministic": not differ}
    if differ:
        first = differ[0]
        mesh = _mesh_list(first.get("mesh", ""))
        details = [_differ_detail(d) for d in differ[:8]]
        devices = _differ_devices(mesh, chip_map, chips)
        why = f"output differs from iteration 0 at iteration {first['n']} ({len(differ)} of {len(det)} checks)"
        return Result(Status.FAIL, why, details), devices, metrics
    if len(det) != iterations - 1:
        return Result(Status.FAIL, f"{len(det)} determinism checks for {iterations} iterations"), [], metrics
    if lim.mode == "smoke" and len(det) < lim.determinism_reps:
        return Result(Status.FAIL, f"{len(det)} determinism checks, need {lim.determinism_reps}"), [], metrics

    if load_doc is None:
        return Result(Status.FAIL, "no load.json"), [], metrics
    check, broken = load_check(load_doc, lim, iterations - 1)
    if broken:
        return Result(Status.FAIL, broken), [], metrics
    metrics["load_check"] = check
    ran = f"{iterations} iterations in {duration:g} s"
    if check["result"] == "miss":
        return Result(Status.WARN, f"load miss: {'; '.join(check['miss'])}"), [], metrics
    return Result(Status.PASS, ran), [], metrics
