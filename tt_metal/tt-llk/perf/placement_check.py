# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Stage 2 of the LLK perf gate: re-measure stage-1 regressions at other code positions.

Each stage-1 regression, on any marker, gets one outcome; none is dropped from the report:

- regression: slower at every code position.
- review: a TILE_LOOP regression whose loop code did not change (a change outside the loop, e.g. in init).
- placement: slower at some code positions only, so the move follows where the code sits (a hardware effect).
- partial: a placement-like TILE_LOOP row whose loop code changed.
- not-reproduced: slower at no code position when measured again.
- unmeasured: over the test limit, or not measured at every position on both sides.

The positions decide; the loop fingerprint only names which thread's loop code changed. A blocking gate fails on
regression, review and unmeasured.

    placement_check.py nodes  --candidates R.regressions.csv --map 'current/**/*.windowhash' --out nodes.txt
    placement_check.py decide --candidates R.regressions.csv --baseline DIR --current DIR --report stage2.md
    placement_check.py render --results 'legs/**/stage2.json' --report stage2.md   (exit 1: it blocks)
    placement_check.py gate   --results 'legs/**/stage2.json' --legs 4 --stage1 R.regressions.csv --bases 'legs/**/stage2.base' --report stage2.md
    placement_check.py work   --baseline 'base/**/*.windowhash' --current 'head/**/*.windowhash' --out work.json
"""

import argparse
import collections
import csv
import glob
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from regression_compare import (  # noqa: E402
    _TOP_N,
    DEFAULT_MIN_CYCLES,
    DEFAULT_THRESHOLD,
    MODULE_COL,
    _medians,
    _module_thresholds,
    _params,
    _read_frames,
    _run_type_of,
)

POSITIONS = ("p0", "p4", "p20", "p36", "p52")
_STATS = ("current", "baseline", "delta_pct", "delta_cycles", "marker", "run_type")


def _value(v):
    if isinstance(v, bool) or v in ("True", "False"):
        return str(v)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return str(int(f)) if f.is_integer() else repr(f)


def _module_of_node(nodeid):
    return nodeid.split("::")[0].rsplit("/", 1)[-1].removesuffix(".py")


def _config_key(module, run_type, pairs):
    return module, run_type, frozenset((c, _value(v)) for c, v in pairs if pd.notna(v))


def read_window_map(paths):
    """{(module, run type, config): {"nodeid": ..., thread: hash}} from the stage runs' .windowhash files."""
    out = {}
    for path in paths:
        frame = pd.read_csv(path, low_memory=False)
        if "nodeid" not in frame.columns:
            continue
        config = [
            c
            for c in frame.columns
            if not c.startswith("TEXT_SIZE(")
            and not c.startswith("window_")
            and c != "nodeid"
        ]
        for rec in frame.to_dict("records"):
            key = _config_key(
                _module_of_node(rec["nodeid"]),
                rec["window_run_type"],
                ((c, rec[c]) for c in config),
            )
            entry = out.setdefault(key, {"nodeid": rec["nodeid"]})
            entry[rec["window_thread"]] = rec["window_hash"]
    return out


def work(base_map, head_map, minimum):
    """One row per test and marker that the simulator counted on both sides: "more" when the head executes more
    instructions than the base on a thread, by over `minimum`."""
    rows = []
    for key in sorted(base_map.keys() & head_map.keys(), key=str):
        base, head = base_map[key], head_map[key]
        more = {}
        for label in base.keys() & head.keys():
            if label.count("/") == 2:
                marker = label.split("/")[1]
                more[marker] = more.get(marker, False) or float(head[label]) > float(
                    base[label]
                ) * (1 + minimum)
        rows += [
            {
                "module": key[0],
                "run_type": key[1],
                "marker": marker,
                "config": sorted(key[2]),
                "more": more[marker],
            }
            for marker in sorted(more)
        ]
    return rows


def read_candidates(path):
    """The stage-1 regressions, every marker: stage 2 re-runs the whole test, so it measures them all."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for row in rows:
        config = [
            (c, _value(v))
            for c, v in row.items()
            if c not in _STATS and c != MODULE_COL and v != ""
        ]
        out.append(
            {
                "module": row[MODULE_COL],
                "run_type": row["run_type"],
                "marker": row["marker"],
                "config": config,
                "delta_pct": float(row["delta_pct"]),
            }
        )
    return out


def _changed(a, b):
    a, b = a or {"all": ""}, b or {}
    return sorted(
        t
        for t in set(a) | set(b)
        if t != "nodeid"
        and not (a.get(t) == b.get(t) and str(a.get(t)).startswith("code-"))
    )


def _tests(points):
    return {_config_key(c["module"], c["run_type"], c["config"]) for c in points}


def nodes(candidates, window_map, cap, tests=None, base_map=None):
    """(test node ids to re-measure, indices of the candidates left out by the cap).

    The cap is shared evenly across the test modules, largest slowdown first within each, so every module
    with a candidate is re-measured.
    """
    if tests is not None:
        changed = {
            window_map[k]["nodeid"]
            for k in tests
            if k in window_map and _changed(base_map.get(k), window_map[k])
        }
        return sorted(changed), []
    queues = collections.defaultdict(list)
    for i, c in sorted(enumerate(candidates), key=lambda ic: -ic[1]["delta_pct"]):
        entry = window_map.get(_config_key(c["module"], c["run_type"], c["config"]))
        if entry:
            queues[c["module"]].append((i, entry["nodeid"]))
    selected, chosen = [], {}
    while len(selected) < cap and any(queues.values()):
        for module in list(queues):
            if not queues[module] or len(selected) >= cap:
                continue
            i, nodeid = queues[module].pop(0)
            if nodeid not in chosen:
                chosen[nodeid] = True
                selected.append(nodeid)
    over = sorted(i for q in queues.values() for i, nodeid in q if nodeid not in chosen)
    return selected, over


def _side(root):
    values, windows = [], {}
    for pos in POSITIONS:
        # A position's reports, measured in one part (<pos>/) or in several (<pos>-<part>/).
        dirs = [f"{root}/{pos}"] + glob.glob(f"{root}/{pos}-*")
        files = [
            p
            for d in dirs
            for p in glob.glob(f"{d}/**/*.csv", recursive=True)
            if not p.endswith(".post.csv")
        ]
        medians = _medians(_read_frames(files)) if files else {}
        values.append(
            {(k[0][0], k[0][1], _run_type_of(k[1])): v for k, v in medians.items()}
        )
        if pos == "p0":
            windows = read_window_map(
                [
                    w
                    for d in dirs
                    for w in glob.glob(f"{d}/**/*.windowhash", recursive=True)
                ]
            )
    return values, windows


def decide(
    candidates,
    baseline_root,
    current_root,
    threshold,
    min_cycles,
    module_thresholds,
    over_cap=(),
    tests=None,
    window_map=None,
    base_map=None,
    stable=(),
):
    over_cap = set(over_cap)
    base, base_windows = _side(baseline_root)
    cur, cur_windows = _side(current_root)
    results = []
    index = {}
    for key in set(base[0]) | set(cur[0]):
        marker, cfg, run_type = key
        config = dict(cfg)
        module = config.pop(MODULE_COL, None)
        index[
            (
                marker,
                module,
                run_type,
                frozenset((k, _value(v)) for k, v in config.items()),
            )
        ] = key
    first = None
    if tests is not None:
        first = {k: _changed(base_map.get(k), window_map.get(k)) for k in tests}
        first.update(
            (k, _changed(base_windows[k], cur_windows[k]))
            for k in tests
            if k in base_windows and k in cur_windows
        )
        markers = collections.defaultdict(set)
        for marker, *k in index:
            markers[tuple(k)].add(marker)
        rows = [
            {
                "module": k[0],
                "run_type": k[1],
                "marker": marker,
                "config": sorted(k[2]),
                "delta_pct": 0.0,
            }
            for k in sorted(first, key=str)
            if first[k]
            for marker in sorted(markers.get(k, [""]))
        ]
        have = {_row_key(c) for c in candidates}
        candidates = candidates + [r for r in rows if _row_key(r) not in have]
    for i, c in enumerate(candidates):
        limit = module_thresholds.get(c["module"], threshold)
        lookup = index.get(
            (
                c["marker"],
                c["module"],
                c["run_type"],
                frozenset((k, _value(v)) for k, v in c["config"]),
            )
        )
        row = dict(c, deltas=[], threads=[], slower=0)
        changed = first is None or first.get(
            _config_key(c["module"], c["run_type"], c["config"]), ["all"]
        )
        if not changed:
            row.update(outcome="same", why="")
            results.append(row)
            continue
        if i in over_cap:
            row.update(outcome="unmeasured", why="over the test limit")
            results.append(row)
            continue
        on_base = lookup is not None and all(lookup in side for side in base)
        on_head = lookup is not None and all(lookup in side for side in cur)
        if not (on_base and on_head):
            why = "not measured at every position on both sides"
            if on_head:
                why = "not measured on the base (renamed or new test?)"
            row.update(outcome="unmeasured", why=why)
            results.append(row)
            continue
        deltas, slower = [], []
        for b, h in zip(base, cur):
            bv, hv = b[lookup], h[lookup]
            deltas.append(round((hv - bv) / bv * 100, 2))
            slower.append((hv - bv) / bv > limit and hv - bv > min_cycles)
        wkey = _config_key(c["module"], c["run_type"], c["config"])
        bw, cw = base_windows.get(wkey), cur_windows.get(wkey)
        # The loop fingerprint only labels TILE_LOOP rows; the positions decide. Other markers, and TILE_LOOP rows
        # with no fingerprint, get the outcomes that say nothing about the loop code: regression or placement.
        labelled = (
            c["marker"] == "TILE_LOOP"
            and bw
            and cw
            and not any(
                str(v).startswith("no-") for v in list(bw.values()) + list(cw.values())
            )
        )
        threads = []
        if labelled:
            threads = sorted(t for t in bw if t != "nodeid" and bw.get(t) != cw.get(t))
        why = ""
        if first is not None:
            threads = changed
            moves = [(h[lookup] - b[lookup], b[lookup]) for b, h in zip(base, cur)]
            if (
                sum(d / bv for d, bv in moves) / len(moves) > limit
                and sum(d for d, _ in moves) / len(moves) > min_cycles
            ):
                outcome = "changed-slower"
            else:
                outcome = "changed-ok" if c["module"] in stable else "changed"
        elif not any(slower):
            outcome = "not-reproduced"
        elif all(slower):
            outcome = "review" if labelled and not threads else "regression"
        else:
            outcome = "partial" if threads else "placement"
        row["slower"] = sum(slower)
        row.update(outcome=outcome, why=why, deltas=deltas, threads=threads)
        results.append(row)
    return results


def _fixed(results):
    """{module: parameters with one value in all of the module's results}, left out of the tables."""
    values = collections.defaultdict(lambda: collections.defaultdict(set))
    for r in results:
        for k, v in r["config"]:
            values[r["module"]][k].add(v)
    return {
        m: {k for k, vs in params.items() if len(vs) == 1}
        for m, params in values.items()
    }


def _row(r, hidden=()):
    positions = " / ".join(f"{d:+.1f}%" for d in r["deltas"]) or "—"
    return (
        f"| {r['module']} | {_params(r['config'], hidden) or '—'} | {r['run_type']} | {positions} | "
        f"{', '.join(r['threads']) or '—'} |"
    )


_SECTIONS = (
    (
        "changed-slower",
        "Code changed and slower",
        "The code of the test changed, and the mean of the change over the code positions is above the "
        "threshold. The last column names the threads whose code changed.",
        False,
    ),
    (
        "changed",
        "Code changed in a layout-sensitive test: needs the llk-perf-accept-regression label",
        "The code of the test changed, and the mean of the change over the code positions is not above the "
        "threshold. In this test module a move of the code alone can change the time by more than the "
        "threshold, so the positions cannot clear the change.",
        False,
    ),
    (
        "changed-ok",
        "Code changed, not slower",
        "The code of the test changed, and the mean of the change over the code positions is not above the "
        "threshold.",
        True,
    ),
    (
        "same-work",
        "Code changed, no more work",
        "The code of the test changed, but on the simulator no thread executes more instructions than on the "
        "base. A change of the time is then a code-placement effect.",
        True,
    ),
    (
        "same",
        "Same code as the baseline",
        "A stage-1 regression of a test whose code did not change: a code-placement effect.",
        True,
    ),
    (
        "regression",
        "Confirmed regressions",
        "Slower at every code position. For a TILE_LOOP row, the last column names the threads whose loop code "
        "changed; INIT, UNINIT and KERNEL rows have no loop fingerprint, so it is empty for them.",
        False,
    ),
    (
        "review",
        "Slower at every position, loop code unchanged: needs a look",
        "Not caused by the loop's own instructions. Either a change outside the loop (for example a config "
        "value written in init) or a placement effect that every position shares.",
        False,
    ),
    (
        "partial",
        "Loop code changed, slower at some positions only: needs a look",
        "Probably real, but how much slower depends on where the code sits, and at least one position stays "
        "under the threshold. Not confirmed.",
        False,
    ),
    (
        "placement",
        "Code-placement effects (hardware)",
        "Slower at some code positions only: the move follows where the code sits, not what it does. For a "
        "TILE_LOOP row, the loop code also did not change. This is real hardware behaviour (branch predictor, "
        "instruction fetch or similar), reported so it is not hidden.",
        False,
    ),
    (
        "not-reproduced",
        "Not reproduced",
        "Slower at no code position when measured again.",
        True,
    ),
    ("unmeasured", "Not re-measured", "", True),
)


# A blocking gate fails on these: slower at every position, or not re-measured at all.
BLOCKING = ("changed-slower", "changed", "regression", "review", "unmeasured")


def blocks(results):
    return any(r["outcome"] in BLOCKING for r in results)


def render(results, arch, limit_note="", code_first=False):
    by = collections.defaultdict(list)
    for r in results:
        by[r["outcome"]].append(r)
    fixed = _fixed(results)
    name = f"{arch.capitalize()} stage 2" if arch else "Stage 2"
    if by["changed-slower"] or by["changed"]:
        verdict = (
            f"❌ {len(by['changed-slower']) + len(by['changed'])} with changed code"
        )
    elif by["regression"] or by["review"]:
        verdict = f"❌ {len(by['regression']) + len(by['review'])} slower at every code position"
    elif by["unmeasured"]:
        verdict = f"❌ {len(by['unmeasured'])} not re-measured"
    elif by["partial"]:
        verdict = f"⚠️ no regression at every position, {len(by['partial'])} to review"
    elif by["placement"]:
        verdict = "ℹ️ no confirmed regression, code-placement effects only"
    else:
        verdict = "✅ no confirmed regression"
    at = " / ".join(f"+{p[1:]}" for p in POSITIONS)
    head = f"| test | configuration | run type | change at positions {at} B | {'code' if code_first else 'loop code'} changed in |"
    rule = "|---|---|---|---|---|"
    lines = [
        f"## {name}: {verdict}",
        "",
        f"Stage 2 measured every {'test with changed code' if code_first else 'stage-1 regression again'} with "
        f"the TRISC code at {len(POSITIONS)} positions, on the base "
        "and on the head. All of the code moves together, so the positions of functions relative to each other "
        "do not change.",
        "",
        f"- {len(results)} {'row(s)' if code_first else 'stage-1 regression(s)'}",
    ]
    note = "The configuration column leaves out the parameters that are the same in all of a test's rows; `stage2.json` has every parameter."
    lines += [f"- {title}: {len(by[key])}" for key, title, _, _ in _SECTIONS if by[key]]
    unmeasured = collections.Counter(r["why"] for r in by["unmeasured"])
    lines += [f"  - {why}: {n}" for why, n in unmeasured.most_common()]
    over = sum(r["why"] == "over the test limit" for r in by["unmeasured"])
    if over:
        lines += [
            "",
            f"> **The confirmed count is a lower bound.** {over} stage-1 regression(s) were over the test limit "
            f"and were not re-measured. {limit_note}".rstrip(),
        ]
    if results:
        lines += ["", note]
    for key, title, text, folded in _SECTIONS:
        rows = by[key]
        if not rows:
            continue
        rows = sorted(rows, key=lambda r: -min(r["deltas"] or [r["delta_pct"]]))
        caption = f"{title}: " + (
            f"top {_TOP_N} of {len(rows)}" if len(rows) > _TOP_N else f"all {len(rows)}"
        )
        table = (
            ([text, ""] if text else [])
            + [head, rule]
            + [_row(r, fixed.get(r["module"], ())) for r in rows[:_TOP_N]]
        )
        if folded:
            lines += ["", "<details>", f"<summary>{caption}</summary>", ""] + table
            lines += ["", "</details>"]
        else:
            lines += ["", f"### {caption}", ""] + table
    return "\n".join(lines)


def _row_key(row):
    return (
        row["marker"],
        row["module"],
        row["run_type"],
        frozenset((c, _value(v)) for c, v in row["config"]),
    )


def gate(results_by_leg, legs, stage1, gate_base, leg_bases, work=()):
    """(results, notes): the stage-2 rows of every leg, plus a not-re-measured row for each stage-1 regression
    no leg reported, and the notes that explain why stage 2 cannot clear the gate.

    The merge gate blocks when notes is not empty or blocks(results). It needs a result from every leg, every leg
    compared against the gate's own baseline, and every stage-1 regression judged by some leg.
    """
    results = [row for rows in results_by_leg for row in rows]
    more = {_row_key(w): w["more"] for w in work}
    for r in results:
        if r["outcome"] in ("changed-slower", "changed") and _row_key(r) in more:
            if not more[_row_key(r)]:
                r["outcome"] = "same-work"
            elif r["outcome"] == "changed":
                r["outcome"] = "changed-ok"
    notes = []
    if not legs or len(results_by_leg) < legs:
        notes.append(f"{len(results_by_leg)} of {legs} leg(s) left a stage-2 result.")
    if len(leg_bases) < len(results_by_leg):
        notes.append(
            f"{len(results_by_leg) - len(leg_bases)} leg(s) left no record of their baseline."
        )
    other = sorted({b for b in leg_bases if b != gate_base})
    if other:
        notes.append(
            f"A leg compared against {', '.join(other)}, not the gate's baseline {gate_base or '(none)'}."
        )
    judged = {_row_key(r) for r in results}
    missing = [c for c in stage1 if _row_key(c) not in judged]
    results += [
        dict(
            c,
            deltas=[],
            threads=[],
            slower=0,
            outcome="unmeasured",
            why="no stage-2 result",
        )
        for c in missing
    ]
    return results, notes


def write_blocking(stage1, results, notes, out):
    """The stage-1 rows the gate blocks on, as a stage-1 CSV, for the Slack post. With a note, stage 2 cleared
    nothing reliably, so every row stays."""
    # Confirmed regressions first, so the Slack post lists them and reproduces one of them.
    rank = {
        _row_key(r): BLOCKING.index(r["outcome"])
        for r in results
        if r["outcome"] in BLOCKING
    }
    with open(stage1, newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    kept = [
        (rank.get(_row_key(c), len(BLOCKING)), i, row)
        for i, (row, c) in enumerate(zip(rows, read_candidates(stage1)))
        if notes or _row_key(c) in rank
    ]
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(row for _, _, row in sorted(kept, key=lambda k: k[:2]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("nodes")
    n.add_argument("--candidates", required=True)
    n.add_argument("--map", required=True)
    n.add_argument(
        "--cap", type=int, required=True, help="PLACEMENT_CAP in llk-perf-gate.yaml"
    )
    n.add_argument("--out", required=True)
    d = sub.add_parser("decide")
    d.add_argument("--candidates", required=True)
    d.add_argument("--baseline", required=True)
    d.add_argument("--current", required=True)
    d.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    d.add_argument("--min-cycles", type=float, default=DEFAULT_MIN_CYCLES)
    d.add_argument("--module-threshold", default="")
    d.add_argument("--arch", default="")
    d.add_argument(
        "--positions",
        default="",
        help="the code shifts both sides measured at, e.g. '0 4 20 36 52'",
    )
    d.add_argument(
        "--over-cap", default="", help="file of candidate indices left out by the cap"
    )
    d.add_argument(
        "--limit-note", default="", help="shown when candidates were over the cap"
    )
    d.add_argument("--report", required=True)
    for p in (n, d):
        p.add_argument("--points", default="")
        p.add_argument("--base-map", default="")
        p.add_argument("--stable", default="")
    d.add_argument("--map", default="")
    r = sub.add_parser("render")
    r.add_argument("--results", required=True, help="glob of decide's .json files")
    r.add_argument("--arch", default="")
    r.add_argument("--report", required=True)
    g = sub.add_parser(
        "gate", help="the merge gate's stage-2 verdict (exit 1: it blocks)"
    )
    g.add_argument(
        "--results", required=True, help="glob of the legs' stage2.json files"
    )
    g.add_argument(
        "--legs", type=int, required=True, help="measuring legs of this arch"
    )
    g.add_argument("--stage1", required=True, help="the gate's stage-1 regressions CSV")
    g.add_argument("--gate-base", default="", help="commit of the gate's baseline")
    g.add_argument("--bases", required=True, help="glob of the legs' stage2.base files")
    g.add_argument("--arch", default="")
    g.add_argument("--report", required=True)
    g.add_argument("--positions", default="")
    g.add_argument(
        "--blocking-csv",
        default="",
        help="write the stage-1 rows the gate blocks on here",
    )
    g.add_argument("--work", default="", help="glob of the simulator's work.json")
    w = sub.add_parser(
        "work", help="compare the simulator's instruction counts of base and head"
    )
    w.add_argument("--baseline", required=True, help="glob of .windowhash files")
    w.add_argument("--current", required=True, help="glob of .windowhash files")
    w.add_argument("--min", type=float, default=0.01)
    w.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "work":
        rows = work(
            read_window_map(glob.glob(a.baseline, recursive=True)),
            read_window_map(glob.glob(a.current, recursive=True)),
            a.min,
        )
        Path(a.out).write_text(json.dumps(rows, default=str))
        print(f"work: {len(rows)} row(s), {sum(r['more'] for r in rows)} with more")
        return 0
    if getattr(a, "positions", ""):
        global POSITIONS
        POSITIONS = tuple(f"p{shift}" for shift in a.positions.split())
    if a.cmd == "gate":
        paths = sorted(glob.glob(a.results, recursive=True))
        results, notes = gate(
            [json.loads(Path(path).read_text()) for path in paths],
            a.legs,
            read_candidates(a.stage1) if Path(a.stage1).exists() else [],
            a.gate_base,
            [
                Path(b).read_text().strip()
                for b in sorted(glob.glob(a.bases, recursive=True))
            ],
            [
                row
                for path in glob.glob(a.work, recursive=True)
                for row in json.loads(Path(path).read_text())
            ],
        )
        if a.blocking_csv and Path(a.stage1).exists():
            write_blocking(a.stage1, results, notes, a.blocking_csv)
        report = render(results, a.arch, code_first=bool(a.positions))
        if notes:
            report += "\n\n" + "\n".join(f"> ⚠️ {n}" for n in notes)
        Path(a.report).write_text(report + "\n")
        return 1 if notes or blocks(results) else 0
    if a.cmd == "render":
        results = [
            row
            for path in sorted(glob.glob(a.results, recursive=True))
            for row in json.loads(Path(path).read_text())
        ]
        Path(a.report).write_text(render(results, a.arch) + "\n")
        return 1 if blocks(results) else 0
    candidates = read_candidates(a.candidates) if Path(a.candidates).exists() else []
    window_map = read_window_map(glob.glob(a.map, recursive=True))
    code = {}
    if a.points:
        code = {
            "tests": _tests(
                read_candidates(a.points) if Path(a.points).exists() else []
            ),
            "base_map": read_window_map(glob.glob(a.base_map, recursive=True)),
        }
    if a.cmd == "nodes":
        selected, over = nodes(candidates, window_map, a.cap, **code)
        Path(a.out).write_text("".join(f"{n}\n" for n in selected))
        Path(a.out).with_suffix(".over").write_text("".join(f"{i}\n" for i in over))
        print(
            f"{len(selected)} test(s) for stage 2 from {len(candidates)} candidate point(s), "
            f"{len(over)} over the cap of {a.cap}"
        )
        return 0
    over_cap = []
    if a.over_cap and Path(a.over_cap).exists():
        over_cap = [int(x) for x in Path(a.over_cap).read_text().split()]
    results = decide(
        candidates,
        a.baseline,
        a.current,
        a.threshold,
        a.min_cycles,
        _module_thresholds(a.module_threshold),
        over_cap,
        **code,
        window_map=window_map,
        stable=a.stable.split(),
    )
    Path(a.report).write_text(
        render(results, a.arch, a.limit_note, bool(a.points)) + "\n"
    )
    Path(a.report).with_suffix(".json").write_text(json.dumps(results, default=str))
    work_keys = {
        _config_key(r["module"], r["run_type"], r["config"])
        for r in results
        if r["outcome"] in ("changed-slower", "changed")
    }
    Path(a.report).with_suffix(".nodes").write_text(
        "".join(
            sorted(
                f"{window_map[k]['nodeid']}\n" for k in work_keys & window_map.keys()
            )
        )
    )
    counts = collections.Counter(r["outcome"] for r in results)
    print("stage2", " ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return 1 if blocks(results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
