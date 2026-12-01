# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Compare two perf runs point by point and report the regressions.

Run it by path: ``tt_metal/tt-llk`` is not an importable package.
"""

import argparse
import csv
import glob
import json
import os
import re
import runpy
from pathlib import Path

import pandas as pd

# The naming history of every test: renamed tests and renamed CSV columns.
SCHEMA_CATALOG = (
    Path(__file__).resolve().parent.parent
    / "tests"
    / "python_tests"
    / "helpers"
    / "perf"
    / "test_schemas.py"
)

# 5 runs of one commit on Blackhole moved at most 1.9% and 25 cycles (#53752).
DEFAULT_THRESHOLD = 0.02
DEFAULT_MIN_CYCLES = 30.0

# Same names as helpers/perf/core.py, which this file cannot import.
RUN_TYPE_PRESETS = {
    "ALL_ISOLATION_MODES": ("UNPACK_ISOLATE", "MATH_ISOLATE", "PACK_ISOLATE"),
    "ALL_MODES": ("L1_TO_L1", "UNPACK_ISOLATE", "MATH_ISOLATE", "PACK_ISOLATE"),
}


def _module_thresholds(spec):
    """``perf_matmul=0.25,perf_matmul_custom=0.25`` -> {module: threshold}."""
    out = {}
    for item in filter(None, (s.strip() for s in (spec or "").split(","))):
        module, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(
                f"--module-threshold: expected module=threshold, got {item!r}"
            )
        out[module.strip()] = float(value)
    return out


def _is_metric(col):
    return col.startswith("mean(") or col.startswith("std(")


MODULE_COL = "test_module"
# The module name a frame was read under, before renames. Not part of a point's
# identity: it tells apart two old tests that now share one name.
SOURCE_COL = "_source_module"

# Raw cycles scale with these; helpers/perf/core.py reads a missing one as 1.
COUNT_COLUMNS = frozenset({"loop_factor", "tile_cnt"})


_HISTORY = None


def _naming_history():
    """``({old test name: current}, {current test: {old column: current column}})``.

    Read from the schema catalog, the one place a rename is recorded. Without it
    a renamed test or column would match no baseline point and pass unchecked, so
    a missing catalog stops the run instead of being skipped.
    """
    global _HISTORY
    if _HISTORY is None:
        if not SCHEMA_CATALOG.is_file():
            raise SystemExit(
                f"{SCHEMA_CATALOG} not found: the perf gate must check it out "
                "to match renamed tests and columns against the baseline"
            )
        catalog = runpy.run_path(str(SCHEMA_CATALOG))
        tests, columns = {}, {}
        for name in ("PERF_TEST_SCHEMAS", "PERF_TEST_SCHEMAS_QSR"):
            for current, entry in catalog[name].items():
                tests.update(entry.get("test_name_aliases", {}))
                # A name that is still a live column of the test is not an alias.
                live = set(entry.get("columns", ()))
                columns[current] = {
                    old: new
                    for old, new in entry.get("aliases", {}).items()
                    if old not in live
                }
        _HISTORY = tests, columns
    return _HISTORY


def _canonical_module(module):
    return _naming_history()[0].get(module, module)


def _canonical_columns(frame):
    """Rename each test's legacy columns to their current names.

    A legacy value never replaces one the current column already holds.
    """
    column_aliases = _naming_history()[1]
    for module in frame[MODULE_COL].dropna().unique():
        rows = frame[MODULE_COL] == module
        for old, new in column_aliases.get(module, {}).items():
            if old not in frame.columns:
                continue
            if new not in frame.columns:
                frame[new] = pd.NA
            current = frame.loc[rows, new]
            frame.loc[rows, new] = current.where(current.notna(), frame.loc[rows, old])
            frame.loc[rows, old] = pd.NA
    # Only columns emptied above go; a column no alias touched stays as it was.
    return frame.drop(
        columns=[
            c
            for module_aliases in column_aliases.values()
            for c in module_aliases
            if c in frame.columns and frame[c].isna().all()
        ]
    )


def _is_ignored(col):
    # Not part of a point's identity: timing stats, code size, and the source module.
    return _is_metric(col) or col.startswith("TEXT_SIZE(") or col == SOURCE_COL


def _run_type_of(mean_col):
    """``mean(L1_TO_L1)`` -> ``L1_TO_L1``."""
    return mean_col[len("mean(") : -1]


def _filter_run_types(medians, allowed):
    """Keep only the metrics whose run type was asked for."""
    return {k: v for k, v in medians.items() if _run_type_of(k[1]) in allowed}


def _mean_cols(columns):
    return [c for c in columns if c.startswith("mean(")]


def _config_cols(columns):
    return [c for c in columns if c != "marker" and not _is_ignored(c)]


_PAIR_POOL = {}


def _pair(pair):
    """One shared object per distinct (column, value); there are only thousands."""
    return _PAIR_POOL.setdefault(pair, pair)


def _point_key(marker, config_pairs):
    """A point's identity within one test: marker + the non-null sweep config."""
    return (
        marker,
        tuple(sorted(_pair((c, v)) for c, v in config_pairs if pd.notna(v))),
    )


def _concat(frames):
    """``(one DataFrame, its non-null config columns)``, or ``(None, [])`` for no rows."""
    frames = [f for f in frames if not f.empty]
    if not frames:
        return None, []
    df = pd.concat(frames, ignore_index=True)
    if "marker" not in df.columns:
        df = df.copy()
        df["marker"] = pd.NA
    # Drop all-null config columns so they stay out of the key, exactly as the
    # per-row null skip did, and so groupby is not handed an empty axis.
    config_cols = [c for c in _config_cols(df.columns) if df[c].notna().any()]
    return df, config_cols


def _medians(frames):
    """{(point_key, mean_col): median value} across a list of run DataFrames.

    One groupby over the concatenated frames, rather than a Python loop over
    every row of every iteration. A full sweep is tens of thousands of rows and
    the gate reads both sides of it.
    """
    df, config_cols = _concat(frames)
    if df is None:
        return {}
    mean_cols = _mean_cols(df.columns)
    if not mean_cols:
        return {}
    grouped = df.groupby(["marker", *config_cols], dropna=False, sort=False)[
        mean_cols
    ].median()

    out = {}
    id_frame = grouped.reset_index()
    n_id = 1 + len(config_cols)
    for rec in id_frame.itertuples(index=False, name=None):
        key = _point_key(rec[0], zip(config_cols, rec[1:n_id]))
        for col, val in zip(mean_cols, rec[n_id:]):
            if pd.notna(val):
                out[(key, col)] = float(val)
    return out


def _ambiguous_points(frames):
    """{point_key: source modules} for points more than one source module reports.

    Two old tests renamed to one name may both have measured the same point. A
    median over both mixes two different measurements, so the point is not compared.
    """
    df, config_cols = _concat(frames)
    if df is None or SOURCE_COL not in df.columns:
        return {}
    sources = (
        df.groupby(["marker", *config_cols], dropna=False, sort=False)[SOURCE_COL]
        .agg(lambda s: tuple(sorted(s.dropna().unique())))
        .reset_index()
    )
    n_id = 1 + len(config_cols)
    return {
        _point_key(rec[0], zip(config_cols, rec[1:n_id])): rec[n_id]
        for rec in sources.itertuples(index=False, name=None)
        if len(rec[n_id]) > 1
    }


def _module_of(path):
    """perf_x[.post|.counters].csv -> perf_x, the rule the warehouse uses for TEST_NAME."""
    return re.sub(r"\.(?:post|counters)?\.?csv$", "", os.path.basename(path)).rstrip(
        "."
    )


def _read_frames(paths):
    """Read frames and canonicalize legacy module and column names before point matching."""
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        if MODULE_COL not in frame.columns:
            frame[MODULE_COL] = _module_of(path)
        frame[SOURCE_COL] = frame[MODULE_COL]
        frame[MODULE_COL] = frame[MODULE_COL].map(_canonical_module)
        frames.append(_canonical_columns(frame))
    return frames


def _module_values(frames):
    """{(module, config column): the distinct values it takes in that module}."""
    values = {}
    for frame in frames:
        for module, rows in frame.groupby(MODULE_COL, sort=False):
            for col in _config_cols(rows.columns):
                if col == MODULE_COL:
                    continue
                present = rows[col].dropna()
                if not present.empty:
                    values.setdefault((module, col), set()).update(present.unique())
    return values


def _one_sided_constants(mine, theirs):
    """{module: columns only I have there, holding one value, so they cannot tell its points apart}."""
    # A present but empty column counts as absent (_medians drops all-null columns).
    # Per module: a column another module has says nothing about this one.
    theirs_values = _module_values(theirs)
    drop = {}
    for (module, col), values in _module_values(mine).items():
        if len(values) > 1 or (module, col) in theirs_values:
            continue
        drop.setdefault(module, set()).add(col)
    return drop


def _fill_count(frames, module, col):
    for frame in frames:
        rows = frame[MODULE_COL] == module
        if not rows.any():
            continue
        if col not in frame.columns:
            frame[col] = float("nan")
        frame.loc[rows, col] = frame.loc[rows, col].fillna(1)


def _drop_one_sided_constants(cur_frames, base_frames):
    """A column one side added with a single value keeps the other points comparable.

    Without this a new parameter rewrites the identity of every row of its test,
    so nothing matches and a whole module reads as new and missing at once.

    A count column (``loop_factor``, ``tile_cnt``) is not dropped: it scales the
    raw cycles. The side without it gets 1, the value helpers/perf/core.py assumes,
    so ``loop_factor=32`` against a test that never looped stays unmatched.
    """
    for mine, theirs in ((cur_frames, base_frames), (base_frames, cur_frames)):
        for module, cols in _one_sided_constants(mine, theirs).items():
            for col in cols & COUNT_COLUMNS:
                _fill_count(theirs, module, col)
            for frame in mine:
                rows = frame[MODULE_COL] == module
                for col in (cols - COUNT_COLUMNS) & set(frame.columns):
                    frame[col] = frame[col].astype(object).mask(rows)


def compare_runs(
    current_csvs,
    baseline_csvs,
    *,
    threshold=DEFAULT_THRESHOLD,
    min_cycles=DEFAULT_MIN_CYCLES,
    run_types=None,
    module_thresholds=None,
):
    """Median-vs-median comparison.

    Returns ``{records, regressions, improvements, new_points, missing_points, noise_filtered}``.
    ``delta`` is the fractional change vs baseline (0.12 = 12% slower, -0.12 = 12%
    faster) and ``abs_delta`` is the same change in cycles. A regression needs
    ``delta > threshold`` AND ``abs_delta > min_cycles``; an improvement is the
    mirror image. See the constants above for why both are required.

    ``noise_filtered`` counts points that cleared the percentage but not the cycle
    floor — exactly the points a relative-only rule would have failed on.

    ``ambiguous_points`` are points more than one source module reports, on either
    side, after the schema catalog maps old test names to current ones. They are
    neither compared nor counted as new or missing.

    If ``run_types`` is specified (comma-separated, e.g. "L1_TO_L1,MATH_ISOLATE"),
    only compare metrics for those run types.
    """
    cur_frames, base_frames = _read_frames(current_csvs), _read_frames(baseline_csvs)
    _drop_one_sided_constants(cur_frames, base_frames)
    ambiguous = {**_ambiguous_points(cur_frames), **_ambiguous_points(base_frames)}
    cur = {k: v for k, v in _medians(cur_frames).items() if k[0] not in ambiguous}
    base = {k: v for k, v in _medians(base_frames).items() if k[0] not in ambiguous}

    if run_types:
        allowed = set()
        for name in (t.strip() for t in run_types.split(",")):
            allowed.update(RUN_TYPE_PRESETS.get(name, (name,)))
        cur = _filter_run_types(cur, allowed)
        base = _filter_run_types(base, allowed)

    records, regressions, improvements, new_points = [], [], [], []
    noise_filtered = 0
    for (key, mean_col), cval in cur.items():
        marker, config = key
        run_type = _run_type_of(mean_col)
        point = {
            "marker": marker,
            "run_type": run_type,
            "config": config,
            "current": cval,
            MODULE_COL: dict(config).get(MODULE_COL, ""),
        }
        bval = base.get((key, mean_col))
        if bval is None:
            new_points.append(point)  # no baseline (new config / new test)
            continue
        limit = (module_thresholds or {}).get(point[MODULE_COL], threshold)
        delta = (cval - bval) / bval if bval else 0.0
        abs_delta = cval - bval
        big_enough = abs(abs_delta) > min_cycles
        if abs(delta) > limit and not big_enough:
            noise_filtered += 1
        record = {
            **point,
            "baseline": bval,
            "delta": delta,
            "abs_delta": abs_delta,
            "regression": delta > limit and big_enough,
            "improvement": delta < -limit and big_enough,
        }
        records.append(record)
        if record["regression"]:
            regressions.append(record)
        elif record["improvement"]:
            improvements.append(record)
    missing_points = []
    for key, mean_col in base:
        if (key, mean_col) in cur:
            continue
        marker, config = key
        missing_points.append(
            {
                "marker": marker,
                "run_type": _run_type_of(mean_col),
                "config": config,
                MODULE_COL: dict(config).get(MODULE_COL, ""),
            }
        )
    ambiguous_points = [
        {
            "marker": marker,
            "config": config,
            MODULE_COL: dict(config).get(MODULE_COL, ""),
            "sources": sources,
        }
        for (marker, config), sources in ambiguous.items()
    ]
    return {
        "records": records,
        "regressions": regressions,
        "improvements": improvements,
        "new_points": new_points,
        "missing_points": missing_points,
        "ambiguous_points": ambiguous_points,
        "noise_filtered": noise_filtered,
    }


def coverage_gap(result):
    """``(unmatched current, unmatched baseline, added modules, removed modules)``.

    A module on one side only is the suite changing: a test added or removed.
    A module on both sides with points that did not match is a gap the gate
    cannot vouch for, whether a leg was lost or a sweep changed shape.
    """
    compared = {r[MODULE_COL] for r in result["records"]}
    current = compared | {p[MODULE_COL] for p in result["new_points"]}
    baseline = compared | {p[MODULE_COL] for p in result["missing_points"]}
    shared = current & baseline
    return (
        [p for p in result["new_points"] if p[MODULE_COL] in shared],
        [p for p in result["missing_points"] if p[MODULE_COL] in shared],
        sorted(current - baseline),
        sorted(baseline - current),
    )


_TOP_N = 25


def _side_line(role, sha, label, iters):
    """``- baseline (v1.2 tag): `abc123` — 3 iteration(s)``; label/iters optional."""
    named = f"{role} ({label})" if label else role
    tail = f" — {iters} CSV file(s)" if iters else ""
    return f"- {named}: `{sha}`{tail}"


def _findings(rows):
    """Points that differ only in marker or run type are one finding."""
    groups = {}
    for r in rows:
        groups.setdefault((r.get(MODULE_COL, ""), r["config"]), []).append(r)
    return sorted(groups.values(), key=lambda g: -max(abs(p["delta"]) for p in g))


def _short(value):
    """`DestAccumulation.Yes` -> `Yes`, `64.0` -> `64`: the key already names the type."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = str(value)
    head, _, tail = text.partition(".")
    return tail if tail and head[:1].isupper() and head.isidentifier() else text


_FORMAT_GROUPS = (
    ("formats.input", ("formats.input_A", "formats.input_B")),
    (
        "formats.register",
        (
            "formats.register_A",
            "formats.register_B",
            "formats.sfpu_src",
            "formats.sfpu_dst",
        ),
    ),
)


def _fixed_params(records):
    """Per test, the parameters that hold one value across its whole sweep."""
    seen = {}
    for r in records:
        values = seen.setdefault(r.get(MODULE_COL, ""), {})
        for k, v in r["config"]:
            values.setdefault(k, set()).add(v)
    return {
        module: {k for k, v in values.items() if len(v) == 1}
        for module, values in seen.items()
    }


def _params(config, hidden=()):
    shown = {k: v for k, v in config if k != MODULE_COL and k not in hidden}
    for name, keys in _FORMAT_GROUPS:
        values = {shown[k] for k in keys if k in shown}
        if len(values) == 1 and all(k in shown for k in keys):
            for k in keys:
                del shown[k]
            shown[name] = values.pop()
    return ", ".join(f"`{k}={_short(shown[k])}`" for k in sorted(shown))


def _delta_table(rows, *, caption, fixed=None):
    """One line per finding, with the parameters that vary within its test."""
    fixed = fixed or {}
    lines = [
        f"## {caption}",
        "",
        "| # | test | configuration | points | markers | run types | current | baseline | Δ | Δ cycles |",
        "|--:|---|---|--:|---|---|--:|--:|--:|--:|",
    ]
    for n, g in enumerate(_findings(rows), 1):
        w = max(g, key=lambda p: abs(p["delta"]))
        module = w.get(MODULE_COL) or "?"
        markers = ", ".join(sorted({p["marker"] for p in g}))
        run_types = ", ".join(sorted({p["run_type"] for p in g}))
        config = _params(g[0]["config"], fixed.get(module, ()))
        lines.append(
            f"| {n} | {module} | {config or '—'} | {len(g)} | {markers} | {run_types} | "
            f"{w['current']:.1f} | {w['baseline']:.1f} | {w['delta'] * 100:+.1f}% | "
            f"{w.get('abs_delta', 0.0):+.0f} |"
        )
    return lines


def render_report(
    result,
    *,
    threshold,
    test,
    baseline_sha,
    current_sha,
    min_cycles=DEFAULT_MIN_CYCLES,
    baseline_iters=None,
    current_iters=None,
    baseline_label=None,
    current_label=None,
    module_thresholds=None,
    arch=None,
):
    """Markdown: the verdict, the worst findings each way, and the new points."""
    regs = sorted(result["regressions"], key=lambda r: -r["delta"])
    imps = sorted(result.get("improvements", []), key=lambda r: r["delta"])
    reg_groups, imp_groups = _findings(regs), _findings(imps)
    verdict = "❌ REGRESSIONS FOUND" if regs else "✅ no regressions"
    name = arch.capitalize() if arch else None
    lines = [
        f"# Perf compare — {test}" + (f" — {name}" if name else ""),
        "",
        f"**{name + ': ' if name else ''}{verdict}**",
        "",
        f"Rule: a point is a regression when it is **more than {threshold * 100:.0f}% "
        f"slower AND more than {min_cycles:.0f} cycles slower**. Both must hold. "
        "Comparison is median-vs-median, per (marker, run type, sweep config)."
        + (
            " Per-module thresholds: "
            + ", ".join(
                f"{m} {v * 100:.0f}%" for m, v in sorted(module_thresholds.items())
            )
            + "."
            if module_thresholds
            else ""
        ),
        "",
        _side_line("baseline", baseline_sha, baseline_label, baseline_iters),
        _side_line("current", current_sha, current_label, current_iters),
        f"- {len(result['records'])} points compared, "
        f"**{len(regs)} regressed point(s) in {len(reg_groups)} finding(s)**, "
        f"{len(imps)} improved point(s) in {len(imp_groups)} finding(s), "
        f"{len(result['new_points'])} new point(s), "
        f"{len(result['missing_points'])} point(s) the baseline has and this run does not",
    ]
    ambiguous = result.get("ambiguous_points", [])
    if ambiguous:
        sources = sorted({s for p in ambiguous for s in p["sources"]})
        lines.append(
            f"- {len(ambiguous)} point(s) are reported by more than one of "
            f"{', '.join(f'`{s}`' for s in sources)}, which now share one test name, "
            "so they are not compared."
        )
    filtered = result.get("noise_filtered", 0)
    if filtered:
        lines.append(
            f"- {filtered} point(s) moved more than {threshold * 100:.0f}% but by "
            f"{min_cycles:.0f} cycles or fewer, so they are ignored. Small markers "
            "(INIT, UNINIT) are a few hundred cycles, where a handful of cycles of "
            "jitter looks like a large percentage."
        )
    if reg_groups or imp_groups:
        lines.append(
            "- The configuration column leaves out the parameters that never change "
            "within a test; `.points.csv` has every parameter."
        )
    fixed = _fixed_params(result["records"])
    lines.append("")
    for groups, what, where, companion in (
        (reg_groups, "regression", "slower", ".regressions.csv"),
        (imp_groups, "improvement", "faster", ".points.csv"),
    ):
        if not groups:
            continue
        shown = groups[:_TOP_N]
        count = (
            f"Top {_TOP_N} of {len(groups)}"
            if len(groups) > _TOP_N
            else f"All {len(groups)}"
        )
        table = _delta_table(
            [p for g in shown for p in g],
            caption=f"{count} {what} findings ({where} on current)",
            fixed=fixed,
        )
        if len(groups) > _TOP_N:
            table += ["", f"_… and {len(groups) - _TOP_N} more — see `{companion}`._"]
        summary = table[0].removeprefix("## ")
        # Regressions are what a reader comes for, so their table starts open.
        details = "<details open>" if what == "regression" else "<details>"
        lines += [details, f"<summary>{summary}</summary>", ""]
        lines += table[2:] + ["", "</details>", ""]
    if result["new_points"]:
        lines.append(
            f"## New points ({len(result['new_points'])}) — no baseline, not counted as regressions"
        )
        lines.append(
            "_These configs/markers exist at the current commit but not at the baseline commit._"
        )
    return "\n".join(lines)


def _write_points_csv(records, path):
    """Stream records to CSV, worst delta first. One row is held at a time."""
    if not records:
        return False
    fixed = [
        "marker",
        "run_type",
        "current",
        "baseline",
        "delta_pct",
        "delta_cycles",
        MODULE_COL,
    ]
    config_cols = sorted(
        {k for r in records for k, _ in r["config"] if k != MODULE_COL}
    )
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fixed + config_cols)
        writer.writeheader()
        for r in sorted(records, key=lambda x: -x["delta"]):
            row = {
                "marker": r["marker"],
                "run_type": r["run_type"],
                "current": r["current"],
                "baseline": r["baseline"],
                "delta_pct": round(r["delta"] * 100, 2),
                "delta_cycles": round(r.get("abs_delta", 0.0), 1),
                MODULE_COL: r.get(MODULE_COL, ""),
            }
            row.update(r["config"])
            writer.writerow(row)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Compare current perf CSVs to a baseline's (usually two commits)."
    )
    ap.add_argument("--current", required=True, help="glob for current-run CSVs")
    ap.add_argument("--baseline", required=True, help="glob for baseline-run CSVs")
    ap.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"relative slowdown that counts as a regression (default {DEFAULT_THRESHOLD})",
    )
    ap.add_argument(
        "--min-cycles",
        type=float,
        default=DEFAULT_MIN_CYCLES,
        help="absolute slowdown, in cycles, that a point must ALSO exceed "
        f"(default {DEFAULT_MIN_CYCLES:.0f}). Stops small markers such as INIT "
        "from failing the gate on a few cycles of jitter. 0 disables the clause.",
    )
    ap.add_argument(
        "--run-types",
        default=None,
        help="comma-separated run types to compare (e.g. L1_TO_L1,MATH_ISOLATE). "
        "if not specified, all run types are compared.",
    )
    ap.add_argument(
        "--module-threshold",
        default="",
        help="per-module thresholds, e.g. perf_matmul=0.25,perf_matmul_custom=0.25",
    )
    ap.add_argument(
        "--require-full-coverage",
        action="store_true",
        help="fail when a point on either side was not compared",
    )
    ap.add_argument("--report", default="regression_report.md")
    ap.add_argument("--test", default="?")
    ap.add_argument("--arch", help="named in the title and the verdict")
    ap.add_argument("--baseline-sha", default="?")
    ap.add_argument("--current-sha", default="?")
    ap.add_argument(
        "--baseline-label",
        help="what the baseline side is, e.g. 'branch point on main' or the ref as typed",
    )
    ap.add_argument("--current-label", help="what the current side is")
    a = ap.parse_args(argv)

    current = sorted(glob.glob(a.current, recursive=True))
    baseline = sorted(glob.glob(a.baseline, recursive=True))

    # Exclude .post.csv files (postprocessed versions halve the cycle counts)
    current = [p for p in current if not p.endswith(".post.csv")]
    baseline = [p for p in baseline if not p.endswith(".post.csv")]

    if not current or not baseline:
        raise SystemExit(
            f"no CSVs matched (current={len(current)}, baseline={len(baseline)})"
        )

    result = compare_runs(
        current,
        baseline,
        threshold=a.threshold,
        min_cycles=a.min_cycles,
        run_types=a.run_types,
        module_thresholds=_module_thresholds(a.module_threshold),
    )

    # Fail if zero points were compared (e.g., all-new configs, run-type filter mismatch)
    if not result["records"]:
        print(
            f"❌ No points compared. "
            f"Check: run-types filter matches CSV content, run-types={a.run_types}"
        )
        raise SystemExit(1)

    report = render_report(
        result,
        threshold=a.threshold,
        min_cycles=a.min_cycles,
        test=a.test,
        baseline_sha=a.baseline_sha,
        current_sha=a.current_sha,
        baseline_iters=len(baseline),
        current_iters=len(current),
        baseline_label=a.baseline_label,
        current_label=a.current_label,
        module_thresholds=_module_thresholds(a.module_threshold),
        arch=a.arch,
    )
    with open(a.report, "w") as f:
        f.write(report + "\n")

    stem = a.report.rsplit(".", 1)[0]
    written = [a.report]
    if _write_points_csv(result["records"], f"{stem}.points.csv"):
        written.append(f"{stem}.points.csv")
    if _write_points_csv(result["regressions"], f"{stem}.regressions.csv"):
        written.append(f"{stem}.regressions.csv")

    print(report)
    print("\n(wrote " + " + ".join(written) + ")")
    # Written last, so its absence means the comparison died rather than ran.
    with open(f"{stem}.verdict.json", "w") as fh:
        json.dump(
            {
                "status": "regressed" if result["regressions"] else "clean",
                "regressions": len(result["regressions"]),
                "points": len(result["records"]),
                "new_points": len(result["new_points"]),
                "missing_points": len(result["missing_points"]),
                "ambiguous_points": len(result["ambiguous_points"]),
            },
            fh,
        )
    gap_new, gap_missing, added, removed = coverage_gap(result)
    if added or removed:
        print(
            f"Suite changed: {len(added)} module(s) added {added}, "
            f"{len(removed)} removed {removed}. Their points are reported, not compared."
        )
    if gap_new:
        print(
            f"{len(gap_new)} point(s) have no baseline, so they are reported and not "
            "compared. A point measured for the first time cannot be a regression, and "
            "the next merge baseline holds it."
        )
    ambiguous = result["ambiguous_points"]
    if a.require_full_coverage and (gap_missing or ambiguous):
        if gap_missing:
            print(
                f"\u274c {len(gap_missing)} baseline point(s) were not measured, in "
                f"modules both sides ran. {len(result['records'])} point(s) compared."
            )
        if ambiguous:
            print(
                f"\u274c {len(ambiguous)} point(s) are reported by more than one source "
                "module under one test name, so they were not compared."
            )
        raise SystemExit(2)
    # exit non-zero if regressions, so the skill/CI can gate on it
    raise SystemExit(1 if result["regressions"] else 0)


if __name__ == "__main__":
    main()
