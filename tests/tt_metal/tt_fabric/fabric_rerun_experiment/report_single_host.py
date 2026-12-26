# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Write a local HTML report beside the raw single-host experiment outputs."""

import argparse
import json
from html import escape
from pathlib import Path
from urllib.parse import quote


def verdict(value):
    return {True: "Pass", False: "Fail", None: "Unscored"}[value]


def render_pair(path, record):
    number = record["pair"]
    folder = path.parent / f"pair-{number:03}"
    link = f"{quote(path.parent.name)}/{folder.name}"
    rerun = record.get("rerun", {})
    timing = rerun.get("open_s")
    timings = f"{timing:.3f}" if timing is not None else "—"
    native = []
    for phase in ("run", "rerun"):
        result = record.get(phase, {})
        if "routers" in result:
            statuses = [r["status"] for r in result["routers"].values()]
            native.append(f"{statuses.count(result['terminated_value'])}/{len(statuses)}")
    notes = [record["error"]] if "error" in record else []
    first = record.get("run", {})
    if first.get("collectives", 0) > 1:
        notes.append(f"{first['collectives']:,} checked all-gathers in {first['work_s']:.2f} s")
    if first.get("queued_before_close"):
        notes.append(f"{first['queued_before_close']} additional all-gathers submitted before close")
    if "ranks_passed" in first:
        notes.append(
            f"Traffic completed on ranks {first['ranks_passed']} in the run and {rerun.get('ranks_passed', [])} in the rerun"
        )
    for name in ("C1", "C2"):
        if name in record:
            c = record[name]
            notes.extend(f"{name} {issue}" for issue in c["issues"])
            if c["shm_added"] or c["shm_removed"]:
                notes.append(f"{name} shared-memory names +{len(c['shm_added'])} / −{len(c['shm_removed'])}")
    artifacts = " · ".join(
        f'<a href="{link}/{item}">{item.split(".")[0]}</a>'
        for item in ("C0.json", "run.log", "C1.json", "rerun.log", "C2.json")
        if (folder / item).exists()
    )
    return (
        f"<tr><td>{number}</td><td>{verdict(record['r5'])}</td><td>{verdict(record['r6'])}</td>"
        f"<td>{timings}</td><td>{' → '.join(native) or '—'}</td><td>{escape(' • '.join(notes))}</td><td>{artifacts}</td></tr>"
    )


def plot_open_times(paths, output):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8.5, 3.2), layout="constrained")
    ax = figure.subplots()
    count = 0
    for name, label, color, marker in (("S0", "All-gather", "#2851a0", "o"), ("S5", "Idle", "#a34e1e", "^")):
        if name not in paths:
            continue
        pairs = json.loads(paths[name].read_text())["pairs"]
        points = [
            (2 * pair["pair"] - offset, pair[phase]["open_s"])
            for pair in pairs
            for phase, offset in (("run", 1), ("rerun", 0))
            if pair.get(phase, {}).get("open_s") is not None
        ]
        if points:
            x, y = zip(*points)
            ax.scatter(x, y, label=label, color=color, marker=marker, s=32, alpha=0.77)
            count += len(points)
    if not count:
        return ""
    ax.set(xlabel="Open number within each campaign", ylabel="Mesh open time (s)", ylim=(0, None))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.18)
    ax.legend(frameon=False)
    figure.savefig(output / "open-times.png", dpi=160)
    return '<h2>Mesh open times on the QuietBox 2</h2><img style="max-width:100%" src="open-times.png" alt="Mesh open times for the S0 all-gather and S5 idle campaigns, in process launch order">'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    paths = sorted(args.results.glob("*/summary.json"))
    if not paths:
        parser.error("No campaign summaries under the results directory")
    sections = []
    pairs = []
    for path in paths:
        data = json.loads(path.read_text())
        pairs.extend(data["pairs"])
        name = path.parent.name
        rows = "".join(render_pair(path, p) for p in data["pairs"])
        meta = f"{data['host']} · {data['commit'][:12]} · {data['case']}"
        elapsed = data["finished"] - data["started"]
        baseline = data.get("baseline_open_s")
        timing_reference = "" if baseline is None else f" · Open reference {baseline:.3f} s"
        sections.append(
            f'<h2>{escape(name)}</h2><p>{escape(meta)} · Elapsed {elapsed:.1f} s{timing_reference} · <a href="{quote(name)}/summary.json">Campaign JSON</a></p>'
            "<table><thead><tr><th>Pair</th><th>R5</th><th>R6</th><th>Rerun open (s)</th>"
            "<th>Routers terminated after each close</th><th>Observations</th><th>Evidence</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>"
        )
    html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Single-host fabric rerun measurements</title>
<style>body{font:1rem/1.5 system-ui;margin:2rem auto;padding:0 1rem;max-width:78rem;color:#172333}
table{border-collapse:collapse;display:block;overflow:auto}td,th{text-align:left;border-bottom:1px solid #ccd4db;padding:.4rem .7rem}
a{color:#175383}th{background:#eef3f6}h2{margin-top:2rem}</style>
<h1>Single-host fabric rerun measurements</h1>
<p>R5 records whether the fresh process reopened the mesh and finished its workload without a reset.
R6 checks the 16 link endpoints, retrain, CRC and uncorrectable FEC deltas, and a rerun open within 1.5× the baseline.
Native C++ process time includes traffic and close, so its open time is unscored.
C0 is before the first job, C1 after it and C2 after the rerun. The campaign JSON contains endpoint counter deltas
including corrected FEC, resends and drops. The native router column counts TERMINATED status words after each exit.</p>
"""
    scores = []
    for key in ("r5", "r6"):
        counts = [sum(pair[key] is score for pair in pairs) for score in (True, False, None)]
        scores.append(f"{key.upper()} · {counts[0]} passed, {counts[1]} failed, {counts[2]} unscored")
    totals = f"<p><strong>{len(pairs)} hardware pair attempts</strong> · {' · '.join(scores)}</p>"
    chart = plot_open_times({p.parent.name: p for p in paths}, args.results)
    extras = ""
    for item, label in (
        ("S6/mid-soak", "All-port census during the soak"),
        ("S6/mid-soak/host-locks.json", "Device holders and UMD owner records during traffic"),
        ("idle-control/diff.json", "Counter changes during an idle interval"),
        ("mock-verified/dual-host-summary.json", "Two-rank mock control-plane results"),
        ("galaxy-access.json", "Galaxy and Slurm availability from the test host"),
    ):
        path = args.results / item
        if path.is_dir():
            path = next((p for p in path.glob("*.json") if p.name != "host-locks.json"), path)
        if path.is_file():
            extras += f'<li><a href="{quote(str(path.relative_to(args.results)))}">{label}</a></li>'
    if extras:
        sections.append(f"<h2>Additional evidence</h2><ul>{extras}</ul>")
    (args.results / "report.html").write_text(html + totals + chart + "\n".join(sections) + "</html>\n")


if __name__ == "__main__":
    main()
