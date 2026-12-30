# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Compare matching host and device grammar reports without a running server."""

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    """Print a terminal table and optionally save its Markdown equivalent."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=Path, required=True)
    parser.add_argument("--device", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args(argv)
    try:
        host = json.loads(args.host.read_text())
        device = json.loads(args.device.read_text())
        title, rows = compare(host, device)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.error(f"Cannot compare reports: {exc}")

    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    print(title)
    for row in rows:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths, strict=True)).rstrip())
    if args.markdown:
        lines = [title, ""]
        rows.insert(1, ["---"] + ["---:"] * (len(widths) - 1))
        lines.extend("| " + " | ".join(row) + " |" for row in rows)
        args.markdown.write_text("\n".join(lines) + "\n")


def compare(host: dict, device: dict) -> tuple[str, list[list[str]]]:
    """Build paired run columns and changes relative to the host mean.

    Raises
    ------
    ValueError
        Reports have different workloads or inconsistent labels or run counts.
    """
    for label, report in (("host", host), ("device", device)):
        if report["grammar"] != label:
            raise ValueError(f"Expected {label}, got {report['grammar']!r}")
    config = host["config"]
    for key in config.keys() | device["config"].keys():
        if config[key] != device["config"][key]:
            raise ValueError(f"Mismatched {key}: {config[key]} vs {device['config'][key]}")
    expected = None
    for report in (host, device):
        if len(report["runs"]) != config["repetitions"]:
            raise ValueError(f"Incomplete {report['grammar']} workload")
        for run in report["runs"]:
            order = [(r["index"], r["schema_id"]) for r in run["requests"]]
            if expected is None:
                expected = [(i, name) for i, (_, name) in enumerate(order)]
            if len(order) != config["requests"] or order != expected:
                raise ValueError(f"Mismatched {report['grammar']} workload order")
    if host["summary"].keys() != device["summary"].keys():
        raise ValueError("Mismatched metrics")

    runs = list(zip(host["runs"], device["runs"], strict=True))
    title = (
        f"{config['model']} · {config['requests']} requests · " f"concurrency {config['concurrency']} · host / device"
    )
    for label, report in (("Host", host), ("Device", device)):
        placement = ", ".join(run["placement"] for run in report["runs"])
        failed = sum(bool(r["error"]) for r in report["warmup"])
        title += f"\n\n{label} placement by run: {placement}. Warmup failures: {failed}."
    rows = [
        [
            "Metric",
            *[f"Run {i + 1}" for i in range(len(runs))],
            "Host mean",
            "Device mean",
            "Host stddev",
            "Device stddev",
            "Change",
        ]
    ]
    for metric, baseline in host["summary"].items():
        candidate = device["summary"][metric]
        pairs = [f"{_value(h['metrics'][metric])} / {_value(d['metrics'][metric])}" for h, d in runs]
        before, after = baseline["mean"], candidate["mean"]
        change = "N/A" if not before or after is None else f"{100 * (after - before) / before:+.2f}%"
        rows.append(
            [
                metric,
                *pairs,
                _value(before),
                _value(after),
                _value(baseline["stddev"]),
                _value(candidate["stddev"]),
                change,
            ]
        )
    return title, rows


def _value(value: float | None) -> str:
    """Distinguish unavailable observations from measured zero."""
    return "N/A" if value is None else f"{value:.5g}"


if __name__ == "__main__":
    main()
