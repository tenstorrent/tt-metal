# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Tabulate and plot the speed / quality trade-off of a model's optimizations.

    python -m models.tt_dit.tools.perf_tradeoff table  [PATH ...] [--format md|csv|html] [filters]
    python -m models.tt_dit.tools.perf_tradeoff plot   [PATH ...] [--out plots.html|plot.svg|plot.png] [--speed ...] [--quality ...]
    python -m models.tt_dit.tools.perf_tradeoff report [PATH ...] --out report.html

A PATH is a spec tree (default: models/tt_dit/perf_specs), a test_config.json, a harness result.json or
a run's output directory. Spec values are the `baseline` fields; a result.json replaces them for the
same spec id, so pass runs after the specs to see fresh numbers.

Each row is one configuration (an accuracy mode of a model component on a machine and input case).
Reference-free metrics are one column group; each reference's comparison metrics are another, headed
by what they are compared against.

Plots put a speed metric on x and a quality metric on y, one plot per quality metric and per (model,
component, machine, case); time increases to the right. Frontier points (filled) are the
configurations no other one beats on both axes.

Filters: --model, --component, --machine, --case, --mode (each repeatable). Accuracy modes are shown by
name, except `nocache` (the model's defaults, i.e. main), shown as "baseline main"; `--label MODE=TEXT`
renames one for display. Spec ids and the reference cache are unaffected.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from models.tt_dit.perf import tradeoff
from models.tt_dit.perf.spec import SPECS_ROOT

DEFAULT_SPEED = ["time.total_s", "time.speedup"]
# What tables and plots call an accuracy mode; --label overrides or adds to these.
DEFAULT_LABELS = {"nocache": "baseline main"}
# The accuracy mode drawn as the baseline (an orange diamond) on every plot; --baseline overrides.
DEFAULT_BASELINE = "nocache"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("paths", nargs="*", type=Path, help=f"spec trees, configs or runs (default {SPECS_ROOT})")
        for name in ("model", "component", "machine", "case", "mode"):
            p.add_argument(f"--{name}", action="append", help=f"keep only this {name} (repeatable)")
        p.add_argument("--out", type=Path, help="write here instead of stdout")
        p.add_argument(
            "--label",
            action="append",
            default=[],
            metavar="MODE=TEXT",
            help="show accuracy mode MODE as TEXT (repeatable; default nocache=baseline main)",
        )
        p.add_argument(
            "--baseline",
            action="append",
            metavar="MODE",
            help=f"plot this accuracy mode (by name or label) in the baseline style (repeatable; default {DEFAULT_BASELINE})",
        )
        p.add_argument("--all", action="store_true", help="table: include configurations with no values")

    def plot_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--speed",
            action="append",
            help="x axis: the first of these with enough points (repeatable; default time.total_s, then "
            "time.speedup)",
        )
        p.add_argument(
            "--quality", action="append", help="y axis: one plot per metric (repeatable; default every quality metric)"
        )

    t = sub.add_parser("table", help="metrics by configuration")
    common(t)
    t.add_argument("--format", choices=("md", "csv", "html"), help="default: from --out's suffix, else md")
    t.add_argument("--metrics", action="append", help="only these metrics or prefixes, e.g. quality.vbench.")

    p = sub.add_parser("plot", help="speed vs quality, with the frontier")
    common(p)
    plot_args(p)

    r = sub.add_parser("report", help="the table and the plots in one HTML page")
    common(r)
    plot_args(r)
    r.add_argument("--metrics", action="append", help="table columns: only these metrics or prefixes")
    r.add_argument("--title", default="Optimization trade-offs")
    return parser.parse_args(argv)


def write(text: str, out: Path | None) -> None:
    if out is None:
        sys.stdout.write(text)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
        print(f"wrote {out}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    paths = args.paths or [SPECS_ROOT]
    try:
        collection = tradeoff.collect(paths)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    collection.names = dict(DEFAULT_LABELS)
    for item in args.label:
        mode, sep, text = item.partition("=")
        if not sep or not mode:
            print(f"error: --label wants MODE=TEXT, got {item!r}", file=sys.stderr)
            return 2
        collection.names[mode] = text
    baselines = args.baseline or [DEFAULT_BASELINE]
    by_label = {v: k for k, v in collection.names.items()}
    collection.baselines = {by_label.get(b, b) for b in baselines}
    collection = collection.filtered(
        model=args.model, component=args.component, machine=args.machine, case=args.case, mode=args.mode
    )
    if not collection.entries:
        print("error: no configurations match", file=sys.stderr)
        return 2
    sources = [str(p) for p in paths]

    if args.command == "table":
        t = tradeoff.table(collection, args.metrics, include_empty=args.all)
        fmt = args.format or (args.out.suffix.lstrip(".") if args.out and args.out.suffix else "md")
        if fmt == "html":
            text = tradeoff.render_html(collection, t, None, title="Metrics by configuration", sources=sources)
        elif fmt == "csv":
            text = tradeoff.render_csv(t)
        else:
            text = tradeoff.render_markdown(t)
        write(text, args.out)
        return 0

    plot_list = tradeoff.plots(collection, args.speed or DEFAULT_SPEED, args.quality)
    if not plot_list:
        print("error: no group has two configurations with both a speed and a quality value", file=sys.stderr)
        return 1
    if args.command == "plot":
        if args.out is not None and args.out.suffix in (".svg", ".png"):
            # One file per plot: <stem>.<n>.<suffix> when there are several.
            for i, plot in enumerate(plot_list):
                out = args.out if len(plot_list) == 1 else args.out.with_suffix(f".{i}{args.out.suffix}")
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(tradeoff.render_plot(plot, collection, fmt=args.out.suffix[1:]))
                print(f"wrote {out}: {plot.quality} vs {plot.speed}", file=sys.stderr)
            return 0
        text = tradeoff.render_html(collection, None, plot_list, title="Speed vs quality", sources=sources)
        if args.out is None:
            for p in plot_list:
                front = " > ".join(x.label for x in p.frontier)
                print(f"{' · '.join(p.group)}  {p.quality} vs {p.speed}: frontier {front}")
            return 0
        write(text, args.out)
        return 0

    t = tradeoff.table(collection, args.metrics, include_empty=args.all)
    write(tradeoff.render_html(collection, t, plot_list, title=args.title, sources=sources), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
