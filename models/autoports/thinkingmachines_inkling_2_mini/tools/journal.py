# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Publish timing and public build options from the frozen device job log."""

import argparse
import collections
import datetime
import json
import re
from pathlib import Path

MODEL = "models.autoports.thinkingmachines_inkling_2_mini."
SHAPES = {
    "--batch",
    "--batches",
    "--context",
    "--contexts",
    "--length",
    "--lengths",
    "--rows",
    "--groups",
    "--group",
    "--width",
    "--pool",
    "--visits",
    "--qkv-planes",
    "--route-planes",
}
FLAGS = {
    "--speed",
    "--speed-long",
    "--speed-buckets",
    "--cold-lengths",
    "--hybrid",
    "--scheduled",
    "--resume",
    "--evaluation",
    "--controls",
    "--dynamic",
    "--chunk-trace",
    "--last-row",
    "--coalesce",
    "--profile",
    "--timing",
    "--compare",
    "--warm",
    "--stress",
}


def describe(command):
    """Discard all paths, external arguments, request IDs and free-form text."""
    module = next((word[len(MODEL) :] for word in command if word.startswith(MODEL)), "standalone")
    assert re.fullmatch(r"[a-zA-Z0-9_.]+", module)
    options = []
    keys = []
    numeric = False
    for word in command:
        if numeric and word.isdecimal():
            keys.append(str(int(word)))
        else:
            numeric = word in SHAPES
            if numeric or word in FLAGS:
                keys.append(word[2:])
            if re.fullmatch(r"INK(?:LING)?_[A-Z0-9_]+", word):
                options.append(word)
    return module, " ".join(keys), tuple(options)


def index(path):
    builds = {}
    totals = collections.Counter()
    rows = []
    last = None
    for line in path.read_text().splitlines():
        item = json.loads(line)
        start, end = [
            datetime.datetime.fromisoformat(item[x]).astimezone(datetime.timezone.utc) for x in ("start", "end")
        ]
        if start > end or (last is not None and start < last):
            raise ValueError("Overlapping or reversed intervals in serial device ledger")
        last = end
        seconds = (end - start).total_seconds()
        result = int(item["rc"])
        totals["exit 0" if result == 0 else "signal" if result < 0 else "nonzero"] += seconds
        module, keys, options = describe(item["command"])
        build = builds.setdefault(options, len(builds) + 1) if options else "–"
        sha = item["commit"]
        assert re.fullmatch("[0-9a-f]{40}", sha)
        rows.append(
            f"| {len(rows)+1} | {start:%m-%d %H:%M:%S} | {sha[:11]} | {module} | {keys} | {build} | {result} | {seconds:.1f} | {seconds/3600:.5f} |"
        )
    heading = [
        "# Device job ledger",
        "",
        f"{len(rows)} completed jobs through {last:%Y-%m-%d %H:%M:%S} UTC. Total {sum(totals.values())/3600:.4f} device hours.",
        "",
        "Each line measures command start through exit, including JIT, setup, checks, and any triage. Queue time, snapshot setup and post-exit board resets are outside the interval. A zero exit code records completion only. See [REPORT.md](REPORT.md) for estimates, kernel timings, failures, accuracy and decisions.",
        "",
        "The shape column lists selected numeric or boolean CLI options. Build references index the explicit command-line kernel options below. Module defaults and flags internal to a probe are defined in its recorded commit. The command arguments themselves remain private.",
        "",
        "| Job | UTC | Revision | Module | Shape or checks | Build | Exit | Seconds | Hours |",
        "|---:|---|---|---|---|---:|---:|---:|---:|",
    ]
    tail = ["", "## Explicit kernel options", "", "In argument order, including comparison variants.", ""]
    tail.extend(f"{n}. `{' '.join(opts)}`" for opts, n in builds.items())
    return "\n".join(heading + rows + tail) + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ledger", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(index(args.ledger))
