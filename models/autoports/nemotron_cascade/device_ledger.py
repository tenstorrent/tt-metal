# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Print timings of every device job in this run, without replaying any commands."""

import argparse
import datetime as dt
import json
import re
from pathlib import Path

MODEL = Path(__file__).resolve().parent
STAMP = "%Y%m%d-%H%M%S"
DIRECTORY = re.compile(r"(\d{8}-\d{6})-([0-9a-f]{11})")
MODULE = re.compile(r"\bnemotron_cascade(?:\.|/)((?:tt|reference|evals|serving)(?:\.|/)[_a-zA-Z0-9]+)")
EXIT = re.compile(rb"^exit (-?\d+) elapsed ([.\d]+)$", re.M)


def entries(root):
    spec = json.loads((MODEL / "run_spec.json").read_text())
    start = dt.datetime.fromisoformat(spec["started_at"]).timestamp()
    previous = start
    for folder in sorted(root.iterdir()):
        match = DIRECTORY.fullmatch(folder.name)
        if not match:
            continue
        stamp, revision = match.groups()
        when = dt.datetime.strptime(stamp, STAMP).replace(tzinfo=dt.timezone.utc)
        if when.timestamp() < int(start):
            continue
        path = folder / "job.log"
        if not path.is_file():
            yield stamp, revision, "no job log", None, None, ""
            continue
        with path.open("rb") as stream:
            header = stream.readline().decode()
            assert header.startswith(revision), path
            stream.seek(max(stream.tell(), path.stat().st_size - 4096))
            tail = stream.read()
        labels = dict.fromkeys(m.replace("/", ".") for m in MODULE.findall(header))
        description = ", ".join(labels) or "shell wrapper"
        exits = EXIT.findall(tail)
        if not exits:
            yield stamp, revision, description, None, None, ""
            continue
        rc, duration = exits[-1]
        seconds = float(duration)
        started = float(header.rsplit(maxsplit=1)[-1])
        assert 0 <= started - when.timestamp() < 30 and started >= previous, (path, previous, started)
        previous = started + seconds
        flag = ""
        if b"Unclean TT exit." in tail:
            flag = "reset notice"
        elif int(rc) < 0:
            flag = "signal"
        elif int(rc):
            with path.open("rb") as stream:
                if any(code in line for line in stream for code in (b"TT_THROW", b"TT_FATAL", b"TT_ASSERT")):
                    flag = "TT error"
        yield stamp, revision, description, int(rc), seconds, flag


def report(root):
    rows = list(entries(root))
    complete = [row for row in rows if row[4] is not None]
    failures = sum(bool(row[3]) for row in complete)
    hours = sum(row[4] for row in complete) / 3600
    resets = sum(row[5] == "reset notice" for row in complete)
    print("# Device jobs\n")
    print(
        f"{len(complete)} completed wrappers, {failures} nonzero exits, {resets} reset notices, {hours:.4f} h inside the job command.\n"
    )
    print(
        "Each UTC stamp and commit identify the archived snapshot. Times include loading, compilation, testing and subprocess teardown. Queue waits, archiving and the recovery period after an unclean exit are outside this interval. The work-item hours in [REPORT.md](REPORT.md) include concurrent CPU and device work, so these hours must not be added to them.\n"
    )
    print(
        "The exit code is the command status before the runner checks for forced engine termination. A zero exit alone does not certify any gate. Early wrappers did not log resets. Signal and TT error mark evidence in those logs, without inferring a reset. The label lists recognized entry points only, so compound shell commands can have the same label.\n"
    )
    print("| Started UTC | Commit | Entry | Hours | Exit | Recovery evidence |")
    print("|---|---|---|---:|---:|---|")
    for stamp, rev, name, rc, seconds, reset in rows:
        length = f"{seconds / 3600:.5f}" if seconds is not None else "—"
        print(f"| {stamp} | {rev} | {name} | {length} | {rc if rc is not None else '—'} | {reset or '—'} |")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/tmp/nemotron-cascade-qb2"))
    report(p.parse_args().root)
