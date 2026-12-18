# SPDX-License-Identifier: Apache-2.0
"""Export completed board jobs and refresh the budget section of REPORT.md on the CPU."""

import ast
import csv
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE / ".work"
BEGIN = "<!-- cost-start -->"
END = "<!-- cost-end -->"


def jobs():
    """The board lock serializes launch/exit. Include failures and account for incomplete lines."""
    active = None
    with (WORK / "jobs.log").open() as stream:
        for line in stream:
            if not line.endswith("\n"):
                break
            start = re.fullmatch(r"(\S+) ([0-9a-f]{40}) (\d+-[0-9a-f]+) (\[.*\])", line.strip())
            if start:
                ts, sha, job, args = start.groups()
                if active is not None:
                    raise ValueError(f"Missing exit for {active}")
                active = job
                before = datetime.fromisoformat(ts)
                command = ast.literal_eval(args)
                assert command[1] == "-m" and command[2].startswith("models.autoports.nemochonk.")
                module = command[2].split(".", 3)[3]
                argv = shlex.join([x.replace(str(HERE), "<model>") for x in command[3:]])
                continue
            stop = re.fullmatch(r"(\S+) (\d+-[0-9a-f]+) (-?\d+)", line.strip())
            if stop:
                ts, name, status = stop.groups()
                if name != active:
                    raise ValueError(f"Unexpected exit {name} during {active}")
                elapsed = (datetime.fromisoformat(ts) - before).total_seconds()
                plugin = WORK / name / "plugin_commit.txt"
                yield [
                    before.isoformat(timespec="seconds"),
                    name,
                    sha,
                    plugin.read_text().strip() if plugin.exists() else "",
                    module,
                    argv,
                    status,
                    round(elapsed / 3600, 6),
                ]
                active = None


def update():
    rows = list(jobs())
    # Keep the experimental record readable in the repository browser.
    # Completed parts stay immutable as new jobs enter the next part.
    chunk = 800
    parts = []
    for offset in range(0, len(rows), chunk):
        number = offset // chunk + 1
        name = "device_jobs.csv" if number == 1 else f"device_jobs_{number:02}.csv"
        part = rows[offset : offset + chunk]
        span = f"{offset+1}–{offset+len(part)}"
        parts.append(f"[{span}]({name})" if number == 1 else f"{span} in `{name}` (local)")
        with (HERE / name).open("w", newline="") as f:
            out = csv.writer(f, lineterminator="\n")
            out.writerow(["start_utc", "job", "commit", "plugin_commit", "module", "arguments", "exit", "device_hours"])
            out.writerows(part)
    links = ", ".join(parts)
    report = HERE / "REPORT.md"
    doc = report.read_text()
    cost = subprocess.check_output([sys.executable, str(HERE.parents[2] / "bringup/run_cost.py")], text=True).strip()
    start, mark, rest = doc.partition(BEGIN)
    if mark:
        _, end, rest = rest.partition(END)
        if not end:
            raise ValueError("Missing cost section end marker")
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    section = f"""
{BEGIN}
## Time and API-equivalent cost

Snapshot at {stamp} using bringup/run_cost.py, including subagents. Item hours follow the status line at the top of the report. Work can overlap queued board tests and background CPU reference generation. The board log covers all {len(rows)} completed attempts, including {sum(r[-2]!='0' for r in rows)} nonzero exits. See entries {links}. Durations in that log exclude time waiting for the lock and any reset between attempts. Paths beginning with \u0060<model>\u0060 refer to this model folder. A blank plugin revision predates separate plugin logging.

{cost}
{END}
"""
    report.write_text(start.rstrip() + "\n" + section + "\n" + rest.lstrip("\n"))


if __name__ == "__main__":
    update()
