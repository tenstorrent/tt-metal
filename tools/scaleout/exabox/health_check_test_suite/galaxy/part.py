#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""part.py: runs one bus-bar part program of this directory for metal's load stage (a busbar_steps step with
argv), then the readbacks of its rows and result and the link-fault call of a failed h3/h3-ref mix. It prints
them as '<WORD> FAIL' lines naming chips and writes <out>/part.json. Exit code: the program's; 143 when stopped (no readbacks then).

  part.py --out DIR -- PROGRAM.py ARGS...
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import glue  # noqa: E402

NUMERIC_BDF = re.compile(r"\bNUMERIC FAIL (\S+)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("prog", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    prog = a.prog[1:] if a.prog[:1] == ["--"] else a.prog
    if not prog or "/" in prog[0] or not (HERE / prog[0]).is_file():
        print(f"part.py: ERROR: no program {prog[:1]} in {HERE}", flush=True)
        return 2
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    # the program and the readbacks (glue's subprocesses inherit os.environ) import this directory's modules
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (str(HERE), os.environ.get("PYTHONPATH", "")) if p)
    child = subprocess.Popen(
        [sys.executable, str(HERE / prog[0]), *prog[1:]],
        cwd=HERE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
    )
    stopped = []

    def _stop(sig, _frame):
        stopped.append(sig)
        child.send_signal(sig)

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    tail: list[str] = []
    for line in child.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        tail = (tail + [line.rstrip("\n")])[-glue.TAIL_LINES :]
    rc = child.wait()
    if stopped:
        return 143
    lines = glue.readback_lines(tuple(prog), out, HERE)
    for ln in lines:
        print(ln, flush=True)
    failed = rc != 0 or any(glue.FAIL_LINE.search(ln) for ln in tail + lines)
    bad = {m.group(1): ln.strip()[-160:] for ln in tail + lines for m in [NUMERIC_BDF.search(ln)] if m}
    rows = out / "rows.jsonl"
    # as metal's stage: rows naming CCL parts alone on every mismatched chip are a link fault, not chip-local numerics
    rows_link = failed and glue.rows_link_fault(rows, HERE)
    link = rows_link or (failed and not bad and glue.ccl_error(tail))
    if link:
        print(
            f"LINK FAIL {prog[0]}: CCL parts alone failed ({glue.chunk_of(rows, HERE).get('chunk', '?')})", flush=True
        )
    if failed:  # metal's CCL check reads the step's last lines, which the readbacks pushed down
        for ln in tail:  # a FAIL line already went out above: echoed again it would be a second, unnamed fail
            if not glue.FAIL_LINE.search(ln):
                print(f"part tail: {ln}", flush=True)
    data = {
        "rc": rc,
        "link_fault": link,
        "numeric": sorted(bad),
        "chunk": glue.chunk_of(rows, HERE),
    }
    (out / "part.json").write_text(json.dumps(data) + "\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())
