# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""glue.py: what a bus-bar part needs after its program: the readbacks, chunk_of, the CCL classification of
h3/h3-ref, part_verdict and resolve_triage_python."""
from __future__ import annotations

import functools
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

GALAXY_DIR = Path(__file__).resolve().parent  # this directory: the part programs
READBACKS = ("chunk_sched.py", "numeric_report.py")  # the readback programs a galaxy_dir needs too
READBACK_S = 60  # each readback report's own bound
TAIL_LINES = 40  # the part's own last lines, where a CCL error shows
ETH_TIMEOUT = r"Timed out while waiting for active ethernet core"
CCL_ERR = re.compile(
    ETH_TIMEOUT + r"|\| *critical *\|.*erisc"
    r"|(Traceback|^\s*File \"|RuntimeError|TT_THROW).*(all_gather|reduce_scatter|fabric|erisc|ccl)"
    r"|(all_gather|reduce_scatter|fabric|erisc|ccl).*(Traceback|RuntimeError|TT_THROW)",
    re.I,
)
HANG_ERR = re.compile(r"device timeout|potential hang detected", re.I)
HARDWARE_ERR = re.compile(
    ETH_TIMEOUT + "|" + HANG_ERR.pattern, re.I
)  # errors a crash of the test itself cannot produce
# A step that could not run for want of a part of the install (an option or test the runtime lacks, a kernel build error).
SETUP_ERR = re.compile(
    r"unrecognized arguments: [^\n]*|ERROR: (?:file or directory )?not found: [^\n]*"
    r"|fatal error: [^\n]*No such file or directory|Failed to (?:build|compile)[^\n]*|No module named [^\n]*",
    re.I,
)
FAIL_LINE = re.compile(r"\b[A-Z][A-Z0-9]* FAIL\b")  # from diag/end_open.py: a part's own failure line
LOG_LEVEL = re.compile(r"\| *(info|warning|debug|trace) *\|", re.I)  # a logged line, not an error


def resolve_triage_python(tt_metal: Path) -> str:
    """The repo venv's python, where create_venv.sh installs the triage
    requirements, else the one running the suite (the image's venv)."""
    venv = tt_metal / "python_env" / "bin" / "python"
    return str(venv) if venv.is_file() else sys.executable


def readback_lines(argv: tuple[str, ...], out: Path, gdir: Path | None = None) -> list[str]:
    """The per-chip lines of a part's readbacks, which its log does not print: chunk_sched's report of its rows (NUMERIC,
    QUIET, CHUNK and L1 FAIL by BDF and tray) and, for a ub0_repro.py part, numeric_report's of its result."""
    cmds = []
    if (out / "rows.jsonl").is_file():
        cmds.append(["chunk_sched.py", "report", str(out / "rows.jsonl")])
    if argv[0] == "ub0_repro.py" and (out / "result.json").is_file():
        cmds.append(["numeric_report.py", str(out / "result.json")])
    lines: list[str] = []
    for c in cmds:
        try:
            r = subprocess.run(
                [sys.executable, str(Path(gdir or GALAXY_DIR) / c[0]), *c[1:]],
                capture_output=True,
                text=True,
                timeout=READBACK_S,
            )
            lines += r.stdout.splitlines()
        except (
            OSError,
            subprocess.SubprocessError,
        ) as e:  # an unreadable row file is no finding: the rc still judges it
            lines.append(f"readback report not read: {e!r}")
    return lines


def _chunk_sched(gdir: Path | None = None):
    """``gdir``'s chunk_sched, the module whose report judges these rows (it imports only the standard library)."""
    return _load_sched(Path(gdir or GALAXY_DIR) / "chunk_sched.py")


@functools.cache
def _load_sched(path: Path):
    """Loaded once per path: chunk_sched puts its own directory on sys.path each time it loads."""
    spec = importlib.util.spec_from_file_location(f"chunk_sched_{abs(hash(str(path)))}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows(path: Path) -> list[dict]:
    """The JSON rows of a part's rows.jsonl (none when it is missing); a line that is not a row is skipped."""
    out = []
    for ln in path.read_text(errors="replace").splitlines() if path.is_file() else ():
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if isinstance(r, dict):
            out.append(r)
    return out


def chunk_of(rows: Path, gdir: Path | None = None, numeric: bool = False) -> dict:
    """{"chunk": k, "chunks": n} (1-based) from chunk_sched's rows of the part: the first chunk whose verify read a chip
    wrong when ``numeric``, else the chunk the load was in when it stopped; {} for a step with no chunk rows."""
    sched, rs = _chunk_sched(gdir), _rows(rows)
    n = sched.nchunks(rs)
    firsts = [c["first_chunk"] for c in sched.numeric([r for r in rs if r.get("event") == "verify"]).values()]
    ks = [k for k in firsts if k is not None] if numeric else []
    ks = ks or [r["k"] for r in rs if r.get("event") == "chunk" and isinstance(r.get("k"), int)][-1:]
    return {"chunk": min(ks) + 1, "chunks": n} if ks and n else {}


def ccl_error(lines: list[str]) -> bool:
    """True when a CCL or hang error (not a logged info line) is in *lines*."""
    return any((CCL_ERR.search(ln) or HANG_ERR.search(ln)) and not LOG_LEVEL.search(ln) for ln in lines)


def hardware_error(lines: list[str]) -> bool:
    """True when *lines* hold an ethernet timeout or a hang error (not a logged info line): evidence of a fault that a
    crash of the test does not produce, unlike a traceback or a TT_THROW line, which a setup error comes with too."""
    return any(HARDWARE_ERR.search(ln) and not LOG_LEVEL.search(ln) for ln in lines)


def rows_link_fault(rows: Path, gdir: Path | None = None) -> bool:
    """True when chunk_sched's per-chip numeric over a failed part step's rows names CCL parts alone on every chip that
    mismatched. A chip that fails a chip-local part, or mismatches with no part named, is a numeric fault and spreads h3
    to the others; a plain error is not a link fault."""
    sched = _chunk_sched(gdir)
    verifies = [r for r in _rows(rows) if r.get("event") == "verify"]
    bad = [c for c in sched.numeric(verifies).values() if c["parts"] or c["mismatched"]]
    return bool(bad) and all(c["parts"] and c["parts"] <= sched.CCL_PARTS for c in bad)


def part_verdict(st, logs_dir: Path, data: dict, why: str, hung=False, link=False, fails=(), ok=False) -> None:
    """A part step's verdict, busbar_<step>.json in the logs directory, written before the hook's after event reads it:
    step, ok, hung, link_fault, fails (its FAIL lines), seconds, why and log. A step that is not a part writes none."""
    if st.argv:
        out = {"step": st.name, "ok": ok, "hung": hung, "link_fault": link, "fails": list(fails)[:20]}
        out |= {"seconds": data["seconds"], "why": why, "log": str(logs_dir / f"busbar_{st.name}.log")}
        (logs_dir / f"busbar_{st.name}.json").write_text(json.dumps(out) + "\n")
