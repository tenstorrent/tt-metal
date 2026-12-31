# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Pass/fail parsers for didt_runner, forked from the galaxy workload deployment test's gwdt_checks.py."""

import math
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path


class Status(str, Enum):
    PENDING = "PENDING"
    RUN = "RUN"
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    HANG = "HANG"
    SKIP = "SKIP"


@dataclass
class Result:
    status: Status
    reason: str = ""
    details: list[str] = field(default_factory=list)


def _summary_counts(text: str) -> dict[str, int]:
    lines = re.findall(r"^=+ (.*) in [\d.]+s", text, re.MULTILINE)
    if not lines:
        return {}
    return {k.rstrip("s"): int(n) for n, k in re.findall(r"(\d+) (\w+)", lines[-1])}


def _first(pattern: str, text: str) -> str | None:
    m = re.search(pattern, text, re.MULTILINE)
    return m.group(1).strip() if m else None


def classify_pytest(log_text: str, expected_passed: int) -> Result:
    counts = _summary_counts(log_text)
    if counts.get("skipped"):
        why = _first(r"^SKIPPED \[\d+\] [^:]+:\d+: (.*)$", log_text) or ""
        return Result(Status.FAIL, f"{counts['skipped']} skipped: {why}".rstrip(": "))
    if counts.get("failed") or counts.get("error"):
        why = _first(r"^(?:FAILED|ERROR) \S+ - (.*)$", log_text) or _first(r"^E\s+(.*)$", log_text) or "failed"
        # A metal TT_THROW's first line is only "TT_THROW @ <file>:<line>: tt::exception"; the message follows "info:".
        if why.endswith(": tt::exception") and (
            msg := _first(r"^(?:FAILED|ERROR) \S+ - .*\ninfo:\n([^(\n]*)", log_text)
        ):
            why = f"TT_THROW: {msg}"
        return Result(Status.FAIL, why)
    passed = counts.get("passed", 0)
    if passed != expected_passed:
        return Result(Status.FAIL, f"{passed} passed, expected {expected_passed}")
    return Result(Status.PASS, f"{passed} passed")


def determinism_runs(log_text: str) -> int | None:
    """Eager runs on test_mla_chunked_prefill's last determinism pass line, or None without one."""
    found = re.findall(r"Chunked prefill determinism: (\d+) eager runs", log_text)
    return int(found[-1]) if found else None


def determinism_failures(log_text: str) -> list[str]:
    """test_mla_chunked_prefill's per-(user, iter) failure lines, once each: pytest prints the pytest.fail text with
    an `E` prefix in the traceback and bare in the -rA summary."""
    found = re.findall(r"^(?:E\s+)?(user \d+ iter \d+: .*differ on chips .*?)\s*$", log_text, re.MULTILINE)
    return list(dict.fromkeys(found))


def determinism_device_ids(lines: list[str]) -> dict[int, list[str]]:
    """Device id -> what differed on it ("eager runs", "replays", "traced vs eager"), from those lines'
    `<what> differ on chips [..] (device ids [..])` parts."""
    found: dict[int, list[str]] = {}
    for line in lines:
        for what, ids in re.findall(
            r"(?:^|; |: )([a-z ]+?) differ on chips \[[^\]]*\] \(device ids \[([\d, ]*)\]\)", line
        ):
            for d in map(int, re.findall(r"\d+", ids)):
                if what not in found.setdefault(d, []):
                    found[d].append(what)
    return dict(sorted(found.items()))


TAIL_BYTES = 8 << 20


def read_tail(path: Path, nbytes: int = TAIL_BYTES) -> str:
    with open(path, "rb") as f:
        f.seek(max(0, f.seek(0, os.SEEK_END) - nbytes))
        return f.read().decode(errors="replace")


def _tree_node_ids(log_text: str) -> list[str]:
    """Full node ids from the `<Dir>/<Package>/<Module>/<Class>/<Function>` tree. The top `<Dir>` is the rootdir
    itself, so paths start below it, as in flat ids."""
    ids, stack = [], []  # stack of (indent, kind, name)
    for indent, kind, name in re.findall(r"^( *)<(Dir|Package|Module|Class|Function) (.+)>$", log_text, re.MULTILINE):
        while stack and stack[-1][0] >= len(indent):
            stack.pop()
        if kind == "Function":
            path = "/".join(n for _, k, n in stack[1:] if k != "Class")
            classes = [n for _, k, n in stack if k == "Class"]
            ids.append("::".join([path, *classes, name]))
        else:
            stack.append((len(indent), kind, name))
    return ids


def collected_node_ids(log_text: str) -> list[str]:
    """Node ids from `pytest --collect-only`, in either the tree or the flat (`f.py::x[..]`) form."""
    return _tree_node_ids(log_text) or re.findall(r"^(\S+::\S+)$", log_text, re.MULTILINE)


def missing_node_ids(wanted: list[str], collected: list[str]) -> list[str]:
    """Full ids, file included: two test files can share a test name and parametrization."""
    have = set(collected)
    return [w for w in wanted if w not in have]


def sweep_skipped_windows(log_text: str) -> int | None:
    """Windows the sweep caught an exception on: it skips them and still passes."""
    found = re.findall(r"skipped windows: (\d+) ->", log_text)
    return int(found[-1]) if found else None


_THROW = r"(TT_THROW: [^(\n]*)"


def logged_throw(log_text: str) -> str | None:
    """The first TT_THROW metal logged, up to its parenthesised details."""
    return _first(_THROW, log_text)


# Most specific first: only these name what broke; pytest's own summary often says just "1 failed".
_CHILD_FAILURE = (
    r"(Device \d+: Timeout[^.\n]*\.)",
    r"(Read 0x[0-9a-f]+ over PCIe[^\n]*)",
    _THROW,
    r"^(\w+(?:Error|Exception): .*)$",
)


_ND_LINE = re.compile(
    r"\| WARNING +\| [^\n]* - Device (\d+) "
    r"(?:PCC: |output failed its own check|tile hashes differ at (?:iteration|reference run) \d+: \d+ tiles; tiles per core: ([^\n]*))"
)
_ND_CORE = re.compile(r" - ND device (\d+) logical core \((\d+),(\d+)\)")


def nd_lines(log: Path) -> str:
    """The lines nd_before_hang reads, from the whole log: a long clean run after the ND pushes it out of read_tail."""
    with open(log, errors="replace") as f:
        return "".join(line for line in f if _ND_LINE.search(line) or _ND_CORE.search(line))


def nd_before_hang(log_text: str) -> str:
    """The devices, and cores where logged, whose outputs already differed when the step hung; "" without any. A hung
    test never reaches its end-of-run ND summary, so this reads the lines of the single checks."""
    found: dict[int, set[tuple[int, int]]] = {}
    for dev, where in _ND_LINE.findall(log_text):
        cores = found.setdefault(int(dev), set())
        cores.update((int(x), int(y)) for x, y in re.findall(r"\((\d+),(\d+)\)x\d+", where))
    for dev, x, y in _ND_CORE.findall(log_text):  # the synced loop names the cores on lines of their own
        found.setdefault(int(dev), set()).add((int(x), int(y)))
    parts = []
    for dev, cores in sorted(found.items()):
        names = f"core{'s' * (len(cores) > 1)} " + " ".join(f"({x},{y})" for x, y in sorted(cores))
        if len(cores) > 4:
            names = f"{len(cores)} cores"
        parts.append(f"device {dev}" + (f", {names}" if cores else ""))
    return f"ND before the hang: {'; '.join(parts)}" if parts else ""


def child_failure(log_text: str, rc: int) -> str:
    """Why a per-chip child failed without a triage CSV or ND lines. A killed child (Bus error, OOM) writes no
    diagnostic at all, so then the exit code is all there is."""
    for pattern in _CHILD_FAILURE:
        if why := _first(pattern, log_text):
            return why
    if _summary_counts(log_text):
        return classify_pytest(log_text, 1).reason
    if rc < 0:
        return f"killed by signal {-rc}, no diagnostic line; check dmesg"
    return f"exit code {rc}, no diagnostic line; check dmesg"


@dataclass
class GddrEdc:
    bus: str
    instance: int
    bank: int
    corr_rd: int
    corr_wr: int
    uncorr_rd: int
    uncorr_wr: int


def _telem(t: dict, key: str) -> int:
    v = t.get(key, 0)
    return int(v, 16) if isinstance(v, str) else int(v or 0)


def gddr_edc(snapshot: dict) -> list[GddrEdc]:
    """Non-zero GDDR EDC counters per chip and GDDR instance from a tt-smi snapshot, decoded as in tt-triage
    check_dram_health: GDDR_<2k>_<2k+1>_CORR_ERRS packs rd/wr bytes for instance 2k in bits 0-15 and 2k+1 in 16-31;
    GDDR_UNCORR_ERRS has an rd/wr bit pair per instance. The bank counts only enabled instances. The counters clear on
    reset, so a snapshot right after a step holds exactly that step's errors."""
    out = []
    for chip in snapshot.get("device_info") or []:
        t = chip.get("smbus_telem", {})
        enabled, uncorr, bank = _telem(t, "ENABLED_GDDR") & 0xFF, _telem(t, "GDDR_UNCORR_ERRS"), 0
        for i in range(8):
            if not (enabled >> i) & 1:
                continue
            word, shift = _telem(t, f"GDDR_{i & ~1}_{i | 1}_CORR_ERRS"), 16 if i % 2 else 0
            e = GddrEdc(
                chip.get("board_info", {}).get("bus_id", "?"),
                i,
                bank,
                (word >> shift) & 0xFF,
                (word >> (shift + 8)) & 0xFF,
                (uncorr >> (2 * i)) & 1,
                (uncorr >> (2 * i + 1)) & 1,
            )
            if e.corr_rd or e.corr_wr or e.uncorr_rd or e.uncorr_wr:
                out.append(e)
            bank += 1
    return out


def umd_metal_ids(log_text: str) -> dict[int, int]:
    """PCIe (/dev/tenstorrent) index -> metal device id, from UMD's 'Opening local chip ids/PCIe ids' line."""
    m = re.search(r"Opening local chip ids/PCIe ids: \{([\d, ]*)\}/\[([\d, ]*)\]", log_text)
    if not m:
        return {}
    metal, pcie = ([int(x) for x in g.split(",") if x.strip()] for g in m.groups())
    return dict(zip(pcie, metal))


def gddr_result(r: Result, found: list[tuple[str, GddrEdc]], metal_by_bus: dict[str, int]) -> Result:
    """Fold tt-smi GDDR EDC into a step result: uncorrected fails, corrected warns; a worse status is kept."""
    if not found:
        return r
    lines = []
    for snap, e in found:
        dev = metal_by_bus.get(e.bus)
        lines.append(
            f"dev {dev if dev is not None else '?'} ({e.bus.removeprefix('0000:')}) GDDR {e.instance} / bank {e.bank}: "
            f"corrected rd/wr {e.corr_rd}/{e.corr_wr}, uncorrected rd/wr {e.uncorr_rd}/{e.uncorr_wr} [{snap}]"
        )
    uncorrected = any(e.uncorr_rd or e.uncorr_wr for _, e in found)
    worse = Status.FAIL if uncorrected else Status.WARN
    status = worse if r.status in (Status.PASS, Status.WARN) else r.status
    reason = f"{'uncorrected' if uncorrected else 'corrected'} GDDR EDC on {len(found)} instance(s)"
    return Result(status, f"{r.reason}; {reason}" if r.reason else reason, r.details + lines)


_LOOP_LINE = re.compile(
    r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+) \| DEBUG +\| \S+ - (?:(Starting iterations)|Iteration = (\d+), done!)$"
)


def loop_seconds(log: Path) -> tuple[float, int] | None:
    """op_test_base iteration loop: seconds from "Starting iterations" to the last "Iteration = N, done!" debug line,
    and the iterations run. Streamed: a full-mesh log reaches several MB with the start near its middle."""
    start = last = None
    count = 0
    try:
        with open(log, errors="replace") as f:
            for line in f:
                if "Iteration" not in line and "Starting iterations" not in line:
                    continue
                m = _LOOP_LINE.match(line.rstrip("\n"))
                if not m:
                    continue
                ts = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f").timestamp()
                if m.group(2):
                    start, last, count = ts, None, 0
                elif start is not None:
                    last, count = ts, int(m.group(3)) + 1
    except OSError:
        return None
    if start is None or last is None:
        return None
    return last - start, count


def gtest_listed(log_text: str, test: str) -> bool:
    """test: "Suite.Name" as in a gtest filter; --gtest_list_tests prints the suite, then each name indented."""
    suite, _, name = test.partition(".")
    current = None
    for line in log_text.splitlines():
        if line and not line[0].isspace():
            current = line.strip().rstrip(".")
        elif current == suite and line.strip().split("#")[0].strip() == name:
            return True
    return False


def _gtest_failure(text: str) -> str:
    """gtest puts "unknown file" first for an exception; a metal TT_THROW's message follows "info:"."""
    if msg := _first(r"^info:\n([^(\n]*)", text):
        return f"TT_THROW: {msg.strip()}"
    lines = [l for l in text.strip().splitlines() if l.strip() and l.strip() != "unknown file"]
    return lines[0] if lines else "failed"


def classify_gtest(report: dict | None, log_text: str, rc: int) -> Result:
    """A gtest exit code passes skips and an empty filter, so the JSON report decides: every test ran and passed."""
    if report is None:
        return Result(Status.FAIL, f"no gtest JSON report; {child_failure(log_text, rc)}")
    tests = [t for s in report.get("testsuites", []) for t in s.get("testsuite", [])]
    if not tests:
        return Result(Status.FAIL, "no test matched the filter")
    skipped = [t["name"] for t in tests if t.get("result") == "SKIPPED" or t.get("status") == "NOTRUN"]
    if skipped:
        return Result(Status.FAIL, f"{len(skipped)} skipped: {', '.join(skipped)}")
    failed = [t for t in tests if t.get("failures")]
    if failed:
        text = failed[0]["failures"][0].get("failure", "")
        return Result(Status.FAIL, f"{failed[0]['name']}: {_gtest_failure(text)}")
    if rc != 0:
        return Result(Status.FAIL, f"exit code {rc} with every test passed; {child_failure(log_text, rc)}")
    return Result(Status.PASS, f"{len(tests)} passed")


# op_test_base._sweep_step_lines: one line per (clock, VDD offset) and forced device, or on a mesh where every device
# was forced, one "all N devices" line per point and device lines only for the devices that failed at it. Logged when a
# step ends and again in the summary.
_SWEEP_POINT = re.compile(
    r"AICLK\s+(?P<mhz>\d+) MHz VDD \+\s*(?P<offset>\d+) mV dev (?P<dev>\d+) \| ND (?P<k>\d+)/(?P<n>\d+) \[[^\]]*\] \| "
    r"VCORE set (?P<vcore>\d+) mV(?: \| during step VCORE (?P<vmin>\d+)/\d+/\d+ mV)?"
)
_SWEEP_ALL = re.compile(
    r"AICLK\s+(?P<mhz>\d+) MHz VDD \+\s*(?P<offset>\d+) mV all \d+ devices \| \d+ failing of (?P<n>\d+) checks \| "
)
# op_test_base._start_sweep_step label, in every clock / VDD line it logs when a step starts.
_SWEEP_STEP = re.compile(r"VF sweep: step (\d+)/(\d+) \(iterations")


def sweep_points(log_text: str, dev: int = 0) -> list[dict]:
    """Every (clock, VDD offset) point the sweep logged for device dev, once, in sweep order. A point with only an
    "all N devices" line passed on dev: no ND, and no VCORE of its own in the log."""
    points = {}  # a repeated point moves to the end, so a summary, which lists every point, sets the order
    for m in sorted([*_SWEEP_POINT.finditer(log_text), *_SWEEP_ALL.finditer(log_text)], key=lambda m: m.start()):
        point = (int(m["mhz"]), int(m["offset"]))
        if "dev" not in m.groupdict():
            passed = {"mhz": point[0], "offset": point[1], "k": 0, "n": int(m["n"])}
            points[point] = points.pop(point, passed)
            continue
        if int(m["dev"]) != dev:
            continue
        p = {k: int(m[k]) for k in ("mhz", "offset", "k", "n", "vcore")}
        if m["vmin"]:
            p["vcore_min"] = int(m["vmin"])
        points.pop(point, None)
        points[point] = p
    return list(points.values())


def sweep_lines(log: Path) -> str:
    """The lines sweep_points and sweep_last_step read, from the whole log: the synced loop logs several KB per
    iteration, so read_tail can miss the steps that finished before a hang, and the start of the step that hung."""
    with open(log, errors="replace") as f:
        return "".join(line for line in f if " MHz VDD +" in line or "VF sweep: step" in line)


def sweep_last_step(log_text: str) -> tuple[int, int] | None:
    """(step, of) of the last sweep step started: where a sweep that hung stopped."""
    found = _SWEEP_STEP.findall(log_text)
    return (int(found[-1][0]), int(found[-1][1])) if found else None


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson interval of k failures in n checks, as op_test_base reports it."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return max(0.0, c - h), min(1.0, c + h)


def fisher_greater(k0: int, n0: int, k1: int, n1: int) -> float:
    """One-sided Fisher exact p-value that k0/n0 fails more often than k1/n1."""
    total, fails = n0 + n1, k0 + k1
    denom = math.comb(total, fails)
    return sum(math.comb(n0, k) * math.comb(n1, fails - k) for k in range(k0, min(n0, fails) + 1)) / denom


def margin_verdict(points: list[dict], mhz: int) -> str:
    """At a clock that failed, +0 against every higher VDD offset pooled. points: the margin pass at that clock.

    NOT_REPRODUCED: +0 did not fail this time. MARGINAL: fewer failures with more voltage, one-sided Fisher p < 0.05.
    DEFECT: it still fails with more voltage, no significant drop. INCONCLUSIVE: no failure with more voltage, but too
    few checks for p < 0.05.
    """
    at = {p["offset"]: p for p in points if p["mhz"] == mhz and p["n"]}
    if 0 not in at or len(at) < 2:
        return "INCOMPLETE"
    base = at[0]
    k1, n1 = sum(p["k"] for o, p in at.items() if o), sum(p["n"] for o, p in at.items() if o)
    if base["k"] == 0:
        return "NOT_REPRODUCED"
    if fisher_greater(base["k"], base["n"], k1, n1) < 0.05:
        return "MARGINAL"
    return "DEFECT" if k1 else "INCONCLUSIVE"
