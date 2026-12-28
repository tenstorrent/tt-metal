# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Runs the per-op tests beside this file and writes the result of every case to STATUS_<platform>.md
beside it: ttsim when TT_METAL_SIMULATOR is set, else ARCH_NAME (default blackhole). A case the run
does not run keeps its result from an earlier run; delete STATUS_<platform>.json to start over.

pytest runs in a child process: ttsim aborts the process on a feature it lacks. A case that kills the
child fails with the last error line it printed, and a new child goes on with the cases after it.
A hung kernel waits forever unless TT_METAL_OPERATION_TIMEOUT_SECONDS is set, which ttsim runs leave at 0
(no timeout) as simulated ops are slow: a case that runs OP_TESTS_CASE_TIMEOUT seconds (default 600 on
ttsim, off elsewhere) is killed the same way and fails as a hang.
On ttsim each case gets a process of its own (OP_TESTS_ONE_PER_PROCESS, default 1 on ttsim, 0 elsewhere):
there the first program after a device is closed and opened again in the same process hangs.

OP_TESTS_DONE_FILE=<file> keeps the list of cases run in that file: a run with the same file skips them.

usage: python run_op_tests.py [pytest args, e.g. -k softmax]
"""

import collections
import datetime
import fcntl
import functools
import importlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import zlib

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
# The child prints it before each case: the parent keeps only the running case's output.
_START = "[op test] "
FALLBACK_MODULE = "models.experimental.bevformer.quasar.tt.tt_host_fallback"
# The port: its model sources hold the call sites the cases are named by.
_PORT = os.path.dirname(os.path.dirname(HERE))
# ttsim runs go without an operation timeout, so a hung kernel waits forever there.
_CASE_TIMEOUT = float(os.environ.get("OP_TESTS_CASE_TIMEOUT", "600" if os.environ.get("TT_METAL_SIMULATOR") else "0"))
# ttsim hangs on the first program after the device is closed and opened again in one process, which the
# function-scoped device fixture does between cases.
_ONE_PER_PROCESS = (
    os.environ.get("OP_TESTS_ONE_PER_PROCESS", "1" if os.environ.get("TT_METAL_SIMULATOR") else "0") == "1"
)


def _checkout_root(path):
    """The tt-metal checkout holding ``path``: the nearest directory above it with a tt_metal directory."""
    path = os.path.abspath(path)
    while not os.path.isdir(os.path.join(path, "tt_metal")):
        parent = os.path.dirname(path)
        assert parent != path, "no tt-metal checkout above this file"
        path = parent
    return path


# The tt-metal checkout, cut from the paths in error messages.
_ROOT = _checkout_root(HERE) + os.sep


class _Results:
    """The result of each test case: passed, xfail, failed or skipped, why, the device op it called, and the
    commit and simulator it ran on.

    Kept in STATUS_<platform>.json across runs, so a run of some cases (-k, or a run split to fit a
    job time limit) updates those and keeps the others' last result. Saved after each case: a killed
    run keeps what it ran.
    """

    def __init__(self, platform, pytest_args):
        self.platform = platform
        self.pytest_args = pytest_args
        self.state = os.path.join(HERE, f"STATUS_{platform}.json")
        self.cases = self._saved()
        # The cases this process ran: a save writes only these over what is on disk then, so
        # runs of other cases at the same time keep their results.
        self.updates = {}
        self.collected = set()
        self.not_passed = set()
        self.ran = set()
        self.done = os.environ.get("OP_TESTS_DONE")
        if self.done and os.path.exists(self.done):
            with open(self.done) as stream:
                self.ran = set(stream.read().split())
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=HERE)
        self.commit = commit.stdout.strip() or "?"
        # The port's code as run differs from the commit: the STATUS files, which a run rewrites, do not count.
        port = os.path.dirname(os.path.dirname(HERE))
        changes = subprocess.run(
            ["git", "status", "--porcelain", "--", port, ":(exclude)" + os.path.join(HERE, "STATUS_*")],
            capture_output=True,
            text=True,
            cwd=HERE,
        )
        if changes.stdout.strip():
            self.commit += " + uncommitted changes in quasar/"
        self.simulator = _simulator()
        self.build = ", ".join(filter(None, (self.commit, self.simulator)))

    def _saved(self):
        if not os.path.exists(self.state):
            return {}
        with open(self.state) as stream:
            # A result saved before the device op or the build was recorded has none.
            return {nodeid: (*case, "", "")[:4] for nodeid, case in json.load(stream).items()}

    def record(self, nodeid, case):
        # A build error names kernels by their path in the cache of whoever ran the case.
        cache = os.environ.get("TT_METAL_CACHE", "").rstrip("/")
        if cache:
            case = [re.sub(re.escape(cache) + r"(?![\w.-])", "<TT_METAL_CACHE>", text) for text in case]
        self.cases[nodeid] = self.updates[nodeid] = (*case, self.build)

    def pytest_itemcollected(self, item):
        self.collected.add(item.nodeid)

    def pytest_runtest_logstart(self, nodeid):
        with open(os.environ["OP_TESTS_RUNNING"], "w") as stream:
            stream.write(nodeid)
        print(f"\n{_START}{nodeid}", flush=True)

    def pytest_sessionstart(self, session):
        self.session = session

    def pytest_runtest_logfinish(self, nodeid):
        os.remove(os.environ["OP_TESTS_RUNNING"])
        with open(self.done, "a") as stream:
            stream.write(nodeid + "\n")
        if _ONE_PER_PROCESS:
            self.session.shouldstop = "one case per process"

    def pytest_runtest_logreport(self, report):
        if report.when != "call" and report.passed:
            return
        if report.skipped and hasattr(report, "wasxfail"):
            outcome, why = "xfail", report.wasxfail
        elif report.skipped:
            outcome, why = "skipped", report.longrepr[2] if isinstance(report.longrepr, tuple) else ""
        elif report.failed:
            crash = getattr(report.longrepr, "reprcrash", None)
            outcome, why = "failed", _why(crash.message if crash is not None else str(report.longrepr))
        else:
            outcome, why = "passed", ""
        # The first result that is not a pass, so that a teardown error does not hide the call's failure; a failure
        # after an xfail or a skip still counts.
        if report.nodeid not in self.not_passed or (outcome == "failed" and self.cases[report.nodeid][0] != "failed"):
            self.record(report.nodeid, (outcome, why, _device_op(_case(report.nodeid)[0])))
        if outcome != "passed":
            self.not_passed.add(report.nodeid)
        self.ran.add(report.nodeid)
        self.save()

    def pytest_sessionfinish(self):
        self.save()

    def save(self, report=True):
        # Runs of other cases at the same time save too: the lock keeps one from writing over a result
        # another saved between its read and its write, and the rename lets a reader see only a whole file.
        lock = os.path.join(tempfile.gettempdir(), f"op_tests_{zlib.crc32(self.state.encode()):08x}.lock")
        with open(lock, "w") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            cases = {**self._saved(), **self.updates}
            self.cases = {nodeid: case for nodeid, case in cases.items() if _generated(nodeid)}
            with open(self.state + ".tmp", "w") as stream:
                json.dump(self.cases, stream, indent=0, sort_keys=True)
                stream.write("\n")
            os.replace(self.state + ".tmp", self.state)
            if report:
                md = os.path.join(HERE, f"STATUS_{self.platform}.md")
                with open(md + ".tmp", "w") as stream:
                    stream.write(_report(self))
                os.replace(md + ".tmp", md)


def _simulator():
    """The simulator's commit and when its library was built. The library is built by hand: a pull without a
    build moves the checkout past what the library runs, which the build time shows."""
    library = os.environ.get("TT_METAL_SIMULATOR")
    if not library or not os.path.exists(library):
        return None
    name = os.path.basename(library)
    built_at = os.path.getmtime(library)
    built = f"{name} built {datetime.datetime.fromtimestamp(built_at, datetime.timezone.utc):%Y-%m-%d %H:%M} UTC"
    where = os.path.dirname(os.path.realpath(library))
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=where)
    if head.returncode:
        return f"ttsim {built}"
    # When the checkout last moved to its HEAD: the commit's own date says when it was written upstream.
    moved = subprocess.run(
        ["git", "reflog", "-1", "--date=unix", "--format=%gd"], capture_output=True, text=True, cwd=where
    )
    moved_at = re.search(r"\{(\d+)\}", moved.stdout)
    before = ", before that commit was checked out" if moved_at and built_at < int(moved_at.group(1)) else ""
    return f"ttsim {head.stdout.strip()} ({built}{before})"


@functools.cache
def _source(name):
    path = os.path.join(HERE, name)
    return open(path).read() if os.path.exists(path) else ""


def _generated(nodeid):
    """Whether the test files still hold the case: a regeneration drops the calls the model no longer makes."""
    case = _case(nodeid)[1]
    return f'id="{case}"' in _source(os.path.basename(nodeid.split("::")[0]))


def _case(nodeid):
    """``test_add.py::test_add[tt_head_104-device_params0]`` as ``add tt_head_104``."""
    match = re.search(r"test_(\w+)\.py::test_\w+\[(.*?)(-device_params\d+)?\]", nodeid)
    return (match.group(1), match.group(2)) if match else (nodeid, "")


@functools.cache
def _device_op(op):
    """The ttnn op ``qttnn.<op>`` calls in this build: a fork op takes over the name once it exists, so a
    result holds the one it ran."""
    qttnn = importlib.import_module(FALLBACK_MODULE).qttnn
    return getattr(qttnn, op).device_name


@functools.cache
def _model_files():
    """File name -> path of the port's model sources, for links to call sites. A call site names its file
    without the directory, so a name two files share gets no link."""
    found = collections.defaultdict(list)
    for root, dirs, files in os.walk(_PORT):
        dirs[:] = [d for d in dirs if d not in ("tests", "__pycache__")]
        for name in files:
            if name.endswith(".py"):
                found[name].append(os.path.join(root, name))
    return {name: paths[0] for name, paths in found.items() if len(paths) == 1}


def _case_param(test_file, case):
    """The line of the case's pytest.param in its test file, and the model call sites the param lists first."""
    lines = _source(test_file).splitlines()
    for end, line in enumerate(lines):
        if re.search(rf"""\bid=["']{re.escape(case)}["']""", line):
            starts = [i for i in range(end) if "pytest.param(" in lines[i]]
            if not starts:
                return None, []
            sites = "\n".join(lines[starts[-1] : end]).split("]")[0]
            return starts[-1] + 1, re.findall(r"""["']([\w.]+\.py:\d+)["']""", sites)
    return None, []


def _link(text, path, line=None):
    return f"[{text}]({os.path.relpath(path, HERE)}{f'#L{line}' if line else ''})"


def _site_link(site):
    name, line = site.split(":")
    path = _model_files().get(name)
    return _link(site, path, line) if path else site


def _why(message):
    """A device error without its backtrace, which runs to kilobytes, and with paths from the
    checkout: what failed and its info line."""
    return message.split("\nbacktrace:")[0].replace(_ROOT, "").strip()


def _cell(text, limit=300):
    text = " ".join(str(text).split()).replace("|", "\\|")
    return text if len(text) <= limit else text[: limit - 3] + "..."


# Where the cause of a failure lies: who fixes it.
AREAS = ("ttsim", "ttnn op", "LLK", "tt-metal runtime", "port")


@functools.cache
def _triage():
    """The diagnosed failures in triage.json beside this file. A diagnosis takes evidence the error text does
    not hold (a bisect, the simulator's check, the op's source), so the entries are written by hand; a failure
    no entry matches is untriaged."""
    path = os.path.join(HERE, "triage.json")
    if not os.path.exists(path):
        return []
    with open(path) as stream:
        entries = json.load(stream)
    for entry in entries:
        if entry["area"] not in AREAS:
            raise ValueError(f"{path}: area {entry['area']!r} is not one of {AREAS}")
    return entries


def _diagnosis(platform, op, device_op, case, why):
    """The area and the cause and fix of the first entry of triage.json whose platform, op, case and error
    pattern the failure matches; an entry gives only the keys it matches on."""
    for entry in _triage():
        if entry.get("platform", platform) != platform or case not in entry.get("cases", [case]):
            continue
        if entry.get("op", op) not in (op, device_op) or not re.search(entry.get("error", ""), why):
            continue
        area = entry["area"] if entry.get("verified") else f"{entry['area']} (suspected)"
        return area, f"{entry['cause']} Fix: {entry['fix']}"
    return "untriaged", ""


def _report(results):
    # A case without a result: a killed or crashed run stopped before it.
    cases = {
        nodeid: ("not run", "no result; the run stopped before it, see its log", "", "") for nodeid in results.collected
    }
    cases.update(results.cases)
    counts = collections.Counter(outcome for outcome, *_ in cases.values())
    by_op = collections.defaultdict(collections.Counter)
    device_ops = collections.defaultdict(set)
    for nodeid, (outcome, _, device_op, _) in cases.items():
        by_op[_case(nodeid)[0]][outcome] += 1
        if device_op:
            device_ops[_case(nodeid)[0]].add(device_op)
    others = collections.Counter(
        build or "a build not recorded"
        for outcome, _, _, build in cases.values()
        if outcome != "not run" and build != results.build
    )
    run = [
        datetime.date.today().isoformat(),
        f"commit {results.commit}",
        *([results.simulator] if results.simulator else []),
        f"grid end {os.environ.get('TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE', 'full')}",
    ]
    if results.pytest_args:
        run.append(f"`{' '.join(results.pytest_args)}`")
    outcomes = ("passed", "xfail", "failed", "skipped", "not run")
    lines = [
        f"# BEVFormer Quasar per-op tests on {results.platform}",
        "",
        f"All {len(cases)} cases: " + ", ".join(f"{counts[o]} {o}" for o in outcomes) + ".",
        f"Last run: {', '.join(run)}, "
        + (
            f"all {len(cases)} cases."
            if len(results.ran) >= len(cases)
            else f"{len(results.ran)} cases; the others keep their result from an earlier run."
        ),
        *(f"{count} cases ran on another build: {build}." for build, count in sorted(others.items())),
        "",
        "- passed: the device output matches the host output.",
        "- xfail: the device op raised the error it raised in the recorded run, a known Quasar gap.",
        "- failed: the device op raised another error, or its output differs from the host's.",
        "- skipped: not run on the device; the generated tests skip an op, or a call whose sites are all, in `BEVFORMER_HOST_OPS`.",
        "- not run: no result, the run was killed or crashed before the case (ttsim aborts the process on",
        "  an unsupported feature).",
        "",
        "Cases per op. The op is the ttnn op the cases called: the Quasar fork (`ttnn.experimental.quasar.*`)"
        " where the build has one, else mainline ttnn; two of them: the cases ran on different builds.",
        "",
        "| op | " + " | ".join(outcomes) + " |",
        "|---|" + "---|" * len(outcomes),
    ]
    lines += [
        f"| {_link(', '.join(sorted(device_ops[op])) or op, os.path.join(HERE, f'test_{op}.py'))} | "
        + " | ".join(str(c[o] or "") for o in outcomes)
        + " |"
        for op, c in sorted(by_op.items())
    ]
    not_passed = sorted(
        (device_op or _case(nodeid)[0], _case(nodeid)[1], nodeid, outcome, why)
        for nodeid, (outcome, why, device_op, _) in cases.items()
        if outcome in ("failed", "xfail", "not run")
    )
    if not_passed:
        diagnoses = {
            nodeid: _diagnosis(results.platform, _case(nodeid)[0], op, case, why)
            for op, case, nodeid, outcome, why in not_passed
        }
        # One row per cause, so each fix and its owner show once, with every case it would fix.
        by_cause = collections.defaultdict(list)
        for op, case, nodeid, outcome, why in not_passed:
            by_cause[diagnoses[nodeid]].append(_case(nodeid)[0])

        def rank(diagnosis):
            area = diagnosis[0]
            base = area.removesuffix(" (suspected)")
            return (AREAS.index(base) if base in AREAS else len(AREAS), base != area, -len(by_cause[diagnosis]))

        causes = sorted(by_cause, key=rank)
        number = {diagnosis: n for n, diagnosis in enumerate(causes, 1)}
        lines += [
            "",
            "## Triage",
            "",
            "The causes of the failed, xfail and not run cases, one row each, with the cases it covers. Area is"
            " where the cause lies, and so who fixes it: "
            + ", ".join(AREAS)
            + "; from [triage.json](triage.json), untriaged where no entry matches, suspected where an entry is"
            " not verified ([README, Triage](README.md#triage)).",
            "",
            "| # | area | cases | ops | cause and fix |",
            "|---|---|---|---|---|",
        ]
        lines += [
            f"| {number[d]} | {d[0]} | {len(by_cause[d])} | {', '.join(sorted(set(by_cause[d])))} |"
            f" {_cell(d[1], 2000) or 'not diagnosed yet'} |"
            for d in causes
        ]
        lines += [
            "",
            "## Cases",
            "",
            "Failed, xfail and not run cases. The case links to its pytest.param, the call site to the model line"
            " it records; why is the device error or the mismatch; # is the cause's row in Triage.",
            "",
            "| op | case | call site | result | why | area | # |",
            "|---|---|---|---|---|---|---|",
        ]
        for op, case, nodeid, outcome, why in not_passed:
            test_file = os.path.basename(nodeid.split("::")[0])
            line, sites = _case_param(test_file, case)
            case_cell = _link(case, os.path.join(HERE, test_file), line) if line else case
            sites_cell = ", ".join(_site_link(site) for site in sites)
            area = diagnoses[nodeid][0]
            lines.append(
                f"| {op} | {case_cell} | {sites_cell} | {outcome} | {_cell(why)} | {area} | {number[diagnoses[nodeid]]} |"
            )
    return "\n".join(lines) + "\n"


def _child(platform, pytest_args):
    results = _Results(platform, pytest_args)
    deselect = [arg for nodeid in sorted(results.ran) for arg in ("--deselect", nodeid)]
    # pytest-benchmark runs `git describe --dirty` at startup, which scans the whole work tree.
    plugins_off = ["-p", "no:benchmark"]
    if _CASE_TIMEOUT:
        # The watchdog limits a case; pytest-timeout's shorter limit (pytest.ini) would fail a slow case first.
        plugins_off += ["-p", "no:timeout"]
    return pytest.main(["-q", "-rfx", *plugins_off, HERE, *pytest_args, *deselect], plugins=[results])


def _watch(child, running, hung):
    """Kills the child once one case has run _CASE_TIMEOUT seconds: the child writes ``running`` as a case starts."""
    while child.poll() is None:
        time.sleep(5)
        try:
            started = os.path.getmtime(running)
        except FileNotFoundError:
            continue
        if time.time() - started > _CASE_TIMEOUT:
            hung.set()
            child.kill()
            return


def main(pytest_args):
    platform = "ttsim" if os.environ.get("TT_METAL_SIMULATOR") else os.environ.get("ARCH_NAME", "blackhole")
    if os.environ.get("OP_TESTS_RUNNING"):
        return _child(platform, pytest_args)
    crashed = False
    with tempfile.TemporaryDirectory() as scratch:
        running = os.path.join(scratch, "running")
        # A file that outlives the run lets the next run skip the cases this one ran: a run cut short by
        # a job time limit goes on where it stopped.
        done = os.environ.get("OP_TESTS_DONE_FILE") or os.path.join(scratch, "done")
        # Unbuffered: the child's output reaches the job log as it runs.
        env = dict(os.environ, OP_TESTS_RUNNING=running, OP_TESTS_DONE=done, PYTHONUNBUFFERED="1")
        # A done file from an earlier run already lists its cases.
        ran_before = len(_lines(done))
        while True:
            child = subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), *pytest_args],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
            )
            hung = threading.Event()
            if _CASE_TIMEOUT > 0:
                threading.Thread(target=_watch, args=(child, running, hung), daemon=True).start()
            case_output = []
            for line in child.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                case_output = [] if line.startswith(_START) else case_output + [line]
            code = child.wait()
            if not os.path.exists(running):
                # The child ended between cases: all run, or one per process and more to go.
                if _ONE_PER_PROCESS and len(_lines(done)) > ran_before:
                    ran_before = len(_lines(done))
                    continue
                break
            # INTERRUPTED: Ctrl-C or pytest.exit, not a crash.
            if code == pytest.ExitCode.INTERRUPTED:
                break
            with open(running) as stream:
                nodeid = stream.read()
            # The device or simulator error, else the abort that followed it.
            errors = [line for line in case_output if re.search(r"ERROR|TT_FATAL|TT_THROW", line)]
            errors = errors or [line for line in case_output if re.search(r"Fatal|Abort|Segmentation", line)]
            why = errors[-1].strip().lstrip(".") if errors else f"the process exited with code {code}"
            if hung.is_set():
                why = f"hang: no result after {_CASE_TIMEOUT:.0f} s (OP_TESTS_CASE_TIMEOUT)"
            else:
                why = f"killed the process: {why}"
            print(f"{nodeid} {why}; going on with the cases after it", flush=True)
            # The next child writes the report: it sees the whole collection.
            results = _Results(platform, pytest_args)
            results.record(nodeid, ("failed", why, _device_op(_case(nodeid)[0])))
            results.save(report=False)
            os.remove(running)
            with open(done, "a") as stream:
                stream.write(nodeid + "\n")
            ran_before = len(_lines(done))
            crashed = True
        ran = _lines(done)
    print(f"Results in {os.path.join(HERE, f'STATUS_{platform}.md')}")
    if _ONE_PER_PROCESS:
        # The last child finds no case left; any other end is an error outside the cases, as a test file that
        # does not import.
        if code not in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED) or not ran:
            return code or pytest.ExitCode.NO_TESTS_COLLECTED
        # Every other child stops after its case, which pytest reports as an interruption: the results tell.
        cases = _Results(platform, pytest_args).cases
        failed = any(cases.get(nodeid, ("failed",))[0] == "failed" for nodeid in ran)
        return pytest.ExitCode.TESTS_FAILED if failed else pytest.ExitCode.OK
    if crashed and code in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
        return pytest.ExitCode.TESTS_FAILED
    return code


def _lines(path):
    if not os.path.exists(path):
        return []
    with open(path) as stream:
        return stream.read().split()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
