# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Phase 3: the device tests — deployment gtests and pytest stress tests.

TESTS, PYTESTS and DIDT_RUNNERS define the steps a tier can list under ``tests`` in tiers.py,
ahead of the galaxy load (LOAD_TESTS in diag/busbar.py).
"""
from __future__ import annotations

import json
import os
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Sequence

from . import telemetry_record
from .common import emit_result, emit_running, kill_process_group, log
from .galaxy import format_link_end, name_chips
from .hooks import capture
from .model import FAIL, PASS, SKIP, WARN, Check, Phase, setup_error

# tt-metal deployment test binary candidate paths relative to repo root.
# build_metal.sh defaults to build_Release/; raw cmake invocations often use build/.
# Check names: each test's check is named by its key below.
ETH_LINK_UP = "eth_link_up"
ETH_BANDWIDTH = "eth_bandwidth"
ETH_DATA_INTEGRITY = "eth_data_integrity"
PCIE_READ = "pcie_read"
PCIE_WRITE = "pcie_write"
PCIE_READ_ALL = "pcie_read_all"
PCIE_WRITE_ALL = "pcie_write_all"
GDDR_FAST = "gddr_fast"
GDDR_FULL = "gddr_full"
GDDR_ACT_C3 = "gddr_act_c3"
GDDR_ACT_ALL = "gddr_act_all"

DEPLOYMENT_BIN_CANDIDATES = [
    "build_Release/test/tt_metal/unit_tests_deployment",
    "build/test/tt_metal/unit_tests_deployment",
    "build_Debug/test/tt_metal/unit_tests_deployment",
    "build_RelWithDebInfo/test/tt_metal/unit_tests_deployment",
]


# gtest filter -> test name table. Names match deployment_tests_dram_glx (outlogix).
# The eth deployment tests are registered as TensixDeploymentEthernet<NN><Name>
# (e.g. TensixDeploymentEthernet00LinkUp, ...Ethernet01Bandwidth), so the filters
# need a wildcard for the two-digit index; otherwise gtest matches 0 tests.
# eth_bandwidth keeps a trailing wildcard so it also picks up BandwidthBidir.
# They need slow dispatch too: fast dispatch to active ethernet cores was
# removed, and under fast dispatch each eth test skips itself and exits 0.
# eth_data_integrity is one way only: the both-ways test mismatches every word on healthy links.
# Each entry: gtest filter, the check's ip, and optional env for that run only (data.env_overrides), and optionally
# timeout_s in place of STEP_TIMEOUT_S.
SLOW_DISPATCH = {"TT_METAL_SLOW_DISPATCH_MODE": "1"}
# The DramDeployment gtests run ~1 min at their 32 MB default; --gddr-mbytes raises the bytes tested per controller up
# to ~4 GB, which takes far longer.
GDDR_GTEST_TIMEOUT_S = 90 * 60
# Past the default, each further 32 MB loop adds about a healthy run's time; the limit allows 3x that. At the test's
# own cap (GDDR_TEST_MAX_MBYTES, 4 GB - 16 MB - 2 KB rounded up) one loop's limit is 90 + 127 x 3 min, about 7.9 h.
GDDR_TIMEOUT_PER_32MB_S = 3 * 60
GDDR_TEST_MAX_MBYTES = 4080
TESTS = {
    ETH_LINK_UP: {"filter": "*TensixDeploymentEthernet*LinkUp", "env": SLOW_DISPATCH, "ip": "eth"},
    ETH_BANDWIDTH: {"filter": "*TensixDeploymentEthernet*Bandwidth*", "env": SLOW_DISPATCH, "ip": "eth"},
    ETH_DATA_INTEGRITY: {"filter": "*TensixDeploymentEthernet03DataIntegrityDram", "env": SLOW_DISPATCH, "ip": "eth"},
    GDDR_FAST: {
        "filter": "*DramDeployment_PersistentOptimalWorkersAllDramBanks",
        "env": {"DRAM_TEST_FAST": "1"},
        "ip": "gddr",
        "timeout_s": GDDR_GTEST_TIMEOUT_S,
    },
    GDDR_FULL: {"filter": "*DramDeployment_*", "ip": "gddr", "timeout_s": GDDR_GTEST_TIMEOUT_S},
}

# Host <-> chip 0 PCIe bandwidth as the deployment test measures it: mem_bench (<build>/tools),
# one core reading 1 GB from the host's hugepage, then one writing.
MEM_BENCH_CANDIDATES = [str(Path(c).parents[2] / "tools" / "mem_bench") for c in DEPLOYMENT_BIN_CANDIDATES]
_BENCH_ARGS = "size:1073741824/page_size:32768/readers:{}/writers:{}/host_copy:0/iterations:5/manual_time"
BENCHES = {
    PCIE_READ: f"Device Reading Host/{_BENCH_ARGS.format(1, 0)}",
    PCIE_WRITE: f"Device Writing Host/{_BENCH_ARGS.format(0, 1)}",
    # The deployment test's own (test_runner.sh): every MMIO chip at once, in mem_bench's --full set.
    PCIE_READ_ALL: "All MMIO Devices Reading Host/size:1073741824/page_size:32768/readers:1/writers:0/iterations:5/manual_time",
    PCIE_WRITE_ALL: "All MMIO Devices Writing Host/size:1073741824/page_size:32768/readers:0/writers:1/iterations:5/manual_time",
}
# mem_bench arguments that pick the chips, and how the check names them: chip 0 unless listed.
BENCH_CHIP_0 = (["--device-id=0"], "chip 0")
BENCH_CHIPS = {PCIE_READ_ALL: (["--full"], "all MMIO chips"), PCIE_WRITE_ALL: (["--full"], "all MMIO chips")}

# Without a mesh graph descriptor the deployment fixtures' suite setup fails on a Galaxy
# and every test skips. The deployment test's runner passes this one; a caller's own wins.
MGD_ENV = "TT_MESH_GRAPH_DESC_PATH"
# Ethernet links each chip must have up, read by the TensixDeploymentEthernet gtests; unset, they do not count them.
ETH_EXPECTED_LINKS_ENV = "ETH_TEST_EXPECTED_LINKS"
ETH_TESTS = (ETH_LINK_UP, ETH_BANDWIDTH, ETH_DATA_INTEGRITY)
MGD = "tt_metal/fabric/mesh_graph_descriptors/single_bh_galaxy_mesh_graph_descriptor.textproto"

# The GDDR entries (the DramDeployment_* gtests).
GDDR_TESTS = tuple(name for name, spec in TESTS.items() if "DramDeployment_" in spec["filter"])

# Knobs the DramDeployment_* gtests read from the environment (test_dram.cpp).
# Unset, they test 32 MB at offset 0 of each GDDR controller, once.
# DRAM_TEST_MBYTES raises the bytes tested per controller (clamped by the test
# to 4 GB - 16 MB - 2 KB).
DRAM_TEST_ENV_KEYS = (
    "DRAM_TEST_MBYTES",
    "DRAM_TEST_LOOPS",
    "DRAM_TEST_CHUNK_BYTES",
    "DRAM_TEST_NOC_MODE",
    "DRAM_TEST_MAX_CHIPS",
)

# Every variable any gtest entry overrides, plus the DRAM test knobs. A check's
# env_overrides reports the value each of them has for that run, ambient or
# overridden, so a variable inherited from the caller's environment is on the
# record too.
GTEST_ENV_KEYS = tuple(
    dict.fromkeys(
        [
            MGD_ENV,
            ETH_EXPECTED_LINKS_ENV,
            *(k for spec in TESTS.values() for k in spec.get("env", {})),
            *DRAM_TEST_ENV_KEYS,
        ]
    )
)


# Pytest-based tests, keyed like TESTS but run through the repo venv's pytest
# (python_env/bin/pytest, falling back to PATH) instead of the gtest binary.
# Each entry is a pytest node id plus its extra args and, optionally, environment
# set for that run only ("{logs_dir}" in a value becomes the check's log
# directory), recorded in the check as env_overrides like a gtest's, and
# timeout_s in place of STEP_TIMEOUT_S.
PYTESTS = {
    # fabric_all_gather_matmul_galaxy: all-gather fused with a matmul on the full
    # (8, 4) mesh, each call checked on every device, along each axis in turn:
    # the TP line of 4 and the SP line of 8. The traffic is the fabric under
    # compute load, which the gtest link tests (slow dispatch, idle compute) do
    # not give. Only the plain 2D mesh fabric cases run: they need no wrap-around
    # cables (a torus case fails fabric init on a box without the torus cables).
    # Torus-cabled units need TT_MESH_GRAPH_DESC_PATH set to the matching
    # descriptor (HEALTH_CHECK.md). --timeout 1200 overrides pytest.ini's
    # repo-wide 300 s pytest-timeout while still bounding a wedged standalone run.
    "fabric_all_gather_matmul_galaxy": {
        "ip": "eth",
        "target": "tools/scaleout/exabox/health_check_test_suite/galaxy/test_fabric_all_gather_matmul.py",
        "args": [
            "-s",
            "--timeout",
            "1200",
        ],
    },
    # SDPA K-read mimic: ctrl 3, then all 8 ctrls, 300 s each (~10.3 min). Catches the 64 MB alias
    # (bit 26) DramDeployment misses. A hit skips the remaining passes. Timeout is a marker on the test.
    GDDR_ACT_C3: {
        "ip": "gddr",
        "target": "tests/dram/test_dram_act_patterns.py::test_dram_act_c3_screen",
        "args": ["-s"],
        # The JSON reports, with the failing addresses, go to the check's log directory (as test_runner.sh's did).
        "env": {"STRESS_OUT_DIR": "{logs_dir}"},
    },
    # Superset of gddr_act_c3: all 8 ctrls, then corner ctrls 7, 3, 4, 0 alone, 300 s each (~25.5 min).
    GDDR_ACT_ALL: {
        "ip": "gddr",
        "target": "tests/dram/test_dram_act_patterns.py::test_dram_act_all_ctrls_screen",
        "args": ["-s"],
        # The JSON reports, with the failing addresses, go to the check's log directory (as test_runner.sh's did).
        "env": {"STRESS_OUT_DIR": "{logs_dir}"},
        # Above the test's own @pytest.mark.timeout(3600), so a slow but live screen fails through pytest-timeout
        # and writes its report; this limit also counts start-up, collection and device open.
        "timeout_s": 90 * 60,
    },
    # gddr_retention: 99.9999% of each DRAM bank is written once, then read
    # back and compared 2, 4 and 6 s later. gddr_fast/gddr_full read each
    # chunk straight back, so they never test retention. The JSON report, with
    # the failing addresses and their flipped bits, goes to the check's log
    # directory.
    "gddr_retention": {
        "ip": "gddr",
        "target": "tests/dram/test_dram_retention.py::test_gddr_retention",
        "args": ["-s"],
        "env": {"RETENTION_OUT_DIR": "{logs_dir}"},
    },
}


# tests/didt/didt_runner.py, keyed like TESTS: every DIDT ND/hang screen of one runner config, each with its
# fallbacks (daily: throttle, pin_core; weekly: throttle on a hang, a full-mesh VF sweep of the ND chips), and a
# status.json naming each failing chip by BDF, tray and ASIC. The runner resets the galaxy before each of its attempts.
# Measured on BH galaxies: the daily config (minimal matmul, 3000 iterations) ~7 min when it passes; the weekly config
# (8 DIDT screens, then the 5 NOC integrity screens, ~23 min with their resets) ~49-50 min when everything passes, up
# to 60 min more when chips need a VF sweep (budget_s bounds all sweeping in the run), and up to ~5 min more when a NOC
# screen hangs (its launch wait, or at once when a chip stops answering MMIO; not swept). timeout_s bounds a wedged
# run; the fleet harness's own 30-minute wall still applies.
DIDT_RUNNER = "tests/didt/didt_runner.py"
# The runner configs a health check may start: its --config argument is looked up here, never passed on as given.
DIDT_CONFIGS = {"daily": "daily", "weekly": "weekly", "install": "install"}
DIDT_RUNNERS = {
    "didt_runner_daily": {"config": "daily", "timeout_s": 45 * 60},
    "didt_runner_weekly": {"config": "weekly", "timeout_s": 120 * 60},
    # The deployment test's: the install config (tests/didt/runner_configs/install.json), screened like weekly.
    "didt_runner_install": {"config": "install", "timeout_s": 120 * 60},
}
DIDT_CONFIG_DIR = "tests/didt/runner_configs"
# A Galaxy resets with tt-smi -glx_reset, never tt-smi -r, so a runner fallback's hang reset becomes this there.
DIDT_GLX_HANG_RESET = "tt-smi -glx_reset"
# After the timeout the runner gets SIGTERM, which kills its own workloads; SIGKILL follows if it is still up.
DIDT_RUNNER_TERM_GRACE_S = 120
RUNNER_RUN_DIR_RE = re.compile(r"^run dir (\S+)")


# gtest progress markers — used for per-testcase pass/fail accounting.
# Matches only on lines with a "Suite.Test" pattern, so summary lines like
# "[  FAILED  ] 1 test, listed below:" don't get counted as testcases.
GTEST_RUN_RE = re.compile(r"\[\s*RUN\s*\]\s+(\S+\.\S+)")
GTEST_OK_RE = re.compile(r"\[\s*OK\s*\]\s+(\S+\.\S+)")
GTEST_FAIL_RE = re.compile(r"\[\s*FAILED\s*\]\s+(\S+\.\S+)")
GTEST_SKIP_RE = re.compile(r"\[\s*SKIPPED\s*\]\s+(\S+\.\S+)")
SETUP_THROW_RE = re.compile(r'exception with description "(.*)" thrown in SetUpTestSuite')
# The ETH tests' count check (deployment/eth/common.hpp): a chip came up with fewer active links than expected.
MISSING_LINKS_RE = re.compile(r"missing links: chip\[(\d+) \(([^)]*)\), [^]]*\]: expected (\d+) links, got (\d+)")
# tt-metal could not place the test's mesh on the chips' live ETH links (ports down, a chip missing). The test never
# reached the chips, so it is graded not run and names no fault of its own: the ETH checks name the links.
MESH_PLACEMENT_RE = re.compile(r"SAT placement: (.+?)(?: \([\w./]+:\d+\))?$", re.M)


# pytest progress markers. Counts come from the end-of-run summary line
# ("===== 3 passed, 1 failed, 2 deselected in 600.12s ====="); failing node ids
# from the short-summary "FAILED tests/..." lines and, for fixture/collection
# errors, the "ERROR tests/..." lines.
PYTEST_COUNT_RE = re.compile(r"(\d+) (passed|failed|error)")
PYTEST_FAILED_LINE_RE = re.compile(r"^(?:FAILED|ERROR)\s+(\S+)")

# Faults log at critical or error level. Eth tests announce each link first ("sender device
# id: 3 (0000:46:00.0, ubb: 2, chip: 6), ..." then "sender core: (x=0,y=4), ..."; the eth core's
# y is its channel). A fault line naming no chip belongs to the link last announced;
# "Failing links:" rows name theirs by device id.
FAULT_LINE_RE = re.compile(r"\|\s*(?:critical|error)\s*\|", re.IGNORECASE)
ETH_PAIR_RE = re.compile(r"sender device id: (\d+) \(([^,]+),.*receiver device id: (\d+) \(([^,]+),")
ETH_CORES_RE = re.compile(r"sender core:? \(x=\d+,y=(\d+)\), receiver core:? \(x=\d+,y=(\d+)\)")
ETH_FAILING_RE = re.compile(r"Sender device (\d+), receiver device (\d+),")
DETAIL_LINKS = 2  # links named in a check's details; data["links"] has them all


SKIPPED_ONLY = "skipped_only"  # data key: a step that failed only because testcases skipped (Tier.skipped_fails)
MEM_BENCH_TIMEOUT_S = 1800  # far above a healthy run's minutes

# A TESTS or PYTESTS step's wall-clock limit, unless its entry sets timeout_s: far above a healthy run's minutes.
# pytest's own --timeout needs a live interpreter, and a process wedged on a chip (a bus error on a PCIe read, a
# completion that never comes) never ends by itself, so without this one stuck step held the rest of the suite, and its
# report, until something outside killed the whole run. A step past its limit gets SIGTERM, then SIGKILL, and is a
# FAIL with exit code STEP_TIMEOUT_RC; the run goes on to the next step.
STEP_TIMEOUT_S = 30 * 60
STEP_TIMEOUT_RC = 124  # as timeout(1), and as run_bench records a hung mem_bench
STEP_KILL_GRACE_S = 30  # for each of SIGTERM and SIGKILL
STEP_FORWARDED_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
# SIGTERM to SIGKILL for a step the suite takes down with it: inside diag_execution.py's 5 s cancel grace.
STEP_CANCEL_GRACE_S = 4
# A Ctrl-C (SIGINT) reaches the step as SIGINT first, and SIGTERM only after this: the DramDeployment gtests stop
# after their current work on SIGINT and print what they have. The fleet harness cancels with SIGTERM, which skips it;
# a second Ctrl-C skips it too.
STEP_INTERRUPT_GRACE_S = 30
# A step that hung most likely left a chip wedged (a PCIe read that never completes), so the steps after it on the
# same boards are suspect until a reset.
STEP_TIMEOUT_ADVICE = (
    "chips likely still wedged: reset the boards (tt-smi -glx_reset) before trusting the steps after it"
)


def run_step_output(proc: subprocess.Popen, timeout_s: float, on_line) -> tuple[int, str]:
    """Pass each line of *proc*'s stdout to *on_line* until it exits, within *timeout_s* in all.

    Returns (rc, note): *proc*'s exit code and an empty note, or STEP_TIMEOUT_RC and a note for the check's details
    when the deadline passed first, while it was still writing, silent, or exiting (a process can close its output
    and then block in the kernel releasing a chip). It is then stopped (stop_step). The pipe is read on a thread of its
    own, so a child that stops writing cannot block the caller past the deadline; *on_line* runs on the calling thread.
    Start *proc* with text output and errors="replace", so a line that is not UTF-8 cannot stop the reader."""
    lines: queue.Queue = queue.Queue()

    def pump() -> None:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                lines.put(line)
        finally:
            lines.put(None)  # end of output, or the reader failed: either way, stop waiting for lines

    threading.Thread(target=pump, daemon=True).start()
    deadline = time.monotonic() + timeout_s
    timed_out = False
    while True:
        # Checked before each line too: a hung step that keeps logging must not hold the loop past the deadline.
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            timed_out = True
            break
        try:
            line = lines.get(timeout=remaining)
        except queue.Empty:
            timed_out = True
            break
        if line is None:
            break
        on_line(line)
    if not timed_out:
        try:
            return proc.wait(timeout=max(0.0, deadline - time.monotonic())), ""
        except subprocess.TimeoutExpired:
            pass
    left_behind = stop_step(proc)
    # What it printed while it was stopped (a FAILED line, a backtrace from its signal handler) still goes to the log,
    # until the group is gone and the pipe closes, or a grace period if something stuck still holds the pipe.
    end = time.monotonic() + STEP_KILL_GRACE_S
    while (left := end - time.monotonic()) > 0:
        try:
            line = lines.get(timeout=left)
        except queue.Empty:
            break
        if line is None:
            break
        on_line(line)
    return STEP_TIMEOUT_RC, f" timeout after {timeout_s} s{left_behind}; {STEP_TIMEOUT_ADVICE}"


def gddr_timeout_s(base_s: int, env: dict) -> int:
    """A DramDeployment step's limit: *base_s* covers the 32 MB, one-loop default, and each further 32 MB loop adds
    GDDR_TIMEOUT_PER_32MB_S. DRAM_TEST_MBYTES is clamped as the test clamps it (GDDR_TEST_MAX_MBYTES)."""

    def knob(key: str, default: int) -> int:
        n = c_uint(str(env.get(key, "")))
        return default if n is None else max(default, n)

    units = -(-min(knob("DRAM_TEST_MBYTES", 32), GDDR_TEST_MAX_MBYTES) // 32) * knob("DRAM_TEST_LOOPS", 1)
    return base_s + GDDR_TIMEOUT_PER_32MB_S * (units - 1)


def c_uint(text: str) -> int | None:
    """*text* read as the test reads its knobs (strtoul, base 0): a leading decimal, 0x hex or 0 octal number, the rest
    ignored; None when it starts with no number."""
    m = re.match(r"\s*\+?(0[xX][0-9a-fA-F]+|0[0-7]*|[1-9][0-9]*)", text)
    if not m:
        return None
    tok = m[1]
    return int(tok, 16) if tok[:2] in ("0x", "0X") else int(tok, 8) if tok.startswith("0") else int(tok)


def stop_step(proc: subprocess.Popen) -> str:
    """SIGTERM *proc*'s process group, then SIGKILL what is left of it: a test's children (a kernel compile, a forked
    worker) can keep the chips open after the test itself exits. Empty if the group is gone; otherwise a note for the
    check's details. A process still there after SIGKILL is stuck in the kernel, usually on a device, and is left
    behind: the run goes on without it."""
    kill_process_group(proc, STEP_KILL_GRACE_S)
    end = time.monotonic() + STEP_KILL_GRACE_S
    while time.monotonic() < end:
        try:
            os.killpg(proc.pid, 0)
        except OSError:  # the group is gone
            return ""
        time.sleep(0.1)
    return f"; process group {proc.pid} still there after SIGKILL (stuck on a device)"


@contextmanager
def step_group_follows_suite(proc: subprocess.Popen):
    """While *proc* runs, the suite stopping takes *proc*'s process group with it. In a session of its own, the step is
    out of the suite's group and terminal, so neither the whole-suite timeout's SIGKILL to that group
    (diag_execution.py) nor a Ctrl-C or a dropped session would reach it. A SIGTERM, SIGINT or SIGHUP to the suite stops
    the step's group (SIGTERM, then SIGKILL after STEP_CANCEL_GRACE_S; a SIGINT is passed on as SIGINT first, for up
    to STEP_INTERRUPT_GRACE_S, or until a second one), then goes on to whatever handled it before; a signal the suite
    ignores is left alone. Any exception out of the block (KeyboardInterrupt, a full disk in the
    log) stops the group the same way before it propagates."""

    state = {"interrupting": False, "hurry": False}

    def group_gone_within(seconds: float, hurry_ends_wait: bool = False) -> bool:
        end = time.monotonic() + seconds
        while time.monotonic() < end and not (hurry_ends_wait and state["hurry"]):
            proc.poll()  # reap the leader, or a dead leader keeps its group alive
            try:
                os.killpg(proc.pid, 0)
            except OSError:  # the group is gone
                return True
            time.sleep(0.05)
        return False

    def kill_group(first: int = signal.SIGTERM) -> None:
        if first == signal.SIGINT:
            # A Ctrl-C: the step's own SIGINT handling first (a DRAM test stops after its current work).
            with suppress(OSError):
                os.killpg(proc.pid, signal.SIGINT)
            if group_gone_within(STEP_INTERRUPT_GRACE_S, hurry_ends_wait=True):
                return
        # SIGTERM, so the test can close its devices; SIGKILL within the grace of the suite's own cancel.
        with suppress(OSError):
            os.killpg(proc.pid, signal.SIGTERM)
        if group_gone_within(STEP_CANCEL_GRACE_S):
            return
        with suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)

    old: dict[int, object] = {}
    if threading.current_thread() is threading.main_thread():
        for sig in STEP_FORWARDED_SIGNALS:
            prev = signal.getsignal(sig)
            if prev is signal.SIG_IGN:  # the suite ignores it (nohup, a background job): so does the step
                continue
            old[sig] = signal.SIG_DFL if prev is None else prev

            def on_signal(signum, frame) -> None:
                if state["interrupting"]:  # a second signal while the step stops: no more waiting
                    state["hurry"] = True
                    return
                state["interrupting"] = True
                kill_group(signum)
                signal.signal(signum, old[signum])
                os.kill(os.getpid(), signum)  # on to whatever handled it before

            signal.signal(sig, on_signal)
    try:
        yield
    except BaseException:
        kill_group()
        raise
    finally:
        for sig, prev in old.items():
            signal.signal(sig, prev)


def fault_parts(lines) -> tuple[list[str], list[str]]:
    """The chips and ETH links (both ends) a test log's fault lines name."""
    bdf: dict[str, str] = {}
    parts: list[str] = []
    links: list[str] = []
    ends = link = None
    for line in lines:
        if m := ETH_PAIR_RE.search(line):
            bdf[m[1]], bdf[m[3]] = m[2], m[4]
            ends = (m[2], m[4])
        if m := ETH_CORES_RE.search(line):
            if f := ETH_FAILING_RE.search(line):
                ends = (bdf.get(f[1], f"device {f[1]}"), bdf.get(f[2], f"device {f[2]}"))
            link = (*ends, int(m[1]), int(m[2])) if ends else None
        if not FAULT_LINE_RE.search(line) or line.rstrip().endswith(":"):  # a header for the rows after it
            continue
        if chips := name_chips([line]):
            parts += chips
        elif link:
            s, r, s_ch, r_ch = link
            links.append(f"{format_link_end(s, s_ch)} <-> {format_link_end(r, r_ch)}")
            parts += name_chips([s, r])
    return list(dict.fromkeys(parts)), list(dict.fromkeys(links))


def grade(rc: int, passed: int, failed: int, log_path: Path, details: str) -> tuple[str, str]:
    """PASS or FAIL; a target where nothing passed or failed is a FAIL "not run" (why, from its log): nothing was tested.
    So is one where nothing passed because its mesh could not be placed on the live ETH links, whatever it counted as
    failed or however it exited: the chips were never reached, so it is no finding of its own."""
    if not passed and (why := mesh_placement_failure(log_path)):
        return FAIL, f"not run: {MESH_NOT_PLACED} ({why}) {details}"
    if passed or failed or rc not in (0, 1, 4, 5):
        return (PASS if rc == 0 and not failed else FAIL), details
    try:
        lines = log_path.read_text(errors="replace").splitlines()
    except OSError:
        lines = []
    reasons = [f"suite setup failed: {m.group(1)}" for line in lines if (m := SETUP_THROW_RE.search(line))]
    for i, line in enumerate(lines):
        if line.endswith(": Skipped"):
            msg = next((n.strip() for n in lines[i + 1 : i + 2] if n.strip() and not n.startswith("[")), "")
            reasons.append(f"skipped: {msg or line}")
        elif line.startswith("E   "):
            reasons.append(line[4:].strip())
    return FAIL, f"not run: {(reasons or ['no test matched'])[0]} {details}"


MESH_NOT_PLACED = "the mesh could not be placed on the live ETH links: see the eth_links_up snapshot check"


MISSING_LINKS_HINT = (
    "QSFP ports not cabled, or links down (the eth_links_up snapshot check names any internal link that is down); "
    "--eth-expected-links 0 runs the ETH tests on a partly cabled system"
)


def missing_links(log_path: Path) -> list[dict]:
    """The chips an ETH test's log says came up with fewer active links than it expected, in log order."""
    try:
        text = log_path.read_text(errors="replace")
    except OSError:
        return []
    # Keyed by chip id: a chip whose BDF the test cannot name prints "unknown".
    found = {
        m[1]: {"chip": int(m[1]), "bdf": m[2], "expected": int(m[3]), "got": int(m[4])}
        for m in MISSING_LINKS_RE.finditer(text)
    }
    return list(found.values())


def mesh_placement_failure(log_path: Path) -> str:
    """tt-metal's reason when the log says it could not place the mesh on the live ETH links and logs no other error,
    else empty: a step whose testcases also logged a data error (a GDDR compare, a NoC timeout) is graded on those."""
    try:
        text = log_path.read_text(errors="replace")
    except OSError:
        return ""
    m = MESH_PLACEMENT_RE.search(text)
    if not m or any(FAULT_LINE_RE.search(l) and "SAT placement" not in l for l in text.splitlines()):
        return ""
    return m.group(1)


def name_faults(log_path: Path, details: str, data: dict, hits=()) -> tuple[str, list[str]]:
    """A failed run's details, links its log names first, and its chips (log and pytest ``hits``)."""
    try:
        parts, links = fault_parts(log_path.read_text(errors="replace").splitlines())
    except OSError:
        parts, links = [], []
    parts = list(dict.fromkeys([*parts, *name_chips(str(h.get("bdf", "")) for h in hits if isinstance(h, dict))]))
    if links:
        data["links"] = links
        more = f" (+{len(links) - DETAIL_LINKS} more)" if len(links) > DETAIL_LINKS else ""
        details = f"link {'; link '.join(links[:DETAIL_LINKS])}{more} {details}"
    return details, parts


def parse_pytest_summary_counts(line: str) -> tuple[int, int] | None:
    """Extract (passed, failed) from a pytest end-of-run summary line, or None
    if the line isn't one. Fixture/collection `error` counts fold into failed.
    A "no tests ran" summary carries no counts and returns None — callers'
    zero-initialized counts then record the run as FAIL, not a silent PASS."""
    if not line.startswith("=") or not (" passed" in line or " failed" in line or " error" in line):
        return None
    counts = {word: int(num) for num, word in PYTEST_COUNT_RE.findall(line)}
    return counts.get("passed", 0), counts.get("failed", 0) + counts.get("error", 0)


def resolve_pytest(tt_metal: Path) -> str | None:
    """Prefer the repo venv's pytest (has ttnn + test deps); fall back to PATH."""
    venv_pytest = tt_metal / "python_env" / "bin" / "pytest"
    if venv_pytest.is_file():
        return str(venv_pytest)
    return shutil.which("pytest")


def run_pytest_test(
    name: str, spec: dict, tt_metal: Path, env: dict, phase: Phase, dry_run: bool, logs_dir: Path
) -> None:
    """Run one PYTESTS entry, mirroring the gtest flow: stream output to the
    per-test log, count testcases, and record a Check with the same
    `passed=N failed=N` details format the CSV analyzer parses."""
    pytest_bin = resolve_pytest(tt_metal)
    if pytest_bin is None:
        if dry_run:
            pytest_bin = "pytest"  # display-only; nothing is executed
        else:
            phase.add(
                Check(
                    name=name,
                    status=FAIL,
                    details=f"pytest not found ({tt_metal}/python_env/bin/pytest or PATH)",
                    ip=spec["ip"],
                )
            )
            return

    # cmd is built exclusively from the hardcoded PYTESTS table and the
    # repo-resolved pytest binary — no user-controlled input — and is executed
    # as an argv list (no shell).
    target = spec["target"]
    cmd = [pytest_bin, target, *spec["args"]]
    env_overrides = {key: value.format(logs_dir=logs_dir) for key, value in spec.get("env", {}).items()}
    test_env = {**env, **env_overrides}
    test_env.setdefault("PYTHONPATH", str(tt_metal))
    log_path = logs_dir / f"{name}.log"
    # Only the output dir survives the container.
    result_path = logs_dir / f"{name}.json"
    test_env["DIAG_RESULT_JSON"] = str(result_path)
    # shlex.join keeps args with spaces (-k "galaxy and bf16_HiFi2") copy-pasteable
    cmdline = shlex.join([f"{key}={value}" for key, value in env_overrides.items()] + cmd)
    log(f"--- test '{name}' (pytest) ---")
    log(f"  cmd:  {cmdline}")
    log(f"  log:  {log_path}")

    if dry_run:
        print(f"  {name:30} (dry-run)")
        phase.add(
            Check(
                name=name,
                status=PASS,
                ip=spec["ip"],
                details=f"(dry) target={target} log={log_path}",
                data={
                    "target": target,
                    "command": cmdline,
                    "rc": 0,
                    "duration_s": 0.0,
                    "env_overrides": env_overrides,
                    "log_file": str(log_path),
                    "testcases": {"passed": 0, "failed": 0, "failures": []},
                },
            )
        )
        return

    emit_running(name)
    telemetry_record.mark("test", name, edge="start")

    result_path.unlink(missing_ok=True)
    timeout_s = spec.get("timeout_s", STEP_TIMEOUT_S)
    t0 = time.time()
    passed = 0
    failed = 0
    failures: list[str] = []
    with log_path.open("w") as logf:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
            text=True,
            errors="replace",
            env=test_env,
            cwd=str(tt_metal),
            start_new_session=True,  # a group of its own, so a timeout stops its children too (stop_step)
        )

        def on_line(line: str) -> None:
            nonlocal passed, failed
            # All pytest output goes to the log file only — keep the console clean.
            logf.write(line)
            if m := PYTEST_FAILED_LINE_RE.match(line):
                failures.append(m.group(1))
            elif (counts := parse_pytest_summary_counts(line)) is not None:
                passed, failed = counts

        with step_group_follows_suite(proc):
            rc, timeout_note = run_step_output(proc, timeout_s, on_line)
    # A node can appear in both a live FAILED line and the short summary.
    failures = list(dict.fromkeys(failures))
    dt = time.time() - t0

    # Nothing passed (rc=5: 0 collected; rc=4: conftest import failed): graded not run.
    details = f"target={target} rc={rc} dur={dt:.1f}s " f"passed={passed} failed={failed}{timeout_note} log={log_path}"
    status, details = grade(rc, passed, failed, log_path, details)
    telemetry_record.mark("test", name, edge="end", status=status, rc=rc)
    suffix = f"({dt:.1f}s)"
    if failed or timeout_note:
        suffix += f"  passed={passed} failed={failed}{timeout_note}"
    emit_result(name, status, suffix=suffix)
    data = {
        "target": target,
        "command": cmdline,
        "rc": rc,
        "duration_s": dt,
        "timeout_s": timeout_s,
        "timed_out": bool(timeout_note),
        "env_overrides": env_overrides,
        "log_file": str(log_path),
        "testcases": {"passed": passed, "failed": failed, "failures": failures},
    }
    summary = read_result_summary(result_path)
    if summary is not None:
        data["result_file"] = str(result_path)
        data["summary"] = summary
        if summary.get("details"):
            details += f" {summary['details']}"
    parts: list[str] = []
    if status == FAIL and not details.startswith("not run:"):
        details, parts = name_faults(log_path, details, data, (summary or {}).get("hits") or ())
    phase.add(Check(name=name, status=status, details=details, data=data, ip=spec["ip"], parts=parts))


def read_result_summary(path: Path) -> dict | None:
    """``summary`` from a test's result JSON, or None. Never affects pass/fail."""
    try:
        summary = json.loads(path.read_text()).get("summary")
    except (OSError, ValueError, AttributeError):
        return None
    return summary if isinstance(summary, dict) else None


# A step that could not run for want of a part of the install (an option or test the runtime lacks, a missing module,
# a kernel source missing or not building).
SETUP_ERR = re.compile(
    r"unrecognized arguments: [^\n]*|ERROR: (?:file or directory )?not found: [^\n]*"
    r"|fatal error: [^\n]*No such file or directory|Failed to (?:build|compile)[^\n]*|No module named [^\n]*"
    r"|Kernel file [^\n]* doesn't exist[^\n]*",
    re.I,
)

# The reason the runner gives a step whose pytest id does not collect (a test module that does not import, a binary
# that is not built): the step never ran, so it says nothing about the chips.
RUNNER_NOT_COLLECTED = "does not collect"


def didt_runner_counts(status_json: Path) -> tuple[int, int, list[str], list[str]]:
    """(passed, failed, failures, not_run) over the runner steps. A step PASSes or WARNs, or FAILs or HANGs; a FAIL
    whose test does not collect, or that failed on a missing part of the install (SETUP_ERR), never ran its workload
    and goes to not_run; steps left out by the config or by the user (SKIP) count as none of these."""
    doc = json.loads(status_json.read_text())
    passed, failed, failures, not_run = 0, 0, [], []
    for step in doc.get("steps", []):
        status, reason = step.get("status"), str(step.get("reason", ""))
        # A per-chip step has one "device N ...: cause" line per failed chip; its reason has the cause only when
        # several chips share it.
        chips = [d for d in step.get("details", []) if d.startswith("device ")]
        if chips and not SETUP_ERR.search(reason) and all(SETUP_ERR.search(d) for d in chips):
            reason += f" ({chips[0]})"
        line = f"{step.get('key')}: {status} {reason}".rstrip()
        if status in ("PASS", "WARN"):
            passed += 1
        elif status == "FAIL" and (
            reason.startswith(RUNNER_NOT_COLLECTED)
            # an uncorrected GDDR error the runner appended (tests/didt/runner/checks.py) is a fault even so
            or (SETUP_ERR.search(reason) and "uncorrected GDDR EDC" not in reason)
        ):
            not_run.append(line)
        elif status in ("FAIL", "HANG", "PENDING", "RUN"):
            failed += 1
            failures.append(line)
    return passed, failed, failures, not_run


def didt_config_arg(config: str, tt_metal: Path, copy_path: Path) -> str:
    """The runner's --config for a tier: its name, or for a Galaxy config (its reset is a tt-smi -glx_reset*) whose
    fallbacks reset a hang, a copy at *copy_path* with each hang_reset command set to DIDT_GLX_HANG_RESET."""
    path = tt_metal / DIDT_CONFIG_DIR / f"{config}.json"
    if not path.is_file():
        return config  # the runner then names the missing tier
    doc = json.loads(path.read_text())
    hang_resets = [fb["hang_reset"] for fb in doc["fallbacks"].values() if "hang_reset" in fb]
    if not hang_resets or not any(w.startswith("-glx_reset") for w in shlex.split(doc["reset"]["cmd"])):
        return config
    for r in hang_resets:
        r["cmd"] = DIDT_GLX_HANG_RESET
    copy_path.write_text(json.dumps(doc, indent=2))
    return str(copy_path)


def run_didt_runner(
    name: str,
    spec: dict,
    tt_metal: Path,
    env: dict,
    phase: Phase,
    dry_run: bool,
    logs_dir: Path,
    mgd: Path | None = None,
) -> None:
    """Run one DIDT_RUNNERS entry. PASS needs exit code 0, the runner's status.json, and at least one step that
    passed with none failed. A step that failed or hung, or a timeout, is a FAIL. A run that failed no step but
    never wrote its status, ran nothing, or had a step whose test does not collect or that failed on a missing part
    of the install is a setup error: not a fault of the unit, and never a PASS. ``mgd`` (--mgd) goes to the runner as
    its --mgd: it drops an inherited TT_MESH_GRAPH_DESC_PATH, so the caller's descriptor reaches its full-mesh steps
    only that way."""
    out_dir = logs_dir.parent / name
    # cmd is built exclusively from the DIDT_CONFIGS and DIDT_RUNNERS tables, the DIDT_RUNNER constant, this
    # interpreter, the run's own logs dir and the config copy didt_config_arg writes there (no user-controlled input),
    # and is executed as an argv list (no shell). A config not in DIDT_CONFIGS raises (KeyError) before anything runs.
    # The runner needs only the standard library, so it runs on this interpreter; it puts the checkout's python_env,
    # when there is one, first on PATH for the pytest processes it starts.
    config = DIDT_CONFIGS[spec["config"]]
    config_arg = didt_config_arg(config, tt_metal, logs_dir / f"{name}_config.json")
    cmd = [sys.executable, DIDT_RUNNER, "--config", config_arg, "--out", str(out_dir)]
    if mgd is not None:
        cmd += ["--mgd", str(mgd)]
    test_env = env.copy()
    test_env.setdefault("PYTHONPATH", str(tt_metal))
    log_path = logs_dir / f"{name}.log"
    cmdline = shlex.join(cmd)
    log(f"--- test '{name}' (didt_runner) ---")
    log(f"  cmd:  {cmdline}")
    log(f"  log:  {log_path}")

    if dry_run:
        print(f"  {name:30} (dry-run)")
        phase.add(
            Check(
                name=name,
                status=PASS,
                ip="other",
                details=f"(dry) config={config} log={log_path}",
                data={
                    "config": config,
                    "command": cmdline,
                    "rc": 0,
                    "duration_s": 0.0,
                    "log_file": str(log_path),
                    "status_json": None,
                    "testcases": {"passed": 0, "failed": 0, "failures": []},
                },
            )
        )
        return

    emit_running(name)
    telemetry_record.mark("test", name, edge="start")
    t0 = time.time()
    timed_out = False
    with log_path.open("w") as logf:
        # The runner stays in the suite's process group, so the whole-suite timeout's SIGTERM
        # (test_infrastructure/utils/diag_execution.py) reaches it too. The runner turns SIGTERM into killing its
        # workloads, which it starts in sessions of their own, and marking the attempt; it never resets on the way out.
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=test_env, cwd=str(tt_metal))
        try:
            rc = proc.wait(timeout=spec["timeout_s"])
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.terminate()
            try:
                rc = proc.wait(timeout=DIDT_RUNNER_TERM_GRACE_S)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait()
    dt = time.time() - t0

    run_dir = next(
        (Path(m.group(1)) for m in map(RUNNER_RUN_DIR_RE.match, log_path.read_text().splitlines()) if m), None
    )
    status_json = run_dir / "status.json" if run_dir else None
    passed, failed, failures, not_run = 0, 0, [], []
    note = ""
    if status_json is None or not status_json.is_file():
        note = f" no status.json ({'no run dir in the log' if run_dir is None else status_json})"
    else:
        try:
            passed, failed, failures, not_run = didt_runner_counts(status_json)
        except (OSError, ValueError) as e:
            note = f" unreadable status.json: {e}"
    if not_run:
        note += f" not run: {'; '.join(not_run)}"
    if timed_out:
        note += f" timeout after {spec['timeout_s']} s"
    did_not_run = not timed_out and failed == 0 and bool(note or passed == 0)
    status = SKIP if did_not_run else PASS if rc == 0 and not note and failed == 0 and passed > 0 else FAIL
    telemetry_record.mark("test", name, edge="end", status=status, rc=rc)
    suffix = f"({dt:.1f}s)"
    if status != PASS:
        suffix += f"  passed={passed} failed={failed}{note}"
    emit_result(name, status, suffix=suffix)
    details = (
        f"config={config} rc={rc} dur={dt:.1f}s passed={passed} failed={failed}{note} "
        f"status={status_json} log={log_path}"
    )
    data = {
        "config": config,
        "command": cmdline,
        "rc": rc,
        "duration_s": dt,
        "log_file": str(log_path),
        "status_json": str(status_json) if status_json else None,
        "testcases": {"passed": passed, "failed": failed, "failures": failures, "not_run": not_run},
    }
    if did_not_run:
        phase.add(
            setup_error(
                name, f"not every DIDT runner step ran (passed={passed} failed={failed}{note}) log={log_path}", **data
            )
        )
        return
    phase.add(Check(name=name, status=status, details=details, data=data, ip="other"))


def run_tests(
    tt_metal: Path,
    names: Sequence[str],
    phase: Phase,
    dry_run: bool,
    logs_dir: Path,
    name_suffix: str = "",
    skip_reset: bool = False,
    gddr_mbytes: int | None = None,
    eth_expected_links: int | None = None,
    skipped_fails: bool = False,
    mgd: Path | None = None,
) -> None:
    """Run the named TESTS / PYTESTS / DIDT_RUNNERS entries, in order. ``name_suffix`` keeps a rerun's checks and logs apart.
    ``skip_reset`` (--skip-reset) skips the DIDT_RUNNERS entries: the runner resets the galaxy before every attempt.
    ``gddr_mbytes``, if set, is passed to the GDDR entries as DRAM_TEST_MBYTES: the MB tested per GDDR controller, in
    place of the test's 32 MB default. ``eth_expected_links``, if set, is passed to the ETH entries as
    ETH_TEST_EXPECTED_LINKS: the links each chip must have up (0: not counted). ``skipped_fails`` FAILs a gtest entry
    with any skipped testcase, as the deployment test does; otherwise only one where nothing ran FAILs. ``mgd``
    (--mgd), if set, is the mesh graph descriptor every entry opens the mesh with, in place of the caller's
    TT_MESH_GRAPH_DESC_PATH or the single-galaxy default."""
    binary = next(
        (tt_metal / c for c in DEPLOYMENT_BIN_CANDIDATES if (tt_metal / c).is_file()),
        None,
    )
    bench = next((tt_metal / c for c in MEM_BENCH_CANDIDATES if (tt_metal / c).is_file()), None)
    if binary is None and any(n in TESTS for n in names):
        # Pytest-based entries don't need the gtest binary — record the FAIL
        # for the gtest set but keep going so they still run.
        phase.add(
            Check(
                name="deployment_binary_present",
                status=FAIL,
                details=f"none of {DEPLOYMENT_BIN_CANDIDATES} found under {tt_metal}",
                ip="other",
            )
        )

    env = os.environ.copy()
    env["TT_METAL_HOME"] = str(tt_metal)
    env["TT_METAL_RUNTIME_ROOT"] = str(tt_metal)  # newer name post-rename
    if mgd is not None:
        env[MGD_ENV] = str(mgd)
    env.setdefault(MGD_ENV, str(tt_metal / MGD))
    if binary is not None:
        # LD_LIBRARY_PATH: the build dir of the binary we picked comes first. run_diag.sh and the test_runner.sh shim
        # both set build/lib, which would load another build's libraries when the binary is build_Release's.
        lib = str(binary.parent.parent.parent / "lib")
        env["LD_LIBRARY_PATH"] = lib + (f":{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else "")

    logs_dir.mkdir(parents=True, exist_ok=True)

    for test in names:
        name = f"{test}{name_suffix}"
        if test in PYTESTS:
            run_pytest_test(name, PYTESTS[test], tt_metal, env, phase, dry_run, logs_dir)
            continue
        if test in DIDT_RUNNERS:
            if skip_reset:
                details = "--skip-reset: the DIDT runner resets the galaxy before every attempt"
                phase.add(Check(name=name, status=SKIP, details=details, ip="other"))
                continue
            # The runner resets the galaxy before each attempt, and a chip mid-reset reads all ones: the reset marker
            # keeps the hang guard from taking those chips off PCIe while it runs.
            capture("reset", name, "-")
            try:
                run_didt_runner(name, DIDT_RUNNERS[test], tt_metal, env, phase, dry_run, logs_dir, mgd=mgd)
            finally:
                capture("reset", name, "done")
            continue
        if test in BENCHES:
            run_bench(test, name, bench, tt_metal, env, phase, dry_run, logs_dir)
            continue
        if binary is None:
            continue
        spec = TESTS[test]
        filt = spec["filter"]
        test_env = {**env, **spec.get("env", {})}
        if gddr_mbytes is not None and test in GDDR_TESTS:
            test_env["DRAM_TEST_MBYTES"] = str(gddr_mbytes)
        if eth_expected_links is not None and test in ETH_TESTS:
            test_env[ETH_EXPECTED_LINKS_ENV] = str(eth_expected_links)
        env_overrides = {k: test_env[k] for k in GTEST_ENV_KEYS if k in test_env}
        cmd = [str(binary), f"--gtest_filter={filt}"]
        log_path = logs_dir / f"{name}.log"
        prefix = " ".join(f"{k}={v}" for k, v in env_overrides.items())
        cmdline = f"{prefix + ' ' if prefix else ''}{' '.join(cmd)}"
        log(f"--- test '{name}' ---")
        log(f"  cmd:  {cmdline}")
        log(f"  log:  {log_path}")

        if dry_run:
            print(f"  {name:30} (dry-run)")
            phase.add(
                Check(
                    name=name,
                    status=PASS,
                    ip=spec["ip"],
                    details=f"(dry) filter={filt} log={log_path}",
                    data={
                        "filter": filt,
                        "command": cmdline,
                        "rc": 0,
                        "duration_s": 0.0,
                        "env_overrides": env_overrides,
                        "log_file": str(log_path),
                        "testcases": {"passed": 0, "failed": 0, "skipped": 0, "failures": []},
                    },
                )
            )
            continue

        emit_running(name)
        telemetry_record.mark("test", name, edge="start", filter=filt)

        timeout_s = spec.get("timeout_s", STEP_TIMEOUT_S)
        if test in GDDR_TESTS:
            timeout_s = gddr_timeout_s(timeout_s, test_env)
        t0 = time.time()
        counts = {"passed": 0, "failed": 0, "skipped": 0}
        failures: list[str] = []
        in_flight: set[str] = set()  # testcases that have started but not yet ended
        with log_path.open("w") as logf:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=1,
                text=True,
                errors="replace",
                env=test_env,
                cwd=str(tt_metal),
                start_new_session=True,  # a group of its own, so a timeout stops its children too (stop_step)
            )

            def on_line(line: str) -> None:
                # All gtest output goes to the log file only — keep the console clean.
                logf.write(line)
                # Per-testcase accounting (dedup against double-counting from gtest's
                # end-of-run summary by tracking which tests are in-flight).
                if m := GTEST_RUN_RE.search(line):
                    in_flight.add(m.group(1))
                elif m := GTEST_OK_RE.search(line):
                    if m.group(1) in in_flight:
                        in_flight.discard(m.group(1))
                        counts["passed"] += 1
                elif m := GTEST_FAIL_RE.search(line):
                    if m.group(1) in in_flight:
                        in_flight.discard(m.group(1))
                        counts["failed"] += 1
                        failures.append(m.group(1))
                elif m := GTEST_SKIP_RE.search(line):
                    if m.group(1) in in_flight:
                        in_flight.discard(m.group(1))
                        counts["skipped"] += 1

            with step_group_follows_suite(proc):
                rc, timeout_note = run_step_output(proc, timeout_s, on_line)
        passed, failed, skipped = counts["passed"], counts["failed"], counts["skipped"]
        # A testcase still in flight when the step ended (it crashed or timed out mid-test) is a failure.
        failed += len(in_flight)
        failures += sorted(in_flight)
        dt = time.time() - t0

        # No test matched, all skipped, or the suite setup threw: not run, naming why. All skipped is a FAIL.
        details = (
            f"filter={filt} rc={rc} dur={dt:.1f}s passed={passed} failed={failed} skipped={skipped}{timeout_note} "
            f"log={log_path}"
        )
        status, details = grade(rc, passed, failed, log_path, details)
        # A step that fails only for its skips names no part: nothing in the unit failed.
        skips_only = skipped_fails and skipped and status == PASS
        if skips_only:
            status, details = FAIL, f"{skipped} testcase(s) skipped {details}"
        if status == FAIL and spec["ip"] == "eth" and (missing := missing_links(log_path)):
            data_missing = missing
            got = sorted({m["got"] for m in missing})
            details = (
                f"{len(missing)} chip(s) with fewer than {missing[0]['expected']} ETH links up "
                f"(got {got[0]}{'-' + str(got[-1]) if len(got) > 1 else ''}): {MISSING_LINKS_HINT} {details}"
            )
        else:
            data_missing = []
        telemetry_record.mark("test", name, edge="end", status=status, rc=rc)
        suffix = f"({dt:.1f}s)"
        if status != PASS:
            suffix += f"  passed={passed} failed={failed} skipped={skipped}{timeout_note}"
        emit_result(name, status, suffix=suffix)
        data = {
            "filter": filt,
            "command": cmdline,
            "rc": rc,
            "duration_s": dt,
            "timeout_s": timeout_s,
            "timed_out": bool(timeout_note),
            "env_overrides": env_overrides,
            "log_file": str(log_path),
            "testcases": {"passed": passed, "failed": failed, "skipped": skipped, "failures": failures},
        }
        if data_missing:
            data["missing_links"] = data_missing
        if skips_only:
            data[SKIPPED_ONLY] = True  # a FAIL of the qualification's rules, no fault of the unit: no verdict row
        parts: list[str] = []
        if status == FAIL and not details.startswith("not run:") and not skips_only:
            details, parts = name_faults(log_path, details, data)
        phase.add(Check(name=name, status=status, details=details, data=data, ip=spec["ip"], parts=parts))


def run_bench(
    test: str,
    name: str,
    binary: Path | None,
    tt_metal: Path,
    env: dict,
    phase: Phase,
    dry_run: bool,
    logs_dir: Path,
) -> None:
    """Run one BENCHES entry; PASS if no benchmark errored. Records GB/s per benchmark."""
    filt = BENCHES[test]
    if binary is None and not dry_run:
        phase.add(
            setup_error(name, f"mem_bench is not built: none of {MEM_BENCH_CANDIDATES} found under {tt_metal}", "pcie")
        )
        return
    log_path = logs_dir / f"{name}.log"
    out_path = logs_dir / f"{name}.json"
    chips, where = BENCH_CHIPS.get(test, BENCH_CHIP_0)
    cmd = [
        str(binary or "mem_bench"),
        *chips,
        f"--benchmark_filter={filt}",
        f"--benchmark_out={out_path}",
        "--benchmark_out_format=json",
    ]
    cmdline = shlex.join(cmd)
    log(f"--- test '{name}' (mem_bench) ---")
    log(f"  cmd:  {cmdline}")
    log(f"  log:  {log_path}")
    data: dict = {"filter": filt, "command": cmdline, "log_file": str(log_path)}
    if dry_run:
        print(f"  {name:30} (dry-run)")
        phase.add(Check(name=name, status=PASS, details=f"(dry) filter={filt} log={log_path}", data=data, ip="pcie"))
        return

    emit_running(name)
    telemetry_record.mark("test", name, edge="start")
    out_path.unlink(missing_ok=True)
    t0 = time.time()
    with log_path.open("w") as logf:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
            text=True,
            errors="replace",
            env=env,
            cwd=str(tt_metal),
            start_new_session=True,  # a group of its own, so a timeout stops its children too (stop_step)
        )
        with step_group_follows_suite(proc):
            rc, timeout_note = run_step_output(
                proc, MEM_BENCH_TIMEOUT_S, logf.write
            )  # a hung chip: a FAIL, run goes on
    dt = time.time() - t0
    try:
        runs = json.loads(out_path.read_text()).get("benchmarks") or []
    except (OSError, ValueError, AttributeError):
        runs = []
    errors = [r.get("error_message") or "skipped" for r in runs if r.get("error_occurred") or r.get("skipped")]
    gbps = {
        r["name"]: round(r["dev_bw"] / 1e9, 2) for r in runs if r.get("dev_bw")
    }  # the chip's kernels' rate, bytes/s
    status = PASS if rc == 0 and runs and not errors else FAIL
    telemetry_record.mark("test", name, edge="end", status=status, rc=rc)
    data.update(
        rc=rc,
        duration_s=dt,
        timeout_s=MEM_BENCH_TIMEOUT_S,
        timed_out=bool(timeout_note),
        result_file=str(out_path),
        gbps=gbps,
        errors=errors,
    )
    rate = ", ".join(f"{v} GB/s" for v in gbps.values()) or "no result"
    emit_result(name, status, suffix=f"({dt:.1f}s)  {where}: {rate}")
    details = (
        f"{'; '.join(errors) + ' ' if errors else ''}{where}: {rate} rc={rc} dur={dt:.1f}s{timeout_note} "
        f"passed={len(runs) - len(errors)} failed={len(errors)} log={log_path}"
    )
    if not runs and (why := mesh_placement_failure(log_path)):
        details = f"not run: {MESH_NOT_PLACED} ({why}) {details}"
    phase.add(Check(name=name, status=status, details=details, data=data, ip="pcie"))
