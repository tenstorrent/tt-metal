# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""didt_runner run loop: collect gate, then per step reset -> run -> tt-smi -> classify, fallbacks on FAIL/HANG."""

import json
import math
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .checks import (
    Result,
    Status,
    child_failure,
    classify_gtest,
    classify_pytest,
    collected_node_ids,
    determinism_device_ids,
    determinism_failures,
    determinism_runs,
    gddr_edc,
    gddr_result,
    gtest_listed,
    logged_throw,
    loop_seconds,
    margin_verdict,
    missing_node_ids,
    read_tail,
    sweep_last_step,
    sweep_points,
    sweep_skipped_windows,
)
from .chips import Chip, by_dev
from .config import MLA_REPS_OPT, Config, Fallback, StepCfg, opt_value
from .devices import (
    core_sweep_devices,
    identity,
    nd_report_devices,
    run_to_run_devices,
    triage_hang_devices,
)
from .noc_hang import noc_hang_devices, noc_hang_reason
from .noc_report import add_noc_links
from .status import Attempt, StepState, write

REPO = Path(__file__).resolve().parents[3]
TIMEOUT_RC = 124
# Same scripts as the gwdt hang triage: where each core is stuck (op mesh, running ops, callstacks), the ops around
# the hung one, NOC posted-write/ack counters that never drained, and firmware and link state.
HANG_TRIAGE = (
    "--run=dump_op_mesh --run=dump_running_operations --run=dump_op_window --op-window=20 "
    "--run=check_dram_health --run=dump_callstacks --run=check_noc_status --run=check_arc --run=check_eth_status"
)
ITER_OPT = "--didt-workload-iterations"
ITER_ENV = ("TT_DET_SWEEP_ITERS", "TT_SWEEP_ITERS", "MATMUL_ITERS")
DEVICE_ID_ENV = "DIDT_DEVICE_ID"
THROTTLE_ENV = "TT_MM_THROTTLE_PERF"
MIN_LOOP_ENV = "DIDT_MIN_LOOP_SECONDS"
MGD_ENV = "TT_MESH_GRAPH_DESC_PATH"
# tests/didt/conftest.py VDD_OFFSETS_MV: what --enable-vdd-offsets runs at each clock.
VDD_OFFSETS_MV = (0, 25, 50)
# A sweep pass is a galaxy reset, a mesh open and the sweep itself: with less budget left than this none starts, it
# would only be killed before it logs a summary.
MIN_SWEEP_PASS_S = 600
# A pass's timeout comes from its work: setup (reset, mesh open, first telemetry) plus SWEEP_POINT_S per clock and
# VDD point at the sweep's 1000 iterations. Measured on bhgx-dbg-04: setup about 280 s, a point about 185 s, a
# four-point sweep pass 1105 s in all; the constants leave margin over those.
SWEEP_SETUP_S = 420
SWEEP_POINT_S = 200
IDENTITY = ("dev", "bdf", "tray", "asic", "asic_id", "kmd")
ND_DATA = {"failed_checks", "elements", "cores"}
# Triage on a wedged chip can hang too; the bound keeps the hook's `kill -9 $PPID` reachable so the step ends.
TRIAGE_SECS = 1200
# each_chip: chip dev's process serves its inspector on this port + dev, so its triage reads that process only.
INSPECTOR_PORT_BASE = 50100


def _kill_group(p: subprocess.Popen) -> None:
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.wait()


NOT_FOUND_RC = 127  # a shell's code for a program it cannot run


# The only programs the runner starts: a command's first word must be one of these names, or a gtest binary the build
# put under build/test. Anything else is refused before it runs.
PROGRAMS = {"pytest": "pytest", "tt-smi": "tt-smi"}
GTEST_DIR = REPO / "build" / "test"


def _argv(cmd: str) -> list[str]:
    """cmd split into words as a shell would (shlex), its program checked against PROGRAMS / GTEST_DIR."""
    words = shlex.split(cmd)
    if not words:
        raise ValueError("empty command")
    program = PROGRAMS.get(words[0])
    if program is None:
        binary = Path(words[0]).resolve()
        if not binary.is_relative_to(GTEST_DIR.resolve()):
            raise ValueError(f"not a program the runner starts (pytest, tt-smi or a gtest under {GTEST_DIR})")
        program = str(binary)
    return [program, *words[1:]]


def _start(cmd: str, f, cwd: Path, env: dict) -> "subprocess.Popen | None":
    """cmd (see _argv) started without a shell, in its own session, output to f: the runner's commands are a program
    and its quoted arguments, never a pipeline. None (and the reason in f) when the program cannot be run."""
    try:
        return subprocess.Popen(
            _argv(cmd), cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True
        )
    except (OSError, ValueError) as e:
        f.write(f"cannot run {cmd}: {e}\n")
        return None


def sh(cmd: str, log: Path, env: dict, cwd: Path, timeout: float | None) -> int:
    """Run cmd (see _start) with output to log. On the wall timeout or an interrupt the whole process group dies: the
    workload runs in its own session, so Ctrl-C reaches only the runner, and a child it left would keep the chips open
    into the next reset."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        p = _start(cmd, f, cwd, env)
        if p is None:
            return NOT_FOUND_RC
        try:
            return p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_group(p)
            f.write(f"\nTIMEOUT after {timeout:g} s\n")
            return TIMEOUT_RC
        except BaseException:
            _kill_group(p)
            raise


def sh_all(jobs: list[tuple[str, Path, dict]], cwd: Path, timeout: float | None) -> list[int]:
    """Run every (cmd, log, env) at once, each as sh runs one. The wall timeout is shared: whatever still runs when
    it expires is killed with its group and gets the timeout exit code; an interrupt kills them all."""
    procs = []
    try:
        for cmd, log, env in jobs:
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(log, "w") as f:
                procs.append(_start(cmd, f, cwd, env))
        deadline = None if timeout is None else time.monotonic() + timeout
        rcs = []
        for p, (_, log, _) in zip(procs, jobs):
            if p is None:
                rcs.append(NOT_FOUND_RC)
                continue
            try:
                rcs.append(p.wait(timeout=None if deadline is None else max(0.0, deadline - time.monotonic())))
            except subprocess.TimeoutExpired:
                _kill_group(p)
                with open(log, "a") as f:
                    f.write(f"\nTIMEOUT after {timeout:g} s\n")
                rcs.append(TIMEOUT_RC)
        return rcs
    except BaseException:
        for p in procs:
            if p is not None:
                _kill_group(p)
        raise


def host() -> str:
    return socket.gethostname().split(".")[0]


def repo_commit(repo: Path = REPO) -> str:
    # The exabox-tools image ships the tree without .git or a git binary: the run is then "unknown", not a crash.
    # The timeout keeps a git stalled on a slow shared checkout from holding up the run before it starts.
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short=11", "HEAD"], cwd=repo, capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    return out.stdout.strip() or "unknown"


# Never inherited from the caller's shell: device selection would renumber `dev` away from the whole-host chip
# snapshot every join relies on, and a leftover throttle, hang hook or pin knob would change what the first attempt
# measures. pin_core sets its own knobs per rerun. A caller's mesh graph descriptor would also reach the one-chip
# each_chip processes; a step that needs one sets it in its config env.
DROPPED_ENV = (
    "TT_VISIBLE_DEVICES",
    "TT_METAL_VISIBLE_DEVICES",
    "TT_MESH_GRAPH_DESC_PATH",
    "TT_MM_THROTTLE_PERF",
    "TT_METAL_OPERATION_TIMEOUT_SECONDS",
    "TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE",
    DEVICE_ID_ENV,
    MIN_LOOP_ENV,
)


def base_env(repo: Path = REPO) -> dict[str, str]:
    """The repo's python_env comes first on PATH when it exists. Without one, as in the exabox-tools image, the
    caller's PATH and VIRTUAL_ENV stay as they are."""
    env = {
        **{k: v for k, v in os.environ.items() if k not in DROPPED_ENV},
        "TT_METAL_HOME": str(repo),
        "PYTHONPATH": str(repo),
    }
    venv = repo / "python_env"
    if venv.is_dir():
        env |= {"VIRTUAL_ENV": str(venv), "PATH": f"{venv / 'bin'}:{os.environ.get('PATH', '')}"}
    return env


def repo_python(repo: Path = REPO) -> str:
    venv_python = repo / "python_env" / "bin" / "python"
    return str(venv_python) if venv_python.is_file() else sys.executable


def triage_env(cfg: Config, csv: Path, repo: Path = REPO, inspector: tuple[int, Path] | None = None) -> dict[str, str]:
    """On a dispatch timeout metal runs tt-triage while the workload is still up, then the hook kills the pytest.
    inspector: (RPC port, log dir) of a process that does not use the default ones."""
    where = ""
    if inspector:
        port, logs = inspector
        where = f"--inspector-rpc-port={port} --inspector-log-path={logs} --inspector-disable-rank "
    return {
        "TT_METAL_OPERATION_TIMEOUT_SECONDS": str(cfg.hang_secs),
        "TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE": f"timeout {TRIAGE_SECS} "
        f"{repo_python(repo)} {repo}/tools/tt-triage.py "
        f"--disable-progress {HANG_TRIAGE} {where}--llm-output --llm-output-path={csv}; kill -9 $PPID",
    }


def double_iterations(opts: list[str], env: dict[str, str]) -> tuple[list[str], dict[str, str], dict[str, int]]:
    """A pinned rerun soaks twice as long as the attempt it follows. Returns the new opts, the env overrides, and
    every knob that was doubled with its new value."""
    out, used, i = [], {}, 0
    while i < len(opts):
        o = opts[i]
        if o.startswith(ITER_OPT + "="):
            used[ITER_OPT] = 2 * int(o.split("=", 1)[1])
            out.append(f"{ITER_OPT}={used[ITER_OPT]}")
        elif o == ITER_OPT and i + 1 < len(opts):
            used[ITER_OPT] = 2 * int(opts[i + 1])
            out += [o, str(used[ITER_OPT])]
            i += 1
        else:
            out.append(o)
        i += 1
    env_out = {k: str(2 * int(env[k])) for k in ITER_ENV if k in env}
    used |= {k: int(v) for k, v in env_out.items()}
    return out, env_out, used


def _quote(args: list[str]) -> str:
    return " ".join(shlex.quote(a) for a in args)


def _device_line(d: dict, why: str | None = None) -> str:
    """why: the failure text for a device the check names without a hang or ND result (a crash, a build error)."""
    who = " ".join([f"device {d['dev']}"] + [f"{k}={d[k]}" for k in ("bdf", "tray", "asic") if k in d])
    if d.get("hung"):
        what = "hung" + (f" in {d['op']}" if "op" in d else "")
        what += f", {d['core_count']} cores" if "core_count" in d else ""
    elif "failed_checks" in d:
        what = f"{d['failed_checks']}/{d['checks']} checks, pattern {d['pattern']}"
    elif "elements" in d:
        what = f"{d['elements']} elements differ"
    elif "cores" in d:
        what = "cores " + " ".join(f"({c['x']},{c['y']})x{c.get('elements', '?')}" for c in d["cores"])
    else:
        what = why or "failed"
    return f"{who}: {what}"


def _hang_persists(fb: Fallback) -> str:
    """A fallback run only after a hang that hangs too: its knobs do not cure it. Its triage stays in devices[]."""
    knob = f"throttle {fb.env[THROTTLE_ENV]}" if THROTTLE_ENV in fb.env else fb.name
    return f"hang persists at {knob}"


def _chip_name(d: dict) -> str:
    """dev is run-local: the BDF names the hardware."""
    return f"device {d['dev']}" + (f" ({d['bdf']})" if "bdf" in d else "")


def _same_chip(d: dict, t: dict) -> bool:
    """By BDF when both name one: `dev` shifts when a reset leaves a chip off the bus."""
    return d["bdf"] == t["bdf"] if "bdf" in d and "bdf" in t else d["dev"] == t["dev"]


@dataclass
class ChipResult:
    status: Status
    why: str
    devices: list[dict]
    warnings: list[str]
    line: str
    nd: bool = False


@dataclass
class SweepRun:
    """One full-mesh pass of the vf_sweep fallback: PASS, FAIL (ND somewhere) or HANG, and the devices it named."""

    status: Status
    why: str
    text: str
    log: Path
    devices: list[dict]
    warnings: list[str]
    dev_now: dict  # target key (BDF, or dev) -> its dev in this run, None when it is off the bus
    devs: list[int]  # the targets' devs in this run, as passed to --vf-sweep-devices
    opts: list[str]


def _iterations(opts: list[str]) -> int | None:
    value = opt_value(opts, ITER_OPT)
    return None if value is None else int(value)


class Runner:
    def __init__(
        self,
        cfg: Config,
        run_dir: Path,
        chips: list[Chip],
        co: bool,
        shell,
        snap=None,
        shell_all=sh_all,
        mgd: str | None = None,
    ):
        self.cfg, self.run_dir, self.chips, self.shell, self.snap = cfg, run_dir, by_dev(chips), shell, snap
        self.shell_all, self.mgd = shell_all, mgd
        self.header = {
            "tool": "didt_runner",
            "host": host(),
            "run": run_dir.name,
            "mode": "co" if co else "real",
            "commit": repo_commit(),
            "run_dir": str(run_dir),
            "config": {"path": str(cfg.path), "sha256": cfg.sha256},
            "chips": [c.as_dict() for c in chips],
        }
        self.states: list[StepState] = []
        self.current: str | None = None
        self.pin_missing: set[str] = set()
        self.aborted: str | None = None
        self.reset_failed = False
        # vf_sweep: chip (bdf, else dev) -> the step it was swept in, and the seconds spent sweeping in this run
        self.swept: dict = {}
        self.sweep_spent = 0.0

    def save(self) -> None:
        write(self.run_dir / "status.json", self.header, self.states, self.current)

    def note(self, line: str) -> None:
        line = f"{datetime.now():%H:%M:%S} {line}"
        print(line, flush=True)
        with open(self.run_dir / "run.log", "a") as f:
            f.write(line + "\n")

    def collect(self, steps: list[StepCfg]) -> dict[str, list[str]]:
        """One pytest --collect-only for every id. pytest prints no listing at all once any id is missing, so then
        each step whose ids were not listed is collected alone, and only a genuinely stale step fails."""
        missing = {s.key: gone for s in steps if s.runner == "gtest" and (gone := self._collect_gtest(s))}
        steps = [s for s in steps if s.runner != "gtest"]
        wanted = [i for s in steps for i in s.ids] + [x for s in steps for x in (s.pin_id, s.chip_id) if x]
        # a gtest-only selection: no pytest collect (with no ids it would collect the whole repo)
        found = set(self._collect(wanted, self.run_dir / "collect" / "collect.log")) if wanted else set()
        for s in steps:
            if not missing_node_ids(s.ids, list(found)):
                continue
            log = self.run_dir / "collect" / f"{s.key.replace(':', '_')}.log"
            if gone := missing_node_ids(s.ids, self._collect(s.ids, log)):
                missing[s.key] = gone
        # A stale pin id only disables that step's pin-core fallback; the step itself still runs.
        for s in steps:
            if s.pin_id and s.pin_id not in found:
                log = self.run_dir / "collect" / f"{s.key.replace(':', '_')}_pin.log"
                if missing_node_ids([s.pin_id], self._collect([s.pin_id], log)):
                    self.pin_missing.add(s.pin_id)
            if s.chip_id and s.chip_id not in found:
                log = self.run_dir / "collect" / f"{s.key.replace(':', '_')}_chip.log"
                if missing_node_ids([s.chip_id], self._collect([s.chip_id], log)):
                    self.pin_missing.add(s.chip_id)
        return missing

    def _collect_gtest(self, step: StepCfg) -> list[str]:
        """The ids whose binary is missing or does not list the test."""
        gone = []
        for i in step.ids:
            binary, test = i.split("::", 1)
            log = self.run_dir / "collect" / f"{step.key.replace(':', '_')}.log"
            if not (REPO / binary).is_file():
                gone.append(f"{i} (binary not built: {binary}, build with --build-metal-tests)")
                continue
            cmd = f"{_quote([str(REPO / binary)])} --gtest_list_tests {_quote(['--gtest_filter=' + test])}"
            self.shell(cmd, log, base_env(), REPO, self.cfg.collect["timeout"])
            if not gtest_listed(read_tail(log) if log.is_file() else "", test):
                gone.append(i)
        return gone

    def _collect(self, ids: list[str], log: Path) -> list[str]:
        c = self.cfg.collect
        self.shell(f"{c['cmd']} {_quote(ids)}", log, base_env(), REPO, c["timeout"])
        return collected_node_ids(read_tail(log)) if log.is_file() else []

    def reset(self, d: Path, r: dict) -> str | None:
        """None when a reset succeeded, else the log of the last try."""
        for n in range(1, r.get("tries", 1) + 1):
            log = d / ("reset.log" if n == 1 else f"reset.retry{n}.log")
            if self.shell(r["cmd"], log, base_env(), REPO, r["timeout"]) == 0:
                return None
        return str(log)

    def attempt(
        self,
        step: StepCfg,
        a: Attempt,
        d: Path,
        label: str,
        ids: list[str] | None = None,
        env: dict | None = None,
        opts: list[str] | None = None,
        reset: dict | None = None,
    ) -> None:
        a.status, a.start = Status.RUN, time.time()
        self.reset_failed = False
        self.save()
        self.note(f"{step.key} {label} start -> {d}")
        try:
            self._attempt(step, a, d, ids or step.ids, env or {}, step.opts if opts is None else opts, reset)
        except Exception as e:
            a.status, a.reason, a.details, a.devices = Status.FAIL, f"{type(e).__name__}: {e}", [], []
        except BaseException:
            a.status, a.reason, a.end = Status.FAIL, "interrupted", time.time()
            self.note(f"{step.key} {label} interrupted")
            raise
        a.end = time.time()
        self.note(f"{step.key} {label} {a.status.value} {a.reason}")
        self.save()

    def _attempt(
        self,
        step: StepCfg,
        a: Attempt,
        d: Path,
        ids: list[str],
        extra_env: dict,
        opts: list[str],
        reset: dict | None,
    ) -> None:
        d.mkdir(parents=True, exist_ok=True)
        r = reset or self.cfg.reset
        if failed_log := self.reset(d, r):
            a.status, a.log, self.reset_failed = Status.FAIL, failed_log, True
            a.reason = f"reset failed {r.get('tries', 1)}x: {r['cmd']}, see {d / 'reset.log'}"
            return
        chips, chip_warnings = self.chips_after_reset()
        log, csv = d / "log", d / "crash_triage.csv"
        a.log = str(log)
        env = {**base_env(), **self.mesh_env(step), **extra_env}
        cmd = "pytest " + _quote(ids + opts)
        if step.runner == "gtest":
            binary, test = ids[0].split("::", 1)
            report = d / "gtest.json"
            report.unlink(missing_ok=True)
            cmd = _quote([str(REPO / binary), f"--gtest_filter={test}", f"--gtest_output=json:{report}"] + opts)
        if step.runner in ("pytest", "gtest"):
            rc = self.shell(cmd, log, env | triage_env(self.cfg, csv), REPO, step.timeout)
        else:
            rcs = self.each_chip(cmd, d, env, sorted(chips), step.timeout)
        snap = d / "tt-smi.json"
        self.shell(self.cfg.smi["cmd"], snap, base_env(), REPO, self.cfg.smi["timeout"])

        if step.runner == "gtest":
            r, devices, warnings, whys = self.classify_gtest(step, rc, log, csv, d / "gtest.json", chips)
        elif step.runner == "pytest":
            r, devices, warnings, whys = self.classify(step, rc, log, csv, chips, len(ids))
        else:
            r, devices, warnings, whys = self.classify_chips(step, rcs, d, log, chips, len(ids))
        details = [_device_line(x, whys.get(x["dev"])) for x in devices] + warnings + (r.details if not devices else [])
        details += chip_warnings
        r = gddr_result(Result(r.status, r.reason, details), self.gddr(snap), {c.bdf: c.dev for c in chips.values()})
        a.status, a.reason, a.details, a.devices = r.status, r.reason, r.details, devices

    def local_root(self) -> Path:
        return Path(tempfile.gettempdir()) / f"didt_runner_{self.run_dir.name}"

    def each_chip(
        self, cmd: str | dict[int, str], d: Path, env: dict, devs: list[int], timeout: float | None
    ) -> dict[int, int]:
        """cmd once per chip, all at once, in chips/chip<dev>/. Each process gets its own inspector port and log dir,
        so a hung chip's triage reads its own process only, and its own kernel cache on local disk: 32 concurrent
        JIT builds into one NFS tree fail. cmd: one for every chip, or dev -> its own. Returns dev -> exit code."""
        jobs = []
        for dev in devs:
            out = d / "chips" / f"chip{dev}"
            port = INSPECTOR_PORT_BASE + dev
            chip_env = env | {
                # The BDF rank: UMD maps an integer through its BDF-sorted device list, and the test parses it as one.
                "TT_VISIBLE_DEVICES": str(dev),
                "TT_METAL_CACHE": str(self.local_root() / d.relative_to(self.run_dir) / f"chip{dev}"),
                "OUT_DIR": str(out),
                "TT_METAL_LOGS_PATH": str(out),
                "TT_METAL_INSPECTOR_RPC_SERVER_ADDRESS": f"localhost:{port}",
            }
            chip_env |= triage_env(
                self.cfg, out / "crash_triage.csv", inspector=(port, out / "generated" / "inspector")
            )
            jobs.append((cmd[dev] if isinstance(cmd, dict) else cmd, out / "pytest.log", chip_env))
        try:
            rcs = self.shell_all(jobs, REPO, timeout)
        finally:
            shutil.rmtree(self.local_root(), ignore_errors=True)
        return dict(zip(devs, rcs))

    def classify_chips(
        self, step: StepCfg, rcs: dict[int, int], d: Path, log: Path, chips: dict[int, Chip], n_ids: int
    ):
        """Each chip on its own: a non-empty triage CSV or a NOC hang line is a hang, else the child's pytest result
        and ND lines. The step is HANG when any chip hung, else FAIL when any failed. log gets one line per chip."""
        devices, warnings, whys, lines = [], [], {}, []
        hung, failed = [], []
        for dev, rc in sorted(rcs.items()):
            c = self.classify_chip(dev, rc, d / "chips" / f"chip{dev}", chips, n_ids, step.timeout)
            devices += c.devices
            warnings += c.warnings
            lines.append(c.line)
            if c.status == Status.HANG:
                hung.append(dev)
            elif c.status == Status.FAIL:
                failed.append(dev)
                if not c.nd:
                    whys[dev] = c.why
        log.write_text("\n".join(lines) + "\n")
        n = len(rcs)
        # One failure text on several chips is a shared cause, such as a setup error, not that many bad chips.
        causes = {whys.get(dev) for dev in failed}
        common = f": {next(iter(causes))}" if len(failed) > 1 and len(causes) == 1 and None not in causes else ""
        if hung:
            r = Result(
                Status.HANG, f"hung on {len(hung)}/{n} chips" + (f", failed on {len(failed)}{common}" if failed else "")
            )
        elif failed:
            r = Result(Status.FAIL, f"failed on {len(failed)}/{n} chips{common}")
        else:
            r = Result(Status.PASS, f"{n}/{n} chips passed")
        return r, devices, warnings, whys

    def classify_chip(
        self, dev: int, rc: int, out: Path, chips: dict[int, Chip], n_ids: int, timeout: float | None
    ) -> "ChipResult":
        """One chip's process of an each_chip-style run: a non-empty triage CSV or the NOC integrity test's wedged-chip
        lines are a hang, else its pytest result and ND lines, joined on dev (the child calls itself device 0)."""
        csv, chip_log = out / "crash_triage.csv", out / "pytest.log"
        if csv.is_file() and csv.stat().st_size > 0:
            found, warn = triage_hang_devices(csv.read_text(errors="replace"), chips, dev_override=dev)
            devices = found or [{**identity(dev, chips), "hung": True}]
            return ChipResult(Status.HANG, f"triage {csv}", devices, warn, f"chip {dev} HANG triage {csv}")
        text = read_tail(chip_log) if chip_log.is_file() else ""
        hung, warn = noc_hang_devices(text, chips, dev_override=dev)
        if hung:  # slow dispatch has no triage hook: the NOC integrity test names its wedged chip itself
            why = noc_hang_reason(hung)
            return ChipResult(Status.HANG, why, hung, warn, f"chip {dev} HANG {why} {chip_log}")
        timed_out = rc == TIMEOUT_RC
        if not timed_out and classify_pytest(text, n_ids).status == Status.PASS:
            return ChipResult(Status.PASS, "passed", [], [], f"chip {dev} PASS")
        nd, warn = ([], []) if timed_out else nd_report_devices(text, chips, dev_override=dev)
        if nd:
            return ChipResult(Status.FAIL, "ND", nd, warn, f"chip {dev} ND {chip_log}", nd=True)
        why = f"timeout after {timeout:g} s" if timed_out else child_failure(text, rc)
        return ChipResult(Status.FAIL, why, [identity(dev, chips)], warn, f"chip {dev} FAIL {why} {chip_log}")

    def chip_runs(
        self, step: StepCfg, d: Path, cmds: dict[int, str], env: dict, timeout: float | None
    ) -> tuple[dict[int, "ChipResult"], dict[int, Chip]] | None:
        """Reset, then cmds[dev] for each target chip at once, each process seeing only its chip (as each_chip). None
        when the reset failed (self.reset_failed is set)."""
        d.mkdir(parents=True, exist_ok=True)
        if self.reset(d, self.cfg.reset):
            self.reset_failed = True
            return None
        chips, _ = self.chips_after_reset()
        # A one-chip process takes no mesh graph descriptor: the step's is for the whole galaxy.
        env = {**base_env(), **{k: v for k, v in step.env.items() if k != MGD_ENV}, **env}
        rcs = self.each_chip(cmds, d, env, sorted(cmds), timeout)
        self.shell(self.cfg.smi["cmd"], d / "tt-smi.json", base_env(), REPO, self.cfg.smi["timeout"])
        return {
            dev: self.classify_chip(dev, rc, d / "chips" / f"chip{dev}", chips, 1, timeout) for dev, rc in rcs.items()
        }, chips

    def chips_after_reset(self) -> tuple[dict[int, Chip], list[str]]:
        """A reset can leave a chip off the bus, shifting every later dev; this attempt joins on the chips it ran on."""
        now = self.snap() if self.snap else []
        if not now:
            return self.chips, []
        before, after = {c.bdf for c in self.chips.values()}, {c.bdf for c in now}
        if before == after:
            return by_dev(now), []
        change = f"chip set changed after reset: {len(now)} chips, {len(self.chips)} at run start"
        change += f"; gone {', '.join(sorted(before - after))}" if before - after else ""
        change += f"; new {', '.join(sorted(after - before))}" if after - before else ""
        return by_dev(now), [change]

    def classify(self, step: StepCfg, rc: int, log: Path, csv: Path, chips: dict[int, Chip], n_ids: int):
        if csv.is_file() and csv.stat().st_size > 0:
            devices, warnings = triage_hang_devices(csv.read_text(errors="replace"), chips)
            return Result(Status.HANG, f"triage {csv}"), devices, warnings, {}
        text = read_tail(log) if log.is_file() else ""
        hung, warnings = noc_hang_devices(text, chips)
        if hung:  # slow dispatch has no triage hook: the NOC integrity test names its wedged chip itself
            return Result(Status.HANG, noc_hang_reason(hung)), hung, warnings, {}
        if rc == TIMEOUT_RC:
            return Result(Status.FAIL, f"timeout after {step.timeout:g} s"), [], [], {}
        r = classify_pytest(text, n_ids)
        if step.check == "core_sweep" and r.status == Status.PASS:
            skipped = sweep_skipped_windows(text)
            if skipped != 0:
                why = f"skipped windows: {'no line' if skipped is None else skipped}"
                # The sweep logs only the exception type of a skipped window; metal logged the throw itself.
                if skipped and (throw := logged_throw(text)):
                    why += f"; {throw}"
                r = Result(Status.FAIL, why)
        if step.check == "mla_determinism":
            want = int(opt_value(step.opts, MLA_REPS_OPT))
            got = determinism_runs(text)
            if r.status == Status.PASS and got != want:
                found = "no determinism line" if got is None else f"the line says {got}"
                r = Result(Status.FAIL, f"passed without the {want}-run determinism line ({found})")
            elif r.status != Status.PASS:
                lines = determinism_failures(text)
                differs = determinism_device_ids(lines)
                devices = [{**identity(d, chips), "differs": what} for d, what in differs.items()]
                whys = {d: f"{', '.join(what)} differ" for d, what in differs.items()}
                return Result(r.status, r.reason, r.details + lines), devices, [], whys
            return r, [], [], {}
        if r.status == Status.PASS:
            return r, [], [], {}
        if step.check == "nd_report":
            devices, warnings = nd_report_devices(text, chips)
            add_noc_links(devices, text)  # the NOC integrity test's link report, where it logged one
            return r, devices, warnings, {}
        if step.check == "run_to_run":
            return r, run_to_run_devices(text, chips), [], {}
        return r, core_sweep_devices(text, chips), [], {}

    def classify_gtest(self, step: StepCfg, rc: int, log: Path, csv: Path, report: Path, chips: dict[int, Chip]):
        if csv.is_file() and csv.stat().st_size > 0:
            devices, warnings = triage_hang_devices(csv.read_text(errors="replace"), chips)
            return Result(Status.HANG, f"triage {csv}"), devices, warnings, {}
        if rc == TIMEOUT_RC:
            return Result(Status.FAIL, f"timeout after {step.timeout:g} s"), [], [], {}
        try:
            doc = json.loads(report.read_text())
        except (OSError, ValueError):
            doc = None
        return classify_gtest(doc, read_tail(log) if log.is_file() else "", rc), [], [], {}

    def pin_core(self, step: StepCfg, fb: Fallback, state: StepState) -> None:
        """Rerun the step's per-chip test (pin_id) on each failing device of the first attempt, alone, at twice the
        iterations. A hung target gets the fallback's own reset first; a reset that fails here aborts the run."""
        first = state.first
        # Hung or ND is per device, never from the step status. ND data on the device, not only a name: a build error
        # or a killed child is no reason to pin.
        targets = [d for d in first.devices if d.get("hung") or ND_DATA & set(d)]
        if not targets:
            trigger = "hang" if first.status == Status.HANG else "nd"
            self._skip_pin(state, fb, "no failing device named by the first attempt", {"trigger": trigger})
            return
        unsupported = None
        if not step.pin_id:
            unsupported = "no per-chip test"
        elif step.pin_id in self.pin_missing:
            unsupported = f"pin id does not collect: {step.pin_id}"
        test = step.pin_id.split("::")[-1].split("[")[0] if step.pin_id else ""
        for t in targets:
            trigger = "hang" if t.get("hung") else "nd"
            # One chip iterates faster than the full mesh: the rerun loops at least as long as the original did, and
            # at least twice its iterations.
            first_log = Path(first.log) if first.log else None
            original = loop_seconds(first_log) if first_log else None
            loop_env, loop_notes = {}, []
            if original:
                loop_env[MIN_LOOP_ENV] = f"{math.ceil(original[0] * 10 - 1e-6) / 10:.1f}"
            else:
                loop_notes.append(
                    f"WARNING original loop time unknown (no iteration lines in {first_log or 'no log'}); "
                    "doubled iterations only"
                )
            extra = {
                "target": {k: t[k] for k in IDENTITY if k in t},
                "trigger": trigger,
                "cores": {"first": list(t.get("cores", [])), "rerun": []},
            }
            if unsupported:
                self._skip_pin(state, fb, f"unsupported fallback: {step.key} ({unsupported})", extra, warn=True)
                continue
            opts, env_iters, used = double_iterations(step.opts, step.env)
            extra["iterations"] = used
            extra["loop"] = {"original_s": round(original[0], 1)} if original else {}
            a = Attempt(
                fb.name,
                {**env_iters, DEVICE_ID_ENV: str(t["dev"]), **loop_env},
                opts,
                Status.PENDING,
                "",
                [],
                [],
                "",
                None,
                None,
                extra,
            )
            state.fallbacks.append(a)
            reset = fb.hang_reset if trigger == "hang" else None
            d = self.run_dir / f"{step.key.replace(':', '/')}_{fb.name}_dev{t['dev']}"
            self.attempt(step, a, d, f"{fb.name} dev {t['dev']}", [step.pin_id], a.env, opts, reset)
            if self.reset_failed:
                a.reason += "; run aborted"
                self.aborted = f"reset failed before the {fb.name} rerun of {step.key} on device {t['dev']}"
                self.note(f"ABORT {self.aborted}")
                self.save()
                return
            if original and a.log and (rerun_loop := loop_seconds(Path(a.log))):
                a.extra["loop"] |= {"rerun_s": round(rerun_loop[0], 1), "rerun_iterations": rerun_loop[1]}
            self._pin_result(step, a, t, test, used)
            a.details += loop_notes
            self.note(f"{step.key} {fb.name} dev {t['dev']} result {a.status.value} {a.reason}")
            self.save()

    def _pin_result(self, step: StepCfg, a: Attempt, t: dict, test: str, used: dict) -> None:
        rerun = [d for d in a.devices if _same_chip(d, t)]
        others = [d["dev"] for d in a.devices if not _same_chip(d, t)]
        a.devices = rerun
        a.extra["cores"]["rerun"] = list(rerun[0].get("cores", [])) if rerun else []
        notes = [f"WARNING failure on device {d}, outside the pinned chip" for d in others]
        if a.status == Status.HANG:
            pass
        elif rerun and rerun[0].get("hung"):
            a.status, a.reason = Status.FAIL, "hang reproduced on chip alone"
        elif rerun and ND_DATA & set(rerun[0]):
            nd = rerun[0]
            a.status = Status.FAIL
            a.reason = "ND reproduced on chip alone" + (
                f": {nd['failed_checks']}/{nd['checks']} checks" if "failed_checks" in nd else ""
            )
            if "failed_checks" in nd and not nd.get("cores"):
                notes.append(f"WARNING unsupported fallback: {step.key} (no ND-core attribution in {test})")
        elif a.status in (Status.PASS, Status.WARN):
            a.status, a.reason = Status.WARN, "not reproduced on chip alone"
        if not used:
            notes.append(f"WARNING iterations not doubled: no iteration knob for {step.key}")
        a.details = a.details + notes

    def chip_fallback(self, step: StepCfg, fb: Fallback, state: StepState) -> None:
        """Each hung device of the first attempt alone, all at once, with the fallback's env, at twice the iterations
        and at least the first attempt's loop time. One fallback entry per device."""
        targets = [t for t in state.first.devices if t.get("hung")]
        if not targets:
            self._skip_pin(state, fb, "no hung device named by the first attempt", {"trigger": "hang"})
            return
        if step.chip_id in self.pin_missing:
            self._skip_pin(state, fb, f"chip id does not collect: {step.chip_id}", {"trigger": "hang"}, warn=True)
            return
        first_log = Path(state.first.log) if state.first.log else None
        original = loop_seconds(first_log) if first_log else None
        opts, env_iters, used = double_iterations(step.opts, step.env)
        env = {**env_iters, **fb.env}
        if original:
            env[MIN_LOOP_ENV] = f"{math.ceil(original[0] * 10 - 1e-6) / 10:.1f}"
        d = self.run_dir / f"{step.key.replace(':', '/')}_{fb.name}"
        cmds = {t["dev"]: "pytest " + _quote([step.chip_id] + opts) for t in targets}
        attempts = {}
        for t in targets:
            extra = {"target": {k: t[k] for k in IDENTITY if k in t}, "trigger": "hang", "iterations": used}
            a = Attempt(fb.name, env, opts, Status.RUN, "", [], [], "", time.time(), None, extra)
            state.fallbacks.append(a)
            attempts[t["dev"]] = a
        self.note(f"{step.key} {fb.name} start on devices {sorted(attempts)} -> {d}")
        self.save()
        done = self.chip_runs(step, d, cmds, env, step.timeout)
        knob = ", ".join(f"{k}={v}" for k, v in fb.env.items())
        for dev, a in attempts.items():
            a.end = time.time()
            if done is None:
                a.status, a.reason = Status.FAIL, f"reset failed before the {fb.name} reruns; run aborted"
                continue
            results, chips = done
            c = results[dev]
            a.log, a.devices = str(d / "chips" / f"chip{dev}" / "pytest.log"), c.devices
            a.details = [_device_line(x, None if c.nd else c.why) for x in c.devices] + c.warnings
            if c.status == Status.PASS:
                a.status, a.reason = Status.PASS, f"passed alone at {knob}"
            elif c.status == Status.HANG:
                a.status, a.reason = Status.HANG, f"hang persists alone at {knob}"
            elif c.nd:
                a.status, a.reason = Status.FAIL, f"ND alone at {knob}"
            else:
                a.status, a.reason = Status.FAIL, c.why
            self.note(f"{step.key} {fb.name} dev {dev} result {a.status.value} {a.reason}")
        if done is None:
            self.aborted = f"reset failed before the {fb.name} reruns of {step.key}"
            self.note(f"ABORT {self.aborted}")
        self.save()

    def vf_sweep(self, step: StepCfg, fb: Fallback, state: StepState) -> None:
        """Each device with ND, in the first attempt or in a fallback before this one (a throttled rerun after a hang),
        swept under the load it failed under: the step's own full-mesh command again with --didt-vf-sweep over
        fb.freqs, once per load (the first attempt's, or that fallback's env and opts). AICLK and VDD are forced on
        those devices only (fb.force "failing"; "all" forces every device), the others run at the firmware's clock and
        voltage. With margin, the clocks that failed run again at every VDD offset: fewer failures with more voltage is
        MARGINAL, the same is DEFECT. One fallback entry per device. A chip is swept once per run. fb.budget_s bounds
        all sweeping in the run: no pass starts with less than MIN_SWEEP_PASS_S of it left, and a pass's timeout is
        cut to what is left of it."""
        targets, seen = [], set()
        # A rerun's load is its fallback's env and opts. pin_core reruns the chips the first attempt already names.
        loads = {f.name: f for f in step.fallbacks if f.kind in ("env", "chip")}
        earlier = [f for f in state.fallbacks if f.status == Status.FAIL and f.name in loads]
        for a, trigger in [(state.first, "nd")] + [(f, f.name) for f in earlier]:
            load = (
                ((), ()) if a is state.first else (tuple(sorted(loads[a.name].env.items())), tuple(loads[a.name].opts))
            )
            for t in a.devices:
                key = t.get("bdf", t["dev"])
                if ND_DATA & set(t) and not t.get("hung") and key not in seen:
                    seen.add(key)
                    # ND seen only in a rerun (throttled, after a hang): swept under that rerun's load, not the load
                    # that hung
                    targets.append((t, trigger, load))
        if not targets:
            self._skip_pin(state, fb, "no device with ND to sweep", {})
            return
        groups: dict[tuple, list] = {}
        for t, trigger, load in targets:
            extra = {"target": {k: t[k] for k in IDENTITY if k in t}, "trigger": trigger}
            done_in = self.swept.get(t.get("bdf", t["dev"]))
            if done_in:
                self._skip_pin(state, fb, f"{_chip_name(t)} already swept in {done_in}", extra | {"swept_in": done_in})
            else:
                groups.setdefault(load, []).append((t, trigger))
        for i, ((env, opts), group) in enumerate(groups.items()):
            d = self.run_dir / f"{step.key.replace(':', '/')}_{fb.name}{'' if i == 0 else f'_{i + 1}'}"
            self._sweep_group(step, fb, state, group, dict(env), list(opts), d)
            if self.aborted:
                return

    def mesh_env(self, step: StepCfg) -> dict[str, str]:
        """The step's env for a full-mesh run. When the caller gave a mesh graph descriptor (--mgd), every full-mesh
        attempt (pytest and gtest runners) without a descriptor of its own opens the mesh with it: the deployment
        suite's choice for this system's cabling, which auto discovery gets wrong on a torus-x galaxy (the (8,4)
        fixture then skips and the skip is a FAIL). A step that names a descriptor in its config env keeps it: that
        is the topology its test asks for (nd:mla-soak runs the torus-xy variant, which a mesh descriptor cannot
        serve). Without --mgd a step without one keeps auto discovery. One-chip processes (each_chip, chip_runs)
        never get one."""
        env = dict(step.env)
        if self.mgd and step.runner in ("pytest", "gtest") and MGD_ENV not in env:
            env[MGD_ENV] = self.mgd
        return env

    def _budget_left(self, fb: Fallback) -> float | None:
        return None if fb.budget_s is None else fb.budget_s - self.sweep_spent

    def _pass_timeout(self, fb: Fallback, points: int) -> float:
        """Setup plus SWEEP_POINT_S per point of the pass, capped by fb.timeout if set and by what is left of
        fb.budget_s (the whole run's safety cap)."""
        caps = [SWEEP_SETUP_S + points * SWEEP_POINT_S]
        if fb.timeout is not None:
            caps.append(fb.timeout)
        left = self._budget_left(fb)
        if left is not None:
            caps.append(left)
        return min(caps)

    def _budget_spent(self, fb: Fallback) -> bool:
        left = self._budget_left(fb)
        return left is not None and left < MIN_SWEEP_PASS_S

    def _sweep_group(
        self, step: StepCfg, fb: Fallback, state: StepState, group: list, env: dict, load_opts: list, d: Path
    ) -> None:
        """One sweep (and margin) pass on the full mesh for the devices of group, which failed under env and
        load_opts."""
        if self._budget_spent(fb):
            for t, trigger in group:
                extra = {"target": {k: t[k] for k in IDENTITY if k in t}, "trigger": trigger, "budget": True}
                why = (
                    f"sweep budget spent: {self.sweep_spent:.0f} s of {fb.budget_s:g} s used, under the "
                    f"{MIN_SWEEP_PASS_S} s a pass needs left; {_chip_name(t)} not swept"
                )
                self._skip_pin(state, fb, why, extra, warn=True)
            return
        n = fb.sweep_iterations or _iterations(step.opts) or 1000
        freqs = sorted(fb.freqs)
        # The sweep runs every clock in one test; the wall timeout is the fallback's, pytest's own is lifted.
        base_opts, skip = [], False
        for o in step.opts + load_opts:
            if skip or o.startswith("--timeout"):
                skip = o == "--timeout"
                continue
            base_opts.append(o)
        sweep = lambda clocks, margin, on: (
            [f"--didt-vf-sweep={','.join(map(str, clocks))}", f"--sweep-iterations={n}"]
            + (["--enable-vdd-offsets"] if margin else [])
            + ([] if fb.force == "all" else [f"--vf-sweep-devices={','.join(map(str, on))}"])
        )
        attempts = {}
        for t, trigger in group:
            extra = {
                "target": {k: t[k] for k in IDENTITY if k in t},
                "trigger": trigger,
                "force": fb.force,
                "forced": [],
                "freqs": freqs,
                "sweep_iterations": n,
                "points": [],
                "margin": {},
                "verdict": "",
            }
            a = Attempt(fb.name, env, [], Status.RUN, "", [], [], "", time.time(), None, extra)
            state.fallbacks.append(a)
            key = t.get("bdf", t["dev"])
            attempts[key] = a
            self.swept[key] = step.key
        names = ", ".join(_chip_name(t) for t, _ in group)
        what = names if fb.force == "failing" else f"every device (judging {names})"
        self.note(f"{step.key} {fb.name} start, forced on {what}: {freqs} MHz x {n} iterations -> {d}")
        self.save()

        def one_pass(label, clocks, margin, keys):
            began = time.monotonic()
            points = len(clocks) * (len(VDD_OFFSETS_MV) if margin else 1)
            run = self.sweep_run(
                step,
                d / label,
                lambda devs: base_opts + sweep(clocks, margin, devs),
                keys,
                env,
                self._pass_timeout(fb, points),
            )
            self.sweep_spent += time.monotonic() - began
            if run is not None:
                for k in keys:
                    attempts[k].opts = attempts[k].opts or run.opts
                    if label == "sweep":
                        attempts[k].extra["forced"] = run.devs if fb.force == "failing" else "all"
            return run

        run = one_pass("sweep", freqs, False, list(attempts))
        margin_at = {}
        if run is not None:
            for k, a in attempts.items():
                failing = self._sweep_pass(a, k, run, "sweep", freqs, (0,))
                if failing and fb.margin and run.status != Status.HANG:
                    margin_at[k] = failing
        if margin_at and run is not None:
            clocks = sorted({freqs[0]}.union(*margin_at.values()))
            for k in margin_at:
                attempts[k].extra["margin_clocks"] = clocks
            if self._budget_spent(fb):
                for k in margin_at:
                    attempts[k].extra["margin_skipped"] = f"sweep budget spent ({fb.budget_s:g} s)"
                self.note(f"WARNING {step.key} {fb.name} margin pass skipped: sweep budget spent")
            else:
                est = SWEEP_SETUP_S + len(clocks) * len(VDD_OFFSETS_MV) * SWEEP_POINT_S
                left = self._budget_left(fb)
                if left is not None and left < est:
                    self.note(
                        f"WARNING {step.key} {fb.name} margin pass needs about {est:.0f} s, budget left {left:.0f} s: "
                        "it will be cut to the budget left"
                    )
                names = ", ".join(_chip_name(attempts[k].extra["target"]) for k in margin_at)
                self.note(f"{step.key} {fb.name} margin on {names} at {clocks} MHz, VDD +{list(VDD_OFFSETS_MV)} mV")
                run = one_pass("margin", clocks, True, list(margin_at))
                for k in margin_at:
                    if run is None:  # the sweep pass's points stand; the abort is in the reason
                        attempts[k].extra["margin_skipped"] = "reset failed before the margin pass; run aborted"
                    else:
                        self._sweep_pass(attempts[k], k, run, "margin", clocks, VDD_OFFSETS_MV)
        for k, a in attempts.items():
            a.end = time.time()
            if run is None and not a.extra["points"] and "hung_at" not in a.extra:
                a.status, a.reason = Status.FAIL, f"reset failed before the {fb.name} runs; run aborted"
                continue
            self._sweep_verdict(a, fb.margin)
            self.note(f"{step.key} {fb.name} {_chip_name(a.extra['target'])} result {a.status.value} {a.reason}")
        if run is None:
            self.aborted = f"reset failed before the {fb.name} runs of {step.key}"
            self.note(f"ABORT {self.aborted}")
        self.save()

    def sweep_run(
        self, step: StepCfg, d: Path, opts_for, keys: list, extra_env: dict, timeout: float | None
    ) -> "SweepRun | None":
        """Reset, then the step's ids on the full mesh with opts_for(devs), the step's env (plus extra_env) and the hang
        triage hook. keys name the target chips (BDF, or dev when the run has no BDFs); devs are their numbers after
        this reset, which can renumber. None when the reset failed (self.reset_failed is set)."""
        d.mkdir(parents=True, exist_ok=True)
        if self.reset(d, self.cfg.reset):
            self.reset_failed = True
            return None
        chips, warnings = self.chips_after_reset()
        by_bdf = {c.bdf: dev for dev, c in chips.items()}
        dev_now = {k: by_bdf.get(k) if isinstance(k, str) else k for k in keys}
        devs = sorted(v for v in dev_now.values() if v is not None)
        opts = opts_for(devs)
        log, csv = d / "log", d / "crash_triage.csv"
        if not devs:
            why = "no target chip on the bus after the reset"
            return SweepRun(Status.FAIL, why, "", log, [], warnings, dev_now, devs, opts)
        env = {**base_env(), **self.mesh_env(step), **extra_env}
        rc = self.shell("pytest " + _quote(step.ids + opts), log, env | triage_env(self.cfg, csv), REPO, timeout)
        self.shell(self.cfg.smi["cmd"], d / "tt-smi.json", base_env(), REPO, self.cfg.smi["timeout"])
        text = read_tail(log) if log.is_file() else ""
        if csv.is_file() and csv.stat().st_size > 0:
            hung, warn = triage_hang_devices(csv.read_text(errors="replace"), chips)
            return SweepRun(Status.HANG, f"triage {csv}", text, log, hung, warnings + warn, dev_now, devs, opts)
        hung, warn = noc_hang_devices(text, chips)
        if hung:  # slow dispatch has no triage hook: the NOC integrity test names its wedged chip itself
            return SweepRun(Status.HANG, noc_hang_reason(hung), text, log, hung, warnings + warn, dev_now, devs, opts)
        if rc == TIMEOUT_RC:  # no triage: a slow run, not a hang (HANG only from a triage CSV or NOC hang lines)
            why = f"timeout after {timeout:g} s" if timeout is not None else "timeout"
            return SweepRun(Status.FAIL, why, text, log, [], warnings, dev_now, devs, opts)
        nd, warn = nd_report_devices(text, chips)
        why = child_failure(text, rc)
        return SweepRun(Status.FAIL if nd else Status.PASS, why, text, log, nd, warnings + warn, dev_now, devs, opts)

    def _sweep_pass(
        self, a: Attempt, key, run: "SweepRun", label: str, clocks: list[int], offsets: tuple[int, ...]
    ) -> list[int]:
        """Record one sweep pass for the chip key names on its attempt; return the clocks with ND (or the hang) at VDD
        +0."""
        target = a.extra["target"]
        dev = run.dev_now.get(key)
        if dev is None:
            why = "not on the bus after the reset" if run.devs else run.why
            a.details.append(f"WARNING {label}: {_chip_name(target)} {why}")
            a.extra.setdefault("no_summary", {})[label] = why
            a.details += run.warnings
            return []
        me = {**target, "dev": dev}
        mine = [x for x in run.devices if _same_chip(x, me)]
        if label == "sweep":
            a.log, a.devices = str(run.log), mine
            a.details += [_device_line(x) for x in mine]
            others = [_chip_name(x) for x in run.devices if x not in mine]
            if others:
                what = "hung" if run.status == Status.HANG else "ND"
                a.details.append(f"also {what} in this run: {', '.join(others)}")
        # A point with no check is no measurement (missing data is omitted): the step a test cut short before its
        # first check, listed in the summary it logs on the way out (a NOC hang releases the forces and exits)
        points = [
            {**p, "pass": label, "result": "ND" if p["k"] else "PASS"} for p in sweep_points(run.text, dev) if p["n"]
        ]
        if run.status == Status.HANG:
            # The killed process never logs its summary: the hang point is the last step it started.
            steps = [(m, o) for m in clocks for o in offsets]
            last = sweep_last_step(run.text)
            hung = [x for x in run.devices if x.get("hung")]
            h = {"pass": label, "devices": sorted(x["dev"] for x in hung)}
            h["chips"] = [_chip_name(x) for x in sorted(hung, key=lambda x: x["dev"])]
            # triage that names no device cannot clear this one
            h["this_chip"] = not hung or any(_same_chip(x, me) for x in hung)
            if last and last[0] <= len(steps):
                mhz, off = steps[last[0] - 1]
                points.append({"mhz": mhz, "offset": off, "pass": label, "result": "HANG"})
                h = {"mhz": mhz, "offset": off} | h
            a.extra["hung_at"] = h
        elif not points:
            a.details.append(f"WARNING {label}: no VF sweep summary for {_chip_name(me)} in {run.log} ({run.why})")
            a.extra.setdefault("no_summary", {})[label] = run.why
        a.extra["points"] += points
        a.details += run.warnings
        return sorted({p["mhz"] for p in points if p["offset"] == 0 and p["result"] in ("ND", "HANG")})

    def _sweep_verdict(self, a: Attempt, margin: bool) -> None:
        pts = a.extra["points"]
        failing = sorted({p["mhz"] for p in pts if p["pass"] == "sweep" and p["result"] == "ND"})
        sweep = [p for p in pts if p["pass"] == "sweep" and p["result"] != "HANG"]  # measured points only
        h = a.extra.get("hung_at")
        where = (f" at {h['mhz']} MHz VDD +{h['offset']} mV" if "mhz" in h else "") if h else ""
        if h and h["this_chip"]:
            who = f" (triage: {', '.join(h['chips'])})" if h["chips"] else ""
            a.status, a.extra["verdict"] = Status.HANG, "HANG"
            a.reason = f"hang in the {h['pass']} pass{where}{who}" + (f"; ND at {failing} MHz" if failing else "")
            return
        # Another chip hung the shared run: judge this one on the points it has, never as HANG
        other = f"; the {h['pass']} pass hung{where} on {', '.join(h['chips'])}" if h else ""
        if skipped := a.extra.get("margin_skipped"):
            other += f"; margin pass skipped: {skipped}"
        if not sweep:
            why = a.extra.get("no_summary", {}).get("sweep")
            a.status, a.extra["verdict"] = Status.FAIL, "NO_DATA"
            a.reason = "no VF sweep summary in the log" + (f" ({why})" if why else "") + other
            return
        if not failing:
            a.status, a.extra["verdict"] = Status.WARN, "NOT_REPRODUCED"
            a.reason = f"no ND at {a.extra['freqs']} MHz in the sweep{other}"
            return
        if not margin:
            a.status, a.extra["verdict"] = Status.FAIL, "ND"
            a.reason = f"ND at {failing} MHz{other}"
            return
        margin_pts = [p for p in pts if p["pass"] == "margin"]
        a.extra["margin"] = {str(m): margin_verdict(margin_pts, m) for m in failing}
        verdicts = set(a.extra["margin"].values())
        verdict = next(
            (v for v in ("DEFECT", "MARGINAL", "INCONCLUSIVE", "INCOMPLETE", "NOT_REPRODUCED") if v in verdicts),
            "INCOMPLETE",
        )
        a.extra["verdict"] = verdict
        a.status = Status.WARN if verdict == "NOT_REPRODUCED" else Status.FAIL
        a.reason = (
            f"{verdict}: ND at {failing} MHz; VDD margin "
            + ", ".join(f"{m} MHz {v}" for m, v in a.extra["margin"].items())
            + other
        )

    def _skip_pin(self, state: StepState, fb: Fallback, why: str, extra: dict, warn: bool = False) -> None:
        details = [f"WARNING {why}"] if warn else []
        state.fallbacks.append(Attempt(fb.name, {}, [], Status.SKIP, why, details, [], "", None, None, extra))
        self.note(("WARNING " if warn else "") + why)
        self.save()

    def gddr(self, snap: Path) -> list:
        try:
            return [(snap.name, e) for e in gddr_edc(json.loads(snap.read_text()))]
        except (OSError, ValueError):
            return []


def _pending() -> Attempt:
    return Attempt(None, {}, [], Status.PENDING, "", [], [], "", None, None)


def run(
    cfg: Config,
    run_dir: Path,
    chips: list[Chip],
    only: set[str] | None,
    skip: set[str],
    co: bool,
    shell=sh,
    snap=None,
    shell_all=sh_all,
    mgd: str | None = None,
) -> int:
    """Every selected step in config order; a FAIL or HANG never stops the next step. Exit code: 1 when any step's
    first attempt FAILed or HUNG, else 0."""
    r = Runner(cfg, run_dir, chips, co, shell, snap, shell_all, mgd)
    selected = [s for s in cfg.steps if (only is None or s.key in only) and s.key not in skip]
    states = {s.key: StepState(s.key, _pending(), []) for s in cfg.steps}
    for s in cfg.steps:
        if s not in selected:
            states[s.key].first.status, states[s.key].first.reason = Status.SKIP, "by user"
    r.states = list(states.values())
    r.save()

    start = time.time()
    missing = r.collect(selected)
    for s in selected:
        a = states[s.key].first
        a.start, a.end = start, time.time()
        if s.key in missing:
            a.status, a.reason = Status.FAIL, "does not collect: " + ", ".join(missing[s.key])
            a.log = str(run_dir / "collect")
        elif co:
            a.status, a.reason = Status.PASS, "collects"
    r.save()

    try:
        for s in [] if co else selected:
            if s.key in missing:
                continue
            r.current = s.key
            state = states[s.key]
            d = run_dir / s.key.replace(":", "/")
            r.attempt(s, state.first, d, "first")
            if state.first.status in (Status.FAIL, Status.HANG):
                for fb in s.fallbacks:
                    if fb.kind == "pin_core":
                        r.pin_core(s, fb, state)
                    elif fb.kind == "vf_sweep":
                        r.vf_sweep(s, fb, state)
                    elif fb.kind == "chip":
                        if state.first.status.value in fb.on:
                            r.chip_fallback(s, fb, state)
                    elif state.first.status.value in fb.on:
                        f = Attempt(fb.name, dict(fb.env), list(fb.opts), Status.PENDING, "", [], [], "", None, None)
                        state.fallbacks.append(f)
                        r.attempt(s, f, d.with_name(f"{d.name}_{fb.name}"), fb.name, env=fb.env, opts=s.opts + fb.opts)
                        if f.status == Status.HANG and fb.on == ("HANG",):
                            f.reason = _hang_persists(fb)
                            r.note(f"{s.key} {fb.name} result {f.status.value} {f.reason}")
                            r.save()
                    if r.aborted:
                        break
            if r.aborted:
                for rest in selected[selected.index(s) + 1 :]:
                    if states[rest.key].first.status == Status.PENDING:
                        states[rest.key].first.status = Status.SKIP
                        states[rest.key].first.reason = f"run aborted: {r.aborted}"
                break
    finally:
        r.current = None
        r.save()
    bad = [s.key for s in selected if states[s.key].first.status in (Status.FAIL, Status.HANG)]
    r.note(
        f"done: {len(selected) - len(bad)}/{len(selected)} steps passed" + (f"; failed {', '.join(bad)}" if bad else "")
    )
    return 1 if bad else 0
