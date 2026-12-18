"""Real-boundary probes for the Before Loop (PLAN sections 7.1/7.3/7.4).

Production implementations for the three injectable boundaries M3 left mocked:

  tt_smi_probe            environment_check probe — closes TBD(env-script).
  sdk_model_files_runner  read_model_files runner — the SDK sub-agent (the ONLY
                          LLM call in this module; output is validated by
                          model_files._validate, never trusted).
  make_run_profiled       tracy stage-1 RUN per the stage-1 REAL-RUN contract
                          (command from GUIDELINES/09 section 1; tee log;
                          watermark-glob CSV discovery; archive-before-parse;
                          crash on nonzero/timeout/no-CSV).
"""

from __future__ import annotations

import functools
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

from .environment import EnvironmentError_


def observed_tracy_baseline_seconds(manifest_path) -> float:
    """Seconds the tracy baseline took, from the run's own events.jsonl. 0.0 when not recorded.

    THREE PLACES PARSED THIS, identically: adaptive_backstop and adaptive_op_timeout here, and
    run.py's _baseline_ceiling -- each opening events.jsonl beside the manifest, skipping blank
    lines, json-loading each one and matching stage == "tracy_baseline" with event == "done". Three
    copies of one file format is three places to change when the event is renamed, and nothing to
    keep them agreeing meanwhile.
    """
    try:
        import json as _json

        for ln in (Path(manifest_path).parent / "events.jsonl").read_text().splitlines():
            if not ln.strip():
                continue
            e = _json.loads(ln)
            if e.get("stage") == "tracy_baseline" and e.get("event") == "done" and e.get("seconds"):
                return float(e["seconds"])
    except Exception:  # noqa: BLE001 -- an unreadable log is no observation, never a failure
        return 0.0
    return 0.0


def adaptive_backstop(floor_default: int = 3600, mult: int = 3, env_key: str = "PERF_MCP_MEASURE_BACKSTOP") -> int:
    """Hard backstop for a long device operation.

    Was `max(floor_default, mult*baseline)` capped at the ceiling -- and since 3*baseline only beats
    a 3600 s floor above a ~1200 s baseline, the floor was the de-facto policy for every model
    actually run, including the PCC gate (the longest operation in a round). Same defect the other
    timers were fixed for, so it now uses the same chain: observed p95 for this op, else an
    agent estimate from the model's own evidence, else scaled from its baseline.
    """
    override = os.environ.get(env_key)
    if override:
        try:
            return int(override)
        except ValueError:
            pass
    _chained = adaptive_op_timeout("pcc", mult=float(mult))
    if _chained > 0:
        return _chained
    floor = floor_default
    ceil = 10800
    base = 0.0
    mp = os.environ.get("PERF_MCP_MANIFEST")
    if mp:
        m = Path(mp)
        try:
            cfg = json.loads(m.read_text()).get("config", {}) or {}
            ceil = int(cfg.get("timeout", ceil) or ceil)
        except Exception:  # noqa: BLE001
            pass
        base = observed_tracy_baseline_seconds(m) or base
    # Same arithmetic as every other budget in this tree, so it is asked for rather than repeated.
    return sized_budget(base, floor, mult=mult, ceiling_s=ceil)


# ---------------------------------------------------------------------------
# 7.1 environment probe — `tt-smi -s` (TBD(env-script): CLOSED)
# ---------------------------------------------------------------------------


def adaptive_op_timeout(op: str, *, env_key: str = "", mult: float = 0.0) -> int:
    """Timeout for one operation, scaled from OBSERVED durations for that operation.

    Agent-side counterpart to cc_optimize.run.adaptive_timer (importing run.py from here
    would be circular). Reads the same observed_durations.json the round writes, falling
    back to the tracy baseline scaled into the operation's units. No absolute floors --
    they were the BUG 4 defect: a 240 s build cap vs llama's real 872 s build, and a 300 s
    agent-call cap on a model whose calls take 900 s, while a 3 ms module got 3600 s.
    """
    if env_key:
        ov = os.environ.get(env_key)
        if ov:
            try:
                return int(ov)
            except ValueError:
                pass
    min_s = float(os.environ.get("PERF_MCP_MIN_TIMER_S", "30") or "30")
    ceil = 10800.0
    base = 0.0
    cost = 0.0
    mp = os.environ.get("PERF_MCP_MANIFEST")
    if mp:
        m = Path(mp)
        try:
            cfg = json.loads(m.read_text()).get("config", {}) or {}
            ceil = float(cfg.get("timeout", ceil) or ceil)
        except Exception:  # noqa: BLE001
            pass
        try:
            obs = json.loads((m.parent / "observed_durations.json").read_text()).get(op) or []
            vals = sorted(float(x) for x in obs if float(x) > 0)
            if vals:
                cost = vals[min(len(vals) - 1, int(0.95 * len(vals)))]
        except Exception:  # noqa: BLE001
            pass
        if cost <= 0:
            base = observed_tracy_baseline_seconds(m) or base

    if cost > 0:
        # OBSERVED cost for this very operation on this very model: the only precise input.
        return int(min(ceil, max(min_s, (mult or 4.0) * cost)))

    # COLD START -- no observation yet. Ask the agent to size it from this model's own evidence
    # rather than applying a per-op multiplier table, which is a guess about every future model
    # frozen at authoring time (that table is what put a 240 s cap against llama's 872 s build).
    est = _agent_seconds(op, base, ceil)
    if est > 0:
        return int(min(ceil, max(min_s, est)))
    # No observation and no agent. Do NOT invent a fixed number (300/240 were the defect) and do
    # NOT concede the whole ceiling either -- that would let a frozen call sit for hours. Scale from
    # the model's OWN baseline with one generous factor, so a 3 s module is judged in seconds and an
    # 8B pipeline gets room for its real work. One constant, no per-operation table.
    # With no observation AND no agent there is genuinely nothing to derive an op's cost from. The
    # options are a table of relative op costs (a guess about every future model, frozen at authoring
    # time -- and dropping it made a tiny module's PCC backstop 37 s where the table implied 170 s),
    # or conceding the operator's own ceiling. Concede: a budget that is too TIGHT kills healthy work
    # and wastes the run, while a loose one only delays detection -- and round liveness is judged
    # separately by watchdog_decide from real evidence, not by this clock.
    return int(max(min_s, ceil))


def _agent_seconds(op: str, baseline_s: float, ceiling_s: float) -> float:
    """Agent-estimated budget for `op` on this model, cached per (op, baseline)."""
    try:
        from . import integrity as _integrity
    except Exception:  # noqa: BLE001
        return 0.0
    model = os.environ.get("PERF_MCP_TASK", "") or "the model under test"
    known = (
        "its full profiled baseline run takes %.1f s" % baseline_s
        if baseline_s > 0
        else "its baseline duration is not yet known"
    )
    return _integrity.ask_number(
        "A Tenstorrent TTNN performance-optimization tool needs a timeout for ONE operation of kind "
        "%r on %s, where %s. Operation kinds: 'profile' = one tracy-profiled forward pass; 'pcc' = "
        "the full end-to-end correctness test; 'build' = generating/compiling and running a perf "
        "test; 'round' = a complete edit -> correctness -> measure -> commit cycle; 'agent' = one LLM "
        "call that may use many tool turns. How many seconds should the budget be?" % (op, model, known),
        lo=30.0,
        hi=ceiling_s,
        cache_key="timeout|%s|%s|%d" % (op, model, int(baseline_s)),
    )


def board_to_arch(board_type: str) -> str | None:
    b = (board_type or "").strip().lower()
    if not b:
        return None
    try:
        from scripts.tt_hw_planner.hardware import HARDWARE
    except Exception:
        return None
    for box in HARDWARE:
        for bt in box.board_types:
            if bt and b.startswith(bt.lower()):
                return box.arch.lower()
    return None


def device_is_responsive(timeout_s: float = 20.0) -> bool:
    """Does the board answer at all? The question a timeout must ask before resetting anything.

    DELIBERATELY NOT tt_smi_probe. That one raises on an unrecognised board_type -- measured here,
    it rejects this host's own `p300c` -- and a board that answers with a name the table lacks is
    ALIVE. Conflating "did not answer" with "answered something unfamiliar" would reset healthy
    hardware, which is the exact failure this check exists to prevent.

    So the bar is only: did tt-smi return, and did it name any device. No arch mapping, no schema
    beyond `device_info` being non-empty. Bounded well under tt-smi's own 120 s because what is being
    established is whether the answer comes back PROMPTLY; a board that needs two minutes to say
    hello is not one worth protecting from a reset.

    Any failure returns False, which resets exactly as before: this only ever adds a reason NOT to
    reset, never a reason to.
    """
    tt_smi = tt_smi_bin()
    try:
        proc = subprocess.run([tt_smi, "-s"], capture_output=True, text=True, timeout=timeout_s)
        return bool((json.loads(proc.stdout) or {}).get("device_info"))
    except Exception:  # noqa: BLE001
        return False


# How long the work probe below may sit with nothing being built before its silence is read as a hung
# device. A healthy chip opens, runs and closes in 2-5 s (measured, warm and cold cache alike; build
# time is not counted -- see _work_probe_once), so this is a wide margin, not an estimate.
# 0 switches the probe off (device_runs_work answers None, and every caller keeps its old behaviour).
WORK_PROBE_TIMEOUT_S = float(os.environ.get("PERF_MCP_WORK_PROBE_S", "60") or "0")
# How many failures in a row it takes to call the device unable to run work (see device_runs_work).
_WORK_PROBE_ATTEMPTS = int(os.environ.get("PERF_MCP_WORK_PROBE_ATTEMPTS", "3") or "1")
# The build that may precede the op is bounded by this multiple of the timeout, and how often the
# probe's process group is looked at for a running build.
_WORK_PROBE_CEILING_MULT = 5
_WORK_PROBE_POLL_S = 2.0
_WORK_PROBE_READY = "PERF_WORK_PROBE_READY"
_WORK_PROBE_OK = "PERF_WORK_PROBE_OK"
# Every chip this process may see -- the run's own scope, inherited through TT_VISIBLE_DEVICES and its
# descriptor -- is opened in turn and asked to add a tile to itself. ttnn's own TILE_SIZE, no shape of
# ours. READY is printed once ttnn imported, so "could not run the probe" never reads as "device hung".
_WORK_PROBE_CODE = """
import torch, ttnn
print(%(ready)r, flush=True)
x = torch.ones(ttnn.TILE_SIZE, ttnn.TILE_SIZE, dtype=torch.bfloat16)
for i in ttnn.get_device_ids():
    d = ttnn.open_device(device_id=i)
    try:
        t = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=d)
        assert torch.equal(ttnn.to_torch(ttnn.add(t, t)).to(x.dtype), x + x), "chip %%s added wrong" %% i
    finally:
        ttnn.close_device(d)
print(%(ok)r, flush=True)
""" % {
    "ready": _WORK_PROBE_READY,
    "ok": _WORK_PROBE_OK,
}


def device_runs_work(timeout_s: float = None, attempts: int = None):
    """Can the device RUN anything? True, False, or None when the question could not be put.

    THE OTHER LIVENESS SIGNALS READ THE ARC. device_is_responsive asks tt-smi and board_telemetry reads
    the die temperature; both come from the board-management firmware, which keeps answering while the
    Tensix cores are hung. Measured 2026-10-13/14 on a QB2 (MiniCPM5-2B on chip 3): after the first
    hang every device run on that chip hung -- the profiler, and the trace run without it -- for
    fifteen hours across four rounds, while each recovery printed "no reset issued" because tt-smi
    answered and every chip reported a die temperature. A manual `tt-smi -r` of that board cleared it.

    So this asks the question a run actually needs answered: open each visible chip, add a tile to
    itself, check the sum, close. Each attempt runs in its own session and is bounded, so a hung chip
    costs the timeout per attempt and the probe's process group is killed, never left holding the device.

    True:  every visible chip ran the op and returned the right answer.
    False: ttnn imported, then a chip failed, answered wrong, or did not finish in time -- a device that
           cannot run work, whatever its ARC says.
    None:  the probe is switched off, or ttnn itself could not be imported -- no evidence either way,
           so a caller must decide exactly as it did before this probe existed.

    ONE FAILURE IS NOT A VERDICT. Measured 2026-10-14 on an idle, healthy p300c chip with `tt-smi -s`
    running in a loop beside it (the dashboard and the run's own telemetry poll it): one probe in three
    hung until it was killed, and the probes either side of it passed in 2.5 s. A probe that resets on
    one failure would reset healthy boards on a busy host. A hung chip fails EVERY attempt; contention
    does not. So False needs `attempts` failures in a row, and any pass is a pass.

    Never call it while this process holds the device: it opens the device itself.
    """
    timeout_s = WORK_PROBE_TIMEOUT_S if timeout_s is None else float(timeout_s)
    if timeout_s <= 0:
        return None
    attempts = max(1, int(_WORK_PROBE_ATTEMPTS if attempts is None else attempts))
    answers = []
    for n in range(attempts):
        if n:
            time.sleep(_WORK_PROBE_POLL_S)
        answers.append(_work_probe_once(timeout_s))
        if answers[-1] is True:
            return True
    return False if all(a is False for a in answers) else None


def _work_probe_once(timeout_s: float):
    """One bounded run of the work probe: True, False or None, as device_runs_work describes."""
    try:
        proc = subprocess.Popen(
            [sys.executable, "-c", _WORK_PROBE_CODE],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
    except Exception:  # noqa: BLE001 -- no interpreter to run it with: no evidence
        return None
    # THE CLOCK RUNS ONLY WHILE NOTHING IS BEING BUILT. A cold JIT cache compiles the firmware and the
    # op's kernels first, in compiler subprocesses of the probe. Measured 2026-10-14 on an idle,
    # healthy p300c chip with the host loaded: the cold probe was still compiling at 180 s, while the
    # same probe warm finished in under a second (21/21 cache hits). Counting that build against the
    # timeout would call a healthy chip hung and reset it -- the 2026-08-17 failure. A device wait
    # spawns no process, so "no member of the probe's group but the probe itself" is the hang clock,
    # and the build is bounded separately by the ceiling.
    started = quiet_since = time.monotonic()
    ceiling = timeout_s * _WORK_PROBE_CEILING_MULT
    building = False
    while True:
        try:
            out, _ = proc.communicate(timeout=_WORK_PROBE_POLL_S)
            break
        except subprocess.TimeoutExpired:
            pass
        now = time.monotonic()
        building = any(p != proc.pid for p in _pgroup_members(proc.pid))
        if building:
            quiet_since = now
        if now - quiet_since >= timeout_s or now - started >= ceiling:
            _reap_process_group(proc.pid)
            try:
                out, _ = proc.communicate(timeout=30)
            except Exception:  # noqa: BLE001
                out = ""
            # Silent before ttnn even imported is a slow host, and a build still running at the
            # ceiling is a slow build: neither is an answer from the device.
            if _WORK_PROBE_READY not in (out or "") or building:
                return None
            return False
    out = out or ""
    if _WORK_PROBE_READY not in out:
        return None
    return proc.returncode == 0 and _WORK_PROBE_OK in out


# WHERE tt-smi IS, ASKED ONCE. Nine sites resolved this independently -- eight spelled
# `tt_smi_bin()` and the ninth, tt_smi_probe,
# ran the bare name and trusted PATH. That one fails from any launch that does not inherit an
# interactive shell: the venv reaches PATH from a .bashrc line that sits AFTER the
# `case $- in *i*) ;; *) return;;` guard, so a service, a cron entry or a CI job gets
# FileNotFoundError at Step 1/10. Verified with `env -i bash -lc 'command -v tt-smi'` -- not found,
# with or without -l.
#
# The literal home path is also the kind of thing that cannot stay in source: it names one machine's
# user. PERF_MCP_TT_SMI states it for any host that puts the binary elsewhere, PATH answers on a host
# that has it, and the historical location is the last resort so nothing that works today stops.
_TT_SMI_FALLBACK = "~/.tenstorrent-venv/bin/tt-smi"


# How deep under $HOME a tt-smi install is looked for (<dir>/bin/tt-smi up to this many dirs down):
# covers pipx/venv layouts like ~/<venv>/bin and ~/<tools>/<venv>/bin without walking whole trees.
_TT_SMI_DISCOVER_DEPTH = 3


@functools.lru_cache(maxsize=1)
def _discovered_tt_smi() -> str:
    """An executable ``.../bin/tt-smi`` under $HOME, or "". Asked only when PERF_MCP_TT_SMI, PATH and
    the historical location all miss -- a box whose tt-smi lives in some other venv was otherwise
    handed a path that does not exist, and every reset/temperature read failed."""
    home = Path.home()
    for depth in range(1, _TT_SMI_DISCOVER_DEPTH + 1):
        pattern = "/".join(["*"] * depth) + "/bin/tt-smi"
        try:
            hits = sorted(p for p in home.glob(pattern) if p.is_file() and os.access(p, os.X_OK))
        except OSError:
            hits = []
        if hits:
            return str(hits[0])
    return ""


def tt_smi_bin() -> str:
    """The tt-smi to run. Never a bare name: PATH is not guaranteed to a non-interactive launch."""
    fallback = Path(_TT_SMI_FALLBACK).expanduser()
    return (
        (os.environ.get("PERF_MCP_TT_SMI") or "").strip()
        or shutil.which("tt-smi")
        or (str(fallback) if fallback.exists() else "")
        or _discovered_tt_smi()
        or str(fallback)
    )


def tt_smi_probe() -> str:
    """Run `tt-smi -s`, normalize to the snapshot shape parse_env_snapshot expects.

    The real snapshot has no `arch` key — it carries board_info.board_type
    (e.g. "n300 L"); we adapt that to the arch token here.
    """
    proc = subprocess.run([tt_smi_bin(), "-s"], check=True, capture_output=True, text=True, timeout=120)
    data = json.loads(proc.stdout)
    devices = data.get("device_info") or []
    if not devices:
        raise EnvironmentError_("tt-smi -s reported no devices")
    board = (devices[0].get("board_info") or {}).get("board_type", "")
    arch = board_to_arch(board)
    if arch is None:
        raise EnvironmentError_(f"unrecognized board_type from tt-smi: {board!r}")
    return json.dumps({"card": board, "arch": arch, "device_count": len(devices)})


# ---------------------------------------------------------------------------
# 7.3 model-files sub-agent runner — SDK query(), read-only tools
# ---------------------------------------------------------------------------


def _extract_json_object(text: str) -> str:
    """Return the last balanced top-level {...} block in `text` (the agent may
    precede its JSON with prose despite instructions — never trust formatting)."""
    end = text.rfind("}")
    while end != -1:
        depth = 0
        for start in range(end, -1, -1):
            if text[start] == "}":
                depth += 1
            elif text[start] == "{":
                depth -= 1
                if depth == 0:
                    candidate = text[start : end + 1]
                    try:
                        json.loads(candidate)
                        return candidate
                    except json.JSONDecodeError:
                        break
        end = text.rfind("}", 0, end)
    return text  # let model_files raise its own ModelFilesError


def _usage_summary(result_msg) -> dict:
    """Flatten a ResultMessage into {tokens_in, tokens_out, cost_usd, latency_s}."""
    u = getattr(result_msg, "usage", None) or {}
    # input_tokens counts only the UNCACHED slice; the bulk of the prompt is
    # in the cache fields. tokens_in = total tokens the model actually saw.
    tokens_in = (
        (u.get("input_tokens") or 0)
        + (u.get("cache_creation_input_tokens") or 0)
        + (u.get("cache_read_input_tokens") or 0)
    )
    return {
        "tokens_in": tokens_in or None,
        "tokens_cached": u.get("cache_read_input_tokens"),
        "tokens_out": u.get("output_tokens"),
        "cost_usd": getattr(result_msg, "total_cost_usd", None),
        "latency_s": round(getattr(result_msg, "duration_ms", 0) / 1000.0, 2),
    }


def cli_model_files_runner(max_turns: int = 24) -> Callable[[str], str]:
    """CC-native discovery runner: drives the `claude` CLI (login auth, no SDK, no model tier) to map
    the model tree and return the pathmap JSON. The cc engine uses this so its discovery is claude-code
    like the rest of cc; the FSM engine keeps sdk_model_files_runner. Same prompt/tools as the SDK one."""
    _sys = (
        "You map model source trees for performance tooling. Use ONLY the read-only tools provided "
        "(Read, Glob, Grep). Your FINAL message must be exactly one JSON object — no prose, no code fences."
    )

    def runner(prompt: str) -> str:
        env = dict(os.environ)
        for _k in ("ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN"):
            env.pop(_k, None)
        try:
            from .agent_bin import resolve_claude_bin

            r = subprocess.run(
                [
                    resolve_claude_bin(),
                    "-p",
                    prompt,
                    "--output-format",
                    "text",
                    "--system-prompt",
                    _sys,
                    "--allowedTools",
                    "Read,Glob,Grep",
                    "--max-turns",
                    str(max_turns),
                    "--permission-mode",
                    "bypassPermissions",
                ],
                capture_output=True,
                text=True,
                timeout=1200,
                env=env,
            )
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"cc discovery (claude CLI) failed to run: {exc}") from exc
        if r.returncode != 0:
            raise RuntimeError(f"cc discovery (claude CLI) exit {r.returncode}: {(r.stderr or '')[-200:]}")
        return _extract_json_object(r.stdout or "")

    runner.last_usage = None
    runner.model = "claude-cli"
    return runner


# ---------------------------------------------------------------------------
# 7.4 tracy stage-1 RUN + preflight — per the FINAL stage-1 contract
# ---------------------------------------------------------------------------


class TracyRunError(Exception):
    """Stage-1 crash: nonzero exit, timeout, or no usable CSV produced."""


class PerfRunFailed(TracyRunError):
    """The profiled perf test CRASHED at runtime (a ttnn op TT_FATAL/RuntimeError
    during the forward) — NOT a flaky/partial measurement. `python -m tracy -m pytest`
    exits 0 even when the inner test fails, so the partial CSV would otherwise be
    mistaken for an `op_count_mismatch` measurement. Carries `.error` (the device-op
    error) so REMEASURE can route it to REPAIR_CODE and the agent fixes its own edit."""

    def __init__(self, error: str, log_path=None):
        super().__init__(f"perf test crashed at runtime: {error}")
        self.error = error
        self.log_path = log_path


class ThrottledRunError(TracyRunError):
    """The run completed, but the device throttled its clock while it was being measured.

    NOT a crash and NOT a usable measurement. The driver clamps AICLK from 1350 MHz to 800 when the
    board is too hot, so the numbers are real timings of a slower machine. Comparing one against a
    baseline taken at full clock is comparing two different pieces of hardware: a good edit measured
    hot looks ~40% slower and gets reverted, and a hot BASELINE makes the next candidate look like a
    win worth committing. Both directions corrupt the ledger silently, which is worse than failing.

    Raised only after re-measuring has been tried and the board still cannot hold its clock.
    """


class TracyHangError(TracyRunError):
    """Watchdog killed a run that made no forward progress (stalled/deadlocked,
    e.g. an intermittent multi-chip CCL deadlock) — distinct from an edit-induced
    crash. Retriable: reset the device and re-profile."""


class DiskFullError(TracyRunError):
    """Watchdog killed a run because the disk its profile writes to fell below the free-space floor
    (disk_floor_breached). NOT retriable as a hang: the space is still gone, so a retry would only
    fill it again. Raised so the run fails with the reason instead of every process on the box
    failing with ENOSPC."""


_ERR_RE = re.compile(
    r"^[A-Za-z_][\w.]*(Error|Exception|Interrupt|Fault):"  # `ExceptionType: message` (not a `raise X(` line)
    r"|Segmentation fault|Aborted|core dumped|TT_FATAL|terminate called|Fatal Python error",
)


def _salient_tail(text: str, n: int = 4) -> str:
    """The human-meaningful last lines of a failed run's log — the actual error/signal, not the Python
    frame stack. Prefers lines that look like an error or a fatal signal (so a terminal shows e.g.
    'Segmentation fault' + 'AssertionError: cpp_device_perf_report.csv not found' instead of 15 lines of
    traceback), de-duped, most recent last. Falls back to non-frame lines if nothing matches. The full
    log path is always printed alongside for the details."""
    hits, seen = [], set()
    for ln in text.splitlines():
        s = ln.strip()
        if s and _ERR_RE.search(s) and s not in seen:
            seen.add(s)
            hits.append(s)
    if hits:
        return "\n".join(hits[-n:])
    keep = [
        ln.strip()
        for ln in text.splitlines()
        if ln.strip() and not ln.lstrip().startswith('File "') and set(ln.strip()) != {"^"}
    ]
    return "\n".join(keep[-n:])


# A device-op runtime crash (the edit broke the model), distinct from a benign
# perf-threshold AssertionError (the model ran fully — valid measurement). TT_FATAL is
# the unambiguous device-op abort; a ttnn-op RuntimeError (decorators.py) is the wrapper.
# Device-op / runtime crash signatures, distinct from a benign perf-threshold AssertionError
# (the model ran fully -> valid measurement). Broadened beyond TT_FATAL to cover C++ aborts,
# segfaults, and TT_ASSERT that surface in the log even though `python -m tracy` exits 0.
_CRASH_RE = re.compile(
    r"(TT_FATAL[^\n]*|TT_THROW[^\n]*|TT_ASSERT[^\n]*|E\s+RuntimeError:[^\n]*"
    r"|Segmentation fault[^\n]*|terminate called[^\n]*|libc\+\+abi[^\n]*|Aborted[^\n]*|core dumped[^\n]*"
    # tt-lang (ttl) kernel authoring: a custom kernel that fails to COMPILE/LOWER must route to
    # REPAIR_CODE (fix the kernel) instead of being misread as a partial/benign capture. Covers ttl
    # Python exceptions, MLIR diagnostics, and compile/lower/build failures. (Refine the exact
    # signatures against a real tt-lang compile error once the kernel lever runs on device.)
    r"|ttl\.[A-Za-z_]*(?:Error|Exception)[^\n]*|tt-lang[^\n]*?[Ee]rror[^\n]*"
    r"|Compil(?:e|ation)Error[^\n]*|LoweringError[^\n]*|failed to (?:compile|lower|build)[^\n]*"
    r"|loc\([^\n]*\):\s*error:[^\n]*|ttmlir[^\n]*?error[^\n]*)"
)
_DEVICE_CRASH_RE = re.compile(r"Segmentation fault|core dumped|Aborted|terminate called|libc\+\+abi")
_MID_RUN_DUMP_ENV = "PERF_MCP_PROFILER_MID_RUN_DUMP"
_PUSH_DEVICE_TO_TRACY_ENV = "PERF_MCP_PROFILER_PUSH_DEVICE_TO_TRACY"
_FLAG_OFF_WORDS = ("0", "false", "no", "off")
# pytest end-of-run summary: BOTH "failed" and "error" (collection/fixture errors print as
# "N errors", never "failed") mark a non-passing run.
_TEST_FAILED_RE = re.compile(r"=+\s*(\d+)\s+(?:failed|error)", re.IGNORECASE)


def detect_perf_crash(log_text: str) -> str | None:
    """If the profiled run crashed in a device op, return the error excerpt; else None.
    Requires BOTH a pytest failure/error AND a crash signature, so a model that ran fully but
    failed only a perf-threshold assert is NOT treated as a crash. `tracy -m pytest` exits 0
    even on inner failure, so a non-zero exit can't be relied on -- the log is the evidence."""
    if not log_text:
        return None
    fm = _TEST_FAILED_RE.search(log_text)
    failed = bool(fm and int(fm.group(1)) > 0) or ("FAILED " in log_text and _CRASH_RE.search(log_text) is not None)
    if not failed:
        return None
    cm = _CRASH_RE.search(log_text)
    return cm.group(1).strip() if cm else None


_MARKER_DROP_RE = re.compile(
    r"markers were dropped"
    r"|marker was dropped"
    r"|PERF_AUTOMATION_ORPHAN_SKIP"
    r"|report will be partial"
    r"|DRAM[- ]buffer overflow"
    r"|marker imbalance"
    r"|dropped due to DRAM",
    re.IGNORECASE,
)

# TRACY GIVING UP IS NOT THE DEVICE DROPPING MARKERS, and the two must not share a verdict.
# "Instrumentation failure: Too many source locations. You cannot have more than 32K static or
# dynamic source locations" means tracy stopped instrumenting mid-run, saved what it had, and
# recorded nothing after -- so the capture is missing rows and every signpost past that point is
# absent. The op timings that DID come through are still real, which is why this is deliberately
# NOT folded into _MARKER_DROP_RE: that verdict fails profile_model outright and rejects every
# candidate, and a model whose forward always exhausts the budget would never profile again.
# What it does invalidate is anything derived from the WHOLE capture -- the per-stage split above
# all, whose signposts are exactly what goes missing.
_CAPTURE_TRUNCATED_RE = re.compile(
    r"Instrumentation failure|too many source locations",
    re.IGNORECASE,
)


def detect_capture_truncated(log_text: str) -> str | None:
    """Tracy stopped instrumenting before the run ended, or None. Best-effort, never raises."""
    if not log_text:
        return None
    m = _CAPTURE_TRUNCATED_RE.search(log_text)
    return m.group(0) if m else None


_MAX_PROFILER_SUPPORT_COUNT = 2_000_000
_MAX_HEAL_ATTEMPTS = 4
_HEAL_GROWTH = 8


def detect_marker_drop(log_text: str) -> str | None:
    if not log_text:
        return None
    m = _MARKER_DROP_RE.search(log_text)
    return m.group(0) if m else None


# PYTEST'S OWN TIMEOUT IS OFF IN EVERY TOOL-LAUNCHED RUN. The repo's pytest.ini gives every test
# 300 s, and a @pytest.mark.timeout on a test beats any command-line value -- so "-o timeout=0" did
# not stop Qwen-Image-Edit's own @pytest.mark.timeout(2 * 3600) from killing a healthy WH Galaxy
# profile at 7,204 s (2026-09-28), and a bring-up agent that saw its test die at 300 s wrote that
# marker in to survive emit-e2e's gate. Disabling the plugin ends both. pytest.ini registers the
# `timeout` mark, so a test carrying one still collects. Hangs stay bounded by _execute's watch.
PYTEST_NO_TIMEOUT = ("-p", "no:timeout")


def pytest_argv(*rest) -> list:
    """The argv every site that clears pytest.ini's addopts starts from -- with the repo's import mode kept.

    The repo's addopts carry `--import-mode=importlib` together with `-vvs ...`; the tool clears addopts
    wherever it needs flat --collect-only output or its own plugins, and that silently dropped the import
    mode too. pytest then named the test module from the __init__.py chain above it, so an emitted demo
    with tests/__init__.py and no demo-root __init__.py became `tests.e2e.<file>` -- shadowed by tt-metal's
    own top-level `tests` package: `ModuleNotFoundError: No module named 'tests.e2e'`, 0 collected in 0.08 s,
    "perf test selects no cases" at optimize's final check (Kolibri-1, 2026-10-08), while every other
    pytest call in the run kept the repo's options and ran the same file. ONE owner for the prefix, so the
    four sites that clear addopts (collect_cases, preflight_collect, the pcc runner, the pcc gate) cannot
    disagree on what they dropped. A list, fresh per call: callers append to it."""
    return [sys.executable, "-m", "pytest", "-o", "addopts=", "--import-mode=importlib", *rest]


# The generated perf test drains the device profiler every <this many> wrapped ttnn calls; the
# profiling env carries it (measure._capacity_scaled_osl sets it), so a retry can change it.
PERF_FLUSH_EVERY_ENV = "TT_PERF_FLUSH_EVERY"
_SUPPORT_COUNT_ENV = "TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT"
_DEFAULT_SUPPORT_COUNT = 1000  # tt-metal's DEFAULT_PROFILER_PROGRAM_SUPPORT_COUNT

# One line per (chip, core, RISC) whose buffer was full when the host read it:
# "... markers were dropped! device 20, worker core 18, 18, Risc BRISC,  bufferEndIndex = 12000 ..."
_DROP_SITE_RE = re.compile(r"markers were dropped!\s*device (\d+),\s*(\w+ core \d+,\s*\d+),\s*Risc (\w+)")


def marker_drop_evidence(log_text: str) -> dict | None:
    """What the drop warnings say about WHY markers were lost, or None when none were.

    A site (chip, core, RISC) reported ONCE overflowed during one stretch between two reads: every
    site of a WH Galaxy run (32 chips x 72 cores x 5 RISCs = 11,520 lines, 2026-09-28) dropped in the
    single read that followed a trace capture, where the drain cannot run at all -- reading more
    often cannot help, only a bigger buffer can. A site reported on SEVERAL reads overflows at the
    current drain cadence, which reading more often does fix."""
    reason = detect_marker_drop(log_text)
    if not reason:
        return None
    sites: dict[tuple, int] = {}
    for m in _DROP_SITE_RE.finditer(log_text):
        sites[m.groups()] = sites.get(m.groups(), 0) + 1
    return {
        "reason": reason,
        "drops": sum(sites.values()) or 1,  # a drop seen only as an imbalance still counts
        "sites": len(sites),
        "repeated": any(n > 1 for n in sites.values()),
    }


def choose_marker_drop_remedy(evidence: dict, support_count: int, flush_every: str | None) -> dict | None:
    """The env change the next attempt runs with, chosen from the drop evidence, or None when no
    knob is left. Repeated drops shorten the drain interval, a single overflow grows the buffer --
    each by _HEAL_GROWTH, so a buffer-sized interval (profiler_drain.capacity_cadence) reaches a
    per-few-ops one within the heal budget for a model whose ops dispatch many programs each."""
    try:
        flush = int(flush_every) if flush_every else 0
    except (TypeError, ValueError):
        flush = 0
    can_drain_more = flush > 1
    can_grow = support_count < _MAX_PROFILER_SUPPORT_COUNT
    if evidence.get("repeated") and can_drain_more:
        return {PERF_FLUSH_EVERY_ENV: str(max(1, flush // _HEAL_GROWTH))}
    if can_grow:
        grown = min(max(support_count, _DEFAULT_SUPPORT_COUNT) * _HEAL_GROWTH, _MAX_PROFILER_SUPPORT_COUNT)
        return {_SUPPORT_COUNT_ENV: str(grown)}
    if can_drain_more:
        return {PERF_FLUSH_EVERY_ENV: str(max(1, flush // _HEAL_GROWTH))}
    return None


class PreflightError(Exception):
    """The discovered perf test selects zero tests (the S512 trap)."""


# THE ENVIRONMENT A TRACY PROFILING RUN EXECUTES UNDER, named once.
#
# Two consumers need to agree on it and used to hold their own copies of the literals: this module,
# which sets them on the subprocess, and stage_marks, which has to work out WHICH branch of the
# generated test runs under them before it can put the stage marks in a reachable place. It guessed
# instead -- "the last bare call is the profiled branch" -- and on a regenerated test that call sat
# inside `if _PERF_TRACE:`, which is false here, so both the bracket and the per-stage pass landed in
# code the profiler never executes and the capture came back with zero signposts.
PROFILING_ENV = {
    "TT_METAL_DEVICE_PROFILER": "1",
    # EAGER-ONLY under tracy: a trace replay runs as one fused program and emits no per-op device
    # data, so profiling it floods the buffer with nothing useful.
    "TT_PERF_TRACE": "0",
}


def build_tracy_command(
    perf_test: str,
    case: str | None,
    out_dir: str | Path,
    plugins=(),
    mid_run_dump: bool = False,
    push_device_to_tracy: bool = True,
) -> list[str]:
    """The raw profile_this command (C++ post-processing default) + -o.

    TT_METAL_DEVICE_PROFILER=1 python -m tracy -v -r -p -o <out> -m pytest ... -sv
    Run directly (never via profile_this.py: it swallows the exit code). `plugins` are pytest
    plugin modules loaded into the profiled run (`-p <module>`). `mid_run_dump` is tracy's own
    --dump-device-data-mid-run: each profiler read is written out and released instead of held in
    host memory until exit. `push_device_to_tracy=False` is its --disable-device-data-push-to-tracy:
    device markers still go to the device log the ops report is built from, but not into the tracy
    stream, whose capture tool only needs the host side.

    A dumped run also turns off the raw per-marker device log (--disable-device-data-dump-to-files).
    The dump exists for runs too big to hold, and the raw log is that same size again on DISK: it is
    one row per marker of every core of every chip, while the ops report is built from the C++
    post-processor's per-program report, which this command always leaves on (it never passes
    --no-runtime-analysis). GLM-5.3-Flash on a 32-chip BH Galaxy, 2026-12-07: the dumped retry of an
    OOM-killed profile wrote a 316 GB profile_log_device.csv next to a 481 MB cpp_device_perf_report.csv,
    filled the root disk inside prefill, and every profile after it stopped at the disk floor.
    """
    cmd = [
        sys.executable,
        "-m",
        "tracy",
        "-v",
        "-r",
        "-p",
        *(["--dump-device-data-mid-run", "--disable-device-data-dump-to-files"] if mid_run_dump else []),
        *([] if push_device_to_tracy else ["--disable-device-data-push-to-tracy"]),
        "-o",
        str(out_dir),
        "-m",
        "pytest",
        *PYTEST_NO_TIMEOUT,
    ]
    for plugin in plugins:
        cmd += ["-p", plugin]
    cmd += [perf_test]
    if case:
        cmd += ["-k", case]
    cmd += ["-sv"]
    return cmd


def _proc_stat_fields():
    """(pid, fields) for every live process, with the comm field already stepped over.

    THE SAME EIGHT LINES, FOUR TIMES. Walking /proc, opening <pid>/stat, skipping past the comm --
    which is parenthesised and may itself contain spaces or a ')', so the split must start after the
    LAST one -- and splitting the rest, was written out in _pgroup_cpu_jiffies, _descendant_pids,
    the pids-in-group helper below, and again verbatim as run.py's _pg_cpu_jiffies. Only the fields
    each wanted differed: 11 and 12 for jiffies, 1 for the parent, 2 for the process group.

    A generator, so a caller reads the fields it needs and nothing accumulates a list of every
    process on the machine.
    """
    import os as _os

    try:
        entries = _os.listdir("/proc")
    except OSError:
        return
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            with open("/proc/%s/stat" % entry) as fh:
                data = fh.read()
        except (FileNotFoundError, ProcessLookupError, PermissionError, OSError):
            continue
        rp = data.rfind(")")
        if rp == -1:
            continue
        yield int(entry), data[rp + 2 :].split()


_STACK_EVERY_S = 30.0
# Headroom over the longest quiet stretch a run has already come back from. Dimensionless, so it
# assumes nothing about the model, the stage or the box -- and the same multiple run._run_device_proc
# arrived at independently, which is why it is now shared rather than spelled twice.
_GAP_MULT = 3

# How far past its budget a still-moving step may run before the attempt is failed. A multiple, so
# it scales with what the caller already said the work is worth.
_HARD_CEILING_MULT = 4

# WHICH WATCHDOG FIRED IS A FACT THE CALLER NEEDS, NOT PROSE.
#
# _execute kills for two reasons that mean opposite things: a STALL (no progress — a hang, a livelock,
# a deadlocked device) and the CEILING behind it (still making progress, just slower than the budget
# allows). Both raise TracyHangError, so a caller that only sees the type cannot tell a dead board
# from a model that needs more time. perf_test_gen's verdict reported BOTH as
# "device hung capturing the module's forward": Qwen-Image-Edit overran a 3600s ceiling three times
# (3645s, <=3681s, and a third at the same mark) while writing device output every 150s, and each
# attempt was reported as a hang — so three attempts' worth of evidence said nothing, and the perf
# test was regenerated three times to fix a test that was never wrong.
#
# These prefixes are what _kill_and_raise writes AND what kill_kind reads back, so the wording cannot
# drift from the classification the way a second copy of the phrase would.
KILL_STALL = "made no forward progress"
KILL_CEILING = "exceeded its budget"
KILL_KINDS = (KILL_STALL, KILL_CEILING)


def kill_kind(text) -> str:
    """Which watchdog killed the run: KILL_STALL, KILL_CEILING, or "" when the text says neither.

    Single owner of the question. Callers branch on the answer rather than matching prose, so a
    reworded reason changes one constant instead of silently un-matching every reader."""
    s = str(text or "")
    for kind in KILL_KINDS:
        if kind in s:
            return kind
    return ""


# HOW LONG A STEP MAY TAKE, WHEN NOBODY CAN KNOW IN ADVANCE.
#
# Every budget in this tree started as a number someone typed for the step they had in front of them,
# and each one later killed a bigger step that was working: 2400 -> 600 s for the stall window, then
# a 900 s capture budget whose 4x ceiling ended a trace capture twice while it was visibly
# progressing. A typed number is a guess about work nobody has measured yet, so it is only ever the
# FLOOR here -- never the answer while a measurement exists.
#
# Order: an operator's explicit value wins outright and unscaled; else headroom over the longest run
# actually OBSERVED for this kind of work; else the caller's floor, so a wrapper can never be tighter
# than what it wraps. The POLICY lives here, with the ceiling that enforces it. WHERE the observation
# is kept stays with the caller -- one domain holds it in memory for the life of a process, another
# must persist it because its gate is a fresh process every round -- and that is a storage question,
# not a sizing one.
_BUDGET_GROWTH = 4  # headroom over measured cost, the same multiple the ceiling uses


def sized_budget(observed_s, floor_s, mult=None, ceiling_s=0) -> int:
    """Headroom over MEASURED cost, never below `floor_s`, optionally capped at `ceiling_s`.

    The arithmetic only. Reading an operator's override stays with each caller because the callers
    genuinely differ -- one clamps a pinned value to at least a second, another passes it through as
    given, and flattening that here would change what a pinned 0 means in the domain that allows it.
    What must not differ, and did, is how a measurement becomes a budget."""
    try:
        observed = float(observed_s or 0.0)
    except (TypeError, ValueError):
        observed = 0.0
    try:
        floor = int(floor_s or 0)
    except (TypeError, ValueError):
        floor = 0
    m = float(_BUDGET_GROWTH if mult is None else mult)
    out = max(floor, int(m * observed))
    try:
        ceil = int(ceiling_s or 0)
    except (TypeError, ValueError):
        ceil = 0
    return min(max(ceil, floor), out) if ceil else out


def _pgroup_io_counters(pgid) -> tuple:
    """(syscalls, io_bytes) summed over the process group. (0, 0) when /proc cannot be read.

    CPU IS NOT EVIDENCE OF PROGRESS, and this is what is. A process doing real work with a device
    crosses into the kernel constantly -- ioctl to the driver, reads, writes -- so its syscall and
    byte counters move. A process spinning in userspace moves neither.

    Measured on run 12's hang, 2026-08-20: pinned at a full core for ten hours inside one
    ttnn.from_torch call, with syscr and syscw unchanged across a twenty-second window and
    read_bytes/write_bytes flat. Its stall clock never fired because CPU movement reset it on every
    poll.

    THE RUN IS THE GROUP AND EVERYTHING ITS LEADER STARTED. Every caller starts its run with
    start_new_session=True and passes that group, so pgid is also the leader's pid -- and a
    descendant that moved itself into a session of its own is still the run's work. tracy does
    exactly that (tools/tracy/__main__.py: the workload is Popen'd with preexec_fn=os.setsid), so a
    group-only sum saw the launcher and the capture tool, both idle during a device-profiler
    read-back, and never the test doing the reading. Measured 2026-09-27 on a WH Galaxy: over 30 s
    of a read-back the watched group moved 0 syscalls while the profiled test moved 13,240 and read
    90 MB; the stall check then killed it as "no forward progress" three times running. The kill
    (_kill_tree) already walks this same tree; the progress count now sees what the kill reaches.
    A leader that has exited has no descendants left to find, so that case counts the group alone.
    """
    calls = 0
    total = 0
    for c, b in _tree_io_counters(pgid).values():
        calls += c
        total += b
    return calls, total


def _tree_io_counters(pgid) -> dict:
    """{pid: (syscalls, io_bytes)} for every member of the run -- its group and everything its leader
    started (see _pgroup_io_counters, which sums this). {} when /proc cannot be read.

    Per process, because the stall check needs to know WHICH processes are moving the counters: a
    hung test's background threads keep ticking its syscall count while its main thread sits in one
    call for hours, and only that process's stack can say so."""
    members = {pid for pid, fields in _proc_stat_fields() if len(fields) > 2 and fields[2] == str(pgid)}
    try:
        members.update(_descendant_pids(int(pgid)))
    except (TypeError, ValueError):
        pass
    out = {}
    for pid in members:
        calls = 0
        total = 0
        try:
            with open("/proc/%d/io" % pid) as fh:
                for line in fh:
                    k, _, v = line.partition(":")
                    if k in ("syscr", "syscw"):
                        calls += int(v)
                    elif k in ("read_bytes", "write_bytes"):
                        total += int(v)
        except (FileNotFoundError, ProcessLookupError, PermissionError, OSError, ValueError):
            continue
        out[pid] = (calls, total)
    return out


def _py_spy_exe() -> str:
    """py-spy beside the running interpreter or on PATH (pkgtools.venv_tool), installed into this
    interpreter's env when it is missing; "" when it still cannot be had.

    A supervisor started as `python_env/bin/python -m ...` without activating the venv has the venv's
    bin off PATH, so a py-spy pip-installed into that venv was invisible and every stack read came
    back empty -- the stack check silently never ran.

    INSTALLED, NOT MERELY USED IF PRESENT. Progress deliberately excludes CPU, so the stack is the
    only signal that tells pure in-process work -- no log line, no syscall, no byte -- from a livelock.
    No requirements file carries py-spy, so on a box without it that work was killed as a hang:
    GLM-5.3-Flash on a 32-chip BH Galaxy, 2026-12-11, three profiles in a row each captured in ~16
    min and were then killed ~11 min into tracy's own ops-report build, which emits nothing at the
    tool's WARNING log level. So it is installed once per process (pkgtools.ensure_venv_tool), and a
    box where that cannot work is told so once instead of silently losing the check."""
    from .pkgtools import NO_SYSTEM_INSTALL_ENV, ensure_venv_tool

    exe = ensure_venv_tool("py-spy")
    if not exe and not _PY_SPY_MISSING_TOLD[0]:
        _PY_SPY_MISSING_TOLD[0] = True
        print(
            "  [probes] WARNING: py-spy is not installed and could not be installed (or "
            f"{NO_SYSTEM_INSTALL_ENV}=1), so the stall check cannot read stacks: a step that works "
            "silently in-process for longer than the stall window will be killed as a hang",
            file=sys.stderr,
            flush=True,
        )
    return exe or ""


_PY_SPY_MISSING_TOLD = [False]


# How py-spy may read another process here, learned at the first refused read and kept: "plain",
# "elevated" (through _ELEVATE) or "refused" (neither works).
_PY_SPY_MODE = ["plain"]


def _py_spy_dump(exe, pid):
    """`py-spy dump` of pid, or None when it cannot run.

    PTRACE IS NOT A GIVEN. Under Yama ptrace_scope=1 -- the default on Ubuntu -- only an ANCESTOR may
    read a process, and py-spy is the supervisor's child, a sibling of the test, so every read came back
    "Permission Denied" and the stack check never ran at all. Measured on a 2B LLM, 2026-10-20: a
    profile hung in `to_torch` for 90 minutes, then 3 hours, with its stack never read once, while the
    test's background threads ticked the syscall counter and kept the stall clock from starting.
    Reproduced with a profiled pytest frozen after `import ttnn`: the stall check never fired and only
    the 4x ceiling stopped it. So a refused read is retried once elevated, with the non-interactive
    sudo this tool already uses for its other privileged steps (pkgtools._ELEVATE), and the answer is
    kept for the rest of the process. Where neither works the check stays off, as it always was there,
    but says so once instead of failing silently."""
    import subprocess as _sp

    from .pkgtools import _ELEVATE

    args = [exe, "dump", "--pid", str(int(pid)), "--locals", "--nonblocking"]

    def _run(prefix):
        try:
            return _sp.run(list(prefix) + args, capture_output=True, text=True, timeout=8)
        except Exception:  # noqa: BLE001 -- an unsampleable process contributes nothing, never an error
            return None

    def _refused(res):
        text = (getattr(res, "stdout", "") or "") + (getattr(res, "stderr", "") or "")
        return res is not None and "permission denied" in text.lower()

    mode = _PY_SPY_MODE[0]
    if mode == "refused":
        return None
    if mode == "elevated":
        return _run(_ELEVATE)
    r = _run(())
    if not _refused(r):
        return r
    r2 = _run(_ELEVATE)
    if r2 is not None and r2.returncode == 0:
        _PY_SPY_MODE[0] = "elevated"
        return r2
    if r2 is not None and not _refused(r2) and "sudo" not in (getattr(r2, "stderr", "") or "").lower():
        return None  # elevated, but this one process could not be read (it exited): decide on a later one
    _PY_SPY_MODE[0] = "refused"
    print(
        "  [probes] WARNING: py-spy may not read the run's processes (ptrace refused, and `sudo -n` "
        "did not help): the stall check cannot see a frozen stack and falls back to syscall counters, "
        "which a hung run's background threads keep moving. Allow it with "
        "`sudo sysctl kernel.yama.ptrace_scope=0` or passwordless sudo for py-spy.",
        file=sys.stderr,
        flush=True,
    )
    return None


def _stack_fingerprint(pid) -> str:
    """A digest of the process's Python stacks AND their local variables, or "" when it cannot be
    sampled.

    THE ONE SIGNAL A KERNEL-SIDE LIVELOCK CANNOT FAKE. A poll loop asking the driver "ready yet?"
    moves the syscall counter forever, so the counters above call it alive; its STACK does not move.
    Sampled with py-spy when it is installed -- optional by design, because the counters already
    cover the common case and a missing profiler must not make the tool refuse to run.

    LOCALS, because a healthy loop can sit on the same line every time it is sampled: a decode loop
    that spends most of each step waiting in one read lands there sample after sample, and frames
    alone would call it frozen. Its loop variable does not stay still; a hung call's locals do.
    --nonblocking, because pausing a profiled run to look at it would show up in what it measures.
    Digested whole rather than cut to a prefix: py-spy prints the innermost frame first, so a prefix
    keeps the frame that never changes and drops the outer loop that does.
    """
    import hashlib as _hashlib

    exe = _py_spy_exe()
    if not exe:
        return ""
    r = _py_spy_dump(exe, pid)
    if r is None or r.returncode != 0:
        return ""
    # The frames only -- not the thread header, which carries a state that flickers between samples.
    frames = "\n".join(ln.strip() for ln in (r.stdout or "").splitlines() if ln.startswith("    "))
    return _hashlib.sha1(frames.encode()).hexdigest() if frames else ""


def progress_signature(pgid, log_path=None, pid=None) -> tuple:
    """Everything that changes when a process tree is getting somewhere, and nothing that changes
    when it merely runs.

    Deliberately EXCLUDES CPU. The three states a supervised step can be in are told apart like so:

        working    log grows, or syscalls/bytes move, or the stack moves
        deadlock   nothing moves at all, CPU included
        livelock   CPU pinned; log, counters and stack all still

    Only the last was invisible before, and it is the one that cost ten hours.
    """
    try:
        size = int(Path(log_path).stat().st_size) if log_path else 0
    except OSError:
        size = -1
    calls, io_bytes = _pgroup_io_counters(pgid)
    return (size, calls, io_bytes, _stack_fingerprint(pid) if pid else "")


_STACK_MIN_QUIET_S = 60.0


class ProgressWatch:
    """Has this process made progress since the last poll? One owner for that question.

    THIS WAS COPY-PASTED INTO THREE SUPERVISED LOOPS on 2026-08-20 -- probes._execute,
    run._run_device_proc and perf_mcp._adaptive_run -- and immediately drifted: three spellings of
    the stack threshold (`_STACK_EVERY_S` in one, a literal 30.0 in the others) and two different
    quiet windows (`stall/2` in one, `max(60, stall/2)` in the others). Same rule, three copies,
    already diverging on the day it was written. So it lives here, once.

    Holds the last signature and the last time a stack was sampled; `moved()` folds a fresh sample
    in and answers. The stack is the expensive field -- it costs a subprocess -- so it is never
    sampled more often than _STACK_EVERY_S, and only when the caller offers a pid.

    WHEN THE COUNTERS MOVE, THE STACKS OF WHOEVER MOVED THEM DECIDE. The counters were trusted on
    their own, and the stack only consulted once they went quiet -- which a hung device run never
    does. Measured 2026-10-12 on a MiniCPM5-2B profile: the test sat in one `to_torch` for three
    hours, Python stack byte-identical across samples, while its background threads moved ~200
    syscalls every 20 s. Every poll called that progress, so the stall clock never started and only
    the 12 h ceiling stood behind it. Now counters that move only count while the processes moving
    them also move their stacks (frames and locals). A process whose stack cannot be read -- a
    compiler, the capture tool, a box without py-spy -- keeps the counters' word, exactly as before.
    """

    def __init__(self, pgid, log_path=None, stall_s=0.0):
        self._pgid = pgid
        self._log = log_path
        self._stall_s = float(stall_s or 0.0)
        self._sig = progress_signature(pgid, log_path)
        self._last_stack_at = 0.0
        self._max_gap = 0.0
        # pid -> (its io counters, its stack digest) as of the last busy-tree sample.
        self._busy = {}
        # True while every process moving the counters was last seen with an unchanged stack.
        self._frozen = False

    # A WINDOW MAY NEVER BE TIGHTER THAN A GAP THIS RUN HAS ALREADY SURVIVED.
    #
    # Every stall window in this tree is a number somebody typed, and the number is a guess about
    # work nobody has measured yet -- which is how a 2400s window became 600s and then killed a
    # perfectly healthy trace stage three times over. The run itself carries the answer: if it has
    # already gone quiet for 200s and come back with real progress, 200s is not evidence of a wedge.
    # `run._run_device_proc` worked this out and kept the rule to itself, so the other two supervised
    # loops -- _execute here and cc_harness's gate check -- still killed on the raw typed number.
    # Same rule, one owner, exactly as this class's own docstring demands.
    def note_progress(self, now, last_progress) -> None:
        """Record that progress just happened, widening the window to what this run really does."""
        self._max_gap = max(self._max_gap, float(now) - float(last_progress))

    def limit(self) -> float:
        """The stall window in force: the typed one, or a multiple of the longest gap survived."""
        return max(self._stall_s, _GAP_MULT * self._max_gap)

    def moved(self, now, last_progress, pid=None) -> bool:
        want = (
            pid is not None
            and (now - last_progress) >= max(_STACK_MIN_QUIET_S, self._stall_s / 2)
            and now - self._last_stack_at >= _STACK_EVERY_S
        )
        new = progress_signature(self._pgid, self._log, pid if want else None)
        if want:
            self._last_stack_at = now
        old = self._sig
        # Compare the stack only when BOTH samples carry one; otherwise the cheap fields decide.
        did = new[:3] != old[:3] or (bool(new[3]) and bool(old[3]) and new[3] != old[3])
        # Keep the last stack we managed to read, so a poll that skipped it does not look like a change.
        self._sig = new if (new[3] or not old[3]) else (new[0], new[1], new[2], old[3])
        if new[0] != old[0]:
            # The log grew. Nothing a hung process does writes its log, so this is never second-guessed.
            self._frozen = False
            return True
        if pid is not None and new[1:3] != old[1:3]:
            if now - self._last_stack_at >= _STACK_EVERY_S:
                self._last_stack_at = now
                self._frozen = self._busy_and_frozen()
            return not self._frozen
        if did:
            self._frozen = False
        return did

    def _busy_and_frozen(self) -> bool:
        """Is every process that moved the counters since the last sample sitting on the stack it had
        then? False whenever any of them cannot be read, is new, or moved -- the counters then decide.

        Stops sampling at the first mover that is not frozen: one is enough to call the run alive,
        and a compile can have dozens of short-lived movers that py-spy cannot read anyway. A mover
        left unsampled is remembered with no stack, so it cannot read as frozen next time either.
        """
        io = _tree_io_counters(self._pgid)
        movers = [p for p, v in io.items() if p not in self._busy or self._busy[p][0] != v]
        stacks = {p: "" for p in movers}
        frozen = bool(movers)
        for p in movers:
            stacks[p] = _stack_fingerprint(p)
            if not (stacks[p] and p in self._busy and stacks[p] == self._busy[p][1]):
                frozen = False
                break
        self._busy = {p: (v, stacks[p] if p in stacks else self._busy[p][1]) for p, v in io.items()}
        return frozen


def _pgroup_cpu_jiffies(pgid: int) -> int:
    """Sum utime+stime (jiffies) over all live PIDs in process group `pgid`, from /proc.
    Liveness signal: a process doing real work (e.g. compiling kernels) keeps accruing CPU;
    a hung/deadlocked one blocked on a lock or I/O accrues ~none. Best-effort; 0 on any error."""
    total = 0
    target = str(pgid)
    for _pid, fields in _proc_stat_fields():
        if len(fields) > 12 and fields[2] == target:
            try:
                total += int(fields[11]) + int(fields[12])
            except ValueError:
                continue
    return total


def _descendant_pids(root_pid: int) -> list[int]:
    children: dict[int, list[int]] = {}
    for pid, fields in _proc_stat_fields():
        if len(fields) > 1:
            children.setdefault(int(fields[1]), []).append(pid)
    out, stack = [], [root_pid]
    while stack:
        pid = stack.pop()
        for kid in children.get(pid, ()):
            out.append(kid)
            stack.append(kid)
    return out


def _pgroup_members(pgid) -> list:
    """Live PIDs whose process group is `pgid`, from /proc. Best-effort; [] on any error."""
    target = str(pgid)
    return [pid for pid, fields in _proc_stat_fields() if len(fields) > 2 and fields[2] == target]


def _reap_process_group(pgid) -> list:
    """Kill anything still alive in `pgid` after its leader has exited. Returns the PIDs killed.

    _execute deliberately starts the profiled run in its OWN session so the group can be killed --
    the docstring says the group kill exists "so orphaned capture-release daemons die too". But the
    group was only killed on the stall/backstop paths; the normal `return proc.wait(...)` reaped the
    leader and nothing else. tools/tracy/__main__.py launches tracy-capture and serve_wasm.py as
    children, and a daemon outliving its parent is RE-PARENTED, not killed -- so a run that SUCCEEDS
    left them behind (7 tracy-capture + 2 serve_wasm observed on llama3_1_8b_p150), holding the
    device so the next run could not open it.

    Refuses to touch our own group: the profiled run gets a fresh session, so a pgid equal to ours
    means the caller passed something wrong, and killing it would take out the optimize run itself.
    """
    import signal

    try:
        target = int(pgid)
    except (TypeError, ValueError):
        return []
    if target <= 0 or target == os.getpgid(0):
        return []
    victims = [p for p in _pgroup_members(target) if p != os.getpid()]
    if not victims:
        return []
    try:
        os.killpg(target, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        for p in victims:
            try:
                os.kill(p, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
    return victims


def _kill_signature(root_pid: int) -> str:
    """Who is killing what, for the record. Reads /proc, so it is best-effort and never raises."""

    def _cmd(pid):
        try:
            with open("/proc/%d/cmdline" % pid, "rb") as fh:
                return (fh.read().replace(b"\0", b" ").decode(errors="ignore").strip() or "?")[:70]
        except OSError:
            return "?"

    return "pid %d (%s) killing pid %d (%s)" % (os.getpid(), _cmd(os.getpid()), root_pid, _cmd(root_pid))


def _kill_tree(root_pid: int, extra=()) -> None:
    """SIGKILL root_pid, every descendant still traceable from it, and every process group involved.

    `extra` IS THE HALF THE /proc WALK CANNOT DO. _descendant_pids reads PPIDs, so it only sees a
    tree whose ancestors are still alive: the moment root_pid exits, its children are reparented to
    init and the link is gone for good. A caller that waits for a process to finish on its OWN --
    rather than killing it -- therefore has nothing left to walk, and its grandchildren survive.
    Snapshot them WHILE the root lives and pass them here.

    Observed 2026-08-16: a perf-test agent (`claude -p ...`) and its parent outlived the run that
    spawned them by 37 and 70 minutes, in their own sessions, holding no device -- invisible to both
    the process-group kill and the device-holder reclaim. A second optimize attempt then started
    alongside the first, and two runs driving one board took its ARC cores down.
    """
    # A SIGKILL CANNOT BE REPORTED BY ITS VICTIM. It has no handler, leaves no traceback, and the
    # dying process's output simply stops mid-line -- so a killed step is indistinguishable from a
    # broken one downstream, and the agent is told to fix code that was never the problem. Two days
    # of a Qwen-Image-Edit bring-up went that way: five captures died with rc=-9, no traceback and no
    # watchdog line, and nothing anywhere recorded that the tool itself had done it. The killer is
    # the only party that CAN say so, so it says so here -- once, at the single point every
    # tool-initiated kill passes through, rather than at each call site.
    print("  [kill] SIGKILL: %s" % _kill_signature(root_pid), file=sys.stderr, flush=True)
    import signal

    # NEVER OURSELVES. The walk could only ever reach our descendants, so this was safe by
    # construction; `extra` is a caller-supplied list and is not. A snapshot pid whose group happens
    # to be ours would take out the run doing the reaping.
    _self, _selfpg = os.getpid(), os.getpgid(0)
    pids = [
        p for p in (_descendant_pids(root_pid) + [root_pid] + [int(x) for x in (extra or ())]) if p != _self and p > 0
    ]
    pgids = set()
    for pid in pids:
        try:
            _pg = os.getpgid(pid)
            if _pg != _selfpg:
                pgids.add(_pg)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    for pgid in pgids:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


_GALAXY_HOST: bool | None = None


def _galaxy_capability_probe(tt_smi: str) -> bool | None:
    """Ask tt-smi DIRECTLY whether this is a Galaxy host, on the healthy startup board — the only
    signal that survives the mesh rewiring (board_type strings, physical ASIC enumeration, and the
    --box/--mesh chip count are all unreliable now). `-glx_list_tray_to_device` lists galaxy trays and
    succeeds ONLY on a Galaxy; it errors on a plain board. Returns None if the probe itself failed to
    run (tt-smi missing / timed out), so the caller can fall back to hints."""
    try:
        r = subprocess.run([tt_smi, "-glx_list_tray_to_device"], capture_output=True, text=True, timeout=30)
    except Exception:
        return None
    out = (r.stdout or "") + (r.stderr or "")
    if r.returncode == 0 and "tray" in out.lower():
        return True
    if r.returncode != 0:
        return False
    return None


def note_board(
    card: str = "", device_count: int = 0, box: str = "", tt_smi: str | None = None, probe: bool = True
) -> None:
    """Record, at healthy STARTUP, whether this host is a Galaxy — a Galaxy needs `-glx_reset`, a plain
    board needs `-r`, and a WEDGED board can't be re-probed at reset time so the decision must be made
    now. Order of trust: explicit env override -> tt-smi galaxy-tray capability probe (authoritative,
    survives the mesh rewiring) -> cheap hints (box/board name says 'galaxy', or >=32 chips) as a
    last-ditch fallback when the probe couldn't run. `probe=False` skips the tt-smi probe, for a caller
    that may be looking at a wedged board (see ensure_board_noted)."""
    global _GALAXY_HOST
    v = os.environ.get("TT_HW_PLANNER_GALAXY")
    if v is not None:
        _GALAXY_HOST = v.strip().lower() in ("1", "true", "yes")
        return
    text = f"{card} {box}".strip().lower()
    if "galaxy" not in text and 0 < device_count < 32:
        _GALAXY_HOST = False
        return
    probed = _galaxy_capability_probe(tt_smi or tt_smi_bin()) if probe else None
    if probed is not None:
        _GALAXY_HOST = probed
        return
    _GALAXY_HOST = "galaxy" in text or device_count >= 32


def _enumerated_device_count() -> int:
    """How many local Tenstorrent chips the host exposes, counted from /dev/tenstorrent (works even when
    the runtime is wedged and ttnn enumeration itself throws). Drives a box-complete reset device list."""
    try:
        import glob

        return len([p for p in glob.glob("/dev/tenstorrent/*") if os.path.basename(p).isdigit()])
    except Exception:
        return 0


def _reset_arg_sets() -> list[list[str]]:
    """The tt-smi reset invocations to try, in order, for THIS host. An explicit override wins; else a
    Galaxy host uses the galaxy-tray reset (auto-retry first) with the plain reset as a last-ditch
    fallback, and a non-Galaxy host resets the FULL enumerated chip list (`-r 0,1,..,N-1`). A partial
    reset (a subset of a multi-chip board's chips) leaves the untouched chips' clock arbiter inconsistent
    and wedges device-open, so the reset must cover every chip the box exposes, not a fixed subset."""
    override = os.environ.get("TT_HW_PLANNER_RESET_ARGS")
    if override:
        return [override.split()]
    galaxy = _GALAXY_HOST
    if galaxy is None:
        galaxy = os.environ.get("TT_HW_PLANNER_GALAXY", "").strip().lower() in ("1", "true", "yes")
    if galaxy:
        return [["-glx_reset_auto"], ["-glx_reset"], ["-r"]]
    n = _enumerated_device_count()
    if n >= 2:
        return [["-r", ",".join(str(i) for i in range(n))]]
    if n == 1:
        return [["-r", "0"]]
    return [["-r"]]


_SYSFS_TT_CLASS = "/sys/class/tenstorrent"


def _sysfs_card_types() -> str:
    """The card types the tenstorrent driver publishes per chip (e.g. "galaxy-wormhole"), space-joined.

    A file read, so it answers while the board is wedged -- which the tt-smi galaxy probe does not:
    on a wedged WH Galaxy (2026-09-25) `-glx_list_tray_to_device` failed with "Error in detecting
    devices!", and a failed probe reads as "not a Galaxy"."""
    try:
        return " ".join(sorted({p.read_text().strip() for p in Path(_SYSFS_TT_CLASS).glob("*/tt_card_type")}))
    except Exception:  # noqa: BLE001
        return ""


def ensure_board_noted(box: str = "", tt_smi: str | None = None) -> None:
    """Make the Galaxy decision before a reset needs it, for callers that never ran note_board.

    _reset_arg_sets() trusts _GALAXY_HOST, and only optimize's startup recorded it -- so a reset
    issued from any other stage read None, treated a Galaxy as a plain board and sent `-r`, which
    does not reset a Galaxy. This runs when a reset is ABOUT to happen, i.e. possibly on a wedged
    board, so it decides from wedge-safe signals only -- the driver's card type and the
    /dev/tenstorrent count -- and never the tt-smi probe, which fails on a wedged board."""
    if _GALAXY_HOST is not None or os.environ.get("TT_HW_PLANNER_GALAXY") is not None:
        return
    try:
        note_board(
            card=_sysfs_card_types(), device_count=_enumerated_device_count(), box=box, tt_smi=tt_smi, probe=False
        )
    except Exception:  # noqa: BLE001 -- a detection that cannot run must never block the reset itself
        pass


def reset_commands(target: str = "") -> list[list[str]]:
    """The tt-smi argument lists that reset `target` (a whole-board chip list, or ''/'all') on THIS host.

    The ONE place a target becomes a command. A per-board `-r <chips>` only replaces the plain `-r`
    entries of _reset_arg_sets(), so a Galaxy host still tries its galaxy-tray resets first -- a
    chip-targeted `-r` on a Galaxy is exactly the reset that leaves it wedged."""
    ensure_board_noted()
    chips = "" if (target or "").strip().lower() in ("", "all") else target
    return [["-r", chips] if (chips and args and args[0] == "-r") else list(args) for args in _reset_arg_sets()]


# A tt-smi reset shells out to host tools -- the galaxy-tray reset drives the chassis BMC through one --
# and when one is missing the reset fails NAMING it: "sudo: <tool>: command not found" (a WH Galaxy,
# 2026-09-25, where every -glx_reset failed that way and the board could not be reset at all). The name
# is read from that failure rather than typed here, so whatever tool tt-smi needs is the one installed.
_MISSING_TOOL_RE = re.compile(r"([A-Za-z0-9][A-Za-z0-9._+-]*): command not found")


def missing_host_tool(output: str) -> str | None:
    """The host command a failed tt-smi run reported as missing, or None."""
    m = _MISSING_TOOL_RE.search(output or "")
    return m.group(1) if m else None


def run_reset_command(tt_smi: str, args: list, timeout_s: float) -> subprocess.CompletedProcess:
    """Run one tt-smi reset. If it fails because a host tool it needs is missing, install that tool
    (pkgtools.ensure_system_tool -- like the tt-lang auto-install) and run the same reset once more.
    Raises what subprocess.run raises (TimeoutExpired, OSError), exactly as the callers already expect."""
    cmd = [tt_smi, *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode == 0:
        return proc
    tool = missing_host_tool((proc.stdout or "") + (proc.stderr or ""))
    if not tool or shutil.which(tool):
        return proc
    from .pkgtools import ensure_system_tool

    ok = ensure_system_tool(tool)
    print(
        "  [device-reset] `tt-smi %s` needs %s, which is missing: %s"
        % (" ".join(args), tool, "installed it, retrying" if ok else "could NOT install it -- install it by hand"),
        file=sys.stderr,
        flush=True,
    )
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s) if ok else proc


def prepare_device_reset(box: str = "") -> None:
    """At a stage's startup, while the board is healthy: decide the host kind, so the reset path is
    not first asked on a wedged board (see ensure_board_noted). A host tool the reset needs is
    installed when a reset reports it missing (run_reset_command)."""
    ensure_board_noted(box=box)


def _device_reset(error_text: str = "", config_target: str = "", fault_is_certain: bool = False) -> bool:
    """Reset the device and report whether it CAME BACK -- not merely whether tt-smi exited 0.

    Routed through the shared recovery primitive so the profiler layer picks its target from the
    same evidence, verifies the same way, and spends the same escalation budget as the orchestrator
    and the MCP server. This used to return the exit code of a reset aimed at whatever
    _reset_arg_sets() decided, with nothing checking the device afterwards.

    fault_is_certain: the caller KNOWS the board is suspect (it killed a device run mid-flight), so
    the telemetry veto must not cancel the reset -- device_recovery.recover's own parameter.
    """
    from . import device_recovery as _dr

    def _issue(target):
        tt_smi = tt_smi_bin()
        for args in reset_commands(target):
            try:
                proc = run_reset_command(tt_smi, args, 300)
                if proc.returncode == 0:
                    return True
            except Exception:  # noqa: BLE001
                continue
        return False

    return _dr.recover(
        "probes", _issue, error_text=error_text, config_target=config_target, fault_is_certain=fault_is_certain
    )


# "AICLK failed to settle" is what UMD emits TODAY (tt_device.cpp:342) and is arch-independent: it
# fires whenever the clock misses what was asked for. The older "Waiting for AICLK value to settle
# failed" and "possible overheating" wordings are no longer anywhere in UMD, and are kept only so
# archived logs still match. Without the current phrasing this caught a clamp ONLY via the "AICLK
# clamped" arbiter tag, which rides on TelemetryTag::AICLK_ARB_MAX behind is_entry_available() --
# so on a part whose telemetry enum lacks that tag, a clamped run read as perfectly healthy.
_DEVICE_OVERHEAT_RE = re.compile(
    r"Waiting for AICLK value to settle failed|possible overheating|AICLK clamped|AICLK failed to settle"
)
_COOL_MARGIN_C = float(os.environ.get("PERF_MCP_COOL_MARGIN_C", "5") or "5")
_COOL_POLL_S = float(os.environ.get("PERF_MCP_COOL_POLL_S", "5") or "5")
_COOL_MAX_S = float(os.environ.get("PERF_MCP_COOL_MAX_S", "120") or "120")
_MAX_THROTTLE_RETRIES = int(os.environ.get("PERF_MCP_THROTTLE_RETRIES", "2") or "2")


_SIBLINGS: list = []
_THERMAL_INERT_WARNED = [False]


def _warn_thermal_inert(where: str, exc: BaseException) -> None:
    """Say ONCE, loudly, that temperature protection is not running.

    "A gate that cannot run must not stop the work" is right, but it was implemented as `except:
    pass`, which also means a gate that cannot run does not TELL anyone. On 2026-08-29 a swallowed
    ImportError left every thermal gate inert; the board held 99-103C for an hour and chips 2 and 3
    stopped answering, and the log looked completely ordinary throughout. The run still continues --
    that part was never wrong -- but silence is what made a one-line bug cost two chips.
    """
    if _THERMAL_INERT_WARNED[0]:
        return
    _THERMAL_INERT_WARNED[0] = True
    print(
        "  [thermal-gate] WARNING: temperature protection is INERT at %s (%s: %s). Device work will "
        "continue with NO thermal gating for the rest of this run." % (where, type(exc).__name__, str(exc)[:110]),
        file=sys.stderr,
        flush=True,
    )


def _cc_optimize(name: str):
    """A cc_optimize module, reachable however THIS process loaded probes.

    probes is imported both as `models.experimental.perf_automation.agent.probes` and, during an
    optimize run, as `agent.probes` with perf_automation on sys.path -- where `from ..cc_optimize.x`
    raises "beyond top-level package". Resolution lives in cc_optimize/siblings.py, the one owner,
    loaded here by path because that is the only route guaranteed under either shape.
    """
    if not _SIBLINGS:
        import importlib.util as _ilu

        _spec = _ilu.spec_from_file_location(
            "cc_optimize_siblings",
            str(Path(__file__).resolve().parent.parent / "cc_optimize" / "siblings.py"),
        )
        _mod = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        _SIBLINGS.append(_mod)
    mod = _SIBLINGS[0].load(name)
    if mod is None:
        raise ImportError("cc_optimize.%s is not reachable from %r" % (name, __package__))
    return mod


def _cool_before_remeasure():
    """Cool the way the full-pipeline gate does: to an ABSOLUTE target, with no deadline on physics.

    _await_cool below is relative (entry minus 5C) and capped at 120 s, which is fine as a courtesy
    pause between runs and useless after a clamp -- entry-5 on a 96C board asks for 91C, still hot
    enough to clamp again. One rule for "cool enough to measure", owned by perf_mcp, so the two
    measurement paths cannot drift apart again.
    """
    try:
        return _cc_optimize("perf_mcp")._cooldown_after_clamp()
    except Exception:  # noqa: BLE001 -- never let the cooldown import stop a run
        _await_cool()
        return True, None


_THERMAL_YIELD_MIN_GAP_S = 30.0
_thermal_yield_last = [0.0]


def thermal_yield(label: str = "") -> None:
    """Cool BETWEEN units of a long device run, at a point where nothing is in flight.

    THE GAP THIS CLOSES. Every other cooldown in this tool hangs off a boundary controlled from
    OUTSIDE the work: before a device subprocess is launched, after a run's log reports a clamp,
    after a reset. None of them can see inside a single call that holds the device for tens of
    minutes -- and that is exactly where the board cooks. Measured on this liquid-cooled p300c on
    2026-08-28: the launch gate last fired at 20:53, one call then held the device while all four
    chips sat at 98-103C, and at 21:43 chip 2 stopped answering MID-RUN. Its telemetry went straight
    to the 0xffffffff sentinel with no kernel message, no thermal trip and no PCIe error; the hottest
    chip followed. A cooldown that runs after the process exits could never have fired, because the
    card died before the exit.

    Offer this only BETWEEN units of work, never inside a timed region -- a trace replay's timing
    loop must not contain a sleep. Repeated offers inside the minimum gap return immediately, so a
    caller may offer the yield as often as it likes; the read itself is a ~0.3 ms sysfs file read.
    """
    try:
        now = time.monotonic()
        if now - _thermal_yield_last[0] < _THERMAL_YIELD_MIN_GAP_S:
            return
        _thermal_yield_last[0] = now
        pm = _cc_optimize("perf_mcp")
        # A PROCESS THAT HOLDS THE DEVICE CANNOT COOL IT BY WAITING. Measured on a 4-chip p300c,
        # 2026-10-13, nothing else on the box: the mesh opened and left idle -- no op running -- took
        # every chip from 20 W to 85-91 W and the board from 58C to 92.5C in fifteen minutes. Closed,
        # the same chips idle at ~20 W, and the board fell from 95C to 65C in about twelve minutes,
        # every time today's runs ended a holder. So the wait below, done with the device open, was
        # not a cooldown: Devstral's perf test sat in it for forty-five minutes climbing 91.5C -> 94.7C
        # until the abort limit ended it, and on 2026-10-11 the same wait went 87.6C -> 95.1C.
        # Ending the process is what releases the device; whoever started it re-runs the step from a
        # cool board, and the stages this step already measured are kept (stages_kept_across_retries).
        try:
            from .thermal_pytest_plugin import end_for_heat, holds_device
        except Exception as exc:  # noqa: BLE001 -- without it, the wait below is still the old behaviour
            _warn_thermal_inert("thermal_yield handoff", exc)
            end_for_heat, holds_device = None, lambda: False
        if holds_device():
            hot, cur = pm.board_over_safety_ceiling()
            if hot:
                end_for_heat(
                    "[thermal-handoff] %s: board at %.1fC, at or above the %.1fC safety ceiling, and this "
                    "process holds the device -- which keeps the board heating, not cooling. Ending it so the "
                    "device is released; the step re-runs from a cool board and keeps what it already measured."
                    % (label or "next unit", cur, pm._SAFETY_CEILING_C),
                    cur,
                    "handoff",
                )
        pm.cool_if_over_safety_ceiling(label or "next unit")
    except Exception as exc:  # noqa: BLE001 -- a thermometer that cannot be read must never stop the work
        _warn_thermal_inert("thermal_yield", exc)
        return


def ended_for_heat(rc) -> bool:
    """Whether a child's exit status says it ended ITSELF to protect the board (end_for_heat) -- not a
    failure, and not a measurement: the step is re-run from a cool board."""
    from .thermal_pytest_plugin import ABORT_EXIT_CODE

    return rc == ABORT_EXIT_CODE


def run_watcher_owns_recovery() -> bool:
    """See thermal_pytest_plugin.run_watcher_owns_recovery: a launcher in such a run leaves a child that
    ended for heat to the run's watcher."""
    from .thermal_pytest_plugin import run_watcher_owns_recovery as _owns

    return _owns()


def reset_after_ended_child(error_text: str = "", env=None) -> bool:
    """Reset after a device process ended without closing the device -- killed, or ended for heat --
    under the one rule for that (device_recovery.reset_is_mandatory_after_kill: a multi-chip run's
    fabric may be left stuck whatever the telemetry says). Returns whether the device came back."""
    from . import device_recovery as _dr

    _kill = {"fault_is_certain": True} if _dr.reset_is_mandatory_after_kill(env=env) else {}
    return _device_reset(error_text=error_text, **_kill)


def reset_after_killed_child(error_text: str = "", env=None) -> bool:
    """reset_after_ended_child for a run a watchdog killed for making NO progress: the kill is counted
    (device_recovery.note_kill), and a repeat with no working run between resets whatever the veto
    says -- the hang a warm ARC and a passing one-op probe both miss."""
    from . import device_recovery as _dr

    if _dr.note_kill():
        return _device_reset(error_text=error_text, fault_is_certain=True)
    return reset_after_ended_child(error_text=error_text, env=env)


# A RETRIED STEP KEEPS THE STAGES IT ALREADY MEASURED. The owner of a retried device step names a file
# here; trace_replay appends each stage it finishes and, on the next attempt of the SAME step, replays
# that stage's lines instead of measuring it again. Without it every attempt after a heat stop starts
# from the first stage, heats the board the same way and is stopped at the same place.
STAGES_KEPT_ENV = "TT_TRACE_REPLAY_KEPT"


class stages_kept_across_retries:
    """Context manager for the owner of a retried device step: names a fresh record in STAGES_KEPT_ENV
    for every child launched inside it, and removes it after. Nested owners share the outermost one's
    record, so one step's stages are never split across two. `as` gives kept_stage_count."""

    def __enter__(self):
        self._path = None
        if not os.environ.get(STAGES_KEPT_ENV):
            import tempfile

            fd, self._path = tempfile.mkstemp(prefix="trace_replay_kept_", suffix=".jsonl")
            os.close(fd)
            os.environ[STAGES_KEPT_ENV] = self._path
        return kept_stage_count

    def __exit__(self, *exc):
        if self._path is not None:
            if os.environ.get(STAGES_KEPT_ENV) == self._path:
                os.environ.pop(STAGES_KEPT_ENV, None)
            try:
                os.unlink(self._path)
            except OSError:
                pass
        return False


def _kept_records() -> list:
    path = os.environ.get(STAGES_KEPT_ENV, "")
    if not path:
        return []
    out = []
    try:
        with open(path) as fh:
            for ln in fh:
                try:
                    rec = json.loads(ln)
                except ValueError:
                    continue  # a line cut short by an ended process is not a measurement
                if isinstance(rec, dict) and {"node", "stage", "ms", "path", "lines"} <= set(rec):
                    out.append(rec)
    except OSError:
        return []
    return out


def with_kept_stages(env: dict) -> dict:
    """`env` carrying this step's kept-stage record when one is open -- for a launcher handed an env built
    before the step began. The caller's dict is not changed."""
    rec = os.environ.get(STAGES_KEPT_ENV, "")
    if not rec or env.get(STAGES_KEPT_ENV):
        return env
    return {**env, STAGES_KEPT_ENV: rec}


def kept_stage_count() -> int:
    """How many stages this step has kept so far: an attempt that raised it made progress."""
    return len(_kept_records())


def kept_stages(node: str) -> dict:
    """{stage: record} that an earlier attempt of this step measured for `node` (its pytest node id)."""
    return {r["stage"]: r for r in _kept_records() if r["node"] == node}


def keep_stage(node: str, stage: str, ms: float, path: str, lines: list) -> None:
    """Record a finished stage for the next attempt of this step. Best-effort; one line per stage."""
    rec_path = os.environ.get(STAGES_KEPT_ENV, "")
    if not rec_path:
        return
    try:
        with open(rec_path, "a") as fh:
            fh.write(json.dumps({"node": node, "stage": stage, "ms": ms, "path": path, "lines": list(lines)}) + "\n")
    except OSError:
        pass


def detect_overheat(log_text: str) -> str | None:
    """A run's log carrying the device's OWN thermal-distress signal (AICLK failed to settle / clamped /
    possible overheating). Returns the matched phrase, else None. Distinct from a crash: the run may
    complete, but the chip is throttling and the next run should let it cool first."""
    if not log_text:
        return None
    m = _DEVICE_OVERHEAT_RE.search(log_text)
    return m.group(0) if m else None


# The agent's own words when its credentials will not serve it. Plain substrings, not a pattern:
# these are the client's message text, and matching them literally is what keeps a rewording from
# silently turning the check off -- a miss must look like a miss, not like a clean run.
_AGENT_AUTH_FAILURES = (
    "Failed to authenticate",
    "Access Denied",
    "Invalid API key",
    "authentication_error",
    "OAuth token has expired",
)


# Being out of budget is not being unauthenticated: the credential is valid and renewing it changes
# nothing, so the two must not share a remedy. Plain substrings for the same reason as above.
_AGENT_EXHAUSTED = (
    "usage limit reached",
    "rate_limit_error",
    "exceeded your usage",
    "quota",
    "Credit balance is too low",
    "insufficient_quota",
)


def _first_phrase_in(log_text: str, phrases) -> str | None:
    """The first of `phrases` present in `log_text`, or None. Shared by the detectors below."""
    if not log_text:
        return None
    for phrase in phrases:
        if phrase in log_text:
            return phrase
    return None


def detect_quota_exhausted(log_text: str) -> str | None:
    """The agent was refused for want of BUDGET, not credentials.

    This is the failure auth handling gets wrong in the most expensive way. A rate or usage limit
    produces the same shape as a refused credential -- a round that runs, writes a transcript and
    does nothing -- but renewing is not the remedy: the credential is already valid, so a renewal
    "succeeds", the round is retried, and the retry is refused again. The recovery budget drains,
    the run is then reported as unable to authenticate, and the operator is sent to re-login over a
    problem that re-logging in cannot touch.

    Waiting is not this tool's call either: a reset can be hours away and the run holds the device
    the whole time. So this is a hard stop with the reason quoted, which is the one thing that lets
    an operator decide whether to wait or to raise the limit.
    """
    return _first_phrase_in(log_text, _AGENT_EXHAUSTED)


def detect_auth_failure(log_text: str) -> str | None:
    """The agent could not authenticate, so nothing it was asked to do can have happened.

    An expired or rejected credential produces a round that runs, writes a transcript and exits
    cleanly, having done nothing -- indistinguishable, to the loop, from an agent that looked and
    found no win. A credential that lapsed overnight therefore burned all ten rounds of a 7h37m run
    and the report said "no kernel attempts recorded", which reads as "the model is already optimal"
    rather than "nobody was allowed in".

    Returns the matched phrase so the caller can quote the agent verbatim instead of paraphrasing a
    cause it did not observe; None when the text carries no such failure.
    """
    return _first_phrase_in(log_text, _AGENT_AUTH_FAILURES)


def _max_asic_temp(data) -> float | None:
    temps: list[float] = []

    def _walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "asic_temperature":
                    try:
                        temps.append(float(v))
                    except (TypeError, ValueError):
                        pass
                else:
                    _walk(v)
        elif isinstance(o, list):
            for x in o:
                _walk(x)

    _walk(data)
    return max(temps) if temps else None


_SYSFS_HWMON = "/sys/class/hwmon"
# WHAT A DIE TEMPERATURE CAN BE. Blackhole throttles around 90C and shuts down well under 125, so
# 150 is far clear of any real reading while excluding the driver's all-ones "no data" value by a
# factor of four hundred. 0 excludes the other sentinel shape -- an all-zeros register reads as a
# perfectly plausible 0C and would drag a max-of-chips DOWN, which is the dangerous direction.
_DIE_TEMP_MIN_C, _DIE_TEMP_MAX_C = 0.0, 150.0
_TT_SMI_TEMP_TIMEOUT_S = float(os.environ.get("PERF_MCP_TT_SMI_TEMP_TIMEOUT_S", "15") or "15")
# How long tt-smi is left alone after it hangs, and when it last did. See _tt_smi_asic_temp.
_TT_SMI_BREAKER_S = 120.0
_TT_SMI_HUNG_AT = 0.0


def _sysfs_asic_temps() -> list:
    """Per-chip die temperature straight from the driver, in degrees C.

    THE KERNEL ALREADY PUBLISHES THIS. tt-smi shells out and OPENS THE DEVICE to answer a question the
    tenstorrent driver exposes as a file; measured on this host, sysfs is 0.0003 s against tt-smi's
    0.26 s, agrees to 0.2 C, and returns while a matmul is running (81.9 vs 82.1 C under load).

    Matched on the DRIVER, not the hwmon `name`. The name is the arch ("blackhole"), so keying on it
    would silently find zero chips on Wormhole and report no temperature at all -- the exact shape of
    failure this function exists to remove.

    A READ THAT SUCCEEDS IS NOT A READING. The temperature comes from each chip's ARC management
    core; when the ARC is not running the driver still publishes the file, filled with all ones:

        cat temp1_input -> 76617      = 76.6C, a temperature
        cat temp1_input -> 65535999   = 65535.999C, "no data" wearing a temperature's units

    Identical file, identical format, identical successful read -- there is no error to catch and no
    validity flag to consult, so the VALUE is the only thing that can tell them apart. Unchecked, one
    such chip decided the whole board: _read_asic_temp takes the hottest chip, 65535 beats every real
    number, and on 2026-08-16 that made every thermal gate wait its full 900s and then measure hot,
    for a board whose live chips were sitting at 80C.

    Implausible chips are DROPPED, not clamped: a chip with no telemetry is a chip whose temperature
    nobody knows, and inventing one would be the same mistake in the other direction. Two dead ARCs
    is also a fault worth acting on in its own right -- it meant a leaked process tree was holding
    the board -- which is why they are counted and reported rather than quietly filtered.
    """
    out: list = []
    try:
        entries = sorted(Path(_SYSFS_HWMON).iterdir())
    except OSError:
        return out
    for h in entries:
        try:
            if (h / "device" / "driver").resolve().name != "tenstorrent":
                continue
            t = int((h / "temp1_input").read_text().strip()) / 1000.0
        except (OSError, ValueError):
            continue
        if not (_DIE_TEMP_MIN_C < t < _DIE_TEMP_MAX_C):
            _NO_TELEMETRY_CHIPS.add(str(h.name))
            continue
        _NO_TELEMETRY_CHIPS.discard(str(h.name))
        out.append(t)
    return out


# Chips whose sensor answered with something that is not a temperature. Not a cache -- a record, so
# the caller can say "this board has a chip with no telemetry" instead of silently measuring on the
# ones that still work. Populated by _sysfs_asic_temps on every read, so it is always current.
_NO_TELEMETRY_CHIPS: set = set()


def board_telemetry():
    """(live die temperatures, hwmon names that could not report) -- the recovery gate's whole input.

    A named seam, deliberately. The gate must be stubbable by a test WITHOUT stubbing
    _sysfs_asic_temps, because that function is itself under test elsewhere: patching it to silence
    the gate also silenced the tests that check how a sentinel is parsed. One accessor for one
    question keeps those independent.
    """
    live = list(_sysfs_asic_temps() or [])
    return live, chips_without_telemetry()


def chips_without_telemetry() -> list:
    """hwmon names whose last read was not a temperature. Empty when every chip answered.

    A chip in this list has a dead ARC: it is not merely unreadable, it is broken, and the run that
    finds one is running on a board that needs attention rather than a board that is a bit warm."""
    return sorted(_NO_TELEMETRY_CHIPS)


def _tt_smi_asic_temp():
    """The second opinion. Bounded, because tt-smi's failure mode is to HANG, not to answer.

    AND NOT RE-ASKED WHILE IT IS HANGING. A wedged ARC does not make tt-smi slow, it makes tt-smi
    never answer, so every call costs the full timeout and every caller pays it. Measured on a board
    whose ARC had failed to start: `tt-smi -s` never returned, the preflight suite went from 2.2min
    to 5.5min, and the tax lands on every probe in every round.

    So a timeout opens a breaker for _TT_SMI_BREAKER_S. That is only skipping calls that would have
    timed out and returned None anyway -- the reading is not being suppressed, it was never going to
    arrive. Thermal safety is unchanged: sysfs is still read every single time (it is the source that
    still works on a wedged board), the two sources are still max()'d, and a clean answer from tt-smi
    immediately closes the breaker again. The window is short next to how fast a die actually heats.
    """
    global _TT_SMI_HUNG_AT
    if _TT_SMI_HUNG_AT and time.time() - _TT_SMI_HUNG_AT < _TT_SMI_BREAKER_S:
        return None
    tt_smi = tt_smi_bin()
    try:
        proc = subprocess.run([tt_smi, "-s"], capture_output=True, text=True, timeout=_TT_SMI_TEMP_TIMEOUT_S)
        temp = _max_asic_temp(json.loads(proc.stdout))
    except subprocess.TimeoutExpired:
        _TT_SMI_HUNG_AT = time.time()
        return None
    except Exception:  # noqa: BLE001
        return None
    _TT_SMI_HUNG_AT = 0.0
    return temp


def _read_asic_temp():
    """Hottest die across the chips, from BOTH sources, or None when neither answers.

    TWO SOURCES, AND THE HOTTER WINS. Either one can be unavailable -- sysfs needs a driver that
    registers hwmon, tt-smi needs to not be contending with a running profile -- and they fail
    independently, so asking both is how a reading survives either one being out. Taking the max is
    the safe direction: a source that says hot is evidence, a source that says nothing is not evidence
    of cool.

    BOTH ARE ASKED, ALWAYS. This said "the hotter wins" and did not do it: tt-smi was consulted only
    when sysfs found NO chips, so `max` ran across the four sysfs chips and never between the two
    sources. Measured: sysfs 60C with tt-smi at 90C returned 60C -- the hotter source losing outright,
    which is the exact direction the docstring calls unsafe. The test that guarded this passed only
    because its sysfs value happened to be the higher one, so it would have passed against code that
    ignored tt-smi entirely.

    Fallback was the wrong shape for a reason. A fallback trusts the first source to know when it has
    failed, and sysfs cannot: a dead ARC publishes 65535999 rather than an error, so sysfs "succeeds"
    and the second opinion is never sought -- precisely when it is most needed. Asking both costs one
    bounded subprocess and removes the case where a working source is never heard from.

    Both are bounds-checked. tt-smi reads the same ARC telemetry over a different path, so it can
    return the same sentinel, and a source is only evidence while its answer is possible.

    None means NEITHER produced a usable reading, and the caller must treat that as unknown rather
    than as a cool board -- see _wait_for_thermal_headroom.
    """

    def _usable(v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return v if _DIE_TEMP_MIN_C < v < _DIE_TEMP_MAX_C else None

    # PER CHIP, not on the max. Checking only the maximum lets a single sentinel discard every live
    # chip with it -- the reading would go from "80.5C" to "unknown" because a neighbour is broken.
    # _sysfs_asic_temps already drops them at the parse; this holds for any caller that does not.
    vals = [
        v for v in ([_usable(x) for x in (_sysfs_asic_temps() or [])] + [_usable(_tt_smi_asic_temp())]) if v is not None
    ]
    return max(vals) if vals else None


def _await_cool(read_temp=_read_asic_temp, sleeper=time.sleep) -> None:
    """Idle-wait until the chip sheds heat, keeping the device OPEN (no reset, no close) -- passive
    cooling while it does no work. Target is RELATIVE (entry temp minus a margin) so there is no absolute
    magic threshold; best-effort -- returns immediately if temp is unreadable and never blocks past the
    max wait. Call only at a run boundary (device idle)."""
    entry = read_temp()
    if entry is None:
        return
    target = entry - _COOL_MARGIN_C
    waited = 0.0
    while waited < _COOL_MAX_S:
        sleeper(_COOL_POLL_S)
        waited += _COOL_POLL_S
        t = read_temp()
        if t is None or t <= target:
            return


def _execute(
    cmd: list[str],
    cwd: Path,
    env: dict,
    timeout_s: int,
    log_path: Path,
    stall_timeout_s: int = 600,
    preexec_fn=None,
    label: str = "tracy run",
) -> int:
    """Run cmd with output streamed to log_path (live-tailable). Hang-proof:
    no pipes (a daemon child inheriting them cannot deadlock us), and the
    whole process GROUP is killed on timeout (so orphaned capture-release
    daemons die too). Returns the exit code. Injectable seam for tests.

    Two-tier watchdog. A fixed wall-clock kill cannot tell 'hung' from 'slow' —
    cold profiler-instrumented kernel compilation for a multi-chip mesh is slow
    but alive (CPU-busy, log still streaming), and a flat 30-min cap killed it
    mid-compile before a single op ran. So the watchdog gates on FORWARD PROGRESS,
    not elapsed time: kill only when NOTHING IN `progress_signature` HAS MOVED for
    `stall_timeout_s` — the log has not grown, the process group's syscall and IO
    counters are flat, and the stack is unchanged. CPU is deliberately NOT among
    them: a livelock burns a full core while getting nowhere, so treating CPU as
    progress is what let one hide for ten hours. `timeout_s` remains as a generous
    ABSOLUTE backstop (hard ceiling `timeout_s * _HARD_CEILING_MULT`)."""
    _therm_label = "generated-test run"
    env = with_kept_stages(env)
    try:
        _run = _cc_optimize("run")
        _thermal_watch_new = _run._thermal_watch_new
        _thermal_watch_sample = _run._thermal_watch_sample
        _run._wait_for_thermal_headroom_before_device_work(_therm_label)
    except Exception as exc:  # noqa: BLE001 -- a gate that cannot run must never stop the work
        _warn_thermal_inert("_execute launch gate", exc)

        def _thermal_watch_new():
            return {}

        def _thermal_watch_sample(state, label):
            return None

    with open(log_path, "w") as log_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # own process group
            preexec_fn=preexec_fn,  # e.g. memory_cap_preexec_fn(); runs in the child after the new session
        )

        def _kill_and_raise(reason: str, error=TracyHangError):
            _kill_tree(proc.pid)
            proc.wait()
            raise error(f"{label} {reason}; log: {log_path}") from None

        pgid = proc.pid
        start = time.monotonic()
        last_progress = start
        # PROGRESS, NOT ACTIVITY. See progress_signature: CPU is excluded, because a livelock has
        # plenty of it. The stack is sampled only every _STACK_EVERY_S -- py-spy costs a fraction of
        # a second and the counters catch the common case on their own.
        _watch = ProgressWatch(pgid, log_path, stall_timeout_s)
        _over_budget = [False]
        poll = 5.0
        _therm = _thermal_watch_new()
        _mempress = memory_pressure_watch_new()
        _disk_paths = (log_path.parent, cwd)
        _disk_floor = disk_floor(_disk_paths)
        while True:
            try:
                rc = proc.wait(timeout=poll)
                # A CLEAN EXIT MUST LEAVE NOTHING BEHIND. The leader is gone, so anything still in
                # its group is a daemon it spawned and did not reap -- tracy-capture, serve_wasm --
                # and those hold the device against the next run. Does not touch rc.
                _orphans = _reap_process_group(pgid)
                if _orphans:
                    print(
                        f"  [probes] reaped {len(_orphans)} orphaned profiler process(es) after the run "
                        f"exited: {_orphans}",
                        file=sys.stderr,
                        flush=True,
                    )
                return rc
            except subprocess.TimeoutExpired:
                pass
            _thermal_watch_sample(_therm, _therm_label)
            memory_pressure_watch_sample(_mempress, _therm_label)
            _disk_low = disk_floor_breached(_disk_paths, _disk_floor)
            if _disk_low:
                _kill_and_raise(f"stopped before it filled the disk: {_disk_low}", DiskFullError)
            now = time.monotonic()
            if _watch.moved(now, last_progress, proc.pid):
                _watch.note_progress(now, last_progress)
                last_progress = now
            _stall_limit = _watch.limit()
            if stall_timeout_s and now - last_progress >= _stall_limit:
                _kill_and_raise(
                    f"{KILL_STALL} for {int(_stall_limit)}s -- no log growth, and no syscalls or "
                    f"bytes except from processes whose stack had not moved. CPU alone is not "
                    f"progress; a livelock has plenty of it. Process group killed"
                )
            # THE SAME RULE AS _run_device_proc: a clock does not get to call working code dead.
            #
            # This killed on elapsed time alone, with the stall check directly above it already
            # holding the answer -- log growth and process-group CPU. A profile that is still
            # emitting and still burning CPU is not hung, and ending it at a fixed number throws
            # away the work AND triggers a recovery, which is the part that has damaged this board.
            #
            # The budget is reported once and the run continues; what ends it is going quiet.
            if not _over_budget[0] and now - start >= timeout_s:
                _over_budget[0] = True
                print(
                    f"  [probes] profile is over its {int(timeout_s)}s budget and still making "
                    f"progress -- not killing it; the stall check decides, and the hard ceiling at "
                    f"{int(timeout_s * _HARD_CEILING_MULT)}s is behind that",
                    file=sys.stderr,
                    flush=True,
                )
            # THE CEILING BEHIND THE DETECTOR. The signature above catches a step that stops
            # progressing; it cannot catch one that genuinely re-executes work forever -- fresh
            # syscalls, a moving stack, no end. Nothing in this tool's own loops does that (they are
            # bounded by counters: rounds, restarts, regens, kv attempts), but a model's code can,
            # and this supervises model code.
            #
            # A MULTIPLE OF THE BUDGET, NOT A FIXED CLOCK. The 3-hour timer this replaces was set so
            # high it was useless, because firing wrongly killed the RUN. This raises the same
            # TracyHangError every other detection raises, which every caller already treats as a
            # failed attempt -- the perf-test loop regenerates, the supervisor restarts. Getting it
            # wrong costs one attempt, so it can be set low enough to matter.
            if timeout_s and now - start >= timeout_s * _HARD_CEILING_MULT:
                _kill_and_raise(
                    f"{KILL_CEILING}: {int(now - start)}s of a {int(timeout_s * _HARD_CEILING_MULT)}s "
                    f"ceiling ({_HARD_CEILING_MULT}x its {int(timeout_s)}s budget). It was still "
                    f"moving, so this is the ceiling behind the stall detector, not a stall: the "
                    f"attempt is failed and may be retried"
                )


_CSV_STDOUT_RE = re.compile(r"OPs csv generated at:\s*(\S+ops_perf_results_\S+\.csv)")


def _validate_csv(path: Path, log_path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise TracyRunError(f"ops CSV missing/empty: {path}; log: {log_path}")
    with path.open() as _fh:
        header = _fh.readline()
        if not header.startswith("OP CODE"):
            raise TracyRunError(f"unexpected CSV header in {path}: {header[:60]!r}; log: {log_path}")
        # A valid header with ZERO data rows used to pass, which is exactly the upstream zero-row
        # condition: it becomes device_ms 0.0 and then reads as a 100% speedup. Treat it as a
        # measurement failure (the caller retries) rather than a measurement of nothing.
        if not any(ln.strip() for ln in _fh):
            raise TracyRunError(f"ops CSV has a header but NO op rows: {path}; log: {log_path}")


_NODE_ID_RE = re.compile(r"^[\w./\-]+\.py::[\w:\[\]\-.]+$")


def _dr_is_dead_board(line: str) -> bool:
    """device_recovery's own dead-board test, imported lazily so probes keeps working under a bare
    sys.path (the MCP client launches this package without the repo root on it)."""
    try:
        from .device_recovery import is_dead_board
    except Exception:  # noqa: BLE001
        return "0xffffffff" in line.lower() or "board should be reset" in line.lower()
    return is_dead_board(line)


def collect_cases(
    tt_metal_root: str | os.PathLike[str],
    perf_test: str,
    env: dict | None = None,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> list[str]:
    """List the test node ids pytest would collect for perf_test (no -k).

    Used to pick the DEFAULT case (the FIRST collected) when neither the user
    nor the sub-agent supplied one."""
    # -o addopts= : neutralize pytest.ini verbosity so collect prints FLAT
    # node ids (repo addopts include -v, which turns the listing into a tree).
    cmd = pytest_argv(perf_test, "--collect-only", "-q")
    proc = runner(
        cmd, cwd=Path(tt_metal_root), env=env or dict(os.environ), capture_output=True, text=True, timeout=120
    )
    # A node id is `<file>.py::<test>[...]` and NOTHING else. "any line containing ::" also matched
    # the C++ stack frames pytest prints when COLLECTION ITSELF fails on a wedged device
    # (`E  1. tt::umd::TTDevice::is_pcie_hung(unsigned int, ...)`), and that frame then became the
    # "node id" -- tracy joins its argv into a /bin/sh string, so the parens died as
    # `Syntax error: "(" unexpected` and the whole run mis-reported as "profiler crashed".
    ids = [ln.strip() for ln in (proc.stdout or "").splitlines() if _NODE_ID_RE.match(ln.strip()) and "(" not in ln]
    # HOIST the dead-board line. When collection dies on a wedged board, `Read 0xffffffff over PCIe
    # ID N: the board should be reset` sits ~30 lines up -- above the C++ frames and the pydantic
    # warnings -- so both a positional tail and _salient_tail's last-N dropped the ONE string
    # device_recovery.is_dead_board/dead_chip_from_error look for. Without it recovery cannot see
    # that the card died, nor which chip died, so it guesses the target from `--devices` intent.
    out = (proc.stdout or "") + (proc.stderr or "")
    tail = _salient_tail(out, n=6)
    dead = next((ln.strip() for ln in out.splitlines() if _dr_is_dead_board(ln)), None)
    if dead and dead not in tail:
        tail = dead + "\n" + tail
    return ids, tail


def first_case_param(node_id: str) -> str | None:
    """'path::test_fn[S128]' -> 'S128' (None when unparametrized)."""
    m = re.search(r"\[(.+)\]\s*$", node_id)
    return m.group(1) if m else None


_NODE_ID_CACHE: dict[str, tuple] = {}


def resolve_node_id(
    tt_metal_root: str | os.PathLike[str],
    perf_test: str,
    case: str | None = None,
    env: dict | None = None,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> str:
    """Resolve (perf_test, optional case hint) -> ONE exact pytest node id collected from the LIVE
    test file.

    Exact node ids ('path::test_fn[param]') select deterministically. This replaces `pytest -k
    <case>`, whose stored/guessed case string is substring-matched against pytest's auto-generated
    parametrize id — so it silently deselects (0 tests run -> empty capture -> mis-reported as
    'profiler crashed') the moment the guess drifts from the live id. Resolving an exact node id
    from the live test removes that whole failure class: a regenerated/renamed test re-collects
    (cache keyed by mtime), an unmatched/stale case hint self-heals to the first real node id, and a
    genuinely empty test raises a CLEAR PreflightError instead of a misleading crash."""
    key = str(perf_test)
    try:
        mtime = (Path(tt_metal_root) / perf_test).stat().st_mtime
    except OSError:
        mtime = None
    cached = _NODE_ID_CACHE.get(key)
    if cached and cached[0] == mtime and cached[2] == case:
        return cached[1]
    ids, tail = collect_cases(tt_metal_root, perf_test, env=env, runner=runner)
    if not ids:
        raise PreflightError(f"perf test collects no tests: {perf_test}\n{tail}")
    chosen = None
    if case:
        chosen = next((n for n in ids if n.endswith(f"[{case}]") or n.rsplit("::", 1)[-1] == case), None)
        if chosen is None:
            sub = [n for n in ids if case in n]
            chosen = sub[0] if len(sub) == 1 else None
    if chosen is None:
        chosen = ids[0]
    _NODE_ID_CACHE[key] = (mtime, chosen, case)
    return chosen


def preflight_collect(
    tt_metal_root: str | os.PathLike[str],
    perf_test: str,
    case: str | None,
    env: dict | None = None,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> int:
    """Verify the discovered perf test selects >=1 case BEFORE a long profile run.

    Catches the zero-selection trap ('5 deselected, 0 selected') in seconds.
    Returns the number of selected tests."""
    cmd = pytest_argv(perf_test, "--collect-only", "-q")
    if case:
        cmd += ["-k", case]
    proc = runner(
        cmd, cwd=Path(tt_metal_root), env=env or dict(os.environ), capture_output=True, text=True, timeout=120
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    # "1/5 tests collected" must win over the bare form ("5 tests collected"
    # is a substring of it and reports the WRONG number when -k deselects).
    m = re.search(r"(\d+)/\d+ tests collected", out) or re.search(r"(\d+)\s+tests? collected", out)
    n = int(m.group(1)) if m else 0
    if proc.returncode != 0 or n == 0:
        tail = "\n".join(out.splitlines()[-8:])
        raise PreflightError(
            f"perf test selects no cases: pytest {perf_test} -k {case!r} "
            f"(exit {proc.returncode}, {n} collected)\n{tail}"
        )
    return n


def mid_run_dump_default(drain_loaded: bool, env=None) -> bool:
    """Should each profiler read be written out mid-run instead of held in host memory until exit?

    WHY THIS IS NO LONGER ALWAYS-ON WHEN THE DRAIN LOADS. It was introduced for a 32-chip WH Galaxy
    (2026-09-28) whose profiled worker reached 320 GB resident growing 2.5 GB/min -- tt-metal holds
    every marker read until the final dump -- and it was wired to "is the drain plugin loaded",
    which is true on every box. That is a memory remedy gated on something that is not memory.

    It is not free. Measured on a T3K 2x4 (2026-10-27), the SAME capture with the drain loaded and
    nothing else changed: vision_encode 1m43s with the dump off, 24+ min with it on -- a ~14x
    slowdown, because every read writes out instead of buffering. A whole-pipeline capture went
    from 27 minutes to over ten hours, past the discovery ceiling, and the run was killed with no
    baseline. That box has 503 GB and the capture peaked well inside it, so it was paying the
    slowdown to prevent an overflow that could not happen.

    BEHAVIOUR CHANGE, AND IT IS NOT FREE EITHER WAY. A host that genuinely cannot hold its markers
    -- the 32-chip Galaxy above -- used to get the dump without asking and now has to ask, with
    PERF_MCP_PROFILER_MID_RUN_DUMP=1. That is deliberate. The first version of this shipped an
    automatic retry that turned the dump on after a "memory kill", and it could not work: _execute
    returns Popen.wait(), which is -9 for any signal, so the 137 it tested for is unreachable, and a
    cgroup kill -- the case the retry existed for -- leaves no log text either. What remained was a
    mechanism that fires on nothing, guarded by a test asserting an exit code production cannot
    produce. Making it fire on -9 instead would be worse: -9 is equally what a peer test's reaper
    leaves behind, and guessing wrong costs ten hours of capture. An exit code cannot tell those
    apart, so the operator decides.

    THE SIGNAL THAT CAN TELL THEM APART (2026-12-07). The kernel counts its own OOM kills per cgroup
    (oom_kill_count, memory.events) and a reaper's SIGKILL never moves that count. make_run_profiled
    reads it around each attempt and, when it rose and nobody set this flag either way, re-runs once
    with the dump on. So this default stays off and fast; only a run the host could not hold pays.
    """
    if not drain_loaded:
        return False
    return bool(_forced_profiler_flag(_MID_RUN_DUMP_ENV, env))


def push_device_to_tracy_default(env=None) -> bool:
    """Should device markers be pushed into the tracy stream as well as the device log?

    SAME WIRING MISTAKE AS ABOVE, BUT READ THE NEXT PARAGRAPH BEFORE CREDITING IT WITH ANYTHING.
    This was `push_device_to_tracy=not _drain`, so the one fact "the tool's own tree is importable"
    decided a question about tracy-capture's appetite for device markers. It is not evidence about
    that, and the two parted company exactly where it mattered: with no drain the push came back on.

    THIS CHANGED NO BEHAVIOUR ON ANY BOX THE TOOL RUNS ON, and the first version of this docstring
    was wrong to imply otherwise. The drain plugin loads everywhere, so `not _drain` was already
    False and the tool was already passing --disable-device-data-push-to-tracy. The 31-minute
    tracy-capture SIGSEGV that got written up here as proof came from a HAND-WRITTEN A/B script
    that simply omitted the flag -- a command the tool never builds. Keep this function because a
    switch should not be decided by an unrelated fact, not because it rescued a capture.

    It also buys nothing the report needs. Device markers reach the device log either way, and the
    ops report is built from that log; the tracy stream carries the host side. The push is only
    worth having when a person wants device zones in the tracy GUI, so that person asks for it with
    PERF_MCP_PROFILER_PUSH_DEVICE_TO_TRACY.
    """
    return bool(_forced_profiler_flag(_PUSH_DEVICE_TO_TRACY_ENV, env))


def _forced_profiler_flag(name: str, env=None) -> bool | None:
    """An explicit yes/no for one profiler switch, or None when nobody said anything.

    Both switches above default off and are overridable the same way, so one place decides what
    counts as set and what counts as off; two copies would let "off" mean different things.
    `env` is the profiled run's environment, falling back to this process's.
    """
    src = env if isinstance(env, dict) else os.environ
    raw = str(src.get(name) or os.environ.get(name) or "").strip()
    if not raw:
        return None
    return raw.lower() not in _FLAG_OFF_WORDS


def profiler_drain_plugin(tt_metal_root) -> str | None:
    """The dotted name the profiled pytest imports agent/profiler_drain by, from where this tool sits
    in the tree it profiles; None when the tool lives outside it (the run then goes without)."""
    from . import profiler_drain

    try:
        rel = Path(profiler_drain.__file__).resolve().relative_to(Path(tt_metal_root).resolve())
    except ValueError:
        return None
    return ".".join(rel.with_suffix("").parts)


def make_run_profiled(
    tt_metal_root: str | os.PathLike[str],
    perf_test: str,
    case: str | None = None,
    timeout_s: int = 10800,
    execute: Callable[..., int] = _execute,
    extra_env: dict[str, str] | None = None,  # e.g. TT_METAL_VISIBLE_DEVICES
    collect_runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    retries: int = 2,
    device_reset: Callable[..., bool] = _device_reset,  # called as device_reset(error_text=[, fault_is_certain=True])
) -> Callable[..., tuple[Path, float]]:
    """Factory for tracy_tool's stage-1 `run_profiled` (real hardware).

    Extraction, three layers: (1) glob OUR -o dir; (2) 'OPs csv generated at:'
    regex from the log as cross-check; (3) watermark glob of the shared
    generated/profiler area as fallback. Winner is validated then archived
    into profiles_dir (generated/ and tracy_out/ are overwritten by later runs).
    wall_ms is the harness clock — interim until TBD(wall-metric-source)."""
    root = Path(tt_metal_root)

    def run_profiled(
        pcc_path: str, batch_size: int, seq_len: int, profiles_dir: str | Path, i: int
    ) -> tuple[Path, float]:
        profiles_dir = Path(profiles_dir)
        profiles_dir.mkdir(parents=True, exist_ok=True)
        out_dir = profiles_dir / "tracy_out"
        log_path = profiles_dir / f"run{i}_tracy.log"
        env = dict(os.environ)
        env["TT_METAL_DEVICE_PROFILER"] = PROFILING_ENV["TT_METAL_DEVICE_PROFILER"]
        # EAGER-ONLY under tracy. tracy profiles per-op device time from eager dispatch; a trace replay
        # runs as one fused program that emits NO per-op device data, so profiling it just floods tracy's
        # post-processor with one "device data missing" warning per traced op (~180k for a whole pipeline)
        # -- slow enough that the no-output watchdog false-kills the run. The end-to-end trace_replay
        # verdict is measured SEPARATELY (check_full_pipeline_latency, profiler off), so the tracy run
        # needs only device_ms. Keep the two apart; the redundant per-token this used to scrape is None-safe.
        env["TT_PERF_TRACE"] = PROFILING_ENV["TT_PERF_TRACE"]
        env.update(extra_env or {})
        _prof = os.environ.get("PERF_MCP_PROFILE_ENV")
        if _prof:
            try:
                from .layer_depth import apply_profile_env

                apply_profile_env(env, json.loads(_prof))
            except (ValueError, TypeError):
                pass
        # THE LAST POINT AT WHICH "NO CAP ARRIVED" IS STILL FIXABLE. Every earlier route that carries
        # the proven cap here is conditional, and this is the one place that knows the profiler is
        # about to be launched. Applied to the PROFILED run's env only -- never to os.environ -- so
        # the correctness and trace gates, which ask for full depth by clearing TT_PERF_LAYERS alone,
        # do not inherit a per-stage cap and silently grade a two-block model.
        try:
            from .layer_depth import fallback_depth_caps

            _fb = fallback_depth_caps(
                environ=env, model_root=_cc_optimize("run")._model_root_from_node(root, perf_test)
            )
            if _fb:
                env.update(_fb)
                print(
                    "  [probe] no depth cap reached the profiler; capturing at the coverage floor: "
                    + ", ".join(f"{k}={v}" for k, v in sorted(_fb.items())),
                    flush=True,
                )
        except Exception as exc:  # noqa: BLE001 -- a missing floor must never stop the run
            print(f"  [probe] WARN could not derive a depth floor: {exc}", flush=True)
        try:
            from .profiler_heal import ensure_profiler_patched

            ensure_profiler_patched(root)
        except Exception:
            pass
        # COOL FIRST. This launches the profiled run, and a profiled run BUILDS THE MODEL -- weights
        # plus every graduated stub -- before it takes a single sample. On a 3B multimodal pipeline
        # that is tens of minutes of device work, and doing it on a board still hot from the last
        # attempt is how a profile ends up sampled entirely at the 800 MHz clamp. The gate lives in
        # one place (perf_mcp) and is called from the two points where device work STARTS.
        try:
            _cc_optimize("run")._wait_for_thermal_headroom_before_device_work("profiled run")
        except Exception as exc:  # noqa: BLE001 -- never let the gate stop the run
            _warn_thermal_inert("make_run_profiled", exc)
        node_id = resolve_node_id(root, perf_test, case, env=env, runner=collect_runner)
        # Drain from the first op (profiler_drain), release each read (mid-run dump), and keep the
        # device markers out of the tracy stream: every marker held until exit was 320 GB and
        # climbing, and pushed into tracy it segfaulted tracy-capture (WH Galaxy, 2026-09-28).
        _drain = profiler_drain_plugin(root)
        # The dump is the one of the three that is NOT free -- see mid_run_dump_default. Off unless
        # the operator asks for it, so a box that does not need it keeps its speed.
        mid_run_dump = mid_run_dump_default(bool(_drain), env)

        def _build_cmd():
            return build_tracy_command(
                node_id,
                None,
                out_dir,
                plugins=(_drain,) if _drain else (),
                mid_run_dump=mid_run_dump,
                push_device_to_tracy=push_device_to_tracy_default(env),
            )

        cmd = _build_cmd()
        support_count = int(env.get(_SUPPORT_COUNT_ENV) or 0)
        t_start = time.monotonic()
        partial_reason = None
        heal_attempt = 0
        throttle_retry = 0
        attempts_set_aside = 0
        # The cleanest finished attempt so far that left a CSV, kept in case every retry still drops
        # markers or a later one crashes: {"drops", "csv", "log", "reason"}.
        best = None
        kept = None  # the attempt the result comes from when it is not the last one run
        csv_before: dict[Path, int] = {}  # CSVs already on disk when the current attempt started

        def _set_aside_log() -> Path | None:
            # Each launch reopens log_path for writing; keep the finished attempt's log as
            # <name>.attemptN (no *_tracy.log reader matches it).
            nonlocal attempts_set_aside
            if not log_path.is_file():
                return None
            attempts_set_aside += 1
            aside = log_path.with_name("%s.attempt%d" % (log_path.name, attempts_set_aside))
            try:
                log_path.replace(aside)
            except OSError:
                return None
            return aside

        def _reset_before_retry(error_text: str) -> None:
            # A multi-chip run that ended badly leaves the fabric wedged while every ARC still
            # answers, so the temperature veto would cancel the reset the retry needs; the kill rule
            # already knows which runs held a fabric. fault_is_certain passed only when set, so a
            # single-chip run resets as before.
            from . import device_recovery as _dr

            _kill = {"fault_is_certain": True} if _dr.reset_is_mandatory_after_kill(env=env) else {}
            device_reset(error_text=error_text, **_kill)

        # The two places a profiled run may leave its ops CSV, as (base, pattern). Named once so
        # the pre-attempt snapshot and the search that consults it cannot look in different places.
        _CSV_SEARCH = ((out_dir, "**/ops_perf_results_*.csv"), (root, "generated/profiler/**/ops_perf_results_*.csv"))

        def _csv_marks() -> dict[Path, int]:
            """path -> mtime_ns for every CSV _find_csv could pick, read before an attempt runs.

            THE WATERMARK ALONE CANNOT TELL TWO ATTEMPTS APART. It is a wall-clock instant with
            50 ms of slack for clock-vs-filesystem skew, so two attempts that finish inside one
            filesystem timestamp tick get the SAME mtime: the earlier attempt's CSV passes
            `mtime > watermark` and then TIES the sort, and which one `found[-1]` returns is
            directory order. Reproduced here 2026-10-27 -- both attempts' CSVs stamped
            1793137690.562393 -- and the retry then reported the dropped-marker attempt's numbers
            as if they were the clean one's, in about a third of trials.

            Comparing a file against its own recorded mtime answers "was this written by THIS
            attempt" exactly: no clock, no slack, no granularity to lose. The watermark stays as
            the cheap first filter and as the answer for files that did not exist at all.
            """
            marks: dict[Path, int] = {}
            for base, pattern in _CSV_SEARCH:
                for path in base.glob(pattern):
                    try:
                        marks[path] = path.stat().st_mtime_ns
                    except OSError:  # vanished between glob and stat
                        pass
            return marks

        def _find_csv(watermark: float, before: dict[Path, int] | None = None) -> Path | None:
            before = before or {}

            def _written_by_this_attempt(path: Path) -> bool:
                try:
                    st = path.stat()
                except OSError:
                    return False
                if before.get(path) == st.st_mtime_ns:
                    return False  # untouched since this attempt started, whatever the clock says
                return st.st_mtime > watermark

            # Newest wins, with the path as a final tiebreak so a remaining tie is at least the
            # same answer every time rather than whatever order the directory happened to list in.
            def _newest_first(path: Path) -> tuple[int, str]:
                return (path.stat().st_mtime_ns, str(path))

            # layer 1: directed output (-o). out_dir PERSISTS across iterations, so a PRIOR
            # run's CSV is still sitting here -- filter to THIS run (mtime > watermark) or the
            # glob can return the stale baseline. That stale-CSV reuse made every REMEASURE
            # re-read the baseline, so real edits measured identical to baseline and were
            # wrongly flagged inert/no-gain and reverted (the "zero gains" root cause).
            found = sorted(
                (p for p in out_dir.glob(_CSV_SEARCH[0][1]) if _written_by_this_attempt(p)),
                key=_newest_first,
            )
            # layer 2: the stdout path is AUTHORITATIVE -- tracy logs the exact CSV it wrote for
            # THIS run ("OPs csv generated at: <path>"). Trust it over the glob, which can tie or
            # pick a touched older dir. Previously this only WARNED on a mismatch and kept the
            # (stale) glob result; now the reported path wins whenever it exists.
            log_text = log_path.read_text() if log_path.is_file() else ""
            m = _CSV_STDOUT_RE.search(log_text)
            if m:
                reported = Path(m.group(1))
                if reported.is_file():
                    if found and reported.resolve() != found[-1].resolve():
                        with open(log_path, "a") as fh:
                            fh.write(f"\n[harness] using authoritative stdout CSV {reported} over glob {found[-1]}\n")
                    found = [reported]
            # layer 3: watermark fallback in the shared area
            if not found:
                found = sorted(
                    (p for p in root.glob(_CSV_SEARCH[1][1]) if _written_by_this_attempt(p)),
                    key=_newest_first,
                )
            return found[-1] if found else None

        while True:
            if support_count > 0:
                env[_SUPPORT_COUNT_ENV] = str(support_count)
            for _attempt in range(retries + 1):
                watermark = time.time() - 0.05
                csv_before = _csv_marks()
                ooms_before = oom_kill_count()
                try:
                    code = execute(cmd, root, env, timeout_s, log_path)
                    break
                except TracyHangError:
                    if _attempt >= retries:
                        if best is None:
                            raise
                        code = None  # out of hang retries, but an earlier attempt finished
                        break
                    # The hung run's process group was just SIGKILLed. Keep its log -- the retry
                    # reopens log_path for writing, which is how the first failure of a night went
                    # unrecorded -- and hand both it and the kill to the reset: with neither, the
                    # temperature veto cancels the reset on a multi-chip fabric and the retry opens
                    # the mesh still wedged.
                    hung = log_path.read_text(errors="ignore") if log_path.is_file() else ""
                    _set_aside_log()
                    _reset_before_retry(hung)
            if code is None:
                kept, partial_reason = best, best["reason"]
                break
            if code != 0:
                log_text = log_path.read_text(errors="ignore") if log_path.is_file() else ""
                # THE HOST RAN OUT OF MEMORY HOLDING MARKERS: release them as they are read, once.
                # Decided by the kernel's own OOM-kill count, not the exit code (see
                # mid_run_dump_default), so the slow dump is paid only by a run that cannot finish
                # without it -- GLM-5.3-Flash on a 32-chip BH Galaxy, 2026-12-07: three profiles
                # killed at ~408 GB, no CSV, nothing ever measured. An operator's explicit "off" wins.
                if (
                    _drain
                    and not mid_run_dump
                    and _forced_profiler_flag(_MID_RUN_DUMP_ENV, env) is None
                    and oom_killed_since(ooms_before)
                ):
                    mid_run_dump = True
                    cmd = _build_cmd()
                    with open(log_path, "a") as fh:
                        fh.write(
                            f"\n[harness] tracy exit {code}: the kernel OOM-killed the profiled run; "
                            "re-profiling with the device markers dumped as they are read\n"
                        )
                    _set_aside_log()
                    _reset_before_retry(log_text)
                    continue
                # A device or capture-tool crash (the tracy capture tool segfaulting at shutdown
                # after "1 passed", WH Galaxy 2026-09-28) leaves no CSV and a dirty board: reset
                # and run again. Any other non-zero exit is tracy's own verdict, raised as before.
                if _DEVICE_CRASH_RE.search(log_text) and heal_attempt < _MAX_HEAL_ATTEMPTS:
                    heal_attempt += 1
                    with open(log_path, "a") as fh:
                        fh.write(
                            f"\n[harness] tracy exit {code} after a crash; reset + re-profile "
                            f"(heal {heal_attempt}/{_MAX_HEAL_ATTEMPTS})\n"
                        )
                    _set_aside_log()
                    _await_cool()
                    _reset_before_retry(log_text)
                    continue
                if best is not None:
                    kept = best
                    partial_reason = best["reason"]
                    break
                tail = _salient_tail(log_text)
                raise TracyRunError(f"tracy run exit {code} (log: {log_path})\n{tail}")
            log_text = log_path.read_text() if log_path.is_file() else ""
            if detect_overheat(log_text):
                # DISCARD AND RE-MEASURE. This used to cool and then KEEP the number, which is the
                # worst of both: it paid for the wait and still banked a reading taken at 800 MHz
                # instead of 1350. The full-pipeline gate has always thrown these away and retried
                # (perf_mcp._measure_full_pipeline_guarded); the path that measures every candidate
                # -- the one whose numbers decide what gets committed -- did not.
                if throttle_retry < _MAX_THROTTLE_RETRIES:
                    throttle_retry += 1
                    _cooled, _at = _cool_before_remeasure()
                    with open(log_path, "a") as fh:
                        fh.write(
                            f"\n[harness] device throttled during this run; reading DISCARDED, "
                            f"re-profiling from {_at if _at is not None else 'an unknown temperature'} "
                            f"(attempt {throttle_retry}/{_MAX_THROTTLE_RETRIES})\n"
                        )
                    if _cooled:
                        continue
                    raise ThrottledRunError(
                        "device throttled and the board stopped cooling at "
                        f"{_at if _at is not None else 'an unknown temperature'}; "
                        "no reading can be taken at full clock right now"
                    )
                raise ThrottledRunError(
                    f"device throttled on all {throttle_retry + 1} attempts; every reading was taken "
                    "at a clamped clock and none is comparable to the baseline"
                )
            # `python -m tracy -m pytest` exits 0 even when the inner test FAILS, so a device-op
            # crash (the edit broke the model) leaves a PARTIAL CSV that would be misread as an
            # op_count_mismatch measurement. Detect the runtime crash here and raise PerfRunFailed
            # (carries the error) so REMEASURE routes it to REPAIR_CODE and the agent fixes its edit.
            crash = detect_perf_crash(log_text)
            if crash:
                if _DEVICE_CRASH_RE.search(log_text) and heal_attempt < _MAX_HEAL_ATTEMPTS:
                    heal_attempt += 1
                    _await_cool()
                    _reset_before_retry(log_text)
                    with open(log_path, "a") as fh:
                        fh.write(
                            f"\n[harness] device crash ({crash}); reset + re-profile "
                            f"(heal {heal_attempt}/{_MAX_HEAL_ATTEMPTS})\n"
                        )
                    _set_aside_log()
                    continue
                raise PerfRunFailed(crash, log_path)
            evidence = marker_drop_evidence(log_text)
            if not evidence:
                break
            # EVERY MARKER OR ANOTHER ATTEMPT. A dropped marker is a missing op, and a profile
            # missing ops ranks the wrong ones; retry while attempts remain, with the knob the drop
            # evidence points at, and keep the cleanest finished attempt in case none is complete.
            _csv = _find_csv(watermark, csv_before)
            _new_best = _csv is not None and (best is None or evidence["drops"] < best["drops"])
            if _new_best:
                _copy = profiles_dir / ("run%d_raw.csv.best" % i)
                shutil.copyfile(_csv, _copy)
                best = {"drops": evidence["drops"], "csv": _copy, "log": None, "reason": evidence["reason"]}
            remedy = (
                choose_marker_drop_remedy(evidence, support_count, env.get(PERF_FLUSH_EVERY_ENV))
                if heal_attempt < _MAX_HEAL_ATTEMPTS
                else None
            )
            if remedy is None:
                partial_reason = evidence["reason"]
                if best is not None and best["drops"] < evidence["drops"]:
                    kept = best
                    partial_reason = best["reason"]
                break
            heal_attempt += 1
            with open(log_path, "a") as fh:
                fh.write(
                    f"\n[harness] {evidence['drops']} marker drop(s) at {evidence['sites']} site(s)"
                    f"{' on repeated reads' if evidence['repeated'] else ' in one read'}; "
                    + ", ".join(f"{k}={v}" for k, v in remedy.items())
                    + f"; reset + re-profile (heal {heal_attempt}/{_MAX_HEAL_ATTEMPTS})\n"
                )
            env.update(remedy)
            support_count = int(env.get(_SUPPORT_COUNT_ENV) or 0)
            _aside = _set_aside_log()
            if _new_best:
                best["log"] = _aside
            _await_cool()
            _reset_before_retry(log_text)
        wall_ms = (time.monotonic() - t_start) * 1000.0

        newest = None if kept is not None else _find_csv(watermark, csv_before)
        if newest is None and kept is None and best is not None:
            kept, partial_reason = best, best["reason"]  # the last attempt left no CSV
        if kept is not None:
            # The result is an earlier attempt: its log is the one every reader of log_path must see.
            _set_aside_log()
            if kept["log"] is not None and Path(kept["log"]).is_file():
                shutil.copyfile(kept["log"], log_path)
            with open(log_path, "a") as fh:
                fh.write(f"\n[harness] kept the cleanest finished attempt ({kept['drops']} marker drop(s))\n")
            newest = kept["csv"]
        elif newest is None:
            raise TracyRunError(
                f"no ops_perf_results_*.csv produced (checked {out_dir}, stdout, generated/profiler); log: {log_path}"
            )
        _validate_csv(newest, log_path)
        dest = profiles_dir / f"run{i}_raw.csv"
        shutil.copyfile(newest, dest)
        if best is not None:
            Path(best["csv"]).unlink(missing_ok=True)
        if partial_reason:
            try:
                (profiles_dir / f"run{i}.partial").write_text(str(partial_reason))
            except Exception:
                pass
        return dest, wall_ms

    return run_profiled


# ---------------------------------------------------------------------------
# Discovery review gate — the LEAD approves what the sub-agent gathered
# ---------------------------------------------------------------------------


class DiscoveryRejected(Exception):
    """The lead agent reviewed the discovery evidence and stopped the run."""


REVIEW_PROMPT = (
    "You are the lead optimization agent. A discovery sub-agent explored a model "
    "directory and returned the findings below (already form-validated: all "
    "paths exist, the perf case selects tests). YOUR decision: is this a sound "
    "basis to start a profiling/optimization run?\n\n"
    "Findings:\n{findings}\n\n"
    "Consider: does the end-to-end entry truly look like a full-model "
    "correctness check (not a unit test)? Is the perf test appropriate to "
    "profile? Is the extracted end-to-end PCC threshold plausible as a "
    "correctness gate (not a loose debug value)? Do the warnings change "
    "anything?\n"
    "The perf test may be AUTO-GENERATED by the harness from the specified PCC "
    "gate when the repository ships no dedicated perf test; this is a supported, "
    "expected mode. When the findings' perf_test entry is populated (even if "
    "marked auto-generated), that is the artifact that will actually be profiled "
    "— judge THAT, on the hardware this harness is currently running on. Warnings "
    "may describe OTHER, pre-existing tests in the repository that this run will "
    "NOT execute (e.g. a reduced-scope micro-benchmark that disables features, or "
    "a test written for a different accelerator). Do NOT stop merely because such "
    "an unused test exists, targets another platform, or disables features, and do "
    "NOT stop merely because no hand-written perf test was present. Base the "
    "decision on the resolved perf_test and pcc entries themselves.\n"
    "Judge ONLY the soundness of the resolved perf_test + PCC gate. Do NOT stop because the component "
    "looks already-optimized, was optimized in a prior run, is 'at terminal / at the floor', or because a "
    "re-run seems redundant or wasteful — WHETHER to (re)optimize is the operator's decision (they launched "
    "this run), NOT yours. IGNORE any memory, notes, prior-run state, or git history about earlier "
    "optimization; a freshly-reset/clean-slate component MUST still be allowed to run. Your ONLY grounds to "
    "stop are a genuine perf-test / PCC-gate SOUNDNESS blocker.\n"
    # THE DECISION ON ITS OWN LINE, not prose inside a JSON string. Asking a model for
    # {{"reasoning": <2-3 sentences>}} puts free text where a raw newline is illegal, and a long
    # enough answer eventually wraps: run 9 lost a sound verdict to "Invalid control character at
    # char 1028". A leading token cannot break that way, and the reasoning can then be any shape.
    # JSON stays accepted by the parser, because a format instruction is a request, not a guarantee.
    "Answer with the DECISION ON ITS OWN LINE, then the reasoning. Line breaks in the reasoning are "
    "fine:\n"
    "DECISION: continue|stop\n"
    "REASON: <2-3 sentences>\n"
    "Stop only for genuine soundness blockers — warnings with a sensible fallback are acceptable. "
    "(A JSON object with the same two fields is also accepted.)"
)


# The DECISION line, decorated as models decorate it, EXCLUDING the spec quoted back
# (`DECISION: continue|stop`). Shared, so the parser and the complaint below can never disagree
# about what counts as an answer -- a retry that scolds the reviewer for something the parser would
# have accepted is worse than no retry at all.
_VERDICT_TOKEN_RE = re.compile(r"^[\s>*_#-]*DECISION[\s*_]*[:=]?[\s*_]*(continue|stop)\b(?!\s*[|/])", re.I | re.M)
_VERDICT_SPEC_RE = re.compile(r"^[\s>*_#-]*DECISION[\s*_]*[:=]?[\s*_]*(?:continue|stop)\s*[|/]", re.I | re.M)


def review_verdict_complaint(raw: str) -> str:
    """Why that reply could not be read as a verdict, addressed TO the reviewer.

    A retry that just repeats the question invites the same answer. This names the specific defect
    and quotes the reply back, so the second attempt is a correction rather than a coin toss -- the
    reviewer is a language model, and a model told exactly what it got wrong generally fixes it.
    """
    text = (raw or "").strip()
    if not text:
        return "Your previous reply was EMPTY -- no text at all came back."
    _hits = {m.group(1).lower() for m in _VERDICT_TOKEN_RE.finditer(text)}
    if len(_hits) > 1:
        return (
            "Your previous reply stated BOTH decisions (%s), so it decided nothing. Pick exactly "
            "one and state it once." % ", ".join(sorted(_hits))
        )
    if _VERDICT_SPEC_RE.search(text):
        return (
            "Your previous reply quoted the FORMAT back -- a literal `DECISION: continue|stop` line "
            "with the bar in it. That is the template, not an answer. Write ONE of the two words."
        )
    if re.search(r"\b(continue|stop|proceed|reject)\b", text, re.I):
        return (
            "Your previous reply discussed the decision in prose but never put it on a `DECISION:` "
            "line, so it could not be read. The verdict must be on its OWN line, as the FIRST thing."
        )
    return "Your previous reply contained no `DECISION:` line and no JSON `decision` field."


def parse_review_verdict(text: str):
    """(decision, reasoning) from a lead-review reply, or (None, raw) when it states neither.

    THE FORMAT IS THE FIX. This asked for `{"decision": ..., "reasoning": <2-3 sentences>}` and then
    parsed it strictly -- free prose inside a JSON string, scraped out of raw stdout. A model writing
    a kilobyte of reasoning eventually presses enter mid-sentence, and a literal newline inside a
    JSON string is invalid JSON. Run 9, 2026-08-17: "Invalid control character at char 1028", a
    perfectly sound verdict discarded, and the run refused for it. The prompt has asked for that
    shape since 2026-06-27; it only needed a long enough answer to break.

    A leading token cannot break that way, because the prose is no longer inside a quoted string:

        DECISION: continue
        REASON: ...any length, any number of lines...

    JSON IS STILL ACCEPTED, with strict=False, because the reviewer is a language model and a format
    instruction is a request rather than a guarantee -- and because an older harness may be talking
    to a newer prompt or the reverse. Both shapes are read; neither is required.
    """
    import re as _re

    raw = (text or "").strip()
    if not raw:
        return None, ""
    # A model asked for a bare format still fences it about half the time; the fence is not content.
    raw = _re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", raw).strip()
    # 1. THE TOKEN FORM, anywhere in the reply -- a model often greets before it answers, and often
    # decorates: `**DECISION:** stop`, `- DECISION: stop`, `DECISION stop`. The separator and the
    # emphasis are noise; the pair of words is the signal.
    #
    # THE SPEC IS NOT A VERDICT. `DECISION: continue|stop` is the instruction quoted back, and a
    # naive match reads its first alternative as an answer -- handing an automatic "continue" to any
    # model that restates the format before answering. It is excluded explicitly.
    #
    # TWO DIFFERENT ANSWERS ARE NO ANSWER. A reply that says continue and later stop has not decided;
    # picking the first (or the last) invents a verdict from ordering. That is UNKNOWN, which the
    # caller handles, rather than a coin toss on whether to stop the run.
    _hits = [(m, m.group(1).lower()) for m in _VERDICT_TOKEN_RE.finditer(raw)]
    if _hits:
        _vals = {v for _m, v in _hits}
        if len(_vals) > 1:
            return None, raw
        m = _hits[0][0]
        why = raw[m.end() :]
        r = _re.search(r"^[\s>*_#-]*REASON(?:ING)?[\s*_]*[:=]?[\s*_]*", why, _re.I | _re.M)
        return _hits[0][1], (why[r.end() :] if r else why).strip(" \n*_#>-")
    # 2. the JSON form, tolerant of the raw newlines that broke it
    try:
        obj = json.loads(_extract_json_object(raw), strict=False)
        d = str(obj.get("decision", "")).strip().lower()
        if d in ("continue", "stop"):
            return d, str(obj.get("reasoning", "")).strip()
    except Exception:  # noqa: BLE001 -- neither shape; the caller decides what silence means
        pass
    return None, raw


def cli_lead_review_gate(
    pathmap: dict[str, Any],
    max_turns: int = 4,
) -> dict[str, Any]:
    """CC-native lead review: same go/no-go decision as lead_review_gate but via the `claude` CLI
    (no SDK, no model tier, no tools). Raises DiscoveryRejected on stop; returns the verdict on continue."""
    findings = json.dumps({k: pathmap[k] for k in ("perf_test", "pcc", "components", "summary", "warnings")}, indent=1)
    prompt = REVIEW_PROMPT.format(findings=findings)
    if os.environ.get("TT_PERF_MODULE_LEVEL", "") not in ("", "0", "false", "False"):
        prompt += (
            "\n\nMODULE-LEVEL RUN (--module-level): this is a SINGLE-COMPONENT optimization. The perf test "
            "times ONE module in isolation and the correctness gate is DELIBERATELY that module's OWN "
            "per-component PCC test (a unit-level PCC >= its target), NOT a full-model end-to-end check. A "
            "whole-pipeline / end-to-end gate is NOT expected or required here — the per-component PCC test "
            "IS the correct and sufficient correctness signal for the single module being optimized. Do NOT "
            "stop for 'the gate is only a per-component/unit test' or 'no correctness signal for the other "
            "stages'; judge ONLY whether the per-component perf test and its per-component PCC gate are sound "
            "for that one module."
        )
    env = dict(os.environ)
    for _k in ("ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN"):
        env.pop(_k, None)
    from .agent_bin import resolve_claude_bin

    # ASK AGAIN BEFORE THROWING THE RUN AWAY.
    #
    # The reviewer was asked ONCE, and an unusable answer failed the whole discovery. The retry then
    # lived only at the run level: regenerate every perf test, re-survey the model -- fifteen to
    # twenty minutes -- and only then ask a second time. Run 9, 2026-08-17, spent exactly that on a
    # reply whose only fault was a line break, and the attempt after it passed because the next
    # answer happened to fit on one line. That is luck, bought at twenty minutes.
    #
    # A reviewer that garbles one answer is not a reviewer that cannot answer, so the cheap question
    # comes first: ask again in place, seconds, nothing regenerated. Only if it will not state a
    # decision across ALL these attempts is the discovery rejected -- and that rejection still
    # regenerates and re-asks at the run level, so an unreadable reviewer is bounded twice over
    # instead of costing a rebuild per question.
    #
    # AND THE RETRY CARRIES THE COMPLAINT. Repeating an identical prompt to a model that just
    # misread it mostly buys an identical answer; naming the defect and quoting the reply back is
    # what makes the second attempt a correction. The complaint comes from the same regexes the
    # parser uses, so it can never scold the reviewer for something the parser would have accepted.
    _tries = max(1, int(os.environ.get("PERF_MCP_REVIEW_TRIES", "5") or "5"))
    _ask, decision, reasoning = prompt, None, ""
    for _attempt in range(1, _tries + 1):
        r = subprocess.run(
            [
                resolve_claude_bin(),
                "-p",
                _ask,
                "--output-format",
                "text",
                "--system-prompt",
                "You make go/no-go calls for an automated perf-optimization harness.",
            ],
            capture_output=True,
            text=True,
            timeout=600,
            env=env,
        )
        if r.returncode != 0:
            raise DiscoveryRejected(f"cc lead review (claude CLI) exit {r.returncode}: {(r.stderr or '')[-200:]}")
        # A VERDICT THAT WILL NOT PARSE IS UNKNOWN, NOT A REFUSAL, and not an approval either.
        #
        # strict=False in the parser, because the failure was never about the DECISION. Run 9:
        #
        #     lead review returned unparseable verdict:
        #     Invalid control character at: line 1 column 1029 (char 1028)
        #
        # The answer WAS json; it carried a literal newline inside a text field, which json.loads
        # rejects by default. The review may well have said continue -- nobody knew, because the
        # text went out with the exception, the supervisor restarted the run, and the retry passed
        # only because the agent happened to phrase itself without a stray newline the second time.
        #
        # "I could not read the verdict" and "the plan is rejected" are different states, and
        # conflating them turned a formatting glitch into a stopped run. So an unreadable answer is
        # neither: it is a question worth asking again. A genuine `stop` still stops, and a non-zero
        # exit above still refuses.
        decision, reasoning = parse_review_verdict(r.stdout or "")
        if decision is not None:
            break
        _why = review_verdict_complaint(r.stdout or "")
        print(
            "  [probes] lead review stated no decision (attempt %d/%d): %s%s"
            % (_attempt, _tries, _why, " Asking again." if _attempt < _tries else " Out of attempts."),
            file=sys.stderr,
            flush=True,
        )
        if _attempt == _tries:
            break
        _ask = (
            prompt
            + "\n\nYOUR PREVIOUS ANSWER COULD NOT BE READ, so the question stands unanswered.\n"
            + _why
            + "\n\nThis is what you sent (verbatim, truncated):\n"
            + (r.stdout or "").strip()[:1500]
            + "\n\nAnswer again. The FIRST line must be exactly `DECISION: continue` or `DECISION: stop` "
            "-- one word, no bar, no brackets, no emphasis, nothing before it. Put your reasoning after "
            "it on a `REASON:` line, where it may run to any length. Judge the findings themselves; do "
            "not stop merely because this is a retry."
        )
    if decision is None:
        # NO VERDICT MEANS ASK AGAIN, NOT PROCEED -- and by here, it has been asked again, with the
        # defect named each time. Continuing now would run a plan nobody approved, silently, and make
        # the gate bypassable by any reply that failed to state a decision.
        #
        # The parse is already generous -- token form and JSON, decorated or fenced, newlines and all
        # -- so a reply that survives every attempt stated nothing usable, or stated two different
        # things. Neither is approval.
        #
        # THE COST, STATED: a systematically unreadable reviewer exhausts these attempts, then the
        # supervisor's, and stops the run. That is the right outcome -- never getting a verdict is
        # not "carry on".
        raise DiscoveryRejected(
            "lead review stated no decision in %d attempts: %s (reply began: %s)"
            % (_tries, review_verdict_complaint(reasoning or ""), (reasoning or "")[:200].replace("\n", " "))
        )
    if decision == "stop":
        raise DiscoveryRejected(f"cc lead agent stopped the run: {reasoning}")
    return {"decision": decision, "reasoning": reasoning, "model": "claude-cli", "usage": None}


# ---------------------------------------------------------------------------
# Human-readable input -> test case matching (--input 128 / --input 128x128)
# ---------------------------------------------------------------------------


class InputMatchError(Exception):
    """The requested input matches zero (or several) discovered test cases."""


def match_input_to_case(user_input: str, params: list[str]) -> str:
    """Map a human input spec onto EXACTLY ONE parametrize id, else raise.

    Supported (deliberately just these two for now):
      "128"     -> sequence-length style: matches params whose embedded integer
                   tokens include 128 (S128, seq128, 128 all match; S1024 not).
      "128x128" -> image-size style: matches params containing that exact
                   normalized NxM string.
    Zero matches -> stop (the S512 lesson: never run something the user didn't
    ask for). Multiple matches -> stop and demand the raw pytest id via -k.
    """
    spec = user_input.strip().lower()
    image = re.fullmatch(r"(\d+)x(\d+)", spec)
    matched = []
    for p in params:
        if p is None:
            continue
        if image:
            if spec in p.lower():
                matched.append(p)
        else:
            if spec.isdigit() and int(spec) in [int(n) for n in re.findall(r"\d+", p)]:
                matched.append(p)
    if not matched:
        raise InputMatchError(
            f"input {user_input!r} matches NO test case. Available cases: "
            f"{[p for p in params if p]} — pick one of these dimensions, or use -k."
        )
    if len(matched) > 1:
        raise InputMatchError(f"input {user_input!r} is ambiguous — matches {matched}. Use -k with the exact case id.")
    return matched[0]


def resolve_signposts(tests_dir, default_start="start", default_end="stop"):
    """Resolve tracy start/end signpost names by scanning <model_root>/tests/.

    Scoped to tests/ ONLY (perf + pcc tests both live there). Captures the first
    arg of signpost(...) and keeps it only if it is a string literal; constant /
    expression args (e.g. signpost(WARMUP_SIGNPOST)) are skipped and surface via
    the warning. Returns {"start_signpost","end_signpost","found":[...],"warning"}.

    Fallback is the conventional "start"/"stop" even when none are found:
    tt-perf-report tolerates absent signpost names (full capture) -- the
    proven-working behavior. NEVER fall back to no-signpost (None truncates).
    """
    import re
    from pathlib import Path

    call = re.compile(r"signpost\(\s*(?:header\s*=\s*)?([^)]*)\)")
    found = []
    tdir = Path(tests_dir)
    if tdir.is_dir():
        for py in sorted(tdir.rglob("*.py")):
            try:
                text = py.read_text(errors="ignore")
            except OSError:
                continue
            for arg in call.findall(text):
                arg = arg.strip().split(",")[0].strip()
                if len(arg) >= 2 and arg[0] in "\"'" and arg[-1] == arg[0]:
                    found.append(arg[1:-1])
    found = sorted(set(found))
    warning = None
    if "start" in found and "stop" in found:
        start, end = "start", "stop"
    elif not found:
        start, end = default_start, default_end
        warning = "no tracy signposts in %s/ -- using default %r/%r (full capture)" % (tdir, start, end)
    else:
        start, end = default_start, default_end
        warning = (
            "custom signposts %s but no 'start'/'stop' -- using default %r/%r; set start_signpost/end_signpost to override"
            % (found, start, end)
        )
    return {"start_signpost": start, "end_signpost": end, "found": found, "warning": warning}


_MEM_GATE_BROKEN = [False]


def _mem_min_free_gb() -> float:
    return float(os.environ.get("PERF_MCP_MIN_FREE_MEM_GB", "20"))


def _mem_wait_s() -> float:
    return float(os.environ.get("PERF_MCP_MEM_WAIT_S", "300"))


def _mem_poll_s() -> float:
    return float(os.environ.get("PERF_MCP_MEM_POLL_S", "15"))


def available_memory_gb():
    """Free-for-new-allocations memory right now, or None if it cannot be read.

    MemAvailable, not MemFree: it already accounts for reclaimable cache/buffers the kernel would
    give back under pressure, which is what actually decides whether the next allocation succeeds
    -- MemFree alone undercounts by exactly the page cache a fresh process can evict.
    """
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except Exception:  # noqa: BLE001
        pass
    return None


def _own_pressure_cgroup_path(leaf: bool = False):
    """The cgroup directory whose memory.pressure best represents what systemd-oomd would act on
    for this process, found by walking /proc/self/cgroup -- never a hardcoded UID/session name, so
    this resolves correctly under whatever account and login mechanism this tool happens to run
    under. Prefers `user@<uid>.service`: measured on this box, that is the exact unit systemd-oomd
    killed on 2026-09-12 ("memory pressure for .../user@1000.service being 52.33% > 50.00%"). Not
    every login nests there, though -- some sessions here sit in a sibling `session-N.scope`
    instead with no `user@.service` ancestor at all -- so this falls back to the process's own
    immediate cgroup rather than reporting nothing: a leaf cgroup's own pressure still reflects
    reclaim activity THIS process is causing, even when it is not the exact unit some other kill
    policy is watching."""
    try:
        raw = Path("/proc/self/cgroup").read_text().strip()
        path = raw.split("::", 1)[-1] if "::" in raw else raw
        parts = [p for p in path.split("/") if p]
        if not parts:
            return None
        if leaf:  # this process's own cgroup: what it and its children are accounted to
            return Path("/sys/fs/cgroup").joinpath(*parts)
        for i, p in enumerate(parts):
            if re.fullmatch(r"user@\d+\.service", p):
                return Path("/sys/fs/cgroup").joinpath(*parts[: i + 1])
        return Path("/sys/fs/cgroup").joinpath(*parts)  # fallback: this process's own leaf cgroup
    except Exception:  # noqa: BLE001
        pass
    return None


def memory_pressure_percent():
    """This process's user-session memory pressure ('some avg10', as a percentage), read from the
    SAME cgroup systemd-oomd itself polices -- or None if it cannot be read (no PSI, not cgroup v2,
    no systemd user session).

    THE KILL THIS SIGNAL EXPLAINS. 2026-09-12: systemd-oomd -- a separate watchdog from the kernel's
    own OOM-killer, and invisible to a dmesg-only check -- killed an ENTIRE optimize run's tmux
    session (10 processes, including the orchestrator) because /user.slice/.../user@1000.service's
    memory pressure held above 50% for over 20s with reclaim activity. available_memory_gb() cannot
    see this coming: the box can show plenty of MemAvailable at LAUNCH and still build sustained
    pressure minutes into a run, which is exactly what a pre-launch check cannot catch.
    """
    d = _own_pressure_cgroup_path()
    if d is None:
        return None
    try:
        for line in (d / "memory.pressure").read_text().splitlines():
            if line.startswith("some "):
                for tok in line.split():
                    if tok.startswith("avg10="):
                        return float(tok.split("=", 1)[1])
    except Exception:  # noqa: BLE001
        pass
    return None


def oom_kill_count():
    """How many processes in this process's own cgroup (and below) the kernel has OOM-killed, or None.

    The kernel's own count (cgroup v2 memory.events `oom_kill`: "killed by any kind of OOM killer",
    hierarchical, so a profiled child in the same scope is counted). It is what an exit code cannot
    say: -9 is equally a reaper's SIGKILL, and a reaper never moves this number. Unreadable (no
    cgroup v2, no memory controller) -> None, and callers then decide nothing from it.
    """
    d = _own_pressure_cgroup_path(leaf=True)
    if d is None:
        return None
    try:
        for line in (d / "memory.events").read_text().splitlines():
            key, _, val = line.partition(" ")
            if key == "oom_kill":
                return int(val)
    except Exception:  # noqa: BLE001
        pass
    return None


def oom_killed_since(before) -> bool:
    """True only when both readings exist and the kernel OOM-killed something in between."""
    after = oom_kill_count()
    return before is not None and after is not None and after > before


def memory_cap_preexec_fn(margin_gb: float = None):
    """Historically returned a `preexec_fn` that capped the CHILD's own virtual address space via
    RLIMIT_AS, sized off available memory at launch. Retired on 2026-09-11: RLIMIT_AS limits total
    VIRTUAL address space, not physical use, and the device driver's own mesh-open/TLB-window setup
    needs large virtual mappings that carry no real memory pressure. On this box that cap turned a
    healthy run into a hard device-level failure (`tt_tlb_alloc failed ... error code -12`) with the
    cap on, and the identical run passed clean with PERF_MCP_DISABLE_MEM_CAP=1 -- confirmed by a
    direct A/B rerun, not inferred. Kept as a no-op (rather than deleted) so every call site that
    passes it as `preexec_fn=memory_cap_preexec_fn()` keeps working unchanged; real OOM protection is
    wait_for_memory_headroom_before_device_work (pre-launch) plus run_with_low_memory_fallback
    (post-failure retry) -- neither one touches the process's address space.
    """
    return None


_MEM_PRESSURE_WATCH_REPORT_S = 60.0
_MEM_PRESSURE_WARN_PCT = float(os.environ.get("PERF_MCP_MEM_PRESSURE_WARN_PCT", "35") or "35")


# THE DISK A PROFILE WRITES TO. A device log grows with every op of every core of every chip; a
# decode that ignored its token window wrote a 97 GB profile_log_device.csv and filled the root disk
# (Mistral-Small-4-119B-2603, 2026-10-14) -- the run died on ENOSPC, and so did every other process
# writing to that disk. Below this many free GB the profiled run is stopped instead.
_MIN_FREE_DISK_GB = float(os.environ.get("PERF_MCP_MIN_FREE_DISK_GB", "10") or "10")


def _free_disk_gb(paths) -> dict:
    """{path: free GB on its filesystem} for each path that can be measured."""
    out = {}
    for p in paths:
        try:
            out[p] = shutil.disk_usage(p).free / 1e9
        except OSError:
            continue
    return out


def disk_floor(paths) -> float:
    """The free-space floor for a run about to write to `paths`: _MIN_FREE_DISK_GB, or half of what is
    free at launch when that is less -- a disk that starts low is guarded against THIS run eating
    what is left, rather than refused outright."""
    free = _free_disk_gb(paths)
    return min([_MIN_FREE_DISK_GB] + [f / 2 for f in free.values()])


def disk_floor_breached(paths, floor_gb: float) -> str:
    """'' while every measurable path's filesystem has at least floor_gb free; otherwise why not. A path
    that cannot be measured is skipped: this guards a run, it never fails one by itself."""
    for p, free_gb in _free_disk_gb(paths).items():
        if free_gb < floor_gb:
            return "%.1f GB free on the disk holding %s, under the %.1f GB floor (PERF_MCP_MIN_FREE_DISK_GB)" % (
                free_gb,
                p,
                floor_gb,
            )
    return ""


def memory_pressure_watch_new() -> dict:
    """Fresh state for memory_pressure_watch_sample: when it last reported a crossing. Same shape
    as cc_optimize.run's _thermal_watch_new -- one state dict, sampled from a caller's own poll loop."""
    return {"last_report": 0.0}


def memory_pressure_watch_sample(state: dict, label: str = "") -> None:
    """Record sustained memory pressure WHILE a device subprocess is in flight -- the same gap
    cc_optimize.run's _thermal_watch_sample closes for heat, for the resource that killed an entire
    optimize run's session (not just one process) on 2026-09-12: systemd-oomd, invisible to a
    dmesg-only check, kills the WHOLE user-session cgroup once memory_pressure_percent() holds
    above 50% for over 20s -- a threshold available_memory_gb() cannot see coming, because it
    depends on what the process does AFTER it launches, not on conditions at launch.

    This cannot stop that kill -- freezing a process that holds the device risks a wedge, the same
    reasoning _thermal_watch_sample already documents for heat -- so, like that function, it only
    makes the risk visible in this tool's OWN log before it happens, rather than the run vanishing
    with systemd's kill as the only record.
    """
    now = time.monotonic()
    if now - float(state.get("last_report") or 0.0) < _MEM_PRESSURE_WATCH_REPORT_S:
        return
    pct = memory_pressure_percent()
    if pct is None or pct < _MEM_PRESSURE_WARN_PCT:
        return
    print(
        "  [memory-pressure-watch] %s: sustained memory pressure at %.1f%% (systemd-oomd can kill "
        "this whole session's cgroup above 50%% for >20s) -- device work in flight, cannot safely "
        "stop it" % (label or "device work", pct),
        file=sys.stderr,
        flush=True,
    )
    state["last_report"] = now


# THE STANDARD SIGNAL a model is expected to respect when its reference/golden build must shrink its
# own memory footprint -- the same shape as TT_PERF_LAYERS for depth: a name every model honours, not
# a per-model branch this tool grows. Set to "1" by run_with_low_memory_fallback on the retry after a
# capped attempt failed for exactly that reason; unset (or any other value) means build normally.
LOW_MEM_REFERENCE_ENV = "PERF_MCP_LOW_MEM_REFERENCE"

_MEMORY_FAILURE_RE = __import__("re").compile(
    r"MemoryError|std::bad_alloc|bad_alloc|Cannot allocate memory|malloc failed|out of memory",
    __import__("re").IGNORECASE,
)


def is_memory_cap_failure(output: str) -> bool:
    """Did this subprocess fail because it hit the RLIMIT_AS cap (or ran out of memory generally),
    as opposed to any other crash? Read from the SAME output every caller here already captures --
    no new channel, just a check on text that already exists."""
    return bool(output) and bool(_MEMORY_FAILURE_RE.search(output))


def _model_reference_bytes():
    """Host bytes a reference build must hold for THIS model, derived from the model's OWN parameter
    count -- never a hardcoded machine size. Returns (fp32_bytes, bf16_bytes), or (None, None) when
    the model cannot be sized.

    Source of truth: the planner's Step-1 census, written to <model_root>/perf_target_inputs.json
    and keyed to the actual checkpoint. `total_params` gives the exact figures (fp32 = params*4,
    bf16 = params*2); `weight_bytes` (the bf16 checkpoint size) is the fallback, with fp32 = 2x.
    Model root comes from PERF_MCP_MODEL_ROOT, the same variable perf_mcp already resolves."""
    root = (os.environ.get("PERF_MCP_MODEL_ROOT") or "").strip()
    if not root:
        return (None, None)
    try:
        d = json.loads((Path(root) / "perf_target_inputs.json").read_text())
    except Exception:  # noqa: BLE001
        return (None, None)
    params = d.get("total_params")
    if isinstance(params, (int, float)) and params > 0:
        return (int(params) * 4, int(params) * 2)
    wb = d.get("weight_bytes")
    if isinstance(wb, (int, float)) and wb > 0:  # bf16 checkpoint bytes; fp32 is twice
        return (int(wb) * 2, int(wb))
    return (None, None)


def _mem_safety_margin() -> float:
    """Dimensionless multiplier from a model's steady-state parameter bytes to its BUILD-PEAK host
    use: the held `self.hf` copy, the fp32 transients block-float packing makes of the experts, and
    the mesh-replication staging all land on top of the resident weights. A RATIO, not a byte count
    -- it assumes nothing about the machine and is tunable from measurement. Default 1.7 is the
    observed peak/model ratio (2026-09-21: 217 GB anon-rss / 130 GB fp32 model = 1.67)."""
    try:
        return max(1.0, float(os.environ.get("PERF_MCP_MEM_SAFETY_MARGIN", "1.7")))
    except Exception:  # noqa: BLE001
        return 1.7


def _fp32_reference_min_gb() -> float:
    """Estimated PEAK host use (GB) of a full-fp32 reference build for THIS model: parameter bytes
    at fp32 times the safety margin. COMPUTED from model size, not hardcoded. An explicit
    PERF_MCP_FP32_REFERENCE_MIN_GB still overrides (back-compat). 0.0 when the model cannot be sized
    -- there is nothing to report, and no invented number stands in for it."""
    pinned = os.environ.get("PERF_MCP_FP32_REFERENCE_MIN_GB")
    if pinned:
        try:
            return float(pinned)
        except Exception:  # noqa: BLE001
            pass
    fp32_bytes, _ = _model_reference_bytes()
    if not fp32_bytes:
        return 0.0
    return fp32_bytes / 1e9 * _mem_safety_margin()


def should_use_low_mem_reference() -> bool:
    """True when a full-fp32 reference build would not fit the memory available RIGHT NOW, so the
    build should load bf16 (half the footprint) instead.

    COMPUTED, MODEL-AGNOSTIC. The decision is the model's own fp32 peak estimate versus live
    MemAvailable -- (parameter bytes x 4 x safety-margin) > available. No fixed gigabyte threshold:
    a 3B model and a 30B model, a 128 GB box and a 1 TB box, all fall out of the same arithmetic, so
    the same available memory can say "fp32 is fine" for a small model and "drop to bf16" for a
    large one. fp32 is kept whenever it genuinely fits, so accuracy/PCC builds are never needlessly
    downgraded.

    PROACTIVE, NOT REACTIVE -- BECAUSE REACTIVE CANNOT ALWAYS FIRE. The retry this guards
    (run_with_low_memory_fallback) only helps when the subprocess FAILS CLEANLY; it cannot help when
    the kernel OOM-killer takes the whole session's cgroup, which is what happened on
    nvidia_nemotron_3_5_lightning_30b_a3b_bf16 (2026-09-12 at ~120 GB, again 2026-09-21 at ~217 GB
    once the build finally ran full-depth). Deciding before launch, from the model's real size, is
    the containment.

    Escape hatches: PERF_MCP_DISABLE_MEM_CAP=1 never intervenes; an explicit
    PERF_MCP_FP32_REFERENCE_MIN_GB is honoured as a hard GB threshold for callers that pin one.
    Returns False (do not intervene) when memory cannot be read, or when the model cannot be sized --
    there is nothing to compute from, and inventing a number is the very thing this replaces.
    """
    if os.environ.get("PERF_MCP_DISABLE_MEM_CAP") == "1":
        return False
    avail = available_memory_gb()
    if avail is None:
        return False
    pinned = os.environ.get("PERF_MCP_FP32_REFERENCE_MIN_GB")
    if pinned:  # operator pinned a hard threshold: honour it verbatim
        try:
            return avail < float(pinned)
        except Exception:  # noqa: BLE001
            pass
    fp32_bytes, _ = _model_reference_bytes()
    if not fp32_bytes:
        return False
    need_fp32_gb = fp32_bytes / 1e9 * _mem_safety_margin()
    return need_fp32_gb > avail


def run_with_low_memory_fallback(run_once, env: dict):
    """Decide BEFORE the first attempt whether the box has enough headroom to risk a full-precision
    reference build (should_use_low_mem_reference); if not, set LOW_MEM_REFERENCE_ENV=1 up front so
    the FIRST attempt already asks for the smaller footprint, not just a retry after it fails.

    Then run `run_once()`; if it still failed and the failure looks like a memory-cap hit, run it
    again with LOW_MEM_REFERENCE_ENV=1 in `env` (mutated in place, so the retry actually sees it) and
    return that second attempt instead -- the reactive backstop for whatever the proactive check's
    140 GB margin does not catch.

    THE GAP THIS CLOSES. A hard cap turns an uncontrolled whole-machine OOM into one subprocess
    failing on its own -- strictly safer, but a clean failure is still a failure, and a baseline that
    never lands is no better to the run than a crashed one. The cap tells you WHY it failed; this is
    what does something about it. It does not know HOW a model would shrink its footprint (that is
    model-specific, same as depth), so it sets one generic signal and asks the model to honour it --
    the same contract TT_PERF_LAYERS already is for depth.

    `run_once` must return an object with `.returncode` and combined output visible via `str(result)`
    containing stdout/stderr, matching subprocess.CompletedProcess -- callers pass a closure over
    their own subprocess.run(...) so this stays agnostic to each call site's exact argument shape.
    ONE retry only: a second memory-cap failure means the model does not honour the signal (or the
    box genuinely cannot fit it even at low memory), and retrying forever helps nobody.
    """
    if LOW_MEM_REFERENCE_ENV not in env and should_use_low_mem_reference():
        print(
            "  [memory-gate] %.1f GB available, below the %.1f GB fp32-reference margin -- setting "
            "%s=1 up front (ask the model to build its reference at lower precision from the start)"
            % (available_memory_gb() or 0.0, _fp32_reference_min_gb(), LOW_MEM_REFERENCE_ENV),
            file=sys.stderr,
            flush=True,
        )
        env[LOW_MEM_REFERENCE_ENV] = "1"
    result = run_once()
    out = (getattr(result, "stdout", "") or "") + (getattr(result, "stderr", "") or "")
    failed = getattr(result, "returncode", 0) not in (0, None)
    if not failed or not is_memory_cap_failure(out):
        return result
    print(
        "  [memory-gate] subprocess hit the memory cap -- retrying once with %s=1 (ask the model to "
        "build its reference at lower precision)" % LOW_MEM_REFERENCE_ENV,
        file=sys.stderr,
        flush=True,
    )
    env[LOW_MEM_REFERENCE_ENV] = "1"
    return run_once()


def wait_for_memory_headroom_before_device_work(label: str = "") -> None:
    """Refuse to add a heavy subprocess on top of a box already nearly out of memory.

    THE GAP THIS CLOSES. A device-touching subprocess can load a full model checkpoint into host
    RAM -- a per-model, per-call cost this generic launch point cannot estimate -- and on
    2026-09-11 the kernel OOM-killed device subprocesses repeatedly across TWO separate launch
    points: cc_optimize.run's own _run_device_proc (every measurement subprocess) AND
    agent.stack_survey.survey_model's direct subprocess.run call (the discovery-time model build),
    which does not go through run.py at all. The first fix covered only the first path -- the very
    next run OOM-killed at Step 6 (pipeline mapping) exactly the same way, because survey_model
    still had no gate. SHARED HERE so every current and future launch point calls the same one
    check instead of growing its own copy, or being missed the way the first attempt was.

    This cannot know how much the NEXT subprocess will need -- that is model- and call-specific --
    but it can cheaply refuse to start one when the box is already in a state no subprocess would
    survive. Same shape as the thermal gate refusing to start hot work on an already-hot board: a
    bound on the STARTING condition, not a prediction of the work itself.

    BEST-EFFORT, LIKE THE THERMAL GATE. Waits up to PERF_MCP_MEM_WAIT_S for headroom to return, then
    proceeds anyway -- a reading that cannot be taken, or a wait that times out, must not stop the
    work; a launch that still fails now fails as a plain OOM rather than a silent repeat of one.
    """
    try:
        floor = _mem_min_free_gb()
        wait_s = _mem_wait_s()
        avail = available_memory_gb()
        if avail is None or avail >= floor:
            return
        print(
            "  [memory-gate] %s: %.1f GB available, below the %.1f GB floor -- waiting (up to %.0fs)"
            % (label or "device work", avail, floor, wait_s),
            file=sys.stderr,
            flush=True,
        )
        t0 = time.time()
        while time.time() - t0 < wait_s:
            time.sleep(_mem_poll_s())
            avail = available_memory_gb()
            if avail is None or avail >= floor:
                if avail is not None:
                    print(
                        "  [memory-gate] recovered -- %.1f GB available, resuming" % avail,
                        file=sys.stderr,
                        flush=True,
                    )
                return
        print(
            "  [memory-gate] STILL %.1f GB available after %.0fs; launching anyway, the OOM killer decides"
            % (avail if avail is not None else -1.0, wait_s),
            file=sys.stderr,
            flush=True,
        )
    except Exception as exc:  # noqa: BLE001 -- a gate that cannot run must not stop the work
        _warn_mem_gate_broken(exc)


def _warn_mem_gate_broken(exc: BaseException) -> None:
    """Say ONCE that memory protection is not running, then let the work continue."""
    if _MEM_GATE_BROKEN[0]:
        return
    _MEM_GATE_BROKEN[0] = True
    print(
        "  [memory-gate] WARNING: THE MEMORY GATE CANNOT RUN (%s: %s). Device work will proceed "
        "with NO memory protection for the rest of this run." % (type(exc).__name__, str(exc)[:120]),
        file=sys.stderr,
        flush=True,
    )
