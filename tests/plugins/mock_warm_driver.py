# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Mock warm before the real run, in one pytest command. Opt in with -p tests.plugins.mock_warm_driver (in CI, through
PYTEST_ADDOPTS for the legs that set mock_warm: true); without it nothing of this runs.

Metal picks a real or a mock cluster once per process, so the warm runs in a child process. In the real pytest
process, after collection and before the first test, the driver:
  1. writes the collected node ids to a file,
  2. captures the board for the mock in a subprocess (capture_board_snapshot.py: UMD discovery only, no Metal open,
     nothing reset or launched; it does not take /tmp/tt-device.lock, which scripts/run_safe_pytest.sh already holds),
  3. runs pytest on the files of those tests in a child process, on the captured descriptor
     (TT_METAL_MOCK_CLUSTER_DESC_PATH), with -p tests.plugins.mock_warm and the warm settings: only the collected node
     ids run (this module selects them in the child), 30 s per test (--timeout-method=signal), --assert=plain, no -x,
     the open-file limit raised, its junit and log in the warm directory; a test marked
     @pytest.mark.mock_warm(timeout=<s>) gets its own limit, one marked mock_warm(skip=True) is left out;
     the child fills the kernel cache in one batched build at its end (tests/plugins/mock_warm.py); at the warm's
     limit it is interrupted and still builds what it queued,
  4. then lets the real tests run as usual, on the warmed cache.
The warm is best effort: a failed capture, a child that crashes or times out is logged, and the real run goes on.
The capture never falls back to default board facts: without a capture there is no warm.

Options:
  --mock-warm-descriptor=<path>  use this descriptor (its .snapshot.yaml beside it) instead of a capture
  --mock-warm-dir=<dir>          the warm directory (default: generated/mock_warm/<time>_<pid> under the rootdir)
  --mock-warm-timeout=<s>        limit of capture and the warm's tests (default 1200 s); its batched build runs to its end,
                                 unless it is stuck; tests that do not stop within STOP_GRACE_S are killed
  --mock-warm-job-timeout=<min>  the CI job's own timeout: without --mock-warm-timeout the limit is a third of it
Inert in a process that already runs on a mock, on a simulator or Emule, in a pytest-xdist worker, and with --collect-only.
"""

import json
import os
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path
from xml.etree import ElementTree

import pytest

CAPTURE_TOOL = Path(__file__).with_name("capture_board_snapshot.py")
DEFAULT_TEST_LIMIT_S = 30
# --assert=plain: a failed assert on the mock's zeros does not build a difflib report (test_to_list took 30 s each).
WARM_ARGS = [
    *("-p", "tests.plugins.mock_warm_driver", "-p", "tests.plugins.mock_warm", "-p", "no:cacheprovider"),
    *(f"--timeout={DEFAULT_TEST_LIMIT_S}", "--timeout-method=signal", "--assert=plain"),
]
OPEN_FILES = 65536
# The warm's limit when neither --mock-warm-timeout nor --mock-warm-job-timeout is given.
DEFAULT_LIMIT_S = 1200
# After the warm's limit: how long its tests may take to stop (the plugin then starts the batched build, which is let
# run to its end: the real run would build those kernels itself). A warm whose tests do not stop is killed.
STOP_GRACE_S = 120
# A batched build is stuck, and killed, when no kernel ends for this long (pytest.ini gives a test the same). Its total
# time has no limit: a healthy one took 1848 s for 17058 kernels.
STUCK_BUILD_S = 300
# How many of a failed warm's errors the job log names.
ERRORS_SHOWN = 20


def _say(config, text):
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(f"MOCK_WARM_DRIVER: {text}")
    else:
        print(f"MOCK_WARM_DRIVER: {text}", flush=True)


def pytest_addoption(parser):
    group = parser.getgroup("mock warm", "kernel cache warm on a mock before the real run")
    group.addoption("--mock-warm-descriptor", help="descriptor to warm on (its .snapshot.yaml beside it), no capture")
    group.addoption("--mock-warm-dir", help="the warm directory (default generated/mock_warm/<time>_<pid>)")
    group.addoption("--mock-warm-timeout", type=float, help="limit of capture and the warm's tests, s (default 1200 s)")
    group.addoption(
        "--mock-warm-job-timeout",
        type=float,
        help="the CI job's own timeout, min: the warm's limit is then a third of it (--mock-warm-timeout wins)",
    )
    # Passed by the driver to its warm process, which runs only these tests.
    group.addoption("--mock-warm-node-ids", help="(set by the driver) file of the node ids the warm process runs")


def _inert_reason(config):
    if "TT_METAL_SIMULATOR" in os.environ:
        return "simulator run"
    if "TT_METAL_EMULE_MODE" in os.environ:
        return "Emule run"
    if os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
        return "this process already runs on a mock"
    if os.environ.get("PYTEST_XDIST_WORKER"):
        return "pytest-xdist worker"
    if config.option.collectonly:
        return "--collect-only"
    return None


def _capture(config, warm_dir):
    """The descriptor the warm runs on, with its .snapshot.yaml beside it; None when there is none."""
    given = config.getoption("mock_warm_descriptor")
    if given:
        if not Path(given + ".snapshot.yaml").is_file():
            _say(config, f"no {given}.snapshot.yaml beside --mock-warm-descriptor: no warm")
            return None
        _say(config, f"descriptor given: {given} (no capture)")
        return given
    out = warm_dir / "board"
    t0 = time.time()
    try:
        result = subprocess.run(
            [sys.executable, str(CAPTURE_TOOL), "--out", str(out), "--name", "captured"],
            capture_output=True,
            text=True,
            timeout=min(300, _warm_limit(config)),
        )
    except (OSError, subprocess.SubprocessError) as error:
        _say(config, f"board capture failed ({error!r}): no warm")
        return None
    (warm_dir / "capture.log").write_text(result.stdout + result.stderr)
    descriptor = out / "captured.yaml"
    if result.returncode != 0 or not Path(str(descriptor) + ".snapshot.yaml").is_file():
        _say(config, f"board capture failed (rc {result.returncode}, log {warm_dir / 'capture.log'}): no warm")
        return None
    _say(config, f"board captured in {time.time() - t0:.1f} s: {descriptor}")
    return str(descriptor)


def _warm_limit(config):
    """The warm's limit in seconds: --mock-warm-timeout; else a third of --mock-warm-job-timeout, so the real run keeps
    two thirds of the job (a plain run of an L2 job takes a median 47% of its timeout, at most 91%); else 1200 s."""
    if config.getoption("mock_warm_timeout") is not None:
        return config.getoption("mock_warm_timeout")
    if config.getoption("mock_warm_job_timeout") is not None:
        return config.getoption("mock_warm_job_timeout") * 60 / 3
    return DEFAULT_LIMIT_S


def _build_started(process, marker, seconds):
    """Whether, within `seconds`, the warm process starts its batched build (the plugin touches `marker`) or ends."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if marker.exists() or process.poll() is not None:
            return True
        time.sleep(1)
    return marker.exists() or process.poll() is not None


def _build_ended(process, marker):
    """Waits for the batched build and the end of its process. False when it is stuck: the plugin touches `marker`
    whenever kernels ended, and that did not happen for STUCK_BUILD_S."""
    progress, since = None, time.monotonic()
    while process.poll() is None:
        latest = marker.stat().st_mtime_ns if marker.exists() else None
        if latest != progress:
            progress, since = latest, time.monotonic()
        elif time.monotonic() - since > STUCK_BUILD_S:
            return False
        time.sleep(1)
    return True


def _raise_open_file_limit():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    wanted = OPEN_FILES if hard == resource.RLIM_INFINITY else min(OPEN_FILES, hard)
    if soft == resource.RLIM_INFINITY or soft >= wanted:
        return
    resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))


def pytest_configure(config):
    if config.getoption("mock_warm_node_ids"):  # only in the warm process
        _raise_open_file_limit()


def _run_warm(config, warm_dir, ids_file, descriptor, limit):
    env = dict(os.environ)
    env["TT_METAL_MOCK_CLUSTER_DESC_PATH"] = descriptor
    for key in (
        "TT_METAL_SIMULATOR",
        "TT_METAL_EMULE_MODE",
        "TT_METAL_EMULE_SOC_DESC_PATH",
        "TT_METAL_VISIBLE_DEVICES",
        "TT_VISIBLE_DEVICES",
    ):
        env.pop(key, None)
    (warm_dir / "mock_warm.json").unlink(missing_ok=True)
    build_started = warm_dir / "mock_warm.json.build_started"
    build_started.unlink(missing_ok=True)
    # The files, not the node ids: a node id the warm process does not collect leaves that test out, not the warm.
    files = sorted({line.split("::", 1)[0] for line in ids_file.read_text().splitlines()})
    command = [sys.executable, "-m", "pytest", *files, *WARM_ARGS, f"--junitxml={warm_dir / 'junit.xml'}"]
    command += [f"--mock-warm-node-ids={ids_file}", f"--mock-warm-report={warm_dir / 'mock_warm.json'}"]
    _say(config, f"warm on the mock: {' '.join(command)}; log {warm_dir / 'warm.log'}; limit {limit:.0f} s")
    t0 = time.time()
    with open(warm_dir / "warm.log", "w") as log:
        process = subprocess.Popen(
            command,
            cwd=str(config.rootpath),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            rc = process.wait(timeout=limit)
            ended = f"ended with rc {rc}" + ("" if rc in (0, 1) else " (crash or usage error)")
        except subprocess.TimeoutExpired:
            # Interrupt the tests, not the compilers: the plugin stops after the current test and builds what the
            # tests so far queued.
            process.send_signal(signal.SIGINT)
            if _build_started(process, build_started, STOP_GRACE_S):
                if _build_ended(process, build_started):
                    ended = f"interrupted after {limit:.0f} s, then built what it had queued"
                else:
                    ended = f"interrupted after {limit:.0f} s; its build ended no kernel for {STUCK_BUILD_S} s: killed"
            else:
                ended = f"interrupted after {limit:.0f} s; its tests did not stop within {STOP_GRACE_S} s: killed"
        finally:
            # The whole warm process group, always: its compilers can outlive a warm that crashed.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
    summary = ""
    try:
        times = json.loads((warm_dir / "mock_warm.json").read_text())
        report = times.get("report", {})
        summary = (
            f"; kernels built {report.get('built')} present {report.get('present')} failed {report.get('failed')} "
            f"dropped {report.get('dropped')} in {times.get('finish_s', 0.0):.1f} s; caught in bodies (not outcomes) "
            f"{times.get('caught')}"
        )
    except (OSError, ValueError):
        summary = "; no warm summary (the batched build did not run)"
    _say(config, f"warm {ended} in {time.time() - t0:.1f} s{summary}")
    if process.returncode != 0:
        _say_errors(config, warm_dir)


def _say_errors(config, warm_dir):
    """The warm's failures outside test bodies (the plugin catches those in bodies): setup, teardown, collection. They
    go to the job log because the warm directory is not uploaded: it holds the board capture. In CI the repo conftest
    adds a timestamp to the junit's name, so the newest junit*.xml in the warm directory is read."""
    junits = sorted(warm_dir.glob("junit*.xml"), key=lambda path: path.stat().st_mtime)
    junit = junits[-1] if junits else warm_dir / "junit.xml"
    try:
        cases = ElementTree.parse(junit).getroot().iter("testcase")
    except (OSError, ElementTree.ParseError) as error:
        _say(config, f"no warm junit to name its errors ({error!r})")
        return
    errors = []
    for case in cases:
        for outcome in case:
            if outcome.tag in ("error", "failure"):
                message = (outcome.get("message") or outcome.text or "").strip().splitlines()
                name = f"{case.get('classname', '')}::{case.get('name', '')}"
                errors.append(f"{outcome.tag} {name}: {message[0][:200] if message else ''}")
    for line in errors[:ERRORS_SHOWN]:
        _say(config, f"warm {line}")
    if len(errors) > ERRORS_SHOWN:
        _say(config, f"warm: {len(errors) - ERRORS_SHOWN} more in {junit}")


def _warm_mark(item):
    """The keyword arguments of the test's mock_warm marker (pytest.ini), {} without one."""
    mark = item.get_closest_marker("mock_warm")
    return mark.kwargs if mark is not None else {}


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(session, config, items):
    """In the warm process: only the tests the real run collected."""
    ids_file = config.getoption("mock_warm_node_ids")
    if not ids_file:
        return
    wanted = set(Path(ids_file).read_text().splitlines())
    collected = [item for item in items if item.nodeid in wanted]
    selected = [item for item in collected if not _warm_mark(item).get("skip", False)]
    selected_set = set(selected)
    deselected = [item for item in items if item not in selected_set]
    if deselected:
        config.hook.pytest_deselected(items=deselected)
    items[:] = selected
    for item in selected:
        # A test's real-run timeout marker overrides CLI settings. Replace it for discovery, including thread mode,
        # which would kill the child before its queued builds can run.
        limit = _warm_mark(item).get("timeout", DEFAULT_TEST_LIMIT_S)
        item.add_marker(pytest.mark.timeout(limit, method="signal"), append=False)
    missing = len(wanted) - len(collected)
    left_out = len(collected) - len(selected)
    _say(
        config,
        f"the warm runs {len(selected)} of the real run's {len(wanted)} tests; {missing} not collected here, "
        f"{left_out} left out of the warm",
    )


@pytest.hookimpl(trylast=True)
def pytest_collection_finish(session):
    config = session.config
    if config.getoption("mock_warm_node_ids"):
        return
    reason = _inert_reason(config)
    if reason is not None:
        _say(config, f"inert ({reason})")
        return
    if not session.items:
        return
    warm_dir = Path(
        config.getoption("mock_warm_dir")
        or config.rootpath / "generated" / "mock_warm" / f"{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    )
    try:
        deadline = time.monotonic() + _warm_limit(config)
        warm_dir.mkdir(parents=True, exist_ok=True)
        ids_file = warm_dir / "node_ids.txt"
        ids_file.write_text("".join(f"{item.nodeid}\n" for item in session.items))
        _say(config, f"{len(session.items)} tests collected; warm directory {warm_dir}")
        descriptor = _capture(config, warm_dir)
        if descriptor is not None:
            remaining = deadline - time.monotonic()
            if remaining > 0:
                _run_warm(config, warm_dir, ids_file, descriptor, remaining)
            else:
                _say(config, "capture used the warm's time budget: no warm")
    except Exception as error:  # best effort: the real run goes on
        _say(config, f"warm failed: {error!r}")
    _say(config, "real run starts")
