# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Mock warm before the real run, in one pytest command. Loaded by the root conftest.py when TT_METAL_MOCK_WARM=1, or
with -p tests.plugins.mock_warm_driver.

Metal picks a real or a mock cluster once per process, so the warm runs in a child process. In the real pytest
process, after collection and before the first test, the driver:
  1. writes the collected node ids to a file,
  2. captures the board for the mock in a subprocess (capture_board_snapshot.py: UMD discovery only, no Metal open,
     nothing reset or launched; it does not take /tmp/tt-device.lock, which scripts/run_safe_pytest.sh already holds),
  3. runs pytest on the files of those tests in a child process, on the captured descriptor
     (TT_METAL_MOCK_CLUSTER_DESC_PATH), with -p tests.plugins.mock_warm and the warm settings: only the collected node
     ids run (this module selects them in the child), 30 s per test (--timeout-method=signal; SHORT_TIMEOUTS and
     NOT_IN_WARM below), --assert=plain, no -x, the open-file limit raised, its junit and log in the warm directory;
     the child fills the kernel cache in one batched build at its end (tests/plugins/mock_warm.py); at the warm's
     limit it is interrupted and still builds what it queued,
  4. then lets the real tests run as usual, on the warmed cache.
The warm is best effort: a failed capture, a child that crashes or times out is logged, and the real run goes on.
The capture never falls back to default board facts: without a capture there is no warm.

Environment:
  TT_METAL_MOCK_WARM=1                 load the driver (root conftest.py); 0 turns it off also when loaded with -p
  TT_METAL_MOCK_WARM_DESCRIPTOR=<path> use this descriptor (its .snapshot.yaml beside it) instead of a capture
  TT_METAL_MOCK_WARM_DIR=<dir>         the warm directory (default: generated/mock_warm/<time>_<pid> under the rootdir)
  TT_METAL_MOCK_WARM_TIMEOUT=<s>       limit of the warm's tests (default 1200 s); then FINISH_GRACE_S for its build
Inert in a process that already runs on a mock, on a simulator, in a pytest-xdist worker, and with --collect-only.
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
# --assert=plain: a failed assert on the mock's zeros does not build a difflib report (test_to_list took 30 s each).
WARM_ARGS = [
    *("-p", "tests.plugins.mock_warm_driver", "-p", "tests.plugins.mock_warm", "-p", "no:cacheprovider"),
    *("--timeout=30", "--timeout-method=signal", "--assert=plain"),
]
# In the warm process: shorter limits for tests whose time after their ops is validation loops on the mock's
# zeros (all of test_mpwi's kernels are queued within 5 s; 30 s cost the pool group 22 min for no kernel), ...
SHORT_TIMEOUTS = {"tests/ttnn/unit_tests/operations/pool/test_mpwi.py": 5}
# ... and tests left out of the warm, by node id without parameters or by file. test_dry_run_queues_kernel_builds runs
# FinishQueuedBuilds in its body, which then builds everything queued before it, longer on fewer CPUs than any per-test
# limit allows; its one kernel builds in the real run. The mock warm's and the board snapshot's own tests run pytest or
# Metal in processes of their own, so the warm gains no kernel from them (on N300 one waited out the 30 s limit).
NOT_IN_WARM = {
    "tests/ttnn/unit_tests/base_functionality/test_dry_run.py::test_dry_run_queues_kernel_builds",
    "tests/ttnn/unit_tests/base_functionality/test_mock_warm.py",
    "tests/ttnn/unit_tests/base_functionality/test_mock_board_snapshot.py",
}
# In the warm process: the file of node ids it runs.
NODE_IDS = "TT_METAL_MOCK_WARM_NODE_IDS"
OPEN_FILES = 65536
# After the warm's limit: how long the warm process may take to build what it queued before it is killed.
FINISH_GRACE_S = 600
# How many of a failed warm's errors the job log names.
ERRORS_SHOWN = 20


def _say(config, text):
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(f"MOCK_WARM_DRIVER: {text}")
    else:
        print(f"MOCK_WARM_DRIVER: {text}", flush=True)


def _inert_reason(config):
    if os.environ.get("TT_METAL_MOCK_WARM") == "0":
        return "TT_METAL_MOCK_WARM=0"
    if os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
        return "this process already runs on a mock"
    if os.environ.get("TT_METAL_SIMULATOR"):
        return "simulator run"
    if os.environ.get("PYTEST_XDIST_WORKER"):
        return "pytest-xdist worker"
    if config.option.collectonly:
        return "--collect-only"
    return None


def _capture(config, warm_dir):
    """The descriptor the warm runs on, with its .snapshot.yaml beside it; None when there is none."""
    given = os.environ.get("TT_METAL_MOCK_WARM_DESCRIPTOR")
    if given:
        if not Path(given + ".snapshot.yaml").is_file():
            _say(config, f"no {given}.snapshot.yaml beside TT_METAL_MOCK_WARM_DESCRIPTOR: no warm")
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
            timeout=300,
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


def _raise_open_file_limit():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    wanted = OPEN_FILES if hard == resource.RLIM_INFINITY else min(OPEN_FILES, hard)
    if soft == resource.RLIM_INFINITY or soft >= wanted:
        return
    resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))


def _run_warm(config, warm_dir, ids_file, descriptor):
    env = dict(os.environ)
    env["TT_METAL_MOCK_CLUSTER_DESC_PATH"] = descriptor
    env["MOCK_WARM_TIMES"] = str(warm_dir / "mock_warm.json")
    env[NODE_IDS] = str(ids_file)
    (warm_dir / "mock_warm.json").unlink(missing_ok=True)
    for name in ("TT_VISIBLE_DEVICES", "TT_METAL_MOCK_WARM"):
        env.pop(name, None)
    # The files, not the node ids: a node id the warm process does not collect leaves that test out, not the warm.
    files = sorted({line.split("::", 1)[0] for line in ids_file.read_text().splitlines()})
    command = [sys.executable, "-m", "pytest", *files, *WARM_ARGS, f"--junitxml={warm_dir / 'junit.xml'}"]
    limit = float(os.environ.get("TT_METAL_MOCK_WARM_TIMEOUT", "1200"))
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
            preexec_fn=_raise_open_file_limit,
        )
        try:
            rc = process.wait(timeout=limit)
            ended = f"ended with rc {rc}" + ("" if rc in (0, 1) else " (crash or usage error)")
        except subprocess.TimeoutExpired:
            # Interrupt the tests, not the compilers: pytest still ends the session, and the plugin builds what the
            # tests so far queued.
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=FINISH_GRACE_S)
                ended = f"interrupted after {limit:.0f} s, then built what it had queued"
            except subprocess.TimeoutExpired:
                ended = f"timed out after {limit:.0f} s and {FINISH_GRACE_S} s more for its build"
        finally:
            # The whole warm process group, also on a timeout or an interrupt of this process.
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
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
        _say_errors(config, warm_dir / "junit.xml")


def _say_errors(config, junit):
    """The warm's failures outside test bodies (the plugin catches those in bodies): setup, teardown, collection. They
    go to the job log because the warm directory is not uploaded: it holds the board capture."""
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


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(session, config, items):
    """In the warm process: only the tests the real run collected."""
    ids_file = os.environ.get(NODE_IDS)
    if not ids_file:
        return
    wanted = set(Path(ids_file).read_text().splitlines())
    collected = [item for item in items if item.nodeid in wanted]
    selected = [
        item
        for item in collected
        if item.nodeid.split("[", 1)[0] not in NOT_IN_WARM and item.nodeid.split("::", 1)[0] not in NOT_IN_WARM
    ]
    deselected = [item for item in items if item not in selected]
    if deselected:
        config.hook.pytest_deselected(items=deselected)
    items[:] = selected
    for item in selected:
        limit = SHORT_TIMEOUTS.get(item.nodeid.split("::", 1)[0])
        if limit is not None:
            item.add_marker(pytest.mark.timeout(limit), append=False)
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
    if os.environ.get(NODE_IDS):
        return
    reason = _inert_reason(config)
    if reason is not None:
        _say(config, f"inert ({reason})")
        return
    if not session.items:
        return
    warm_dir = Path(
        os.environ.get("TT_METAL_MOCK_WARM_DIR")
        or config.rootpath / "generated" / "mock_warm" / f"{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    )
    warm_dir.mkdir(parents=True, exist_ok=True)
    ids_file = warm_dir / "node_ids.txt"
    ids_file.write_text("".join(f"{item.nodeid}\n" for item in session.items))
    _say(config, f"{len(session.items)} tests collected; warm directory {warm_dir}")
    try:
        descriptor = _capture(config, warm_dir)
        if descriptor is not None:
            _run_warm(config, warm_dir, ids_file, descriptor)
    except Exception as error:  # best effort: the real run goes on
        _say(config, f"warm failed: {error!r}")
    _say(config, "real run starts")
