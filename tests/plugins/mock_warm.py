# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Mock warm: a plain pytest run on a mock cluster that fills the kernel cache for the board. Opt in with
-p tests.plugins.mock_warm (the driver, tests/plugins/mock_warm_driver.py, does this in its warm process).

On a MOCK cluster it turns the run into a cache warm:
  sessionstart     ttnn._ttnn.device.BeginDryRun(): programs queue their kernel builds instead of building
                   (tt-metalium/experimental/dry_run.hpp)
  pyfunc_call      the test function runs inside try/except: KeyboardInterrupt is raised again; any other exception
                   (failed check, error, skip, xfail) is counted by kind, its frames are cleared
                   (traceback.clear_frames) and it is NOT raised, so pytest never holds it; then gc.collect(1) at once,
                   while the body's objects are still young (a full collection is ~0.2 s per test), so the mock's
                   device memory is freed for the next test
  SIGINT           sets session.shouldstop: the tests stop after the current one (a second SIGINT stops at once)
  sessionfinish    FinishQueuedBuilds(drop_queued=False): every queued kernel build, in one batch on all CPUs (it
                   touches <report>.build_started first, so the driver lets it finish); then
                   QueuedBuildsReport, EndDryRun, and the caught counts, so that a warm's "passed" is never read as a
                   real pass
Without a mock every hook returns at once (one line says the plugin is inert), so a failing test still fails.
Mock detection: ttnn exposes no target-device type, so a mock is TT_METAL_MOCK_CLUSTER_DESC_PATH set and not empty
(the switch Metal's runtime options read, llrt/rtoptions.cpp). --mock-warm-report=<file> writes the counts and times as
JSON.
"""

import collections
import gc
import json
import os
import signal
import time
import traceback
from pathlib import Path

import pytest

MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))
_caught = collections.Counter()
_gc = {"calls": 0, "seconds": 0.0}
_body = {"seconds": 0.0, "tests": 0}


def _say(text):
    print(f"\nMOCK_WARM: {text}", flush=True)


def pytest_addoption(parser):
    parser.getgroup("mock warm").addoption(
        "--mock-warm-report", help="write the warm's counts and times to this file as JSON (on a mock)"
    )


def pytest_configure(config):
    if not MOCK:
        _say("inert (no mock cluster: TT_METAL_MOCK_CLUSTER_DESC_PATH unset); tests run as usual")


def pytest_sessionstart(session):
    if not MOCK:
        return
    import ttnn

    ttnn._ttnn.device.BeginDryRun()
    _say(f"on (mock {os.environ['TT_METAL_MOCK_CLUSTER_DESC_PATH']}): BeginDryRun; failures are caught, not reported")

    # The driver interrupts the warm at its limit. Stop after the current test instead of raising KeyboardInterrupt
    # inside it: pytest would format every argument of every frame of the test (a tensor printed in full can take
    # minutes). A second interrupt stops at once.
    def stop_after_this_test(signum, frame):
        if session.shouldstop:
            signal.default_int_handler(signum, frame)
        session.shouldstop = "interrupted at the mock warm's limit"

    signal.signal(signal.SIGINT, stop_after_this_test)


@pytest.hookimpl(wrapper=True)
def pytest_pyfunc_call(pyfuncitem):
    if not MOCK:
        return (yield)
    start = time.perf_counter()
    try:
        yield
        _caught["ran to its end"] += 1
    except KeyboardInterrupt:
        raise
    except BaseException as error:
        name = type(error).__name__
        if "Skip" in name:
            kind = "skip"
        elif "XFail" in name:
            kind = "xfail"
        elif isinstance(error, AssertionError):
            kind = "assertion"
        else:
            kind = "error"
        _caught[kind] += 1
        traceback.clear_frames(error.__traceback__)
        del error
    _body["seconds"] += time.perf_counter() - start
    _body["tests"] += 1
    t0 = time.perf_counter()
    gc.collect(1)
    _gc["seconds"] += time.perf_counter() - t0
    _gc["calls"] += 1
    return True


def pytest_sessionfinish(session, exitstatus):
    if not MOCK:
        return
    import ttnn

    device = ttnn._ttnn.device
    out = session.config.getoption("mock_warm_report")
    _say(f"batched build starts: {device.QueuedBuildsReport().get('listed')} kernel builds queued")
    if out:
        # Tells the driver the tests are over: it lets the build run to its end.
        Path(out + ".build_started").touch()
    t0 = time.time()
    built = device.FinishQueuedBuilds(drop_queued=False)
    wall = time.time() - t0
    report = device.QueuedBuildsReport()
    device.EndDryRun()
    _say(
        f"FinishQueuedBuilds(drop_queued=False) returned {built} in {wall:.1f} s; built {report.get('built')} present "
        f"{report.get('present')} failed {report.get('failed')} dropped {report.get('dropped')} listed "
        f"{report.get('listed')}; EndDryRun"
    )
    for line in report.get("failures", [])[:20]:
        _say(f"BUILD FAILED {line}")
    _say(
        f"caught in test bodies (NOT real outcomes): {dict(_caught)}; bodies {_body['tests']} in "
        f"{_body['seconds']:.1f} s; gc.collect(1) {_gc['calls']} calls {_gc['seconds']:.2f} s"
    )
    if out:
        with open(out, "w") as f:
            json.dump(
                {"caught": dict(_caught), "body": _body, "gc": _gc, "finish_s": wall, "built": built, "report": report},
                f,
            )
