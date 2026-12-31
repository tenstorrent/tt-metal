# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Mock warm: a plain pytest run on a mock cluster that fills the kernel cache for the board. Opt in with
-p tests.plugins.mock_warm (the driver, tests/plugins/mock_warm_driver.py, does this in its warm process).

On a MOCK cluster it turns the run into a cache warm:
  sessionstart     ttnn._ttnn.device.BeginDryRun(): programs queue their kernel builds instead of building
                   (tt_metal/api/internal/dry_run.hpp), and ttnn.from_torch onto the mock skips converting the
                   data (ttnn/core/tensor/py_to_tt_tensor.cpp); torch's random data functions return zeros
                   (_zero_random_inputs) and its heavy math is not computed (_skip_torch_math)
  pyfunc_call      the test function runs inside try/except: KeyboardInterrupt, SystemExit and pytest.exit are raised
                   again; any other exception
                   (failed check, error, skip, xfail) is counted by kind, its frames are cleared
                   (traceback.clear_frames) and it is NOT raised, so pytest never holds it; then gc.collect(1) at once,
                   while the body's objects are still young (a full collection is ~0.2 s per test), so the mock's
                   device memory is freed for the next test
  SIGINT           sets session.shouldstop: the tests stop after the current one (a second SIGINT stops at once)
  sessionfinish    FinishQueuedBuilds(drop_queued=False): every queued kernel build, in one batch on all CPUs (it
                   touches <report>.build_started first and whenever kernels ended, so the driver lets it finish and
                   can tell a stuck build); then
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
import threading
import time
import traceback
import warnings
from pathlib import Path

import pytest

MOCK = (
    bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))
    and "TT_METAL_SIMULATOR" not in os.environ
    and "TT_METAL_EMULE_MODE" not in os.environ
)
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
        _say("inert (not a mock-only process); tests run as usual")


def _zero_random_inputs():
    """Random test data is zeros on the mock: a mock never reads it, and generating it costs host time only. Indices,
    positions and page tables (randint, randperm, ...) stay random: they can decide which programs run. The ttnn tracer
    restores torch's creation functions after each test (tests/ttnn/conftest.py), so its saved copies are zeros too."""
    import torch

    def zeros(*size, generator=None, **kw):
        return torch.zeros(*size, **kw)

    def zeros_like(x, *args, generator=None, **kw):
        return torch.zeros_like(x, *args, **kw)

    def bernoulli(x, *args, generator=None, out=None, **kw):
        return out.zero_() if out is not None else torch.zeros_like(x)

    real_normal = torch.normal

    def normal(*args, generator=None, **kw):
        size = kw.pop("size", args[2] if len(args) > 2 else None)
        if size is not None and "out" not in kw:
            return torch.zeros(size, dtype=kw.get("dtype"), device=kw.get("device"))
        tensors = [t for t in args[:2] if isinstance(t, torch.Tensor)]
        if size is None and tensors and not kw:
            return torch.zeros(torch.broadcast_shapes(*(t.shape for t in tensors)), dtype=tensors[0].dtype)
        return real_normal(*args, generator=generator, **kw)

    _zeros.update(randn=zeros, rand=zeros, randn_like=zeros_like, rand_like=zeros_like, normal=normal)
    _zeros["bernoulli"] = bernoulli
    torch.Tensor.normal_ = torch.Tensor.uniform_ = lambda self, *args, **kw: self.zero_()
    try:
        import ttnn.torch_tracer as tracer

        for i, name in enumerate(tracer.TORCH_CREATION_OPERATION_NAMES):
            if name in _zeros:
                tracer.TORCH_CREATION_OPERATIONS[i] = _zeros[name]
    except (ImportError, AttributeError):
        pass
    _apply_zeros()


_zeros = {}


def _apply_zeros():
    import torch

    for name, function in _zeros.items():
        setattr(torch, name, function)


# With allclose, the torch ops the nightly and sanity op tests spend most time in. torch.matmul, einsum and the conv
# functions end in one of these. More ops would save little: the rest is cheap ops called often.
_TORCH_MATH = ("bmm", "convolution", "mm", "_safe_softmax", "_scaled_dot_product_flash_attention_for_cpu")


def _skip_torch_math():
    """Torch's heavy math returns zeros of the right shape and dtype, and allclose returns True: a mock runs no op, so
    there is nothing to compare. This replaces their CPU kernels in this process only. Each shape comes from the op
    itself on the meta device, so wrong arguments still raise."""
    global _torch_math
    import torch
    from torch.utils._pytree import tree_map_only

    def shape_only(op):
        def run(*args, **kwargs):
            args, kwargs = tree_map_only(torch.Tensor, lambda t: t.to("meta"), (args, kwargs))
            return tree_map_only(torch.Tensor, lambda t: torch.zeros(t.shape, dtype=t.dtype), op(*args, **kwargs))

        return run

    _torch_math = torch.library.Library("aten", "IMPL")  # the replacements last as long as this object
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # torch warns that a kernel is replaced
        _torch_math.impl("allclose", lambda *args, **kwargs: True, "CPU")
        for name in _TORCH_MATH:
            _torch_math.impl(name, shape_only(getattr(torch.ops.aten, name).default), "CPU")


def pytest_sessionstart(session):
    if not MOCK:
        return
    import ttnn

    _zero_random_inputs()
    _skip_torch_math()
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
    _apply_zeros()
    start = time.perf_counter()
    try:
        yield
        _caught["ran to its end"] += 1
    except (KeyboardInterrupt, SystemExit, pytest.exit.Exception):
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


def _touch_on_progress(device, marker, done, interval=5):
    """Until `done` is set: touches `marker` whenever queued kernel builds ended since the last look. With the remote
    compile server on, builds are counted only when their whole batch is back, so there it is touched every time."""
    remote = os.environ.get("TT_METAL_JIT_SERVER_ENABLE") == "1"
    ended = 0
    while not done.wait(interval):
        report = device.QueuedBuildsReport()
        now = report["built"] + report["present"] + report["failed"]
        if remote or now != ended:
            ended = now
            marker.touch()


def pytest_sessionfinish(session, exitstatus):
    if not MOCK:
        return
    import ttnn

    device = ttnn._ttnn.device
    out = session.config.getoption("mock_warm_report")
    _say(f"batched build starts: {device.QueuedBuildsReport().get('listed')} kernel builds queued")
    done = threading.Event()
    if out:
        # Tells the driver the tests are over: it lets the build run to its end, as long as kernels keep ending.
        marker = Path(out + ".build_started")
        marker.touch()
        threading.Thread(target=_touch_on_progress, args=(device, marker, done), daemon=True).start()
    t0 = time.time()
    built = device.FinishQueuedBuilds(drop_queued=False)
    wall = time.time() - t0
    done.set()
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
