# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Host-only: the distilled LTX pipeline fires a per-step event a caller can stop on, in a gen and in a warmup.

The device is simulated: a step enqueues work that finishes ``STEP_S`` after the device is free, and the
event wait advances the host clock to it. A stop request at any time must raise within one step, with no
later step left queued on the device, and with no ``on_event`` nothing changes (no event, no device wait).
"""

from __future__ import annotations

import inspect

import pytest

import ttnn
from models.tt_dit.pipelines.events import DenoiseStep, SectionStart
from models.tt_dit.pipelines.ltx import pipeline_ltx_distilled as pld
from models.tt_dit.pipelines.ltx.pipeline_ltx import LTXPipeline, takes_on_event
from models.tt_dit.pipelines.ltx.pipeline_ltx_distilled import LTXDistilledPipeline
from models.tt_dit.utils import cache

STEP_S = 2.0  # device time of one denoise step
ENQUEUE_S = 0.005  # host time to enqueue one traced step


class Stop(BaseException):
    """Like ltx-server's clean_stop.Yielded: a BaseException, so no `except Exception` swallows it."""


class _Clock:
    """Host and device clocks. A step queues STEP_S of device work; an event wait joins the host to it."""

    def __init__(self):
        self.host = 0.0
        self.device_free_at = 0.0
        self.waits = 0

    def enqueue_step(self):
        self.host += ENQUEUE_S
        self.device_free_at = max(self.device_free_at, self.host) + STEP_S

    def record_event(self, mesh_device, cq_id, device_range=None):
        return self.device_free_at

    def event_synchronize(self, done_at):
        self.waits += 1
        self.host = max(self.host, done_at)


@pytest.fixture
def clock(monkeypatch):
    c = _Clock()
    monkeypatch.setattr(ttnn, "record_event", c.record_event)
    monkeypatch.setattr(ttnn, "event_synchronize", c.event_synchronize)
    monkeypatch.setattr(ttnn, "using_distributed_env", lambda: False)
    monkeypatch.setattr(pld, "device_dispatch_off", lambda: False)
    return c


def _pipe():
    pipe = object.__new__(LTXDistilledPipeline)
    pipe.mesh_device = object()
    return pipe


def _stopper(clock, request_at, seen):
    """A clean-stop hook: raises on the first DenoiseStep or SectionStart at or after the stop request."""

    def on_event(ev):
        seen.append((clock.host, ev))
        if clock.host >= request_at and isinstance(ev, (DenoiseStep, SectionStart)):
            raise Stop(ev)

    return on_event


def _denoise(pipe, clock, steps):
    """The step loop's shape: enqueue a step's replays, then _step_done (as _denoise_no_guidance does)."""
    for i in range(steps):
        clock.enqueue_step()
        pipe._step_done(i + 1, steps, 1.0 - i / steps)


@pytest.mark.parametrize("request_at", [0.0, 0.3, 1.99, 2.0, 5.1, 9.7])
def test_gen_stops_within_one_step(clock, request_at):
    pipe = _pipe()
    seen = []
    pipe._on_event = _stopper(clock, request_at, seen)
    with pytest.raises(Stop) as stopped:
        _denoise(pipe, clock, 8)
    # The raise comes out within one step of the request, and nothing later is queued on the device.
    latency = clock.host - request_at
    assert latency <= STEP_S + ENQUEUE_S + 1e-9, latency
    assert clock.device_free_at <= clock.host + 1e-9
    assert isinstance(stopped.value.args[0], DenoiseStep)
    print(f"STOP|gen|request_at={request_at:.2f}s|latency={latency:.3f}s|step={stopped.value.args[0].step}/8")


def test_host_ran_ahead_before_this_change(clock):
    """Without the per-step wait (the old loop) a stop at the last step's enqueue left 7 steps on the device."""
    for _ in range(8):
        clock.enqueue_step()
    assert clock.device_free_at - clock.host > 7 * STEP_S - 1e-9


def test_no_callback_no_wait_no_event(clock, monkeypatch):
    monkeypatch.setattr(ttnn, "record_event", lambda *a, **k: pytest.fail("record_event without on_event"))
    pipe = _pipe()
    _denoise(pipe, clock, 8)
    assert clock.waits == 0
    # The host ran ahead exactly as before: all 8 steps queued behind one another.
    assert clock.device_free_at == pytest.approx(ENQUEUE_S + 8 * STEP_S)


def test_dispatch_off_fires_without_waiting(clock, monkeypatch):
    monkeypatch.setattr(pld, "device_dispatch_off", lambda: True)
    monkeypatch.setattr(ttnn, "record_event", lambda *a, **k: pytest.fail("wait while dispatch is off"))
    pipe = _pipe()
    seen = []
    pipe._on_event = seen.append
    _denoise(pipe, clock, 3)
    assert [e.step for e in seen] == [1, 2, 3]


def test_device_dispatch_off_tracks_build_only(monkeypatch):
    monkeypatch.setattr(cache, "set_program_build_only", lambda enabled: False)
    monkeypatch.delenv("TT_METAL_KERNEL_CAPTURE_ONLY", raising=False)
    assert not cache.device_dispatch_off()
    with cache.program_build_only(True):
        assert cache.device_dispatch_off()
        with cache.program_build_only(False):
            assert not cache.device_dispatch_off()
        assert cache.device_dispatch_off()
    assert not cache.device_dispatch_off()


def test_warmup_stops_between_steps_and_stages(clock, monkeypatch):
    """A warmup's mini-denoise runs through _warm (warm_stage). Its stage event and step events reach the
    hook, and the stop escapes warm_stage's eager fallback (which catches Exception) in both modes."""
    for build_only in (False, True):
        monkeypatch.setattr(cache, "warm_build_only_enabled", lambda b=build_only: b)
        monkeypatch.setattr(cache, "set_program_build_only", lambda enabled: False)
        monkeypatch.setattr(ttnn._ttnn.device, "set_program_build_only", lambda enabled: False, raising=False)
        pipe = _pipe()
        clock.host = clock.device_free_at = 0.0
        seen = []
        request_at = 1.0
        pipe._on_event = _stopper(clock, request_at, seen)

        def mini_denoise(steps=2):
            _denoise(pipe, clock, steps)

        mini_denoise.__name__ = "_denoise_no_guidance"
        # First stage: the request is not in yet, so its stage event passes and step 1 runs.
        with pytest.raises(Stop) as stopped:
            pipe._warm(mini_denoise)
            pipe._warm(mini_denoise)
        assert isinstance(seen[0][1], SectionStart) and seen[0][1].name == "warmup:_denoise_no_guidance"
        assert clock.host - request_at <= STEP_S + ENQUEUE_S + 1e-9
        assert clock.device_free_at <= clock.host + 1e-9
        print(f"STOP|warmup|build_only={build_only}|latency={clock.host - request_at:.3f}s|at={stopped.value.args[0]}")


def test_on_event_reaches_nested_warmup_and_is_restored():
    class P(LTXPipeline):
        def __init__(self):
            self.seen = []

        @takes_on_event
        def outer(self, *, on_event=None):
            self.inner()

        @takes_on_event
        def inner(self, *, on_event=None):
            self.seen.append(self._on_event)
            self._emit(SectionStart("warmup:x"))

    p = P()
    hook = []
    p.outer(on_event=hook.append)
    assert p.seen == [hook.append] and len(hook) == 1 and p._on_event is None
    p.outer()
    assert p.seen[-1] is None and len(hook) == 1

    def boom(ev):
        raise Stop(ev)

    # A stop raised inside the nested call still restores the caller's (absent) hook.
    with pytest.raises(Stop):
        p.outer(on_event=boom)
    assert p._on_event is None


@pytest.mark.parametrize(
    "fn",
    [
        LTXDistilledPipeline.generate,
        LTXDistilledPipeline.warmup_buffers,
        LTXPipeline.warm_shapes,
        LTXPipeline.reset_for_shape,
    ],
)
def test_signatures_take_on_event(fn):
    """ltx-server arms its clean stop only when generate()'s signature has on_event (worker._generate_takes_on_event)."""
    assert "on_event" in inspect.signature(fn).parameters


def test_step_loop_calls_step_done_every_step():
    src = inspect.getsource(LTXDistilledPipeline._denoise_no_guidance)
    loop = src[src.index("for step_idx in range(num_steps):") :]
    assert "self._step_done(step_idx + 1, num_steps, sigma)" in loop
