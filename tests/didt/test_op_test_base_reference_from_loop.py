# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""OpTestBase.reference_from_loop: the reference is the first loop run at each VF point, after its AICLK/VDD are set.
OpTestBase.holds_results: a test that keeps every run's results until a check reads them has every run judged, at the
point it ran at.

No device: ttnn, the op and the AICLK controller are faked.
"""

from types import SimpleNamespace

import pytest
import torch

import tt_py_test_utils_common.op_test_base as otb

FAKE_TTNN = SimpleNamespace(
    to_torch=lambda t: t,
    get_device_tensors=lambda ts: ts,
    device=SimpleNamespace(synchronize_device=lambda d: None),
    BufferType=SimpleNamespace(L1="L1"),
)


class Out:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return [torch.tensor([float(v)]) for v in self.values]

    def deallocate(self, force):
        pass


class FakeClock:
    """Records which op count each force happened at; never touches hardware."""

    def __init__(self, op):
        self.op, self.vdd_forced, self.forced_at = op, False, []

    def set_clock(self, mhz):
        self.forced_at.append(("clock", mhz, self.op.ops))
        return {d: (mhz, 700) for d in self.op.vf_devices}

    def set_vdd(self, targets):
        self.vdd_forced = True
        self.forced_at.append(("vdd", sorted(targets.values()), self.op.ops))
        return dict(targets)

    def release_vdd(self):
        self.vdd_forced = False
        return {}

    def start_step_sampling(self):
        pass

    def stop_step_sampling(self):
        return {}

    def therm_trips(self):
        return {}


class FakeOp(otb.OpTestBase):
    """Two devices; outputs(run) gives each device's output value at a run, bad(values) flags outputs on their own."""

    def __init__(self, outputs, loop_count=6, interval=2, from_loop=True, sweep=None, bad=None):
        self.device_ids = [16, 25]
        self.activation = otb.OpParameter((2,), None, None, SimpleNamespace(buffer_type="DRAM"))
        self.arguments = []
        self.loop_count = loop_count
        self.determinism_check_enabled = True
        self.determinism_check_interval = interval
        self.reference_from_loop = from_loop
        self.determinism_activations = 1
        self.outputs, self.bad, self.ops, self.nd = outputs, bad, 0, None
        self.steps = None  # the sweep steps (checks, nd per device) as the summary gets them
        if sweep:
            freqs, offsets, iterations = sweep
            self.vf_sweep_freqs, self.vdd_offsets, self.sweep_iterations = freqs, offsets, iterations
            self.vf_steps = [(m, o) for m in freqs for o in offsets]
            self.vf_devices = [25]
            self.loop_count = len(self.vf_steps) * iterations

    def generate_tt_activations_from_torch(self, t):
        return t

    def convert_activations_to_memory_config(self, a):
        return a

    def run_device_operation(self):
        values = self.outputs(self.ops)
        self.ops += 1
        return Out(values)

    def output_failures(self, outputs):
        return None if self.bad is None else [self.bad(float(o)) for o in outputs]

    def get_device(self, device_idx):
        return None

    def log_nd_core_summary(self, num_checks, nd_checks_per_device):
        self.nd = nd_checks_per_device

    def _log_sweep_summary(self, sweep_steps, therm_trips):
        self.steps = sweep_steps

    def run(self, clock=None):
        self._init_nd_state()
        self._run_op_test(clock)


@pytest.fixture(autouse=True)
def fake_ttnn(monkeypatch):
    monkeypatch.setattr(otb, "ttnn", FAKE_TTNN)
    monkeypatch.delenv("DIDT_MIN_LOOP_SECONDS", raising=False)


def test_no_reference_runs_before_the_loop():
    t = FakeOp(lambda run: (1, 1), loop_count=6)
    t.run()
    assert t.ops == 6 and t.nd == {16: 0, 25: 0}  # the loop's first run is the reference: no extra runs


def test_the_default_path_still_takes_its_references_before_the_loop():
    t = FakeOp(lambda run: (1, 1), loop_count=6, from_loop=False)
    t.run()
    assert t.ops == 1 + 6  # one reference run per activation (determinism_activations = 1 here)


def test_a_later_change_is_caught_against_the_first_run(expect_error):
    t = FakeOp(lambda run: (1, 2 if run >= 4 else 1), loop_count=6)
    with expect_error(AssertionError, ""):  # the ND verdict is a bare assert
        t.run()
    assert t.nd == {16: 0, 25: 1}  # checks at runs 0 (reference), 2, 4: device 25 changed at run 4


def test_each_sweep_point_takes_its_own_reference_after_its_clock_and_vdd_are_set():
    # Output differs between points but not within one: one reference per point means no failure
    t = FakeOp(lambda run: (run // 4, run // 4), interval=2, sweep=([800, 1350], [0, 50], 4))
    clock = FakeClock(t)
    t.run(clock)
    assert t.ops == 16 and t.nd == {16: 0, 25: 0}
    # Every point's clock / VDD were forced before its first run (op counts 0, 4, 8, 12): no reference phase first
    assert [(kind, at) for kind, _, at in clock.forced_at] == [
        ("clock", 0),
        ("vdd", 4),
        ("clock", 8),
        ("vdd", 12),
    ]
    # No self-check (output_failures is None): the reference run is not a check, so 1 per point (run 2 of 0..3)
    assert [s["checks"] for s in t.steps] == [1, 1, 1, 1]


def test_a_self_checked_first_run_counts_as_a_check():
    t = FakeOp(lambda run: (0, 0), sweep=([800], [0, 50], 4), bad=lambda v: False)
    t.run(FakeClock(t))
    assert [s["checks"] for s in t.steps] == [2, 2]


def test_a_bad_first_run_counts_at_its_own_point(expect_error):
    # Device 25's first run at the second point (run 4) fails its own check
    t = FakeOp(lambda run: (0, 9 if run == 4 else 0), sweep=([800], [0, 50], 4), bad=lambda v: v == 9)
    with expect_error(AssertionError, ""):  # the ND verdict is a bare assert
        t.run(FakeClock(t))
    # Counted once: run 6 (clean) becomes device 25's reference instead of mismatching the bad first run
    assert [s["nd"] for s in t.steps] == [[0, 0], [0, 1]]


def test_a_retaken_reference_still_catches_a_later_change(expect_error):
    # Bad first run (run 0), clean reference retaken at run 2, then a silent change at run 6 (passes its own check)
    t = FakeOp(lambda run: (0, {0: 9, 6: 5}.get(run, 0)), interval=2, sweep=([800], [0], 8), bad=lambda v: v == 9)
    with expect_error(AssertionError, ""):  # the ND verdict is a bare assert
        t.run(FakeClock(t))
    assert t.steps[0]["nd"] == [0, 2]


def test_a_hang_in_a_points_first_run_comes_after_that_point_is_applied(expect_error):
    def outputs(run):
        if run == 4:
            raise RuntimeError("MMIO per-op timeout")  # the second point's first launch
        return (0, 0)

    t = FakeOp(outputs, sweep=([800], [0, 50], 4))
    clock = FakeClock(t)
    with expect_error(RuntimeError, "MMIO per-op timeout"):
        t.run(clock)
    assert clock.forced_at[-1][0] == "vdd" and clock.forced_at[-1][2] == 4  # +50 mV set before the launch that hung


class HoldingOp(FakeOp):
    """Keeps each device's failures from every run until a check reads them, as the NOC integrity test latches its
    result records; failing[o] holds the runs that fail on device o."""

    holds_results = True

    def __init__(self, failing, **kwargs):
        super().__init__(lambda run: (0, 0), bad=lambda v: v != 0, **kwargs)
        self.failing, self.held, self.read_after, self.num_checks = failing, [0, 0], [], None

    def run_device_operation(self):
        self.held = [1 if self.ops in runs else h for runs, h in zip(self.failing, self.held)]
        self.ops += 1
        return None

    def read_outputs(self, out, pool):
        self.read_after.append(self.ops - 1)  # the run each check follows
        outputs, self.held = [torch.tensor([float(h)]) for h in self.held], [0, 0]
        return outputs

    def release_output(self, out):
        pass

    def log_nd_core_summary(self, num_checks, nd_checks_per_device):
        self.num_checks, self.nd = num_checks, nd_checks_per_device


def test_held_results_of_the_last_runs_are_judged(expect_error):
    # The deployed NOC screen: 20 runs, a check every 5. Run 19 failing on device 25 used to wait for a check that
    # never came (checks at 0, 5, 10 and 15 only).
    t = HoldingOp([set(), {19}], loop_count=20, interval=5)
    with expect_error(AssertionError, ""):  # the ND verdict is a bare assert
        t.run()
    assert t.read_after == [0, 5, 10, 15, 19] and t.num_checks == 5
    assert t.nd == {16: 0, 25: 1}


def test_without_holds_results_the_tail_is_never_read():
    t = HoldingOp([set(), {19}], loop_count=20, interval=5)
    t.holds_results = False
    t.run()  # passes: the failure is never read
    assert t.read_after == [0, 5, 10, 15] and t.num_checks == 4 and t.nd == {16: 0, 25: 0}


def test_held_results_are_judged_at_the_point_they_ran_at(expect_error):
    # Run 3 is the last run at 800 MHz: judged there, not at 1350 MHz's first check (run 4)
    t = HoldingOp([set(), {3}], interval=2, sweep=([800, 1350], [0], 4))
    with expect_error(AssertionError, ""):  # the ND verdict is a bare assert
        t.run(FakeClock(t))
    assert t.read_after == [0, 2, 3, 4, 6, 7]
    assert [(s["mhz"], s["nd"], s["checks"]) for s in t.steps] == [(800, [0, 1], 3), (1350, [0, 0], 3)]


def test_a_time_bound_loop_judges_its_last_run(monkeypatch, expect_error):
    # DIDT_MIN_LOOP_SECONDS keeps the loop going past loop_count: its last run is only known after it ran
    now = [0.0]
    monkeypatch.setattr(otb, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setenv("DIDT_MIN_LOOP_SECONDS", "5.5")

    class Timed(HoldingOp):
        def run_device_operation(self):
            now[0] += 1.0  # one second per run: runs 0-5 start before 5.5 s
            return super().run_device_operation()

    t = Timed([set(), {5}], loop_count=2, interval=2)
    with expect_error(AssertionError, ""):  # the ND verdict is a bare assert
        t.run()
    assert t.ops == 6 and t.read_after == [0, 2, 4, 5] and t.nd == {16: 0, 25: 1}


class ReleasingClock(FakeClock):
    def __init__(self, op):
        super().__init__(op)
        self.released = 0

    def release(self):
        self.released += 1


def test_stop_vf_sweep_reports_the_points_that_ran_and_releases_once():
    t = HoldingOp([set(), set()], interval=2, sweep=([800, 1350], [0], 4))
    clock = ReleasingClock(t)
    t._init_nd_state()
    t._vf_clock, t._sweep_steps = clock, [{"mhz": 800, "offset": 0, "checks": 1, "nd": [0, 0]}]
    t.stop_vf_sweep()
    t.stop_vf_sweep()  # a wedged NOC test releases before os._exit; nothing is left for run_op_test's own call
    assert clock.released == 1 and t._vf_clock is None
    assert t.steps == [{"mhz": 800, "offset": 0, "checks": 1, "nd": [0, 0], "tel": {}}]
