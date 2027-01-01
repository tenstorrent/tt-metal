# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""OpTestBase logs a VF sweep step's result when the step ends, in the synced loop and in the DIDT_ND_QUEUE one, so a
hang at a later point does not lose it.

No device: ttnn, the op and the AICLK controller are faked. Apart from test_nd_queue.py, which needs a mesh to import.
"""

from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import tt_py_test_utils_common.op_test_base as otb
from tests.didt.runner.checks import sweep_last_step, sweep_points

FREQS, ITERATIONS, QUEUE = [800, 1000], 5, 3  # a step is not a multiple of the queue
SAMPLED = {"samples": 4, "vcore_mv": (690, 695, 700)}


class Tensor:
    def __init__(self, shards):
        self.shards = shards  # one torch tensor per device

    def cpu(self):
        return self.shards

    def memory_config(self):
        return None

    def deallocate(self, force):
        pass


FAKE_TTNN = SimpleNamespace(
    to_torch=lambda t: t,
    get_device_tensors=lambda shards: shards,
    synchronize_device=lambda mesh: None,
    concat=lambda ts, dim: Tensor([torch.cat(s, dim) for s in zip(*(t.shards for t in ts))]),
    device=SimpleNamespace(synchronize_device=lambda d: None),
    experimental=SimpleNamespace(tile_hash=lambda out: out),  # the output is its own hash
    BufferType=SimpleNamespace(L1="L1"),
)


class Clock:
    """Fakes AiclkController; steps are sampled one at a time, as there."""

    vdd_forced = sampling = False

    def __init__(self, devices):
        self.devices = devices

    def set_clock(self, mhz):
        assert not self.sampling
        return {d: (mhz, 700) for d in self.devices}

    def start_step_sampling(self):
        self.sampling = True

    def stop_step_sampling(self):
        self.sampling = False
        return {d: SAMPLED for d in self.devices}

    def therm_trips(self):
        return {}

    def release(self):
        pass


class SweepOp(otb.OpTestBase):
    """Outputs differ from the reference on the last device in the loop iterations of bad; iteration hang raises."""

    def __init__(self, num_devices, forced, bad=(), hang=None):
        self.mesh_device, self.device_ids, self.vf_devices = None, list(range(num_devices)), forced
        self.activation = otb.OpParameter((2,), None, None, SimpleNamespace(buffer_type="DRAM"))
        self.arguments = []
        self.determinism_check_enabled, self.determinism_check_interval = True, 1
        self.vf_sweep_freqs, self.vdd_offsets, self.sweep_iterations = FREQS, [0], ITERATIONS
        self.vf_steps = [(m, 0) for m in FREQS]
        self.loop_count = len(FREQS) * ITERATIONS
        self.bad, self.hang, self.ops = bad, hang, -10  # ten reference runs, one per activation tensor

    def generate_tt_activations_from_torch(self, t):
        return t

    def convert_activations_to_memory_config(self, a):
        return a

    def run_device_operation(self):
        iteration, self.ops = self.ops, self.ops + 1
        if iteration == self.hang:
            raise RuntimeError("hang")
        shards = [torch.zeros(1, 1, 1, 2, dtype=torch.int32) for _ in self.device_ids]
        if iteration in self.bad:
            shards[-1][..., 1] = 1
        return Tensor(shards)

    def get_device(self, device_idx):
        return None

    def log_nd_core_summary(self, num_checks, nd_checks_per_device):
        pass


@pytest.fixture(params=["synced", "queued"])
def run(request, monkeypatch):
    """Run op; returns (the error or None, the log). Not through run_op_test: a killed process skips its cleanup."""
    monkeypatch.setattr(otb, "ttnn", FAKE_TTNN)
    monkeypatch.delenv("DIDT_MIN_LOOP_SECONDS", raising=False)
    monkeypatch.setenv("DIDT_ND_QUEUE", str(QUEUE) if request.param == "queued" else "0")

    def _run(op):
        log, error = [], None
        sink = logger.add(lambda m: log.append(str(m)), format="{message}", level="INFO")
        try:
            op._init_nd_state()
            op._run_op_test(Clock(op.vf_devices))
        except (AssertionError, RuntimeError) as e:
            error = e
        finally:
            logger.remove(sink)
        return error, "".join(log)

    return _run


def _points(text, dev):
    return [(p["mhz"], p["k"], p["n"], p.get("vcore_min")) for p in sweep_points(text, dev)]


def test_a_finished_step_is_logged_before_the_next_one_starts(run):
    # Bad outputs in the first and the last iteration of step 1: the count is final when its line is logged
    error, log = run(SweepOp(1, [0], bad={0, ITERATIONS - 1}, hang=ITERATIONS))
    assert isinstance(error, RuntimeError) and "VF sweep summary. " not in log
    assert _points(log, 0) == [(800, 2, ITERATIONS, 690)]
    assert log.index("VF sweep step result:") < log.index("VF sweep: step 2/2") and sweep_last_step(log) == (2, 2)


@pytest.mark.parametrize("num_devices", [1, 6], ids=["device lines", "all-devices line"])
def test_step_lines_and_summary_give_each_point_once(run, num_devices):
    op = SweepOp(num_devices, list(range(num_devices)), bad={ITERATIONS + 1})
    error, log = run(op)
    assert isinstance(error, AssertionError)  # the ND verdict
    results, summary = log.split("VF sweep summary. ")
    lines = lambda text: [l for l in text.splitlines() if l.startswith("  AICLK")]
    assert lines(results) == lines(summary) and results.count("VF sweep step result:") == len(FREQS)
    assert _points(log, num_devices - 1)[1] == (1000, 1, ITERATIONS, 690)
    for dev in op.device_ids:
        assert [p[:3] for p in _points(log, dev)] == [
            (800, 0, ITERATIONS),
            (1000, int(dev == num_devices - 1), ITERATIONS),
        ]
