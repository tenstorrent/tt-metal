# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""OpTestBase without a VF sweep: a device whose reference output differs from the cross-device majority is charged
for that run only, not for its later good outputs. No device: ttnn and the op are faked."""

from types import SimpleNamespace

import pytest
import torch

import tt_py_test_utils_common.op_test_base as otb

REFERENCE_RUNS = 10  # one per activation tensor
ITERATIONS, QUEUE = 40, 3
DEVICES = 6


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


class Op(otb.OpTestBase):
    """bad: {op call: devices whose output is wrong in it}; the first REFERENCE_RUNS calls are the references."""

    outputs_identical_across_devices = True

    def __init__(self, bad, num_devices=DEVICES):
        self.mesh_device, self.device_ids = None, list(range(num_devices))
        self.activation = otb.OpParameter((2,), None, None, SimpleNamespace(buffer_type="DRAM"))
        self.arguments = []
        self.determinism_check_enabled, self.determinism_check_interval = True, 1
        self.loop_count = ITERATIONS
        self.bad, self.calls = bad, 0
        self.used = []  # the activation of each op call

    def generate_tt_activations_from_torch(self, t):
        return t

    def convert_activations_to_memory_config(self, a):
        return a

    def run_device_operation(self):
        wrong, self.calls = self.bad.get(self.calls, ()), self.calls + 1
        self.used.append(self.activations)
        shards = [torch.zeros(1, 1, 1, 2, dtype=torch.int32) for _ in self.device_ids]
        for d in wrong:
            shards[d][..., 1] = 1
        return Tensor(shards)

    def get_device(self, device_idx):
        return None

    def log_nd_core_summary(self, num_checks, nd_checks_per_device):
        self.checks, self.failures = num_checks, {d: n for d, n in nd_checks_per_device.items() if n}


class CapturedOp(Op):
    """An op whose core layout is known only from the last reference run, as conv2d's is."""

    nd_core_capture = "conv2d"

    def __init__(self, bad):
        super().__init__(bad)
        self.reference_layouts = []  # the layout each wrong reference is attributed with

    def _run_reference(self, observe):
        return self.run_device_operation(), "graph" if observe else None

    def _layout_for(self, out, graph=None):
        return {"kind": "none", "signature": "captured"}

    def _log_nd_reference(self, output_id, act, *args):
        self.reference_layouts.append((output_id, act, self.nd_reference_layouts.get(act)))


@pytest.fixture(params=["synced", "queued"])
def run(request, monkeypatch):
    monkeypatch.setattr(otb, "ttnn", FAKE_TTNN)
    monkeypatch.delenv("DIDT_MIN_LOOP_SECONDS", raising=False)
    monkeypatch.setenv("DIDT_ND_QUEUE", str(QUEUE) if request.param == "queued" else "0")

    def _run(op):
        try:
            op.run_op_test()
        except AssertionError:
            assert op.failures
        else:
            assert not op.failures
        return op

    return _run


def test_healthy_devices_pass(run):
    op = run(Op({}))
    assert op.failures == {} and op.checks == REFERENCE_RUNS + ITERATIONS


def test_a_bad_reference_counts_once(run):
    assert run(Op({0: [4]})).failures == {4: 1}


def test_a_bad_reference_adds_to_the_bad_outputs(run):
    assert run(Op({0: [4], 3: [4], REFERENCE_RUNS: [4], REFERENCE_RUNS + 7: [1, 4]})).failures == {1: 1, 4: 4}


def test_an_always_wrong_device_fails_every_check(run):
    op = run(Op({call: [2] for call in range(REFERENCE_RUNS + ITERATIONS)}))
    assert op.failures == {2: op.checks}


def test_without_a_majority_each_device_keeps_its_reference(run):
    op = run(Op({call: [0, 1, 2] for call in range(REFERENCE_RUNS + ITERATIONS)}))
    assert op.failures == {} and op.checks == ITERATIONS


def test_one_device_keeps_its_reference(run):
    op = run(Op({}, num_devices=1))
    assert op.failures == {} and op.checks == ITERATIONS


def test_a_bad_first_reference_gets_the_captured_layout(run):
    op = run(CapturedOp({0: [4]}))
    assert op.failures == {4: 1}
    assert op.reference_layouts == [(4, 0, {"kind": "none", "signature": "captured"})]


@pytest.mark.parametrize("interval", [1, 4, 10])
def test_checks_cycle_through_every_activation(run, interval):
    op = Op({})
    op.determinism_check_interval, op.loop_count = interval, interval * REFERENCE_RUNS * QUEUE
    run(op)
    assert len({id(a) for a in op.used[REFERENCE_RUNS::interval]}) == REFERENCE_RUNS


def test_a_negative_queue_is_refused(monkeypatch, expect_error):
    monkeypatch.setenv("DIDT_ND_QUEUE", "-1")
    with expect_error(ValueError, "DIDT_ND_QUEUE"):
        Op({})._nd_queue()
