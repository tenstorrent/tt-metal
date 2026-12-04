# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""OpTestBase VF sweep guards: when the cross-device majority reference applies, how outputs are compared, and that
a sweep needs determinism checks. No device: ttnn is faked where __init__ needs it."""

from types import SimpleNamespace

import pytest
import torch

import tt_py_test_utils_common.op_test_base as otb
from tt_py_test_utils_common.op_test_base import OpTestBase


class FakeMesh:
    def get_device_ids(self):
        return [0, 1, 2, 3]


@pytest.fixture
def fake_ttnn(monkeypatch):
    monkeypatch.setattr(otb, "ttnn", SimpleNamespace(MeshDevice=FakeMesh, ReplicateTensorToMesh=lambda m: object()))
    # tests/didt/conftest.py fills these from --didt-vf-sweep and friends; these tests pass their own
    monkeypatch.setattr(
        OpTestBase, "vf_sweep_defaults", {"freqs": None, "sweep_iterations": None, "vdd_offsets": None, "devices": None}
    )


def make(cls=OpTestBase, **kw):
    return cls(FakeMesh(), None, [], None, None, None, None, **kw)


class OwnInputs(OpTestBase):
    def generate_tt_input_from_torch(self, torch_tensor, dtype, layout, mem_config, ind):
        return torch_tensor


class OwnActivations(OpTestBase):
    def generate_tt_activations_from_torch(self, torch_tensor):
        return torch_tensor


class OwnInputsReplicated(OwnInputs):
    outputs_identical_across_devices = True


class ReplicatedButOptedOut(OpTestBase):
    outputs_identical_across_devices = False


def test_replicated_inputs_get_the_majority_reference(fake_ttnn):
    assert make()._outputs_identical()


@pytest.mark.parametrize("cls", [OwnInputs, OwnActivations])
def test_own_input_methods_keep_per_device_references(fake_ttnn, cls):
    # The subclass may shard or otherwise feed devices different data: the majority must not overwrite references
    assert not make(cls)._outputs_identical()


def test_another_mapper_keeps_per_device_references(fake_ttnn):
    t = make()
    t.from_torch_mesh_mapper = object()  # e.g. a ShardTensorToMesh set after __init__
    assert not t._outputs_identical()


def test_single_device_keeps_its_reference():
    t = OpTestBase.__new__(OpTestBase)
    t.from_torch_mesh_mapper = None
    assert not t._outputs_identical()


def test_explicit_setting_wins(fake_ttnn):
    assert make(OwnInputsReplicated)._outputs_identical()
    assert not make(ReplicatedButOptedOut)._outputs_identical()


@pytest.mark.parametrize("enabled, interval", [(False, 50), (True, False), (True, 0), (True, -1)])
def test_sweep_without_determinism_checks_is_refused(fake_ttnn, expect_error, enabled, interval):
    with expect_error(ValueError, "determinism checks"):
        make(
            vf_sweep_freqs=[800],
            sweep_iterations=10,
            determinism_check_enabled=enabled,
            determinism_check_interval=interval,
        )


def test_sweep_with_determinism_checks_is_accepted(fake_ttnn):
    t = make(
        vf_sweep_freqs=[800, 1350], sweep_iterations=10, determinism_check_enabled=True, determinism_check_interval=5
    )
    assert t.loop_count == 20


def test_deterministic_nan_matches_itself():
    a = torch.tensor([1.0, float("nan")], dtype=torch.bfloat16)
    assert not torch.equal(a, a.clone())  # why the check no longer uses torch.equal
    assert OpTestBase._bitwise_equal(a, a.clone())


def test_bitwise_compare_takes_scalars():
    assert OpTestBase._bitwise_equal(torch.tensor(1.5), torch.tensor(1.5))
    assert not OpTestBase._bitwise_equal(torch.tensor(1.5), torch.tensor(2.5))


def test_bitwise_compare_sees_every_bit():
    a = torch.tensor([0.0, 1.0], dtype=torch.bfloat16)
    assert not OpTestBase._bitwise_equal(a, torch.tensor([-0.0, 1.0], dtype=torch.bfloat16))
    assert not OpTestBase._bitwise_equal(a, a.float())
    assert not OpTestBase._bitwise_equal(a, a.reshape(2, 1))


def test_majority_and_check_agree_on_nan():
    # All devices but one produce the same NaN output: the vote picks it, and the check then passes on those devices
    nan_out = torch.tensor([float("nan"), 2.0], dtype=torch.bfloat16)
    outputs = [nan_out.clone() for _ in range(3)] + [torch.tensor([3.0, 2.0], dtype=torch.bfloat16)]
    assert OpTestBase._majority_reference(outputs, 0) == [3]
    assert all(OpTestBase._bitwise_equal(o, nan_out) for o in outputs)
