# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Sequence-parallel linear layers after ``ttml.parallel.fuse_sequence_parallel``: the sequence collective runs inside
the matmul.

A column-parallel layer gathers its sequence-sharded input while its matmul runs, and a row-parallel layer sums its
partial outputs and scatters them along the sequence while its matmul runs. The fused matmuls are other kernels than
``ttnn.linear``, so outputs and gradients are compared with the unfused sequence-parallel layers by relative L2,
device by device.
"""

from __future__ import annotations

import os
import re
from typing import Dict, List

import numpy as np
import pytest

import ttnn
import ttml
from ttml.common.utils import no_grad
from ttml.modules import AbstractModuleBase, ColumnParallelLinear, RowParallelLinear
from ttml.parallel import SEQUENCE_DIM

from tensor_helpers import assert_relative_error
from tp_block import device_slices


pytestmark = pytest.mark.requires_device

FEATURES = 64
HIDDEN = 128
SEQUENCE = 256
# Relative L2 per device, the limit of test_fsdp_fused_linear_tp.py. Every comparison here uses it.
TOLERANCE = 1e-2
# name -> mesh shape, axes (dp, tp). The last one is the mesh of conftest's dp_tp_mesh.
MESHES = {"tp2": (1, 2), "ring4": (1, 4), "dp2_tp2": (2, 2)}


@pytest.fixture(scope="module", params=["tp2", "ring4"])
def sp_mesh(request, fresh_device_mesh):
    """A mesh with a ``tp`` axis of 2 devices, then one whose ``tp`` axis is a ring of 4. A test can ask for another
    one of ``MESHES``."""
    shape = MESHES[request.param]
    with fresh_device_mesh(shape, ("dp", "tp"), what="fused sequence-parallel linear tests", require_mgd=True) as mesh:
        # On more than 2 devices the fused ops need a ring. On a line the layers run the unfused collective, and every
        # test here would compare it with itself.
        tp_axis = mesh.axis_index("tp")
        tp_size = mesh.axis_size("tp")
        assert tp_size == 2 or _tp_dim_type() == "RING"
        assert ttml.core.distributed.supports_matmul_reduce_scatter(
            SEQUENCE // tp_size, FEATURES, tp_axis, rows_are_sharded=True
        )
        assert ttml.core.distributed.supports_matmul_reduce_scatter(SEQUENCE, FEATURES, tp_axis, rows_are_sharded=False)
        yield mesh


def _tp_dim_type() -> str:
    """How the mesh descriptor in use wires the ``tp`` axis: ``RING`` or ``LINE``."""
    with open(os.environ["TT_MESH_GRAPH_DESC_PATH"]) as f:
        dim_types = re.search(r"dim_types\s*:\s*\[([^\]]*)\]", f.read()).group(1)
    return dim_types.split(",")[ttml.mesh().axis_index("tp")].strip()


class _SPBlock(AbstractModuleBase):
    """A column-parallel layer feeding a row-parallel one, both sequence-parallel: the linears of a TP block whose
    residual stream is sharded along the sequence."""

    def __init__(self, has_bias: bool = True, frozen_weights: bool = False, frozen_up: bool = False) -> None:
        super().__init__()
        self.up = ColumnParallelLinear(FEATURES, HIDDEN, has_bias=has_bias, sequence_parallel=True)
        self.down = RowParallelLinear(HIDDEN, FEATURES, has_bias=has_bias, sequence_parallel=True)
        if frozen_weights:
            self.up.weight.tensor.set_requires_grad(False)
            self.down.weight.tensor.set_requires_grad(False)
        if frozen_up:
            for parameter in self.up.parameters().values():
                parameter.set_requires_grad(False)

    def forward(self, x):
        return self.down(self.up(x))


def _block(fused: bool, **kwargs) -> _SPBlock:
    ttml.manual_seed(7)
    model = _SPBlock(**kwargs)
    if fused:
        assert ttml.parallel.fuse_sequence_parallel(model) == ["up", "down"]
    else:
        model.up.fused_sequence_parallel = False
        model.down.fused_sequence_parallel = False
    return model


def _assert_close_devices(actual: List[np.ndarray], expected: List[np.ndarray], what: str) -> None:
    assert len(actual) == len(expected), what
    for device, (a, e) in enumerate(zip(actual, expected)):
        assert a.shape == e.shape, f"{what}, device {device}"
        assert_relative_error(a, e, TOLERANCE, f"{what}, device {device}")


def _input(batch: int = 1, seed: int = 0):
    """An activation sharded along the sequence across the tp axis."""
    data = np.random.default_rng(seed).standard_normal((batch, 1, SEQUENCE, FEATURES)).astype(np.float32) * 0.1
    mapper = ttml.mesh().axis_mapper("tp", tdim=SEQUENCE_DIM)
    return ttml.autograd.Tensor.from_numpy(data, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper)


def _steps(model, batch: int, input_grad: bool = True) -> Dict[str, List[np.ndarray]]:
    """The output, the input's grad and every trained parameter's grad after each of two steps. No optimizer runs, so
    the second step adds to the parameters' grads."""
    model.train()
    result = {}
    for step in range(2):
        x = ttml.autograd.create_tensor(_input(batch, seed=step + 1).get_value(), input_grad)
        out = model(x)
        assert ttml.sharding.shard_dim(out, ttml.mesh().axis_index("tp")) == SEQUENCE_DIM
        # A loss whose gradient differs for every output element.
        ttml.ops.unary.mean(ttml.ops.binary.mul(out, out)).backward(False)
        result[f"output, step {step}"] = device_slices(out.get_value())
        if input_grad:
            result[f"input grad, step {step}"] = device_slices(x.get_grad())
        for name, t in model.named_parameters():
            assert t.is_grad_initialized() == t.get_requires_grad(), name
            if t.get_requires_grad():
                result[f"{name} grad, step {step}"] = device_slices(t.get_grad())
        ttml.autograd.AutoContext.get_instance().reset_graph()
    return result


def _assert_fused_steps_match(batch: int = 1, input_grad: bool = True, **block) -> None:
    expected = _steps(_block(fused=False, **block), batch, input_grad)
    actual = _steps(_block(fused=True, **block), batch, input_grad)
    assert set(actual) == set(expected)
    for name in expected:
        _assert_close_devices(actual[name], expected[name], name)


class TestFusedSequenceParallelLinear:
    @pytest.fixture(autouse=True)
    def _setup(self, sp_mesh):
        ttml.autograd.AutoContext.get_instance().set_seed(0)

    def test_fuse_sequence_parallel_marks_the_sequence_parallel_layers(self):
        model = _SPBlock()
        model.tp_only = RowParallelLinear(HIDDEN, FEATURES)
        assert model.up.fused_sequence_parallel and model.down.fused_sequence_parallel
        assert not model.tp_only.fused_sequence_parallel
        assert ttml.parallel.fuse_sequence_parallel(model) == ["up", "down"]
        assert model.up.fused_sequence_parallel and model.down.fused_sequence_parallel
        assert not model.tp_only.fused_sequence_parallel

    def test_forward_without_grad_matches_the_unfused_layers(self):
        def output(fused: bool) -> List[np.ndarray]:
            model = _block(fused)
            model.eval()
            with no_grad():
                return device_slices(model(_input()).get_value())

        _assert_close_devices(output(fused=True), output(fused=False), "output")

    @pytest.mark.parametrize(
        "batch, has_bias", [(1, True), (1, False), (2, True)], ids=["batch1-bias", "batch1-no_bias", "batch2-bias"]
    )
    def test_steps_match_the_unfused_layers(self, batch, has_bias):
        _assert_fused_steps_match(batch, has_bias=has_bias)

    def test_frozen_weights_get_no_grad(self):
        _assert_fused_steps_match(frozen_weights=True)

    def test_row_parallel_weight_grad_without_an_activation_grad(self):
        _assert_fused_steps_match(input_grad=False, frozen_up=True)


# Opened through sp_mesh, not dp_tp_mesh: a second mesh fixture in this module would open its mesh while this one's
# descriptor is still set.
@pytest.mark.parametrize("sp_mesh", ["dp2_tp2"], indirect=True)
def test_steps_match_the_unfused_layers_on_two_axes(sp_mesh):
    """The ``tp`` axis next to a second real axis: one ring of 2 per ``dp`` row."""
    _assert_fused_steps_match()


def test_line_mesh_falls_back_to_unfused_collectives(fresh_device_mesh, mgd_path, monkeypatch):
    """On a 1x4 line MGD the gate refuses the fused ops and the marked layers fall back cleanly."""
    monkeypatch.setenv("TT_MESH_GRAPH_DESC_PATH", mgd_path("bh_1_4_line_line.textproto"))
    with fresh_device_mesh((1, 4), ("dp", "tp"), what="1x4 line SP fallback", require_mgd=True) as mesh:
        tp_axis = mesh.axis_index("tp")
        assert not ttml.core.distributed.supports_matmul_reduce_scatter(
            SEQUENCE // 4, FEATURES, tp_axis, rows_are_sharded=True
        )
        assert not ttml.core.distributed.supports_matmul_reduce_scatter(
            SEQUENCE, FEATURES, tp_axis, rows_are_sharded=False
        )
        _assert_fused_steps_match()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
