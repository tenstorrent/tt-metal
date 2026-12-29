# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``ttml.fsdp.fully_shard(fused_linear=True)`` on a two-axis mesh: FSDP on axis 0, TP on axis 1.

FSDP never shards a dim another mesh axis holds, so under TP the linear layers split in two:
  * ``RowParallelLinear``: TP shards the input features and FSDP the output features.
  * ``ColumnParallelLinear``: TP shards the output features and FSDP the input features.
Both are fused: every device gathers its TP shard along the FSDP axis inside the matmul, along the dim FSDP holds.
A plain ``LinearLayer`` is sharded on the FSDP axis alone and is fused on any mesh.

The fused forward runs another matmul kernel than ``ttnn.linear``, so outputs and gradients are compared with
the unfused FSDP model by relative L2, device by device.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pytest

import ttml
import ttnn
from tensor_helpers import assert_relative_error
from tp_block import TPBlock, device_slices

pytestmark = pytest.mark.requires_device

FEATURES = 64
TOLERANCE = 1e-2


@pytest.fixture(scope="module")
def tp_fsdp_mesh(fresh_device_mesh):
    """A ``[2, 2]`` mesh with axes ``("fsdp", "tp")``, per requesting module."""
    with fresh_device_mesh((2, 2), ("fsdp", "tp"), what="TP x FSDP fused linear tests", require_mgd=True) as mesh:
        yield mesh


def _build_tp_block(seed: int = 7) -> TPBlock:
    ttml.manual_seed(seed)
    return TPBlock(FEATURES)


def _assert_close_devices(actual: List[np.ndarray], expected: List[np.ndarray], what: str) -> None:
    assert len(actual) == len(expected), what
    for device, (a, e) in enumerate(zip(actual, expected)):
        assert a.shape == e.shape, f"{what}, device {device}"
        assert_relative_error(a, e, TOLERANCE, f"{what}, device {device}")


class TestFusedLinearOnTPxFSDP:
    @pytest.fixture(autouse=True)
    def _setup(self, tp_fsdp_mesh):
        self.mesh = tp_fsdp_mesh
        ttml.autograd.AutoContext.get_instance().set_seed(0)

    def _input(self, seed: int = 0):
        """The same activation on every device."""
        device = ttml.autograd.AutoContext.get_instance().get_device()
        replicate = ttnn.create_mesh_mapper(
            device, ttnn.MeshMapperConfig([ttnn.PlacementReplicate() for _ in self.mesh.shape])
        )
        data = np.random.default_rng(seed).standard_normal((2, 1, 32, FEATURES)).astype(np.float32) * 0.1
        return ttml.autograd.Tensor.from_numpy(data, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, replicate)

    def _input_per_fsdp_rank(self, seed: int):
        """Another activation on every device of the FSDP axis, the same one along the TP axis."""
        fsdp_size = self.mesh.axis_size("fsdp")
        data = np.random.default_rng(seed).standard_normal((2 * fsdp_size, 1, 32, FEATURES)).astype(np.float32) * 0.1
        # Another mean on every rank: the ranks' weight gradients then differ by far more than the tolerance.
        data += np.linspace(0.25, 0.75, fsdp_size, dtype=np.float32).repeat(2).reshape(-1, 1, 1, 1)
        return ttml.autograd.Tensor.from_numpy(
            data, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, self.mesh.axis_mapper("fsdp", tdim=0)
        )

    def _outputs(self, model) -> List[np.ndarray]:
        out = device_slices(model(self._input()).get_value())
        ttml.autograd.AutoContext.get_instance().reset_graph()
        return out

    def test_row_parallel_and_column_parallel_weights_are_fused(self):
        tp_size, fsdp_size = self.mesh.axis_size("tp"), self.mesh.axis_size("fsdp")
        block = _build_tp_block()
        ttml.fsdp.fully_shard(block, fused_linear=True)

        assert ttml.fsdp.fused_linear_parameters(block) == ["down.weight", "inp.weight", "up.weight"]
        # TP holds the output features of up.weight, so FSDP took its input features.
        assert block.up.weight._fsdp_shard_dim == 3
        assert block.up.weight._fsdp_fused_dim == -1
        assert tuple(block.up.weight.peek_tensor().shape()) == (1, 1, FEATURES // tp_size, FEATURES // fsdp_size)
        # TP holds the input features of down.weight, FSDP its output features.
        assert block.down.weight._fsdp_shard_dim == 2
        assert block.down.weight._fsdp_fused_dim == -2
        assert tuple(block.down.weight.peek_tensor().shape()) == (1, 1, FEATURES // fsdp_size, FEATURES // tp_size)

    def test_sequence_parallel_takes_precedence_by_default(self):
        from ttml.modules import ColumnParallelLinear, RowParallelLinear

        column = ColumnParallelLinear(FEATURES, FEATURES, sequence_parallel=True)
        row = RowParallelLinear(FEATURES, FEATURES, sequence_parallel=True)
        for layer in (column, row):
            ttml.fsdp.fully_shard(layer)
            assert layer.fused_sequence_parallel
            assert ttml.fsdp.fused_linear_parameters(layer) == []

        # An eligible non-SP-fused weight (e.g. replicate_input=False) still takes FSDP fusion by default.
        local = ColumnParallelLinear(FEATURES, FEATURES, sequence_parallel=True, replicate_input=False)
        ttml.fsdp.fully_shard(local)
        assert not local.fused_sequence_parallel
        assert ttml.fsdp.fused_linear_parameters(local) == ["weight"]

        # Disabling SP fusion before wrapping makes SP weights eligible for FSDP fusion.
        opted_out_col = ColumnParallelLinear(FEATURES, FEATURES, sequence_parallel=True)
        opted_out_row = RowParallelLinear(FEATURES, FEATURES, sequence_parallel=True)
        for layer in (opted_out_col, opted_out_row):
            layer.fused_sequence_parallel = False
            ttml.fsdp.fully_shard(layer)
            assert not layer.fused_sequence_parallel
            assert ttml.fsdp.fused_linear_parameters(layer) == ["weight"]

    def test_fused_matmul_gathers_the_tp_shard_along_the_fsdp_axis(self, monkeypatch):
        tp_size, fsdp_size = self.mesh.axis_size("tp"), self.mesh.axis_size("fsdp")
        block = _build_tp_block()
        block.eval()
        ttml.fsdp.fully_shard(block, fused_linear=True)

        calls = []
        real_sharded_weight_linear = ttml.ops.linear.sharded_weight_linear

        def recording_sharded_weight_linear(x, weight, bias, cluster_axis, dim, reduce_dtype=None):
            calls.append((tuple(weight.shape()), cluster_axis, dim))
            return real_sharded_weight_linear(x, weight, bias, cluster_axis, dim, reduce_dtype)

        monkeypatch.setattr(ttml.ops.linear, "sharded_weight_linear", recording_sharded_weight_linear)
        self._outputs(block)

        fsdp_axis = self.mesh.axis_index("fsdp")
        assert calls == [
            ((1, 1, FEATURES // fsdp_size, FEATURES), fsdp_axis, -2),
            ((1, 1, FEATURES // tp_size, FEATURES // fsdp_size), fsdp_axis, -1),
            ((1, 1, FEATURES // fsdp_size, FEATURES // tp_size), fsdp_axis, -2),
        ]

    def test_forward_matches_gathered_forward(self):
        gathered = _build_tp_block()
        gathered.eval()
        ttml.fsdp.fully_shard(gathered, fused_linear=False)
        expected = self._outputs(gathered)

        fused = _build_tp_block()
        fused.eval()
        ttml.fsdp.fully_shard(fused, fused_linear=True)
        assert ttml.fsdp.fused_linear_parameters(fused)
        actual = self._outputs(fused)

        assert len(actual) == self.mesh.axis_size("tp") * self.mesh.axis_size("fsdp")
        _assert_close_devices(actual, expected, "output")

    @pytest.mark.usefixtures("strict_ccl_topology")
    @pytest.mark.parametrize("reduce_dtype", [None, ttnn.DataType.FLOAT32], ids=["default", "fp32"])
    def test_backward_matches_gathered_backward(self, reduce_dtype):
        def grads(fused_linear: bool) -> Dict[str, List[np.ndarray]]:
            model = _build_tp_block()
            model.train()
            ttml.fsdp.fully_shard(model, fused_linear=fused_linear, reduce_dtype=reduce_dtype)
            if fused_linear:
                assert "up.weight" in ttml.fsdp.fused_linear_parameters(model)
            # Another batch on every FSDP rank: the unfused path averages the ranks' gradients, and a fused backward
            # that kept each rank's own slice would only match it with the same batch everywhere.
            ttml.ops.unary.mean(model(self._input_per_fsdp_rank(seed=1))).backward(False)
            out = {}
            for name, t in model.named_parameters():
                assert t.is_grad_initialized(), name
                out[name] = device_slices(t.get_grad())
            ttml.autograd.AutoContext.get_instance().reset_graph()
            return out

        expected = grads(fused_linear=False)
        actual = grads(fused_linear=True)
        assert set(actual) == set(expected)
        for name in expected:
            _assert_close_devices(actual[name], expected[name], name)

    def test_weights_are_shards_again_after_backward(self):
        tp_size, fsdp_size = self.mesh.axis_size("tp"), self.mesh.axis_size("fsdp")
        block = _build_tp_block()
        block.train()
        ttml.fsdp.fully_shard(block, fused_linear=True)
        ttml.ops.unary.mean(block(self._input(seed=1))).backward(False)
        ttml.autograd.AutoContext.get_instance().reset_graph()
        assert tuple(block.inp.weight.peek_tensor().shape()) == (1, 1, FEATURES // fsdp_size, FEATURES)
        assert tuple(block.up.weight.peek_tensor().shape()) == (1, 1, FEATURES // tp_size, FEATURES // fsdp_size)
        assert tuple(block.down.weight.peek_tensor().shape()) == (1, 1, FEATURES // fsdp_size, FEATURES // tp_size)
