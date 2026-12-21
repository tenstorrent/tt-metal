# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``ttml.fsdp.fully_shard(fused_linear=True)`` on a two-axis mesh: tensor parallelism on one axis, FSDP on the other.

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

import ttnn
import ttml
from ttml.modules import AbstractModuleBase, ColumnParallelLinear, LinearLayer, RowParallelLinear

from tp_block import assert_close_on_every_device, device_slices, seeded


pytestmark = pytest.mark.requires_device

FEATURES = 64
HIDDEN = 128
TOLERANCE = 1e-2


@pytest.fixture(scope="module")
def tp_fsdp_mesh(fresh_device_mesh):
    """A ``[2, 2]`` mesh with axes ``("tp", "fsdp")``, per requesting module."""
    with fresh_device_mesh((2, 2), ("tp", "fsdp"), what="TP x FSDP fused linear tests", require_mgd=True) as mesh:
        yield mesh


class _TPBlock(AbstractModuleBase):
    """A column-parallel layer feeding a row-parallel one, as in a TP attention or MLP block."""

    def __init__(self) -> None:
        super().__init__()
        self.up = ColumnParallelLinear(FEATURES, HIDDEN, has_bias=False, weight_init=seeded(1), gather_output=False)
        self.down = RowParallelLinear(HIDDEN, FEATURES, weight_init=seeded(2), bias_init=seeded(3))

    def forward(self, x):
        return self.down(self.up(x))


class _PlainBlock(AbstractModuleBase):
    """One ``LinearLayer``, which TP does not touch."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = LinearLayer(FEATURES, FEATURES, weight_init=seeded(4), bias_init=seeded(5))

    def forward(self, x):
        return self.fc(x)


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
        block = _TPBlock()
        ttml.fsdp.fully_shard(block, fused_linear=True)

        assert ttml.fsdp.fused_linear_parameters(block) == ["down.weight", "up.weight"]
        # TP holds the output features of up.weight, so FSDP took its input features.
        assert block.up.weight._fsdp_shard_dim == 3
        assert block.up.weight._fsdp_fused_dim == -1
        assert tuple(block.up.weight.peek_tensor().shape()) == (1, 1, HIDDEN // tp_size, FEATURES // fsdp_size)
        # TP holds the input features of down.weight, FSDP its output features.
        assert block.down.weight._fsdp_shard_dim == 2
        assert block.down.weight._fsdp_fused_dim == -2
        assert tuple(block.down.weight.peek_tensor().shape()) == (1, 1, FEATURES // fsdp_size, HIDDEN // tp_size)

    def test_fused_matmul_gathers_the_tp_shard_along_the_fsdp_axis(self, monkeypatch):
        tp_size, fsdp_size = self.mesh.axis_size("tp"), self.mesh.axis_size("fsdp")
        block = _TPBlock()
        block.eval()
        ttml.fsdp.fully_shard(block, fused_linear=True)

        calls = []
        real_sharded_weight_linear = ttml.ops.linear.sharded_weight_linear

        def recording_sharded_weight_linear(x, weight, bias, cluster_axis, dim):
            calls.append((tuple(weight.shape()), cluster_axis, dim))
            return real_sharded_weight_linear(x, weight, bias, cluster_axis, dim)

        monkeypatch.setattr(ttml.ops.linear, "sharded_weight_linear", recording_sharded_weight_linear)
        self._outputs(block)

        fsdp_axis = self.mesh.axis_index("fsdp")
        assert calls == [
            ((1, 1, HIDDEN // tp_size, FEATURES // fsdp_size), fsdp_axis, -1),
            ((1, 1, FEATURES // fsdp_size, HIDDEN // tp_size), fsdp_axis, -2),
        ]

    @pytest.mark.parametrize("build", [_TPBlock, _PlainBlock], ids=["tp_block", "plain_linear"])
    def test_forward_matches_gathered_forward(self, build):
        gathered = build()
        gathered.eval()
        ttml.fsdp.fully_shard(gathered)
        expected = self._outputs(gathered)

        fused = build()
        fused.eval()
        ttml.fsdp.fully_shard(fused, fused_linear=True)
        assert ttml.fsdp.fused_linear_parameters(fused)
        actual = self._outputs(fused)

        assert len(actual) == self.mesh.axis_size("tp") * self.mesh.axis_size("fsdp")
        assert_close_on_every_device(actual, expected, "output", TOLERANCE)

    @pytest.mark.parametrize("build", [_TPBlock, _PlainBlock], ids=["tp_block", "plain_linear"])
    def test_backward_matches_gathered_backward(self, build):
        def grads(fused_linear: bool) -> Dict[str, List[np.ndarray]]:
            model = build()
            model.train()
            ttml.fsdp.fully_shard(model, fused_linear=fused_linear)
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
            assert_close_on_every_device(actual[name], expected[name], name, TOLERANCE)

    def test_weights_are_shards_again_after_backward(self):
        tp_size, fsdp_size = self.mesh.axis_size("tp"), self.mesh.axis_size("fsdp")
        block = _TPBlock()
        block.train()
        ttml.fsdp.fully_shard(block, fused_linear=True)
        ttml.ops.unary.mean(block(self._input(seed=1))).backward(False)
        ttml.autograd.AutoContext.get_instance().reset_graph()
        assert tuple(block.up.weight.peek_tensor().shape()) == (1, 1, HIDDEN // tp_size, FEATURES // fsdp_size)
        assert tuple(block.down.weight.peek_tensor().shape()) == (1, 1, FEATURES // fsdp_size, HIDDEN // tp_size)
