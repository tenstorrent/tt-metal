# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The activations of the DeepSeek MoE layer's routed and shared experts, on one device.

`MoE.__init__` reads `routed_expert_activation`, `shared_expert_activation`, `swiglu_alpha` and `swiglu_limit` from
its config. `SparseMoEEP.forward` hands the routed one to the expert op, and the shared expert, a `DeepSeekMLP`, hands
its own to `ttml.ops.swiglu.swiglu`. The ops are compared with float64 references in tests/ops/moe_ffn_swiglu_op_test.cpp
and tests/ops/swiglu_op_test.cpp, and their bindings are checked in test_moe_ffn_swiglu.py and test_swiglu.py; this file
covers what the layer reads, what it rejects and what it passes on, and that the training example's YAML keys reach the
model's config.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

import ttml
from tensor_helpers import to_device
from ttml.models.deepseek.moe import MoE
from ttml.models.deepseek.moe_sparse_ep import SparseMoEEP
from ttml.models.deepseek.transformer import DeepSeekMLP

# The training example is a script folder, not a package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sources" / "examples" / "train"))
import model_builders  # noqa: E402

pytestmark = pytest.mark.requires_device

SWIGLUOAI = {"routed_expert_activation": "swigluoai", "swiglu_alpha": 1.0, "swiglu_limit": 4.0}
SHARED_SWIGLUOAI = {"shared_expert_activation": "swigluoai", "swiglu_alpha": 1.0, "swiglu_limit": 4.0}


class _Config:
    """The config fields MoE.__init__ reads; `extra` adds to them or replaces them."""

    def __init__(self, **extra):
        self.dim = 64
        self.moe_inter_dim = 64
        self.n_routed_experts = 8
        self.n_activated_experts = 2
        self.n_shared_experts = 0
        self.n_expert_groups = 1
        self.n_limited_groups = 1
        self.score_func = "sigmoid"
        self.route_scale = 1.0
        self.moe_type = "sparse_ep"
        for name, value in extra.items():
            setattr(self, name, value)


def _settings(layer):
    return layer.expert_activation, layer.swiglu_alpha, layer.swiglu_limit


def _shared_settings(layer):
    shared = layer.shared_experts
    return shared.activation, shared.alpha, shared.limit


class TestConfig:
    def test_a_config_without_the_fields_gives_silu(self):
        layer = SparseMoEEP(_Config(n_shared_experts=1))
        assert _settings(layer) == ("silu", 1.702, 7.0)
        assert _shared_settings(layer) == ("silu", 1.702, 7.0)

    def test_reads_the_activation_and_its_constants(self):
        assert _settings(SparseMoEEP(_Config(**SWIGLUOAI))) == ("swigluoai", 1.0, 4.0)

    def test_reads_the_shared_expert_activation(self):
        layer = SparseMoEEP(_Config(n_shared_experts=1, **SHARED_SWIGLUOAI))
        assert _shared_settings(layer) == ("swigluoai", 1.0, 4.0)
        assert layer.expert_activation == "silu"

    def test_rejects_an_unknown_activation(self, expect_error):
        with expect_error(ValueError, "routed_expert_activation='gelu' is not supported"):
            SparseMoEEP(_Config(routed_expert_activation="gelu"))

    def test_rejects_an_unknown_shared_expert_activation(self, expect_error):
        with expect_error(ValueError, "shared_expert_activation='gelu' is not supported"):
            SparseMoEEP(_Config(n_shared_experts=1, shared_expert_activation="gelu"))

    def test_the_mlp_rejects_an_unknown_activation(self, expect_error):
        with expect_error(ValueError, "activation='gelu' is not supported"):
            DeepSeekMLP(64, 64, activation="gelu")

    def test_dense_experts_reject_swigluoai(self, expect_error):
        with expect_error(ValueError, "needs moe_type 'sparse_ep'"):
            MoE(_Config(moe_type="dense", **SWIGLUOAI))


class TestForward:
    @pytest.mark.parametrize(
        "extra,expected", [({}, ("silu", 1.702, 7.0)), (SWIGLUOAI, ("swigluoai", 1.0, 4.0))], ids=["silu", "swigluoai"]
    )
    def test_hands_the_activation_to_the_expert_op(self, extra, expected, monkeypatch):
        layer = SparseMoEEP(_Config(**extra))
        expert_op = ttml.ops.moe.moe_ffn_swiglu_fw
        activations = []

        def recording(grouped, offsets, w_gate, w_up, w_down, *activation):
            activations.append(activation)
            return expert_op(grouped, offsets, w_gate, w_up, w_down, *activation)

        monkeypatch.setattr(ttml.ops.moe, "moe_ffn_swiglu_fw", recording)

        x = to_device(np.random.default_rng(0).standard_normal((2, 1, 32, 64)), requires_grad=True)
        out = layer(x)
        y = out.to_numpy().astype(np.float64)
        assert activations == [expected]
        assert np.isfinite(y).all() and np.abs(y).max() > 0.0, "the layer's output is not a finite, non-zero tensor"

        out.set_grad_from_tensor(to_device(np.ones(y.shape)))
        out.backward(retain_graph=False)
        assert x.is_grad_initialized(), "backward did not reach the layer's input"
        assert all(weight.tensor.is_grad_initialized() for weight in layer.w_gate), "backward did not reach w_gate"
        ttml.autograd.AutoContext.get_instance().reset_graph()

    @pytest.mark.parametrize(
        "extra,expected",
        [({}, ("silu", 1.702, 7.0)), (SHARED_SWIGLUOAI, ("swigluoai", 1.0, 4.0))],
        ids=["silu", "swigluoai"],
    )
    def test_the_shared_expert_hands_its_activation_to_swiglu(self, extra, expected, monkeypatch):
        layer = SparseMoEEP(_Config(n_shared_experts=1, **extra))
        swiglu = ttml.ops.swiglu.swiglu
        activations = []

        def recording(*args, **kwargs):
            activations.append((kwargs["activation"], kwargs["alpha"], kwargs["limit"]))
            return swiglu(*args, **kwargs)

        monkeypatch.setattr(ttml.ops.swiglu, "swiglu", recording)

        x = to_device(np.random.default_rng(1).standard_normal((2, 1, 32, 64)))
        y = layer(x).to_numpy().astype(np.float64)
        assert activations == [expected]
        assert np.isfinite(y).all(), "the layer's output is not finite"
        ttml.autograd.AutoContext.get_instance().reset_graph()


class TestTrainingYaml:
    """`moe_hyperparam` of a training YAML -> `parse_model_config` -> the `DeepSeekConfig` the model is built from.
    The model class is replaced by a recorder, so no model is built."""

    @pytest.mark.parametrize(
        "moe_hyperparam,expected",
        [({}, ("silu", 1.702, 7.0)), (SWIGLUOAI, ("swigluoai", 1.0, 4.0))],
        ids=["silu", "swigluoai"],
    )
    def test_keys_reach_the_model_config(self, moe_hyperparam, expected, monkeypatch):
        cfg = model_builders.parse_model_config(
            {"transformer_config": {"model_type": "deepseek", "moe_hyperparam": dict(moe_hyperparam)}}
        )
        configs = []
        monkeypatch.setattr(model_builders, "DeepSeek", configs.append)
        model_builders.create_model(cfg)
        (config,) = configs
        assert (config.routed_expert_activation, config.swiglu_alpha, config.swiglu_limit) == expected


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
