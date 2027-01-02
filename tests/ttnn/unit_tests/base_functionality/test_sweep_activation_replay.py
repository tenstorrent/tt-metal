# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import ttnn

from tests.sweep_framework.sweep_utils.op_kwargs_utils import _parse_unary_with_param
from tests.sweep_framework.sweeps.model_traced.conv2d_model_traced import _parse_conv_config


@pytest.mark.parametrize(
    "args",
    [
        (),
        (0.1,),
        (1.0,),
        (-3,),
        (2**31,),
        (-0.0,),
        (1e-7,),
        (1e20,),
        (float("inf"),),
        (float("-inf"),),
        (float("nan"),),
        (0.5, 6.0),
        (-6, 6),
    ],
    ids=str,
)
def test_sweep_replay_keeps_activation_params(args):
    op = ttnn.UnaryOpType.MUL_UNARY_SFPU
    for activation in (
        ttnn.UnaryWithParam(op, *args),
        ttnn.Conv2dConfig(activation=ttnn.UnaryWithParam(op, *args)).activation,
    ):
        traced = {"type": type(activation).__name__, "value": repr(activation)}
        replayed = _parse_unary_with_param(traced)
        # A float-only activation replays as ttnn.UnaryWithParam, so compare everything after the class name.
        assert repr(replayed).split("(", 1)[1] == repr(activation).split("(", 1)[1]


@pytest.mark.parametrize("args", [(-3,), (2**31,), (2**32 - 1,), (-6, 6)], ids=str)
def test_sweep_replay_keeps_integer_params_as_int(args):
    activation = ttnn.UnaryWithParam(ttnn.UnaryOpType.MUL_UNARY_SFPU, *args)
    replayed = _parse_unary_with_param({"type": "UnaryWithParam", "value": repr(activation)})
    assert replayed.params == list(args)
    assert all(type(p) is int for p in replayed.params)


def test_sweep_replay_accepts_legacy_param_format():
    traced = {"type": "UnaryWithParam", "value": "UnaryWithParam(op_type=UnaryOpType::LEAKY_RELU, param=0.25)"}
    assert _parse_unary_with_param(traced).params == [0.25]


@pytest.mark.parametrize("op, args", [("RELU", ()), ("GELU", (1.0,)), ("SILU", ()), ("SIGMOID", (4.0, 1.0))])
def test_conv2d_replay_keeps_activation_params(op, args):
    config = ttnn.Conv2dConfig(activation=ttnn.UnaryWithParam(getattr(ttnn.UnaryOpType, op), *args))
    replayed = _parse_conv_config({"type": "Conv2dConfig", "value": repr(config)})
    assert repr(replayed.activation) == repr(config.activation)
