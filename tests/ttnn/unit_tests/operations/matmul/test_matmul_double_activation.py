# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
A program config's fused_activation and the activation argument together (#35060).

When both are given the program config's fused_activation runs, once:
- the same activation in the activation argument is dropped (with a warning);
- a different activation is an error, rather than running both.
An activation argument with a program config that has no fused_activation runs after the matmul.
A program config cannot be combined with a core grid, so these tests give no core grid.
"""

import pytest
import torch
import ttnn
from tests.ttnn.utils_for_testing import assert_numeric_metrics

M, K, N = 32, 64, 128
SILU = ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)


def _1d_config(fused_activation):
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(8, 4),
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=4,
        out_block_h=1,
        out_block_w=4,
        per_core_M=1,
        per_core_N=4,
        fuse_batch=True,
        fused_activation=fused_activation,
        mcast_in0=True,
    )


def _reuse_config():
    """A program config type with no fused_activation field."""
    return ttnn.MatmulMultiCoreReuseProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(1, 1),
        in0_block_w=K // 32,
        out_subblock_h=1,
        out_subblock_w=4,
        per_core_M=M // 32,
        per_core_N=N // 32,
    )


def _inputs(device, b_shape=(K, N)):
    torch.manual_seed(0)
    # Small values, where silu(x) ~ x / 2: applying it twice is clearly different from once.
    a = torch.randn((1, M, K), dtype=torch.bfloat16) * 0.1
    b = torch.randn(b_shape, dtype=torch.bfloat16) * 0.1
    put = lambda t: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=device)
    return a, b, put(a), put(b)


def _run(op, a_t, b_t, **kwargs):
    if op == "matmul":
        return ttnn.to_torch(ttnn.matmul(a_t, b_t, **kwargs)).float()
    return ttnn.to_torch(ttnn.linear(a_t, b_t, **kwargs)).float()


def _assert_applied_once(output, product, golden):
    """The output is golden(product), not golden(golden(product)).

    With a program config the matmul runs at LoFi fidelity, which on its own gives a relative Frobenius error of
    about 0.025. The activation applied twice gives 0.2 to 0.5, so the Frobenius threshold tells once from twice.
    LoFi errors reach 0.08 where the activation applied twice differs by about as much, so allclose only catches
    gross errors here.
    """
    assert_numeric_metrics(
        golden(product),
        output,
        atol=0.2,
        rtol=0.05,
        frobenius_threshold=0.1,
        pcc_threshold=0.998,
    )


@pytest.mark.parametrize("op", ["matmul", "linear"])
@pytest.mark.parametrize("activation", ["silu", SILU], ids=["string", "unary_with_param"])
def test_same_activation_in_both_runs_once(device, op, activation):
    a, b, a_t, b_t = _inputs(device)
    output = _run(op, a_t, b_t, program_config=_1d_config(SILU), activation=activation)
    _assert_applied_once(output, a.float() @ b.float(), torch.nn.functional.silu)


@pytest.mark.parametrize("op", ["matmul", "linear"])
def test_different_activations_in_both_is_an_error(device, op, expect_error):
    _, _, a_t, b_t = _inputs(device)
    with expect_error(RuntimeError, "different activations"):
        _run(op, a_t, b_t, program_config=_1d_config(SILU), activation="relu")


@pytest.mark.parametrize(
    "op_type, activation, golden",
    [
        # "gelu" is GELU with 0: the exact version, as for GELU without parameters.
        (ttnn.UnaryOpType.GELU, "gelu", torch.nn.functional.gelu),
        # "gelu_tanh" has no parameters; GELU_TANH without parameters is the accurate version.
        (ttnn.UnaryOpType.GELU_TANH, "gelu_tanh", lambda x: torch.nn.functional.gelu(x, approximate="tanh")),
        # "sigmoid" is SIGMOID with vector mode RC, the mode the kernel runs a sigmoid without parameters in.
        (ttnn.UnaryOpType.SIGMOID, "sigmoid", torch.sigmoid),
    ],
    ids=["gelu", "gelu_tanh", "sigmoid"],
)
def test_activation_without_params_is_the_same_as_its_string(device, op_type, activation, golden):
    """An activation without parameters and its string, which gives parameters, run the same kernel."""
    a, b, a_t, b_t = _inputs(device)
    config = _1d_config(ttnn.UnaryWithParam(op_type))
    output = _run("linear", a_t, b_t, program_config=config, activation=activation)
    _assert_applied_once(output, a.float() @ b.float(), golden)


def test_approximate_gelu_and_gelu_string_are_different(device, expect_error):
    """Approximate GELU and "gelu" (exact) are different activations."""
    _, _, a_t, b_t = _inputs(device)
    config = _1d_config(ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU, 1.0))
    with expect_error(RuntimeError, "different activations"):
        _run("linear", a_t, b_t, program_config=config, activation="gelu")


@pytest.mark.parametrize("op", ["matmul", "linear"])
@pytest.mark.parametrize("config", ["1d_without_fused_activation", "reuse_without_field"])
def test_activation_with_config_without_fused_activation_runs_once(device, op, config):
    """The activation argument runs after the matmul."""
    if config == "1d_without_fused_activation":
        a, b, a_t, b_t = _inputs(device)
        program_config = _1d_config(None)
    else:
        # The reuse config needs inputs of the same rank.
        a, b, a_t, b_t = _inputs(device, b_shape=(1, K, N))
        program_config = _reuse_config()
    output = _run(op, a_t, b_t, program_config=program_config, activation="silu")
    _assert_applied_once(output, a.float() @ b.float(), torch.nn.functional.silu)


def test_same_activation_with_post_processed_bias_runs_once(device):
    """Batched weights put the bias in an add after the matmul, and the fused_activation after that add."""
    torch.manual_seed(0)
    a = torch.randn((1, 2, 64, 128), dtype=torch.bfloat16) / 4
    w = torch.randn((1, 2, 128, 64), dtype=torch.bfloat16) / 4
    bias = torch.randn((1, 1, 1, 64), dtype=torch.bfloat16)
    put = lambda t: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=device)
    config = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(2, 2),
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=1,
        per_core_M=1,
        per_core_N=1,
        transpose_mcast=False,
        fuse_batch=False,
        fused_activation=SILU,
    )
    output = ttnn.to_torch(
        ttnn.linear(put(a), put(w), bias=put(bias), program_config=config, activation="silu")
    ).float()
    _assert_applied_once(output, a.float() @ w.float() + bias.float(), torch.nn.functional.silu)
