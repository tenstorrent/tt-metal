# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tests of matmul's fused activations (relu, gelu, silu) and of its `core_grid` argument.

- the activation is applied to the finished sum in DEST once per unit, on every path: several units per NEO (the
  matmul is re-initialised after the SFPU of the previous unit), several K-chunks, the per-NEO regime and the
  shared one (a round's strips read once into rings every NEO of the cluster sees);
- a core grid is a hint: it gives the same result as the call without one (at the same fidelity), and is refused
  beside a program config; an unknown activation and two activations at once are refused.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.matmul.matmul_test_utils import (
    HIFI4,
    allocate_result,
    check,
    program_config,
    random_operands,
    read,
    reference,
    run_program,
)
from ttnn.operations.generated.matmul import matmul
from ttnn.operations.generated.matmul.matmul_program_artifacts import THREAD_PLAN


@pytest.mark.parametrize("activation", ["relu", "gelu", "silu"])
@pytest.mark.parametrize(
    "M, K, N, knobs",
    [
        # one NEO computes 8 units in 8 rounds, two K-chunks each: the matmul re-init after every unit's SFPU
        pytest.param(
            128,
            128,
            64,
            {"threads": (1, 1, 1), "max_clusters": 1, "sub_block": (1, 1), "k_block_tiles": 2, "shared": False},
            id="per_neo_8rounds_2kchunks",
        ),
        # four NEOs, several rounds each, in the shared regime (the strips of a round read once for all its NEOs)
        pytest.param(
            256, 64, 128, {"threads": THREAD_PLAN, "max_clusters": 2, "sub_block": (1, 1)}, id="plan_multi_round"
        ),
        # a unit of several tiles: every DEST tile of the unit is activated
        pytest.param(128, 64, 128, {"threads": (1, 1, 1), "max_clusters": 1, "sub_block": (2, 2)}, id="unit_2x2"),
    ],
)
def test_activation_every_unit(device, activation, M, K, N, knobs):
    """The op's program with the planning knobs of `create_program_artifacts` pinned (the public op takes none of
    them)."""
    ta, tb, a, b = random_operands(device, (1, 1, M, K), (1, 1, K, N))
    got = read(run_program(a, b, allocate_result(a, b), HIFI4, activation=activation, **knobs))
    check(got, reference(ta, tb, activation=activation), 0.999)
    if activation == "relu":
        assert (got >= 0).all()


def test_core_grid_is_a_hint(device):
    """The same result as without the grid, at the same fidelity."""
    _, _, a, b = random_operands(device, (1, 1, 64, 128), (1, 1, 128, 96))
    plain = ttnn.to_torch(matmul(a, b, compute_kernel_config=HIFI4))
    hinted = ttnn.to_torch(matmul(a, b, compute_kernel_config=HIFI4, core_grid=ttnn.CoreGrid(y=1, x=2)))
    assert torch.equal(plain, hinted)


def test_rejections(device, expect_error):
    _, _, a, b = random_operands(device, (1, 1, 32, 64), (1, 1, 64, 128))
    # a core grid beside a program config
    with expect_error(ValueError, "matmul: core_grid and program_config are mutually exclusive"):
        matmul(a, b, core_grid=ttnn.CoreGrid(y=1, x=2), program_config=program_config("unified"))
    # an activation the op does not have
    with expect_error(NotImplementedError, "matmul: activation='swish' not in SUPPORTED"):
        matmul(a, b, activation="swish")
    # two activations at once: the argument's and the program config's fused one ("silu+relu")
    with expect_error(NotImplementedError, "matmul: activation='silu"):
        matmul(a, b, activation="relu", program_config=program_config("unified", fused_activation="silu"))
