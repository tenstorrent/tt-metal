# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""compute_kernel_lib::reduce with ReduceFp32Mode::Accurate on Quasar.

Accurate sends a Float32 REDUCE_ROW or REDUCE_COL to the SFPU path: each input tile is copied into DEST and folded
into a running result there (add, max or min), and the within-tile reduce runs on the SFPU. With the input ring
unpacked to Dest the copy keeps every fp32 bit, so MAX and MIN are exact and SUM is off by fp32 rounding only. Unpacked
to the source registers, the input goes through tf32 first; those cells check the path still runs, at the tf32
tolerance. REDUCE_SCALAR stays on the FPU in either mode.

REDUCE_COL spans two DEST chunks (the SFPU path keeps one DEST tile for its work, so a chunk is 3 tiles), and with four
compute threads the input comes through a STRIDED ring.
"""

import pytest
import torch

import ttnn

import tests.ttnn.unit_tests.kernel_lib.reduce.quasar_reduce_lib as lib


@pytest.fixture(autouse=True)
def require_quasar(device):
    if "quasar" not in ttnn.get_arch_name():
        pytest.skip("Quasar only")


def fp32_input(case, seed=3):
    """Values around 1 that need all of fp32's mantissa: tf32 truncation moves each by up to 1e-3 relative."""
    torch.manual_seed(seed)
    shape = (case.units * case.Ht * lib.TILE, case.Wt * lib.TILE)
    return (1.0 + torch.randn(shape) + 1e-4 * torch.rand(shape)).float()


def max_relative_error(case, got, expected):
    return ((lib.values(case, got) - expected).abs() / expected.abs().clamp(min=1e-6)).max().item()


@pytest.mark.parametrize("threads", [1, 4], ids=["C1", "C4"])
@pytest.mark.parametrize("policy", ["WaitAndPopPerTile", "BulkWaitBulkPop", "WaitUpfrontNoPop"])
@pytest.mark.parametrize("pool", ["SUM", "MAX", "MIN"])
@pytest.mark.parametrize("dim", ["REDUCE_ROW", "REDUCE_COL"])
def test_accurate_keeps_fp32(device, dim, pool, policy, threads):
    case = lib.Reduce(
        dim=dim,
        pool=pool,
        policy=policy,
        fp32_mode="Accurate",
        dtype=ttnn.float32,
        unpack_to_dest=True,
        threads=threads,
        Ht=3,
        Wt=6,
        units=4,
    )
    x = fp32_input(case)
    error = max_relative_error(case, lib.run(device, case, x), lib.reference(case, x))
    assert error <= (1e-6 if pool == "SUM" else 0.0), f"max relative error {error:.3e}"


@pytest.mark.parametrize("post", [None, "recip"], ids=["none", "recip"])
@pytest.mark.parametrize("pool", ["SUM", "MAX"])
@pytest.mark.parametrize("dim", ["REDUCE_ROW", "REDUCE_COL", "REDUCE_SCALAR"])
def test_accurate_through_source_registers(device, dim, pool, post):
    case = lib.Reduce(dim=dim, pool=pool, fp32_mode="Accurate", dtype=ttnn.float32, post=post, Ht=3, Wt=6, units=2)
    x = fp32_input(case)
    error = max_relative_error(case, lib.run(device, case, x), lib.reference(case, x))
    assert error <= 2e-3, f"max relative error {error:.3e}"


@pytest.mark.parametrize("pool", ["SUM", "MAX"])
@pytest.mark.parametrize("dim", ["REDUCE_ROW", "REDUCE_COL"])
def test_accurate_with_post_reduce(device, dim, pool):
    case = lib.Reduce(
        dim=dim,
        pool=pool,
        fp32_mode="Accurate",
        dtype=ttnn.float32,
        unpack_to_dest=True,
        post="recip",
        Ht=3,
        Wt=6,
        units=2,
    )
    x = fp32_input(case)
    error = max_relative_error(case, lib.run(device, case, x), lib.reference(case, x))
    assert error <= 1e-3, f"max relative error {error:.3e}"
