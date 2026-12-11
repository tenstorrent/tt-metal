# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""The broadcast rules K5 / K6 / K7 (DESIGN.md §1.2 K6, GRD 2026-12-02), through the C++ op (device/amm_guard.hpp).

Needs a Blackhole die: the C++ op plans and launches one shape per mode through its launch check (a violation raises).
The rule's hand-built refuse / pass cases (bcast_tree, mcast_violations) ran here against the Python planner's copy of
the rule until it was removed (DESIGN.md §2.34); the C++ rule's own gtest has the same cases but is not in this tree
yet (DESIGN.md §4 NPY-2).
"""
import importlib

import pytest


# ------------------------------------------------------------------------------------------------------ device
@pytest.fixture(scope="module")
def amm():
    ttnn = pytest.importorskip("ttnn")
    return ttnn, importlib.import_module("ttnn.experimental.automatmul")


@pytest.mark.parametrize(
    "K,N,M,io",
    [
        (4096, 14336, 1, "dram"),  # BANDS decode
        (2560, 4160, 128, "l1"),  # BANDS P2 / 1D
        (4096, 4096, 512, "dram"),  # 2D
        (8192, 3584, 256, "l1"),  # 1D / 2D
        (2560, 256, 4096, "dram"),  # ROWS
    ],
)
def test_device_plans_pass_launch_check(device, amm, K, N, M, io):
    """Plan and launch through the C++ op: the launch check runs on the built program (a violation raises)."""
    import torch

    ttnn, A = amm
    mc_ = ttnn.L1_MEMORY_CONFIG if io == "l1" else ttnn.DRAM_MEMORY_CONFIG
    torch.manual_seed(0)
    w = torch.randn(K, N) / K**0.5
    x = torch.randn(1, 1, M, K) * 0.5
    W = A.prepare_weight(device, w, dtype=ttnn.bfloat8_b, math_fidelity="LoFi")
    xt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc_)
    y = ttnn.to_torch(A.matmul(xt, W, memory_config=mc_)).float()
    ref = x.float() @ w.float()
    pcc = torch.corrcoef(torch.stack([y.flatten(), ref.flatten()]))[0, 1].item()
    assert pcc > 0.99, pcc
