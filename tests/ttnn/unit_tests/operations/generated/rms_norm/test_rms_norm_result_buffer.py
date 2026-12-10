# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The result's buffer and a stated default program config.

  * an interleaved input's result goes to the interleaved buffer `memory_config` names (the other one included), on
    the rows path and on the interleaved W split; the input is left as it was;
  * a LayerNormDefaultProgramConfig beside an interleaved input asks for the same result as None, its legacy_* fields
    being hints; `use_welford=True` and a default config beside a sharded input are refused;
  * host: the L1 budget is taken with the result's buffer (an L1 result of a DRAM input is counted, a DRAM result of
    an L1 input is not).
"""

import pytest
import torch

import ttnn
from ttnn.operations._op_placement import memory_axes
from ttnn.operations.generated.rms_norm import rms_norm
from ttnn.operations.generated.rms_norm import rms_norm_program_artifacts as artifacts

from tests.ttnn.unit_tests.operations.generated.rms_norm.rms_norm_test_utils import (
    memory_config_for,
    pcc,
    reference,
)

TILE = ttnn.TILE_LAYOUT
BUFFERS = {"DRAM": ttnn.DRAM_MEMORY_CONFIG, "L1": ttnn.L1_MEMORY_CONFIG}


@pytest.mark.parametrize("shape", [(1, 1, 64, 256), (1, 1, 32, 2048)], ids=["rows", "split"])
@pytest.mark.parametrize("source,target", [("DRAM", "L1"), ("L1", "DRAM"), ("DRAM", "DRAM"), ("L1", "L1")])
def test_result_in_named_buffer(device, shape, source, target):
    eps = 1e-5
    tx = torch.randn(shape, dtype=torch.bfloat16)
    tg = torch.randn(shape[-1], dtype=torch.bfloat16)
    x = ttnn.from_torch(tx, layout=TILE, device=device, memory_config=BUFFERS[source])
    g = ttnn.from_torch(tg, layout=TILE, device=device)
    y = rms_norm(x, epsilon=eps, weight=g, memory_config=BUFFERS[target])
    assert memory_axes(y) == {"memory_config": target, "sharding": "interleaved"}
    assert memory_axes(x) == {"memory_config": source, "sharding": "interleaved"}
    assert pcc(ttnn.to_torch(y), reference(tx, eps, weight=tg)) > 0.999
    assert torch.equal(ttnn.to_torch(x), tx)  # the input is untouched


@pytest.mark.parametrize("hints", [{}, {"legacy_reduction": True}, {"legacy_rsqrt": True}])
def test_default_program_config_is_none(device, hints):
    eps = 1e-5
    tx = torch.randn((1, 1, 64, 256), dtype=torch.bfloat16)
    tg = torch.randn(256, dtype=torch.bfloat16)
    x = ttnn.from_torch(tx, layout=TILE, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    g = ttnn.from_torch(tg, layout=TILE, device=device)
    stated = ttnn.to_torch(
        rms_norm(x, epsilon=eps, weight=g, program_config=ttnn.LayerNormDefaultProgramConfig(**hints))
    )
    plain = ttnn.to_torch(rms_norm(x, epsilon=eps, weight=g))
    assert torch.equal(stated, plain)


def test_default_program_config_refusals(device, expect_error):
    x = ttnn.from_torch(torch.randn((1, 1, 32, 64), dtype=torch.bfloat16), layout=TILE, device=device)
    with expect_error(ValueError, "Welford's algorithm is not supported"):
        rms_norm(x, program_config=ttnn.LayerNormDefaultProgramConfig(use_welford=True))
    shape = (1, 1, 32, 128)
    sharded = ttnn.from_torch(
        torch.randn(shape, dtype=torch.bfloat16),
        layout=TILE,
        device=device,
        memory_config=memory_config_for(device, shape, "width"),
    )
    with expect_error(ValueError, "a sharded input takes a LayerNormShardedMultiCoreProgramConfig"):
        rms_norm(sharded, program_config=ttnn.LayerNormDefaultProgramConfig())


def test_budget_counts_the_result_buffer(device):
    """An L1 result is an L1 tensor beside the rings; a DRAM result of an L1 input is not."""
    shape = (1, 1, 256, 1024)
    grid = device.compute_with_storage_grid_size()
    cores = grid.x * grid.y
    x_dram = ttnn.from_torch(
        torch.randn(shape, dtype=torch.bfloat16), layout=TILE, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    x_l1 = ttnn.from_torch(
        torch.randn(shape, dtype=torch.bfloat16), layout=TILE, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    per_core = artifacts.l1_tensor_bytes((x_l1,), cores)
    assert per_core > 0
    assert artifacts.l1_tensor_bytes((x_dram, artifacts.Placed(x_dram, ttnn.L1_MEMORY_CONFIG)), cores) == per_core
    assert artifacts.l1_tensor_bytes((x_l1, artifacts.Placed(x_l1, ttnn.DRAM_MEMORY_CONFIG)), cores) == per_core
    assert artifacts.l1_tensor_bytes((x_l1, artifacts.Placed(x_l1, ttnn.L1_MEMORY_CONFIG)), cores) == 2 * per_core
    assert artifacts.plan_bound(x_l1, artifacts.Placed(x_l1, ttnn.DRAM_MEMORY_CONFIG)) == "dram"
    assert artifacts.plan_bound(x_l1, artifacts.Placed(x_l1, ttnn.L1_MEMORY_CONFIG)) == "compute"
