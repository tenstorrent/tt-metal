# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""E2b: blaze's RMSNorm op as is (models/demos/deepseek_v3_b1/micro_ops/rmsnorm), one core, one row [1, W]
(W/1024 32x32 tiles, the combine's row layout), CALLS calls for the device profiler. Accuracy vs torch."""
import os

import pytest
import torch
import ttnn
from models.demos.deepseek_v3_b1.micro_ops.rmsnorm.op import RMSNormSingleCore

CALLS = int(os.environ.get("CALLS", "6"))


@pytest.mark.parametrize("use_fp32", [False, True], ids=["bf16dest", "fp32dest"])
@pytest.mark.parametrize("width", [1024, 4096, 8192])
def test_e2b_blaze_rmsnorm(device, width, use_fp32):
    shape, tile = (1, width), ttnn.Tile([1, 32])
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.bfloat16)
    g = (1 + 0.05 * torch.randn(shape)).to(torch.bfloat16)
    ref = RMSNormSingleCore.golden(x, g, epsilon=1e-6)
    spec = ttnn.ShardSpec(ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))}), shape,
                          ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    mk = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc, tile=tile)
    tx, tg, to = mk(x), mk(g), mk(torch.zeros(shape, dtype=torch.bfloat16))
    for _ in range(CALLS):
        out = RMSNormSingleCore.op(tx, tg, to, epsilon=1e-6, numel=x.numel(), fp32_dest_acc_en=use_fp32)
    y = ttnn.to_torch(out)[:, :width].float()
    err = (y - ref.float()).abs().max().item()
    rel = ((y.pow(2).sum() / ref.float().pow(2).sum()).sqrt() - 1).item()
    print(f"E2B width={width} fp32={use_fp32} max_abs_err={err:.4g} scale_err={rel:+.4%}")
    assert err < 0.1
