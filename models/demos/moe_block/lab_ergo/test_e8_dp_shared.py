# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Lab E8: the shared expert data-parallel (no TP split) with generic ops, one chip: y = relu(x Wu)^2 Wd on the chip's
own rows (x [M, H] bf16, Wu [H, Is], Wd [Is, H] bf4), for the head's shared expert at Ergo's H 8192 / Is 8192.

  E8_ROWS (default 160,320,640), E8_CALLS; time with --profile (tracy) - the matmuls' device kernel durations.
"""
import os

import pytest
import torch
import ttnn
from loguru import logger

from models.common.utility_functions import comp_pcc

H, IS = 8192, int(os.environ.get("E8_IS", "8192"))
ROWS = [int(r) for r in os.environ.get("E8_ROWS", "160,320,640").split(",")]
CALLS = int(os.environ.get("E8_CALLS", "5"))


def _cfg(device, fid):
    return ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=getattr(ttnn.MathFidelity, fid), fp32_dest_acc_en=True, packer_l1_acc=True
    )


@pytest.mark.parametrize("device_params", [{"l1_small_size": 0}], indirect=True)
@pytest.mark.parametrize("rows", ROWS)
def test_e8_dp_shared(device, rows):
    torch.manual_seed(0)
    x = torch.randn(rows, H)
    wu = torch.randn(H, IS) * H**-0.5
    wd = torch.randn(IS, H) * IS**-0.5
    xt = ttnn.from_torch(x.reshape(1, 1, rows, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    wut = ttnn.from_torch(wu.reshape(1, 1, H, IS), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=device)
    wdt = ttnn.from_torch(wd.reshape(1, 1, IS, H), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = _cfg(device, os.environ.get("E8_FID", "LoFi"))
    hdt = getattr(ttnn, os.environ.get("E8_H_DTYPE", "bfloat8_b"))

    def run():
        h = ttnn.linear(xt, wut, compute_kernel_config=cfg, dtype=hdt, activation="relu")
        h2 = ttnn.square(h)
        ttnn.deallocate(h)
        y = ttnn.linear(h2, wdt, compute_kernel_config=cfg, dtype=ttnn.bfloat16)
        ttnn.deallocate(h2)
        return y

    y = run()
    q = lambda w: ttnn.to_torch(ttnn.from_torch(w, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)).float()  # noqa
    ref = torch.relu(x.bfloat16().float() @ q(wu)).square() @ q(wd)
    ok, pcc = comp_pcc(ref, ttnn.to_torch(y).float().reshape(rows, H), 0.99)
    logger.info(f"E8 rows {rows}: pcc {pcc}")
    ttnn.deallocate(y)
    for _ in range(CALLS):
        ttnn.deallocate(run())
    ttnn.synchronize_device(device)
    assert ok
