# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Shared by the MAGI-2 tests: the accuracy check (PCC and RMSE / std of the reference, logged and asserted) and the
device MoE's last expert choice."""

import torch
from loguru import logger

from models.tt_dit.utils import tensor

BF16_PCC, BF16_RMSE = 0.9999, 0.01
FP32_PCC, FP32_RMSE = 0.99999, 0.005
# Long bf16 reductions (attention over many keys, full layers): the floor the bf16 reference itself reaches.
FLOOR_PCC, FLOOR_RMSE = 0.9998, 0.02


def check(label: str, out, expected, *, pcc: float, rmse: float, asserted: bool = True, **info) -> None:
    out = torch.as_tensor(out).double().flatten()
    expected = torch.as_tensor(expected).double().flatten()
    got_pcc = torch.corrcoef(torch.stack([out, expected]))[0, 1].item()
    got_rmse = ((out - expected).pow(2).mean().sqrt() / expected.std()).item()
    extra = " ".join(f"{k}={v}" for k, v in info.items())
    logger.info(f"{label}: PCC {got_pcc:.6f} RMSE/std {got_rmse:.4%} {extra}")
    if asserted:
        assert (
            got_pcc >= pcc and got_rmse <= rmse
        ), f"{label}: PCC {got_pcc:.6f} < {pcc} or RMSE/std {got_rmse:.4%} > {rmse:.2%}"


def device_topk(moe, n: int) -> torch.Tensor:
    """The routed experts' (CoreMultiHeadMoE) last top-k choice as [heads, n, k], expert ids within each head."""
    lay = moe.layout
    routing = tensor.to_torch(moe.last_routing, mesh_axes=[lay.tp_axis, lay.sp_axis, None])
    return routing[:, :n, : moe.top_k].to(torch.int64) % moe.num_experts
