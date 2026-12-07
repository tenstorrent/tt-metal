# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Accuracy check shared by the MAGI-2 tests: PCC and RMSE / std of the reference, logged and asserted."""

import torch
from loguru import logger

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
