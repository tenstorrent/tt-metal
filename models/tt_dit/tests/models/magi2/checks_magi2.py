# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""PCC / relative-RMSE checks shared by the MAGI-2 module tests. Set MAGI2_CHECKS=<file> to append one JSON line per
check (read by the stage results)."""

from __future__ import annotations

import json
import math
import os

import torch
from loguru import logger

# Accuracy bars (dit-agents stages/README.md, "Rules for every stage").
FP32_PCC, FP32_RMSE = 0.99999, 0.005
BF16_PCC, BF16_RMSE = 0.9999, 0.01
# Lowest bar allowed without a person's sign-off; used only with a measured reason recorded next to it.
FLOOR_PCC, FLOOR_RMSE = 0.9998, 0.02


def record(**record) -> None:
    path = os.environ.get("MAGI2_CHECKS")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps(record) + "\n")


def metrics(out: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    a = expected.detach().flatten().double()
    b = out.detach().flatten().double()
    cov = torch.cov(torch.stack([a, b]))
    pcc = (cov[0, 1] / (cov[0, 0].sqrt() * cov[1, 1].sqrt())).item()
    rmse = (torch.nn.functional.mse_loss(a, b).sqrt() / cov[0, 0].sqrt()).item()
    return pcc, rmse


def check(name: str, out, expected, *, pcc: float, rmse: float, asserted: bool = True, **details) -> bool:
    """Logs and records PCC and RMSE / std(expected) of `out` against `expected`; asserts both bars if `asserted`."""
    assert out.shape == expected.shape, f"{name}: shape {tuple(out.shape)} != {tuple(expected.shape)}"
    pcc_found, rmse_found = metrics(out, expected)
    passed = not math.isnan(pcc_found) and pcc_found >= pcc and rmse_found <= rmse
    logger.info(f"{name}: PCC {pcc_found:.7f} (>= {pcc}), RMSE/std {rmse_found:.2e} (<= {rmse}) {details}")
    for metric, value, threshold in (("pcc", pcc_found, pcc), ("rel_rmse", rmse_found, rmse)):
        record(name=name, metric=metric, value=value, threshold=threshold, passed=passed, asserted=asserted, **details)
    if asserted:
        assert passed, f"{name}: PCC {pcc_found:.7f} < {pcc} or RMSE/std {rmse_found:.2e} > {rmse}"
    return passed
