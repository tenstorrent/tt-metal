# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared test helpers for Mol-1 Stage 2b/2c unit tests."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Optional

import torch
from loguru import logger

import ttnn

# Spec accuracy bars (spec.yaml version eb885b32b7)
BF16_PCC_THRESHOLD = 0.9999
BF16_RMSE_THRESHOLD = 0.01  # 1.0%
FP32_PCC_THRESHOLD = 0.99999
FP32_RMSE_THRESHOLD = 0.005  # 0.5%


def ensure_mol1_src_on_path() -> Path:
    """Locate upstream molence/Mol-1 source checkout and add to sys.path.

    Checks MOL1_SRC_DIR env var first, then standard run / localdev locations.
    Sets LAYERNORM_TYPE=torch so upstream uses pure-PyTorch OpenFoldLayerNorm on CPU,
    and installs pure-PyTorch shims for optional host-featurization packages (optree, rdkit)
    if they are absent from the TTNN Python environment.
    """
    os.environ.setdefault("LAYERNORM_TYPE", "torch")
    if "optree" not in sys.modules:
        try:
            import optree  # noqa: F401
        except ModuleNotFoundError:
            import types
            import torch.utils._pytree as _pytree

            shim = types.ModuleType("optree")
            shim.tree_map = _pytree.tree_map
            shim.tree_flatten = _pytree.tree_flatten
            sys.modules["optree"] = shim
    if "rdkit" not in sys.modules:
        try:
            import rdkit  # noqa: F401
        except ModuleNotFoundError:
            import types

            rdkit_mod = types.ModuleType("rdkit")
            chem_mod = types.ModuleType("rdkit.Chem")

            class _DummyPeriodicTable:
                def GetElementSymbol(self, atomic_num: int) -> str:
                    return f"E{atomic_num}"

            chem_mod.GetPeriodicTable = lambda: _DummyPeriodicTable()
            rdkit_mod.Chem = chem_mod
            sys.modules["rdkit"] = rdkit_mod
            sys.modules["rdkit.Chem"] = chem_mod
    candidates = []
    if os.environ.get("MOL1_SRC_DIR"):
        candidates.append(Path(os.environ["MOL1_SRC_DIR"]))
    # Check relative to current TT_METAL_HOME parent (IRD layout: <run>/tt-metal & <run>/mol1-src)
    tt_metal_home = os.environ.get("TT_METAL_HOME")
    if tt_metal_home:
        candidates.append(Path(tt_metal_home).parent / "mol1-src")
    # Standard repo root parent
    repo_root = Path(__file__).resolve().parents[4]
    candidates.append(repo_root.parent / "mol1-src")
    candidates.append(repo_root.parent.parent / "mol1-src")
    for cand in candidates:
        if (cand / "mol" / "model").is_dir():
            cand_str = str(cand)
            if cand_str not in sys.path:
                sys.path.insert(0, cand_str)
            return cand
    raise RuntimeError(
        "Could not locate upstream molence/Mol-1 source checkout (mol/model). "
        f"Set MOL1_SRC_DIR env var. Checked: {[str(c) for c in candidates]}"
    )


def compute_quality_metrics(ref: torch.Tensor, actual: torch.Tensor) -> tuple[float, float, float]:
    """Return ``(pcc, relative_rmse, max_abs_err)`` between ``ref`` and ``actual`` in float64."""
    assert ref.shape == actual.shape, f"Shape mismatch: ref {ref.shape} vs actual {actual.shape}"
    a = ref.detach().cpu().flatten().to(torch.float64)
    b = actual.detach().cpu().flatten().to(torch.float64)
    if torch.isnan(b).any() or torch.isinf(b).any():
        return float("nan"), float("inf"), float("inf")
    diff = a - b
    max_abs = diff.abs().max().item()
    rmse = torch.sqrt(torch.mean(diff * diff)).item()
    std_a = a.std(unbiased=True).item()
    std_b = b.std(unbiased=True).item()
    if std_a == 0.0 and std_b == 0.0:
        pcc = 1.0 if max_abs == 0.0 else 0.0
        rel_rmse = 0.0 if max_abs == 0.0 else float("inf")
    elif std_a == 0.0 or std_b == 0.0:
        pcc = 0.0
        rel_rmse = float("inf") if std_a == 0.0 else rmse / std_a
    else:
        cov = torch.cov(torch.stack([a, b])).numpy()
        pcc = float(cov[0, 1] / (math.sqrt(cov[0, 0]) * math.sqrt(cov[1, 1])))
        rel_rmse = rmse / std_a
    return pcc, rel_rmse, max_abs


def check_accuracy(
    ref: torch.Tensor,
    actual: torch.Tensor,
    *,
    dtype: ttnn.DataType,
    name: str = "op",
    pcc_threshold: Optional[float] = None,
    rmse_threshold: Optional[float] = None,
) -> tuple[float, float, float]:
    """Assert PCC and relative RMSE/std against Mol-1 spec thresholds and log metrics."""
    if pcc_threshold is None:
        pcc_threshold = FP32_PCC_THRESHOLD if dtype == ttnn.float32 else BF16_PCC_THRESHOLD
    if rmse_threshold is None:
        rmse_threshold = FP32_RMSE_THRESHOLD if dtype == ttnn.float32 else BF16_RMSE_THRESHOLD

    pcc, rel_rmse, max_abs = compute_quality_metrics(ref, actual)
    msg = (
        f"[{name}] dtype={dtype} shape={tuple(ref.shape)} "
        f"PCC={pcc:.6f} (bar>={pcc_threshold}) "
        f"RMSE/std={rel_rmse * 100:.4f}% (bar<={rmse_threshold * 100:.2f}%) "
        f"max_abs={max_abs:.3e}"
    )
    logger.info(msg)
    print(msg, flush=True)
    assert not math.isnan(pcc) and pcc >= pcc_threshold, f"PCC check failed: {msg}"
    assert not math.isnan(rel_rmse) and rel_rmse <= rmse_threshold, f"RMSE/std check failed: {msg}"
    return pcc, rel_rmse, max_abs
