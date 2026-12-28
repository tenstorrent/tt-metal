# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Shared settings of the Ming-Image tests.

Weights: MING_WEIGHTS (a local checkpoint directory), else the Hugging Face repo (downloaded once, cached).
Reference tensors: MING_REFERENCE, a directory with the outputs of the scripts in `reference/` (see its README); the
tests that need them skip without it.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
from loguru import logger

from models.tt_dit.pipelines.ming_image.pipeline_ming_image import device_params, resolve_weights_dir

MESH_SHAPE = (4, 8)
DEVICE_PARAMS = {**device_params(MESH_SHAPE), "require_exact_physical_num_devices": True}
# SP 4 on mesh axis 0, TP 8 on mesh axis 1
SP_AXIS, TP_AXIS = 0, 1

# The spec prompts (spec/spec.yaml).
PROMPTS = [
    "A minimalist e-commerce hero image of a matte white ceramic coffee mug on a pale oak table, soft morning light "
    'from the left, the headline "Slow Mornings" in clean sans-serif type above the mug.',
    "A modern mobile app login screen for a travel company, teal and coral palette, a mountain illustration at the "
    'top, email and password fields, and a rounded "Sign in" button.',
]
# CLIP score (open_clip ViT-B/32) floors: the CPU reference's own score on each prompt (seed 0, 2048x2048, 12 steps;
# 40.63 and 38.77) minus 3.
CLIP_FLOORS = [37.63, 35.77]

# The bars of the Ideogram 4 transformer tests, whose precision settings Ming uses.
PCC_BAR = 0.99
RRMSE_BAR = 0.05


def weights_dir() -> Path:
    return resolve_weights_dir()


def reference_dir(name: str, marker: str = "manifest.json", *, required: bool = True) -> Path | None:
    """`MING_REFERENCE/<name>` if it holds `marker`; else skip the test, or None if not `required`."""
    root = os.environ.get("MING_REFERENCE")
    folder = Path(root) / name if root is not None else None
    if folder is None or not (folder / marker).exists():
        if required:
            pytest.skip(f"no reference tensors in {folder}" if root else "MING_REFERENCE not set")
        return None
    return folder


def load(folder: Path, name: str) -> torch.Tensor:
    return torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True)


def metrics(ref: torch.Tensor, out: torch.Tensor) -> tuple[float, float]:
    """(PCC, RMSE / std(ref))."""
    a = ref.detach().flatten().to(torch.float64)
    b = out.detach().flatten().to(torch.float64)
    if not torch.isfinite(b).all():
        return float("nan"), float("nan")
    a0, b0 = a - a.mean(), b - b.mean()
    return (a0 @ b0 / (a0.norm() * b0.norm())).item(), ((a - b).pow(2).mean().sqrt() / a.std()).item()


class Checks:
    """Logs every comparison and fails at the end, so one run reports all of them."""

    def __init__(self, test: str) -> None:
        self.test = test
        self.failed: list[str] = []

    def __call__(
        self, case: str, ref: torch.Tensor, out: torch.Tensor, *, pcc=PCC_BAR, rrmse=RRMSE_BAR, gate: bool = True
    ) -> tuple[float, float]:
        p, r = metrics(ref, out)
        ok = p >= pcc and r <= rrmse
        tag = ("PASS" if ok else "FAIL") if gate else "INFO"
        logger.info(
            f"{self.test} | {case}: PCC {p:.6f}, RMSE/std {r * 100:.3f} % (bars {pcc}, {rrmse * 100:.1f} %) {tag}"
        )
        if gate and not ok:
            self.failed.append(f"{case}: PCC {p:.6f}, RMSE/std {r * 100:.3f} %")
        return p, r

    def expect(self, case: str, ok: bool, detail: str = "") -> None:
        logger.info(f"{self.test} | {case}: {detail} {'PASS' if ok else 'FAIL'}")
        if not ok:
            self.failed.append(f"{case}: {detail}")

    def finish(self) -> None:
        assert not self.failed, f"{self.test}: " + "; ".join(self.failed)
