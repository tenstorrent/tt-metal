# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared float32 NumPy references and block-diagonal masks for LoRA tests."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def block_diagonal_mask(
    rows: Sequence[int],
    adapted: Sequence[bool],
    rank: int,
    *,
    tp: int = 1,
) -> np.ndarray:
    """Block-diagonal mask for ``LoraBlocks(rows, adapted)`` in device row order.

    With ``tp == 1``, rows follow ``[seg_0; seg_1; ...]``. With ``tp > 1``, each of the ``tp`` devices holds its
    ``size // tp`` slice of every segment in order: ``[seg_0_d; seg_1_d; ...]``.
    """
    slots = sum(adapted)
    out_rows: list[np.ndarray] = []
    for _ in range(tp):
        slot = 0
        for size, is_adapted in zip(rows, adapted, strict=True):
            row = np.zeros(slots * rank, dtype=np.float32)
            if is_adapted:
                row[slot * rank : (slot + 1) * rank] = 1.0
                slot += 1
            out_rows.extend([row] * (size // tp))
    return np.stack(out_rows)


def lora_linear_reference_grads(
    x: np.ndarray,
    w: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    dY: np.ndarray,
    scaling: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(dA, dB, dx)`` of ``x @ W^T + scaling * (x @ A^T) @ B^T`` for upstream grad ``dY``."""
    h = x @ a.T
    dh = scaling * dY @ b
    return dh.T @ x, scaling * dY.T @ h, dY @ w + dh @ a


def swiglu_lora_reference(
    x: np.ndarray,
    w1: np.ndarray,
    a1: np.ndarray,
    b1: np.ndarray,
    w3: np.ndarray,
    a3: np.ndarray,
    b3: np.ndarray,
    w2: np.ndarray,
    a2: np.ndarray,
    b2: np.ndarray,
    dY: np.ndarray,
    scaling: float,
) -> tuple[
    np.ndarray,
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    np.ndarray,
]:
    """Float32 forward and backward reference for SwiGLU ``w2(silu(w1(x)) * w3(x))`` with LoRA on all three linears.

    Returns ``(ref_out, (dA1, dB1), (dA3, dB3), (dA2, dB2), ref_dx)``.
    """
    g1 = x @ (w1 + scaling * b1 @ a1).T
    u3 = x @ (w3 + scaling * b3 @ a3).T
    sig = 1.0 / (1.0 + np.exp(-g1))
    silu_g1 = g1 * sig
    mid = silu_g1 * u3
    ref_out = mid @ (w2 + scaling * b2 @ a2).T

    dA2, dB2, dm = lora_linear_reference_grads(mid, w2, a2, b2, dY, scaling)
    dg1 = (dm * u3) * (sig * (1.0 + g1 * (1.0 - sig)))
    du3 = dm * silu_g1
    dA1, dB1, dx1 = lora_linear_reference_grads(x, w1, a1, b1, dg1, scaling)
    dA3, dB3, dx3 = lora_linear_reference_grads(x, w3, a3, b3, du3, scaling)
    return ref_out, (dA1, dB1), (dA3, dB3), (dA2, dB2), dx1 + dx3
