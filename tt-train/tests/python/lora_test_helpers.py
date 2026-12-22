# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared float32 NumPy references, block-diagonal masks, and adapter test helpers for LoRA/PEFT tests."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# Passing BF16 SwiGLU+LoRA forward/backward relative L2 errors measure ~0.01-0.03 on small shapes; 0.06 bounds BF16
# accumulation noise while catching skipped LoRA adapters or wrong matmul/SiLU wiring (>0.25).
SWIGLU_LORA_MAX_REL_L2 = 0.06


def grad_to_numpy(tensor) -> np.ndarray:
    """Read a TTML autograd tensor's 2-D gradient as a float32 NumPy array."""
    import ttml
    import ttnn

    return ttml.autograd.Tensor(tensor.get_grad(), False).to_numpy(ttnn.DataType.FLOAT32)[0, 0]


def randomize_adapters(model, layers, seed: int) -> dict[str, np.ndarray]:
    """Fill every LoRA layer's A and B with non-zero random weights (keeping unadapted B rows zero) and return the
    placed canonical arrays."""
    import ttml.distributed_checkpointing as dcp

    rng = np.random.default_rng(seed)
    names = [n for layer in layers for n in (layer.a, layer.b)]
    current = dict(dcp.canonical_parameters(model, names=names))
    arrays: dict[str, np.ndarray] = {}
    for layer in layers:
        arrays[layer.a] = rng.standard_normal(current[layer.a].shape).astype(np.float32) * 0.1
        b_new = rng.standard_normal(current[layer.b].shape).astype(np.float32) * 0.05
        start = 0
        for ref, has_adapter in zip(layer.rule.target.tensors, layer.adapted, strict=True):
            if not has_adapter:
                b_new[..., start : start + ref.shape[0], :] = 0.0
            start += ref.shape[0]
        arrays[layer.b] = b_new
    dcp.assign_canonical(model, arrays)
    return dict(dcp.canonical_parameters(model, names=names))


def assert_same_adapter_dir(expected_dir, got_dir) -> None:
    """Assert two PEFT adapter directories hold bit-identical safetensors weights and identical adapter_config.json."""
    from safetensors.numpy import load_file

    from ttml.formats.peft import ADAPTER_CONFIG_NAME, ADAPTER_WEIGHTS_NAME

    expected = load_file(str(expected_dir / ADAPTER_WEIGHTS_NAME))
    got = load_file(str(got_dir / ADAPTER_WEIGHTS_NAME))
    assert sorted(got) == sorted(expected)
    for key in expected:
        np.testing.assert_array_equal(got[key], expected[key], err_msg=key)
    assert (got_dir / ADAPTER_CONFIG_NAME).read_text(encoding="utf-8") == (
        expected_dir / ADAPTER_CONFIG_NAME
    ).read_text(encoding="utf-8")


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
