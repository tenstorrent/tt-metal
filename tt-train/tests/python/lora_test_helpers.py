# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared float32 NumPy references, block-diagonal masks, and adapter test helpers for LoRA/PEFT tests."""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace

import numpy as np

# Passing BF16 SwiGLU+LoRA forward/backward relative L2 errors measure ~0.01-0.03 on small shapes; 0.06 bounds BF16
# accumulation noise while catching skipped LoRA adapters or wrong matmul/SiLU wiring (>0.25).
SWIGLU_LORA_MAX_REL_L2 = 0.06

PEFT_TEST_RANK = 4
PEFT_TEST_SEQ = 32
PEFT_TEST_TARGETS = ["q_proj", "v_proj", "o_proj", "gate_proj"]


def make_qkv_layer(
    adapted: tuple[bool, ...] = (True, True, True),
    shared: bool = False,
    rank: int = PEFT_TEST_RANK,
    scaling: float = 2.0,
):
    """Synthetic fused QKV ``LoraLayer`` with head_dim=8 so ``RopePermute`` is not self-inverse."""
    from ttml.formats import RopePermute, TensorRef, WeightRule
    from ttml.formats.peft import LoraLayer

    rule = WeightRule.fuse(
        "x/weight",
        (
            TensorRef("m.q_proj.weight", (16, 6), (RopePermute(2),)),
            TensorRef("m.k_proj.weight", (8, 6), (RopePermute(1),)),
            TensorRef("m.v_proj.weight", (8, 6)),
        ),
    )
    return LoraLayer("x/lora_A", "x/lora_B", rule, adapted, shared, rank, scaling)


def small_llama_spec(*, root: str | None = None, **overrides):
    from ttml.models.llama import Llama, LlamaConfig

    cfg = {
        "hidden_size": 64,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "num_hidden_layers": 2,
        "intermediate_size": 64,
        "vocab_size": 64,
        **overrides,
    }
    return Llama.hf_spec(LlamaConfig(**cfg), root=root)


def make_fake_lora_module(
    a_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
    w_shape: tuple[int, ...] = (1, 1, 64, 64),
    *,
    rank: int | None = PEFT_TEST_RANK,
    scaling: float = 2.0,
    blocks=None,
    requires_grad: bool = True,
):
    a_t = SimpleNamespace(shape=lambda: list(a_shape), get_requires_grad=lambda: requires_grad)
    b_t = SimpleNamespace(shape=lambda: list(b_shape), get_requires_grad=lambda: requires_grad)
    w_t = SimpleNamespace(shape=lambda: list(w_shape), get_requires_grad=lambda: False)
    attrs = dict(
        lora_A=SimpleNamespace(tensor=a_t),
        lora_B=SimpleNamespace(tensor=b_t),
        weight=SimpleNamespace(tensor=w_t),
        scaling=scaling,
        blocks=blocks,
    )
    if rank is not None:
        attrs["rank"] = rank
    return SimpleNamespace(**attrs)


def build_test_llama(directory, *, seq: int = PEFT_TEST_SEQ):
    from llama_safetensors_helpers import hf_llama
    from ttml.models.llama import Llama, LlamaConfig, load_from_safetensors

    hf_llama(directory, tied=False)
    model = Llama(LlamaConfig.from_hf(directory, max_position_embeddings=seq))
    load_from_safetensors(model, directory)
    return model, Llama.hf_spec(model.config, model.parameters())


def grad_to_numpy(tensor) -> np.ndarray:
    """Read a TTML autograd tensor's 2-D gradient as a float32 NumPy array."""
    import ttml
    import ttnn

    return ttml.autograd.Tensor(tensor.get_grad(), False).to_numpy(ttnn.DataType.FLOAT32)[0, 0]


def randomize_adapters(model, layers, seed: int) -> dict[str, np.ndarray]:
    """Fill every LoRA layer's A and B with non-zero random weights (keeping unadapted B rows zero) and return the
    generated canonical arrays in each parameter's stored dtype."""
    import ttml.distributed_checkpointing as dcp

    rng = np.random.default_rng(seed)
    names = [n for layer in layers for n in (layer.a, layer.b)]
    current = dict(dcp.canonical_parameters(model, names=names))
    arrays: dict[str, np.ndarray] = {}
    for layer in layers:
        arrays[layer.a] = (rng.standard_normal(current[layer.a].shape).astype(np.float32) * 0.1).astype(
            current[layer.a].dtype
        )
        b_new = (rng.standard_normal(current[layer.b].shape).astype(np.float32) * 0.05).astype(current[layer.b].dtype)
        start = 0
        for ref, has_adapter in zip(layer.rule.target.tensors, layer.adapted, strict=True):
            if not has_adapter:
                b_new[..., start : start + ref.shape[0], :] = 0.0
            start += ref.shape[0]
        arrays[layer.b] = b_new
    dcp.assign_canonical(model, arrays)
    return arrays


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
