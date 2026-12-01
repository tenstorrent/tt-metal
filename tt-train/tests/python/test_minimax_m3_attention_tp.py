# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-M3.1 attention with tensor parallelism, and with sequence parallelism on top, against the layer without.

Both layers get the same random HF weights through ``weights_from_hf``, so the query head order under TP is checked
too. Runs at tp=1, 2, 4 and 8: M3.1 has 4 KV heads, so at tp=8 devices outnumber them. A size the host has too few
devices for, or no mesh graph descriptor for, is skipped (see conftest.py).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import ttnn
import ttml
from minimax_m3_helpers import bf16, hf_attention_weights, rope_params
from tp_block import device_slices, gather_like
from ttml.models.minimax_m3 import MiniMaxM3Attention, MiniMaxM3Config, query_head_order, weights_from_hf
from ttml.parallel import TPStrategy

NATIVE = ttml.autograd.PreferredPrecision.NATIVE
SEED = 2026
# M3.1's heads with a small hidden size. Under sequence parallelism each of 8 devices gets one tile of the sequence.
BATCH, SEQ_LEN, HIDDEN = 2, 256, 512
# Relative Frobenius error: bf16 rounding, as TP adds o_proj's partial products and the copied K|V and norm gradients in
# another order than one device does.
MAX_REL_ERROR = 0.04


@pytest.fixture(scope="module", params=[1, 2, 4, 8], ids=["tp1", "tp2", "tp4", "tp8"])
def tp_size(request, fresh_device_mesh):
    tp = request.param
    with fresh_device_mesh((1, tp), ("dp", "tp"), what=f"tp={tp}", require_mgd=tp > 1):
        yield tp


@pytest.fixture(autouse=True)
def reset_graph():
    yield
    ttml.autograd.AutoContext.get_instance().reset_graph()


def _load(attn: MiniMaxM3Attention, arrays: dict[str, np.ndarray]) -> dict[str, ttml.autograd.Tensor]:
    """``arrays``, whole, into ``attn``'s parameters, each split across the mesh as the parameter is laid out."""
    params = dict(attn.named_parameters())
    assert set(params) == set(arrays)
    for name, array in arrays.items():
        sharding = ttml.Sharding.from_tensor(params[name])
        ttml.autograd.assign_numpy(params[name], array.reshape(sharding.global_shape), mapper=sharding.derive_mapper())
    return params


def _first_copy(value: ttnn.Tensor, tensor: ttml.autograd.Tensor) -> np.ndarray:
    """Device 0's copy of ``value``, which every device holds whole.

    For the layer without TP, which runs on every device: its copies need not match bit for bit (on an 8-chip LoudBox
    they differed in 0.2% of the elements, by one bf16 step). The TP layer's copies come out of collectives, and
    ``gather_like`` checks that they match."""
    return device_slices(value)[0]


def _run(attn: MiniMaxM3Attention, x: np.ndarray, upstream: np.ndarray, sequence_parallel: bool, read):
    """The output and input gradient for gradient ``upstream`` at the output, whole, as ``read`` assembles them; the
    parameter gradients synced."""
    mapper = ttml.mesh().axis_mapper("tp", tdim=2) if sequence_parallel else None

    def tensor(array: np.ndarray) -> ttml.autograd.Tensor:
        return ttml.autograd.Tensor.from_numpy(array, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper)

    x_tt = tensor(x)
    x_tt.set_requires_grad(True)
    out = attn(x_tt)
    out.set_grad(tensor(upstream).get_value(NATIVE))
    out.backward(False)
    ttml.sync_gradients(attn.parameters())
    return read(out.get_value(NATIVE), out), read(x_tt.get_grad(), x_tt)


def _assert_close(actual: np.ndarray, expected: np.ndarray, what: str) -> None:
    scale = np.linalg.norm(expected)
    assert scale > 0, f"{what}: all zero, so agreement would prove nothing"
    error = np.linalg.norm(actual - expected) / scale
    print(f"{what}: relative error {error:.3g}")
    assert error <= MAX_REL_ERROR, f"{what}: relative error {error:.3g}"


def test_query_head_order():
    """Each device's block pairs the same number of query heads with every KV head, in order; one device keeps HF's."""
    num_heads, num_kv_heads = 64, 4
    group = num_heads // num_kv_heads
    assert np.array_equal(query_head_order(num_heads, num_kv_heads, 1), np.arange(num_heads))
    for tp in (2, 4, 8, 16):
        order = query_head_order(num_heads, num_kv_heads, tp)
        assert sorted(order) == list(range(num_heads))
        for device_heads in order.reshape(tp, num_kv_heads, group // tp):
            kv_heads = device_heads // group
            assert np.array_equal(kv_heads, np.broadcast_to(np.arange(num_kv_heads)[:, None], kv_heads.shape))


@pytest.mark.requires_device
@pytest.mark.parametrize("tp_strategy", [TPStrategy.TENSOR, TPStrategy.TENSOR_SEQUENCE], ids=["tp", "sp"])
def test_matches_the_layer_without_tp(tp_size, tp_strategy):
    cfg = MiniMaxM3Config(hidden_size=HIDDEN, max_position_embeddings=SEQ_LEN)
    rng = np.random.default_rng(SEED)
    hf = hf_attention_weights(cfg, rng)
    x = bf16(rng.standard_normal((BATCH, 1, SEQ_LEN, HIDDEN)))
    upstream = bf16(rng.standard_normal(x.shape))
    rope = rope_params(cfg)

    reference = MiniMaxM3Attention(cfg, layer_idx=0, rope_params=rope)
    model = MiniMaxM3Attention(dataclasses.replace(cfg, tp_strategy=tp_strategy), layer_idx=0, rope_params=rope)
    expected_params = _load(reference, weights_from_hf(cfg, hf))
    params = _load(model, weights_from_hf(cfg, hf, tp_size))

    expected_out, expected_dx = _run(reference, x, upstream, False, _first_copy)
    out, dx = _run(model, x, upstream, tp_strategy.sequence_parallel, gather_like)
    _assert_close(out, expected_out, "output")
    _assert_close(dx, expected_dx, "input grad")

    # The reference's gradients with the query heads in the TP order: rows of q_proj, columns of o_proj.
    order, head_dim = query_head_order(cfg.num_attention_heads, cfg.num_key_value_heads, tp_size), cfg.head_dim
    for name, param in params.items():
        assert param.is_grad_initialized(), f"{name}: no gradient"
        expected = _first_copy(expected_params[name].get_grad(), expected_params[name])
        if name == "q_proj.weight":
            expected = expected.reshape(-1, head_dim, HIDDEN)[order].reshape(expected.shape)
        elif name == "o_proj.weight":
            expected = expected.reshape(HIDDEN, -1, head_dim)[:, order].reshape(expected.shape)
        _assert_close(gather_like(param.get_grad(), param), expected, f"{name} grad")
