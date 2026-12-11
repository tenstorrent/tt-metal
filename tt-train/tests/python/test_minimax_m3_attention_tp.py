# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-M3.1 attention with tensor parallelism, and with sequence parallelism on top, against the layer without.

Both layers get the same random HF weights through ``weights_from_hf``, so the query head order under TP is checked
too. Runs at tp=1, where the two must agree bit for bit, and at tp=4 and 8: M3.1 has 4 KV heads, so at tp=8 devices
outnumber them. A size the host has too few devices for, or no mesh graph descriptor for, is skipped (see
conftest.py): a 4-chip QuietBox runs tp=1 and 4; tp=8 runs on an 8-chip host with ``TT_MESH_GRAPH_DESC_PATH`` set to
``tt-train/configs/mgd/bh_1_8_line_line.textproto`` and ``-k tp8``. On a galaxy, ``-m galaxy`` runs DP4 x TP8, an M3.1
run's layout.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import ttnn
import ttml
from minimax_m3_helpers import hf_attention_weights
from tensor_helpers import assert_relative_error, to_bf16
from tp_block import device_slices, gather_like
from ttml.common.utils import build_rope_params_from_config
from ttml.distributed_checkpointing._layouts import fused_segments
from ttml.models.minimax_m3 import MiniMaxM3Attention, MiniMaxM3Config, query_head_order, weights_from_hf
from ttml.modules import LoraConfig, LoraModel
from ttml.parallel import TPStrategy

NATIVE = ttml.autograd.PreferredPrecision.NATIVE
SEED = 2026
# M3.1's heads with a small hidden size. Under sequence parallelism each of 8 devices gets one tile of the sequence.
BATCH, SEQ_LEN, HIDDEN = 2, 256, 512
LORA_RANK = 8
# Relative L2 error from bf16 rounding, as TP adds o_proj's partial products and the copied K|V and norm gradients in
# another order than one device does: at most 0.0065 measured (tp=8 on 8 chips, DP4 x TP8 on a galaxy).
MAX_REL_ERROR = 0.02


@pytest.fixture(scope="module", params=[1, 4, 8], ids=["tp1", "tp4", "tp8"])
def tp_size(request, fresh_device_mesh):
    tp = request.param
    with fresh_device_mesh((1, tp), ("dp", "tp"), what=f"tp={tp}", require_mgd=tp > 1):
        yield tp


@pytest.fixture(autouse=True)
def reset_graph():
    yield
    ttml.autograd.AutoContext.get_instance().reset_graph()


def _load(attn: MiniMaxM3Attention, arrays: dict[str, np.ndarray]) -> dict[str, ttml.autograd.Tensor]:
    """``arrays``, whole, into ``attn``'s parameters of those names, each split across the mesh as the parameter is
    laid out. Returns all of ``attn``'s parameters by name."""
    params = dict(attn.named_parameters())
    for name, array in arrays.items():
        sharding = ttml.Sharding.from_tensor(params[name])
        ttml.autograd.assign_numpy(params[name], array.reshape(sharding.global_shape), mapper=sharding.derive_mapper())
    return params


def _first_copy(value: ttnn.Tensor, tensor: ttml.autograd.Tensor) -> np.ndarray:
    """Device 0's copy of ``value``, which every device holds whole.

    For the layer without TP, which runs on every device and whose copies need not match bit for bit. The TP layer's
    copies come out of collectives, and ``gather_like`` checks that they match."""
    return device_slices(value)[0]


def _first_tp_copy(value: ttnn.Tensor, tensor: ttml.autograd.Tensor) -> np.ndarray:
    """``value``, split along the batch across the ``dp`` axis, as each ``dp`` row's first device holds it."""
    mesh = ttml.mesh()
    tp, dp = mesh.axis_index("tp"), mesh.axis_index("dp")
    rows = {c[dp]: piece for c, piece in zip(np.ndindex(*mesh.shape), device_slices(value)) if c[tp] == 0}
    return np.concatenate([rows[row] for row in sorted(rows)], axis=0)


def _run(attn: MiniMaxM3Attention, x: np.ndarray, upstream: np.ndarray, mapper, read):
    """The output and input gradient for gradient ``upstream`` at the output, whole, as ``read`` assembles them; the
    parameter gradients synced. ``mapper`` lays ``x`` and ``upstream`` out on the mesh (``None``: whole on every
    device)."""

    def tensor(array: np.ndarray) -> ttml.autograd.Tensor:
        return ttml.autograd.Tensor.from_numpy(array, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper)

    x_tt = tensor(x)
    x_tt.set_requires_grad(True)
    out = attn(x_tt)
    out.set_grad(tensor(upstream).get_value(NATIVE))
    out.backward(False)
    ttml.sync_gradients(attn.parameters())
    return read(out.get_value(NATIVE), out), read(x_tt.get_grad(), x_tt)


def test_query_head_order(expect_error):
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
    with expect_error(ValueError, "must divide the 16 query heads per KV head"):
        query_head_order(num_heads, num_kv_heads, 3)


def test_query_head_order_is_the_declared_checkpoint_layout():
    """The TP layer declares q_proj's rows and o_proj's columns as one fused segment per KV head. For that declaration
    ttml.distributed_checkpointing maps the devices' rows to the stored rows exactly as query_head_order does, so it
    stores them in HF head order, whatever the TP size."""
    num_heads, num_kv_heads, head_dim = 64, 4, 128
    per_kv_head = (num_heads // num_kv_heads * head_dim,) * num_kv_heads
    for tp in (2, 4, 8, 16):
        stored_row = np.empty(num_heads * head_dim, dtype=np.int64)
        for device_start, stored_start, length in fused_segments(2, per_kv_head, tp).map:
            stored_row[device_start : device_start + length] = np.arange(stored_start, stored_start + length)
        heads = query_head_order(num_heads, num_kv_heads, tp)
        assert np.array_equal(stored_row, (heads[:, None] * head_dim + np.arange(head_dim)).reshape(-1)), f"tp={tp}"


@pytest.mark.requires_device
@pytest.mark.parametrize("tp_strategy", [TPStrategy.TENSOR, TPStrategy.TENSOR_SEQUENCE], ids=["tp", "sp"])
def test_matches_the_layer_without_tp(tp_size, tp_strategy):
    cfg = MiniMaxM3Config(hidden_size=HIDDEN, max_position_embeddings=SEQ_LEN)
    tp_cfg = dataclasses.replace(cfg, tp_strategy=tp_strategy)
    rng = np.random.default_rng(SEED)
    hf = hf_attention_weights(cfg, rng)
    x = to_bf16(rng.standard_normal((BATCH, 1, SEQ_LEN, HIDDEN)))
    upstream = to_bf16(rng.standard_normal(x.shape))
    rope = build_rope_params_from_config(cfg, cfg.head_dim)
    max_error = 0.0 if tp_size == 1 else MAX_REL_ERROR

    reference = MiniMaxM3Attention(cfg, layer_idx=0, rope_params=rope)
    model = MiniMaxM3Attention(tp_cfg, layer_idx=0, rope_params=rope)
    expected_params = _load(reference, weights_from_hf(cfg, hf))
    tp_weights = weights_from_hf(tp_cfg, hf)
    params = _load(model, tp_weights)
    assert set(params) == set(tp_weights)
    per_kv_head = (cfg.num_attention_heads // cfg.num_key_value_heads * cfg.head_dim,) * cfg.num_key_value_heads
    assert model.q_proj.weight.checkpoint_layout == {"fused": (2, per_kv_head)}
    assert model.o_proj.weight.checkpoint_layout == {"fused": (3, per_kv_head)}

    sequence_mapper = ttml.mesh().axis_mapper("tp", tdim=2) if tp_strategy.sequence_parallel else None
    expected_out, expected_dx = _run(reference, x, upstream, None, _first_copy)
    out, dx = _run(model, x, upstream, sequence_mapper, gather_like)
    assert_relative_error(out, expected_out, max_error, "output")
    assert_relative_error(dx, expected_dx, max_error, "input grad")
    _assert_grads_close(cfg, params, expected_params, tp_size, max_error)


def _assert_grads_close(cfg: MiniMaxM3Config, params, expected_params, tp_size: int, max_error: float) -> None:
    """The TP layer's synced gradients against the reference's, with the query heads in the TP order: rows of
    q_proj, columns of o_proj."""
    order, head_dim = query_head_order(cfg.num_attention_heads, cfg.num_key_value_heads, tp_size), cfg.head_dim
    for name, param in params.items():
        assert param.is_grad_initialized(), f"{name}: no gradient"
        expected = _first_copy(expected_params[name].get_grad(), expected_params[name])
        if name == "q_proj.weight":
            expected = expected.reshape(-1, head_dim, cfg.hidden_size)[order].reshape(expected.shape)
        elif name == "o_proj.weight":
            expected = expected.reshape(cfg.hidden_size, -1, head_dim)[:, order].reshape(expected.shape)
        assert_relative_error(gather_like(param.get_grad(), param), expected, max_error, f"{name} grad")


@pytest.mark.requires_device
@pytest.mark.galaxy
def test_dp4_tp8_matches_the_layer_without_tp(fresh_device_mesh):
    """DP4 x TP8 on a galaxy, an M3.1 run's layout: tp on the galaxy's 8-long axis, so devices outnumber the KV heads,
    and each dp row on its own sequence. After ``ttml.sync_gradients`` the TP layer's gradients, averaged over dp and
    with the copies' partial sums added over tp, match the layer without TP on the same mesh, averaged over dp."""
    with fresh_device_mesh((8, 4), ("tp", "dp"), what="DP4 x TP8", require_mgd=True):
        dp, tp = ttml.mesh().axis_size("dp"), ttml.mesh().axis_size("tp")
        cfg = MiniMaxM3Config(hidden_size=HIDDEN, max_position_embeddings=SEQ_LEN)
        tp_cfg = dataclasses.replace(cfg, tp_strategy=TPStrategy.TENSOR)
        rng = np.random.default_rng(SEED)
        hf = hf_attention_weights(cfg, rng)
        x = to_bf16(rng.standard_normal((dp, 1, SEQ_LEN, HIDDEN)))
        upstream = to_bf16(rng.standard_normal(x.shape))
        rope = build_rope_params_from_config(cfg, cfg.head_dim)

        reference = MiniMaxM3Attention(cfg, layer_idx=0, rope_params=rope)
        model = MiniMaxM3Attention(tp_cfg, layer_idx=0, rope_params=rope)
        expected_params = _load(reference, weights_from_hf(cfg, hf))
        params = _load(model, weights_from_hf(tp_cfg, hf))

        batch_mapper = ttml.mesh().axis_mapper("dp", tdim=0)
        expected_out, expected_dx = _run(reference, x, upstream, batch_mapper, _first_tp_copy)
        out, dx = _run(model, x, upstream, batch_mapper, gather_like)
        assert_relative_error(out, expected_out, MAX_REL_ERROR, "output")
        assert_relative_error(dx, expected_dx, MAX_REL_ERROR, "input grad")
        _assert_grads_close(cfg, params, expected_params, tp, MAX_REL_ERROR)


@pytest.mark.requires_device
def test_lora_on_the_copied_kv_proj_matches_the_layer_without_tp(tp_size):
    """LoRA on kv_proj, which every device copies under TP: the adapters' gradients are partial sums across the ``tp``
    axis like kv_proj's own, so after ttml.sync_gradients they match the layer without TP on every device."""
    cfg = MiniMaxM3Config(hidden_size=HIDDEN, max_position_embeddings=SEQ_LEN)
    tp_cfg = dataclasses.replace(cfg, tp_strategy=TPStrategy.TENSOR)
    rng = np.random.default_rng(SEED)
    hf = hf_attention_weights(cfg, rng)
    x = to_bf16(rng.standard_normal((BATCH, 1, SEQ_LEN, HIDDEN)))
    upstream = to_bf16(rng.standard_normal(x.shape))
    kv_out = 2 * cfg.num_key_value_heads * cfg.head_dim
    # Nonzero adapters: lora_B starts at zero, which would leave lora_A's gradient zero.
    adapters = {
        "kv_proj.lora_A": to_bf16(rng.standard_normal((LORA_RANK, HIDDEN)) * 0.02),
        "kv_proj.lora_B": to_bf16(rng.standard_normal((kv_out, LORA_RANK)) * 0.02),
    }
    lora = LoraConfig(rank=LORA_RANK, alpha=2.0 * LORA_RANK, target_modules=["kv_proj"])
    rope = build_rope_params_from_config(cfg, cfg.head_dim)
    max_error = 0.0 if tp_size == 1 else MAX_REL_ERROR

    results = []
    for layer_cfg, read in ((cfg, _first_copy), (tp_cfg, gather_like)):
        attn = MiniMaxM3Attention(layer_cfg, layer_idx=0, rope_params=rope)
        _load(attn, weights_from_hf(layer_cfg, hf))
        LoraModel(attn, lora)
        params = _load(attn, adapters)
        out, dx = _run(attn, x, upstream, None, read)
        results.append((out, dx, {name: read(params[name].get_grad(), params[name]) for name in adapters}))

    (expected_out, expected_dx, expected_grads), (out, dx, grads) = results
    assert_relative_error(out, expected_out, max_error, "output")
    assert_relative_error(dx, expected_dx, max_error, "input grad")
    for name in adapters:
        assert_relative_error(grads[name], expected_grads[name], max_error, f"{name} grad")
