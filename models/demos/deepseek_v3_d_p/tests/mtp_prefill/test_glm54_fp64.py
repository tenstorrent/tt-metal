# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Small numerical contracts independent of the checkpoint and accelerator."""

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from models.demos.deepseek_v3_d_p.reference.glm_5_4.fp64 import (
    MASKED_INDEX,
    decoder,
    feed_forward,
    index_topk,
    mtp_cache,
    mtp_projection,
    rotate,
)
from models.demos.deepseek_v3_d_p.reference.glm_5_4.ops import two_bank_sparse_mla, window_indices
from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.glm_5_4.golden_producer import shifted_ids


def tiny_layer():
    gen = torch.Generator().manual_seed(35)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.float64, generator=gen)

    config = SimpleNamespace(
        kv_lora_rank=2,
        qk_rope_head_dim=2,
        qk_nope_head_dim=2,
        num_attention_heads=2,
        index_n_heads=2,
        index_head_dim=4,
        index_topk=3,
        v_head_dim=2,
        rms_norm_eps=1e-5,
        rope_theta=8000000.0,
        loop_window_size=3,
    )
    shapes = {
        "kv_a_proj_with_mqa": (4, 4),
        "kv_a_layernorm": (2,),
        "kv_b_proj": (8, 2),
        "q_a_proj": (3, 4),
        "q_b_proj": (8, 3),
        "q_a_layernorm": (3,),
        "o_proj": (4, 4),
        "indexer.wk": (4, 4),
        "indexer.k_norm": (4,),
        "indexer.k_norm_bias": (4,),
        "indexer.wq_b": (8, 3),
        "indexer.weights_proj": (2, 4),
    }
    layer = dict(
        mla_weights={k + ".weight": rand(*v) for k, v in shapes.items()},
        attn_norm_weight=rand(4),
        ffn_norm_weight=rand(4),
        ffn_weights={k: rand(4, 4) for k in ("gate_proj", "up_proj", "down_proj")},
    )
    mtp = dict(enorm=rand(4), hnorm=rand(4), eh_proj=rand(4, 8), shared_head_norm=rand(4))
    return config, layer, mtp, rand(7, 4), rand(7, 4)


def test_full_level_matches_kv_only_and_blocked_decoder():
    config, layer, mtp, e, h = tiny_layer()
    z = mtp_projection(config, mtp, e, h)
    x = F.rms_norm(e, (4,), mtp["enorm"], 1e-5)
    y = F.rms_norm(h, (4,), mtp["hnorm"], 1e-5)
    want = F.linear(x, mtp["eh_proj"][:, :4]) + F.linear(y, mtp["eh_proj"][:, 4:])
    torch.testing.assert_close(z, want, rtol=2e-14, atol=2e-14)
    result = decoder(config, layer, z, block=2)
    full = decoder(config, layer, z, block=7)
    for blocked, direct in zip(result, full):
        torch.testing.assert_close(blocked, direct, rtol=2e-13, atol=2e-13)
    out, kv, keys, ids = result
    for cache, ref in zip(mtp_cache(config, mtp, layer, e[2:], h[2:], 2), (kv, keys)):
        torch.testing.assert_close(cache, ref[2:], rtol=1e-13, atol=1e-13)
    for block in (1, 2, 7):
        second, _, key, reused = decoder(config, layer, out, block=block, first_bank=kv, shared=ids)
        assert reused is ids and key is None
        if block == 1:
            expected = second
        torch.testing.assert_close(second, expected, rtol=2e-12, atol=2e-12)


def test_positions_and_lookahead():
    assert shifted_ids(torch.tensor([5, 9, 12]), 6).tolist() == [9, 12, 6]
    x = torch.tensor([[1.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
    angles = torch.tensor([1044479.0, 1044479.0 / 4], dtype=torch.float64)
    a, b = angles
    torch.testing.assert_close(
        rotate(x, 1044479, 16.0), torch.stack((a.cos(), a.sin(), -b.sin(), b.cos()))[None], atol=2e-15, rtol=2e-15
    )


def test_tiled_causal_index_and_ties():
    keys = torch.tensor([[1.0], [2.0], [2.0], [4.0]], dtype=torch.float64)
    q = torch.ones(4, 1, 1, dtype=torch.float64)
    for block in (1, 2, 5):
        got = index_topk(q, keys, q[..., 0], 0, 2, key_block=block)
        assert got.tolist() == [[0, MASKED_INDEX], [1, 0], [1, 2], [3, 1]]


def test_direct_two_bank():
    q = torch.arange(1, 13, dtype=torch.float64).reshape(1, 2, 3, 2) / 9
    a = torch.tensor([[1.0, 2.0], [4.0, 0.0], [2.0, -1.0]], dtype=torch.float64)
    b = a * 0.75
    indices = torch.tensor([[[[0, MASKED_INDEX], [1, 0], [0, 2]]]])
    out = two_bank_sparse_mla(q, a, indices, b, window_indices(0, 3, 2), 0.5, latent_dim=1)
    for i, rows in enumerate(([0], [1, 0], [0, 2])):
        bank = torch.cat((a[rows], b[max(i - 1, 0) : i + 1]))
        expected = (q[0, :, i] @ bank.T * 0.5).softmax(-1) @ bank[:, :1]
        torch.testing.assert_close(out[0, :, i], expected, rtol=1e-14, atol=1e-14)


def test_route_with_sub_fp32_bias():
    c = SimpleNamespace(num_experts_per_tok=1, routed_scaling_factor=2.5)
    gate = {
        "weight": torch.zeros(2, 1, dtype=torch.float64),
        "e_score_correction_bias": torch.tensor([1.0, 1.0 + 2**-40], dtype=torch.float64),
    }

    def expert(scale):
        return {k: torch.full((1, 1), scale, dtype=torch.float64) for k in ("gate_proj", "up_proj", "down_proj")}

    w = dict(gate_weights=gate, shared_expert_weights=expert(0), routed_expert_weights=[expert(0), expert(1)])
    x = torch.ones(1, 1, dtype=torch.float64)
    torch.testing.assert_close(feed_forward(c, w, x), 2.5 * x.sigmoid(), rtol=1e-15, atol=1e-15)
