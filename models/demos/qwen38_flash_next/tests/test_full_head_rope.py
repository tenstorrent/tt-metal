# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of the attention's full-head RoPE (tt/attention.py, AttentionOpts.full_head_rope): with the q/k
head dims permuted and the full-width tables built from tt/rope.py's partial ones (full_head_table_host, the host
reference of the device full_head_tables), one rotate-half over the whole head gives HF's partial RoPE, plain and
YaRN, so attention scores are unchanged. No device, no download (the synthetic checkpoint of test_weight_loading.py
has the real text config fields)."""

import copy

import pytest
import torch
from transformers import AutoConfig
from transformers.models.qwen4_exp import modeling_qwen4_exp as hf

from models.demos.qwen38_flash_next.tests.hf_reference import YARN_ROPE_PARAMETERS as YARN
from models.demos.qwen38_flash_next.tests.test_weight_loading import checkpoint  # noqa: F401 (fixture)
from models.demos.qwen38_flash_next.tt.attention import (
    _permute_qk_head_dims,
    full_head_rope_permutation,
    full_head_table_host,
)
from models.demos.qwen38_flash_next.tt.qwen4_exp_config import register_qwen4_exp_config
from models.demos.qwen38_flash_next.tt.rope import RopeConfig, RopeTables, hf_rope_config

HEAD_DIM, ROPE_DIM = 256, 64  # Flash-Next: partial_rotary_factor 0.25
# Positions from both ends of the trained context and the YaRN extension.
POSITIONS = torch.tensor([0, 1, 2, 127, 2047, 262143, 262144, (1 << 20) - 1])
# Same tables on both sides, products in float64: only the summation order differs.
EXACT_TABLES = dict(atol=1e-12, rtol=1e-12)
ROPE_CONFIGS = {"plain": None, "yarn": YARN}


def _text_config(checkpoint, rope_parameters):
    register_qwen4_exp_config()
    cfg = copy.deepcopy(AutoConfig.from_pretrained(checkpoint).get_text_config())
    if rope_parameters is not None:
        cfg.rope_parameters = dict(rope_parameters)
    return cfg


def _hf_tables(cfg, positions):
    """HF cos / sin [N, ROPE_DIM] in fp32 at text positions (the same id on the three M-RoPE streams), YaRN with the
    served correction range."""
    rotary = hf.Qwen4ExpTextRotaryEmbedding(hf_rope_config(cfg))
    cos, sin = rotary(torch.zeros(1), positions[None, None].expand(3, 1, -1))
    return cos[0], sin[0]


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _full_head_rope(x, cos, sin):
    """Full-width rotate-half with the full-head tables built from the partial cos / sin [N, ROPE_DIM]."""
    cos_full = full_head_table_host(cos, HEAD_DIM, 1.0).double()
    sin_full = full_head_table_host(sin, HEAD_DIM, 0.0).double()
    return x * cos_full + _rotate_half(x) * sin_full


def _hf_partial_rope(x, cos, sin):
    """HF apply_rotary_pos_emb (partial: the first ROPE_DIM dims rotate) on x [N, HEAD_DIM] as [1, 1, N, HEAD_DIM]."""
    out, _ = hf.apply_rotary_pos_emb(x[None, None], x[None, None], cos.double()[None], sin.double()[None])
    return out[0, 0]


def test_permutation_is_a_permutation():
    perm = full_head_rope_permutation(HEAD_DIM, ROPE_DIM)
    assert torch.equal(perm.sort().values, torch.arange(HEAD_DIM))


def test_rotary_dims_land_on_full_width_rotate_half_pairs():
    """HF pairs (i, i + ROPE_DIM / 2) become full-width pairs (p, p + HEAD_DIM / 2)."""
    perm = full_head_rope_permutation(HEAD_DIM, ROPE_DIM)
    for i in range(ROPE_DIM // 2):
        assert perm[i] == i and perm[i + HEAD_DIM // 2] == i + ROPE_DIM // 2


@pytest.mark.parametrize("rope", ROPE_CONFIGS, ids=list(ROPE_CONFIGS))
def test_full_head_table_keeps_pass_through_dims_unscaled(checkpoint, rope):
    """YaRN's attention scaling is in the rotary entries only; the pass-through dims are exactly cos 1 / sin 0."""
    cos, sin = _hf_tables(_text_config(checkpoint, ROPE_CONFIGS[rope]), POSITIONS)
    cos_full, sin_full = full_head_table_host(cos, HEAD_DIM, 1.0), full_head_table_host(sin, HEAD_DIM, 0.0)
    perm = full_head_rope_permutation(HEAD_DIM, ROPE_DIM)
    passthrough = perm >= ROPE_DIM
    assert torch.equal(cos_full[:, passthrough], torch.ones_like(cos_full[:, passthrough]))
    assert torch.equal(sin_full[:, passthrough], torch.zeros_like(sin_full[:, passthrough]))
    rotary = ~passthrough
    assert torch.equal(cos_full[:, rotary], cos[:, perm[rotary]])
    assert torch.equal(sin_full[:, rotary], sin[:, perm[rotary]])


@pytest.mark.parametrize("rope", ROPE_CONFIGS, ids=list(ROPE_CONFIGS))
def test_full_head_rope_equals_hf_partial_rope(checkpoint, rope):
    cos, sin = _hf_tables(_text_config(checkpoint, ROPE_CONFIGS[rope]), POSITIONS)
    x = torch.randn(len(POSITIONS), HEAD_DIM, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    perm = full_head_rope_permutation(HEAD_DIM, ROPE_DIM)
    torch.testing.assert_close(
        _full_head_rope(x[:, perm], cos, sin), _hf_partial_rope(x, cos, sin)[:, perm], **EXACT_TABLES
    )


def test_served_bf16_tables_give_the_same_rope(checkpoint):
    """The model's tables (RopeTables, bf16 YaRN) through both forms: identical up to float64 summation order."""
    tables = RopeTables(RopeConfig.from_text_config(_text_config(checkpoint, YARN)), 4096)
    positions = torch.arange(0, 4096, 37)
    cos, sin = tables.host(positions)
    x = torch.randn(len(positions), HEAD_DIM, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    perm = full_head_rope_permutation(HEAD_DIM, ROPE_DIM)
    torch.testing.assert_close(
        _full_head_rope(x[:, perm], cos, sin), _hf_partial_rope(x, cos, sin)[:, perm], **EXACT_TABLES
    )


def test_attention_scores_are_unchanged(checkpoint):
    cos, sin = _hf_tables(_text_config(checkpoint, YARN), torch.arange(32))
    g = torch.Generator().manual_seed(1)
    q = torch.randn(32, HEAD_DIM, generator=g, dtype=torch.float64)
    k = torch.randn(32, HEAD_DIM, generator=g, dtype=torch.float64)
    perm = full_head_rope_permutation(HEAD_DIM, ROPE_DIM)
    scores_hf = _hf_partial_rope(q, cos, sin) @ _hf_partial_rope(k, cos, sin).T
    scores_full = _full_head_rope(q[:, perm], cos, sin) @ _full_head_rope(k[:, perm], cos, sin).T
    torch.testing.assert_close(scores_full, scores_hf, atol=1e-10, rtol=1e-10)


def test_only_the_q_rows_of_q_proj_move():
    """q_proj rows are [q | gate] per head: the gate rows (applied after attention) must keep their order."""
    n_heads, n_kv, dim = 4, 2, 8
    perm = full_head_rope_permutation(HEAD_DIM, ROPE_DIM)
    sd = {
        "q_proj.weight": torch.arange(n_heads * 2 * HEAD_DIM, dtype=torch.float32)[:, None].expand(-1, dim),
        "k_proj.weight": torch.arange(n_kv * HEAD_DIM, dtype=torch.float32)[:, None].expand(-1, dim),
        "q_norm.weight": torch.arange(HEAD_DIM, dtype=torch.float32),
        "k_norm.weight": torch.arange(HEAD_DIM, dtype=torch.float32),
    }
    out = _permute_qk_head_dims(sd, n_kv, HEAD_DIM, perm)
    q = out["q_proj.weight"][:, 0].reshape(n_heads, 2, HEAD_DIM)
    for h in range(n_heads):
        base = h * 2 * HEAD_DIM
        assert torch.equal(q[h, 0], base + perm.float())  # q rows permuted
        assert torch.equal(q[h, 1], base + HEAD_DIM + torch.arange(HEAD_DIM, dtype=torch.float32))  # gate untouched
    k = out["k_proj.weight"][:, 0].reshape(n_kv, HEAD_DIM)
    for h in range(n_kv):
        assert torch.equal(k[h], h * HEAD_DIM + perm.float())
    assert torch.equal(out["q_norm.weight"], perm.float())
