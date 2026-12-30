# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of Mistral Large 4's SSMax and LeRoPE (no device or checkpoint):
the rope tables, the per-chunk position terms and the per-layer SSMax weight.

Expected values are HuggingFace's: transformers' own YaRN function and the text of
``MistralLarge4TextRotaryEmbedding.forward`` / ``MistralLarge4TextSoftmaxScaling.forward`` written out, or small
values worked by hand.
"""

import math
import types

import pytest
import torch
from transformers.modeling_rope_utils import _compute_yarn_parameters

from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import glm_5_3_hf_config
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config, mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.reference.mistral_small_4_config import mistral4_hf_config
from models.demos.deepseek_v3_d_p.reference.mla_reference import SoftmaxScaling
from models.demos.deepseek_v3_d_p.tt.mla.rope import (
    _llama4_scale_geometry,
    _llama4_scale_host_for,
    get_cos_sin_matrix,
    has_ssmax,
    lerope_alpha,
    ssmax_position_table_host,
    ssmax_position_terms_host,
    ssmax_weight_host,
)
from models.demos.deepseek_v3_d_p.tt.mla.utils import rotated_row_of_position
from models.demos.deepseek_v3_d_p.utils.chunked_prefill_utils import _ref_cache_key

MAX_POSITIONS = MistralLarge4Config.MAX_POSITION_EMBEDDINGS  # 1,048,576
PAIRS = MistralLarge4Config.QK_ROPE_HEAD_DIM // 2
# Positions across the model's range: the start, the YaRN window edge (512), the 4x4 stage's chunk edges
# (2560 tokens), the powers of two where a float32 angle's step doubles, and the last positions.
POSITIONS = [0, 1, 511, 512, 2559, 2560, 5119, 65535, 65536, 524287, 524288, 1_000_000, 1_046_015, 1_046_016]
POSITIONS += [MAX_POSITIONS - 2, MAX_POSITIONS - 1]


def _alpha(seed=3):
    # The checkpoint's alpha spans -0.35 .. 0.93.
    return torch.rand(PAIRS, generator=torch.Generator().manual_seed(seed)) * 1.3 - 0.35


def _config(alpha=None):
    config = mistral_large_4_hf_config(max_seq=MAX_POSITIONS)
    config.lerope_alpha = (_alpha() if alpha is None else alpha).tolist()
    return config


def _hf_inv_freq(config):
    """transformers' YaRN inverse frequencies for the config's rope fields."""
    rope_scaling = config.rope_scaling
    return _compute_yarn_parameters(
        types.SimpleNamespace(
            rope_parameters={
                "rope_type": "yarn",
                "rope_theta": config.rope_theta,
                "factor": rope_scaling["factor"],
                "original_max_position_embeddings": rope_scaling["original_max_position_embeddings"],
                "beta_fast": rope_scaling["beta_fast"],
                "beta_slow": rope_scaling["beta_slow"],
                "attention_factor": 1.0,
            },
            head_dim=config.qk_rope_head_dim,
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            max_position_embeddings=config.max_position_embeddings,
            standardize_rope_params=lambda: None,
        )
    )[0]


def _hf_cos_sin(config, positions):
    """MistralLarge4TextRotaryEmbedding.forward at float32: per-pair cos and sin, [positions, pairs]."""
    scaled_inv_freq = _hf_inv_freq(config).to(dtype=torch.float) * torch.tensor(config.lerope_alpha).float().exp()
    freqs = positions[..., None].float() * scaled_inv_freq
    return freqs.cos(), freqs.sin()


# ---------------------------------------------------------------------------------------------------
# LeRoPE tables
# ---------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def full_tables():
    """The interleaved device tables over every position of the model, [positions, 64] float32."""
    cos, sin = get_cos_sin_matrix(_config(), interleave=True)
    return cos[0, 0], sin[0, 0]


def test_ml4_ssmax_bfloat16_query():
    """ln(614) rounds to 6.40625 in BF16. Rounding 614 first would give ln(616), or 6.4375."""
    scaling = SoftmaxScaling(1)
    scaling.load_state_dict({"scale": torch.ones(1), "bias": torch.zeros(1)})
    query = torch.ones((1, 1, 1, 1), dtype=torch.bfloat16)
    result = scaling(query, torch.tensor([[613]]))
    assert result.dtype == torch.bfloat16
    assert result.item() == 6.40625


def test_tables_are_hf_lerope_bit_for_bit_across_the_models_positions(full_tables):
    cos, sin = full_tables
    assert cos.shape == (MAX_POSITIONS, 2 * PAIRS) and cos.dtype == torch.float32
    positions = torch.tensor(POSITIONS)
    hf_cos, hf_sin = _hf_cos_sin(_config(), positions)
    # Interleaved layout: pair i's angle sits in columns 2i and 2i + 1.
    for column in (0, 1):
        assert torch.equal(cos[positions][:, column::2], hf_cos)
        assert torch.equal(sin[positions][:, column::2], hf_sin)
    # Every position, not only the listed ones, in blocks.
    for begin in range(0, MAX_POSITIONS, 1 << 18):
        block = torch.arange(begin, begin + (1 << 18))
        hf_cos, hf_sin = _hf_cos_sin(_config(), block)
        assert torch.equal(cos[block][:, 0::2], hf_cos) and torch.equal(sin[block][:, 0::2], hf_sin)


def test_half_split_table_holds_the_same_angles():
    config = _config()
    cos, sin = get_cos_sin_matrix(config, interleave=False, num_positions=5120)
    hf_cos, hf_sin = _hf_cos_sin(config, torch.arange(5120))
    assert torch.equal(cos[0, 0], torch.cat((hf_cos, hf_cos), dim=-1))
    assert torch.equal(sin[0, 0], torch.cat((hf_sin, hf_sin), dim=-1))


def test_alpha_scales_each_pairs_frequency():
    """Pair i rotates exp(alpha_i) times faster: alpha = ln 2 on one pair gives it the angles of twice the
    position, and leaves the other pairs' alone."""
    alpha = torch.zeros(PAIRS)
    alpha[5] = math.log(2.0)
    plain, _ = get_cos_sin_matrix(_config(torch.zeros(PAIRS)), num_positions=2048)
    scaled, _ = get_cos_sin_matrix(_config(alpha), num_positions=1024)
    plain, scaled = plain[0, 0], scaled[0, 0]
    torch.testing.assert_close(scaled[:, 10], plain[0:2048:2, 10], rtol=0, atol=1e-5)
    others = [c for c in range(2 * PAIRS) if c not in (10, 11)]
    assert torch.equal(scaled[:, others], plain[:1024, others])
    assert not torch.allclose(scaled[:, 10], plain[:1024, 10], atol=1e-2)


def test_zero_alpha_is_the_table_without_lerope():
    with_zero = get_cos_sin_matrix(_config(torch.zeros(PAIRS)), num_positions=70000)
    config = _config()
    config.lerope = False
    for ours, plain in zip(with_zero, get_cos_sin_matrix(config, num_positions=70000)):
        assert torch.equal(ours, plain)


def test_float32_angles_are_what_the_tables_follow_near_the_last_position():
    """The DECISION this test documents: the tables follow HF's float32 angle, not the exact product. At the
    model's last position the fastest pair's float32 angle is a multiple of 1/16 rad (or coarser), so it sits up
    to 1/32 rad from the float64 product; the table has the cos of the float32 angle."""
    config = _config(torch.zeros(PAIRS))  # pair 0: frequency exactly 1
    position = MAX_POSITIONS - 1
    inv_freq = _hf_inv_freq(config)
    assert inv_freq[0].item() == 1.0
    cos, _ = get_cos_sin_matrix(config)
    row = cos[0, 0, position]
    float32_angle = torch.tensor(float(position), dtype=torch.float32) * inv_freq
    assert torch.equal(row[0::2], float32_angle.cos())
    # Pair 0's angle is the position itself, exact in float32; pair 1's is not a multiple of its 1/16 step.
    exact = position * inv_freq.double()
    rounding = (float32_angle.double() - exact).abs()
    assert rounding[0] == 0 and 0 < rounding[1] <= 1 / 32
    assert (float32_angle[1].item() * 16) == round(float32_angle[1].item() * 16)
    # The cos of the exact product differs from the table by more than float32 resolution: a real choice.
    assert abs(math.cos(exact[1].item()) - row[2].item()) > 1e-4


def test_lerope_needs_its_alpha(expect_error):
    config = mistral_large_4_hf_config()
    assert config.lerope and config.lerope_alpha is None  # set by whoever loads the checkpoint
    with expect_error(ValueError, "lerope_alpha"):
        get_cos_sin_matrix(config, num_positions=8)
    config.lerope_alpha = [0.0] * (PAIRS - 1)
    with expect_error(ValueError, r"expected \(32,\)"):
        get_cos_sin_matrix(config, num_positions=8)
    assert lerope_alpha(glm_5_3_hf_config()) is None


# ---------------------------------------------------------------------------------------------------
# SSMax: position terms per chunk, per-layer weight, and their product
# ---------------------------------------------------------------------------------------------------
def test_position_terms_are_ln_of_the_global_position_plus_one():
    """Hand-sized: SP 2, 2 rows per chip. Rows are chip-major; the chunk at offset 4 holds positions 4..7."""
    first = ssmax_position_terms_host(0, sp=2, chunk_local=2)
    assert first.shape == (1, 1, 4, 2) and first.dtype == torch.bfloat16
    bf16 = lambda values: torch.tensor(values, dtype=torch.float32).to(torch.bfloat16)  # noqa: E731
    assert torch.equal(first[0, 0, :, 0], bf16([0.0, math.log(2), math.log(3), math.log(4)]))
    assert torch.equal(first[0, 0, :, 1], bf16([1.0, 1.0, 1.0, 1.0]))
    second = ssmax_position_terms_host(4, sp=2, chunk_local=2)
    assert torch.equal(second[0, 0, :, 0], bf16([math.log(5), math.log(6), math.log(7), math.log(8)]))


@pytest.mark.parametrize(
    "kv_actual",
    [0, 2560, 5120, 1_046_016, 640, 2560 + 1280, 96, 2560 + 2 * 640 + 32],
    ids=["chunk0", "chunk1", "chunk2", "chunk408", "chip1", "chunk1_chip2", "mid_chip0", "chunk1_mid_chip2"],
)
def test_position_terms_follow_the_sp_shard_and_the_chunk_offset(kv_actual):
    """SP 4, 640 rows per chip (the 4x4 stage's 2560-token chunk). Whatever the offset, including one that is
    not chunk aligned (a rotated slab), the row that carries global position p holds ln(p + 1)."""
    sp, chunk_local = 4, 640
    terms = ssmax_position_terms_host(kv_actual, sp, chunk_local)[0, 0].float()
    rows = set()
    for position in range(kv_actual, kv_actual + sp * chunk_local):
        row = rotated_row_of_position(kv_actual, sp, chunk_local, position)
        rows.add(row)
        expected = torch.tensor(math.log(position + 1), dtype=torch.float32).to(torch.bfloat16).float()
        assert terms[row, 0] == expected, f"position {position} at row {row}"
    assert rows == set(range(sp * chunk_local))
    assert (terms[:, 1] == 1).all()
    if kv_actual == 2560:  # chip 2's first row is position 2560 + 2 * 640
        assert terms[2 * 640, 0] == torch.tensor(math.log(3841.0)).to(torch.bfloat16).float()


def test_ssmax_table_covers_every_tile_start_in_a_slab():
    """Advance through one cached slab a tile at a time. Each step consumes 32 rows on just
    one chip. The next full window, including the padded tail, must equal the eager operand."""
    sp, chunk = 4, 2560
    local = chunk // sp
    shards = ssmax_position_table_host(sp, chunk, chunk).view(sp, 2 * local, 2)
    consumed = [0] * sp
    for start in range(0, chunk, 32):
        window = torch.cat([shard[n : n + local] for shard, n in zip(shards, consumed)])
        assert torch.equal(window, ssmax_position_terms_host(start, sp, local)[0, 0]), start
        consumed[start // local] += 32


def test_position_term_at_the_last_position_is_ln_2_pow_20_in_bf16():
    """ln(1,048,576) = 13.8629...; bf16 holds values in [8, 16) in steps of 1/16, so the term is 13.875."""
    kv_actual = MAX_POSITIONS - 2560
    terms = ssmax_position_terms_host(kv_actual, sp=4, chunk_local=640)[0, 0].float()
    row = rotated_row_of_position(kv_actual, 4, 640, MAX_POSITIONS - 1)
    assert terms[row, 0].item() == 13.875


def test_ssmax_weight_gives_each_q_column_its_heads_scale_and_bias():
    """Hand-sized: 2 heads, 2 q columns per head."""
    weight = ssmax_weight_host(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0]), head_dim=2)
    assert weight.shape == (1, 1, 2, 4)
    assert weight[0, 0].tolist() == [[1.0, 1.0, 2.0, 2.0], [3.0, 3.0, 4.0, 4.0]]


def test_terms_times_weight_is_hf_softmax_scaling():
    """The device's matmul of the chunk's position terms with a layer's weight is HF's factor
    ``scale * ln(pos + 1) + bias`` for every (position, head), from the same bf16 operands."""
    heads, qk_head_dim, sp, chunk_local, kv_actual = 64, 128, 4, 640, 1_046_016
    generator = torch.Generator().manual_seed(9)
    scale = (torch.rand(heads, generator=generator) * 0.25 - 0.08).to(torch.bfloat16)
    bias = (torch.rand(heads, generator=generator) * 0.3 + 0.9).to(torch.bfloat16)
    terms = ssmax_position_terms_host(kv_actual, sp, chunk_local)[0, 0]
    weight = ssmax_weight_host(scale, bias, qk_head_dim)[0, 0]
    multiplier = (terms.float() @ weight.float()).view(sp * chunk_local, heads, qk_head_dim)
    assert (multiplier == multiplier[:, :, :1]).all()  # one factor per head

    positions = torch.tensor(
        [p for p in range(kv_actual, kv_actual + sp * chunk_local)], dtype=torch.int64
    )  # MistralLarge4TextSoftmaxScaling.forward, head_dim_first, in float32 on the bf16 operands
    log_pos = (positions + 1).float().log().to(torch.bfloat16).float()
    hf = scale.float()[None, :] * log_pos[:, None] + bias.float()[None, :]
    rows = torch.tensor([rotated_row_of_position(kv_actual, sp, chunk_local, int(p)) for p in positions])
    torch.testing.assert_close(multiplier[rows, :, 0], hf, rtol=0, atol=1e-6)
    # The factor is far from 1 here and differs by head, and its sign of slope too: SSMax is not trivial.
    assert multiplier.max() > 2.5 and multiplier.min() < 0.5


def test_query_scale_buffer_holds_the_position_terms_for_an_ssmax_model():
    """The per-chunk query-scale buffer (ChunkMetadata.llama4_scale) is 2 columns wide for SSMax and holds the
    position terms; Mistral Small 4's is its q latent's width."""
    mesh = types.SimpleNamespace(shape=(4, 4))
    large = _config()
    assert has_ssmax(large) and not has_ssmax(mistral4_hf_config()) and not has_ssmax(glm_5_3_hf_config())
    assert _llama4_scale_geometry(large, mesh, 0) == (1, 2, [2, None])
    small = mistral4_hf_config()
    assert _llama4_scale_geometry(small, mesh, 0) == (1, small.q_lora_rank, [2, None])
    host = _llama4_scale_host_for(large, mesh, 2560, 2560, 0)
    assert torch.equal(host, ssmax_position_terms_host(2560, 4, 640))


def test_reference_cache_key_follows_ssmax_and_lerope():
    """A cached CPU reference must not be served for another alpha or without SSMax."""
    hidden = torch.zeros(4, 8, dtype=torch.bfloat16)
    weights = {"q_proj.weight": torch.zeros(2, 2)}
    config = _config()
    key = _ref_cache_key(config, weights, hidden, 0)
    other_alpha = _config(_alpha(seed=4))
    assert _ref_cache_key(other_alpha, weights, hidden, 0) != key
    no_ssmax = _config()
    no_ssmax.ssmax_scaling = False
    assert _ref_cache_key(no_ssmax, weights, hidden, 0) != key
    assert _ref_cache_key(_config(), weights, hidden, 0) == key
