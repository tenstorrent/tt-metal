# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Component oracles on tiny synthetic Qwen4-family weights (hidden 128, 4 layers; no device, no checkpoint).

Checks: shapes, determinism, causality, decode step == last row of the prefill form, TP/EP partial sums == full output,
and independent re-implementations of the formulas that a layout/convention mistake would break.
"""

import math

import pytest
import torch
import torch.nn.functional as F
from torch.testing import assert_close

from models.demos.blackhole.qwen4_35b_a3b.checkpoint import FINAL_MIXER_PREFIX, LM
from models.demos.blackhole.qwen4_35b_a3b.reference import ngram_token_ids, rope_cos_sin, zero_centered_rms_norm
from models.demos.blackhole.qwen4_35b_a3b.synthetic import synthetic_source, tiny_config
from models.demos.blackhole.qwen4_35b_a3b.tt.gdn import Gdn, GdnWeights
from models.demos.blackhole.qwen4_35b_a3b.tt.gr import GatedResidual, GatedResidualWeights
from models.demos.blackhole.qwen4_35b_a3b.tt.layer import DecoderLayer
from models.demos.blackhole.qwen4_35b_a3b.tt.model import TextModel, text_rope
from models.demos.blackhole.qwen4_35b_a3b.tt.moe import Moe, MoeWeights
from models.demos.blackhole.qwen4_35b_a3b.tt.mtp import Mtp
from models.demos.blackhole.qwen4_35b_a3b.tt.ple import HostPLEEmbedding, Ple, PleWeights
from models.demos.blackhole.qwen4_35b_a3b.tt.qsa import Qsa, QsaWeights, causal_mask

TOL = {"atol": 2e-4, "rtol": 2e-4}


@pytest.fixture(scope="module")
def cfg():
    return tiny_config()


@pytest.fixture(scope="module")
def src(cfg):
    return synthetic_source(cfg, seed=11)


def layer_prefix(index):
    return f"{LM}.layers.{index}"


# ------------------------------------------------------------------------------------------------ hyper-connections
def test_gr_weights_shapes_and_mixer(cfg, src, expect_error):
    gr = GatedResidual(GatedResidualWeights.load(src, cfg, f"{layer_prefix(0)}.attn_hyper_connection"), cfg)
    mixer = GatedResidual(GatedResidualWeights.load(src, cfg, FINAL_MIXER_PREFIX, inject=False), cfg)
    torch.manual_seed(0)
    h = torch.randn(2, 5, cfg.residual_width)
    x, state = gr.read(h)
    assert x.shape == (2, 5, cfg.hidden_size) and state.injection.shape == (2, 5, cfg.residual_branches)
    assert gr.write(torch.randn_like(x), state).shape == h.shape
    assert (state.injection > 0).all() and (state.injection < 2).all()  # 2 * sigmoid
    assert mixer.mix(h).shape == (2, 5, cfg.hidden_size) and torch.equal(mixer.mix(h), mixer.mix(h))
    with expect_error(ValueError, match="mixer has no injection"):
        mixer.read(h)
    with expect_error(ValueError, match="width"):
        gr.read(h[..., :-1])


# ------------------------------------------------------------------------------------------------ GDN
def _gdn(cfg, src, layer=0):
    return Gdn(GdnWeights.load(src, cfg, layer_prefix(layer)))


def test_gdn_chunked_prefill_equals_decode_steps(cfg, src):
    gdn = _gdn(cfg, src)
    torch.manual_seed(1)
    x = torch.randn(2, 70, cfg.hidden_size)  # > 64: two chunks, the second one padded
    full, full_state = gdn.forward(x)  # auto = chunked
    steps, state = [], None
    for t in range(70):
        step, state = gdn.forward(x[:, t : t + 1], state)  # S = 1 = the recurrent decode step
        steps.append(step)
    assert_close(torch.cat(steps, 1), full, **TOL)
    assert_close(state.recurrent, full_state.recurrent, **TOL)
    assert_close(state.conv, full_state.conv)
    prefix, state = gdn.forward(x[:, :33])
    tail = []
    for t in range(33, 70):
        step, state = gdn.forward(x[:, t : t + 1], state)
        tail.append(step)
    assert_close(torch.cat([prefix, *tail], 1), full, **TOL)
    assert full_state.recurrent.dtype == torch.float32 and full_state.conv.shape == (2, cfg.gdn_qkv_width, 3)
    assert_close(gdn.forward(x[:, :9], mode="recurrent")[0], gdn.forward(x[:, :9], mode="chunked")[0], **TOL)


def test_gdn_is_deterministic_and_causal(cfg, src):
    gdn = _gdn(cfg, src)
    torch.manual_seed(2)
    x = torch.randn(2, 40, cfg.hidden_size)
    base, _ = gdn.forward(x)
    assert torch.equal(gdn.forward(x)[0], base)
    x2 = x.clone()
    x2[:, 25] += 3.0
    changed, _ = gdn.forward(x2)
    assert_close(changed[:, :25], base[:, :25], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(changed[:, 25:], base[:, 25:])


@pytest.mark.parametrize("tp", [2, 4])
def test_gdn_tp_shards_sum_to_the_full_output(cfg, src, tp):
    gdn = _gdn(cfg, src)
    per_chip = cfg.per_chip(tp).gdn
    torch.manual_seed(3)
    x = torch.randn(2, 37, cfg.hidden_size)
    full, full_state = gdn.forward(x)
    partials, states = [], []
    for chip in range(tp):
        shard = gdn.weights.chip_shard(tp, chip)
        # the shard really has the per-chip dims the config derives
        assert (shard.dims.qk_heads, shard.dims.value_heads, shard.dims.qkv_width) == (
            per_chip.qk_heads,
            per_chip.value_heads,
            per_chip.qkv_width,
        )
        assert shard.qkv.shape[0] == per_chip.qkv_width and shard.z.shape[0] == per_chip.value_width
        out, state = Gdn(shard).forward(x)
        assert state.recurrent.shape[1:] == per_chip.state_shape
        partials.append(out)
        states.append(state.recurrent)
    assert_close(sum(partials), full, **TOL)  # the block's single all-reduce
    assert_close(torch.cat(states, dim=1), full_state.recurrent, **TOL)  # heads are contiguous per chip


def test_gdn_gate_activation_and_state_contract(cfg, src, expect_error):
    gdn = _gdn(cfg, src)
    x = torch.randn(1, 6, cfg.hidden_size)
    sigmoid_out, _ = gdn.forward(x)
    silu_out, _ = Gdn(GdnWeights.load(src, tiny_config(output_gate_type="silu"), layer_prefix(0))).forward(x)
    assert not torch.allclose(sigmoid_out, silu_out)
    state = gdn.initial_state(1, x.dtype)
    with expect_error(ValueError, match="FP32"):
        gdn.forward(x, type(state)(state.conv, state.recurrent.bfloat16()))
    with expect_error(ValueError, match="conv state"):
        gdn.forward(x, type(state)(state.conv[:, :, :2], state.recurrent))
    with expect_error(ValueError, match="unknown GDN mode"):
        gdn.forward(x, mode="fast")


# ------------------------------------------------------------------------------------------------ QSA
def _qsa(cfg, src, layer=3):
    return Qsa(QsaWeights.load(src, cfg, layer_prefix(layer)))


def _forward_qsa(qsa, cfg, x, state=None, previous=0):
    batch, sequence, _ = x.shape
    cos, sin = text_rope(cfg, batch=batch, length=previous + sequence, dtype=x.dtype)
    return qsa.forward(x, (cos, sin), causal_mask(batch, sequence, previous), state=state)


def test_qsa_decode_equals_prefill_with_selection_active(cfg, src):
    qsa = _qsa(cfg, src)
    torch.manual_seed(4)
    length, split = 44, 35  # budget 16 tokens = 4 groups: selection prunes once more than 4 groups are complete
    x = torch.randn(2, length, cfg.hidden_size)
    full, full_state, full_sel = _forward_qsa(qsa, cfg, x)
    assert full.shape == x.shape and full_sel.shape == (2, 1, length, length)
    out, state, _ = _forward_qsa(qsa, cfg, x[:, :split])
    rows = [out]
    for t in range(split, length):
        step, state, selected = _forward_qsa(qsa, cfg, x[:, t : t + 1], state, previous=t)
        assert torch.equal(
            selected[:, :, 0], full_sel[:, :, t, : t + 1]
        )  # same tokens selected in decode as in prefill
        assert not full_sel[:, :, t, t + 1 :].any()
        rows.append(step)
    assert_close(torch.cat(rows, 1), full, **TOL)
    assert state.keys.shape == (2, cfg.qsa_kv_heads, length, cfg.qsa_head_dim) and state.length == length
    last = full_sel[:, 0, -1]
    assert (last.sum(-1) <= cfg.max_attended_tokens).all() and (last.sum(-1) < length).all()


def test_qsa_is_deterministic_and_causal(cfg, src):
    qsa = _qsa(cfg, src)
    torch.manual_seed(5)
    x = torch.randn(1, 30, cfg.hidden_size)
    base, _, _ = _forward_qsa(qsa, cfg, x)
    assert torch.equal(_forward_qsa(qsa, cfg, x)[0], base)
    x2 = x.clone()
    x2[:, 20] += 3.0
    changed, _, _ = _forward_qsa(qsa, cfg, x2)
    assert_close(changed[:, :20], base[:, :20], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(changed[:, 20:], base[:, 20:])


def _dense_attention_reference(w, d, cos, sin, x):
    """Independent dense causal attention from the HF formulas (explicit per-head loop, h // gqa KV mapping)."""

    batch, sequence, _ = x.shape
    qg = (x @ w.qg.T).view(batch, sequence, d.query_heads, 2 * d.head_dim)
    q, gate = qg[..., : d.head_dim], qg[..., d.head_dim :]
    k = (x @ w.k.T).view(batch, sequence, d.kv_heads, d.head_dim)
    v = (x @ w.v.T).view(batch, sequence, d.kv_heads, d.head_dim)
    q, k = zero_centered_rms_norm(q, w.q_norm, w.eps), zero_centered_rms_norm(k, w.k_norm, w.eps)

    def rope(t):  # t [B, S, heads, D]; rotate the first rope dims as pairs (i, i + rot/2)
        rot = d.rope_dim
        a, b = t[..., : rot // 2], t[..., rot // 2 : rot]
        c, s = cos[:, :, None, : rot // 2], sin[:, :, None, : rot // 2]
        return torch.cat([a * c - b * s, b * c + a * s, t[..., rot:]], -1)

    q, k = rope(q), rope(k)
    gqa = d.query_heads // d.kv_heads
    out = torch.zeros(batch, sequence, d.query_heads, d.head_dim)
    for h in range(d.query_heads):
        kv = h // gqa  # query heads 0..gqa-1 share KV head 0
        scores = torch.einsum("bsd,btd->bst", q[:, :, h], k[:, :, kv]) / math.sqrt(d.head_dim)
        scores = scores.masked_fill(~torch.tril(torch.ones(sequence, sequence, dtype=torch.bool)), float("-inf"))
        out[:, :, h] = torch.einsum("bst,btd->bsd", scores.softmax(-1), v[:, :, kv])
    return (out * torch.sigmoid(gate)).flatten(-2) @ w.out.T


def test_qsa_equals_dense_attention_while_the_context_fits_the_budget(cfg, src):
    qsa = _qsa(cfg, src)
    torch.manual_seed(6)
    x = torch.randn(2, cfg.index_budget, cfg.hidden_size)  # context <= budget: every complete group is selected
    out, _, selected = _forward_qsa(qsa, cfg, x)
    assert torch.equal(selected, causal_mask(2, cfg.index_budget))  # selection is a no-op ...
    cos, sin = text_rope(cfg, batch=2, length=cfg.index_budget, dtype=x.dtype)
    assert_close(
        out, _dense_attention_reference(qsa.weights, qsa.weights.dims, cos, sin, x), atol=1e-4, rtol=1e-3
    )  # ... so QSA == dense


@pytest.mark.parametrize("tp", [2, 4])
def test_qsa_tp_kv_dp_users_partials_sum_to_the_full_output(cfg, src, tp):
    qsa = _qsa(cfg, src)
    geometry = cfg.per_chip(tp).qsa
    torch.manual_seed(7)
    batch = 4
    x = torch.randn(batch, 38, cfg.hidden_size)
    full, full_state, _ = _forward_qsa(qsa, cfg, x)
    for dp in range(geometry.dp):
        users, partials = None, []
        for kv in range(geometry.kv_tp):
            chip = dp * geometry.kv_tp + kv
            placement = geometry.chip(chip, batch)
            assert (placement.dp_index, placement.kv_index) == (dp, kv)
            shard = qsa.weights.chip_shard(geometry, chip)
            assert (shard.dims.query_heads, shard.dims.kv_heads) == (
                geometry.q_heads_per_chip,
                geometry.kv_heads_per_chip,
            )
            assert shard.qg.shape[0] == 2 * geometry.q_width_per_chip and shard.k.shape[0] == geometry.kv_width_per_chip
            users = slice(*placement.users)
            out, state, _ = _forward_qsa(Qsa(shard), cfg, x[users])
            assert state.keys.shape[1] == 1  # one KV head per chip: the cache is not duplicated
            assert torch.equal(state.keys[:, 0], full_state.keys[users][:, kv])
            partials.append(out)
        assert_close(sum(partials), full[users], **TOL)  # the block's single all-reduce over the kv pair


def test_qsa_validates_inputs_and_accepts_float_masks(cfg, src, expect_error):
    qsa = _qsa(cfg, src)
    x = torch.randn(1, 12, cfg.hidden_size)
    cos, sin = text_rope(cfg, batch=1, length=12, dtype=x.dtype)
    mask = causal_mask(1, 12)
    out, _, _ = qsa.forward(x, (cos, sin), mask)
    float_mask = torch.where(mask, 0.0, torch.finfo(torch.float32).min)
    assert_close(qsa.forward(x, (cos, sin), float_mask)[0], out)
    with expect_error(ValueError, match="mask"):
        qsa.forward(x, (cos, sin), mask[..., :-1])
    with expect_error(ValueError, match="position embeddings"):
        qsa.forward(x, (cos[:, :-1], sin[:, :-1]), mask)


# ------------------------------------------------------------------------------------------------ MoE
def _moe(cfg, src, prefix=None):
    return Moe(MoeWeights(src, cfg, prefix or f"{layer_prefix(0)}.mlp"))


def test_moe_matches_a_token_by_token_reference(cfg, src):
    moe = _moe(cfg, src)
    torch.manual_seed(8)
    x = torch.randn(2, 9, cfg.hidden_size)
    out, routing = moe(x)
    assert out.shape == x.shape and routing.indices.shape == (18, cfg.top_k)
    assert_close(routing.scores.sum(-1), torch.ones(18))
    flat = x.reshape(-1, cfg.hidden_size)
    mlp = f"{layer_prefix(0)}.mlp"
    gate, up, down = (src.tensor(f"{mlp}.shared_expert.{n}.weight") for n in ("gate_proj", "up_proj", "down_proj"))
    scalar = src.tensor(f"{mlp}.shared_expert_gate.weight")[0]
    big_i = cfg.expert_intermediate_size
    for token in range(18):
        want = torch.zeros(cfg.hidden_size)
        for slot in range(cfg.top_k):
            gate_up, expert_down = moe.weights.expert(int(routing.indices[token, slot]))
            hidden = F.silu(gate_up[:big_i] @ flat[token]) * (
                gate_up[big_i:] @ flat[token]
            )  # rows [0,I) gate, [I,2I) up
            want += routing.scores[token, slot] * (expert_down @ hidden)
        shared = down @ (F.silu(gate @ flat[token]) * (up @ flat[token]))
        want += torch.sigmoid(scalar @ flat[token]) * shared
        assert_close(out.reshape(-1, cfg.hidden_size)[token], want, atol=1e-4, rtol=1e-3)
    assert torch.equal(moe(x)[0], out)  # deterministic
    assert_close(moe(x[:1, :1])[0][0, 0], out[0, 0], atol=1e-5, rtol=1e-4)  # a token does not depend on the others


@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("which", ["moe_ep", "moe_hybrid"])
def test_moe_partials_over_chips_sum_to_the_full_output(cfg, src, tp, which):
    moe = _moe(cfg, src)
    layout = getattr(cfg.per_chip(tp), which)
    torch.manual_seed(9)
    x = torch.randn(2, 16, cfg.hidden_size)
    full, routing = moe(x)
    partials = moe.partitioned_forward(x, layout)
    assert len(partials) == tp and all(p.shape == x.shape for p in partials)
    assert_close(sum(partials), full, atol=1e-4, rtol=1e-3)  # one all-reduce of [rows, H] per block
    # chips of one expert group see exactly that group's experts, and every group gets work
    for chip in range(tp):
        experts, _ = layout.chip_slice(chip)
        assert experts[1] - experts[0] == layout.experts_per_group
    assert not any(torch.allclose(p, full) for p in partials) or layout.chips == 1


def test_moe_layout_slices_gate_and_up_halves_separately(cfg, src):
    """A TP split of the intermediate dim must slice gate rows [a,b) AND up rows [I+a, I+b) of the fused gate_up."""

    moe = _moe(cfg, src)
    layout = cfg.per_chip(4).moe_hybrid
    assert layout.inter_per_chip == cfg.expert_intermediate_size // 2
    x = torch.randn(1, 6, cfg.hidden_size)
    flat = x.reshape(-1, cfg.hidden_size)
    routing = moe.route(flat)
    (e0, e1), (a, b) = layout.chip_slice(1)
    got = moe._routed(flat, routing, experts=(e0, e1), inter=(a, b))
    big_i = cfg.expert_intermediate_size
    wrong = torch.zeros_like(flat)  # contiguous rows [a, b) of the fused matrix: the classic mistake
    for expert in torch.unique(routing.indices).tolist():
        if not e0 <= expert < e1:
            continue
        token, slot = torch.where(routing.indices == expert)
        gate_up, down = moe.weights.expert(expert)
        pair = F.linear(flat[token], gate_up[2 * a : 2 * b]).chunk(2, -1)
        wrong.index_add_(
            0, token, F.linear(F.silu(pair[0]) * pair[1], down[:, a:b]) * routing.scores[token, slot, None]
        )
    assert got.abs().sum() > 0 and not torch.allclose(got, wrong)


# ------------------------------------------------------------------------------------------------ PLE
def test_ple_layer_placement_and_hash_metadata_check(cfg, src, expect_error):
    assert cfg.ple_layers == (1,)
    assert DecoderLayer.load(src, cfg, layer=0).ple is None and DecoderLayer.load(src, cfg, layer=2).ple is None
    assert DecoderLayer.load(src, cfg, layer=1).ple is not None
    assert DecoderLayer.load(src, cfg, mtp=0).ple is None  # the MTP layer carries no PLE
    HostPLEEmbedding(src, cfg)  # derived hash == stored metadata tensors
    bad = type(src)(
        {
            **src.tensors,
            f"{layer_prefix(1)}.ple.ple_embedding.layer_multipliers": src.tensor(
                f"{layer_prefix(1)}.ple.ple_embedding.layer_multipliers"
            )
            + 2,
        }
    )
    with expect_error(ValueError, match="layer_multipliers"):
        HostPLEEmbedding(bad, cfg)


def test_ple_lookup_rows_are_the_hashed_table_rows(cfg, src):
    embedding = HostPLEEmbedding(src, cfg)
    ids = torch.randint(0, cfg.vocab_size, (2, 7))
    rows, context = embedding.lookup(ids)
    table = torch.cat([src.tensor(name) for name in embedding.table_names])
    head_ids, _ = ngram_token_ids(ids, None, cfg.eos_token_id, embedding.spec)
    assert rows.shape == (2, 7, cfg.ple_embedding_width) and context.shape == (2, cfg.ngram_size - 1)
    for b, t in ((0, 0), (1, 3), (1, 6)):
        assert torch.equal(rows[b, t], torch.cat([table[i] for i in head_ids[b, t].tolist()]))


def _ple(cfg, src):
    return Ple(HostPLEEmbedding(src, cfg), PleWeights.load(src, cfg))


def test_ple_streaming_equals_one_shot(cfg, src):
    ple = _ple(cfg, src)
    torch.manual_seed(10)
    ids = torch.randint(0, cfg.vocab_size, (2, 16))
    ids[:, 6] = cfg.eos_token_id
    hidden = torch.randn(2, 16, cfg.residual_width)
    full, full_state = ple.forward(hidden, ids)
    assert full.shape == hidden.shape
    assert full_state.conv.shape == (
        2,
        cfg.residual_width,
        cfg.ple_conv_state_len,
    ) and full_state.token_context.shape == (2, 2)
    out, state = ple.forward(hidden[:, :9], ids[:, :9])
    rows = [out]
    for t in range(9, 16):
        step, state = ple.forward(hidden[:, t : t + 1], ids[:, t : t + 1], state)
        rows.append(step)
    assert_close(torch.cat(rows, 1), full, atol=1e-5, rtol=1e-5)
    assert_close(state.conv, full_state.conv)
    assert torch.equal(state.token_context, full_state.token_context)
    assert torch.equal(ple.forward(hidden, ids)[0], full)


def test_ple_single_token_formula(cfg, src):
    """Position 0 has no conv history: out = gv + silu(w[:, K-1] * norm(gv)); gate = signed sqrt of <key, query>/sqrt(H)."""

    ple = _ple(cfg, src)
    w = ple.weights
    torch.manual_seed(11)
    ids = torch.randint(0, cfg.vocab_size, (1, 1))
    hidden = torch.randn(1, 1, cfg.residual_width)
    out, _ = ple.forward(hidden, ids)
    embeddings, _ = ple.embedding.lookup(ids)
    h, streams = cfg.hidden_size, cfg.residual_branches
    key = torch.stack(
        [
            zero_centered_rms_norm(
                (embeddings @ w.key.T)[0, 0, k * h : (k + 1) * h], w.norm_key[k * h : (k + 1) * h], 1e-6
            )
            for k in range(streams)
        ]
    )
    query = torch.stack(
        [
            zero_centered_rms_norm(hidden[0, 0, k * h : (k + 1) * h], w.norm_query[k * h : (k + 1) * h], 1e-6)
            for k in range(streams)
        ]
    )
    value = (embeddings @ w.value.T)[0, 0]
    gate = (key * query).sum(-1) / math.sqrt(h)
    gate = torch.sign(gate) * torch.sqrt(gate.abs().clamp_min(1e-6))
    gv = torch.cat([torch.sigmoid(gate[k]) * value for k in range(streams)])
    normalized = torch.cat(
        [
            zero_centered_rms_norm(gv[k * h : (k + 1) * h], w.norm_conv[k * h : (k + 1) * h], 1e-6)
            for k in range(streams)
        ]
    )
    want = gv + F.silu(w.conv[:, 0, -1] * normalized)
    assert_close(out[0, 0], want, atol=1e-5, rtol=1e-4)


# ------------------------------------------------------------------------------------------------ MTP
def test_mtp_draft_step_shapes_and_decode_equals_prefill(cfg, src):
    layer = DecoderLayer.load(src, cfg, mtp=0)
    assert layer.kind == "full_attention"
    mtp = Mtp.load(src, cfg, layers=[layer])
    torch.manual_seed(12)
    length, split = 30, 22
    embedding, hidden = torch.randn(1, length, cfg.hidden_size), torch.randn(1, length, cfg.residual_width)

    def run(lo, hi, states):
        cos, sin = text_rope(cfg, batch=1, length=hi, dtype=hidden.dtype)
        return mtp.forward(
            embedding[:, lo:hi],
            hidden[:, lo:hi],
            states=states,
            position_embeddings=(cos, sin),
            attention_mask=causal_mask(1, hi - lo, lo),
        )

    chained, mixed, states = run(0, length, None)
    assert chained.shape == (1, length, cfg.residual_width) and mixed.shape == (1, length, cfg.hidden_size)
    assert_close(mtp.mixer.mix(chained), mixed)
    _, _, states = run(0, split, None)
    rows_chained, rows_mixed = [], []
    for t in range(split, length):
        c, m, states = run(t, t + 1, states)
        rows_chained.append(c)
        rows_mixed.append(m)
    assert_close(torch.cat(rows_chained, 1), chained[:, split:], **TOL)
    assert_close(torch.cat(rows_mixed, 1), mixed[:, split:], **TOL)
    # the two documented granularities of pre_fc_norm_hidden give different drafts (open convention)
    other, _, _ = mtp.forward(
        embedding,
        hidden,
        hidden_norm="global",
        position_embeddings=text_rope(cfg, batch=1, length=length, dtype=hidden.dtype),
        attention_mask=causal_mask(1, length),
    )
    assert not torch.allclose(other, chained)


# ------------------------------------------------------------------------------------------------ whole chain
def test_model_chain_decode_equals_prefill_and_is_causal(cfg, src):
    model = TextModel(src, cfg)
    torch.manual_seed(13)
    ids = torch.randint(3, cfg.vocab_size, (2, 42))
    ids[:, 11] = cfg.eos_token_id
    full = model.forward(ids)
    assert full.residual.shape == (2, 42, cfg.residual_width) and full.logits.shape == (2, 42, cfg.vocab_size)
    assert (
        set(full.aux) == {0, 1, 2, 3}
        and full.aux[3].selected_tokens is not None
        and full.aux[0].selected_tokens is None
    )
    assert full.aux[3].selected_tokens[:, 0, -1].sum(-1).max() < 42  # QSA selection pruned the last row
    assert torch.equal(model.forward(ids).logits, full.logits)  # deterministic

    split = 34
    out = model.forward(ids[:, :split])
    rows, state = [out.logits], out.state
    for t in range(split, 42):
        step = model.forward(ids[:, t : t + 1], state=state)
        rows.append(step.logits)
        state = step.state
    assert state.position == 42
    assert_close(torch.cat(rows, 1), full.logits, atol=2e-3, rtol=2e-3)
    assert torch.equal(torch.cat(rows, 1).argmax(-1), full.logits.argmax(-1))

    changed = ids.clone()
    changed[:, 30] = (changed[:, 30] + 1) % cfg.vocab_size
    after = model.forward(changed)
    assert_close(after.logits[:, :30], full.logits[:, :30], atol=1e-4, rtol=1e-4)
    assert not torch.allclose(after.logits[:, 30:], full.logits[:, 30:])


def test_model_runs_on_bf16_weights_and_layer_subsets(cfg):
    src16 = synthetic_source(cfg, seed=11, dtype=torch.bfloat16)
    model = TextModel(src16, cfg)
    ids = torch.randint(3, cfg.vocab_size, (1, 20))
    out = model.forward(ids)
    assert out.logits.dtype == torch.bfloat16 and torch.isfinite(out.logits.float()).all()
    assert out.state.layers[0].attention.recurrent.dtype == torch.float32  # GDN state stays FP32 under bf16 weights
    short = model.forward(ids, layers=[0, 3], return_logits=False)
    assert set(short.state.layers) == {0, 3} and short.logits is None
    rope = text_rope(cfg, batch=1, length=5, dtype=torch.float32)
    assert_close(
        rope[0],
        rope_cos_sin(
            torch.arange(5)[None],
            cfg.qsa_rope_dim,
            cfg.rope_theta,
            mrope_section=cfg.mrope_section,
            dtype=torch.float32,
        )[0],
    )
