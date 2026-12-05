# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Pure-torch reference primitives on small synthetic shapes (no device, no checkpoint)."""

import math

import pytest
import torch
import torch.nn.functional as F
from torch.testing import assert_close

from models.demos.blackhole.qwen4_35b_a3b.reference import (
    apply_partial_rope,
    build_ngram_hash_spec,
    causal_depthwise_conv1d,
    gated_delta_chunked,
    gated_delta_recurrent,
    gated_residual_injection,
    gated_residual_read,
    gated_residual_write,
    mtp_input_fusion,
    ngram_token_ids,
    qsa_selected_token_mask,
    rope_cos_sin,
    router_topk,
    zero_centered_rms_norm,
)

EPS = 1e-6


def test_zero_centered_norm_group_statistics_are_per_group():
    torch.manual_seed(0)
    x, w = torch.randn(3, 5, 24), torch.randn(24) * 0.2
    grouped = zero_centered_rms_norm(x, w, EPS, group_size=8)
    for g in range(3):
        sl = slice(8 * g, 8 * g + 8)
        want = x[..., sl] * torch.rsqrt(x[..., sl].square().mean(-1, keepdim=True) + EPS) * (1 + w[sl])
        assert_close(grouped[..., sl], want)
    whole = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS) * (1 + w)
    assert_close(zero_centered_rms_norm(x, w, EPS), whole)
    assert not torch.allclose(grouped, whole)  # per-group != global unless the groups happen to have equal RMS


def test_hyper_connection_read_write_against_a_stream_loop():
    torch.manual_seed(1)
    streams, hidden, rank = 4, 16, 6
    residual = torch.randn(2, 3, streams * hidden)
    norm, down, up = (
        torch.randn(streams * hidden) * 0.1,
        torch.randn(rank, streams * hidden) * 0.2,
        torch.randn(streams * hidden, rank) * 0.2,
    )
    inject = torch.randn(streams, streams * hidden) * 0.2
    block_input, normalized = gated_residual_read(residual, norm, down, up, streams, hidden, EPS)
    injection = gated_residual_injection(normalized, inject, streams)
    assert block_input.shape == (2, 3, hidden) and injection.shape == (2, 3, streams)

    # independent loop: per-stream RMS norm with the 1 + w scale, rank-R mix, mean over streams of gate * normalized
    n = torch.stack(
        [
            residual[..., k * hidden : (k + 1) * hidden]
            * torch.rsqrt(residual[..., k * hidden : (k + 1) * hidden].square().mean(-1, keepdim=True) + EPS)
            * (1 + norm[k * hidden : (k + 1) * hidden])
            for k in range(streams)
        ],
        dim=-2,
    )
    flat = n.flatten(-2)
    gate = torch.sigmoid(F.silu(flat @ down.T / streams) @ up.T).view(2, 3, streams, hidden)
    assert_close(block_input, (gate * n).mean(-2))
    assert_close(injection, 2 * torch.sigmoid(flat @ inject.T / streams))

    y = torch.randn(2, 3, hidden)
    written = gated_residual_write(y, residual, injection, streams, hidden)
    for k in range(streams):
        assert_close(
            written[..., k * hidden : (k + 1) * hidden],
            residual[..., k * hidden : (k + 1) * hidden] + injection[..., k : k + 1] * y,
        )


def test_router_topk_normalizes_and_is_deterministic(expect_error):
    torch.manual_seed(2)
    logits = torch.randn(7, 16)
    scores, indices = router_topk(logits, 4)
    assert scores.shape == indices.shape == (7, 4)
    assert_close(scores.sum(-1), torch.ones(7))
    assert all(len(set(row)) == 4 for row in indices.tolist())
    probabilities = torch.softmax(logits, -1)
    assert_close(scores, probabilities.gather(-1, indices) / probabilities.gather(-1, indices).sum(-1, keepdim=True))
    raw, _ = router_topk(logits, 4, normalize=False)
    assert (raw.sum(-1) < 1).all()
    assert torch.equal(router_topk(logits, 4)[1], indices)
    with expect_error(ValueError, match="top_k"):
        router_topk(logits, 17)


def _scan_inputs(batch=2, sequence=70, heads=3, dk=16, dv=24, seed=3):
    g = torch.Generator().manual_seed(seed)
    q, k = torch.randn(batch, sequence, heads, dk, generator=g), torch.randn(batch, sequence, heads, dk, generator=g)
    v = torch.randn(batch, sequence, heads, dv, generator=g)
    log_decay = -torch.rand(batch, sequence, heads, generator=g) * 0.5
    beta = torch.rand(batch, sequence, heads, generator=g)
    state = torch.randn(batch, heads, dk, dv, generator=g) * 0.1
    return q, k, v, log_decay, beta, state


@pytest.mark.parametrize("chunk_size", [8, 16, 64])
def test_chunked_gated_delta_rule_equals_the_serial_scan(chunk_size):
    q, k, v, log_decay, beta, state = _scan_inputs()
    for initial in (None, state):
        out_r, state_r = gated_delta_recurrent(q, k, v, log_decay, beta, initial)
        out_c, state_c = gated_delta_chunked(q, k, v, log_decay, beta, initial, chunk_size=chunk_size)
        assert out_c.shape == out_r.shape == v.shape and state_c.dtype == torch.float32
        assert_close(out_c, out_r, atol=2e-4, rtol=2e-4)
        assert_close(state_c, state_r, atol=2e-4, rtol=2e-4)


def test_gated_delta_decode_steps_continue_a_chunked_prefill():
    q, k, v, log_decay, beta, _ = _scan_inputs(sequence=75)
    full, full_state = gated_delta_chunked(q, k, v, log_decay, beta)
    split = 67
    out, state = gated_delta_chunked(*(t[:, :split] for t in (q, k, v, log_decay, beta)))
    rows = [out]
    for t in range(split, 75):
        step, state = gated_delta_recurrent(*(x[:, t : t + 1] for x in (q, k, v, log_decay, beta)), state)
        rows.append(step)
    assert_close(torch.cat(rows, dim=1), full, atol=2e-4, rtol=2e-4)
    assert_close(state, full_state, atol=2e-4, rtol=2e-4)


def test_gated_delta_rule_is_causal_and_l2_normalizes():
    q, k, v, log_decay, beta, _ = _scan_inputs(sequence=20)
    base, _ = gated_delta_recurrent(q, k, v, log_decay, beta)
    v2 = v.clone()
    v2[:, 12:] += 5.0
    changed, _ = gated_delta_recurrent(q, k, v2, log_decay, beta)
    assert torch.equal(changed[:, :12], base[:, :12]) and not torch.equal(changed[:, 12:], base[:, 12:])
    scaled, _ = gated_delta_recurrent(q * 7, k * 0.3, v, log_decay, beta)  # q/k are l2-normalized inside
    assert_close(scaled, base, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("dilation", [1, 3])
def test_causal_conv_taps_and_streaming_state(dilation, expect_error):
    torch.manual_seed(4)
    channels, kernel, length = 6, 4, 23
    x, w = torch.randn(2, channels, length), torch.randn(channels, kernel)
    full, state = causal_depthwise_conv1d(x, w, dilation=dilation)
    assert state.shape == (2, channels, (kernel - 1) * dilation)
    padded = F.pad(x, ((kernel - 1) * dilation, 0))
    for t in range(length):  # tap j reads x[t - (K-1-j)*dilation]
        want = sum(w[:, j] * padded[:, :, t + j * dilation] for j in range(kernel))
        assert_close(full[:, :, t], want)
    parts, streaming_state = [], None
    for lo, hi in ((0, 5), (5, 6), (6, 23)):
        part, streaming_state = causal_depthwise_conv1d(x[:, :, lo:hi], w, streaming_state, dilation=dilation)
        parts.append(part)
    assert_close(torch.cat(parts, -1), full)
    assert_close(streaming_state, state)
    silu, _ = causal_depthwise_conv1d(x, w, dilation=dilation, activation="silu")
    assert_close(silu, F.silu(full))
    with expect_error(ValueError, match="conv state"):
        causal_depthwise_conv1d(x, w, torch.zeros(2, channels, 1), dilation=dilation)


def test_rope_text_equals_mrope_with_equal_axes_and_interleaves_otherwise():
    rotary, theta, section = 16, 1e4, (3, 3, 2)
    pos = torch.arange(11).unsqueeze(0).expand(2, -1)
    cos_t, sin_t = rope_cos_sin(pos, rotary, theta, dtype=torch.float32)
    cos_m, sin_m = rope_cos_sin(pos, rotary, theta, mrope_section=section, dtype=torch.float32)
    assert_close(cos_t, cos_m)
    assert_close(sin_t, sin_m)
    assert_close(cos_t[:, 0], torch.ones(2, rotary))  # position 0 is the identity rotation
    t, h, w = torch.arange(5)[None], torch.arange(5)[None] + 100, torch.arange(5)[None] + 1000
    cos, _ = rope_cos_sin(torch.stack([t, h, w]), rotary, theta, mrope_section=section, dtype=torch.float32)
    inverse = 1.0 / theta ** (torch.arange(0, rotary, 2).float() / rotary)
    for j in range(rotary // 2):
        axis = 1 if (j % 3 == 1 and j < 3 * section[1]) else 2 if (j % 3 == 2 and j < 3 * section[2]) else 0
        source = (t, h, w)[axis]
        assert_close(cos[0, :, j], (source[0].float() * inverse[j]).cos())
        assert_close(cos[0, :, j + rotary // 2], cos[0, :, j])  # cos = cat(f, f)


def test_partial_rope_rotates_only_the_leading_dims():
    torch.manual_seed(5)
    x = torch.randn(2, 4, 3, 32)
    cos, sin = rope_cos_sin(torch.arange(4).unsqueeze(0).expand(2, -1), 16, 1e4, dtype=torch.float32)
    y = apply_partial_rope(x, cos[:, :, None], sin[:, :, None])
    assert torch.equal(y[..., 16:], x[..., 16:])
    assert_close(y[..., :16].norm(dim=-1), x[..., :16].norm(dim=-1))  # rotation preserves the norm
    half = 8  # pairs (i, i + rotary/2): a position-1 rotation of dim 0 mixes dim 0 and dim 8
    c, s = cos[0, 1, 0], sin[0, 1, 0]
    assert_close(y[0, 1, 0, 0], x[0, 1, 0, 0] * c - x[0, 1, 0, half] * s)
    assert_close(y[0, 1, 0, half], x[0, 1, 0, half] * c + x[0, 1, 0, 0] * s)


def _python_ngram_ids(tokens, eos, spec):
    """One-sequence loop reference: token t-s counts only inside t's EOS-delimited segment, else EOS."""

    segment, count = [], 0
    for token in tokens:
        segment.append(count)
        count += token == eos  # a segment ends AFTER its EOS token
    mult, sizes, offsets = (spec.layer_multipliers.tolist(), spec.head_vocab_sizes.tolist(), spec.head_offsets.tolist())
    heads = spec.heads_per_ngram
    rows = []
    for t in range(len(tokens)):
        shift = [tokens[t - s] if t - s >= 0 and segment[t - s] == segment[t] else eos for s in range(spec.ngram_size)]
        row = []
        for n in range(2, spec.ngram_size + 1):
            mixed = shift[0] * mult[0]
            for p in range(1, n):
                mixed ^= shift[p] * mult[p]
            row += [mixed % sizes[h] + offsets[h] for h in range((n - 2) * heads, (n - 1) * heads)]
        rows.append(row)
    return rows


def test_ngram_ids_match_a_python_loop_and_stream_exactly():
    spec = build_ngram_hash_spec(512, 3, 4, 997, 0, 1234, 8)
    eos = 2
    torch.manual_seed(6)
    ids = torch.randint(0, 512, (3, 40))
    ids[:, [5, 6, 20, 33]] = eos  # consecutive EOS and EOS mid-stream
    got, context = ngram_token_ids(ids, None, eos, spec)
    assert got.shape == (3, 40, 8) and context.shape == (3, 2) and torch.equal(context, ids[:, -2:])
    for b in range(3):
        # a fresh sequence starts with EOS as its 2 previous tokens
        assert got[b].tolist() == _python_ngram_ids([eos, eos] + ids[b].tolist(), eos, spec)[2:]
    parts, context = [], None
    for lo, hi in ((0, 1), (1, 9), (9, 40)):
        part, context = ngram_token_ids(ids[:, lo:hi], context, eos, spec)
        parts.append(part)
    assert torch.equal(torch.cat(parts, 1), got)
    assert (got >= spec.head_offsets).all() and (got < spec.padded_vocab_size).all()


def test_hash_spec_structure_and_layer_index_sensitivity():
    spec = build_ngram_hash_spec(248320, 3, 8, 10_000_000, 0, 1234, 512)
    # values recorded from the checkpoint tensors (qwen4_model_spec.md s2) and the base-1e7 prime sequence
    assert spec.layer_multipliers.tolist() == [23703573157769, 20109073645365, 8052911324071]
    assert spec.head_vocab_sizes.tolist()[:3] == [10000019, 10000079, 10000103]
    assert spec.head_vocab_sizes.tolist()[-1] == 10000339 and spec.head_offsets.tolist()[-1] == 150002747
    assert spec.padded_vocab_size == 160003584 and spec.padded_vocab_size % 512 == 0
    assert all(m % 2 == 1 and m < (2**63 - 1) // 248320 for m in spec.layer_multipliers.tolist())
    other = build_ngram_hash_spec(248320, 3, 8, 10_000_000, 1, 1234, 512)
    assert not torch.equal(other.layer_multipliers, spec.layer_multipliers)
    assert other.head_vocab_sizes[0] > spec.head_vocab_sizes[-1]  # layer index 1 continues the prime sequence


def test_mtp_input_fusion_stream_vs_global_norm(expect_error):
    torch.manual_seed(7)
    streams, hidden = 4, 16
    emb, hid = torch.randn(2, 3, hidden), torch.randn(2, 3, streams * hidden)
    wn_e, wn_h = torch.randn(hidden) * 0.1, torch.randn(streams * hidden) * 0.1
    fc_e, fc_h = torch.randn(hidden, hidden) * 0.2, torch.randn(hidden, hidden) * 0.2
    args = (emb, hid, wn_e, wn_h, fc_e, fc_h, streams, hidden, EPS)
    stream = mtp_input_fusion(*args, hidden_norm="stream")
    global_ = mtp_input_fusion(*args, hidden_norm="global")
    assert stream.shape == global_.shape == (2, 3, streams * hidden)
    assert not torch.allclose(stream, global_)
    # independent loop of the HF MtpLayerHC form: e = e_proj(enorm(emb)); stream k: h_proj(hnorm_k(h_k)) + e
    e = zero_centered_rms_norm(emb, wn_e, EPS) @ fc_e.T
    for k in range(streams):
        sl = slice(k * hidden, (k + 1) * hidden)
        hk = hid[..., sl] * torch.rsqrt(hid[..., sl].square().mean(-1, keepdim=True) + EPS) * (1 + wn_h[sl])
        assert_close(stream[..., sl], hk @ fc_h.T + e)
    # streams with identical RMS (sign flips): the two granularities coincide, so only unequal-RMS data decides it
    base = torch.randn(2, 3, hidden)
    equal_rms = torch.cat([base, -base, base, -base], -1)
    assert_close(
        mtp_input_fusion(emb, equal_rms, wn_e, wn_h, fc_e, fc_h, streams, hidden, EPS, hidden_norm="stream"),
        mtp_input_fusion(emb, equal_rms, wn_e, wn_h, fc_e, fc_h, streams, hidden, EPS, hidden_norm="global"),
    )
    with expect_error(ValueError, match="hidden_norm"):
        mtp_input_fusion(*args, hidden_norm="both")
    with expect_error(TypeError):
        mtp_input_fusion(*args)  # the granularity is a required choice: no silent default


def _independent_group_scores(q_raw, raw_keys, q_norm, k_norm, cos, sin, ratio, position):
    """Scores of every complete group for the query at ``position`` (single sequence), computed from the formula."""

    complete = (position + 1) // ratio
    q = zero_centered_rms_norm(q_raw, q_norm, EPS)  # [heads, D]
    rot = cos.shape[-1]

    def rope(x, c, s):
        half = rot // 2
        rotated = torch.cat([-x[..., half:rot], x[..., :half]], -1)
        return torch.cat([x[..., :rot] * c + rotated * s, x[..., rot:]], -1)

    q = rope(q, cos[position], sin[position])
    scores = []
    for g in range(complete):
        pooled = zero_centered_rms_norm(
            raw_keys[g * ratio : (g + 1) * ratio].float().mean(0).to(raw_keys.dtype), k_norm, EPS
        )
        key = rope(pooled, cos[g * ratio], sin[g * ratio])
        scores.append(torch.relu(q @ key).sum() / math.sqrt(q.shape[-1]))
    return torch.stack(scores) if scores else torch.zeros(0)


def test_qsa_indexer_selects_the_top_groups_plus_the_incomplete_tail():
    torch.manual_seed(8)
    length, heads, dim, ratio, budget = 29, 3, 16, 4, 8
    q_raw, raw_keys = torch.randn(1, length, heads, dim), torch.randn(1, length, dim)
    q_norm, k_norm = torch.randn(dim) * 0.1, torch.randn(dim) * 0.1
    cos, sin = rope_cos_sin(torch.arange(length)[None], 8, 1e4, dtype=torch.float32)
    causal = (torch.arange(length)[None, :] <= torch.arange(length)[:, None])[None, None]
    mask = qsa_selected_token_mask(
        q_raw,
        raw_keys,
        cos,
        sin,
        causal,
        q_norm_weight=q_norm,
        k_norm_weight=k_norm,
        token_budget=budget,
        compress_ratio=ratio,
        eps=EPS,
    )
    assert mask.shape == causal.shape and not (mask & ~causal).any()
    float_mask = torch.where(causal, 0.0, torch.finfo(torch.float32).min)
    as_float = qsa_selected_token_mask(
        q_raw,
        raw_keys,
        cos,
        sin,
        float_mask,
        q_norm_weight=q_norm,
        k_norm_weight=k_norm,
        token_budget=budget,
        compress_ratio=ratio,
        eps=EPS,
    )
    assert torch.equal(as_float == 0, mask)
    for position in range(length):
        complete = (position + 1) // ratio
        row = set(torch.nonzero(mask[0, 0, position]).flatten().tolist())
        tail = set(range(complete * ratio, position + 1))
        assert tail <= row and len(tail) < ratio
        chosen = sorted(g for g in range(complete) if all(g * ratio + i in row for i in range(ratio)))
        assert row - tail == {g * ratio + i for g in chosen for i in range(ratio)}  # whole groups only
        scores = _independent_group_scores(
            q_raw[0, position], raw_keys[0], q_norm, k_norm, cos[0], sin[0], ratio, position
        )
        assert chosen == sorted(scores.topk(min(budget // ratio, complete)).indices.tolist())
    assert mask[0, 0, length - 1].sum() < causal[0, 0, length - 1].sum()  # selection is active at the end
