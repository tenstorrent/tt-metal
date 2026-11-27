# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only checks of tests/spec_kernel_reference.py (S3 GDN prefix-state scan, S4 multi-query verify attention)
against the per-token chain. No device.

- GDN: every prefix state of one k + 1 token call equals the state after a chain of one-token HF recurrent calls,
  bitwise; the next pass from the state at `accepted` equals a chain that never saw the rejected tokens, bitwise;
  the conv windows after each token equal causal_conv1d_update's state chain;
- attention: k + 1 queries in one pass equal k + 1 single-token passes; after a rejection, the next pass overwrites
  the stale rows and equals a chain that never wrote them;
- QSA block sum: the prefix sums and closed blocks of one k + 1 token pass equal the one-token decode chain bitwise,
  over block boundaries; after a rejection the next pass from the sum at `accepted` closes the same blocks a chain
  without the rejected tokens closes; a query sees a block closed in its pass only from the closing token on.
"""

import pytest
import torch
from transformers.models.qwen4_exp.modeling_qwen4_exp import causal_conv1d_update, torch_recurrent_gated_delta_rule

from models.demos.qwen38_flash_next.tests.spec_kernel_reference import (
    conv_prefix_windows,
    gdn_prefix_scan,
    qsa_block_scan,
    qsa_visible_blocks,
    select_prefix,
    verify_attention,
)

B, H, DK, DV = 3, 4, 16, 8  # users, value heads, key / value head dims (small; the recurrence is per head)


def _gdn_inputs(T, seed=0):
    g = torch.Generator().manual_seed(seed)
    q, k = torch.randn(B, T, H, DK, generator=g), torch.randn(B, T, H, DK, generator=g)
    v = torch.randn(B, T, H, DV, generator=g)
    decay = -torch.rand(B, T, H, generator=g)  # log decay < 0
    beta = torch.rand(B, T, H, generator=g)
    state = torch.randn(B, H, DK, DV, generator=g)
    return q, k, v, decay, beta, state


def _chain(q, k, v, decay, beta, state, tokens):
    """One-token HF recurrent calls over the given token indices -> (outputs [B, n, H, DV], state after each)."""
    outs, states = [], []
    for t in tokens:
        sl = slice(t, t + 1)
        o, state = torch_recurrent_gated_delta_rule(
            q[:, sl], k[:, sl], v[:, sl], decay[:, sl], beta[:, sl], state, True, use_qk_l2norm_in_kernel=True
        )
        outs.append(o)
        states.append(state)
    return torch.cat(outs, dim=1), states


@pytest.mark.parametrize("k", [0, 1, 3])
def test_gdn_prefix_states_equal_the_one_token_chain_bitwise(k):
    q, kk, v, decay, beta, state = _gdn_inputs(k + 1)
    out, prefixes = gdn_prefix_scan(q, kk, v, decay, beta, state)
    chain_out, chain_states = _chain(q, kk, v, decay, beta, state, range(k + 1))
    assert torch.equal(out, chain_out)
    for t in range(k + 1):
        assert torch.equal(prefixes[:, t], chain_states[t]), f"prefix state after token {t}"


def test_gdn_next_pass_from_the_accepted_state_equals_a_chain_without_the_rejected_tokens():
    k = 3
    q, kk, v, decay, beta, state = _gdn_inputs(2 * (k + 1), seed=1)
    first = slice(0, k + 1)
    _, prefixes = gdn_prefix_scan(q[:, first], kk[:, first], v[:, first], decay[:, first], beta[:, first], state)
    accepted = torch.tensor([0, 2, 3])  # per user: kept = accepted + 1 inputs
    start = select_prefix(prefixes, accepted)
    second = slice(k + 1, 2 * (k + 1))  # the next pass's k + 1 tokens (the rejected ones never return)
    out, _ = gdn_prefix_scan(q[:, second], kk[:, second], v[:, second], decay[:, second], beta[:, second], start)
    for b in range(B):
        kept = list(range(int(accepted[b]) + 1)) + list(range(k + 1, 2 * (k + 1)))
        one = slice(b, b + 1)
        chain_out, _ = _chain(q[one], kk[one], v[one], decay[one], beta[one], state[one], kept)
        assert torch.equal(out[one], chain_out[:, -(k + 1) :]), f"user {b}"


def test_conv_windows_equal_the_conv_update_chain():
    C, W, T = 6, 3, 4  # channels, window (kernel - 1), tokens
    g = torch.Generator().manual_seed(2)
    window, x = torch.randn(B, C, W, generator=g), torch.randn(B, C, T, generator=g)
    weight = torch.randn(C, W + 1, generator=g)
    windows = conv_prefix_windows(window, x)
    state = window.clone()
    for t in range(T):
        causal_conv1d_update(x[..., t : t + 1], state, weight)
        assert torch.equal(windows[:, t], state), f"window after token {t}"


def _attention_inputs(T, L=24, Hq=4, Hkv=2, D=8, seed=3):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, Hq, T, D, generator=g)
    k_new, v_new = torch.randn(B, Hkv, T, D, generator=g), torch.randn(B, Hkv, T, D, generator=g)
    cache = torch.randn(2, B, Hkv, L, D, generator=g)
    return q, k_new, v_new, cache[0].clone(), cache[1].clone()


@pytest.mark.parametrize("with_selection", [False, True])
def test_multi_query_verify_equals_single_token_passes(with_selection):
    k, scaling = 3, 8**-0.5
    q, k_new, v_new, kc, vc = _attention_inputs(k + 1)
    start = torch.tensor([5, 0, 11])
    L = kc.shape[2]
    selection = None
    if with_selection:  # a per-query pick of earlier rows, as the QSA indexer's (always keeping the query's own row)
        selection = torch.rand(B, k + 1, L, generator=torch.Generator().manual_seed(4)) > 0.4
        selection |= torch.arange(L)[None, None] == (start[:, None, None] + torch.arange(k + 1)[None, :, None])
    kc1, vc1 = kc.clone(), vc.clone()
    out = verify_attention(q, k_new, v_new, kc1, vc1, start, scaling, selection)
    kc2, vc2 = kc.clone(), vc.clone()
    for t in range(k + 1):
        sel = None if selection is None else selection[:, t : t + 1]
        one = verify_attention(q[:, :, t : t + 1], k_new[:, :, t : t + 1], v_new[:, :, t : t + 1], kc2, vc2, start + t,
                               scaling, sel)  # fmt: skip
        torch.testing.assert_close(out[:, :, t : t + 1], one, rtol=1e-6, atol=1e-6)
    assert torch.equal(kc1, kc2) and torch.equal(vc1, vc2)


def test_rejected_rows_are_overwritten_by_the_next_pass():
    k, scaling = 3, 8**-0.5
    q, k_new, v_new, kc, vc = _attention_inputs(2 * (k + 1), seed=5)
    start, accepted = torch.tensor([2, 7, 0]), torch.tensor([0, 3, 1])
    first, second = slice(0, k + 1), slice(k + 1, 2 * (k + 1))
    kc1, vc1 = kc.clone(), vc.clone()
    verify_attention(q[:, :, first], k_new[:, :, first], v_new[:, :, first], kc1, vc1, start, scaling)
    nxt = start + accepted + 1
    out = verify_attention(q[:, :, second], k_new[:, :, second], v_new[:, :, second], kc1, vc1, nxt, scaling)
    for b in range(B):  # a chain that only ever wrote the kept rows, then the next pass
        one = slice(b, b + 1)
        kc2, vc2 = kc[one].clone(), vc[one].clone()
        kept = slice(0, int(accepted[b]) + 1)
        verify_attention(q[one][:, :, kept], k_new[one][:, :, kept], v_new[one][:, :, kept], kc2, vc2, start[one],
                         scaling)  # fmt: skip
        want = verify_attention(q[one][:, :, second], k_new[one][:, :, second], v_new[one][:, :, second], kc2, vc2,
                                nxt[one], scaling)  # fmt: skip
        torch.testing.assert_close(out[one], want, rtol=1e-6, atol=1e-6)


RATIO = 4  # the checkpoint's indexer_compress_ratio


def _qsa_chain(acc, keys, start, tokens):
    """One-token decode_static updates of one user over the given token indices (positions start, start + 1, ...)
    -> (sums after each, {block row: pooled})."""
    sums, closed = [], {}
    for i, t in enumerate(tokens):
        s, c = qsa_block_scan(acc, keys[:, t : t + 1], [start + i], RATIO)
        acc = s[:, 0]
        sums.append(acc)
        closed.update({row: v for (_, row), v in c.items()})
    return sums, closed


@pytest.mark.parametrize("k", [0, 1, 3, 4])
def test_qsa_prefix_sums_equal_the_one_token_chain_bitwise(k):
    g = torch.Generator().manual_seed(4)
    D, starts = 8, [5, 7, 8]  # mid-block, a block's last token, a block start: every boundary case at k >= 1
    acc, keys = torch.randn(len(starts), D, generator=g), torch.randn(len(starts), k + 1, D, generator=g)
    sums, closed = qsa_block_scan(acc, keys, starts, RATIO)
    for b, p in enumerate(starts):
        one = slice(b, b + 1)
        chain_sums, chain_closed = _qsa_chain(acc[one], keys[one], p, range(k + 1))
        for t in range(k + 1):
            assert torch.equal(sums[b, t], chain_sums[t][0]), f"user {b} token {t}"
        mine = {row: v for (bb, row), v in closed.items() if bb == b}
        assert mine.keys() == chain_closed.keys(), f"user {b}"
        assert all(torch.equal(mine[row], chain_closed[row]) for row in mine)


def test_qsa_next_pass_from_the_accepted_sum_closes_the_chain_blocks():
    k, D, p = 3, 8, 6  # the first pass closes block 1 at its token 1 (position 7)
    g = torch.Generator().manual_seed(5)
    acc, keys = torch.randn(1, D, generator=g), torch.randn(1, 2 * (k + 1), D, generator=g)
    for accepted in range(k + 1):
        sums, first_closed = qsa_block_scan(acc, keys[:, : k + 1], [p], RATIO)
        nxt = p + accepted + 1
        start = select_prefix(sums, torch.tensor([accepted]))
        _, second_closed = qsa_block_scan(start, keys[:, k + 1 :], [nxt], RATIO)
        kept = list(range(accepted + 1)) + list(range(k + 1, 2 * (k + 1)))
        _, chain_closed = _qsa_chain(acc, keys, p, kept)
        cache = {row: v for (_, row), v in first_closed.items()}
        cache.update({row: v for (_, row), v in second_closed.items()})  # the next pass overwrites stale rows
        for row, v in chain_closed.items():
            assert torch.equal(cache[row], v), f"accepted {accepted}: block {row}"
        stale = {row for (_, row) in first_closed} - set(chain_closed)
        visible_later = qsa_visible_blocks([nxt], k + 1, 8, RATIO)[0].any(dim=0)
        assert not any(visible_later[row] and row not in chain_closed for row in stale)


def test_a_block_closed_in_the_pass_is_visible_from_its_closing_token_on():
    p, T = 6, 4  # positions 6..9: position 7 closes block 1
    visible = qsa_visible_blocks([p], T, 4, RATIO)[0]
    assert visible[:, 0].all()  # block 0 (positions 0..3) closed before the pass
    assert visible[:, 1].tolist() == [False, True, True, True]
    assert not visible[:, 2:].any()
