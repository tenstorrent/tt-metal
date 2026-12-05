# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-qsa WP3 (MTP k=1, lane = (user, row)): host-side per-lane tables of ``StepInputs`` (no device). Run with ``--noconftest`` and TT_VISIBLE_DEVICES unset."""
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock as qs

SENT, CTX = qs.SENT, 8320


def _inputs(users, live, rpu, row0=0):
    s = qs.QsaShape(2048, 8, 1, 256, 64, 4, 128, 4, 2048, users, CTX)
    g = torch.Generator().manual_seed(0)
    cos, sin = torch.randn(CTX, 64, generator=g), torch.randn(CTX, 64, generator=g)
    return s, qs.StepInputs(s, row0, cos, sin, live, rpu), cos


def _rows(h, name):
    return h[name][0].reshape(32, -1)


def test_plain_host_lanes_matches_host_on_live_rows():
    s, si, cos = _inputs(16, 5, 1)
    a, b = si.host(1001), si.host_lanes([1001] * 5)
    for name in ("keep_bits", "fill", "cos", "sin", "cosb32", "neg_mask"):
        x, y = _rows(a, name).float(), _rows(b, name).float()
        assert torch.equal(x[:5], y[:5]), name  # live rows; dead rows differ only in garbage that is never read
    for name in ("mt_row", "it_pos", "ring_slot"):
        x, y = a[name][0].reshape(-1).float(), b[name][0].reshape(-1).float()
        assert torch.equal(x[:5], y[:5]), name
    assert torch.equal(_rows(a, "fill")[5:], _rows(b, "fill")[5:]) and torch.equal(
        _rows(a, "keep_bits")[5:], _rows(b, "keep_bits")[5:]
    )


def test_mtp_two_rows_causal_and_regions():
    s, si, _ = _inputs(8, 8, 2)
    for n in (
        4096,
        4097,
        4098,
        4099,
        5,
    ):  # every phase n % 4, incl. the block-edge cases (n % 4 = 2, 3) and a short history
        h = si.host(n)
        keep, fill = _rows(h, "keep_bits").to(torch.int64), _rows(h, "fill").to(torch.int64)
        P = h["it_pos"][0].reshape(32).to(torch.int64)
        mt = h["mt_row"][0].reshape(32).to(torch.int64)
        for u in range(8):
            for r in range(2):
                lane, p = 2 * u + r, n + r
                assert P[lane] == p and mt[lane] == u * CTX + p  # own KV row in the user's shared region
                length, cb = p + 1, (p + 1) // 4
                tail = fill[lane][4 * min(cb, 512) : 4 * min(cb, 512) + (length - 4 * cb)]
                assert (tail == torch.arange(4 * cb, length) + u * CTX).all()  # tail tokens up to ITS position only
                assert (tail.max() - u * CTX if tail.numel() else -1) <= p
                assert (keep[lane][: 4 * min(cb, 512)] == SENT).all() and (keep[lane][4 * min(cb, 512) :] == 0).all()
        # row 0 never selects n + 1: its tail is strictly below n + 1 and its complete blocks end at 4 * cb <= n + 1
        cb0, cb1 = (n + 1) // 4, (n + 2) // 4
        assert 4 * cb0 <= n + 1 and cb1 - cb0 == (1 if (n + 2) % 4 == 0 else 0)
        neg = h["neg_mask"][0].reshape(32, -1).float()
        assert (neg[0, :cb0] == 0).all() and (neg[0, cb0:] < 0).all()  # row 0's column mask ends at ITS block count
        assert (neg[1, :cb1] == 0).all() and (neg[1, cb1:] < 0).all()
        assert (_rows(h, "row_mask").float().reshape(32)[:16] == 1).all()


def test_mtp_dead_lanes_and_partial_live():
    s, si, cos = _inputs(8, 3, 2)  # 3 live users = 6 live lanes, pool lanes 6..15 and rows 16..31 dead
    h = si.host_lanes([10, 11, 20, 21, 30, 31])
    keep, fill = _rows(h, "keep_bits").to(torch.int64), _rows(h, "fill").to(torch.int64)
    assert all(keep[r].any() and fill[r, 0] != CTX - 1 or r == 0 for r in range(6))
    assert all(fill[r, 0] == CTX - 1 and (keep[r] == 0).all() for r in range(6, 32))
    assert h["row_mask"][0].reshape(32).tolist() == [1.0] * 6 + [0.0] * 26
    assert torch.equal(
        h["cos"][0].reshape(32, 64)[1].bfloat16().float(), cos[11].bfloat16().float()
    )  # per-lane RoPE row
    assert torch.equal(
        h["cosb32"][0].reshape(32, 64)[1].bfloat16().float(), cos[8].bfloat16().float()
    )  # block-start row of position 11
    assert h["it_pos"][0].reshape(32)[:8].tolist() == [10, 11, 20, 21, 30, 31, 0, 0]


def test_mtp_block_offsets_share_the_users_region_and_validation():
    s, si, _ = _inputs(8, 8, 2, row0=0)
    offs = qs.block_offsets_host(s, 0, 2)
    for u in range(8):
        assert torch.equal(offs[2 * u], offs[2 * u + 1]) and offs[2 * u, 0] == u * CTX
    assert (offs[16:] == 0).all()
    bad = (
        lambda: si.host_lanes([5] * 15),  # one position per live lane
        lambda: si.host_lanes([CTX - 1] * 16),  # the dead-lane zero row ctx - 1 must stay unwritten
        lambda: qs.StepInputs(s, 0, *(torch.zeros(CTX, 64),) * 2, rows_per_user=3),
    )
    for f in bad:
        try:
            f()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")
    assert torch.equal(si.host(100)["it_pos"][0].float(), si.host_lanes([100, 101] * 8)["it_pos"][0].float())
