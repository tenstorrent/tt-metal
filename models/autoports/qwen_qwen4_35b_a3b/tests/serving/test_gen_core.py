# SPDX-License-Identifier: Apache-2.0
"""Host-only checks of tt/gen_core.py (generator mapping, page-copy tables, device-sampler replica).
Run: PYTHONPATH=<tt-metal> python -m pytest -q models/autoports/qwen_qwen4_35b_a3b/tests/serving/test_gen_core.py"""

import torch

from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC


def test_device_bt():
    pt = torch.tensor([[3, 5, 0], [7, 0, 0]], dtype=torch.int32)
    bt = GC.device_bt(pt, max_blocks=32, rows=4)
    assert bt.shape == (4, 32)
    assert bt[0, :16].tolist() == list(range(24, 32)) + list(range(40, 48))
    assert bt[0, 16:].abs().sum() == 0 and bt[1, :8].tolist() == list(range(56, 64)) and bt[1, 8:].sum() == 0
    # token t of row 0 -> device block bt[t // 128] covers vLLM block pt[t // 1024]
    for t in (0, 1023, 1024, 2047):
        assert int(bt[0, t // GC.BLOCK_TOK]) // GC.DEV_PER_VB == int(pt[0, t // GC.VB])


def test_state_entries_fit_block_region():
    for slot, block in ((0, 1), (31, 977)):
        s, r = GC.state_copy_entries(slot, block, to_block=True)
        lo, hi = block * GC.PAGES_PER_VB, (block + 1) * GC.PAGES_PER_VB
        assert s.shape == (128, 4) and r.shape == (72, 4)
        assert ((s[:, 2] >= lo) & (s[:, 2] < hi)).all() and ((r[:, 2] >= lo) & (r[:, 2] < hi)).all()
        assert (r[:, 3] + GC.REC_UNIT <= GC.KV_PAGE).all() and (r[:, 1] + GC.REC_UNIT <= GC.REC_PAGE).all()
        # byte ranges in the region do not overlap: S pages then records
        P = GC.KV_PAGE
        byte = torch.cat([s[:, 2] * P, r[:, 2] * P + r[:, 3]]) - lo * P
        size = torch.cat([torch.full((128,), 4096), torch.full((72,), GC.REC_UNIT)])
        order = torch.argsort(byte)
        assert ((byte[order][1:] - byte[order][:-1]) >= size[order][:-1]).all()
        assert int((byte + size).max()) <= GC.PAGES_PER_VB * P
        b, _ = GC.state_copy_entries(slot, block, to_block=False)
        assert torch.equal(b[:, [2, 3, 0, 1]], s)
        assert set(s[:, 0].tolist()) == set(range(slot * 128, slot * 128 + 128))


def test_xfer_table_resolves_like_state_entries():
    """the relative one-launch table (page_copy.cpp) resolves, with the call's bases, to the per-layer entries"""
    lay = [(1000, 2000, 3000), (4000, 5000, 6000)]
    for to_block in (True, False, None):
        t = GC.xfer_table(lay, to_block)
        assert t.shape == (2 * (128 + 72), 8)
        base = torch.tensor(GC.bases(slot_a=3, block=7, slot_b=9))
        sp = (t[:, 2] & 0x0FFFFFFF) + base[t[:, 2] >> 28]
        dp = (t[:, 6] & 0x0FFFFFFF) + base[t[:, 6] >> 28]
        unit, doff = t[:, 7] >> 16, t[:, 7] & 0xFFFF
        assert ((unit == 4096) | (unit == GC.REC_UNIT)).all()
        assert (t[:, 3] + unit <= t[:, 1]).all() and (doff + unit <= t[:, 5]).all()  # no unit straddles a page
        if to_block is None:
            s, r = GC.slot_copy_entries([(3, 9)])
        else:
            s, r = GC.state_copy_entries(3, 7, to_block)
        ref = torch.cat([s, r])
        got = torch.stack([sp, t[:, 3], dp, doff], 1)
        assert torch.equal(got[:200], ref) and torch.equal(got[200:], ref)
        assert (t[:128, 0] == (1000 if to_block is not False else 3000)).all()
        assert (t[128:200, 0] == (2000 if to_block is not False else 3000)).all()
        assert (t[200:328, 4] == (6000 if to_block else 4000)).all()


def test_slot_copy_entries_units():
    s, r = GC.slot_copy_entries([(2, 5)])
    assert s.shape == (128, 4) and r.shape == (72, 4)
    assert (r[:, 1] + GC.REC_UNIT <= GC.REC_PAGE).all()


def test_remap_cycles():
    assert GC.remap_cycles([0, 1, 2]) == []
    assert GC.remap_cycles([1, 0, 2]) == [[0, 1]]
    c = GC.remap_cycles([2, 0, 1, 3])
    assert c == [[0, 2, 1]]
    # applying the cycle as the generator does (temp <- c0; c_k <- c_{k+1}; last <- temp) == new[i] = old[remap[i]]
    old = ["a", "b", "c", "d"]
    remap = [2, 0, 1, 3]
    new = list(old)
    for cyc in GC.remap_cycles(remap):
        tmp = new[cyc[0]]
        for k in range(len(cyc) - 1):
            new[cyc[k]] = new[cyc[k + 1]]
        new[cyc[-1]] = tmp
    assert new == [old[j] for j in remap]


def test_rng24_known():
    # determinism + 24-bit range + seed / position dependence
    a = GC.rng24(12345, 7)
    assert a == GC.rng24(12345, 7) and 0 <= a < (1 << 24)
    assert a != GC.rng24(12345, 8) and a != GC.rng24(12346, 7) and GC.rng24(1 << 40, 7) != GC.rng24(0, 7)


def test_sampler_greedy_and_ties():
    lg = torch.randn(GC.VOCAB)
    lg[123], lg[77] = 50.0, 50.0
    assert GC.sample_device_rule(lg, 0.0, 20, 0.95, 1, 5) == 77  # ties -> lower id
    assert GC.sample_device_rule(lg, -1.0, 20, 0.95, 1, 5) == 77


def test_sampler_distribution():
    g = torch.Generator().manual_seed(0)
    lg = torch.randn(4096, generator=g) * 3
    p = _probs(lg, 1.0, 20, 0.95)
    n = 3000
    cnt = torch.zeros(4096)
    for s in range(n):
        cnt[GC.sample_device_rule(lg, 1.0, 20, 0.95, (1 << 40) + 977 * s, 100)] += 1
    support = p > 0
    assert cnt[~support].sum() == 0
    chi2 = float((((cnt - n * p) ** 2) / (n * p).clamp_min(1e-9))[support].sum())
    assert chi2 < 3 * int(support.sum()) + 30, chi2


def _probs(lg, temp, top_k, top_p):
    v, i = torch.topk(lg.double(), top_k)
    p = torch.softmax(v / temp, -1)
    keep = (torch.cumsum(p, -1) - p) < top_p
    keep[0] = True
    p = torch.where(keep, p, torch.zeros_like(p))
    out = torch.zeros(lg.numel(), dtype=torch.float64)
    out[i] = p / p.sum()
    return out


def test_sampling_book():
    b = GC.SamplingBook(4)
    b.admit(0, 1.0, 20, 0.95, None)
    s0 = b.seed[0]
    b.update(0, 1.0, 20, 0.95, None)
    assert b.seed[0] == s0  # unseeded request keeps its admitted seed across reloads
    b.admit(1, 1.0, 20, 0.95, -5)
    assert b.seed[1] == (1 << 64) - 5
    b.permute([1, 0, 2, 3])
    assert b.seed[0] == (1 << 64) - 5 and b.seed[1] == s0


def test_dram_plan():
    p = GC.dram_plan(slots=32)
    assert p["pool_tokens"] % GC.VB == 0 and p["pool_tokens"] > 0
    own = GC.dram_plan(slots=32, prefill_weights_gb=9.0)["pool_tokens"]  # prefill with its own expert copy
    assert GC.dram_plan(slots=32, prefill_weights_gb=0.5)["pool_tokens"] > own
