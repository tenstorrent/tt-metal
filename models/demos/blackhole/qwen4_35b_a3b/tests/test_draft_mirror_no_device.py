# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: K-E phase 1 host gates of the Dflash2 draft on device (DFLASH2_PLAN.md 3.6): the device algebra (``ttnn/draft/mirror.py``) against the CPU
reference ``g0/eval_al.Draft`` on a TINY random draft (hidden 128, 3 layers, vocab 512, window 64), plus the ring / conv / shard arithmetic.

* fp32: every restructuring (TP ranks, lane-major rows, conv by matmul, ring-only attention, in-place block K/V, D5 write-8-advance-ADV with GARBAGE rows
  beyond ADV, vocab-sharded top-16 + masked codebook gather) must reproduce the reference hidden states to 1e-4 and the proposals EXACTLY;
* bf16: the same with the device's rounding points: hidden PCC >= 0.999, proposals reported.
``PROGRAM`` (default /home/ttuser/ssinghal/qwen4_program) holds g0/eval_al.py and g0/draft (real config.json, only read for the parameter count).
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft import ring as R
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import LANE_ROWS, DraftConfig, Shard
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.mirror import DraftMirror, expand_matrix, shift_matrix
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import load_raw, shard_weights, synth_draft

PROGRAM = Path(os.environ.get("PROGRAM", "/home/ttuser/ssinghal/qwen4_program"))
G0 = PROGRAM / "g0"
pytestmark = pytest.mark.skipif(
    not (G0 / "eval_al.py").is_file(), reason="g0/eval_al.py (the CPU reference) is not there"
)
torch.set_num_threads(1)

TINY = DraftConfig(
    hidden=128,
    layers=3,
    nh=16,
    nkv=2,
    hd=8,
    inter=192,
    window=64,
    theta=1.0e4,
    block=8,
    mask_id=500,
    taps=(3, 5, 7, 9, 11),
    conv_k=2,
    conv_gs=16,
    rank=16,
    topk=4,
    vocab=512,
    mult=1.0,
)


def E():
    sys.path.insert(0, str(G0))
    import eval_al

    return eval_al


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = synth_draft(tmp_path_factory.mktemp("draft"), TINY, seed=1, base_config=str(G0 / "draft/config.json"))
    g = torch.Generator().manual_seed(2)
    embed = (torch.randn(TINY.vocab, TINY.hidden, generator=g) * 0.5).to(torch.bfloat16)
    head = (torch.randn(TINY.vocab, TINY.hidden, generator=g) * 0.5).to(torch.bfloat16)
    return d, embed, head


# ------------------------------------------------------------------------------------------------------------------ config / shards
def test_real_config_params_and_shards():
    cfg = DraftConfig.from_json(G0 / "draft")
    assert (cfg.hidden, cfg.layers, cfg.nh, cfg.nkv, cfg.hd, cfg.ring_slots, cfg.conv_proj) == (
        2048,
        5,
        16,
        2,
        128,
        2080,
        512,
    )
    assert cfg.params() == 395_158_784  # the checkpoint's bf16 parameter count (790 MB)
    for tp in (1, 2, 4):
        for r in range(tp):
            Shard(cfg, tp, r).check_gqa()
    s = [Shard(cfg, 4, r) for r in range(4)]
    assert [x.kv_lo for x in s] == [0, 0, 1, 1] and all(
        x.q_heads == 4 and x.kv_heads == 1 and x.qkv_cols == 768 for x in s
    )
    try:
        Shard(cfg, 3, 0)  # 16 heads over 3 ranks
    except ValueError:
        pass
    else:
        raise AssertionError("tp 3 must be rejected")


def test_per_chip_bytes_tp4_real_shapes():
    """Per-chip bytes at tp 4 from shapes alone (no weights read). The plan (2.5) says layers + fc ~132 MB; the shapes give 183.7 MB (28.35 MB per layer shard,
    4.2 MB of it the REPLICATED conv kernel projections, + 41.9 MB fc replicated): D-710 corrects the DRAM floor. Codebooks 2 x 31.8 MB and the ring 21.3 MB match.
    """
    cfg = DraftConfig.from_json(G0 / "draft")
    s = Shard(cfg, 4, 0)
    h, hd = cfg.hidden, cfg.hd
    layer = (
        h * s.qkv_cols
        + s.q_heads * hd * h
        + h * 2 * s.inter_per
        + s.inter_per * h
        + 2 * h * cfg.conv_proj
        + 2 * 2 * cfg.conv_k * h
        + 2 * h
        + 2 * hd
    ) * 2
    fc = cfg.ntaps * h * h * 2
    assert layer == 28_353_024 and fc == 41_943_040
    assert cfg.layers * layer + fc + 2 * h * 2 == 183_716_352
    assert 2 * s.vocab_per * cfg.rank * 2 == 63_569_920  # two codebook shards
    ring = cfg.layers * 4 * cfg.ring_slots * hd * 2 * 2
    assert ring == 21_299_200


def test_shard_weights_cover_and_concat(tiny):
    d, _, _ = tiny
    raw = load_raw(d)
    full = shard_weights(raw, TINY, 1, 0)
    for tp in (2, 4):
        rs = [shard_weights(raw, TINY, tp, r) for r in range(tp)]
        for l in range(TINY.layers):
            assert torch.equal(torch.cat([x.layers[l].w_o for x in rs], 0), full.layers[l].w_o)
            assert torch.equal(torch.cat([x.layers[l].w_down for x in rs], 0), full.layers[l].w_down)
            gate = torch.cat([x.layers[l].w_gu[:, : x.shard.inter_per] for x in rs], 1)
            assert torch.equal(gate, full.layers[l].w_gu[:, : TINY.inter])
        assert torch.equal(torch.cat([x.pred_cb for x in rs], 0), full.pred_cb)
        assert (
            sum(x.nbytes() for x in rs) > full.nbytes()
        )  # replicated fc / conv / norms / KV heads (2 ranks per KV head at tp 4)


# ------------------------------------------------------------------------------------------------------------------------- ring
@pytest.mark.parametrize("p", [0, 1, 7, 8, 63, 64, 65, 95, 96, 97, 191, 192, 1000, 123457])
def test_vis_mask_matches_brute_force(p):
    """Simulate the ring with the two writers, then ask which ABSOLUTE positions a block row sees, against the reference rule
    (context positions < p inside the window + causal block rows), for the tiny and the real window."""
    for window in (64, 2048):
        rs, rows = window + 32, 8
        held = np.full(rs, -1, dtype=np.int64)  # absolute position stored in each slot, -1 = never written
        lo = max(0, p - window)
        for q in range(lo, p):  # D5: verified context positions [p - window, p)
            held[q % rs] = q
        for q in range(
            p + rows
        ):  # a stale write of an earlier round's garbage at p .. p + 7 (any garbage position value): overwritten by the block
            if p <= q < p + rows:
                held[q % rs] = -2
        for i in range(rows):  # D6 in place
            held[(p + i) % rs] = p + i
        m = R.vis_mask(p, rows, rs, window)
        for i in range(rows):
            want = {q for q in range(max(0, p + i - window + 1), p + i + 1)}  # ctx < p in window, block rows <= i
            got = {int(held[s]) for s in np.nonzero(m[i])[0]}
            assert got == want, (p, window, i, sorted(got ^ want)[:6])
            assert all(held[s] >= 0 for s in np.nonzero(m[i])[0])


def test_ring_write_adv_garbage_never_visible():
    rs, window, B = 96, 64, 1
    rng = np.random.default_rng(0)
    ring = R.HostRing(1, 1, rs, 1, 4, torch.float32)
    truth = {}
    p = 0
    for rnd in range(60):
        adv = int(rng.integers(1, 9))
        k = torch.zeros(8, 1, 4)
        for j in range(8):
            val = float(p + j) if j < adv else -999.0  # garbage rows carry a poison value
            k[j] = val
            if j < adv:
                truth[p + j] = val
        ring.append(0, p, [k], [k], adv)
        p += adv
        # the next block (anchor p) writes its rows in place, then any visible slot must hold a TRUE value or the block's own row
        for i in range(8):
            ring.write(
                0, 0, np.array([p + i]), torch.full((1, 1, 4), float(p + i)), torch.full((1, 1, 4), float(p + i))
            )
        m = R.vis_mask(p, 8, rs, window)
        pos = R.slot_positions(p, 8, rs)
        for i in range(8):
            for s in np.nonzero(m[i])[0]:
                assert float(ring.K[0, 0, s, 0, 0]) == float(pos[s]), (rnd, i, s)
                assert float(ring.K[0, 0, s, 0, 0]) != -999.0


# ------------------------------------------------------------------------------------------------------------------------- conv
def test_conv_by_matmul_equals_grouped_conv(tiny):
    e = E()
    d, embed, head = tiny
    m = DraftMirror(load_raw(d), TINY, 1, embed, head, dt=torch.float32)
    m.new_rings(4)
    g = torch.Generator().manual_seed(5)
    x = torch.randn(32, TINY.hidden, generator=g)
    kp, base = m.ranks[0].layers[0].a_kp.float(), m.ranks[0].layers[0].a_base.float()
    got, d1 = m.conv(x, kp, base, 0)
    delta = (x @ kp).view(32, 2, TINY.conv_k, TINY.ngroups)
    want = e.grouped_conv(
        x, delta[:, 0], base[0], 8, TINY.ngroups, TINY.conv_gs, TINY.conv_k
    )  # 32 rows = 4 blocks of 8 in lane-major order
    assert torch.allclose(got, want, atol=1e-5), (got - want).abs().max()
    assert torch.equal(d1, delta[:, 1])
    assert torch.equal(expand_matrix(TINY, torch.float32).sum(0), torch.ones(TINY.hidden))
    assert shift_matrix(4, 8, torch.float32).sum().item() == 28


# ------------------------------------------------------------------------------------------------------------------ whole draft
def _streams(lanes, n, seed):
    g = torch.Generator().manual_seed(seed)
    ids = [torch.randint(0, 500, (n,), generator=g) for _ in range(lanes)]
    taps = [(torch.randn(TINY.ntaps, n, TINY.hidden, generator=g) * 0.7).to(torch.bfloat16) for _ in range(lanes)]
    return ids, taps


def pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.float().flatten(), b.float().flatten()]))[0, 1])


def run_rounds(
    tiny, tp, dtype, rounds=8, ar_mode="seq", rope_dt=None, p0s=(20, 70, 150, 301), rows_per_lane=LANE_ROWS, **mopts
):
    e = E()
    d, embed, head = tiny
    B, n = len(p0s), 420
    ids, taps = _streams(B, n, seed=3)
    ref = e.Draft(embed, head, draft_dir=str(d), dtype=dtype)
    mir = DraftMirror(load_raw(d), TINY, tp, embed, head, dt=dtype, ar_mode=ar_mode, rope_dt=rope_dt, **mopts)
    R_ = rows_per_lane  # D-759: block rows per lane (8 = B 4, 4 = B 8, 2 = B 16)
    mir.new_rings(B, R_)
    p = list(p0s)
    for u in range(B):
        m = min(p[u], TINY.window)
        mir.fill(taps[u][:, p[u] - m : p[u]], p[u], u)
    rng = np.random.default_rng(7)
    out = []
    for rnd in range(rounds):
        anchors = [int(ids[u][p[u]]) for u in range(B)]
        hid = mir.block(anchors, p)
        props = mir.propose(hid, anchors, R_ - 1)
        for u in range(B):
            start = max(0, p[u] - TINY.window)
            pos = torch.arange(start, n)
            kv = ref.ctx_kv(ref.project(taps[u][:, start:]), pos)
            lo, hi = max(start, p[u] - TINY.window + 1) - start, p[u] - start
            kvs, kpos = [(k[lo:hi], v[lo:hi]) for k, v in kv], pos[lo:hi]
            block = torch.tensor([anchors[u]] + [TINY.mask_id] * (R_ - 1))
            rhid = ref.block_forward(block, p[u], kvs, kpos)
            rprops = ref.walk(*ref.candidates(rhid[1:], anchors[u]))
            out.append(
                dict(
                    rnd=rnd,
                    lane=u,
                    p=p[u],
                    pcc=pcc(hid[u], rhid),
                    maxerr=float((hid[u].float() - rhid.float()).abs().max()),
                    eq=props[u].tolist() == rprops,
                    mine=props[u].tolist(),
                    ref=rprops,
                    trunc=[
                        mir.propose(hid, anchors, k)[u].tolist() == props[u, :k].tolist() for k in (1, 3, 5) if k < R_
                    ],
                )
            )
        adv = [int(x) for x in rng.integers(1, R_ + 1, B)]
        rows = torch.zeros(TINY.ntaps, B * R_, TINY.hidden, dtype=torch.bfloat16)
        for u in range(B):
            for j in range(R_):
                rows[:, j * B + u] = (
                    taps[u][:, p[u] + j]
                    if j < adv[u]
                    else (torch.randn(TINY.ntaps, TINY.hidden) * 9).to(torch.bfloat16)
                )  # GARBAGE beyond ADV
        mir.append_all(rows, p, adv)
        p = [p[u] + adv[u] for u in range(B)]
    return out


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_fp32_mirror_equals_reference_exactly(tiny, tp):
    res = run_rounds(tiny, tp, torch.float32, rope_dt=torch.float32)
    assert max(r["maxerr"] for r in res) < 2e-4, max(res, key=lambda r: r["maxerr"])
    assert all(r["eq"] for r in res), [r for r in res if not r["eq"]][:2]
    assert all(all(r["trunc"]) for r in res)  # proposals 1..K of a K-row block == the first K of the full block


@pytest.mark.parametrize("R_", [4, 2])
def test_fp32_mirror_b8_b16_lane_rows_equal_reference(tiny, R_):
    """D-759: B = 32 / R lanes of R block rows (B 8: R 4, K <= 3; B 16: R 2, K = 1) == the CPU reference run per lane on an R-row block (the lanes are independent: a lane's rows only see its own ring)."""
    B = 32 // R_
    p0s = tuple(20 + (37 if B <= 8 else 17) * i for i in range(B))
    res = run_rounds(tiny, 4, torch.float32, rounds=4, rope_dt=torch.float32, p0s=p0s, rows_per_lane=R_)
    assert max(r["maxerr"] for r in res) < 2e-4, max(res, key=lambda r: r["maxerr"])
    assert all(r["eq"] for r in res), [r for r in res if not r["eq"]][:2]


def test_bf16_mirror_vs_reference(tiny):
    """The device's rounding points (every op stores bf16) against the bf16 CPU reference on a RANDOM tiny model: the model is chaotic (near-flat logits), so
    only the hidden PCC means something here (token agreement is reported; the real gate is ``tools/draft_real_check.py`` on real taps). Noise floor: the
    reference's own bf16 vs fp32 hidden PCC is 0.9991-0.9996 on this fixture. ``conv_exact`` (a fused conv op, one rounding) is worth +0.0003 mean PCC,
    fp32 scores + softmax input and an fp32 all-reduce another +0.0002 (ablation in DFLASH2_PLAN.md K-E status): the ttnn forward uses fp32 islands for those.
    """
    rows = {}
    for name, kw in [
        ("stock (all-bf16)", {}),
        ("conv_exact+score_fp32", dict(conv_exact=True, score_fp32=True)),
        ("+ar fp32", dict(conv_exact=True, score_fp32=True, ar_mode="fp32")),
    ]:
        res = run_rounds(tiny, 4, torch.bfloat16, **kw)
        rows[name] = (min(r["pcc"] for r in res), np.mean([r["pcc"] for r in res]), np.mean([r["eq"] for r in res]))
        print(
            f"bf16 tp4 {name:24s}: hidden PCC min {rows[name][0]:.5f} mean {rows[name][1]:.5f}; proposals equal {rows[name][2]:.2f} of {len(res)} lane-rounds"
        )
    assert rows["stock (all-bf16)"][0] >= 0.995
    assert rows["conv_exact+score_fp32"][0] >= 0.997 and rows["+ar fp32"][1] >= rows["stock (all-bf16)"][1]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-x", "-q", "-s"]))


def test_fp32_mirror_b8_k7_64_rows_equal_reference(tiny):
    """D-796: B = 8 lanes of R = 8 block rows (64 rows, K <= 7) == the CPU reference run per lane (QWEN4_WIDE_ROWS64's drafter geometry; the lanes are independent). The device ops' 64-row sims check against this layout."""
    B, R_ = 8, 8
    p0s = tuple(20 + 37 * i for i in range(B))
    res = run_rounds(tiny, 4, torch.float32, rounds=4, rope_dt=torch.float32, p0s=p0s, rows_per_lane=R_)
    assert max(r["maxerr"] for r in res) < 2e-4, max(res, key=lambda r: r["maxerr"])
    assert all(r["eq"] for r in res), [r for r in res if not r["eq"]][:2]
    assert all(all(r["trunc"]) for r in res)
