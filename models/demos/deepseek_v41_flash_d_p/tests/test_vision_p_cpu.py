# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""V0 (pone gate G0, CPU only, no ttnn): P's vision layer, tt/vision_p.py.

* override rows on P's layout: the engine's block-cyclic server order (WindowGeometry.server_rows) through the IdsReorder
  kernel's mapping gives chip row r the natural positions start + r W .. ; the packed index map / keep / table on that
  layout reproduce rel7's rule emb * keep + override bit for bit, for every chunk size P runs and pulled-back starts;
* bias_vl on the fused head: the extended bias + selector, run through a word-for-word twin of
  kernels/vis_bias_vl.hpp, give every router core (SP row, TP position, row tile) where(image lane, bias_vl, bias) for
  its 32 tokens; the stock tensor is untouched by the twin (default path); top-k with that bias == the checkpoint rule;
* Engram: the sentinel through the C++ host job (csrc/engram_host.cpp) == the checkpoint's token_mask semantics (DEAD,
  zero rows), text unchanged; chunked == one shot (the tail carries DEAD).
"""

import os

import numpy as np
import pytest
import torch

from models.demos.deepseek_v41_flash_d_p.tt import vision_p as VP

IMG_DIM = 64  # (a small hidden: the layout math does not depend on it)


def _spans_mask(n, spans):
    m = torch.zeros(n, dtype=torch.bool)
    for o, k in spans:
        m[max(0, o) : max(0, min(n, o + k))] = True
    return m


# ---------------------------------------------------------------------------------------------------- the layout twins
def server_rows(start, chunk, sp):
    """tt/attention.py WindowGeometry.server_rows (copied: that module imports ttnn): [SP, W] natural chunk offsets of
    each SP row's rows in the server's order"""
    w = chunk // sp
    intra, c_start = start % w, (start // w) % sp
    j = torch.arange(w)
    out = []
    for r in range(sp):
        k = (r - c_start) % sp
        out.append(torch.where(j < w - intra, j, chunk - w + j) if k == 0 else k * w - intra + j)
    return torch.stack(out)


def ids_reorder(srv, start, chunk, sp):
    """tt/page_copy.py _IDS_KERNEL's mapping (no clamp): the server-order input [SP, W] -> each chip row's natural-order
    ids [SP, W]"""
    w = chunk // sp
    WU, SU = w // 32, chunk // 32
    iu, cs = (start % w) // 32, (start // w) % sp
    out = torch.empty(sp, w, dtype=srv.dtype)
    for me in range(sp):
        for u in range(WU):
            d = me * WU + u
            if d + iu < WU:
                row, j = cs, d
            elif d + iu >= SU:
                row, j = cs, d + WU - SU
            else:
                e = d + iu
                row, j = (e // WU + cs) % sp, e % WU
            out[me, u * 32 : (u + 1) * 32] = srv[row, j * 32 : (j + 1) * 32]
    return out


CASES = [(sp, chunk) for sp in (4, 8) for chunk in (1024, 2048, 3072, 4096, 5120) if (chunk // sp) % 32 == 0]


@pytest.mark.parametrize("sp,chunk", CASES)
def test_embedding_rows_are_natural_under_the_block_cyclic_server_order(sp, chunk):
    """the rows the override is packed for (chip row r = positions start + r W + j) are the rows the embedding holds,
    whatever the start (aligned or a pulled-back last chunk) and whichever id path (host reshape or IdsReorder)"""
    w = chunk // sp
    for start in (0, chunk, 3 * chunk, chunk + 32 * 7, 5 * chunk + w + 64, 12345 // 32 * 32):
        nat = torch.arange(start, start + chunk)  # (an id = its position)
        srv = nat[server_rows(start, chunk, sp).reshape(-1)].reshape(sp, w)
        dev = ids_reorder(srv, start, chunk, sp)  # (POS_DYNAMIC=on: model.reorder_ids)
        host = nat.reshape(sp, w)  # (POS_DYNAMIC=off: model._host_emb_ids)
        want = torch.arange(start, start + chunk).reshape(sp, w)
        assert torch.equal(dev, want) and torch.equal(host, want), (sp, chunk, start)


@pytest.mark.parametrize("sp,chunk", CASES)
def test_override_matches_rel7_rule(sp, chunk):
    g = torch.Generator().manual_seed(chunk + sp)
    w = chunk // sp
    for spans in (
        [(5, 74)],  # one small image in SP row 0
        [(w - 10, 30)],  # across an SP row boundary
        [(0, chunk)],  # the whole chunk
        [(-40, 100), (chunk - 33, 90)],  # spans entering / leaving the chunk (P chunks split spans inside a piece)
        [(17, 1), (100, 3), (w + 2, 200), (3 * w // 2, 64)],
    ):
        m = _spans_mask(chunk, spans)
        emb = torch.randn(chunk, IMG_DIM, generator=g).to(torch.bfloat16)
        ovr = torch.randn(chunk, IMG_DIM, generator=g).to(torch.bfloat16) * m.unsqueeze(1)
        vc = VP.VisChunk.from_window(0, m, ovr)
        idx, idx2, table, kb = VP.pack_override(vc, sp)
        assert kb in VP.ov_buckets(w) and kb >= int(m.reshape(sp, w).sum(1).max()) + 1
        assert torch.equal(table[:, 0], torch.zeros(sp, IMG_DIM, dtype=torch.bfloat16))  # (row 0: the zero row)
        got = VP.emulate_override(emb, idx, idx2, table)
        want = emb * (~m).reshape(chunk, 1).to(torch.bfloat16) + ovr  # (rel7 prefill_model: emb * keep + override)
        assert torch.equal(got, want), spans
        # only the image rows travel: the index map names each image row once, the text rows keep the embedding
        assert int((idx > 0).sum()) == int(m.sum()) and torch.equal(idx.reshape(-1) == 0, ~m)
        assert torch.equal(idx2.reshape(-1).bool(), m)


def test_override_buckets():
    W = 1280
    assert VP.ov_bucket(0, W) == 128 and VP.ov_bucket(127, W) == 128 and VP.ov_bucket(128, W) == 256
    assert VP.ov_bucket(255, W) == 256 and VP.ov_bucket(256, W) == 512
    assert VP.ov_bucket(511, W) == 512 and VP.ov_bucket(512, W) == W + 32 and VP.ov_bucket(W, W) == W + 32
    assert VP.ov_buckets(256) == [128, 256, 288] and VP.ov_buckets(1280) == [128, 256, 512, 1312]


def test_keep_index_replaces_the_keep_tile():
    """keep = KEEP[idx2]: row 0 ones for text, the zero row for image positions - the same values as the [W, 1] keep
    tile it replaces (5 KB a chip uploaded instead of 80 KB)"""
    sp, chunk = 4, 1024
    m = _spans_mask(chunk, [(10, 50), (300, 20)])
    vc = VP.VisChunk.from_window(0, m, torch.ones(chunk, IMG_DIM, dtype=torch.bfloat16) * m.unsqueeze(1))
    idx, idx2, table, kb = VP.pack_override(vc, sp)
    assert torch.equal(idx2.reshape(-1).bool(), m) and torch.equal((idx > 0).reshape(-1), m)
    keep = VP.keep_table(IMG_DIM)[idx2.long()]
    assert torch.equal(keep[..., 0].reshape(-1), (~m).to(torch.bfloat16)) and torch.equal(keep.amin(-1), keep.amax(-1))


# ---------------------------------------------------------------------------------------------------- bias_vl: fused head
def test_tile_word_layout_roundtrip():
    words = np.arange(1024, dtype=np.int32)
    t = VP.logical_from_words(words)
    assert np.array_equal(VP.words_from_logical(t), words)
    assert t[0, 0] == 0 and t[0, 16] == 256 and t[16, 0] == 512 and t[31, 31] == 1023 and t[1, 2] == 18


def _bias(E, seed):
    g = torch.Generator().manual_seed(seed)
    b = 9.6 + 0.3 * torch.rand(E, generator=g)  # (the checkpoint's range on layer 0)
    bv = b + 0.1 * torch.randn(E, generator=g)  # (bias_vl - bias: std 0.06 - 0.12)
    return b, bv


@pytest.mark.parametrize("sp,chunk,tp", [(4, 5120, 8), (4, 1024, 8), (4, 3072, 8), (8, 5120, 4)])
def test_feeder_twin_gives_every_router_core_its_lane_bias(sp, chunk, tp):
    E = 384
    T = E // 32
    b, bv = _bias(E, chunk)
    W = chunk // sp
    R = W // 32
    rrt = R // tp  # (router row tiles a TP position: head_router_program.cpp, one iteration)
    spans = [(3, 40), (W - 5, 70), (2 * W + 64, 32), (2 * W + 200, 1), (chunk - 50, 50)]
    m = _spans_mask(chunk, spans)
    ext = VP.ext_bias_rows(b, bv, selector_address=0x1234_5600)
    sel = VP.selector_pages(m.numpy(), sp, W)
    kinds = set()
    for r in range(sp):
        for pos in range(tp):  # (TP position = mesh column: the head's x rows are the column blocks in order)
            for k in range(rrt):
                g = pos * rrt + k  # (feeder arg [2 + ROUTER_TP_POSITION])
                lanes = m[r * W + 32 * g : r * W + 32 * g + 32]
                kinds.add(int(lanes.sum()))
                got = VP.emulate_feeder(ext, sel[r], g, T)
                want = VP.lane_bias_reference(b, bv, lanes)
                assert np.array_equal(got.view(np.int32), want.view(np.int32)), (r, pos, k)
    assert 0 in kinds and 32 in kinds and len(kinds) > 2  # (text, image and mixed row tiles all seen)


def test_feeder_twin_leaves_the_stock_bias():
    E, T = 384, 12
    b, _ = _bias(E, 1)
    stock = np.repeat(b.numpy().view(np.int32).reshape(E, 1), 32, axis=1)
    got = VP.emulate_feeder(stock, None, 7, T)
    assert np.array_equal(got.view(np.int32), stock)


def test_ext_control_tile_words():
    E = 384
    b, bv = _bias(E, 2)
    ext = VP.ext_bias_rows(b, bv, selector_address=0xDEADBEE0)
    w = VP.words_from_logical(ext[:32]).view(np.uint32)
    assert w[0] == VP.MARKER0 and w[1] == VP.MARKER1 and w[2] == 0xDEADBEE0 and w[3] == E // 32
    assert np.array_equal(w[VP.VL_WORD : VP.VL_WORD + E], bv.numpy().view(np.uint32))
    # the stock tensor's words 0 / 1 (expert 0's bias, lanes 0 / 1) can never be the marker: a bias is a few units
    assert np.float32(np.uint32(VP.MARKER0).view(np.float32)) > 1e10


def test_selector_words_and_landing():
    sp, W = 4, 1280
    m = np.zeros(sp * W, dtype=bool)
    m[W + 32 * 7 : W + 32 * 8] = True  # row 1, tile 7: image
    m[W + 32 * 39 + 5] = True  # row 1, tile 39 (the last): lane 5
    w = VP.selector_words(m, sp, W).view(np.uint32)
    assert w[1, 14] == VP.KIND_IMAGE and w[1, 15] == 0xFFFFFFFF
    assert w[1, 78] == VP.KIND_MIXED and w[1, 79] == 1 << 5
    assert not w[0].any() and not w[2].any()
    # the 64 B read of row tile g lands words [2g, 2g + 1] at landing + (2g mod 16)
    for g in range(W // 32):
        base = (8 * g & ~63) // 4
        assert base <= 2 * g < base + 16 and (2 * g) % 16 == 2 * g - base


def test_topk_with_lane_bias_equals_checkpoint():
    g = torch.Generator().manual_seed(3)
    E, K = 384, 6
    b, bv = _bias(E, 3)
    scores = torch.rand(32 * 8, E, generator=g)
    mask = torch.rand(32 * 8, generator=g) < 0.4
    ext = VP.ext_bias_rows(b, bv, 0)
    sel = VP.selector_pages(mask.numpy(), 1, 32 * 8)
    for t in range(8):
        lb = torch.from_numpy(VP.emulate_feeder(ext, sel[0], t, E // 32))  # [E, 32]
        s = scores[32 * t : 32 * t + 32]
        got = (s + lb.t()).topk(K, dim=-1).indices
        ref = (s + torch.where(mask[32 * t : 32 * t + 32].unsqueeze(-1), bv, b)).topk(K, dim=-1).indices
        assert torch.equal(got, ref)


def test_vl_rows_layout():
    m = torch.zeros(4 * 256, dtype=torch.bool)
    m[300:310] = True
    v = VP.vl_rows(m, 4, 256)
    assert v.shape == (4, 1, 256, 1) and v[1, 0, 44:54, 0].eq(1).all() and float(v.sum()) == 10


# ---------------------------------------------------------------------------------------------------- Engram (C++ host job)
VOCAB, M, HEADS = 1000, 3, 4


def _hasher(seed=0):
    from models.demos.deepseek_v41_flash_d_p.reference.ngram import EngramHasher

    g = torch.Generator().manual_seed(seed)
    tm = torch.randint(0, 700, (VOCAB,), generator=g)
    mult = torch.randint(1, 1 << 30, (1, M), generator=g) | 1
    primes = torch.tensor([[[1009, 1013, 1019, 1021], [1031, 1033, 1039, 1049]]], dtype=torch.int64)
    flat = primes.view(1, -1)
    offsets = torch.cat([torch.zeros(1, 1, dtype=torch.int64), flat[:, :-1].cumsum(-1)], dim=-1)
    return EngramHasher(
        layer_ids=(1,),
        max_ngram_size=M,
        n_heads=HEADS,
        token_map=tm,
        pad_id=int(tm[2]),
        multipliers=mult,
        primes=primes,
        offsets=offsets,
    )


def _ref_masked(h, ids, mask, tail):
    """the checkpoint's token_mask: compressed ids DEAD at image positions, the rolling hash blocked at DEAD; image
    positions -> row -1 (no contribution)"""
    from models.demos.deepseek_v41_flash_d_p.reference.ngram import DEAD

    comp = h.token_map[torch.as_tensor(ids).long()]
    comp = torch.where(torch.as_tensor(mask), torch.full_like(comp, DEAD), comp)
    full = torch.cat([tail, comp])
    s = len(ids)
    blocked = torch.zeros(s, dtype=torch.bool)
    toks = []
    for shift in range(M):
        src = full[M - 1 - shift : M - 1 - shift + s]
        blocked = blocked | (src == DEAD)
        toks.append(torch.where(blocked, h.pad_id, src))
    prods = torch.stack(toks, dim=-1) * h.multipliers[0]
    rolling, out = prods[:, 0], []
    for i in range(1, M):
        rolling = torch.bitwise_xor(rolling, prods[:, i])
        out.append(rolling.unsqueeze(-1) % h.primes[0, i - 1])
    rows = torch.cat(out, dim=-1) + h.offsets[0]
    rows[torch.as_tensor(mask)] = -1
    return rows, full[-(M - 1) :]


class _Rows:
    def __init__(self, h):
        self.hasher, self.vocab = h, int(h.token_map.shape[0])


def _eh():
    pytest.importorskip("torch.utils.cpp_extension")
    from models.demos.deepseek_v41_flash_d_p.tt import engram_host_cpp as EH

    os.environ.setdefault("TORCH_EXTENSIONS_DIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "pone_vis_torch_ext"))
    try:
        EH.build()
    except Exception as e:  # noqa: BLE001 (no compiler / headers here)
        pytest.skip(f"engram C++ host job not buildable here: {e}")
    return EH


def test_engram_sentinel_matches_token_mask_and_text_is_unchanged():
    from models.demos.deepseek_v41_flash_d_p.reference.ngram import DEAD

    EH = _eh()
    h = _hasher()
    ids = torch.as_tensor(np.random.default_rng(3).integers(0, VOCAB, size=300))
    tail = torch.tensor([DEAD, DEAD], dtype=torch.int64)
    text, _ = EH.ngram_hashes(h, ids, 1, tail)
    assert torch.equal(text, h.hashes(ids, 1, tail)[0])  # (the C++ edit changes nothing for text)
    rows = {1: _Rows(h)}
    sentinel = VP.enable_engram_sentinel(rows)
    assert sentinel == VOCAB and rows[1].vocab == VOCAB + 1 and int(h.token_map[sentinel]) == DEAD
    assert VP.enable_engram_sentinel(rows) == sentinel and h.token_map.numel() == VOCAB + 1  # (idempotent)
    mask = torch.zeros(300, dtype=torch.bool)
    mask[100:174] = True
    sids = VP.engram_ids(ids, mask, sentinel)
    assert torch.equal(sids[~mask], ids[~mask]) and (sids[mask] == sentinel).all()
    got, new_tail = EH.ngram_hashes(h, sids, 1, tail)
    want, want_tail = _ref_masked(h, ids, mask, tail)
    assert torch.equal(got, want) and torch.equal(new_tail, want_tail)
    assert (got[100:174] == -1).all() and not torch.equal(got[174:176], text[174:176])  # (n-grams after the image cut)
    assert torch.equal(text, EH.ngram_hashes(h, ids, 1, tail)[0])  # (text still unchanged with the extended map)
    a, t1 = EH.ngram_hashes(h, sids[:150], 1, tail)  # (the image across a chunk boundary: the tail carries DEAD)
    b, t2 = EH.ngram_hashes(h, sids[150:], 1, t1)
    assert torch.equal(torch.cat([a, b]), got) and torch.equal(t2, new_tail)


def test_engram_ids_keeps_the_pad():
    ids = torch.tensor([5, 6, 7, 8, 0xFFFFFFFF, 0xFFFFFFFF])
    m = torch.tensor([False, True, True, True, True, True])
    out = VP.engram_ids(ids, m, 999, valid=4)
    assert out.tolist() == [5, 999, 999, 999, 0xFFFFFFFF, 0xFFFFFFFF]


def test_engram_job_zero_rows_for_image_positions():
    from models.demos.deepseek_v41_flash_d_p.reference.ngram import DEAD

    EH = _eh()
    h = _hasher(1)
    sentinel = VP.enable_engram_sentinel({1: _Rows(h)})
    slots, gg = (M - 1) * HEADS, 2
    num_rows = int(h.offsets[0, -1] + h.primes[0, -1, -1])
    packed = np.random.default_rng(0).integers(1, 255, size=(num_rows, 17 * gg), dtype=np.uint8)
    q = 32
    nbytes = q * slots * gg * 16 * 17 // 16
    tail = torch.tensor([DEAD, DEAD], dtype=torch.int64)
    out_img = (np.zeros(nbytes, dtype=np.uint8),)
    EH.fill_job(h, 1, torch.full((q,), sentinel, dtype=torch.int64), tail, packed, out_img, q, threads=2, valid=q)
    assert not out_img[0].any(), "an all-image chunk writes zero rows only"
    ids2 = torch.as_tensor(np.random.default_rng(5).integers(0, VOCAB, size=q))
    ids2[10:20] = sentinel
    out_mix = (np.zeros(nbytes, dtype=np.uint8),)
    nt, _ = EH.fill_job(h, 1, ids2, tail, packed, out_mix, q, threads=2, valid=q)
    assert out_mix[0].any() and int(nt[-1]) == int(h.token_map[int(ids2[-1])])


def test_engram_job_shared_table_equals_resident_for_image_positions():
    """pone Engram sharing + P_VIS: the one-call raw job over rel7's raw table (fill_job_raw) writes the resident packed table's bytes
    for a chunk with image positions (the sentinel's DEAD rows -> zero rows), an all-image chunk and a chunk ending in an image; both
    pack forms; the guard admits shared / resident with bfp8 rows only"""
    from models.demos.deepseek_v41_flash_d_p.reference.ngram import DEAD
    from models.demos.deepseek_v41_flash_d_p.tt import engram_bfp8 as EB

    EH = _eh()
    h = _hasher(1)
    sentinel = VP.enable_engram_sentinel({1: _Rows(h)})
    slots, dim = (M - 1) * HEADS, 32
    num_rows = int((h.offsets[0] + h.primes[0].reshape(-1)).max())
    g = torch.Generator().manual_seed(7)
    w = torch.randint(0, 256, (num_rows, dim), generator=g, dtype=torch.int64).to(torch.uint8)
    w[(w & 0x7F) == 0x7F] = 0x3C  # (no e4m3 NaN)
    sc = torch.randint(110, 140, (num_rows, dim // 32), generator=g, dtype=torch.int64).to(torch.uint8)
    e, mg = EB.pack_rows(w, sc, threads=2)  # (the resident table: its build's pack of the same bytes)
    packed = torch.cat([e.view(num_rows, -1), mg.view(num_rows, -1)], 1).contiguous().numpy()
    q, chips = 32, 2
    nbytes = q * slots * dim * 17 // 16
    tail = torch.tensor([DEAD, DEAD], dtype=torch.int64)
    rng = np.random.default_rng(9)
    mixed = torch.as_tensor(rng.integers(0, VOCAB, size=q * chips))
    mixed[10:30] = sentinel
    mixed[45] = sentinel
    ends = torch.as_tensor(rng.integers(0, VOCAB, size=q * chips))
    ends[50:] = sentinel
    for ids in (mixed, torch.full((q * chips,), sentinel, dtype=torch.int64), ends):
        for fast in (True, False):
            a = tuple(np.full(nbytes, 0x11, dtype=np.uint8) for _ in range(chips))
            b = tuple(np.full(nbytes, 0x22, dtype=np.uint8) for _ in range(chips))
            ta, _ = EH.fill_job(h, 1, ids, tail, packed, a, q, threads=2)
            tb, _ = EH.fill_job_raw(h, 1, ids, tail, w, sc, b, q, threads=2, fast=fast)
            assert all(np.array_equal(x, y) for x, y in zip(a, b)) and np.array_equal(ta, tb)
    allimg = tuple(np.ones(nbytes, dtype=np.uint8) for _ in range(chips))
    EH.fill_job_raw(h, 1, torch.full((q * chips,), sentinel, dtype=torch.int64), tail, w, sc, allimg, q, threads=2)
    assert not any(x.any() for x in allimg), "an all-image chunk writes zero rows only"
    assert VP.engram_table_ok("shared", "bfp8") and VP.engram_table_ok("resident", "bfp8")
    assert not VP.engram_table_ok("mmap", "bfp8") and not VP.engram_table_ok("shared", "bf16")


def test_fuse_index_layout():
    idx2 = torch.tensor([[0, 1, 1, 0]], dtype=torch.int32)
    idxs = {7: torch.tensor([[0, 5, 0, 0]], dtype=torch.int32), 3: torch.tensor([[0, 0, 9, 0]], dtype=torch.int32)}
    f = VP.fuse_index(idx2, idxs, 4)
    assert f.shape == (1, 20) and f[0, :4].tolist() == [0, 1, 1, 0]
    assert f[0, 4:8].tolist() == [0, 5, 0, 0] and f[0, 8:12].tolist() == [0, 0, 9, 0] and not f[0, 12:].any()


def test_pack_wave_index_matches_the_row_loop():
    """the vectorised packer == the per-row rule (key -> wave / base; aligner row base + k; delimiters rows 1..3)"""
    g = torch.Generator().manual_seed(5)
    sp, n = 4, 1024
    m = torch.rand(n, generator=g) < 0.3
    k = int(m.sum())
    keys = [f"k{int(i)}" for i in torch.randint(0, 5, (k,), generator=g)]
    rel = torch.randint(-3, 40, (k,), generator=g)
    vc = VP.VisChunk(0, n, m, torch.zeros(k, 8, dtype=torch.bfloat16), keys, rel)
    rows_of = {f"k{i}": (i % 2, VP.WAVE_HEAD + 64 * i) for i in range(5)}
    idxs, idx2 = VP.pack_wave_index(vc, sp, rows_of)
    want = {}
    for j, p in enumerate(m.nonzero().reshape(-1).tolist()):
        w, base = rows_of[keys[j]]
        r = int(rel[j])
        want.setdefault(w, torch.zeros(sp * (n // sp), dtype=torch.int32))[p] = base + r if r >= 0 else VP.DELIM_ROW[r]
    assert set(idxs) == set(want) and all(torch.equal(idxs[w].reshape(-1), want[w]) for w in want)
    assert torch.equal(idx2.reshape(-1).bool(), m)
    assert VP.pack_wave_index(vc, sp, {k_: v for k_, v in rows_of.items() if k_ != "k3"}) is None
