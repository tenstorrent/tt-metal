# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""V0 (pone gate G0, CPU only, no ttnn): rel7's side of image prompts on P (tt/p_vision.py) and the regressions of the past vision bugs on that path.

* cut_end on P's grid: a piece never ends inside an image span (the server-killing "image span ... is not contained"), the repeat when the grid
  boundary below a span falls inside an earlier span (32203..32397 vs 32256), spans from vLLM are authoritative (a literal image token is text);
* P chunks inside a piece may split a span: VisChunk.from_seq == VisionSeq.window for every chunk of P's grids (1024 .. 5120 and pulled-back
  last chunks), each image row reaches exactly one chunk;
* cache policy: image requests nocommit and never resumed (the vLLM prefix-hit bug: an image prompt resumed without its pixels), salted or not;
  image keys and salts still separate requests (VisionBook keys, image_keys);
* ordering: the tower runs after a device sync when P returned with work in flight (the mixed-batch hang theory), and on the model's CCL manager
  (vision bug 1: a second CCLManager after the model's persistent L1).
"""

import os
import re

import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tt import image_keys as IK
from models.demos.blackhole.deepseek_v41_flash.tt import p_vision as PV
from models.demos.blackhole.deepseek_v41_flash.tt.vision_state import VisionBook

IMG = 129264
DIM = 16
HERE = os.path.dirname(os.path.abspath(__file__))
TT = os.path.join(os.path.dirname(HERE), "tt")
P_TT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "..", "deepseek_v41_flash_d_p", "tt")


# ---------------------------------------------------------------------------------------------------- cut_end on P's grid
def test_piece_end_inside_a_span_moves_below_it():
    sp = [(1360, 206, "a")]
    assert PV.piece_end(sp, 1536, align=512) == 1024
    assert PV.piece_end(sp, 1536, align=32) == 1344
    assert PV.piece_end(sp, 1536, align=1) == 1360
    assert PV.piece_end(sp, 1566, align=512) == 1566  # (ends at the span's end: whole span)
    assert PV.piece_end(sp, 1360, align=512) == 1360  # (ends at its start)
    assert PV.piece_end(sp, 1200, align=512) == 1200  # (before it)
    assert PV.piece_end([], 1537, align=512) == 1537  # (text)


def test_piece_end_repeats_into_an_earlier_span():
    """the boundary below a span inside an EARLIER span (images closer than the grid): moved again (32203..32397 vs 32256 killed the server)"""
    sp = [(31800, 300, "a"), (32203, 194, "b")]
    assert PV.piece_end(sp, 32300, align=256) == 31744
    assert PV.piece_end(sp, 32300, align=512) == 31744
    for align in (32, 128, 256, 512, 1024):
        for end in range(31000, 33000, 37):
            c = PV.piece_end(sp, end, align=align)
            assert c <= end and not IK.inside(sp, c), (align, end, c)
            assert c == end or c % align == 0


def test_piece_end_takes_vllm_spans_over_tokens():
    """a literal image token in the text is an ordinary token: with vLLM's spans nothing cuts at it; without spans (old plugin) the token search does"""
    toks = torch.cat(
        [torch.randint(1, 1000, (100,)), torch.full((10,), IMG), torch.randint(1, 1000, (200,))]
    )  # (a literal run)
    assert PV.piece_end([(250, 40, "x")], 105, align=1) == 105  # (the literal at 100 is text)
    assert PV.piece_end([(250, 40, "x")], 260, align=1) == 250


def test_default_align_is_the_p_piece_grid():
    sp = [(1360, 206, "a")]
    assert PV.piece_end(sp, 1536) == IK.cut_end_spans(sp, 1536, align=PV.P_PIECE_ALIGN)
    if PV.P_PIECE_ALIGN == 512:  # (the default: rel7's commit grid; TODO(store) P's resume grid)
        assert PV.piece_end(sp, 1536) == 1024


# ---------------------------------------------------------------------------------------------------- P chunks split spans
class _FakeVision:
    """the tower's interface VisionBook uses: args (ratio, patch) and image_rows_many(jobs) -> one [span, dim] per job (deterministic per patches)"""

    class a:
        ratio, patch = 2, 2

    calls = 0

    def image_rows_many(self, jobs):
        _FakeVision.calls += 1
        out = []
        for patches, h, w, types in jobs:
            g = torch.Generator().manual_seed(int(patches.float().sum().item() * 1000) % (2**31) + h * 7 + w)
            out.append(torch.randn(types.numel(), DIM, generator=g).to(torch.bfloat16))
        return out


def _image(h, w, seed):
    """pixel_values rows [h * w, 3 * 2 * 2] and the grid (1, h, w) of one image; its span is (h/2)((w/2) + 1) + 2 tokens"""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(h * w, 12, generator=g), [1, h, w]


def _span_len(h, w):
    return (h // 2) * (w // 2 + 1) + 2


def _request(seed=0, literal=False):
    """text, image A (8 x 8 -> 22 tokens), text, image B (16 x 12 -> 58 tokens), text; optionally a literal image token run in the text"""
    g = torch.Generator().manual_seed(seed)
    la, lb = _span_len(8, 8), _span_len(16, 12)
    parts = [
        torch.randint(1, 1000, (1500,), generator=g),
        torch.full((la,), IMG),
        torch.randint(1, 1000, (2100,), generator=g),
    ]
    if literal:
        parts[2][300:305] = IMG
    parts += [torch.full((lb,), IMG), torch.randint(1, 1000, (4000,), generator=g)]
    toks = torch.cat(parts)
    oa, ob = 1500, 1500 + la + 2100
    pa, ga = _image(8, 8, seed + 1)
    pb, gb = _image(16, 12, seed + 2)
    return toks, torch.cat([pa, pb]), [ga, gb], [(oa, la, f"A{seed}"), (ob, lb, f"B{seed}")]


def _seq(literal=False, salt=None):
    toks, pv, grids, spans = _request(literal=literal)
    vb = VisionBook(_FakeVision(), IMG, cache_images=0)
    seq = vb.update_many([(3, toks, toks.numel(), pv, grids, 0, salt)], mm_spans={3: spans})[3]
    return toks, spans, seq, vb


def _grid_chunks(n, sizes, pulled_back=True):
    """P's chunk plan over [0, n): sizes cycled; the last chunk pulled back to end at n when it would overrun (start not chunk-aligned)"""
    out, s, i = [], 0, 0
    while s < n:
        c = sizes[i % len(sizes)]
        if s + c > n and pulled_back:
            s0 = max(0, (n - c) // 32 * 32)
            out.append((s0, c))
            break
        out.append((s, c))
        s, i = s + c, i + 1
    return out


@pytest.mark.parametrize("sizes", [[1024], [2048], [3072], [5120], [1024, 4096, 2048], [5120, 1024]])
def test_p_chunks_slice_the_vision_seq_like_window(sizes):
    toks, spans, seq, _ = _seq()
    n = toks.numel()
    seen = torch.zeros(n, dtype=torch.int64)
    for s0, c in _grid_chunks(n, sizes):
        vc = PV.chunk_vis(seq, s0, c)
        m, emb = seq.window(s0, c)
        assert torch.equal(vc.mask, m) and torch.equal(vc.rows, emb[m]), (s0, c)
        k = max(0, min(c, n - s0))
        seen[s0 : s0 + k] += vc.mask[:k].long()
    img = seq.types >= 0
    assert (seen[img] >= 1).all() and (
        seen[~img] == 0
    ).all()  # (every image row reaches a chunk, no text row is overridden)


def test_a_span_split_over_two_chunks_reassembles():
    toks, spans, seq, _ = _seq()
    ob, lb = spans[1][0], spans[1][1]
    cut = ob + 20  # (a P chunk boundary inside span B)
    a = PV.chunk_vis(seq, cut - 1024, 1024)
    b = PV.chunk_vis(seq, cut, 1024)
    rows = torch.cat([a.rows[-20:], b.rows[: lb - 20]])
    assert torch.equal(rows, seq.spans[1][1])


def test_literal_image_token_is_text():
    toks, spans, seq, _ = _seq(literal=True)
    lit = 1500 + spans[0][1] + 300
    assert bool((toks[lit : lit + 5] == IMG).all()) and bool((seq.types[lit : lit + 5] < 0).all())
    vc = PV.chunk_vis(seq, lit // 32 * 32, 1024)
    assert not bool(vc.mask[lit - lit // 32 * 32 : lit - lit // 32 * 32 + 5].any())


def test_text_chunk_and_no_seq():
    vc = PV.chunk_vis(None, 0, 1024)
    assert not vc.any and vc.rows is None
    toks, spans, seq, _ = _seq()
    vc = PV.chunk_vis(seq, 0, 1024)  # (before image A)
    assert not vc.any


def test_chunk_past_the_seq_end_is_text():
    toks, spans, seq, _ = _seq()
    n = toks.numel()
    vc = PV.chunk_vis(seq, n - 32, 1024)  # (a chunk that runs past positions < end: pad rows)
    m, emb = seq.window(n - 32, 1024)
    assert torch.equal(vc.mask, m) and not bool(vc.mask[32:].any())


# ---------------------------------------------------------------------------------------------------- cache policy, keys, salt
def test_image_cache_policy_follows_rel7_image_keys(monkeypatch):
    monkeypatch.delenv("DSV41_APC_IMG_KEYS", raising=False)  # (no image keys: image requests are served cold)
    assert PV.bind_policy([(5, 22, "A")]) == {"nocommit": True, "may_resume": False}
    assert PV.bind_policy(None, pixel_values=torch.zeros(1)) == {"nocommit": True, "may_resume": False}
    assert PV.bind_policy([]) == {"nocommit": False, "may_resume": True}
    assert PV.bind_policy(None) == {"nocommit": False, "may_resume": True}
    monkeypatch.setenv(
        "DSV41_APC_IMG_KEYS", "1"
    )  # (rel7's catalog: keyed by image identifier, resumed like text - parity)
    assert PV.bind_policy([(5, 22, "A")]) == {"nocommit": False, "may_resume": True}


def test_a_hit_p_cannot_honour_without_pixels_is_handed_back():
    """the 10-31 bug on the P path: vLLM strips the pixels of the images inside its prefix hit. Resuming at the hit is fine (the cached range is never
    recomputed); computing such an image (a lost hit recomputed from 0) must hand the hit back to the scheduler, never answer from placeholders
    """
    toks, pv, grids, spans = _request()
    (oa, la, _), (ob, lb, _) = spans
    vb = VisionBook(_FakeVision(), IMG, cache_images=0)
    one_pv, one_gr = pv[8 * 8 :], torch.stack([torch.as_tensor(grids[1])])  # (image A stripped: B's pixels only)

    def run(items, rows, live=()):
        out, skipped, rejected, seqs = PV.prepare_step(vb, items, rows, {3: spans}, live_users=live)
        return rejected

    h = (oa + la) // 512 * 512 + 512  # (a hit past image A, before B)
    assert run([(3, toks, h, h + 1024)], [(one_pv, one_gr)]) == set()  # (resumed at the hit: A's pixels not needed)
    assert run([(3, toks, 0, 4096)], [(one_pv, one_gr)]) == {0}  # (the hit lost, recomputed from 0: A has no pixels)
    assert (
        run([(3, toks, ob + lb + 64, ob + lb + 512)], [(None, None)]) == set()
    )  # (both images inside the honoured hit)
    assert run([(3, toks, ob, ob + 512)], [(None, None)]) == {0}  # (B stripped but computed)
    assert run([(3, toks, 0, 2048)], [(pv, grids)]) == set()  # (cold, all pixels)
    assert run([(3, toks, 0, 2048)], [(one_pv, one_gr)], live=(3,)) == set()  # (a continuation piece: not a vLLM hit)
    # a rejected row gets no tower work and stays out of the step
    out, skipped, rejected, seqs = PV.prepare_step(vb, [(3, toks, 0, 4096)], [(one_pv, one_gr)], {3: spans})
    assert rejected == {0} and seqs == {}


def test_image_salt_separates_keys():
    _, _, s0, _ = _seq(salt=None)
    _, _, s1, _ = _seq(salt="tenant-1")
    _, _, s1b, _ = _seq(salt="tenant-1")
    _, _, s2, _ = _seq(salt="tenant-2")
    assert s0.keys != s1.keys and s1.keys == s1b.keys and s1.keys != s2.keys
    toks, spans, _, _ = _seq()
    kt = IK.key_tokens_from_mm(toks.numpy(), spans)
    other = [(o, n, ident + "x") for o, n, ident in spans]
    kt2 = IK.key_tokens_from_mm(toks.numpy(), other)
    assert (kt[: spans[0][0]] == kt2[: spans[0][0]]).all() and (kt[spans[0][0]] != kt2[spans[0][0]])
    assert IK.salt_bytes("tenant-1") != IK.salt_bytes("tenant-2") and IK.salt_bytes(None) == b""
    # same pixels, any salt: the encoder rows (and so P's override) are the same - the salt only keys the cache
    assert all(torch.equal(a[1], b[1]) for a, b in zip(s0.spans, s2.spans))


def test_new_request_on_a_user_drops_its_vision_state():
    toks, pv, grids, spans = _request()
    vb = VisionBook(_FakeVision(), IMG, cache_images=0)
    vb.update_many([(3, toks, toks.numel(), pv, grids, 0)], mm_spans={3: spans})
    assert vb.get(3) is not None
    out = vb.update_many([(3, toks[:100], 100, None, None, 0)])  # (a text request starts on user 3)
    assert out[3] is None and vb.get(3) is None


# ---------------------------------------------------------------------------------------------------- ordering, CCL
class _Book:
    def __init__(self, log):
        self.log = log

    def update_many(self, requests, mm_spans=None):
        self.log.append(("tower", len(requests)))
        return {r[0]: None for r in requests}


def test_tower_runs_after_a_sync_when_p_has_work_in_flight():
    log = []
    b = _Book(log)
    PV.tower_update(b, [(1, None, 10, None, None, 0)], p_inflight=True, sync=lambda: log.append(("sync",)))
    assert log == [("sync",), ("tower", 1)]
    log.clear()
    PV.tower_update(b, [(1, None, 10, None, None, 0)], p_inflight=False, sync=lambda: log.append(("sync",)))
    assert log == [("tower", 1)]
    log.clear()
    assert PV.tower_update(b, [], p_inflight=True, sync=lambda: log.append(("sync",))) == {} and log == []


def test_tower_shares_the_model_ccl():
    class M:
        ccl = object()

    class V:
        ccl = M.ccl

    PV.check_shared_ccl(V(), M())

    class V2:
        ccl = object()

    try:
        PV.check_shared_ccl(V2(), M())
        refused = False
    except AssertionError:
        refused = True
    assert refused, "a tower on another CCL manager must be refused"
    src = open(os.path.join(TT, "generator_vllm.py")).read()
    assert re.search(
        r"DSV41Vision\(self\.m\.md, self\.m\.mc, self\.m\.ccl", src
    ), "init_vision must pass the model's CCLManager"
    for f in (os.path.join(TT, "p_vision.py"), os.path.join(TT, "vision.py"), os.path.join(P_TT, "vision_p.py")):
        assert "CCLManager(" not in open(f).read(), f


# ---------------------------------------------------------------------------------------------------- one step, rel7's order
def test_prepare_step_cuts_runs_the_tower_after_the_sync_and_skips():
    toks, pv, grids, spans = _request()
    ob, lb = spans[1][0], spans[1][1]
    text = torch.randint(1, 1000, (3000,))
    log = []

    class Book(VisionBook):
        def update_many(self, requests, mm_spans=None):
            log.append(("tower", sorted(r[0] for r in requests)))
            return super().update_many(requests, mm_spans=mm_spans)

    vb = Book(_FakeVision(), IMG, cache_images=0)
    items = [(3, toks, 0, ob + 10), (5, text, 0, 2048)]  # (user 3's piece ends inside image B)
    rows = [(pv, grids), (None, None)]
    out, skipped, rejected, seqs = PV.prepare_step(
        vb, items, rows, {3: spans, 5: []}, align=512, p_inflight=True, sync=lambda: log.append(("sync",))
    )
    assert log == [("sync",), ("tower", [3, 5])]
    assert out[0][3] == ob // 512 * 512 and out[1] == items[1] and not skipped
    assert set(seqs) == {3} and len(seqs[3].spans) == 1  # (only image A lies before the cut end)
    # a piece with nothing before the image: skipped, no tower work for it
    log.clear()
    vb2 = Book(_FakeVision(), IMG, cache_images=0)
    out, skipped, rejected, seqs = PV.prepare_step(
        vb2, [(3, toks, ob - 20, ob + 10)], [(pv, grids)], {3: spans}, align=512, live_users=(3,)
    )  # (a continuation piece)
    assert skipped == {0} and seqs == {} and log == []


def test_prepare_step_refuses_images_without_a_tower_and_drops_state_on_a_hit():
    toks, pv, grids, spans = _request()
    try:
        PV.prepare_step(None, [(3, toks, 0, 100)], [(pv, grids)], {3: spans})
        refused = False
    except ValueError:
        refused = True
    assert refused
    assert PV.prepare_step(None, [(3, toks, 0, 100)], [(None, None)]) == ([(3, toks, 0, 100)], set(), set(), {})
    vb = VisionBook(_FakeVision(), IMG, cache_images=0)
    vb.update_many([(3, toks, toks.numel(), pv, grids, 0)], mm_spans={3: spans})
    assert vb.get(3) is not None
    PV.prepare_step(
        vb, [(3, toks[:600], 512, 600)], [(None, None)], {3: []}, hit_rows=[0]
    )  # (a new text request on user 3, a hit)
    assert vb.get(3) is None


# ---------------------------------------------------------------------------------------------------- the device path's rows
class _TowerLike(_FakeVision):
    """spans built like DSV41Vision.image_rows_many (learned vectors at start / end / newline, aligner rows at the IMAGE
    slots), and each wave's aligner rows recorded by the content keys VisionBook hands over (wave_keys) - what wave_sink sees
    """

    def __init__(self):
        g = torch.Generator().manual_seed(77)
        self.delim = {
            k: torch.randn(DIM, generator=g).to(torch.bfloat16) for k in ("image_start", "image_end", "image_newline")
        }
        self.aligner = {}
        self.wave_keys = None

    def image_rows_many(self, jobs):
        from models.demos.blackhole.deepseek_v41_flash.tt import vision_prompt as VPr

        outs = []
        for n, (patches, h, w, types) in enumerate(jobs):
            g = torch.Generator().manual_seed(int(patches.float().sum().item() * 1000) % (2**31) + h)
            rows = torch.randn(int((types == VPr.IMAGE).sum()), DIM, generator=g).to(torch.bfloat16)
            if self.wave_keys is not None:
                self.aligner[self.wave_keys[n]] = rows
            out = torch.empty(types.numel(), DIM, dtype=torch.bfloat16)
            out[types == VPr.IMAGE_START] = self.delim["image_start"]
            out[types == VPr.IMAGE_END] = self.delim["image_end"]
            out[types == VPr.IMAGE_NEW_LINE] = self.delim["image_newline"]
            out[types == VPr.IMAGE] = rows
            outs.append(out)
        return outs


@pytest.mark.parametrize("sizes", [[1024], [2048], [5120], [1024, 4096, 2048]])
def test_device_path_rows_equal_the_host_rows(sizes):
    """the override built from the tower's device output (wave tables + index maps, vision_p.pack_wave_index) == the
    override from the host rows (VisionSeq.window), for every P chunk of P's grids - including chunks that cut a span"""
    from models.demos.deepseek_v41_flash_d_p.tt import vision_p as VPp

    toks, pv, grids, spans = _request()
    tower = _TowerLike()
    vb = VisionBook(tower, IMG, cache_images=0)
    seq = vb.update_many([(3, toks, toks.numel(), pv, grids, 0)], mm_spans={3: spans})[3]
    assert seq.ckeys is not None and set(seq.ckeys) == set(tower.aligner)
    nt_pad, sp = 64, 4
    delim3 = torch.stack([tower.delim["image_start"], tower.delim["image_end"], tower.delim["image_newline"]])
    keys = list(tower.aligner)  # (one wave, image i on mesh row i)
    tables = {0: VPp.wave_table(delim3, [tower.aligner[k] for k in keys], nt_pad)}
    rows_of = {k: (0, VPp.WAVE_HEAD + i * nt_pad) for i, k in enumerate(keys)}
    n = toks.numel()
    used = 0
    ob = spans[1][0]
    cut = (ob + 30) // 32 * 32  # (a chunk boundary inside image B: the two chunks around it)
    assert ob < cut < ob + spans[1][1]
    for s0, c in _grid_chunks(n, sizes) + [(cut - 1024, 1024), (cut, 1024)]:
        vc = PV.chunk_vis(seq, s0, c)
        emb = torch.randn(c, DIM, generator=torch.Generator().manual_seed(s0)).to(torch.bfloat16)
        want = emb * (~vc.mask).reshape(c, 1).to(torch.bfloat16)
        want[vc.mask] += vc.rows
        got = VPp.pack_wave_index(vc, sp, rows_of)
        if not vc.any:
            assert got is None
            continue
        used += 1
        idxs, idx2 = got
        assert torch.equal(VPp.emulate_wave_override(emb, idxs, idx2, tables), want), (s0, c)
    assert used >= 3
    # an image not on the device (evicted / a host-cache hit) -> None: the host path
    assert PV.chunk_vis(seq, spans[1][0] // 32 * 32, 1024).dkeys is not None
    assert VPp.pack_wave_index(PV.chunk_vis(seq, spans[1][0] // 32 * 32, 1024), sp, {keys[0]: rows_of[keys[0]]}) is None


def test_live_image_keys_follow_the_vision_book():
    toks, pv, grids, spans = _request()
    vb = VisionBook(_TowerLike(), IMG, cache_images=0)
    vb.update_many([(3, toks, toks.numel(), pv, grids, 0)], mm_spans={3: spans})
    keys = PV.live_image_keys(vb)
    assert len(keys) == 2 and keys == set(vb.get(3).ckeys)
    vb.drop(3)  # (the request is over: its images' wave slots may go)
    assert PV.live_image_keys(vb) == set()
