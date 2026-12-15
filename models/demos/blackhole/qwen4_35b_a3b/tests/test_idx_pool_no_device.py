# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the paged index pool (IDX, ``c-idx/IDX_DESIGN.md``): the host reference (``ttnn/idx_pool.py``) of the writers / gather / scorer / two-stage top-k against the static slab and against itself, the
``it_tile`` host feed, the invariants (idle lanes, shared pages, live bound, finite mask).  Mutants: ``c-idx/mutants_idx_v1.py``.

    env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<umd descriptors>/blackhole_P150.yaml python -m pytest --confcutdir=tests tests/test_idx_pool_no_device.py
"""

import difflib
import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import idx_pool as ip
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock as qs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.host_feed import LaneTables
from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_rows import PagedRows, StaticRows
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import BLOCKS, PAGE, SCRATCH, PairPool, reserved_pages

CTX = 4224  # 33 pages
PAGES = CTX // PAGE
W = CTX // 4 + 32  # block_rows: 34 pages of blocks
K, SEG = (
    32,
    256,
)  # test top-k and segment width (the real ones: 512 / 16384): W = 4 x 256 + 64, a ragged tail like the 1M row


def mk_pool(users, seed, tokens=CTX, extra=40):
    pool = PairPool(reserved_pages(users) + users * PAGES + extra, users, PAGES, reserved_pages(users))
    np.random.default_rng(seed).shuffle(pool.free)
    for lane in range(users):
        pool.reserve(lane, tokens)
    return pool


def key(prompt, b):
    return ip.bf16(np.random.default_rng([prompt, b]).standard_normal(128))


def keys(prompt, b0, nb):
    return np.stack([key(prompt, b) for b in range(b0, b0 + nb)])


def qg(seed=0):
    g = np.random.default_rng(1000 + seed)
    return ip.bf16(g.standard_normal((4, 128))), ip.bf16(np.abs(g.standard_normal(4)) * 0.25 + 0.1)


def prefill(pool, ip_pool, lane, prompt, n, owner=True, start=0, chunk=1024):
    """Chunked prefill of tokens [start, n) of lane's prompt (chunks start on pages, like the 4096 grid)."""
    p0 = start
    while p0 < n:
        t = min(chunk, n - p0)
        nb = (p0 + t) // 4 - p0 // 4  # complete blocks the chunk finishes
        pages = ip.chunk_pages(pool.table[lane], p0, nb, owner)
        ip.write_prefill(ip_pool, pages, keys(prompt, p0 // 4, nb))
        p0 += t


def decode(rm, ip_pool, users, pos, live, prompts):
    tiles = rm.idx_tile(users, pos, live)
    ip.write_decode(ip_pool, tiles, pos, [key(prompts[u], int(p) >> 2) for u, p in zip(users, pos)])


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_t1_slab_equals_paged(seed):
    """Writes through a permuted page table give, per lane, the keys and the scores of the dense slab."""
    users, rng = 4, np.random.default_rng(seed)
    pool = mk_pool(users, seed + 11)
    rm, p = PagedRows(pool, CTX), ip.IdxPool(pool.n_pages)
    prompts, n = [3, 4, 5, 6], [int(x) for x in rng.integers(300, 3000, size=users)]
    slab = np.zeros((users, W, 128), dtype=np.float32)
    for u in range(users):
        prefill(pool, p, u, prompts[u], n[u])
        slab[u, : n[u] // 4] = keys(prompts[u], 0, n[u] // 4)
    for step in range(30):
        pos = np.array([n[u] + step for u in range(users)])
        live = rng.random(users) < 0.75
        decode(rm, p, np.arange(users), pos, live, prompts)
        for u in np.flatnonzero(live):
            slab[u, pos[u] >> 2] = key(prompts[u], int(pos[u]) >> 2)
    q, g = qg(seed)
    for u in range(users):
        nb = (n[u] + 30) // 4  # complete blocks every step wrote
        assert np.array_equal(ip.gather_stage(p, pool.table[u], nb)[:nb], slab[u, :nb])
        sp = ip.score_paged(p, pool.table[u], q, g, nb, W)
        ref = np.concatenate(
            [ip.page_scores(q, g, slab[u, j * BLOCKS : (j + 1) * BLOCKS]) for j in range(-(-nb // BLOCKS))]
        )
        assert np.array_equal(sp[:nb], ref[:nb])


def test_t2_idle_lanes_write_only_scratch_and_scratch_never_scores():
    users = 4
    pool = mk_pool(users, 5)
    rm, p = PagedRows(pool, CTX), ip.IdxPool(pool.n_pages)
    prompts, n = [3, 4, 5, 6], [900, 1500, 700, 2100]
    for u in range(users):
        prefill(pool, p, u, prompts[u], n[u])
    before = p.k.copy()
    live = np.array([True, False, True, False])
    pos = np.array([n[0], 4100, n[2], 4100])  # idle lanes park at a high position
    p.writes.clear()
    decode(rm, p, np.arange(users), pos, live, prompts)
    changed = np.flatnonzero((p.k != before).any(axis=(1, 2)))
    assert set(changed) <= {SCRATCH, int(pool.table[0, n[0] >> 7]), int(pool.table[2, n[2] >> 7])}
    assert [w for w in p.writes if w != SCRATCH] == [int(pool.table[0, n[0] >> 7]), int(pool.table[2, n[2] >> 7])]
    assert (
        p.k[pool.table[1, : (n[1] >> 7) + 1]] == before[pool.table[1, : (n[1] >> 7) + 1]]
    ).all()  # an idle lane's own pages untouched
    # NaN in the scratch page AND in every page past the live ones cannot reach a score or a pick (the mask overwrites; the bound stops at the live chunk)
    q, g = qg()
    live_blocks = 701 // 4
    ref = ip.score_paged(p, pool.table[2], q, g, live_blocks, W)
    nan_pool = ip.IdxPool(pool.n_pages)
    nan_pool.k[:] = p.k
    nan_pool.k[SCRATCH] = np.nan
    nan_pool.k[pool.table[2, (live_blocks // BLOCKS) + 1 :]] = np.nan
    got = ip.score_paged(nan_pool, pool.table[2], q, g, live_blocks, W)
    wr = -(-max(live_blocks, 512) // BLOCKS // ip.KC) * ip.KC * BLOCKS
    assert np.array_equal(got[:wr], ref[:wr]) and np.isfinite(got[:wr]).all()
    short = pool.table[2].copy()
    short[(live_blocks // BLOCKS) + 1 :] = SCRATCH  # unmapped tail of the row reads the NaN scratch page
    assert np.array_equal(ip.score_paged(nan_pool, short, q, g, live_blocks, W)[:wr], ref[:wr])
    assert np.array_equal(ip.topk_two_stage(got, live_blocks, K, SEG), ip.topk_two_stage(ref, live_blocks, K, SEG))


@pytest.mark.parametrize("resume_pages", [1, 3, 8])
def test_t3_hit_equals_cold_and_shared_pages_never_written(resume_pages):
    users, n, prompt = 3, 3100, 9
    pool = mk_pool(users, 7)
    rm, p = PagedRows(pool, CTX), ip.IdxPool(pool.n_pages)
    donor, hit, cold = 0, 1, 2
    prefill(pool, p, donor, prompt, n)
    prefill(pool, p, cold, prompt, n)
    shared = [int(x) for x in pool.table[donor, :resume_pages]]
    pool.table[hit, :resume_pages] = shared  # the hit maps the donor's pages BEFORE its first chunk
    p.writes.clear()
    prefill(pool, p, hit, prompt, n, start=resume_pages * PAGE)
    for step in range(20):
        decode(rm, p, [hit], [n + step], [True], [prompt] * users)
    assert not set(p.writes) & set(shared)  # I3 / I4: no write of the hit lane lands in a shared page
    q, g = qg()
    nb = (n + 20) // 4
    stage_h, stage_c = ip.gather_stage(p, pool.table[hit], nb), ip.gather_stage(p, pool.table[cold], nb)
    assert np.array_equal(stage_h[: n // 4], stage_c[: n // 4])
    assert np.array_equal(
        ip.score_paged(p, pool.table[hit], q, g, n // 4, W)[: n // 4],
        ip.score_paged(p, pool.table[cold], q, g, n // 4, W)[: n // 4],
    )


def test_t3b_prefill_chunk_never_starts_inside_a_page(expect_error):
    pool = mk_pool(2, 0)
    with expect_error(ValueError, "page boundary"):
        ip.chunk_pages(pool.table[0], 64, 100)
    assert (ip.chunk_pages(pool.table[0], 256, 100, owner=False) == SCRATCH).all()  # non-owner pair: scratch, no blend
    assert list(ip.chunk_pages(pool.table[1], 256, 100)) == [int(x) for x in pool.table[1, 2:6]]


LIVES = [0, 1, 31, 32, 255, 256, 257, 300, 511, 512, 513, 700, 1000, W - 1, W]


@pytest.mark.parametrize("live", LIVES)
def test_t4_live_bound_equals_full_masked_scorer(live):
    users = 2
    pool = mk_pool(users, 3)
    p = ip.IdxPool(pool.n_pages)
    for u in range(users):
        prefill(pool, p, u, 20 + u, 4000)
    q, g = qg()
    full = ip.score_paged(p, pool.table[1], q, g, live, W, bounded=False)
    bound = ip.score_paged(p, pool.table[1], q, g, live, W)
    wr = int(np.sum(~np.isnan(bound)))
    assert wr == min(
        -(-W // BLOCKS) * BLOCKS, -(-max(live, 512) // (ip.KC * BLOCKS)) * ip.KC * BLOCKS
    )  # whole chunks, >= 512 columns, never more
    assert np.array_equal(bound[:wr], full[:wr]) and np.isnan(bound[wr:]).all()
    assert (full[live:] == ip.NEG).all() and np.isfinite(full).all()
    assert np.array_equal(
        ip.topk_two_stage(bound, live, K, SEG), ip.topk_ref(full, live, K)
    )  # picks never read a STALE column


def test_t4b_empty_row_is_all_neg_and_idle_lane_reads_nothing():
    pool = mk_pool(1, 0)
    p = ip.IdxPool(pool.n_pages)
    p.k[:] = np.nan
    q, g = qg()
    row = ip.score_paged(p, np.full(PAGES, SCRATCH), q, g, 0, W)
    assert (row[:512] == ip.NEG).all()


@pytest.mark.parametrize("seed", range(6))
def test_t5_two_stage_equals_single(seed):
    rng = np.random.default_rng(seed)
    for w, seg, k in ((W, SEG, K), (4 * 1024 + 64, 1024, 64), (3 * 16384 + 64, 16384, 512)):
        for valid in (k - 5, k, k + 1, seg - 1, seg, seg + 1, 2 * seg + 7, w - 64, w - 1, w):
            row = ip.bf16(rng.standard_normal(w))
            heavy = np.round(row * 2) / 2  # heavy ties
            conc = row.copy()
            conc[min(seg + 3, w - 2 * k) : min(seg + 3, w - 2 * k) + 2 * k] += 10  # the whole top-k inside ONE segment
            for r in (row, ip.bf16(heavy), ip.bf16(conc)):
                got, want = ip.topk_two_stage(r, valid, k, seg), ip.topk_ref(r, valid, k)
                assert np.array_equal(got, want), (w, valid)
    masked = ip.bf16(rng.standard_normal(W))
    masked[300:] = ip.NEG  # an all-NEG tail (segments 1.. empty of live scores)
    assert np.array_equal(ip.topk_two_stage(masked, 300, K, SEG), ip.topk_ref(masked, 300, K))


def tables_for(rm_cls, users, live, rpu, seed=0, row0=0):
    g = torch.Generator().manual_seed(seed)
    cos, sin = torch.randn(CTX, 64, generator=g), torch.randn(CTX, 64, generator=g)
    if rm_cls is PagedRows:
        pool = mk_pool(users, seed + 2, extra=400)  # > 255 pages: a narrow page-id field would truncate
        rm = PagedRows(pool, CTX)
    else:
        pool, rm = None, StaticRows(CTX)
    shape = qs.QsaShape(2048, 8, 1, 256, 64, 4, 128, 4, 2048, users, CTX, 0, rm)
    return pool, rm, qs.StepInputs(shape, row0, cos, sin, live, rpu)


@pytest.mark.parametrize(
    "row0,users,live,rpu", [(0, 4, 2, 2), (0, 4, 4, 2), (0, 8, 3, 1), (16, 8, 4, 2), (16, 16, 5, 1)]
)
def test_t6_it_tile_feed(row0, users, live, rpu):
    """``it_tile``: live lane -> the page of its position; idle / released / dead pool lane -> scratch; static -> the slab tile; independent re-derivation from the pool table."""
    pool, rm, si = tables_for(PagedRows, users, live, rpu, row0=row0)
    lt = LaneTables(si, {"it_pos", "it_tile"})
    rng = np.random.default_rng(users)
    pool.release(0) if users > 1 and live > 1 else None  # an inactive (released) lane
    for _ in range(8):
        lp = rng.integers(0, CTX - 2, size=live * rpu)
        out = lt(lp.tolist())
        P = out["it_pos"][0].reshape(32).numpy().astype(np.int64)
        tile = out["it_tile"][0].reshape(32).numpy().astype(np.int64)
        for lane in range(users * rpu):
            u = lane // rpu
            alive = lane < live * rpu and pool.mapped[u] > 0 and bool(rm.live[u])
            want = int(pool.table[u, P[si.row0 + lane] >> 7]) if alive else SCRATCH
            assert tile[si.row0 + lane] == want, (lane, alive)
        assert (tile[si.row0 + users * rpu :] == 0).all()
        assert out["it_tile"][1:] == (ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)


def test_t6b_static_tile_is_the_slab_formula():
    pool, rm, si = tables_for(StaticRows, 4, 3, 2)
    out = LaneTables(si, {"it_pos", "it_tile"})([5, 700, 4000, 129, 258, 3000])
    P = out["it_pos"][0].reshape(32).numpy().astype(np.int64)
    tile = out["it_tile"][0].reshape(32).numpy().astype(np.int64)
    for lane in range(8):
        assert tile[si.row0 + lane] == (lane // 2) * (CTX // PAGE + 1) + (
            P[si.row0 + lane] >> 7
        )  # ring_user * lane_tile_rows + (row >> 5)


def test_t7_gather_is_pool_at_table():
    pool = mk_pool(2, 1)
    p = ip.IdxPool(pool.n_pages)
    prefill(pool, p, 1, 30, 2500)
    for nb in (1, 31, 32, 33, 500, 625):
        st = ip.gather_stage(p, pool.table[1], nb)
        assert st.shape[0] == -(-nb // BLOCKS) * BLOCKS
        assert np.array_equal(st[:nb], keys(30, 0, nb))


KDIR = Path(__file__).resolve().parents[1] / "ttnn/fused/qsa_q4/kernels"
BASE_SHA = {  # sha256 of the two writers at the P1 tip ba7f5773354
    "index_tail_writer_norm.cpp": "88b2dec606e5324d664b605032e95d0a674a3da1a517cb9f4f434028353d0d49",
    "index_tail_writer_rope.cpp": "25580ed264678f1ac6b57d594ac8f31fadaef694d654540de190bab1798b4571",
}


def without_idx_paged(text):
    """The preprocessed kernel with IDX_PAGED and RING_POS (K-D K2) undefined: drop ``#ifdef IDX_PAGED`` / ``#ifdef RING_POS`` bodies, keep ``#else`` bodies."""
    out, mode = [], None
    for line in text.splitlines(keepends=True):
        s = line.strip()
        if s in ("#ifdef IDX_PAGED", "#ifdef RING_POS"):
            mode = "on"
        elif mode and s == "#else":
            mode = "off"
        elif mode and s == "#endif":
            mode = None
        elif mode != "on":
            out.append(line)
    return "".join(out)


@pytest.mark.parametrize("name", sorted(BASE_SHA))
def test_w1_default_build_is_the_base_kernel(name):
    """W1: without IDX_PAGED the writers preprocess to the P1 kernels byte for byte (the default build is unchanged)."""
    got = hashlib.sha256(without_idx_paged((KDIR / name).read_text()).encode()).hexdigest()
    assert got == BASE_SHA[name]
    assert "IDX_PAGED" in (KDIR / name).read_text() and "tiles[lane]" in (KDIR / name).read_text()


GLM_SCORE = Path(__file__).resolve().parents[2].parent / "glm53_flash" / "custom_ops" / "index_score_decode" / "kernels"
S1_COPIES = {  # our copy -> (GLM source, substitutions that turn the GLM code into ours; comments are not compared)
    "idx_score_compute.cpp": (
        "compute_index_score_decode.cpp",
        [('"index_score_decode_bound.hpp"', '"idx_score_bound.hpp"')],
    ),
    "idx_score_bound.hpp": ("index_score_decode_bound.hpp", []),
    "idx_score_writer.cpp": (
        "writer_index_score_decode_v2.cpp",
        [
            ('"index_score_decode_bound.hpp"', '"idx_score_bound.hpp"'),
            ("constexpr uint16_t NEG_INF_BF16 = 0xFF80;", "constexpr uint16_t NEG_INF_BF16 = 0xFF7F;"),
        ],
    ),
}


def _code(text):
    """The code of a kernel source: comments and blank lines dropped (clang-format reflows comments), whitespace collapsed."""
    lines = (" ".join(line.split("//")[0].split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


@pytest.mark.parametrize("name", sorted(S1_COPIES))
def test_s1_copies_differ_from_glm_only_by_the_listed_edits(name):
    """S1: the compute kernel and the bound header are verbatim GLM copies (code, ignoring comments), the writer differs by the include name and the finite NEG (audit check 1)."""
    src, subs = S1_COPIES[name]
    want = (GLM_SCORE / src).read_text()
    for old, new in subs:
        assert want.count(old) == 1, (name, old)
        want = want.replace(old, new)
    ours = (KDIR / name).read_text()
    assert "PROVENANCE:" in "\n".join(ours.splitlines()[:6]), name
    assert _code(ours) == _code(want)


def test_s1_reader_reads_keys_through_the_table_only():
    """S1: every key tile address of the reader comes from the table entry (no slot / stride arithmetic left from the GLM reader)."""
    text = (KDIR / "idx_score_reader.cpp").read_text()
    assert text.count("k_acc.get_noc_addr(phys * Dt + i)") == 1
    assert "slot_base" not in text and "slot_stride" not in text and "k_base" not in text


def test_s1_bounded_scorer_scores_at_least_one_chunk():
    """IDX v2 (audit A-3): bound 0 / valid 0 still scores (NEG-fills) the first chunk, as the kernel does (header rule: at least one chunk)."""
    p = ip.IdxPool(8)
    q, g = qg()
    row = ip.score_paged(p, np.zeros(8, dtype=np.int64), q, g, 0, 1024, min_cols=0)
    assert (row[:256] == ip.NEG).all() and np.isnan(row[256:]).all()


def test_w1_tile_ids_vector_is_exactly_32_entries(expect_error):
    """IDX v2 (audit A-5): the writers read ONE 128 B vector of 32 uint32 entries into cb_poscw; a wider / narrower / non-row-major one is refused before any launch."""
    from types import SimpleNamespace

    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.qsa_q4 import _check_tile_ids

    def t(shape, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT):
        return SimpleNamespace(shape=shape, dtype=dtype, layout=layout)

    _check_tile_ids(ttnn, t((1, 1, 1, 32)), 8)
    for bad in (
        t((1, 1, 1, 64)),
        t((1, 1, 1, 16)),
        t((1, 1, 32)),
        t((1, 1, 2, 32)),
        t((1, 1, 1, 32), ttnn.int32),
        t((1, 1, 1, 32), layout=ttnn.TILE_LAYOUT),
    ):
        with expect_error(ValueError, "tile_ids must be"):
            _check_tile_ids(ttnn, bad, 8)


# ------------------------------------------------------------------------------------------------------------------ S1.v2: the per-lane chunk bound (c-idx/IDX_S1V2.md)
S1V2_LANE_KERNELS = {  # lane kernel -> audited S1 kernel it is a copy of; the CODE diff (comments / blank lines dropped) is pinned, so any further edit fails here
    "idx_score_lane_reader.cpp": (
        "idx_score_reader.cpp",
        "44e790bdb9761a869d8051ae3764067cd8a1bee43491890021ea288dc341998d",
    ),
    "idx_score_lane_compute.cpp": (
        "idx_score_compute.cpp",
        "58d99792542edf926a5d502517155179b08f6d1e7de6d85637d16cc35eeda0b1",
    ),
    "idx_score_lane_writer.cpp": (
        "idx_score_writer.cpp",
        "8739221d7b0ba059e0abd2a4a2ea330c2501608d6b27a46d51044619d0bc4ac8",
    ),
}


def _code_diff(name):
    audited, _ = S1V2_LANE_KERNELS[name]
    a, b = _code((KDIR / audited).read_text()).splitlines(), _code((KDIR / name).read_text()).splitlines()
    return "\n".join(difflib.unified_diff(a, b, lineterm="", n=0))


@pytest.mark.parametrize("name", sorted(S1V2_LANE_KERNELS))
def test_s1v2_lane_kernels_differ_from_the_audited_ones_only_by_the_listed_edits(name):
    """S1.v2 (audit brief c-idx/AUDIT_BRIEF_IDX_S1V2.md): the three lane kernels are the audited S1 kernels plus a pinned code diff; the audited files are untouched (S1_COPIES / the S1 tests above)."""
    assert "PROVENANCE:" in "\n".join((KDIR / name).read_text().splitlines()[:6]), name
    assert hashlib.sha256(_code_diff(name).encode()).hexdigest() == S1V2_LANE_KERNELS[name][1], _code_diff(name)


def test_s1v2_lane_kernels_have_one_bound_protocol():
    """No scalar bound tensor left; the reader / writer derive the chunk count from valid_rows[b] with the same two header functions, the compute pops ONE mailbox page per item INSIDE the item loop."""
    rd, cp, wr = [(KDIR / f"idx_score_lane_{k}.cpp").read_text() for k in ("reader", "compute", "writer")]
    for text in (rd, wr):
        assert "bound_args" not in text and "bound_acc" not in text and "bounded" not in text
    assert rd.count("index_score_live_chunks(word[0], Tt, KC)") == 1 and rd.count("valid_acc.get_noc_addr(b)") == 1
    assert (
        wr.count("index_score_live_chunks(valid, total_chunks * KC, KC)") == 1
        and wr.count("valid_acc.get_noc_addr(b)") == 1
    )
    assert rd.count("cb_push_back(cb_bound, 1)") == 1 and rd.count("cb_reserve_back(cb_bound, 1)") == 1
    loop = cp.index("for (uint32_t it = 0; it < n_items; ++it) {")
    assert (
        cp.count("cb_wait_front(cb_bound, 1)") == 1
        and cp.count("cb_pop_front(cb_bound, 1)") == 1
        and cp.index("cb_pop_front(cb_bound, 1)") > loop
    )
    audited = (KDIR / "idx_score_bound.hpp").read_text()
    assert hashlib.sha256(audited.encode()).hexdigest().startswith("4c363dde18b5")  # the header is the audited one


def test_s1v2_lane_reference_is_v1_without_the_dead_chunks():
    """score_paged_lanes: every lane over its own chunks.  Against the v1 reference with the scalar bound = the longest lane: the written columns of v2 are a subset, equal where both are finite, and every column
    v1 writes beyond a short lane's last live chunk is the finite NEG; a lane of 0 blocks scores ONE chunk of NEG."""
    rng = np.random.default_rng(3)
    p = ip.IdxPool(40)
    p.k[:] = rng.standard_normal(p.k.shape).astype(np.float32)
    width, lanes = 4096, 6
    table = rng.integers(1, 40, size=(lanes, width // 32))
    q, g = rng.standard_normal((lanes, 4, 128)), rng.random(4)
    valid = [4000, 300, 5, 0, 256, 257]
    v2 = ip.score_paged_lanes(p, table, q, g, valid, width)
    bound = max(valid)
    for lane in range(lanes):
        v1 = ip.score_paged(p, table[lane], q[lane], g, valid[lane], width, min_cols=bound, bounded=True)
        w2 = ~np.isnan(v2[lane])
        assert w2.sum() == min(max(1, -(-valid[lane] // 256)), width // 256) * 256
        assert np.array_equal(v1[w2], v2[lane][w2])  # both written: identical
        extra = ~np.isnan(v1) & ~w2
        assert (v1[extra] == ip.NEG).all()  # what v1 streamed and scored beyond the lane's own chunks is all masked
        assert np.isnan(v2[lane][~w2]).all()
    assert (v2[3][:256] == ip.NEG).all() and np.isnan(v2[3][256:]).all()


def test_s1v2_lane_plan_streams_exactly_the_useful_chunks():
    """s1_lane_plan: streamed == useful (no dead chunk), never more than v1 (lanes x longest), equal lanes == v1; the busiest core does at most ceil(longest live / n_bands) chunks; items stay <= cores."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4

    rng = np.random.default_rng(5)
    for cores in (110, 120, 130):
        for lanes in (1, 2, 4, 8, 16, 32):
            for tc in (16, 64, 256, 1024):
                for _ in range(12):
                    valid = [int(rng.integers(0, tc * 256 + 400)) for _ in range(lanes)]
                    pl = qsa_q4.s1_lane_plan(lanes, tc, cores, valid)
                    assert pl["streamed"] == pl["useful"] <= pl["v1_streamed"]
                    assert pl["items"] <= cores and 0 < pl["balance"] <= 1.0
                    assert pl["max_work"] <= -(-max(pl["live_chunks"]) // pl["n_bands"])
                eq = qsa_q4.s1_lane_plan(lanes, tc, cores, [tc * 256 - 1] * lanes)
                assert (
                    eq["streamed"] == eq["v1_streamed"] and eq["balance"] == qsa_q4.s1_plan(lanes, tc, cores)["balance"]
                )  # equal lanes: the v1 floor split
    one_long = qsa_q4.s1_lane_plan(
        8, 1024, 120, [262144] + [25600] * 7
    )  # AgentX shape: one 1M lane, seven 100k lanes (blocks = tokens / 4)
    assert one_long["useful"] == 1024 + 7 * 100 and one_long["v1_streamed"] == 8 * 1024


def _s1_plan():
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4

    return qsa_q4.s1_plan


WIDTHS = (4096, 8192, 32768, 65536, 131072, 262144)  # scored widths of the 16k .. 1M tiers (256-column chunks)


def test_s1_floor_split_invariants():
    """IDX v2 (audit B-1): the floor split never gives a core two items; bands tile the live chunks exactly; every item is dealt exactly once (the exhaustive model of the audit, a sample here)."""
    plan = _s1_plan()
    for cores in range(100, 141, 5):
        for lanes in (1, 2, 3, 4, 8, 16, 32):
            for w in WIDTHS:
                tc = w // 256
                for live in (None, 1, 7, tc // 2, tc):
                    pl = plan(lanes, tc, cores, live)
                    assert pl["items"] <= cores and pl["max_items_per_core"] == 1, (cores, lanes, w)
                    assert pl["n_bands"] * pl["band_chunks"] >= tc > (pl["n_bands"] - 1) * pl["band_chunks"]
                    assert pl["n_cores"] == pl["items"] and 0 < pl["balance"] <= 1.0


def test_s1_floor_split_balance_of_the_gated_cells():
    """The 9 gated BW cells (256k / 512k / 1m x users 2 / 4 / 8) keep balance >= 0.90 on every grid of 100..140 cores (>= 0.948 measured); the old ceil split gave 2 items to some cores on a 110-core grid."""
    plan = _s1_plan()
    for cores in range(100, 141):
        for w in (65536, 131072, 262144):
            for lanes in (2, 4, 8):
                assert plan(lanes, w // 256, cores)["balance"] >= 0.90, (cores, w, lanes)
    nb_ceil = max(
        1, min(-(-110 // 8), 1024)
    )  # the GLM ceil split at 110 cores, 8 lanes, 1M: 14 bands = 112 items on 110 cores
    assert 8 * nb_ceil > 110
