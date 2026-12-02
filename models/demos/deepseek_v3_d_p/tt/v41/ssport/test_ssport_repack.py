# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests (no ttnn, no device) of the ssinghal-0.25.0 -> our-contract KV port.

A synthetic copy of THEIR state is built the way their code lays it out (page allocator / page layout: their kv_paged.py loaded
from the review clone; ring ids: their sink formula prefill_handoff.py:85-86 + paged_ops.py:145-146; column-sharded key slab:
indexer.py:459-474), read back with ``extract.user_state`` through a host reader, repacked, and every chunk OUR contract table
asks for (``kv_export.table_rows``, the real function, loaded with a stub ttnn) is checked against the position it must hold.

    python -m pytest -q models/demos/deepseek_v3_d_p/tt/v41/ssport/test_ssport_repack.py
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

HERE = Path(__file__).resolve().parent
V41 = HERE.parent
THEIR_TT = Path("/home/ttuser/sdawle/ssinghal_review/tt-metal-0.25.0/models/demos/blackhole/deepseek_v41_flash/tt")


def _load(name, path, stub_ttnn=False):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    added = stub_ttnn and "ttnn" not in sys.modules
    if added:
        sys.modules["ttnn"] = types.ModuleType("ttnn")  # kv_export.py only touches ttnn inside its device functions
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        if added:
            del sys.modules["ttnn"]
    return mod


X = _load("ssport_extract", HERE / "extract.py")
R = _load("ssport_repack", HERE / "repack.py")
KX = _load("ssport_kv_export", V41 / "kv_export.py", stub_ttnn=True)
CF = _load("ssport_v41_config", V41 / "config.py")

needs_theirs = pytest.mark.skipif(
    not (THEIR_TT / "kv_paged.py").exists(), reason="ssinghal 0.25.0 clone not on this host"
)
KP = _load("ssport_their_kv_paged", THEIR_TT / "kv_paged.py") if (THEIR_TT / "kv_paged.py").exists() else None

RATIOS = (0, 0) + (2,) * 18 + (1,) * 20  # the checkpoint's compress_ratios[:40] (inference/config.json)


def v41_cfg():
    kw = {f: 0 for f in CF.V41Config.__dataclass_fields__ if f != "raw"}
    kw.update(
        n_layers=40,
        compress_ratios=RATIOS,
        kv_source_layers=(2, 8, 14, 20),
        index_source_layers=(2, 8, 14, 20, 24, 28, 32, 36),
        candidate_source_layer=20,
        engram_layer_ids=(1, 14),
    )
    return CF.V41Config(**kw)


# ---- bf16-exact encodings: every row says what it is (kind, layer / source, position, user) --------------------------------------
def _enc(tag: int, idx, user: int, width: int, salt: int) -> torch.Tensor:
    idx = torch.as_tensor(idx).long().reshape(-1)
    d = torch.arange(width)
    out = ((salt * 31 + idx[:, None] * 7 + d[None, :] + user * 13) % 61 - 30).float()
    out[:, 0], out[:, 1], out[:, 2], out[:, 3] = float(tag), (idx // 128).float(), (idx % 128).float(), float(user)
    return out.to(torch.bfloat16)


def enc_win(L, pos, user):
    return _enc(L, pos, user, 512, L)


def enc_lat(src, ent, user):
    return _enc(100 + src, ent, user, 512, 100 + src)


def enc_key(src, ent, user):
    return _enc(200 + src, ent, user, 128, 200 + src)


# ---- a synthetic copy of their server state --------------------------------------------------------------------------------------
class FakePool:
    """paged_ops.PagedKVPool's host side (paged_ops.py:62-71, :93-95, :126-130, :145-154) over THEIR PageAllocator / PageLayout."""

    def __init__(self, rows, U, num_pages, n_layers, ring_rows, max_ctx):
        self.rows, self.T, self.ring_rows, self.num_pages = rows, U, ring_rows, num_pages
        self.max_pages = -(-max_ctx // 128)
        self.ring_origin = num_pages * 320
        self.total_rows = self.ring_origin + n_layers * U * ring_rows
        self.allocs = [KP.PageAllocator(num_pages, 128, self.max_pages) for _ in range(rows)]
        self.layout = KP.PageLayout()
        self.dtype = "fake fp8_e4m3"
        self.data = {}  # mesh row -> [total_rows, 512] bf16 (sentinel -77 = never written)

    def row(self, r):
        if r not in self.data:
            self.data[r] = torch.full((self.total_rows, 512), -77.0, dtype=torch.bfloat16)
        return self.data[r]

    def table_host(self):
        return torch.cat(
            [a.page_table(list(range(r * self.T, (r + 1) * self.T)), self.max_pages) for r, a in enumerate(self.allocs)]
        )

    def phys_rows(self, b, src, entries):
        return self.layout.phys_rows(self.table_host()[b].long(), (2, 8, 14, 20).index(src), entries)

    def ring_base(self, slot):
        return self.ring_origin + slot * self.T * self.ring_rows


class FakeModel:
    def __init__(self, ring_rows=288, cs=True, U=4, rows=4, cols=8, max_ctx=4096):
        self.U, self.rows, self.cols, self.B = U, rows, cols, rows * U
        self.layer_ids = list(range(40))
        self.attns = {L: SimpleNamespace(ring_slot=L) for L in self.layer_ids}
        self.pool = FakePool(rows, U, U * (-(-(max_ctx + 128) // 128)), 40, ring_rows, max_ctx + 128)
        self.max_ctx, self.cs = max_ctx, cs
        self.keys = {
            s: torch.zeros(self.B, max_ctx // X.SRC_RATIO[s] + 64, 128, dtype=torch.bfloat16) for s in X.SOURCES
        }
        self.index_owner = {}
        self.flushed = []

    def flush_key_exports(self, users=None, why=""):
        self.flushed.append(list(users or []))

    def finalize_slabs(self):
        """the decode key slab layout of indexer.py:448-494 (load_keys): replicated [U,1,n_alloc,128] per mesh row, or column
        sharded (entry e on column e % cols at local e // cols) per device."""
        for s in X.SOURCES:
            ratio = X.SRC_RATIO[s]
            n_alloc = -(-(self.max_ctx // ratio + 32) // 32) * 32  # dsv41_model.py:718
            full = torch.zeros(self.B, n_alloc, 128, dtype=torch.bfloat16)
            if self.cs:
                n_alloc = -(-n_alloc // (32 * self.cols)) * (32 * self.cols)  # indexer.py:333
                nl = n_alloc // self.cols
                full = torch.zeros(self.B, n_alloc, 128, dtype=torch.bfloat16)
                full[:, : self.keys[s].shape[1]] = self.keys[s][:, :n_alloc]
                sh = full.reshape(self.B, nl, self.cols, 128).permute(0, 2, 1, 3)  # [B, cols, nl, 128]
                slabs = {
                    (r, c): sh[r * self.U : (r + 1) * self.U, c].unsqueeze(1).contiguous()
                    for r in range(self.rows)
                    for c in range(self.cols)
                }
                self.index_owner[s] = SimpleNamespace(cs=True, n_alloc=nl, slabs=slabs)
            else:
                full[:, : self.keys[s].shape[1]] = self.keys[s][:, :n_alloc]
                slabs = {
                    (r, c): full[r * self.U : (r + 1) * self.U].unsqueeze(1).contiguous()
                    for r in range(self.rows)
                    for c in range(self.cols)
                }
                self.index_owner[s] = SimpleNamespace(cs=False, n_alloc=n_alloc, slabs=slabs)


class HostReader:
    def __init__(self, m):
        self.m = m

    def pool_rows(self, r, phys):
        return self.m.pool.row(r)[phys.long()].clone()

    def key_slab(self, src, r, c, u, n_rows):
        t = self.m.index_owner[src].slabs[(r, c)]
        assert n_rows <= t.shape[2]
        return t[u, 0, :n_rows].clone()


def their_prefill(m: FakeModel, p: int, n: int, pieces, chunk=512, grow_others=(), tag=None):
    """What their prefill leaves for user p over the computed pieces [(start, end)]: pages admitted / grown as the interleaved
    prefill does (dsv41_model.py:2250-2262), ring rows of every layer via the sink's ids (prefill_handoff.py:62-105 with
    lens = the piece end), latents via the page table, and the user's index keys (exported later into the decode slab).
    """
    tag = p if tag is None else tag
    pool, U = m.pool, m.U
    r, u = divmod(p, U)
    Rr = pool.ring_rows
    for st, e in pieces:
        a = pool.allocs[r]
        if st == 0:
            a.release(p)
            a.admit(p, e + 1)
        else:
            a.grow(p, e + 1)
        for q in grow_others:  # other users of the row take pages in between: fragmented page tables
            if q not in a.pages:
                a.admit(q, chunk)
            else:
                a.grow(q, a.length[q] + chunk)
        for s0 in range(st, e, chunk):
            pos = torch.arange(s0, s0 + chunk)
            S = e  # the sink's real length of this call
            ok = (pos < S) & (pos >= S - Rr)
            for L in m.layer_ids:
                ids = pool.ring_base(m.attns[L].ring_slot) + u * Rr + pos[ok] % Rr
                pool.row(r)[ids] = enc_win(L, pos[ok], tag)
            for src in X.SOURCES:
                rt = X.SRC_RATIO[src]
                ent = torch.arange(s0 // rt, (s0 + chunk) // rt)
                ent = ent[ent < S // rt]
                if ent.numel():
                    pool.row(r)[pool.phys_rows(p, src, ent).long()] = enc_lat(src, ent, tag)
    for src in X.SOURCES:
        ne = n // X.SRC_RATIO[src]
        m.keys[src][p, :ne] = enc_key(src, torch.arange(ne), tag)


def fake_M(m, live, n_of):
    B = m.B
    book = SimpleNamespace(
        n=torch.zeros(B, dtype=torch.long),
        tok={},
    )
    for p in live:
        book.n[p] = n_of[p]
        book.tok[p] = torch.arange(n_of[p]) * 3 + p
    book.context = lambda p: book.tok[p][: int(book.n[p])]
    return SimpleNamespace(
        m=m, book=book, slots=SimpleNamespace(live=set(live), phys=list(range(B))), _resolve_tail=lambda: None
    )


# ---- expected contract content ---------------------------------------------------------------------------------------------------
def ring_expect(L, ring_rows_idx, E, user):
    out = torch.zeros(len(ring_rows_idx), 512, dtype=torch.bfloat16)
    for i, rr in enumerate(ring_rows_idx):
        q = [x for x in range(E - 128, E) if x % 256 == rr]
        if q:
            out[i] = enc_win(L, q, user)[0]
    return out


def rows_expect(enc, src, ws, limit, user, width):
    out = torch.zeros(len(ws), width, dtype=torch.bfloat16)
    ws_t = torch.as_tensor(ws)
    ok = ws_t < limit
    if ok.any():
        out[ok] = enc(src, ws_t[ok], user)
    return out


def check_contract(lay, cfg, E, S, user, cp2=False, idx_gran=512):
    exp = KX.V41KvExport(
        swa=lay["swa"],
        win=lay["win"],
        zero=torch.zeros(1, 1, 256, 512, dtype=torch.bfloat16),
        ent2=lay["ent2"],
        ent1=lay["ent1"],
        idx2=lay["idx2"],
        idx1=lay["idx1"],
        num_users=1,
        max_seq_len=S,
        sources2=(2, 8, 14),
        n_win=int(lay["win"].shape[0]),
    )
    seen = {}
    n_chunks = 0
    for g, L, pos, t, b, row in KX.table_rows(exp, cfg, slot=0, prompt_tokens=E):
        got = t[b, 0, row : row + 32]
        role = cfg.role(L)
        idx = [pos + i for i in range(32)]
        if g == "swa_window":
            want = ring_expect(L, idx, E, user)
        else:
            ratio = role.compress_ratio
            src = role.kv_source
            half = KX.split_half(g, ratio, S)
            if g == "csa_unified":
                if cp2:
                    c, local0 = divmod(pos, half)
                    if local0 < 128:
                        rr = [R.cp2_rows_inverse(local0 + i, 8, 10**9) + c * 8 for i in range(32)]
                        want = ring_expect(L, rr, E, user)
                    else:
                        ws = [R.cp2_rows_inverse(c * half + local0 - 128 + i, 8, half) for i in range(32)]
                        want = rows_expect(enc_lat, src, ws, E // ratio, user, 512)
                        for w in ws:
                            seen.setdefault((g, src), set()).add(w)
                elif pos < 256:
                    want = ring_expect(L, idx, E, user)
                else:
                    ws = [x - 256 for x in idx]
                    want = rows_expect(enc_lat, src, ws, E // ratio, user, 512)
                    for w in ws:
                        seen.setdefault((g, src), set()).add(w)
            else:  # index_k: owners and the Reindex layers (keys of their kv source)
                if cp2:
                    ws = [R.cp2_rows_inverse(pos + i, idx_gran, half) for i in range(32)]
                else:
                    ws = idx
                want = rows_expect(enc_key, src, ws, E // ratio, user, 128)
                for w in ws:
                    seen.setdefault((g, src), set()).add(w)
        assert torch.equal(
            got, want
        ), f"{g} layer {L} position {pos}: wrong rows (first row got {got[0, :4]} want {want[0, :4]})"
        n_chunks += 1
    for src in (2, 8, 14, 20):
        k = E // X.SRC_RATIO[src]
        assert set(range(k)) <= seen[("csa_unified", src)], f"entries of {src} not all reachable"
        assert set(range(k)) <= seen[("index_k", src)], f"keys of {src} not all reachable"
    return n_chunks


# ---- tests -----------------------------------------------------------------------------------------------------------------------
def test_constants_match_contract():
    assert (R.RING, R.HEAD_DIM, R.IDX_DIM) == (KX.RING, KX.HEAD_DIM, KX.INDEX_HEAD_DIM)
    cfg = v41_cfg()
    assert cfg.first_decoder_layer == R.FIRST_DECODER
    assert tuple(L for L in range(40) if cfg.role(L).mode == "full" and cfg.role(L).compress_ratio == 2) == R.SOURCES2


def test_handoff_end_rules():
    assert R.handoff_end(2125) == 2048 and R.handoff_end(2125, rule="floor") == 2048
    assert R.handoff_end(2176) == 2048 and R.handoff_end(2176, rule="floor") == 2176  # tt-d-gen keeps >= 1 replay token
    assert R.handoff_end(129) == 128 and R.handoff_end(128) == 0


@needs_theirs
def test_page_translation_matches_theirs():
    m = FakeModel()
    a = m.pool.allocs[1]
    for step in range(6):
        for q in (4, 5, 6):
            (a.admit if q not in a.pages else a.grow)(q, (step + 1) * 512 + 1)
    pt = m.pool.table_host()
    for src in X.SOURCES:
        ent = torch.arange(3 * 512 // X.SRC_RATIO[src])
        assert torch.equal(X.entry_pool_rows(pt[5], src, ent), m.pool.phys_rows(5, src, ent).long())
    with pytest.raises(AssertionError):
        X.entry_pool_rows(pt[7], 20, torch.arange(10))  # user 7 holds no pages


def test_cs_deinterleave_inverts_load_keys():
    B, cols, nl = 3, 8, 7
    full = torch.arange(B * nl * cols * 2).float().reshape(B, nl * cols, 2)
    sh = full.reshape(B, nl, cols, 2).permute(0, 2, 1, 3)  # indexer.py:466 layout
    got = X.cs_deinterleave([sh[1, c] for c in range(cols)], 50)
    assert torch.equal(got, full[1, :50])


def test_cp2_rows_roundtrip():
    x = torch.arange(1024 * 3).float().reshape(1024, 3)
    for gran in (8, 512):
        y = R.cp2_rows(x, gran, 512)
        for row in (0, 7, 8, 511, 512, 700, 1023):
            assert torch.equal(y[row], x[R.cp2_rows_inverse(row, gran, 512)])


@needs_theirs
@pytest.mark.parametrize(
    "n,cs,cp2,pieces",
    [
        (2125, True, False, None),  # one piece; E = 2048
        (2125, True, True, None),  # CP2 chip-major export
        (2949, False, False, [(0, 1536), (1536, 2949)]),  # two prefill calls, replicated key slab, E = 2944
        (2176, True, False, [(0, 1024), (1024, 2048), (2048, 2176)]),  # n % 128 == 0 -> E = 2048 (tt-d-gen rule)
    ],
)
def test_end_to_end_contract(n, cs, cp2, pieces, monkeypatch):
    S = 4096
    pieces = pieces or [(0, n)]
    m = FakeModel(ring_rows=288, cs=cs, max_ctx=S)
    p, others = 9, (8, 10)  # mesh row 2, in-row user 1
    for q in others:
        their_prefill(m, q, 1500, [(0, 1500)])
    their_prefill(m, p, n, pieces, grow_others=others)
    m.finalize_slabs()
    M = fake_M(m, [p, *others], {p: n, 8: 1500, 10: 1500})
    st = X.user_state(M, (2, 1), reader=HostReader(m), pieces=pieces)
    assert st["meta"]["user"] == p and st["meta"]["read_device"] == 16 and m.flushed == [[p]]
    assert st["checks"]["window"]["nonfinite_rows"] == 0
    assert all(v["zero_rows"] == 0 for v in st["checks"]["latent"].values())
    packed = R.repack(st)
    E = packed["E"]
    assert E == R.handoff_end(n) and packed["notes"] == []
    assert torch.equal(packed["replay_tokens"], M.book.context(p)[E:n])
    assert tuple(packed["swa"].shape) == (2, 1, 256, 512) and tuple(packed["win"].shape) == (38, 1, 256, 512)
    assert tuple(packed["ent2"].shape) == (3, 1, E // 2, 512) and tuple(packed["idx1"].shape) == (1, 1, E, 128)
    for L in (0, 7, 20, 39):  # the carry is the last 128 positions in order
        assert torch.equal(packed["carry"][L], enc_win(L, torch.arange(E - 128, E), p))
    if cp2:
        monkeypatch.setenv("V41_EXPORT_CP2", "1")
        monkeypatch.setenv("V41_EXPORT_IDX_SHARD", "64")
    else:
        monkeypatch.delenv("V41_EXPORT_CP2", raising=False)
    monkeypatch.delenv("V41_EXPORT_CP2_POSITIONS", raising=False)
    lay = R.export_layout(packed, S, cp2=cp2, idx_gran=512)
    assert check_contract(lay, v41_cfg(), E, S, p, cp2=cp2) > 0


@needs_theirs
def test_prefix_hit_inside_window_is_refused():
    S, n = 4096, 2125
    m = FakeModel(max_ctx=S)
    p = 5
    their_prefill(m, p, n, [(0, n)], tag=99)  # an OLDER request's rows everywhere (what a hit leaves in the ring)
    their_prefill(
        m, p, n, [(2048, n)]
    )  # this request: a prefix hit at 2048 (> E - 128 = 1920): only [2048, n) recomputed
    m.finalize_slabs()
    M = fake_M(m, [p], {p: n})
    st = X.user_state(M, p, reader=HostReader(m), pieces=[(2048, n)])
    with pytest.raises(AssertionError, match="not all computed"):
        R.repack(st)
    loose = R.repack(st, require_coverage=False)
    assert loose["notes"] and not torch.equal(loose["carry"][3], enc_win(3, torch.arange(1920, 2048), p))
    st["pieces"] = None
    assert "UNVERIFIED" in R.repack(st)["notes"][0]


@needs_theirs
def test_plain_ring_of_128_cannot_serve():
    S, n = 4096, 2125  # E = 2048 needs positions [1920, 2048); a 128-row ring keeps [1997, 2125)
    m = FakeModel(ring_rows=128, max_ctx=S)
    their_prefill(m, 2, n, [(0, n)])
    m.finalize_slabs()
    st = X.user_state(fake_M(m, [2], {2: n}), 2, reader=HostReader(m))
    assert st["win_lo"] == n - 128
    with pytest.raises(AssertionError, match="128-row ring"):
        R.repack(st)


@needs_theirs
def test_released_user_is_refused():
    m = FakeModel()
    their_prefill(m, 3, 600, [(0, 600)])
    m.finalize_slabs()
    M = fake_M(m, [], {})
    with pytest.raises(AssertionError, match="not live"):
        X.user_state(M, 3, 600, reader=HostReader(m))


def test_cs_deinterleave_empty_range():
    """12-02 gate: a hand-off whose entry rows all came from the runner's host store asks for [E, E) -- zero keys, no crash."""
    from models.demos.deepseek_v3_d_p.tt.v41.ssport.extract import cs_deinterleave

    out = cs_deinterleave([torch.zeros(0, 128) for _ in range(8)], 0)
    assert tuple(out.shape) == (0, 128)
