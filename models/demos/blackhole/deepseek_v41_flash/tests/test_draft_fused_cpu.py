# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU only (no device opened): the drafter fusions of tt/draft_fused.py (DSV41_DRAFT_*).

- every flag defaults off, and with the flags off ``DraftAttention.forward`` runs exactly the stock op sequence
  (ttnn replaced by a recorder); with a flag on the call site takes the fused program;
- the rotation chosen by ``post_concat_tiles`` is the branch the stock ``_finish`` takes, for every served T_d and the env switches;
- host plans: the post glue writes every (head, user, column tile) row piece of the [1,1,32,nh*512] output exactly once; a Python mirror of
  draft_kernels/dpost_pass.cpp + the rope cores reproduces ``nlp_concat_heads_decode`` of the rows;
- Python mirrors of draft_kernels/kvw.cpp, rope_rows.cpp and draft_state.cpp (integer maths of the positions, ring slots and mask rows) against
  the stock formulas (fp32 / bf16 integer-valued arithmetic, table lookups); ``DraftState.build_both`` dispatches to ``draft_state`` under
  DSV41_DRAFT_STATEFUSE only;
- a Python mirror of draft_kernels/argpack.cpp (chunk plan of ``argpack``, per-core scan with ttnn argmax's order policy, in-order core
  reduction, pair tile layout) equals torch.argmax / gather / pad / concat at the served U, including ties, signed zeros and -inf rows;
- the tile writes of pair_select's tile output and of draft_kernels/stream4.cpp equal a tilize of the rows; the row_norm core plan hands the
  reducer every tile of a segment in column order; DSV41_FUSE_TAIL_DRAFT_T adds the drafter's row counts to the fused tail;
- DraftGate.forward and DSparkDrafter._conf_quant take ``router_pre`` / ``conf_quant`` under their flags only.
"""

import struct
import types

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import attn_pre as AP
from models.demos.blackhole.deepseek_v41_flash.tt import draft_fused as DF
from models.demos.blackhole.deepseek_v41_flash.tt import mtp as MTP
from models.demos.blackhole.deepseek_v41_flash.tt import qk_norm as QKN

FLAGS = (
    "DSV41_DRAFT_QKPOST",
    "DSV41_DRAFT_POSTFUSE",
    "DSV41_DRAFT_ARGPACK",
    "DSV41_DRAFT_KVW",
    "DSV41_DRAFT_ROPEROWS",
    "DSV41_DRAFT_WMROWS",
    "DSV41_DRAFT_STATEFUSE",
    "DSV41_DRAFT_PAIRSEL_TILE",
    "DSV41_DRAFT_NORMS",
    "DSV41_DRAFT_STREAM4",
    "DSV41_DRAFT_MADD",
    "DSV41_DRAFT_CONFBF",
    "DSV41_DRAFT_ROUTER_PRE",
    "DSV41_DRAFT_CONFQ",
    "DSV41_FUSE_TAIL_DRAFT_T",
    "DSV41_HEAD_ARGPACK",
    "DSV41_SPEC_ACCEPT_FUSE",
    "DSV41_HEAD_STREAM4",
    "DSV41_HEAD_NORMAPPLY",
    "DSV41_HEAD_COLLTAIL",
)
SERVED_TD = (5, 10, 20)  # B=4 / 8 / 16: 5 draft rows per user, U = 1 / 2 / 4 users per mesh row
SERVED_U = (1, 2, 4)


def test_flags_default_off(monkeypatch):
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
        assert not DF.flag(f)
        monkeypatch.setenv(f, "1")
        assert DF.flag(f)


# ---------------------------------------------------------------------------------------------------------------------------------
# call sites with ttnn replaced by a recorder
# ---------------------------------------------------------------------------------------------------------------------------------
class _T:
    def __init__(self, calls, tag="t", layout=None):
        self.calls, self.tag = calls, tag
        self.layout = layout if layout is not None else ttnn.TILE_LAYOUT
        self.shape = [1, 1, 32, 512]


class _Rec(types.SimpleNamespace):
    def __init__(self, calls, real):
        super().__init__()
        object.__setattr__(self, "_calls", calls)
        object.__setattr__(self, "_real", real)

    def __getattr__(self, name):
        real = object.__getattribute__(self, "_real")
        v = getattr(real, name, None)
        calls = object.__getattribute__(self, "_calls")
        if name in ("experimental", "transformer"):
            return _Rec(calls, v)
        if v is not None and not callable(v) or isinstance(v, type):
            return v

        def f(*a, **k):
            calls.append(name)
            return _T(calls, name)

        return f


def _draft_attn(calls, T):
    a = object.__new__(MTP.DraftAttention)
    a.T, a.eps, a.scale, a._k_chunk = T, 1e-20, 1.0, 64
    a.qk_gamma, a.wqkv, a.wq_b, a.wo_a, a.wo_b = "g", "wqkv", "wq_b", "wo_a", "wo_b"
    a.blk_idx = ["i0", "i1", "i2", "i3", "i4"]
    a.cache, a.pt, a.sinks, a._ucfg, a.ckc_sdpa, a._skin, a.Pf = "cache", "pt", "sinks", "ucfg", None, None, "Pf"
    a.U = T // MTP.BLOCK
    a.mesh_config = types.SimpleNamespace(allreduce=lambda p, ccl, axis: (calls.append("allreduce"), _T(calls))[1])
    a.ccl = None
    a._sdpa_cfg = lambda k: None
    a._lin = lambda x, w, name, **kw: (calls.append(f"lin {name}"), _T(calls))[1]
    a._qkv = lambda x, st: (calls.append("stock _qkv"), (_T(calls), _T(calls), _T(calls)))[1]
    a._finish = lambda o, st: (calls.append("stock _finish"), _T(calls))[1]
    return a


@pytest.mark.parametrize("T", SERVED_TD)
def test_draft_attention_flags_off(monkeypatch, T):
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
    calls = []
    monkeypatch.setattr(MTP, "ttnn", _Rec(calls, ttnn))
    monkeypatch.setattr(DF, "post_concat_tiles", lambda *a, **k: pytest.fail("fused post with the flag off"))
    _draft_attn(calls, T).forward(_T(calls), {"mask": "m", "Ch": "c", "Sh": "s", "nSh": "ns"})
    assert calls == ["stock _qkv"] + ["paged_update_cache"] * 5 + [
        "deallocate",
        "deallocate",
        "paged_scaled_dot_product_attention_decode",
        "stock _finish",
    ], calls


@pytest.mark.parametrize("T", SERVED_TD)
def test_draft_attention_flags_on(monkeypatch, T):
    monkeypatch.setenv("DSV41_DRAFT_QKPOST", "1")
    monkeypatch.setenv("DSV41_DRAFT_POSTFUSE", "1")
    calls = []
    monkeypatch.setattr(MTP, "ttnn", _Rec(calls, ttnn))
    monkeypatch.setattr(QKN, "qk_norm", lambda y, g, T_, eps: (calls.append(f"qk_norm T={T_}"), (_T(calls), _T(calls)))[1])
    monkeypatch.setattr(AP, "qk_heads", lambda kv, q, c, s, T_: (calls.append(f"qk_heads T={T_} {c}{s}"), _T(calls))[1])
    monkeypatch.setattr(
        DF, "post_concat_tiles", lambda o, c, s, T_, nh: (calls.append(f"post T={T_} nh={nh} {c}{s}"), _T(calls))[1]
    )
    _draft_attn(calls, T).forward(_T(calls), {"mask": "m", "Ch": "c", "Sh": "s", "nSh": "ns"})
    assert calls == [
        "lin QKV",
        f"qk_norm T={T}",
        "deallocate",
        "lin QB",
        "deallocate",
        f"qk_heads T={T} cs",
        "deallocate",
        "deallocate",
        "to_memory_config",
    ] + ["paged_update_cache"] * 5 + [
        "deallocate",
        "paged_scaled_dot_product_attention_decode",
        f"post T={T} nh={MTP.NH} cns",
        "deallocate",
        "lin OA",
        "lin OB",
        "allreduce",
        "reshape",
    ], calls


@pytest.mark.parametrize("T", SERVED_TD)
def test_draft_attention_kvw(monkeypatch, T):
    """DSV41_DRAFT_KVW=1: one kv_rows_write (rows of user u = block rows i*U+u, the stock block-slot index tensors and page table) replaces
    the 5 paged_update_cache calls, and the front skips the height-sharded copy."""
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
    monkeypatch.setenv("DSV41_DRAFT_QKPOST", "1")
    monkeypatch.setenv("DSV41_DRAFT_KVW", "1")
    calls, seen = [], {}
    monkeypatch.setattr(MTP, "ttnn", _Rec(calls, ttnn))
    monkeypatch.setattr(QKN, "qk_norm", lambda y, g, T_, eps: (calls.append("qk_norm"), (_T(calls), _T(calls)))[1])
    monkeypatch.setattr(AP, "qk_heads", lambda kv, q, c, s, T_: (calls.append("qk_heads"), _T(calls))[1])

    def kvw(cache, src, idxs, pt, groups):
        calls.append("kv_rows_write")
        seen.update(cache=cache, idxs=idxs, pt=pt, groups=groups)

    monkeypatch.setattr(DF, "kv_rows_write", kvw)
    a = _draft_attn(calls, T)
    a.forward(_T(calls), {"mask": "m", "Ch": "c", "Sh": "s", "nSh": "ns"})
    assert "paged_update_cache" not in calls and "to_memory_config" not in calls, calls
    assert calls.count("kv_rows_write") == 1
    U = T // MTP.BLOCK
    assert seen["cache"] == "cache" and seen["pt"] == "pt" and seen["idxs"] == a.blk_idx
    assert seen["groups"] == [[i * U + u for i in range(MTP.BLOCK)] for u in range(U)]
    assert sorted(b for grp in seen["groups"] for b in grp) == list(range(T))


@pytest.mark.parametrize("T", SERVED_TD)
def test_postfuse_keeps_stock_skinny_and_fused_tail(monkeypatch, T):
    """with POSTFUSE on, the stock _finish still runs where it would not reach the plain wo_a / wo_b chain (skinny wo, fused tail)."""
    monkeypatch.setenv("DSV41_DRAFT_POSTFUSE", "1")
    monkeypatch.setattr(DF, "post_concat_tiles", lambda *a, **k: pytest.fail("fused post on a skinny / fused-tail call"))
    for skin, defer in ((True, False), (False, True)):
        calls = []
        monkeypatch.setattr(MTP, "ttnn", _Rec(calls, ttnn))
        monkeypatch.setenv("DSV41_SKINNY_WOAB", "1" if skin else "0")
        a = _draft_attn(calls, T)
        a._skin, a._ft_defer = ("skin" if skin else None), defer
        if skin and T > 16:
            continue  # _skin_on is False above T = 16: the fused post is allowed
        a.forward(_T(calls), {"mask": "m", "Ch": "c", "Sh": "s", "nSh": "ns"})
        assert calls[-1] == "stock _finish", calls


@pytest.mark.parametrize("T", (5, 6, 7, 8, 10, 12, 16, 20, 24))
def test_post_rotation_matches_stock_branch(monkeypatch, T):
    """the stock ``DraftAttention._finish`` (ttnn and attn_fused.rope_inplace recorded) rotates with rope_inplace exactly where
    ``unfused_rotation`` is False, for the env switches that pick its branch."""
    from models.demos.blackhole.deepseek_v41_flash.tt import attention as ATT
    from models.demos.blackhole.deepseek_v41_flash.tt import attn_fused as AF
    from models.demos.blackhole.deepseek_v41_flash.tt import spec_attention as SA

    envs = (
        {},
        {"DSV41_ATTN_FUSED_ROPE": "0"},
        {"DSV41_SPEC_FINISH_FUSED_ROPE": "1"},
        {"DSV41_SPEC_FINISH_FUSED_ROPE": "1", "DSV41_ATTN_POSTFUSE": "1"},
    )
    for env in envs:
        for k in ("DSV41_ATTN_FUSED_ROPE", "DSV41_SPEC_FINISH_FUSED_ROPE", "DSV41_ATTN_POSTFUSE", "DSV41_SKINNY_WOAB"):
            monkeypatch.delenv(k, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        calls = []
        for mod in (ATT, SA):
            monkeypatch.setattr(mod, "ttnn", _Rec(calls, ttnn))
        monkeypatch.setattr(AF, "rope_inplace", lambda *a, **k: (calls.append("rope_inplace"), _T(calls))[1])
        a = _draft_attn(calls, T)
        del a._finish  # the class method: _PagedMixin._finish -> DSV41Attention._finish
        MTP.DraftAttention._finish(a, _T(calls), {"Ch": "c", "Sh": "s", "nSh": "ns"})
        fused = "rope_inplace" in calls
        assert fused != ("addcmul" in calls), calls
        assert DF.unfused_rotation(T) == (not fused), (T, env, calls)


# ---------------------------------------------------------------------------------------------------------------------------------
# post glue: host plan + Python mirror of the kernels' addressing
# ---------------------------------------------------------------------------------------------------------------------------------
def _post_plan(T, grid=(13, 10)):
    allc = [(cx, cy) for cy in range(grid[1]) for cx in range(grid[0])]
    units = 14 * T
    npass = min(units, len(allc) - 2 * T)
    base, rem = units // npass, units % npass
    plan, u0 = [], 0
    for i in range(npass):
        cnt = base + (1 if i < rem else 0)
        plan.append((u0, cnt))
        u0 += cnt
    return plan


@pytest.mark.parametrize("T", SERVED_TD)
def test_post_glue_mirror(T):
    nh = MTP.NH
    g = torch.Generator().manual_seed(T)
    o = torch.randn(T, 32, 512, generator=g)  # SDPA output rows (user t, head row h), TILE [1,T,32,512]
    out = torch.full((32, nh * 512), float("nan"))
    hits = torch.zeros(32, nh * 512, dtype=torch.int32)
    # pass cores: unit u = t * 14 + k, tile (t, k) row h -> output tile (h, k) row t
    for u0, cnt in _post_plan(T):
        for u in range(u0, u0 + cnt):
            t, k = divmod(u, 14)
            for h in range(nh):
                out[t, h * 512 + k * 32 : h * 512 + (k + 1) * 32] = o[t, h, k * 32 : (k + 1) * 32]
                hits[t, h * 512 + k * 32 : h * 512 + (k + 1) * 32] += 1
    # rope cores w = 2 t + j: tile (t, 14 + j) -> rows h of output tiles (h, 14 + j), row t (rotation itself: post_compute.cpp)
    for w in range(2 * T):
        t, j = w >> 1, w & 1
        k = 14 + j
        for h in range(nh):
            out[t, h * 512 + k * 32 : h * 512 + (k + 1) * 32] = o[t, h, k * 32 : (k + 1) * 32]
            hits[t, h * 512 + k * 32 : h * 512 + (k + 1) * 32] += 1
    assert torch.equal(hits[:T], torch.ones(T, nh * 512, dtype=torch.int32))
    assert int(hits[T:].sum()) == 0
    ref = o[:, :nh, :].reshape(T, nh * 512)  # nlp_concat_heads_decode: row t = heads of user t concatenated
    assert torch.equal(out[:T], ref)


def test_post_pass_face_offsets():
    """dpost_pass.cpp: row h of a bf16 tile = 32 B at ((h >> 4) << 10) + ((h & 15) << 5) (cols 0..15) and +512 (cols 16..31)."""
    tile = torch.arange(32 * 32, dtype=torch.int32).reshape(32, 32)
    faces = torch.cat([tile[:16, :16].reshape(-1), tile[:16, 16:].reshape(-1), tile[16:, :16].reshape(-1), tile[16:, 16:].reshape(-1)])
    for h in range(32):
        off = ((h >> 4) << 10) + ((h & 15) << 5)  # bytes, 2 B per element
        lo = faces[off // 2 : off // 2 + 16]
        hi = faces[(off + 512) // 2 : (off + 512) // 2 + 16]
        assert torch.equal(torch.cat([lo, hi]), tile[h])


# ---------------------------------------------------------------------------------------------------------------------------------
# argpack: chunk plan + kernel mirror
# ---------------------------------------------------------------------------------------------------------------------------------
NEG_INF = 0xFF800000


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _f32_greater(a, b):  # tt_metal/hw/inc/api/numeric/float32.h float32_greater
    nan = lambda v: (v & 0x7F800000) == 0x7F800000 and (v & 0x007FFFFF) != 0
    if nan(a) or nan(b):
        return False
    if (a & 0x7FFFFFFF) == 0 and (b & 0x7FFFFFFF) == 0:
        return False
    if (a ^ b) & 0x80000000:
        return (a & 0x80000000) == 0
    return a < b if a & 0x80000000 else a > b


def _argmax_greater(a, b):  # argmax_common.hpp argmax_float32_greater
    nan = lambda v: (v & 0x7F800000) == 0x7F800000 and (v & 0x007FFFFF) != 0
    if nan(a) or nan(b):
        return nan(a) and not nan(b)
    return _f32_greater(a, b)


def _u32_to_f32_bits(v):
    if v == 0:
        return 0
    e = v.bit_length() - 1
    return ((127 + e) << 23) | ((v << (23 - e)) & 0x7FFFFF)


def _argpack_plan(U, V, ncores=130, max_per_row=64):
    C = max(1, min(max_per_row, ncores // U))
    per_core = -(-V // C)
    L = -(-per_core // 16) * 16
    C = -(-V // L)
    return C, L


def _argpack_mirror(lg_bits, U, V):
    """lg_bits [U, V] int64 (fp32 bit patterns) -> pair tile [32, 64] as fp32 bit patterns."""
    C, L = _argpack_plan(U, V)
    out = torch.zeros(32, 64, dtype=torch.int64)
    for u in range(U):
        parts = []
        for c in range(C):
            e0 = c * L
            n = min(L, V - e0)
            mv, mi = NEG_INF, 0
            for i in range(n):
                x = int(lg_bits[u, e0 + i])
                if _argmax_greater(x, mv):
                    mv, mi = x, e0 + i
            parts.append((mv, mi))
        bv, bi = NEG_INF, 0
        for pv, pi in parts:
            if _argmax_greater(pv, bv):
                bv, bi = pv, pi
        out[u, 0] = bv
        out[u, 32] = _u32_to_f32_bits(bi)
    return out


def _stock_pair(lg, U):
    """sample_pair_rm(tile_pairs=True) before the all-gather, in torch: argmax (first index), gather, pad / typecast / concat."""
    idx = torch.argmax(lg, dim=-1, keepdim=True)
    mx = torch.gather(lg, -1, idx)
    both = torch.zeros(32, 64)
    both[:U, 0] = mx[:, 0]
    both[:U, 32] = idx[:, 0].float()
    return both.view(torch.int32).to(torch.int64) & 0xFFFFFFFF


@pytest.mark.parametrize("U", SERVED_U)
def test_argpack_plan_covers_rows(U):
    V = 16160
    C, L = _argpack_plan(U, V)
    assert U * C <= 130 and L % 16 == 0 and (C - 1) * L < V <= C * L


@pytest.mark.parametrize("U", SERVED_U)
@pytest.mark.parametrize("case", ["random", "ties", "zeros", "neg_inf", "chunk_edge"])
def test_argpack_mirror_matches_stock(U, case):
    V = 16160
    g = torch.Generator().manual_seed(U * 7 + len(case))
    lg = torch.randn(U, V, generator=g) * 4
    C, L = _argpack_plan(U, V)
    if case == "ties":
        lg[:, [5, 4000, 9999, V - 1]] = 100.0  # equal maxima in different chunks: the first index wins
    elif case == "zeros":
        lg = -torch.rand(U, V, generator=g) - 1
        lg[:, 300] = -0.0
        lg[:, 301] = 0.0
        lg[:, L + 3] = 0.0  # +0 and -0 compare equal: index 300
    elif case == "neg_inf":
        lg[:] = float("-inf")  # nothing is greater than the initial -inf: index 0
    elif case == "chunk_edge":
        lg[:, L - 1] = 50.0
        lg[:, L] = 50.0
        lg[:, V - 1] = 49.0
    bits = lg.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    got = _argpack_mirror(bits, U, V)
    assert torch.equal(got, _stock_pair(lg, U)), case


# ---------------------------------------------------------------------------------------------------------------------------------
# kv_rows_write: Python mirror of draft_kernels/kvw.cpp addressing against sequential paged_update_cache semantics
# ---------------------------------------------------------------------------------------------------------------------------------
def _tile_bytes_view(cache):
    """logical cache [NB,1,BS,512] -> {tile id: 32x32 tile} in the TILE page order of an interleaved [NB,1,BS,512] tensor."""
    NB, _, BS, D = cache.shape
    tiles = {}
    for nb in range(NB):
        for tr in range(BS // 32):
            for k in range(D // 32):
                tiles[(nb * (BS // 32) + tr) * 16 + k] = cache[nb, 0, tr * 32 : (tr + 1) * 32, k * 32 : (k + 1) * 32].clone()
    return tiles


def _faces_row_write(tile, off_bytes, piece):
    """write a 16-element piece at a byte offset of a bf16 tile stored as 4 faces of 16 x 16 (the kernel's 32 B writes)."""
    e = off_bytes // 2
    face, within = divmod(e, 256)
    r, c = divmod(within, 16)
    fr, fc = divmod(face, 2)
    tile[fr * 16 + r, fc * 16 + c : fc * 16 + c + 16] = piece


@pytest.mark.parametrize("kind,U,n", [("draft", 1, 5), ("draft", 2, 5), ("draft", 4, 5), ("main", 2, 4), ("main", 4, 6), ("main", 1, 6)])
def test_kvw_mirror_matches_paged_update_cache(kind, U, n):
    BS, D = MTP.L_D, 512
    g = torch.Generator().manual_seed(U * 10 + n)
    if kind == "draft":
        T = MTP.BLOCK * U
        pt = torch.arange(U).repeat(MTP.BLOCK).reshape(T, 1)
        idxs = []
        for i in range(MTP.BLOCK):
            v = torch.full((T,), -1)
            v[i * U : (i + 1) * U] = MTP.RING + i
            idxs.append(v)
        groups = [[i * U + u for i in range(MTP.BLOCK)] for u in range(U)]
    else:
        T = U * n
        pt = torch.arange(U).repeat_interleave(n).reshape(T, 1)
        pos = torch.randint(0, 1 << 20, (U,), generator=g).repeat_interleave(n) + torch.arange(n).repeat(U)
        idxs = [torch.where(torch.arange(T) % n == j, pos % MTP.RING, torch.full((T,), -1)) for j in range(n)]
        groups = [[u * n + j for j in range(n)] for u in range(U)]
    cache = torch.randn(U, 1, BS, D, generator=g)
    rows = torch.randn(T, D, generator=g)  # row 0 of tile row b of src
    # stock: call by call, row b -> cache[pt[b][v // BS], 0, v % BS]
    ref = cache.clone()
    for v in idxs:
        for b in range(T):
            if int(v[b]) == -1:
                continue
            ref[int(pt[b, int(v[b]) // BS]), 0, int(v[b]) % BS] = rows[b]
    # kernel: per group, calls in order, rows ascending; 2 x 16-element pieces per column tile at the row's face offsets
    tiles = _tile_bytes_view(cache)
    for grp in groups:
        for v in idxs:
            for b in sorted(grp):
                if int(v[b]) == -1:
                    continue
                blk, r = int(pt[b, int(v[b]) // BS]), int(v[b]) % BS
                tile0 = (blk * (BS // 32) + (r >> 5)) * 16
                rr = r & 31
                off = ((rr >> 4) << 10) + ((rr & 15) << 5)
                for k in range(16):
                    _faces_row_write(tiles[tile0 + k], off, rows[b, k * 32 : k * 32 + 16])
                    _faces_row_write(tiles[tile0 + k], off + 512, rows[b, k * 32 + 16 : k * 32 + 32])
    assert all(torch.equal(tiles[t], ref_t) for t, ref_t in _tile_bytes_view(ref).items())


# ---------------------------------------------------------------------------------------------------------------------------------
# rope_rows: Python mirror of draft_kernels/rope_rows.cpp (tile images per user) against concat + zero-pad tilize + neg, every zero
# stored as +0.0 (the packer writes a zero as +0.0, so the stock neg leaves +0.0 where Sh is zero)
# ---------------------------------------------------------------------------------------------------------------------------------
def _plus_zero(bits):
    """int16 bf16 bit patterns: a zero of either sign -> +0.0."""
    return torch.where((bits & 0x7FFF) == 0, torch.zeros_like(bits), bits)


def _tile_image(row512_bits, pad_bits):
    """[512] int16 row 0 + a pad value -> 16 tiles [32, 32] int16 (logical element order)."""
    tiles = torch.full((16, 32, 32), pad_bits, dtype=torch.int16)
    tiles[:, 0, :] = row512_bits.reshape(16, 32)
    return tiles


def _rope_rows_kernel_image(cos64, sin64):
    """the words rope_rows.cpp writes for one user, as logical tiles (cos64 / sin64: [64] bf16 bit patterns as int16)."""
    C = torch.zeros(16, 32, 32, dtype=torch.int16)
    C[:14, 0, :] = 0x3F80
    S = torch.zeros(16, 32, 32, dtype=torch.int16)
    N = torch.zeros(16, 32, 32, dtype=torch.int16)
    for j in range(2):
        C[14 + j, 0, :] = _plus_zero(cos64[32 * j : 32 * j + 32])
        S[14 + j, 0, :] = _plus_zero(sin64[32 * j : 32 * j + 32])
        N[14 + j, 0, :] = _plus_zero(sin64[32 * j : 32 * j + 32] ^ -0x8000)
    return C, S, N


def test_rope_rows_mirror_matches_stock():
    g = torch.Generator().manual_seed(7)
    for _ in range(20):
        ang = torch.rand(64, generator=g) * 100
        cos64 = torch.cos(ang).to(torch.bfloat16)
        sin64 = torch.sin(ang).to(torch.bfloat16)
        sin64[3], sin64[40], cos64[7] = 0.0, -0.0, -0.0
        full_c = torch.cat([torch.ones(448, dtype=torch.bfloat16), cos64])
        full_s = torch.cat([torch.zeros(448, dtype=torch.bfloat16), sin64])
        ref_c = _plus_zero(_tile_image(full_c.view(torch.int16), 0))
        ref_s = _plus_zero(_tile_image(full_s.view(torch.int16), 0))
        ref_n = _plus_zero((-_tile_image(full_s.view(torch.int16), 0).view(torch.bfloat16)).view(torch.int16))
        C, S, N = _rope_rows_kernel_image(cos64.view(torch.int16), sin64.view(torch.int16))
        assert torch.equal(C, ref_c) and torch.equal(S, ref_s) and torch.equal(N, ref_n)
        assert int((N == -0x8000).sum()) == 0  # no -0.0 left in nSh


# ---------------------------------------------------------------------------------------------------------------------------------
# draft_state: the integer maths of draft_kernels/draft_state.cpp against DraftState.build_both's stock formulas
# ---------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("U,n", [(1, 4), (1, 6), (2, 4), (2, 6), (4, 4), (4, 6)])
def test_draft_state_mirror_matches_stock(U, n):
    P = 4096
    Tv, Td = U * n, MTP.BLOCK * U
    g = torch.Generator().manual_seed(U * 10 + n)
    pos_v = torch.randint(0, P - 8, (Tv,), generator=g)
    f_rows = torch.randint(0, P - 8, (U,), generator=g).repeat(MTP.BLOCK)
    # stock: _draft_pos (fp32 add of the offset vector, typecast int32), _finish_verify (bf16 ring table, fp32 f1 * jmask - 1, typecast),
    # _finish_draft (mask table rows of f_rows, repeated over the heads)
    off_d = (torch.arange(Td) // U + 1).float()
    q_ref = (f_rows.float() + off_d).to(torch.int32)
    ring_tab = ((torch.arange(P) % MTP.RING).reshape(P, 1) * torch.ones(1, 32)).to(torch.bfloat16)
    slot = ring_tab[pos_v, 0].float()
    ring_ref = [((slot + 1.0) * (torch.arange(Tv) % n == j).float() - 1.0).to(torch.int32) for j in range(n)]
    mask_tab = MTP.draft_mask(P).to(torch.bfloat16)
    mask_ref = mask_tab[f_rows].reshape(Td, 1, 1, MTP.L_D).repeat(1, 1, MTP.NH, 1)
    # kernel: q = f + r / U + 1; ring_j[j][b] = pos % RING if b % n == j else -1 (0xFFFFFFFF); mask rows 0..NH-1 = table row f, +0.0 zeros
    q_k = torch.tensor([int(f_rows[r]) + r // U + 1 for r in range(Td)], dtype=torch.int32)
    ring_k = [
        torch.tensor([int(pos_v[b]) % MTP.RING if b % n == j else -1 for b in range(Tv)], dtype=torch.int32) for j in range(n)
    ]
    mask_k = _plus_zero(mask_tab[f_rows].view(torch.int16)).view(torch.bfloat16).reshape(Td, 1, 1, MTP.L_D).repeat(1, 1, MTP.NH, 1)
    assert torch.equal(q_k, q_ref)
    assert all(torch.equal(a, b) for a, b in zip(ring_k, ring_ref))
    assert torch.equal(mask_k.view(torch.int16), mask_ref.view(torch.int16))


def test_build_both_dispatch(monkeypatch):
    calls = []
    ds = object.__new__(MTP.DraftState)
    ds.U, ds.n, ds.T_v, ds.T_d = 2, 4, 8, 10
    ds.rope = types.SimpleNamespace(sharded=False, t={"C": "C", "S": "S"})
    ds.t = {"mask": "mask"}
    monkeypatch.setattr(DF, "draft_state", lambda *a: calls.append(a) or ("st_v", "st_d"))

    def stock(self, f):
        calls.append("stock")
        raise _Stop()

    monkeypatch.setattr(MTP.DraftState, "_draft_pos", stock)
    monkeypatch.setenv("DSV41_DRAFT_STATEFUSE", "1")
    assert ds.build_both("pos_v", "f_rows") == ("st_v", "st_d")
    assert calls == [("C", "S", "mask", "pos_v", "f_rows", 2, 4, MTP.NH, MTP.RING)]
    calls.clear()
    monkeypatch.setenv("DSV41_DRAFT_STATEFUSE", "0")
    with pytest.raises(_Stop):
        ds.build_both("pos_v", "f_rows")
    assert calls == ["stock"]
    calls.clear()
    ds.rope.sharded = True
    monkeypatch.setenv("DSV41_DRAFT_STATEFUSE", "1")
    with pytest.raises(_Stop):
        ds.build_both("pos_v", "f_rows")
    assert calls == ["stock"]


class _Stop(Exception):
    pass


# ---------------------------------------------------------------------------------------------------------------------------------
# pair_select tile_out: the row-piece writes of mhc_kernels/pair_select.cpp (TILE_OUT) against tilize of the row-major rows
# ---------------------------------------------------------------------------------------------------------------------------------
def _tile_bytes_zero(tile, off_bytes, nbytes):
    """zero a byte range of a bf16 tile stored as 4 faces of 16 x 16 (one contiguous write of the kernel)."""
    for e in range(off_bytes // 2, (off_bytes + nbytes) // 2):
        face, within = divmod(e, 256)
        r, c = divmod(within, 16)
        fr, fc = divmod(face, 2)
        tile[fr * 16 + r, fc * 16 + c] = 0


@pytest.mark.parametrize("U", (1, 2, 4, 9, 16, 17, 32))
def test_pairsel_tile_mirror(U):
    E = 256
    NT = E // 32
    g = torch.Generator().manual_seed(U)
    rows = torch.randn(U, E, generator=g).to(torch.bfloat16)
    rows[:, 5], rows[:, 6] = -0.0, 0.0
    ref = torch.zeros(32, E, dtype=torch.int16)  # tilize pads with zeros
    ref[:U] = _plus_zero(rows.view(torch.int16))
    tiles = [torch.full((32, 32), 0x7F7F, dtype=torch.int16) for _ in range(NT)]  # stale memory
    canon = _plus_zero(rows.view(torch.int16))
    for u in range(U):
        own = ((u >> 4) << 10) + ((u & 15) << 5)
        for c in range(NT):
            _faces_row_write(tiles[c], own, canon[u, 32 * c : 32 * c + 16])
            _faces_row_write(tiles[c], own + 512, canon[u, 32 * c + 16 : 32 * c + 32])
        for c in range(u, NT, U):
            for h in range(2):
                lo = min(max(U - 16 * h, 0), 16)
                if lo == 16:
                    continue
                for f in (2 * h, 2 * h + 1):
                    _tile_bytes_zero(tiles[c], f * 512 + lo * 32, (16 - lo) * 32)
    assert torch.equal(torch.cat(tiles, dim=1), ref)


# ---------------------------------------------------------------------------------------------------------------------------------
# stream4: the core plan and tile images of draft_kernels/stream4.cpp against tilize of 4 copies of the fp32 row
# ---------------------------------------------------------------------------------------------------------------------------------
def _stream4_mirror(tab_bits, ids, ncores, flush_denorm):
    """tab_bits int16 [V, 5120] (bf16 bits), ids [T] -> int32 [T, 32, 5120] (rows 0..31 of every tile row, logical column order)."""
    T, NCT = len(ids), 160
    cpr = min(ncores // T, NCT)
    nc = -(-NCT // cpr)
    cpr = -(-NCT // nc)
    assert T * cpr <= ncores
    out = torch.full((T, 32, 5120), 0x7F7F7F7F, dtype=torch.int32)  # stale memory
    written = torch.zeros(T, NCT, dtype=torch.int32)
    for t in range(T):
        for k in range(cpr):
            c0 = k * nc
            for j in range(min(nc, NCT - c0)):
                c = c0 + j
                w = tab_bits[ids[t], 32 * c : 32 * c + 32].to(torch.int32) & 0xFFFF
                v = w << 16
                mag = v & 0x7FFFFFFF
                zero = (mag == 0) | ((mag < 0x00800000) if flush_denorm else torch.zeros_like(mag, dtype=torch.bool))
                v = torch.where(zero, torch.zeros_like(v), v)
                img = torch.zeros(32, 32, dtype=torch.int32)
                img[:4] = v
                out[t, :, 32 * c : 32 * c + 32] = img
                written[t, c] += 1
    assert torch.equal(written, torch.ones_like(written))
    return out


@pytest.mark.parametrize("T", SERVED_TD)
@pytest.mark.parametrize("ncores", (110, 130))
def test_stream4_mirror(T, ncores):
    g = torch.Generator().manual_seed(T + ncores)
    V = 64
    tab = torch.randn(V, 5120, generator=g).to(torch.bfloat16)
    tab[:, 7] = -0.0
    ids = torch.randint(0, V, (T,), generator=g)
    got = _stream4_mirror(tab.view(torch.int16), ids, ncores, False)
    ref = torch.zeros(T, 32, 5120)
    ref[:, :4] = tab[ids].float()[:, None, :]
    refb = ref.view(torch.int32)
    refb = torch.where((refb & 0x7FFFFFFF) == 0, torch.zeros_like(refb), refb)  # tilize stores zeros as +0.0
    assert torch.equal(got, refb)


# ---------------------------------------------------------------------------------------------------------------------------------
# row_norm: core plan (every core's tiles, the reducer's SQALL slots in column order)
# ---------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("segs", ([(0, 160, 16)], [(0, 160, 20)], [(0, 16, 4), (16, 16, 4), (32, 16, 4)]))
def test_row_norm_plan(segs):
    k = 0
    for j0, n, c in segs:
        gpc = n // c
        assert gpc * c == n
        slots = {}
        for kl in range(c):
            first = j0 + kl * gpc  # rt_r[4]: the core's first column tile; it writes its squares to SQALL slot kl * gpc
            for g in range(gpc):
                slots[kl * gpc + g] = first + g
            k += 1
        assert [slots[i] for i in range(n)] == list(range(j0, j0 + n))  # the reducer's reduce_tile order = column order
    assert k == sum(c for _, _, c in segs)


def test_fuse_tail_drafter_rows(monkeypatch):
    from models.demos.blackhole.deepseek_v41_flash.tt import fuse_tail_ar as FT

    for f in ("DSV41_FUSE_TAIL_DRAFT_T", "DSV41_FUSE_TAIL_T24"):
        monkeypatch.delenv(f, raising=False)
    assert not {5, 10, 20} & set(FT.supported_T())
    monkeypatch.setenv("DSV41_FUSE_TAIL_DRAFT_T", "1")
    assert {5, 10} <= set(FT.supported_T()) and 20 not in FT.supported_T()


# ---------------------------------------------------------------------------------------------------------------------------------
# madd_argpack: the column plan (whole 32-column bias tiles per core, every column once, one staged fp32 tile per core)
# ---------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("U", SERVED_U)
@pytest.mark.parametrize("ncores", (110, 130))
def test_madd_plan(U, ncores):
    V = 16160
    C = max(1, min(64, ncores // U))
    L = -(-(-(-V // C)) // 32) * 32
    C = -(-V // L)
    assert L <= 1024 and L % 32 == 0 and U * C <= ncores
    seen = torch.zeros(V, dtype=torch.int32)
    for c in range(C):
        e0 = c * L
        n = min(L, V - e0)
        assert n > 0 and n % 32 == 0 and e0 % 32 == 0
        seen[e0 : e0 + n] += 1
    assert torch.equal(seen, torch.ones_like(seen))


@pytest.mark.parametrize("on", [False, True])
def test_router_pre_dispatch(monkeypatch, on):
    """DraftGate.forward takes ``router_pre`` for the two adds under DSV41_DRAFT_ROUTER_PRE only; everything else is the stock sequence."""
    from models.demos.blackhole.deepseek_v41_flash.tt import router_select as RS

    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
    if on:
        monkeypatch.setenv("DSV41_DRAFT_ROUTER_PRE", "1")
    monkeypatch.setenv("DSV41_DRAFT_ROUTER", "fused")
    calls = []
    monkeypatch.setattr(MTP, "ttnn", _Rec(calls, ttnn))
    monkeypatch.setattr(DF, "router_pre_ok", lambda *a: True)
    monkeypatch.setattr(DF, "router_pre", lambda lg, z, b, **kw: (calls.append(f"router_pre {kw}"), (_T(calls), _T(calls)))[1])
    monkeypatch.setattr(RS, "router_select", lambda *a: (calls.append("router_select"), ("w", "i"))[1])
    gte = object.__new__(MTP.DraftGate)
    gte.k, gte.E, gte.scale = 3, 128, 1.5
    gte._w, gte._bias, gte._zero, gte.ckc = "w", "b", "z", None
    x = _T(calls)
    x.shape = [1, 1, 10, 5120]
    assert gte.forward(x) == ("w", "i")
    mid = ["router_pre {'beta': 1.0, 'threshold': 20.0}", "deallocate"] if on else ["add", "deallocate", "add"]
    seq = [c for c in calls if c not in ("UnaryWithParam", "CoreGrid")]
    assert seq == ["matmul"] + mid + ["router_select", "deallocate", "deallocate"], calls


@pytest.mark.parametrize("on", [False, True])
def test_conf_quant_dispatch(monkeypatch, on):
    """_conf_quant takes ``conf_quant`` under DSV41_DRAFT_CONFQ only (the stock chain otherwise)."""
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
    if on:
        monkeypatch.setenv("DSV41_DRAFT_CONFQ", "1")
    calls = []
    monkeypatch.setattr(MTP, "ttnn", _Rec(calls, ttnn))
    monkeypatch.setattr(DF, "conf_quant_ok", lambda c, R: True)
    monkeypatch.setattr(DF, "conf_quant", lambda c, R, s: (calls.append(f"conf_quant {R} {s}"), "q")[1])
    cls = next(c for c in vars(MTP).values() if isinstance(c, type) and "_conf_quant" in vars(c))
    d = object.__new__(cls)
    d.T_d = 10
    d._conf_quant(_T(calls))
    want = ["conf_quant 10 65535.0"] if on else ["slice", "sigmoid", "multiply", "reshape", "to_layout", "typecast", "reshape"]
    assert calls == want, calls
