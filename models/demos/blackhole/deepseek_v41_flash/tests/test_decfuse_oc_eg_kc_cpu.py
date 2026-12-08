# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU only (no device opened): the decode fusions DSV41_FUSE_OWNER_CMP / DSV41_FUSE_KEY_CHAIN / DSV41_FUSE_ENGRAM_GATE.

- every flag defaults off, and with a flag off the call site runs exactly the stock op sequence (ttnn replaced by a recorder);
- with a flag on the call site takes the fused builder, and the stock sequence again when the builder declines;
- the shape tables cover the served B=4 / 8 / 16 shapes at k = 3 / 5 and nothing else; tensors or flags the kernels do not reproduce
  are declined with a reason;
- CB budgets per core;
- byte-level Python mirrors of kernel addressing: the owner_cmp reader's compress-shift runs (oc16_reader.cpp), the norm exchange tiles of
  oc16 / kc (E2 @ Z' = S / W + eps in row 0, eps in rows 1..15), the Engram reader's x gather / selection / row-sum constants and the
  writer's row scatter (eg2_reader.cpp, eg2_writer.cpp), and the Engram weight constant vs the stock weight rows;
- the program descriptors of all three builders, run against a recording ttnn stand-in: core sets, runtime-argument counts against the
  indices the kernels read, CB / semaphore placement, defines and compute configs, for the fp32 forms and the exact forms
  (DSV41_FUSE_OWNER_CMP_EXACT / DSV41_FUSE_KEY_CHAIN_EXACT: the norm core of tt/fused_norm16.py), and the constants the kernels hard-code.
"""

import types

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import attention as AT
from models.demos.blackhole.deepseek_v41_flash.tt import fused_owner_cmp as FOC
from models.demos.blackhole.deepseek_v41_flash.tt import spec_attention as SA
from models.demos.blackhole.deepseek_v41_flash.tt import spec_paged as SP

SERVED_UN = [(u, n) for u in (1, 2, 4) for n in (4, 6)]  # B = 4 / 8 / 16 (users per mesh row) x k = 3 / 5 (n = k + 1)
SERVED_T = sorted({u * n for u, n in SERVED_UN})  # 4, 6, 8, 12, 16, 24


# ---------------------------------------------------------------------------------------------------------------------------------
# recorder
# ---------------------------------------------------------------------------------------------------------------------------------
class _T:
    """fake device tensor."""

    def __init__(self, calls, tag="t", shape=(1, 1, 8, 512), dtype=ttnn.bfloat16):
        self.calls, self.tag, self.shape, self.dtype = calls, tag, list(shape), dtype

    def __getitem__(self, idx):
        self.calls.append("slice")
        return _T(self.calls, "slice")


class _Rec(types.SimpleNamespace):
    """ttnn stand-in: every callable records its name and returns a fake tensor; constants / enums / classes stay real."""

    def __init__(self, calls, real):
        super().__init__()
        object.__setattr__(self, "_calls", calls)
        object.__setattr__(self, "_real", real)

    def __getattr__(self, name):
        real = object.__getattribute__(self, "_real")
        v = getattr(real, name, None)
        if v is not None and not callable(v) or isinstance(v, type):
            return v
        calls = object.__getattribute__(self, "_calls")

        def f(*a, **k):
            calls.append(name)
            return _T(calls, name)

        return f


class _Stop(Exception):
    pass


class _G:
    """fake tensor for the shape checks."""

    def __init__(self, shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mc=ttnn.DRAM_MEMORY_CONFIG):
        self.shape, self.dtype, self.layout, self._mc = list(shape), dtype, layout, mc

    def memory_config(self):
        return self._mc


def _sharded_mc():
    return ttnn.create_sharded_memory_config(
        shape=(32, 512),
        core_grid=ttnn.CoreGrid(y=1, x=1),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


# ---------------------------------------------------------------------------------------------------------------------------------
# tile byte layout (32 x 32 tile = 4 faces of 16 x 16, row-major inside a face)
# ---------------------------------------------------------------------------------------------------------------------------------
def frow(r, fc):
    """oc16_reader.cpp / eg2_reader.cpp ``frow``: byte offset of (row r, face column fc) in an fp32 tile."""
    return (((r >> 4) * 2 + fc) * 256 + (r & 15) * 16) * 4


def b16_off(r, c):
    """eg2_reader.cpp ``b16_off``: byte offset of (r, c) in a bf16 tile."""
    return (((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15)) * 2


def tile_bytes(m):
    """32 x 32 float32 matrix -> the 4096 tile bytes."""
    b = bytearray(4096)
    v = memoryview(b).cast("f")
    for r in range(32):
        for c in range(32):
            v[(((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15))] = float(m[r][c])
    return b


def tile_matrix(b):
    v = memoryview(bytes(b)).cast("f")
    return torch.tensor(
        [[v[(((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15))] for c in range(32)] for r in range(32)],
        dtype=torch.float32,
    )


def u32_tile_matrix(words):
    """a tile given as 1024 uint32 words (the kernels' volatile uint32 views) -> 32 x 32 float32."""
    b = torch.tensor(words, dtype=torch.int64).to(torch.int32).numpy().tobytes()
    return tile_matrix(b)


def f32_bits(v):
    import struct

    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


# ==== owner_cmp ==================================================================================================================
def test_owner_cmp_flag_default_off(monkeypatch):
    monkeypatch.delenv("DSV41_FUSE_OWNER_CMP", raising=False)
    assert not FOC.enabled()
    monkeypatch.setenv("DSV41_FUSE_OWNER_CMP", "1")
    assert FOC.enabled()


def _cmp_obj(calls, cls, U=2, n=4):
    o = object.__new__(cls)
    o.U, o.n, o.T, o.ratio, o.eps = U, n, U * n, 2, 1e-20
    o.prev_cs, o.c_norm, o.c_wcat, o.Pf = "prev_cs", "c_norm", "c_wcat", "Pf"
    o._lin = lambda x, w, name, **kw: (calls.append(f"lin {name}"), _T(calls, name))[1]
    return o


def _cmp_env(monkeypatch, calls):
    monkeypatch.delenv("DSV41_ROPE_ROWS_FUSED", raising=False)
    for mod in (SA, SP, AT):
        monkeypatch.setattr(mod, "ttnn", _Rec(calls, ttnn))
    cf = types.SimpleNamespace(
        enabled=lambda: True,
        ok=lambda *a: True,
        compress_shift=lambda *a: (calls.append("compress_shift"), _T(calls, "a"))[1],
    )
    monkeypatch.setattr(SA, "_CF", cf)


# the stock chain after the CP linear: shift, pool, typecast, norm (spec_attention.py _compress_block), the clone of _compress_keep_pre
# and the RoPE rows (attention.py _rope_rows): the 13 programs of TARGETS.md G3 / chains.md CMP_ROPE
STOCK_CMP = ["compress_shift", "subtract", "slice", "slice", "sigmoid", "slice", "addcmul", "typecast", "rms_norm"]
STOCK_ROPE = ["multiply", "lin SW", "addcmul"]


def test_owner_cmp_call_site_flag_off(monkeypatch):
    monkeypatch.delenv("DSV41_FUSE_OWNER_CMP", raising=False)
    calls = []
    _cmp_env(monkeypatch, calls)
    monkeypatch.setattr(FOC, "owner_cmp", lambda *a, **k: pytest.fail("fused path called with the flag off"))
    o = _cmp_obj(calls, SP.SpecPagedCompressedAttention)
    st = {"Cg": "Cg", "Sg": "Sg"}
    o._compress_keep_pre(_T(calls), st)
    assert calls == ["lin CP"] + STOCK_CMP + ["clone"] + STOCK_ROPE, calls
    assert o._lat_pre is not None and o._lat_pre.tag == "clone"
    calls.clear()
    o2 = _cmp_obj(calls, SA.SpecCompressedAttention)  # owner without the keep-pre wrapper
    o2._rope_rows = lambda lat, c, s, name="SW": (calls.append("rope_rows"), _T(calls))[1]
    o2._compress_block(_T(calls), st)
    assert calls == ["lin CP"] + STOCK_CMP + ["rope_rows"], calls


def test_owner_cmp_call_site_flag_on(monkeypatch):
    monkeypatch.setenv("DSV41_FUSE_OWNER_CMP", "1")
    calls = []
    _cmp_env(monkeypatch, calls)
    seen = {}
    pre, rope = _T(calls, "pre"), _T(calls, "rope")

    def fused(cs, prev_cs, gamma, Cg, Sg, Pf, U, n, eps):
        seen.update(cs=cs, args=(prev_cs, gamma, Cg, Sg, Pf, U, n, eps))
        calls.append("fused")
        return pre, rope

    monkeypatch.setattr(FOC, "owner_cmp", fused)
    o = _cmp_obj(calls, SP.SpecPagedCompressedAttention, U=4, n=6)
    st = {"Cg": "Cg", "Sg": "Sg"}
    assert o._compress_keep_pre(_T(calls), st) is rope
    assert calls == ["lin CP", "fused"], calls
    assert seen["args"] == ("prev_cs", "c_norm", "Cg", "Sg", "Pf", 4, 6, 1e-20)
    assert (
        o._lat_pre is pre and o.cs_block is seen["cs"] and o._cs_tile is True
    )  # commit_select takes the TILE cs block
    assert "_rope_rows" not in o.__dict__  # the keep-pre wrapper is removed again
    calls.clear()
    monkeypatch.setattr(FOC, "owner_cmp", lambda *a: (calls.append("declined"), None)[1])  # not covered: stock chain
    o._compress_keep_pre(_T(calls), st)
    assert calls == ["lin CP", "declined"] + STOCK_CMP + ["clone"] + STOCK_ROPE, calls


def _oc_tensors(U, n, **over):
    T = U * n
    t = dict(
        cs=_G([1, 1, T, 1024], ttnn.float32),
        prev_cs=_G([1, 1, U, 1024], ttnn.float32),
        gamma=_G([1, 1, 1, 512]),
        Cg=_G([1, 1, T, 512]),
        Sg=_G([1, 1, T, 512]),
        Pf=_G([1, 1, 512, 512]),
    )
    t.update(over)
    return t


def test_owner_cmp_shape_table(monkeypatch):
    for k in (
        "DSV41_ROPE_ROWS_FUSED",
        "DSV41_ATTN_LIN_LOFI",
        "DSV41_ATTN_LIN_HIFI2",
        "DSV41_ATTN_LIN_FID",
        "DSV41_ATTN_LIN_FP32",
    ):
        monkeypatch.delenv(k, raising=False)
    assert FOC.SUPPORTED == frozenset(SERVED_UN)
    for U, n in SERVED_UN:
        assert FOC.reason(**_oc_tensors(U, n), U=U, n=n) is None, (U, n)
    for U, n in ((1, 1), (2, 1), (1, 2), (2, 3), (4, 5), (8, 4), (4, 8)):
        assert "not a ttsim-verified shape" in FOC.reason(**_oc_tensors(U, n), U=U, n=n), (U, n)


def test_owner_cmp_declines(monkeypatch):
    for k in (
        "DSV41_ROPE_ROWS_FUSED",
        "DSV41_ATTN_LIN_LOFI",
        "DSV41_ATTN_LIN_HIFI2",
        "DSV41_ATTN_LIN_FID",
        "DSV41_ATTN_LIN_FP32",
    ):
        monkeypatch.delenv(k, raising=False)
    U, n = 2, 6
    bad = [
        dict(cs=_G([1, 1, 12, 1024], ttnn.bfloat16)),
        dict(cs=_G([1, 1, 12, 1024], ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)),
        dict(cs=_G([1, 1, 12, 1024], ttnn.float32, mc=_sharded_mc())),
        dict(prev_cs=_G([1, 1, 4, 1024], ttnn.float32)),
        dict(gamma=_G([1, 1, 1, 512], ttnn.float32)),
        dict(gamma=_G([1, 1, 16, 32], layout=ttnn.ROW_MAJOR_LAYOUT)),
        dict(Cg=_G([1, 12, 1, 512])),
        dict(Sg=_G([1, 1, 12, 512], ttnn.bfloat8_b)),
        dict(Pf=_G([1, 1, 64, 64])),
    ]
    for over in bad:
        assert FOC.reason(**_oc_tensors(U, n, **over), U=U, n=n) is not None, over
    good = _oc_tensors(U, n)
    for env, val in (
        ("DSV41_ROPE_ROWS_FUSED", "1"),
        ("DSV41_ATTN_LIN_LOFI", "1"),
        ("DSV41_ATTN_LIN_LOFI", "fp32"),
        ("DSV41_ATTN_LIN_HIFI2", "1"),
        ("DSV41_ATTN_LIN_FID", "HiFi2"),
        ("DSV41_ATTN_LIN_FP32", "0"),
    ):
        monkeypatch.setenv(env, val)
        assert FOC.reason(**good, U=U, n=n) is not None, env
        monkeypatch.delenv(env)
    monkeypatch.setenv("DSV41_ATTN_LIN_LOFI", "1")
    monkeypatch.setenv(
        "DSV41_ATTN_LIN_LOFI_OPS", "QKV+QB"
    )  # LoFi on other projections only: the RoPE linear is unchanged
    assert FOC.reason(**good, U=U, n=n) is None


def test_owner_cmp_cb_plan():
    plan = FOC.cb_plan()
    assert len({i for i, *_ in plan}) == len(plan) and all(i < FOC.NUM_CBS for i, *_ in plan)
    assert FOC.cb_bytes() == 52 * 1024


def _oc_reader_shift(cs_tile, prev_tile, U, N):
    """oc16_reader.cpp, the tile of `a` for one tile column h: prev rows (64 B DRAM reads), zero rows >= T, local runs out of the cs tile."""
    T = U * N
    dst = bytearray(b"\xff" * 4096)  # NaN garbage: every byte must be written
    for u in range(U):
        for fc in range(2):
            dst[frow(u * N, fc) : frow(u * N, fc) + 64] = prev_tile[frow(u, fc) : frow(u, fc) + 64]

    def zero(addr, n):
        dst[addr : addr + n] = bytes(n)

    if T < 16:
        for fc in range(2):
            zero(frow(T, fc), (16 - T) * 64)
        zero(2 * 1024, 2 * 1024)
    elif T < 32:
        for fc in range(2):
            zero(frow(T, fc), (32 - T) * 64)
    for u in range(U):
        s, e = u * N, u * N + N - 1
        while s < e:
            stop = (e if e < 15 else 15) if s < 15 else (16 if s == 15 else e)
            for fc in range(2):
                n = (stop - s) * 64
                dst[frow(s + 1, fc) : frow(s + 1, fc) + n] = cs_tile[frow(s, fc) : frow(s, fc) + n]
            s = stop
    return dst


@pytest.mark.parametrize("U,n", SERVED_UN)
def test_owner_cmp_reader_shift_mirror(U, n):
    """the reader's shifted block equals cmp_fuse.compress_shift: a[u*n + j] = prev_cs[u] (j = 0) | cs[u*n + j - 1], rows >= T = 0."""
    T = U * n
    g = torch.Generator().manual_seed(U * 10 + n)
    cs = torch.randn(32, 32, generator=g)
    cs[T:] = float("nan")  # padding rows of cs are never read
    prev = torch.randn(32, 32, generator=g)
    prev[U:] = float("nan")
    got = tile_matrix(_oc_reader_shift(tile_bytes(cs), tile_bytes(prev), U, n))
    want = torch.zeros(32, 32)
    for u in range(U):
        want[u * n] = prev[u]
        want[u * n + 1 : (u + 1) * n] = cs[u * n : (u + 1) * n - 1]
    assert torch.equal(got, want), (U, n)


def _exchange(W, NC, T, partials, eps, kc):
    """E2 (reader) @ Z' (writer) of oc16 (W = 512, NC = 16) / kc (W = 128, NC = 4), float64; partials [NC, 32] (row j = core j's sums)."""
    inv_w = f32_bits(1.0 / W)
    e = [0] * 1024  # page 1 of CB_E (reader: e[1024 + ...])
    for c in range(16):
        e[c] = inv_w
        e[256 + c] = inv_w
    for r in range(1, 16):
        e[256 + r * 16] = inv_w
    E2 = u32_tile_matrix(e).double()
    z = bytearray(b"\xff" * 4096)  # the CB page as the writer finds it
    zero_from = 1024 if T <= 16 else 2048
    z[zero_from:] = bytes(4096 - zero_from)
    if kc:  # kc_writer.cpp: rows NC..15 of the partial faces (no core writes them)
        for f in range(1 if T <= 16 else 2):
            z[f * 1024 + NC * 64 : f * 1024 + 1024] = bytes(1024 - NC * 64)
    zv = memoryview(z).cast("I")
    for c in range(16):
        zv[512 + c] = f32_bits(eps * W)
        zv[768 + c] = f32_bits(eps * W)
    part = [tile_bytes([list(map(float, partials[j]))] + [[0.0] * 32] * 31) for j in range(NC)]
    for j in range(NC):  # row 0 of core j's partial tile -> row j of Z' (face 0; face 1 only when T > 16)
        z[j * 64 : j * 64 + 64] = part[j][0:64]
        if T > 16:
            z[1024 + j * 64 : 1024 + j * 64 + 64] = part[j][1024 : 1024 + 64]
    Z = tile_matrix(z).double()
    return E2 @ Z


@pytest.mark.parametrize("T", SERVED_T)
@pytest.mark.parametrize("W,NC,kc", [(512, 16, False), (128, 4, True)])
def test_norm_exchange_mirror(T, W, NC, kc):
    g = torch.Generator().manual_seed(T + W)
    p = torch.rand(NC, 32, generator=g, dtype=torch.float32) * 10
    eps = 1e-6
    R = _exchange(W, NC, T, p, eps, kc)
    S = p.double()[:, : (16 if T <= 16 else 32)].sum(0)
    cols = S.shape[0]
    assert torch.allclose(R[0, :cols], S / W + eps, rtol=1e-6)  # row 0: S / W + eps for every real row
    assert torch.allclose(
        R[1:16, :cols], torch.full((15, cols), eps, dtype=torch.float64), rtol=1e-5
    )  # finite rsqrt there
    assert torch.isfinite(R[:16]).all()


# ==== key_chain ==================================================================================================================
from models.demos.blackhole.deepseek_v41_flash.tt import fused_key_chain as FKC  # noqa: E402

STOCK_KEY = ["linear", "typecast", "rms_norm", "multiply", "matmul", "addcmul"]  # spec_paged.py append_key_block


def test_key_chain_flag_default_off(monkeypatch):
    monkeypatch.delenv("DSV41_FUSE_KEY_CHAIN", raising=False)
    assert not FKC.enabled()
    monkeypatch.setenv("DSV41_FUSE_KEY_CHAIN", "1")
    assert FKC.enabled()


def _idx_obj(U=2, n=6):
    o = object.__new__(SP.SpecIndexer)
    o.T, o.n, o.R = U, n, U * n
    o.wk, o.ckc, o.k_norm_w, o.k_eps, o.P, o.cs = "wk", "ckc", "k_norm_w", 1e-20, "P", False

    def stop(*a, **k):
        raise _Stop

    o._fp4_fused_rows = o._fp4_blocks = stop  # the code after the key chain (fp4 + cache writes) is not under test
    return o


def _run_key(o, calls):
    with pytest.raises(_Stop):  # allow-pytest.raises: the stub ends the call right after the key chain
        o.append_key_block(_T(calls, "lat_pre", shape=(1, 1, o.R, 512)), {"iCg": "iCg", "iSg": "iSg"})


def test_key_chain_call_site_flag_off(monkeypatch):
    monkeypatch.delenv("DSV41_FUSE_KEY_CHAIN", raising=False)
    monkeypatch.delenv("DSV41_OL_KEYROWS", raising=False)
    calls = []
    monkeypatch.setattr(SP, "ttnn", _Rec(calls, ttnn))
    monkeypatch.setattr(FKC, "key_chain", lambda *a, **k: pytest.fail("fused path called with the flag off"))
    _run_key(_idx_obj(), calls)
    assert calls[: len(STOCK_KEY)] == STOCK_KEY, calls


def test_key_chain_call_site_flag_on(monkeypatch):
    monkeypatch.setenv("DSV41_FUSE_KEY_CHAIN", "1")
    monkeypatch.delenv("DSV41_OL_KEYROWS", raising=False)
    calls, seen = [], {}
    monkeypatch.setattr(SP, "ttnn", _Rec(calls, ttnn))

    def fused(lat_pre, wk, gamma, iCg, iSg, P, eps):
        seen["args"] = (lat_pre.tag, wk, gamma, iCg, iSg, P, eps)
        calls.append("fused")
        return _T(calls, "k")

    monkeypatch.setattr(FKC, "key_chain", fused)
    _run_key(_idx_obj(), calls)
    assert calls[0] == "fused" and not {"linear", "rms_norm", "matmul", "addcmul"} & set(calls), calls
    assert seen["args"] == ("lat_pre", "wk", "k_norm_w", "iCg", "iSg", "P", 1e-20)
    calls.clear()
    monkeypatch.setattr(FKC, "key_chain", lambda *a: (calls.append("declined"), None)[1])
    _run_key(_idx_obj(), calls)
    assert calls[: 1 + len(STOCK_KEY)] == ["declined"] + STOCK_KEY, calls


def _kc_tensors(R, **over):
    t = dict(
        lat_pre=_G([1, 1, R, 512]),
        wk=_G([1, 1, 512, 128]),
        gamma=_G([1, 1, 1, 128]),
        iCg=_G([1, 1, R, 128]),
        iSg=_G([1, 1, R, 128]),
        P=_G([1, 1, 128, 128]),
    )
    t.update(over)
    return t


def test_key_chain_shape_table():
    assert FKC.SUPPORTED == frozenset(SERVED_T)
    for R in SERVED_T:
        assert FKC.reason(**_kc_tensors(R)) is None, R
    for R in (1, 2, 3, 5, 7, 10, 20, 32, 48):
        assert "not a ttsim-verified shape" in FKC.reason(**_kc_tensors(R)), R
    for over in (
        dict(lat_pre=_G([1, 1, 8, 512], ttnn.float32)),
        dict(lat_pre=_G([1, 1, 8, 512], mc=_sharded_mc())),
        dict(wk=_G([1, 1, 512, 128], ttnn.bfloat8_b)),
        dict(gamma=_G([1, 1, 4, 32], layout=ttnn.ROW_MAJOR_LAYOUT)),
        dict(iCg=_G([8, 1, 1, 128])),
        dict(iSg=_G([1, 1, 8, 512])),
        dict(P=_G([1, 1, 512, 512])),
    ):
        assert FKC.reason(**_kc_tensors(8, **over)) is not None, over


def test_key_chain_cb_plan():
    plan = FKC.cb_plan()
    assert len({i for i, *_ in plan}) == len(plan) and all(i < FKC.NUM_CBS for i, *_ in plan)
    assert FKC.cb_bytes() == 98 * 1024  # the case's plan: 64 KiB linear operands + 34 KiB


# ==== engram_gate ================================================================================================================
from models.demos.blackhole.deepseek_v41_flash.tt import engram as EN  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt import fused_engram_gate as FEG  # noqa: E402


def test_engram_gate_flag_default_off(monkeypatch):
    monkeypatch.delenv("DSV41_FUSE_ENGRAM_GATE", raising=False)
    monkeypatch.delenv("DSV41_FUSE_ENGRAM_GATE_CORES", raising=False)
    assert not FEG.enabled() and FEG.n_cores() == 32
    monkeypatch.setenv("DSV41_FUSE_ENGRAM_GATE", "1")
    assert FEG.enabled()


def _eng_obj(calls):
    o = object.__new__(EN.DSV41DeviceEngram)
    o.hc, o.dim, o.eps, o.mesh_config, o.wkv_T, o.ckc = 4, 5120, 1e-6, None, "wkv", "ckc"
    o._gate_matmul = lambda x, kv: (calls.append("gate_matmul"), _T(calls, "stock"))[1]
    return o


def test_engram_call_site_flag_off(monkeypatch):
    monkeypatch.delenv("DSV41_FUSE_ENGRAM_GATE", raising=False)
    calls = []
    monkeypatch.setattr(EN, "ttnn", _Rec(calls, ttnn))
    monkeypatch.setattr(FEG, "gate", lambda *a, **k: pytest.fail("fused path called with the flag off"))
    out = _eng_obj(calls).forward_v2(_T(calls, "x", shape=(8, 1, 4, 5120)), _T(calls, "rows", shape=(1, 1, 8, 6144)))
    assert calls == ["matmul", "gate_matmul"] and out.tag == "stock", calls


def test_engram_call_site_flag_on(monkeypatch):
    monkeypatch.setenv("DSV41_FUSE_ENGRAM_GATE", "1")
    calls, seen = [], {}
    monkeypatch.setattr(EN, "ttnn", _Rec(calls, ttnn))
    o = _eng_obj(calls)

    def fused(eng, x, kv):
        seen.update(eng=eng, x=x.tag, kv=kv.tag)
        calls.append("fused")
        return _T(calls, "fused_out")

    monkeypatch.setattr(FEG, "gate", fused)
    out = o.forward_v2(_T(calls, "x", shape=(8, 1, 4, 5120)), _T(calls, "rows", shape=(1, 1, 8, 6144)))
    assert calls == ["matmul", "fused"] and out.tag == "fused_out" and seen == dict(eng=o, x="x", kv="matmul"), calls
    calls.clear()
    monkeypatch.setattr(FEG, "gate", lambda *a: (calls.append("declined"), None)[1])
    out = o.forward_v2(_T(calls, "x", shape=(8, 1, 4, 5120)), _T(calls, "rows", shape=(1, 1, 8, 6144)))
    assert calls == ["matmul", "declined", "gate_matmul"] and out.tag == "stock", calls


class _Dev:
    def __init__(self, gx=11, gy=10):
        self.g = types.SimpleNamespace(x=gx, y=gy)

    def compute_with_storage_grid_size(self):
        return self.g


class _GE(_G):
    def __init__(self, shape, dtype, dev=None, **kw):
        super().__init__(shape, dtype, **kw)
        self._dev = dev or _Dev()

    def device(self):
        return self._dev


def test_engram_shape_table():
    assert {t for t, nc in FEG.SUPPORTED if nc == 32} == set(SERVED_T)
    x = lambda T, **kw: _GE([T, 1, 4, 5120], ttnn.float32, **kw)
    kv = lambda T, **kw: _GE([1, 1, T, 25600], ttnn.bfloat16, **kw)
    for T in SERVED_T:
        assert FEG.reason(x(T), kv(T), 32) is None, T
    assert FEG.reason(x(16), kv(16), 20) is None and FEG.reason(x(16), kv(16), 40) is None
    for T, nc in ((32, 32), (5, 32), (10, 32), (20, 32), (8, 40), (24, 20), (16, 16), (16, 80)):
        assert "not a ttsim-verified shape" in FEG.reason(x(T), kv(T), nc), (T, nc)
    assert FEG.reason(x(8), kv(12), 32) is not None  # kv rows != stream rows
    assert FEG.reason(_GE([8, 1, 4, 5120], ttnn.bfloat16), kv(8), 32) is not None
    assert FEG.reason(x(8), _GE([1, 1, 8, 25600], ttnn.bfloat8_b), 32) is not None
    assert FEG.reason(x(8, layout=ttnn.ROW_MAJOR_LAYOUT), kv(8), 32) is not None
    assert FEG.reason(x(8), kv(8, mc=_sharded_mc()), 32) is not None
    assert "grid" in FEG.reason(x(8, dev=_Dev(11, 7)), kv(8), 32)  # 4 x 8 block does not fit


def test_engram_cb_plan():
    # T = 24, NC = 32: the case's 414 KiB (X 60 + K 40 + W 20 + V 10 + SEL 30 + E 24 + KC 4 + VC 30 + P 60 + ACC 24 + Z' 72 + gate 32 + OUT 8)
    assert FEG.cb_bytes(24, 32) == 414 * 1024
    for T, nc in FEG.SUPPORTED:
        plan = FEG.cb_plan(T, nc)
        assert len({i for i, *_ in plan}) == len(plan) and all(i < FEG.NUM_CBS for i, *_ in plan)
        # served (32 cores): 254 / 334 / 414 KiB at T <= 8 / <= 16 / 24; the override shapes (16, 20) / (16, 40): 448 / 320 KiB (ttsim eg4 passed both)
        bound = {(16, 20): 448, (16, 40): 320}.get((T, nc), 254 if T <= 8 else 334 if T <= 16 else 414)
        assert FEG.cb_bytes(T, nc) == bound * 1024, (T, nc, FEG.cb_bytes(T, nc))


def test_engram_weight_constant(monkeypatch):
    """the [1,1,32,D] constant (row r = w'[r % 4]) holds, for every compact row r = 4 t' + i, the stock weight row of stream i
    (``_weight_rows(T)`` row 4 t + i = w'[i])."""
    got = {}

    def from_torch(t, **kw):
        got["t"] = t.clone()
        return "wcmp"

    monkeypatch.setattr(FEG.ttnn, "from_torch", from_torch)
    monkeypatch.setattr(FEG.ttnn, "ReplicateTensorToMesh", lambda md: None)
    eng = types.SimpleNamespace(md=None, _w_scaled_torch=torch.randn(4, 5120))
    assert FEG._wcmp(eng) == "wcmp" and FEG._wcmp(eng) == "wcmp"  # built once
    w = got["t"].reshape(32, 5120)
    for T in SERVED_T:
        stock = eng._w_scaled_torch.repeat(T, 1)  # [4T, D]
        for row in range(4 * T):
            assert torch.equal(w[row % 32], stock[row]), (T, row)


def test_engram_output_buffer(monkeypatch):
    made = []

    class Buf:
        def __init__(self, t):
            self.t, self.alive = t, True

        def is_allocated(self):
            return self.alive

    def from_torch(t, **kw):
        made.append(t)
        return Buf(t)

    monkeypatch.setattr(FEG.ttnn, "from_torch", from_torch)
    monkeypatch.setattr(FEG.ttnn, "ReplicateTensorToMesh", lambda md: None)
    eng = types.SimpleNamespace(md=None)
    b = FEG._out_buf(eng, 12)
    assert list(b.t.shape) == [12, 1, 4, 5120] and not b.t.any()  # zero padding rows
    assert FEG._out_buf(eng, 12) is b and len(made) == 1  # persistent per T
    assert FEG._out_buf(eng, 24) is not b
    b.alive = False
    assert FEG._out_buf(eng, 12) is not b and len(made) == 3  # freed by someone: re-created


@pytest.mark.parametrize("T", SERVED_T)
def test_engram_reader_layout_mirror(T):
    """eg2_reader.cpp: compact x tile (rt, d) row 4 t' + i = stream i of token 8 rt + t' (two 256 B reads per token from rows 0..3 of the
    stream tile), rows of tokens >= T zero; selection tiles pick key / value rows into the same compact rows; O_rt / E_rt carry ones in
    column / row rt. eg2_writer.cpp puts compact rows back as rows 0..3 of the stream tiles. Together: the stock compact [1,1,4T,D] layout.
    """
    g = torch.Generator().manual_seed(T)
    nrt = (T + 7) // 8
    xs = [
        torch.randn(32, 32, generator=g) for _ in range(T)
    ]  # stream tile (t, d) of one column d: rows 0..3 = the 4 streams
    for t in xs:
        t[4:] = float("nan")  # padding rows of the stream tiles are never read
    xb = [tile_bytes(t) for t in xs]
    kv_tok = torch.randn(T, 5, 32, generator=g)  # kv tiles K_i(d), V(d): row s = token s, one column block of 32
    for rt in range(nrt):
        tv = min(T - 8 * rt, 8)
        dst = bytearray(b"\xff" * 4096)
        for tp in range(tv):
            src = xb[8 * rt + tp]
            for fc in range(2):
                dst[frow(4 * tp, fc) : frow(4 * tp, fc) + 256] = src[frow(0, fc) : frow(0, fc) + 256]
        r0 = 4 * tv  # zero_rows(xb, 4 * tv)
        if r0 < 16:
            for fc in range(2):
                dst[frow(r0, fc) : frow(r0, fc) + (16 - r0) * 64] = bytes((16 - r0) * 64)
            dst[2048:4096] = bytes(2048)
        elif r0 < 32:
            for fc in range(2):
                dst[frow(r0, fc) : frow(r0, fc) + (32 - r0) * 64] = bytes((32 - r0) * 64)
        X = tile_matrix(dst)
        want = torch.zeros(32, 32)
        for r in range(32):
            tok = 8 * rt + r // 4
            if tok < T:
                want[r] = xs[tok][r % 4]
        assert torch.equal(X, want), (T, rt)
        # selection tiles (bf16 bits 0x3F80 at b16_off(r, s)) and the compact key / value rows they produce
        sel = [bytearray(2048) for _ in range(5)]
        for r in range(32):
            s = 8 * rt + r // 4
            if s < T:
                for b in (sel[r % 4], sel[4]):
                    b[b16_off(r, s) : b16_off(r, s) + 2] = (0x3F80).to_bytes(2, "little")

        def bf16_matrix(b):
            v = torch.frombuffer(bytearray(b), dtype=torch.int16).view(torch.bfloat16).float()
            return torch.stack(
                [
                    torch.stack([v[(((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15))] for c in range(32)])
                    for r in range(32)
                ]
            )

        Ki = [torch.zeros(32, 32) for _ in range(5)]
        for i in range(5):
            Ki[i][:T] = kv_tok[:, i]
        Kc = sum(bf16_matrix(sel[i]) @ Ki[i] for i in range(4))
        Vc = bf16_matrix(sel[4]) @ Ki[4]
        for r in range(32):
            tok = 8 * rt + r // 4
            wk = kv_tok[tok, r % 4] if tok < T else torch.zeros(32)
            wv = kv_tok[tok, 4] if tok < T else torch.zeros(32)
            assert torch.equal(Kc[r], wk) and torch.equal(Vc[r], wv), (T, rt, r)
        # O_rt: ones in column rt (row sums land in column rt); E_rt: ones in row rt (the root's sum of the Z' rows into row rt)
        o, e = [0] * 1024, [0] * 1024
        for c in range(16):
            o[c * 16 + rt] = o[512 + c * 16 + rt] = 0x3F800000
            e[rt * 16 + c] = e[256 + rt * 16 + c] = 0x3F800000
        O, E = u32_tile_matrix(o), u32_tile_matrix(e)
        assert torch.equal(O, torch.zeros(32, 32).index_fill_(1, torch.tensor([rt]), 1.0))
        assert torch.equal(E, torch.zeros(32, 32).index_fill_(0, torch.tensor([rt]), 1.0))
        # writer: compact rows 4 t'..4 t' + 3 -> rows 0..3 of stream tile (8 rt + t', d); the rest of that tile untouched
        out_tiles = {8 * rt + tp: bytearray(4096) for tp in range(tv)}  # the persistent zeroed buffer
        cb = tile_bytes(want)
        for tp in range(tv):
            for fc in range(2):
                out_tiles[8 * rt + tp][frow(0, fc) : frow(0, fc) + 256] = cb[frow(4 * tp, fc) : frow(4 * tp, fc) + 256]
        for tp in range(tv):
            m = tile_matrix(out_tiles[8 * rt + tp])
            assert torch.equal(m[:4], xs[8 * rt + tp][:4]) and not m[4:].any(), (T, rt, tp)


# ==== program descriptors (fake ttnn) ============================================================================================
# The builders run against a ttnn stand-in whose descriptor classes record their arguments: core sets, runtime-argument counts against
# the indices the kernels read, CB / semaphore placement, defines, compute configs, the exact forms' norm core, and the declines.
import os  # noqa: E402
import re  # noqa: E402
import struct  # noqa: E402

from models.demos.blackhole.deepseek_v41_flash.tt import fused_norm16 as FN16  # noqa: E402


def _bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


class _CC(tuple):
    """CoreCoord."""

    def __new__(cls, x, y):
        return super().__new__(cls, (int(x), int(y)))

    x = property(lambda s: s[0])
    y = property(lambda s: s[1])


def _cores_of(crs):
    """the logical cores of a fake CoreRangeSet (list of (start, end) pairs)."""
    return {(x, y) for a, b in crs for x in range(a.x, b.x + 1) for y in range(a.y, b.y + 1)}


class _RT(dict):
    """RuntimeArgs: rt[x][y] = [...]."""

    def __missing__(self, x):
        self[x] = {}
        return self[x]


class _FT:
    """fake device tensor for the builders."""

    _next = [0x1000]

    def __init__(self, shape, dtype, mesh=None):
        self.shape, self.dtype, self.layout, self.mesh = list(shape), dtype, ttnn.TILE_LAYOUT, mesh
        self.addr = _FT._next[0]
        _FT._next[0] += 0x1000

    def memory_config(self):
        return ttnn.DRAM_MEMORY_CONFIG

    def device(self):
        return self.mesh

    def buffer_address(self):
        return self.addr

    def is_allocated(self):
        return True


class _Mesh:
    def __init__(self, gx=11, gy=10):
        self.g = types.SimpleNamespace(x=gx, y=gy)

    def worker_core_from_logical_core(self, c):
        return _CC(c.x + 1 + (c.x >= 7), c.y + 2)  # BH-like translated coordinates (a gap after x = 7)

    def compute_with_storage_grid_size(self):
        return self.g


def _fake_ttnn(progs):
    ns = types.SimpleNamespace()
    for k in (
        "bfloat16",
        "float32",
        "TILE_LAYOUT",
        "DRAM_MEMORY_CONFIG",
        "MathFidelity",
        "UnpackToDestMode",
        "CoreType",
    ):
        setattr(ns, k, getattr(ttnn, k))
    rec = lambda **kw: types.SimpleNamespace(**kw)
    ns.CoreCoord = _CC
    ns.CoreRange = lambda a, b: (a, b)
    ns.CoreRangeSet = lambda rs: list(rs)
    ns.RuntimeArgs = _RT
    ns.KernelDescriptor = rec
    ns.KernelDescriptor.SourceType = types.SimpleNamespace(FILE_PATH="FILE_PATH")
    ns.ReaderConfigDescriptor = lambda: "reader"
    ns.WriterConfigDescriptor = lambda: "writer"
    ns.ComputeConfigDescriptor = lambda: types.SimpleNamespace()
    ns.CBFormatDescriptor = rec
    ns.CBDescriptor = rec
    ns.SemaphoreDescriptor = rec
    ns.ProgramDescriptor = rec
    ns.Shape = list
    ns.TensorAccessorArgs = lambda t: types.SimpleNamespace(get_compile_time_args=lambda: [2, 2048])
    ns.allocate_tensor_on_device = lambda shape, dtype, layout, mesh, mc: _FT(shape, dtype, mesh)
    ns.from_torch = lambda t, **kw: _FT(t.shape, kw.get("dtype"))
    ns.ReplicateTensorToMesh = lambda md: None
    ns.generic_op = lambda ts, prog: progs.append((ts, prog))
    return ns


def _patch(monkeypatch, *mods):
    progs = []
    fake = _fake_ttnn(progs)
    for m in mods:
        monkeypatch.setattr(m, "ttnn", fake)
    return progs


def _kernel_args_read(name):
    """the literal runtime-arg indices a kernel reads (get_arg_val<uint32_t>(N))."""
    src = open(os.path.join(FN16.KDIR, name)).read()
    return {int(i) for i in re.findall(r"get_arg_val<uint32_t>\((\d+)\)", src)}


def _kernels_by(prog):
    return {os.path.basename(k.kernel_source): k for k in prog.kernels}


def _check_cbs(prog, cores):
    idx = [cb.format_descriptors[0].buffer_index for cb in prog.cbs]
    assert len(set(idx)) == len(idx) and max(idx) < 32
    for cb in prog.cbs:
        assert _cores_of(cb.core_ranges) == cores


def _oc_inputs(mesh, U, n):
    T = U * n
    f32, b16 = ttnn.float32, ttnn.bfloat16
    return (
        _FT((1, 1, T, 1024), f32, mesh),
        _FT((1, 1, U, 1024), f32, mesh),
        _FT((1, 1, 1, 512), b16, mesh),
        _FT((1, 1, T, 512), b16, mesh),
        _FT((1, 1, T, 512), b16, mesh),
        _FT((1, 1, 512, 512), b16, mesh),
    )


@pytest.mark.parametrize("x_mode", [False, True])
def test_owner_cmp_descriptors(monkeypatch, x_mode):
    monkeypatch.delenv("DSV41_ROPE_ROWS_FUSED", raising=False)
    monkeypatch.setenv("DSV41_FUSE_OWNER_CMP_EXACT", "1" if x_mode else "0")
    progs = _patch(monkeypatch, FOC, FN16)
    mesh = _Mesh()
    ins = _oc_inputs(mesh, 2, 6)
    res = FOC.owner_cmp(*ins, 2, 6, 1e-20)
    assert res is not None and len(progs) == 1
    ts, prog = progs[0]
    assert ts[:6] == list(ins) and ts[6:] == list(res)
    block = {(x, y) for x in range(4) for y in range(4)}
    norm = {FN16.NORM_CORE}
    ks = _kernels_by(prog)
    assert set(ks) == {"oc16_reader.cpp", "oc16_writer.cpp", "oc16_compute.cpp"} | (
        {"nrm16_reader.cpp", "nrm16_writer.cpp", "nrm16_compute.cpp"} if x_mode else set()
    )
    for name, k in ks.items():
        assert os.path.exists(k.kernel_source), name
        if name.startswith("oc16"):
            assert _cores_of(k.core_ranges) == block
            assert k.defines == ([("OC_EXACT", "1")] if x_mode else [])
            assert set(k.runtime_args.keys()) == {0, 1, 2, 3}
        else:
            assert _cores_of(k.core_ranges) == norm and k.defines == []
    phys = [mesh.worker_core_from_logical_core(_CC(j % 4, j // 4)) for j in range(16)]
    for j in range(16):
        x, y = j % 4, j // 4
        rd, wr = ks["oc16_reader.cpp"].runtime_args[x][y], ks["oc16_writer.cpp"].runtime_args[x][y]
        assert rd == [t.addr for t in ins] + [j] and max(_kernel_args_read("oc16_reader.cpp")) == len(rd) - 1
        assert wr[:3] == [res[0].addr, res[1].addr, j] and wr[7:39] == [v for p in phys for v in p]
        assert len(wr) == 7 + 32 + (2 if x_mode else 0)
        if x_mode:
            assert wr[39:] == list(mesh.worker_core_from_logical_core(_CC(*FN16.NORM_CORE)))
        assert ks["oc16_compute.cpp"].runtime_args[x][y] == [j]
    _check_cbs(prog, block | norm if x_mode else block)
    sems = {s.id: _cores_of(s.core_ranges) for s in prog.semaphores}
    assert sems == ({0: block, 1: block | norm, 2: block | norm} if x_mode else {0: block})
    cfg = ks["oc16_compute.cpp"].config
    assert cfg.fp32_dest_acc_en and not cfg.math_approx_mode and cfg.math_fidelity == ttnn.MathFidelity.HiFi4
    if x_mode:
        nx, ny = FN16.NORM_CORE
        nr, nw, nc = (ks[f"nrm16_{k}.cpp"] for k in ("reader", "writer", "compute"))
        assert nr.runtime_args[nx][ny] == [ins[2].addr] and nr.compile_time_args == [16, _bits(1e-20), 2, 2048]
        assert nw.runtime_args[nx][ny] == [v for p in phys for v in p] and nw.compile_time_args == [16, FOC.C_LAT]
        assert nc.compile_time_args == [16, _bits(1 / 512)]
        assert not nc.config.fp32_dest_acc_en and nc.config.math_approx_mode  # the stock rms_norm compute config
        assert nc.config.math_fidelity == ttnn.MathFidelity.HiFi4
        assert all(m == ttnn.UnpackToDestMode.Default for m in nc.config.unpack_to_dest_mode)
        assert max(_kernel_args_read("nrm16_reader.cpp")) == 0


def test_owner_cmp_exact_hash_and_grid(monkeypatch):
    monkeypatch.delenv("DSV41_ROPE_ROWS_FUSED", raising=False)
    progs = _patch(monkeypatch, FOC, FN16)
    mesh = _Mesh()
    for v in ("0", "1"):
        monkeypatch.setenv("DSV41_FUSE_OWNER_CMP_EXACT", v)
        FOC.owner_cmp(*_oc_inputs(mesh, 4, 4), 4, 4, 1e-20)
    assert progs[0][1].custom_program_hash != progs[1][1].custom_program_hash
    assert progs[0][1].custom_program_hash >> 40 == FOC._TAG
    small = _Mesh(gx=4)  # no column 4: no norm core
    assert FOC.owner_cmp(*_oc_inputs(small, 4, 4), 4, 4, 1e-20) is None and len(progs) == 2
    monkeypatch.setenv("DSV41_FUSE_OWNER_CMP_EXACT", "0")
    assert FOC.owner_cmp(*_oc_inputs(small, 4, 4), 4, 4, 1e-20) is not None  # the fp32 form needs only the 4 x 4 block


def test_exact_flags_default_off(monkeypatch):
    for k in ("DSV41_FUSE_OWNER_CMP_EXACT", "DSV41_FUSE_KEY_CHAIN_EXACT"):
        monkeypatch.delenv(k, raising=False)
    assert not FOC.exact() and not FKC.exact()
    monkeypatch.setenv("DSV41_FUSE_OWNER_CMP_EXACT", "1")
    monkeypatch.setenv("DSV41_FUSE_KEY_CHAIN_EXACT", "1")
    assert FOC.exact() and FKC.exact()


def _kc_inputs(mesh, R):
    b16 = ttnn.bfloat16
    return (
        _FT((1, 1, R, 512), b16, mesh),
        _FT((1, 1, 512, 128), b16, mesh),
        _FT((1, 1, 1, 128), b16, mesh),
        _FT((1, 1, R, 128), b16, mesh),
        _FT((1, 1, R, 128), b16, mesh),
        _FT((1, 1, 128, 128), b16, mesh),
    )


@pytest.mark.parametrize("x_mode", [False, True])
def test_key_chain_descriptors(monkeypatch, x_mode):
    monkeypatch.setenv("DSV41_FUSE_KEY_CHAIN_EXACT", "1" if x_mode else "0")
    progs = _patch(monkeypatch, FKC, FN16)
    mesh = _Mesh()
    ins = _kc_inputs(mesh, 12)
    out = FKC.key_chain(*ins, 1e-20)
    assert out is not None and len(progs) == 1
    ts, prog = progs[0]
    assert ts == list(ins) + [out]
    block, norm = {(j, 0) for j in range(4)}, {FN16.NORM_CORE}
    ks = _kernels_by(prog)
    assert len(ks) == (6 if x_mode else 3)
    phys = [mesh.worker_core_from_logical_core(_CC(j, 0)) for j in range(4)]
    for j in range(4):
        rd, wr = ks["kc_reader.cpp"].runtime_args[j][0], ks["kc_writer.cpp"].runtime_args[j][0]
        assert rd == [t.addr for t in ins] + [j] and max(_kernel_args_read("kc_reader.cpp")) == len(rd) - 1
        assert len(wr) == 7 + 8 + (2 if x_mode else 0) and wr[7:15] == [v for p in phys for v in p]
    for name in ("kc_reader.cpp", "kc_writer.cpp", "kc_compute.cpp"):
        assert ks[name].defines == ([("KC_EXACT", "1")] if x_mode else [])
        assert _cores_of(ks[name].core_ranges) == block
    _check_cbs(prog, block | norm if x_mode else block)
    if x_mode:
        nx, ny = FN16.NORM_CORE
        assert ks["nrm16_writer.cpp"].runtime_args[nx][ny] == [v for p in phys for v in p]
        assert ks["nrm16_writer.cpp"].compile_time_args == [4, FKC.C_LAT]
        assert ks["nrm16_compute.cpp"].compile_time_args == [4, _bits(1 / 128)]
        assert {s.id for s in prog.semaphores} == {0, 1, 2}
    small = FKC.key_chain(
        *_kc_inputs(_Mesh(gx=4), 12), 1e-20
    )  # no column 4: the exact form declines, the fp32 form does not
    assert (small is None) == x_mode


def test_engram_descriptors(monkeypatch):
    monkeypatch.delenv("DSV41_FUSE_ENGRAM_GATE_CORES", raising=False)
    progs = _patch(monkeypatch, FEG)
    mesh = _Mesh()
    T = 12
    x = _FT((T, 1, 4, 5120), ttnn.float32, mesh)
    kv = _FT((1, 1, T, 25600), ttnn.bfloat16, mesh)
    eng = types.SimpleNamespace(md=mesh, eps=1e-6, _w_scaled_torch=torch.ones(4, 5120))
    out = FEG.gate(eng, x, kv)
    assert out is not None and len(progs) == 1
    ts, prog = progs[0]
    assert ts[0] is x and ts[1] is kv and ts[3] is out and ts[2] is eng._eg_wcmp
    block = {(c % 4, c // 4) for c in range(32)}
    ks = _kernels_by(prog)
    dpc = 160 // 32
    p0 = mesh.worker_core_from_logical_core(_CC(0, 0))
    for c in range(32):
        cx, cy = c % 4, c // 4
        rd, wr = ks["eg2_reader.cpp"].runtime_args[cx][cy], ks["eg2_writer.cpp"].runtime_args[cx][cy]
        assert rd == [x.addr, kv.addr, ts[2].addr, c * dpc, int(c == 0)]
        assert wr[:6] == [out.addr, c * dpc, c, p0.x, p0.y, int(c == 0)]
        assert ks["eg2_compute.cpp"].runtime_args[cx][cy] == [int(c == 0)]
    for name, k in ks.items():
        assert max(_kernel_args_read(name)) == len(next(iter(k.runtime_args[0].values()))) - 1, name
        assert _cores_of(k.core_ranges) == block
    _check_cbs(prog, block)
    assert {s.id for s in prog.semaphores} == {0, 1}
    assert ks["eg2_compute.cpp"].compile_time_args == [T, dpc, 32, _bits(1 / 5120), _bits(1e-6), _bits(1e-6)]


def test_norm16_kernel_constants():
    """the CB indices / semaphore ids hard-coded in nrm16_*.cpp and in the OC_EXACT / KC_EXACT paths match tt/fused_norm16.py and the
    sources' lat CB."""
    want = {
        "N_X": FN16.N_X,
        "N_SC": FN16.N_SC,
        "N_EPS": FN16.N_EPS,
        "N_G": FN16.N_G,
        "N_SQ": FN16.N_SQ,
        "N_E2": FN16.N_E2,
        "N_EP": FN16.N_EP,
        "N_F": FN16.N_F,
        "N_O": FN16.N_O,
        "SEM_X": FN16.SEM_X,
        "SEM_LAT": FN16.SEM_LAT,
        "CB_LAT": FOC.C_LAT,
        "CB_X": FOC.C_X,
    }
    assert FKC.C_LAT == FOC.C_LAT and FKC.C_X == FOC.C_X
    seen = set()
    for name in ("nrm16_reader.cpp", "nrm16_compute.cpp", "nrm16_writer.cpp", "oc16_writer.cpp", "kc_writer.cpp"):
        src = open(os.path.join(FN16.KDIR, name)).read()
        for k, v in re.findall(r"\b(N_[A-Z0-9]+|SEM_X|SEM_LAT|CB_LAT|CB_X) = (\d+)", src):
            assert int(v) == want[k], (name, k, v)
            seen.add(k)
    assert seen == set(want)
    for name, flag in (
        ("oc16_compute.cpp", "OC_EXACT"),
        ("oc16_writer.cpp", "OC_EXACT"),
        ("kc_compute.cpp", "KC_EXACT"),
        ("kc_writer.cpp", "KC_EXACT"),
    ):
        assert f"#ifdef {flag}" in open(os.path.join(FN16.KDIR, name)).read(), name
    assert FN16.cb_bytes(16) == 110 * 1024 and FN16.cb_bytes(4) == 38 * 1024
