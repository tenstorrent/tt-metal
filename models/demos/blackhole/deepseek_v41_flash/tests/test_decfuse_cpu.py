# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU only (no device opened): the decode fusions DSV41_FUSE_SWIGLU_GLUE / DSV41_FUSE_STEP_STATE.

- both flags default off, and with a flag off the call site runs exactly the stock op sequence (ttnn replaced by a recorder);
- with a flag on the call site takes the fused builder (and the stock path when the builder declines);
- the host plans: every output tile / page is written by exactly one core; the SwiGLU reader addresses the two slices;
- a Python mirror of tt/decfuse_kernels/ss_build.cpp's page walk, fed by the module's output list and core split, reproduces the stock
  build's values bit for bit (torch reference of tt/paged_attention.py ``build`` with compact tables) for every layer kind and served T.
"""

import types

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import fused_step_state as FSS
from models.demos.blackhole.deepseek_v41_flash.tt import fused_swiglu_glue as FSG
from models.demos.blackhole.deepseek_v41_flash.tt import paged_attention as PA
from models.demos.blackhole.deepseek_v41_flash.tt import shared_expert_tp as SET

SERVED_T = (4, 6, 8, 12, 16, 24)  # B=4 / B=8 / B=16 at k=3 / k=5 (rows per mesh row = users per row x (k + 1))


def test_flags_default_off(monkeypatch):
    monkeypatch.delenv("DSV41_FUSE_SWIGLU_GLUE", raising=False)
    monkeypatch.delenv("DSV41_FUSE_STEP_STATE", raising=False)
    assert not FSG.enabled() and not FSS.enabled()
    monkeypatch.setenv("DSV41_FUSE_SWIGLU_GLUE", "1")
    monkeypatch.setenv("DSV41_FUSE_STEP_STATE", "1")
    assert FSG.enabled() and FSS.enabled()


# ---------------------------------------------------------------------------------------------------------------------------------
# call sites with ttnn replaced by a recorder
# ---------------------------------------------------------------------------------------------------------------------------------
class _T:
    """fake device tensor: slicing is recorded as one 'slice' call."""

    def __init__(self, calls, tag="t"):
        self.calls, self.tag = calls, tag
        self.shape = [1, 1, 16, 576]

    def __getitem__(self, idx):
        self.calls.append("slice")
        return _T(self.calls, "slice")


class _Rec(types.SimpleNamespace):
    def __init__(self, calls, real):
        super().__init__()
        object.__setattr__(self, "_calls", calls)
        object.__setattr__(self, "_real", real)

    def __getattr__(self, name):
        real = object.__getattribute__(self, "_real")
        v = getattr(real, name, None)
        if v is not None and not callable(v) or isinstance(v, type):
            return v  # constants / enums / classes stay real (dtype comparisons)
        calls = object.__getattribute__(self, "_calls")

        def f(*a, **k):
            calls.append(name)
            return _T(calls, name)

        return f


def _shared_tp_obj():
    o = object.__new__(SET.DSV41SharedExpertColTP)
    o.ic, o.limit = 288, 10.0
    o.act_a, o.act_b = ["a"], ["b"]
    o.mid_dtype, o.out_dtype = ttnn.bfloat16, ttnn.bfloat16
    o.ckc, o.pc1, o.pc2, o.w01, o.w2 = None, None, None, "w01", "w2"
    return o


def test_swiglu_call_site_flag_off(monkeypatch):
    monkeypatch.delenv("DSV41_FUSE_SWIGLU_GLUE", raising=False)
    calls = []
    monkeypatch.setattr(SET, "ttnn", _Rec(calls, ttnn))
    monkeypatch.setattr(FSG, "swiglu_glue", lambda *a, **k: pytest.fail("fused path called with the flag off"))
    _shared_tp_obj().forward(_T(calls))
    assert calls == ["linear", "slice", "slice", "multiply", "linear"], calls


def test_swiglu_call_site_flag_on(monkeypatch):
    monkeypatch.setenv("DSV41_FUSE_SWIGLU_GLUE", "1")
    calls = []
    monkeypatch.setattr(SET, "ttnn", _Rec(calls, ttnn))
    monkeypatch.setattr(FSG, "applies", lambda gu, ic, dt: ic == 288 and dt == ttnn.bfloat16)
    monkeypatch.setattr(
        FSG, "swiglu_glue", lambda gu, ic, limit: (calls.append(f"fused ic={ic} L={limit}"), _T(calls))[1]
    )
    _shared_tp_obj().forward(_T(calls))
    assert calls == ["linear", "fused ic=288 L=10.0", "linear"], calls
    calls.clear()
    monkeypatch.setattr(FSG, "applies", lambda gu, ic, dt: False)  # not covered: stock chain
    _shared_tp_obj().forward(_T(calls))
    assert calls == ["linear", "slice", "slice", "multiply", "linear"], calls


class _FakeRope:
    def __init__(self, calls):
        self.calls = calls

    def lookup(self, idxs):
        self.calls.append(f"lookup x{len(idxs)}")
        return [(_T(self.calls), _T(self.calls)) for _ in idxs]

    def full(self, name, row, shape):
        self.calls.append(f"full {name}")
        return _T(self.calls)


def _step_state_obj(calls, ratio, T=16, with_indexer=True, per_user_valid=True):
    o = object.__new__(PA.DSV41PagedStepState)
    o.T, o.ratio, o.with_indexer, o.per_user_valid = T, ratio, with_indexer and ratio > 0, per_user_valid
    o.rope, o.t = _FakeRope(calls), {}
    return o


STOCK_KEYS = {
    0: {"pos", "Ch", "Sh", "nSh"},
    2: {"pos", "Ch", "Sh", "nSh", "Cg", "Sg", "C", "S", "iCg", "iSg", "ent", "valid", "nvalid"},
}


@pytest.mark.parametrize("ratio", [0, 2])
def test_step_state_call_site_flag_off(monkeypatch, ratio):
    monkeypatch.delenv("DSV41_FUSE_STEP_STATE", raising=False)
    calls = []
    monkeypatch.setattr(PA, "ttnn", _Rec(calls, ttnn))
    monkeypatch.setattr(FSS, "build", lambda *a, **k: pytest.fail("fused path called with the flag off"))
    st = _step_state_obj(calls, ratio).build(_T(calls))
    assert set(st) == STOCK_KEYS[ratio]
    assert ("lookup x2" if ratio else "lookup x1") in calls and "neg" in calls


@pytest.mark.parametrize("ratio", [0, 2])
def test_step_state_call_site_flag_on(monkeypatch, ratio):
    monkeypatch.setenv("DSV41_FUSE_STEP_STATE", "1")
    calls = []
    monkeypatch.setattr(PA, "ttnn", _Rec(calls, ttnn))
    sentinel = {"pos": "p", "fused": True}
    monkeypatch.setattr(FSS, "build", lambda ss, pos: sentinel)
    assert _step_state_obj(calls, ratio).build(_T(calls)) is sentinel
    assert calls == []  # no stock op ran
    monkeypatch.setattr(FSS, "build", lambda ss, pos: None)  # declined: stock build
    st = _step_state_obj(calls, ratio).build(_T(calls))
    assert set(st) == STOCK_KEYS[ratio] and "neg" in calls


# ---------------------------------------------------------------------------------------------------------------------------------
# host plans
# ---------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("T", [1, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 33, 64])
def test_swiglu_plan(T):
    ic = 288
    half_w, n_out, per = FSG.plan(T, ic)
    assert half_w == 9 and n_out == -(-T // 32) * 9 and len(per) <= FSG.MAX_CORES
    covered = [o for s, n in per for o in range(s, s + n)]
    assert covered == list(range(n_out))
    # gu [.., T, 2*ic] TILE interleaved: tile (r, c) is page r * 2*half_w + c; g = columns 0..half_w-1, u = half_w..2*half_w-1
    gu_pages = torch.arange(-(-T // 32) * 2 * half_w).reshape(-1, 2 * half_w)
    g, u = gu_pages[:, :half_w].reshape(-1), gu_pages[:, half_w:].reshape(-1)
    for o in range(n_out):
        assert FSG.gate_tile(o, half_w) == int(g[o]) and FSG.gate_tile(o, half_w) + half_w == int(u[o])


def test_swiglu_applies_rejects():
    class G:
        def __init__(self, shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mc=ttnn.DRAM_MEMORY_CONFIG):
            self.shape, self.dtype, self.layout, self._mc = shape, dtype, layout, mc

        def memory_config(self):
            return self._mc

    assert FSG.applies(G([1, 1, 12, 576]), 288, ttnn.bfloat16)
    assert not FSG.applies(G([1, 1, 12, 576]), 288, ttnn.bfloat8_b)
    assert not FSG.applies(G([1, 1, 12, 576], dtype=ttnn.bfloat8_b), 288, ttnn.bfloat16)
    assert not FSG.applies(G([1, 1, 12, 512]), 288, ttnn.bfloat16)
    assert not FSG.applies(G([1, 1, 12, 576], mc=ttnn.L1_MEMORY_CONFIG), 288, ttnn.bfloat16)
    assert not FSG.applies(G([2, 1, 12, 576]), 288, ttnn.bfloat16)


@pytest.mark.parametrize("cores", [1, 16, 32, 64, 130])
def test_step_state_split(cores):
    for T in SERVED_T:
        outs = FSS.outputs(T, 2, True, True)
        total = sum(FSS.pages(k, T, wt) for _, k, wt, *_ in outs)
        per = FSS.split(total, cores)
        assert [g for f, c in per for g in range(f, f + c)] == list(range(total))
        assert all(c > 0 for _, c in per) and len(per) == min(cores, total)


def test_step_state_outputs_match_stock_keys():
    for r, wi, pv, keys in (
        (0, True, True, {"Ch", "Sh", "nSh"}),
        (1, False, False, {"Ch", "Sh", "nSh", "Cg", "Sg"}),
        (2, True, False, STOCK_KEYS[2] - {"pos", "nvalid"}),
        (2, True, True, STOCK_KEYS[2] - {"pos"}),
    ):
        assert {o[0] for o in FSS.outputs(16, r, wi, pv)} == keys
        for o in FSS.outputs(16, r, wi, pv):
            FSS.out_spec(16, o[0])  # every output has a spec


def test_step_state_fallback_reasons():
    class P:
        def __init__(self, shape, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, npages=1, mc=ttnn.DRAM_MEMORY_CONFIG):
            self.shape, self.dtype, self.layout, self._n, self._mc = shape, dtype, layout, npages, mc

        def memory_config(self):
            return self._mc

        def buffer_num_pages(self):
            return self._n

    tab = P([4096, 64], dtype=ttnn.bfloat16)
    ss = types.SimpleNamespace(T=16, ratio=2, rope=types.SimpleNamespace(sharded=False, t={"C": tab, "S": tab}))
    assert FSS._reason(ss, P([16])) is None
    assert "pages" in FSS._reason(ss, P([16], npages=16))
    assert "pages" in FSS._reason(ss, P([16], npages=4))
    assert "pos" in FSS._reason(ss, P([16, 1]))
    assert "DRAM" in FSS._reason(ss, P([16], mc=ttnn.L1_MEMORY_CONFIG))
    assert "SHARD" in FSS._reason(
        types.SimpleNamespace(T=16, ratio=2, rope=types.SimpleNamespace(sharded=True)), P([16])
    )
    assert "COMPACT" in FSS._reason(types.SimpleNamespace(T=16, ratio=2, rope=None), P([16]))
    assert "T=40" in FSS._reason(types.SimpleNamespace(T=40, ratio=2, rope=ss.rope), P([40]))


# ---------------------------------------------------------------------------------------------------------------------------------
# Python mirror of ss_build.cpp vs the stock build's values
# ---------------------------------------------------------------------------------------------------------------------------------
def _stock_ref(pos, C, S, T, r, with_indexer, per_user_valid):
    """torch values of DSV41PagedStepState.build with compact tables (rope_compact lookup + full; stock ttnn.neg: zero -> +0.0)."""
    p = pos.long()
    gi = torch.clamp(p + 1 - r, min=0) if r else p

    def full(tab, idx, width, const, neg=False):
        rows = tab[idx]
        if neg:
            rows = -rows
            rows = torch.where(rows == 0, torch.zeros_like(rows), rows)
        return torch.cat([torch.full((T, width - 64), const, dtype=torch.bfloat16), rows], dim=-1)

    st = {
        "Ch": full(C, p, 512, 1.0).reshape(1, T, 1, 512),
        "Sh": full(S, p, 512, 0.0).reshape(1, T, 1, 512),
        "nSh": full(S, p, 512, 0.0, neg=True).reshape(1, T, 1, 512),
    }
    if r:
        st["Cg"], st["Sg"] = full(C, gi, 512, 1.0).reshape(1, 1, T, 512), full(S, gi, 512, 0.0).reshape(1, 1, T, 512)
        if with_indexer:
            st["C"], st["S"] = full(C, p, 128, 1.0).reshape(T, 1, 1, 128), full(S, p, 128, 0.0).reshape(T, 1, 1, 128)
            st["iCg"], st["iSg"] = full(C, gi, 128, 1.0).reshape(1, 1, T, 128), full(S, gi, 128, 0.0).reshape(
                1, 1, T, 128
            )
            st["ent"] = torch.div(p, r, rounding_mode="floor").to(torch.int32)
            nu = torch.div(p + 1, r, rounding_mode="floor")
            st["valid"] = torch.clamp(nu.max(), min=512).reshape(1, 1, 1, 1).to(torch.int64)
            if per_user_valid:
                st["nvalid"] = nu.to(torch.float32).reshape(T, 1, 1, 1)
    return st


def _bf16_from_bits(b):
    return torch.tensor([b], dtype=torch.int16).view(torch.bfloat16)[0]


def _mirror(pos, C, S, T, r, with_indexer, per_user_valid, n_cores, prev=None):
    """ss_build.cpp's integer maths and page walk (per core: pages [first, first + count) of the module's output list).
    prev: the outputs of an earlier build (logical form) -> rope-only walk over them (DSV41_FUSE_STEP_STATE=2)."""
    log2r = {0: 0, 1: 0, 2: 1}[r]
    rope_only = prev is not None
    outs = FSS.outputs(T, r, with_indexer, per_user_valid)
    total = sum(FSS.pages(k, T, wt, rope_only) for _, k, wt, *_ in outs)
    per = FSS.split(total, n_cores)
    pl = [int(v) for v in pos]
    idx = pl
    gi = [((p + 1 - r) if p + 1 >= r else 0) if r else p for p in pl]
    ent = [p >> log2r for p in pl]
    nu = [(p + 1) >> log2r for p in pl]
    valid = max(max(nu), 512)
    tabs = (C, S)
    res = {}
    for name, kind, wt, *_ in outs:
        shp, dt, lay = FSS.out_spec(T, name)
        if rope_only:
            res[name] = prev[name].reshape(T, -1).clone() if kind in (FSS.K_ROPE_USER, FSS.K_ROPE_ROWS) else None
            if kind == FSS.K_NVALID:
                res[name] = torch.full((T,), float("nan"), dtype=torch.float32)
        elif kind in (FSS.K_ROPE_USER, FSS.K_ROPE_ROWS):
            res[name] = torch.full((T, wt * 32), float("nan"), dtype=torch.bfloat16)  # logical rows x width
        elif kind == FSS.K_NVALID:
            res[name] = torch.full((T,), float("nan"), dtype=torch.float32)
        else:
            res[name] = None
    written = [0] * total
    for first, count in per:
        g, done = 0, 0
        for name, kind, wt, cbits, table, neg, pset in outs:
            n = FSS.pages(kind, T, wt, rope_only)
            for q in range(n):
                if g < first or done >= count:
                    g += 1
                    continue
                written[g] += 1
                done += 1
                g += 1
                p = q
                if rope_only and kind == FSS.K_ROPE_USER:
                    p = (q >> 1) * wt + wt - 2 + (q & 1)
                elif rope_only and kind == FSS.K_ROPE_ROWS:
                    p = wt - 2 + q
                if kind in (FSS.K_ROPE_USER, FSS.K_ROPE_ROWS):
                    j = p % wt if kind == FSS.K_ROPE_USER else p
                    users = [p // wt] if kind == FSS.K_ROPE_USER else list(range(T))
                    for u in users:
                        if j + 2 < wt:
                            res[name][u, j * 32 : (j + 1) * 32] = _bf16_from_bits(cbits)
                        else:
                            half = j + 2 - wt
                            src = (idx if pset == 0 else gi)[u]
                            vals = tabs[table][src, half * 32 : (half + 1) * 32].clone()
                            if neg:
                                bits = vals.view(torch.int16)
                                bits = torch.where(
                                    (bits & 0x7FFF) != 0,
                                    bits ^ torch.tensor(-0x8000, dtype=torch.int16),
                                    torch.zeros_like(bits),
                                )
                                vals = bits.view(torch.bfloat16)
                            res[name][u, j * 32 : (j + 1) * 32] = vals
                elif kind == FSS.K_NVALID:
                    res[name][p] = float(nu[p])
                elif kind == FSS.K_ENT:
                    res[name] = torch.tensor(ent, dtype=torch.int32)
                else:
                    res[name] = torch.tensor([valid], dtype=torch.int64).reshape(1, 1, 1, 1)
    assert written == [1] * total, "every page exactly once"
    out = {}
    for name, kind, *_ in outs:
        shp = FSS.out_spec(T, name)[0]
        out[name] = res[name].reshape(shp) if kind not in (FSS.K_ENT, FSS.K_VALID) else res[name]
    return out


def _bits(t):
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16)
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    return t


@pytest.mark.parametrize("T", SERVED_T)
@pytest.mark.parametrize("r", [0, 1, 2])
def test_step_state_mirror_vs_stock(T, r):
    P = 1048832  # the rel8 1M build's max_pos: page ids above 2^16 and 2^20
    g = torch.Generator().manual_seed(T * 10 + r)
    pos = torch.randint(0, P, (T,), generator=g, dtype=torch.int32)
    for i, v in enumerate([0, 1, 2, 3, 1023, 1024, P - 1][:T]):
        pos[i] = v
    # only the gathered rows matter: random bf16 rows (with exact zeros, so the negation's zero rule is exercised) at the used positions
    used = sorted(set(pos.tolist()) | {max(int(p) + 1 - max(r, 1), 0) for p in pos.tolist()})
    C = torch.zeros(P, 64, dtype=torch.bfloat16)
    S = torch.zeros(P, 64, dtype=torch.bfloat16)
    vals = torch.randn(len(used), 64, generator=g).to(torch.bfloat16)
    vals[:, ::7] = 0.0
    C[used], S[used] = vals.cos().to(torch.bfloat16), vals
    for wi, pv in ((True, True), (False, False)):
        ref = _stock_ref(pos, C, S, T, r, wi, pv)
        for cores in (1, 32):
            got = _mirror(pos, C, S, T, r, wi, pv, cores)
            assert set(got) == set(ref) - {"pos"}
            for k in got:
                assert torch.equal(_bits(got[k]), _bits(ref[k])), (k, T, r, cores)


@pytest.mark.parametrize("T", SERVED_T)
@pytest.mark.parametrize("r", [0, 1, 2])
def test_step_state_mirror_rope_only(T, r):
    """DSV41_FUSE_STEP_STATE=2: a full build at one set of positions, then rope-only builds over the same outputs at new positions
    reproduce the stock build of the new positions (the constant pages never depend on the positions)."""
    P = 1048832
    g = torch.Generator().manual_seed(100 + T * 10 + r)
    C = torch.randn(P, 64, generator=g).to(torch.bfloat16)
    S = torch.randn(P, 64, generator=g).to(torch.bfloat16)
    S[::5] = 0.0
    p0 = torch.randint(0, P, (T,), generator=g, dtype=torch.int32)
    full = _mirror(p0, C, S, T, r, True, True, 64)
    for step in range(3):
        p1 = torch.randint(0, P, (T,), generator=g, dtype=torch.int32)
        p1[0] = step  # positions 0..2: the gi clamp and sin = 0 rows
        ref = _stock_ref(p1, C, S, T, r, True, True)
        for cores in (1, 64):
            got = _mirror(p1, C, S, T, r, True, True, cores, prev=full)
            for k in got:
                assert torch.equal(_bits(got[k]), _bits(ref[k])), (k, T, r, cores, step)
        full = got
