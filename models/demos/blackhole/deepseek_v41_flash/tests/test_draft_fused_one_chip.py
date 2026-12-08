# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One chip: the drafter fusions (tt/draft_fused.py) against the stock op chains they replace, bit for bit, plus per-call trace time.

post (DSV41_DRAFT_POSTFUSE): the stock ``DraftAttention._finish`` up to the wo_a input (inverse RoPE, pad, to_memory_config, nlp_concat_heads_decode,
    to_memory_config) vs ``post_concat_tiles`` at the drafter rows T_d = 5 / 10 / 20 (B = 4 / 8 / 16), SDPA-like output [1,T,9,512] TILE DRAM.
qkv (DSV41_DRAFT_QKPOST): the stock ``DraftAttention._qkv`` vs ``_qkv_post`` (QKV linear, q / kv norm, QB linear, heads + RoPE) at the same T_d,
    random bfp8 weights of one mesh column (8 local heads).
kvw (DSV41_DRAFT_KVW): the drafter's paged_update_cache calls of one stage (to_memory_config + 5 block-slot calls at T_d, n ring-row calls of
    write_main at T_v = U n, n = 4 / 6) vs ``kv_rows_write``, random bf16 cache, the whole cache compared.
wmrows (DSV41_DRAFT_WMROWS): write_main's cache rows of one stage (to_layout, reshape, pad, to_layout, rope_inplace) vs ``qk_heads`` with a zero q
    at T_v = 4 / 6 / 8 / 12 / 16 / 24; row 0 of every tile row (what the cache writes read) compared.
roperows (DSV41_DRAFT_ROPEROWS): the RoPE rows of build_both (compact-table lookup, full, neg for the verify and draft position sets) vs
    ``rope_rows`` at (T_v, T_d) of B = 4 / 8 / 16 x k = 3 / 5; logical AND padded tile contents compared.
statefuse (DSV41_DRAFT_STATEFUSE): a DraftState (compact tables, P = 65536) build_both, stock vs ``draft_state``, at B = 4 / 8 / 16 x k = 3 / 5:
    every returned tensor (RoPE rows, ring slot vectors, frontier mask) compared with its shape / dtype / layout, tiles padded too.
pairselt (DSV41_DRAFT_PAIRSEL_TILE): pair_select + to_layout(emb, TILE) vs pair_select(tile_out=True) at U = 1 / 2 / 4, markov table with
    a -0.0 and a +0.0 column; token, row-major and tile embedding rows compared (tiles padded too).
argpack (DSV41_DRAFT_ARGPACK): the stock ``DSV41DeviceHead.sample_pair_rm(tile_pairs=True)`` before its all-gather vs ``argpack`` at U = 1 / 2 / 4
    users per mesh row, V = 16160 (one column's vocab slice), fp32 row-major logits built like the markov loop (untilize, slice, add);
    cases: random, ties across cores, signed zeros, -inf rows, bf16-rounded logits (many equal values).
confbf (DSV41_DRAFT_CONFBF): the confidence head on bf16 operands vs the stock fp32 operands at R = 5 / 10 / 20, fp32 output bits.
routerpre (DSV41_DRAFT_ROUTER_PRE): DraftGate's two adds vs ``router_pre`` at T = 5 / 10 / 20 (gate matmul output, special logits).
confq (DSV41_DRAFT_CONFQ): the confidence quantization chain vs ``conf_quant`` at R = 5 / 10 / 20, uint32 outputs (special logits too).
sdpa (only when DRAFT_ONLY names it): the drafter's paged SDPA over DRAFT_SDPA_CFGS (k_chunk x cores per head, default 64x1 (served), 32x1,
    96x1, 192x1, 64x2, 192x2) at T_d = 5 / 10 / 20: time, bit-exactness vs the served config, PCC vs a float64 reference (numerics decision).
Comparison: integer views of bf16 / fp32 (catches -0.0 vs +0.0); rows the consumer reads (post: rows < T of the concat; qkv: the 9 head rows).
Time: each variant captured DRAFT_K times in one trace, DRAFT_REPS replays (median of 3) -> ms per call.
Env: DRAFT_ONLY (comma list of post / qkv / kvw / wmrows / roperows / statefuse / pairselt / argpack / norms / stream4 / madd / confbf / routerpre / confq / sdpa), DRAFT_L1_FILL_TILES (norms: L1 filler tiles per bank), DRAFT_K (default 32), DRAFT_REPS (default 20), DRAFT_OUT (json results file).
"""

import json
import os
import statistics
import struct
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import draft_fused as DF
from models.demos.blackhole.deepseek_v41_flash.tt import mtp as MTP
from models.demos.blackhole.deepseek_v41_flash.tt.attention import (
    DIM,
    HEAD_DIM,
    LOCAL_HEADS,
    NH,
    Q_LORA,
    DSV41Attention,
    _proj_kwargs,
    full_pair_swap,
)
from models.demos.blackhole.deepseek_v41_flash.tt.device_head import DSV41DeviceHead
from models.demos.blackhole.deepseek_v41_flash.tt.qk_norm import make_gamma
from ttnn import _ttnn

K = int(os.environ.get("DRAFT_K", "32"))
REPS = int(os.environ.get("DRAFT_REPS", "20"))
ONLY = os.environ.get("DRAFT_ONLY", "post,qkv,kvw,wmrows,roperows,statefuse,pairselt,argpack,norms,stream4,madd,confbf,routerpre,confq").split(",")
OUT = os.environ.get("DRAFT_OUT", "")
SERVED_TD = (5, 10, 20)
SERVED_U = (1, 2, 4)
V8 = 16160
RES = {}
PARAMS = [pytest.param({"l1_small_size": 16384, "trace_region_size": 400_000_000}, id="t")]


def _log(m):
    print(m, flush=True)


def _save(key, row):
    RES.setdefault(key, []).append(row)
    _log(f"DRAFT_1C {key} {json.dumps(row)}")
    if OUT:
        os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
        json.dump(RES, open(OUT, "w"), indent=1)


def _host(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


def _host_padded(t):
    """device tensor -> host torch tensor of its PADDED shape (tile padding rows included)."""
    h = ttnn.from_device(ttnn.get_device_tensors(t)[0])
    return ttnn.to_torch(h.reshape(h.padded_shape))


def _bits(t):
    v = {torch.bfloat16: torch.int16, torch.float32: torch.int32}.get(t.dtype)
    return t.view(v) if v is not None else t


def _cmp(a, b):
    """(bit-exact, text) for two host tensors of the same shape / dtype."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False, f"shape/dtype {tuple(a.shape)} {a.dtype} vs {tuple(b.shape)} {b.dtype}"
    ia, ib = _bits(a), _bits(b)
    if torch.equal(ia, ib):
        return True, "bit-exact"
    d = int((ia != ib).sum())
    fa, fb = a.double(), b.double()
    fin = torch.isfinite(fa) & torch.isfinite(fb)
    mx = (fa[fin] - fb[fin]).abs().max().item() if fin.any() else float("nan")
    return False, f"{d} of {a.numel()} differ, max abs {mx:.3g}"


def _diff_bits(a, b, n=6):
    """the first n differing elements of two host tensors: (flat index, a bits hex, b bits hex)."""
    ia, ib = _bits(a).reshape(-1), _bits(b).reshape(-1)
    idx = (ia != ib).nonzero().reshape(-1)[:n].tolist()
    w = 8 if a.dtype == torch.float32 else 4
    return [(i, f"{int(ia[i]) & (2 ** (4 * w) - 1):0{w}x}", f"{int(ib[i]) & (2 ** (4 * w) - 1):0{w}x}") for i in idx]


def _trace_ms(md, fn, k=K, reps=REPS):
    """fn captured k times in one trace -> (ms per call, programs per call)."""
    o0 = int(_ttnn.get_device_operation_id())
    fn()
    ttnn.synchronize_device(md)
    progs = int(_ttnn.get_device_operation_id()) - o0
    tid = ttnn.begin_trace_capture(md, cq_id=0)
    for _ in range(k):
        fn()
    ttnn.end_trace_capture(md, tid, cq_id=0)
    ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(md)
    ms = []
    for _ in range(3):
        t = time.perf_counter()
        for _ in range(reps):
            ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        ms.append((time.perf_counter() - t) / reps / k * 1e3)
    ttnn.release_trace(md, tid)
    return statistics.median(ms), progs


def _up(md, t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    tt = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}.get(dtype, torch.float32)
    return ttnn.from_torch(
        t.to(tt).contiguous(),
        device=md,
        dtype=dtype,
        layout=layout,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(md),
    )


def _i32(md, t):
    return ttnn.from_torch(
        t.to(torch.int32).contiguous(),
        device=md,
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(md),
    )


def _tables(md, T, g):
    """st["Ch"] / ["Sh"] / ["nSh"] [1,T,1,512] like DraftState: 1 / 0 off the 64 rotated dims, cos / sin of random positions on them."""
    pos = torch.randint(0, 1 << 20, (T,), generator=g).double()
    inv = 1.0 / (10000.0 ** (torch.arange(0, 64, 2).double() / 64))
    ang = pos[:, None] * inv[None, :]
    c, s = torch.ones(T, HEAD_DIM), torch.zeros(T, HEAD_DIM)
    c[:, HEAD_DIM - 64 :] = torch.cos(ang).repeat_interleave(2, dim=1).float()
    s[:, HEAD_DIM - 64 :] = torch.sin(ang).repeat_interleave(2, dim=1).float()
    up = lambda v: _up(md, v.reshape(1, T, 1, HEAD_DIM))
    return {"Ch": up(c), "Sh": up(s), "nSh": up(-s)}


class _Stop(Exception):
    def __init__(self, x):
        self.x = x


def _attn(md, T, g, weights=False):
    """DraftAttention with only the attributes ``_qkv`` / ``_qkv_post`` / ``_finish`` read; its wo_a linear raises _Stop(c) to hand back the concat."""
    a = object.__new__(MTP.DraftAttention)
    a.mesh_device, a.T, a.eps, a._skin = md, T, 1e-20, None
    a._ucfg = MTP._ucfg_rows(T)
    a._proj = {
        "QKV": _proj_kwargs("QKV", DIM, Q_LORA + HEAD_DIM),
        "SWO": _proj_kwargs("SWO", HEAD_DIM, HEAD_DIM),
        "QB": _proj_kwargs("QB", Q_LORA, LOCAL_HEADS * HEAD_DIM),
    }
    a.ckc = ttnn.init_device_compute_kernel_config(
        md.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )
    a.Pf = _up(md, full_pair_swap().reshape(1, 1, HEAD_DIM, HEAD_DIM))
    a.wo_a = a.wo_b = None
    if weights:
        qn, kn = 1.0 + 0.1 * torch.randn(Q_LORA, generator=g), 1.0 + 0.1 * torch.randn(HEAD_DIM, generator=g)
        a.wqkv = _up(md, torch.randn(1, 1, DIM, Q_LORA + HEAD_DIM, generator=g) * 0.02, dtype=ttnn.bfloat8_b)
        a.wq_b = _up(md, torch.randn(1, 1, Q_LORA, LOCAL_HEADS * HEAD_DIM, generator=g) * 0.03, dtype=ttnn.bfloat8_b)
        a.q_norm = _up(md, qn.reshape(1, 1, 1, Q_LORA))
        a.kv_norm = _up(md, kn.reshape(1, 1, 1, HEAD_DIM))
        a.qk_gamma = _up(md, make_gamma(qn.to(torch.bfloat16), kn.to(torch.bfloat16)).reshape(1, 1, 32, -1))
    real_lin = DSV41Attention._lin

    def lin(x, w, name, **kw):
        if name == "OA":
            raise _Stop(x)
        return real_lin(a, x, w, name, **kw)

    a._lin = lin
    return a


def _concat(fn, o, st):
    try:
        fn(o, st)
    except _Stop as s:
        return s.x
    raise AssertionError("the wo_a linear was not reached")


# ---------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
@torch.no_grad()
def test_post_one_chip(mesh_device):
    if "post" not in ONLY:
        pytest.skip("DRAFT_ONLY")
    md = mesh_device
    ok_all = True
    for T in SERVED_TD:
        g = torch.Generator().manual_seed(100 + T)
        a = _attn(md, T, g)
        st = _tables(md, T, g)
        oh = torch.randn(1, T, NH, HEAD_DIM, generator=g) * 2.0
        oh[0, 0, 0, :8] = torch.tensor([0.0, -0.0, 1e-3, -1e-3, 65504.0, -3.0e38, 1.0, -1.0])
        o_dev = lambda: _up(md, oh)  # fresh o per call: the stock T <= 8 rotation runs in place
        c_s = _host(_concat(a._finish, o_dev(), st))
        c_f = _host(_concat(a._finish_post, o_dev(), st))
        c_f2 = _host(DF.post_concat_tiles(o_dev(), st["Ch"], st["nSh"], T, NH))
        ok, why = _cmp(c_s[..., :T, :], c_f[..., :T, :])
        ok2, _ = _cmp(c_f[..., :T, :], c_f2[..., :T, :])
        pad_eq, _ = _cmp(c_s[..., T:, :], c_f[..., T:, :])
        # time: o uploaded once per variant (the in-place stock rotation changes its values, not the work)
        ob = o_dev()
        ms_s, p_s = _trace_ms(md, lambda: _concat(a._finish, ob, st))
        ob2 = o_dev()
        ms_f, p_f = _trace_ms(md, lambda: DF.post_concat_tiles(ob2, st["Ch"], st["nSh"], T, NH))
        row = dict(
            T=T,
            unfused_rotation=DF.unfused_rotation(T),
            bitexact=ok,
            why=why,
            repeat_equal=ok2,
            pad_rows_equal=pad_eq,
            stock_ms=round(ms_s, 4),
            fused_ms=round(ms_f, 4),
            stock_progs=p_s,
            fused_progs=p_f,
        )
        _save("post", row)
        ok_all &= ok and ok2
    assert ok_all


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
@torch.no_grad()
def test_qkv_one_chip(mesh_device):
    if "qkv" not in ONLY:
        pytest.skip("DRAFT_ONLY")
    md = mesh_device
    ok_all = True
    for T in SERVED_TD:
        g = torch.Generator().manual_seed(200 + T)
        a = _attn(md, T, g, weights=True)
        st = _tables(md, T, g)
        x = _up(md, torch.randn(1, 1, T, DIM, generator=g))
        os.environ["DSV41_DRAFT_KVW"] = "0"  # _qkv_post also returns the height-sharded rows
        q_s, kv_s, k_s = a._qkv(x, st)
        q_f, kv_f = a._qkv_post(x, st)
        hq_s, hq_f = _host(q_s), _host(q_f)
        n = min(hq_s.shape[2], hq_f.shape[2], NH)
        ok, why = _cmp(hq_s[:, :, :n], hq_f[:, :, :n])
        okk, whyk = _cmp(_host(kv_s)[:, :, :n], _host(kv_f)[:, :, :n])
        for t in (q_s, kv_s, k_s, q_f, kv_f):
            ttnn.deallocate(t)

        def stock():
            q, kv, k = a._qkv(x, st)
            ttnn.deallocate(kv)
            ttnn.deallocate(k)
            return q

        def fused():
            q, kv = a._qkv_post(x, st)
            ttnn.deallocate(kv)
            return q

        ms_s, p_s = _trace_ms(md, stock)
        ms_f, p_f = _trace_ms(md, fused)
        row = dict(
            T=T,
            q_shapes=[list(hq_s.shape), list(hq_f.shape)],
            bitexact=ok,
            why=why,
            kv_bitexact=okk,
            kv_why=whyk,
            stock_ms=round(ms_s, 4),
            fused_ms=round(ms_f, 4),
            stock_progs=p_s,
            fused_progs=p_f,
        )
        _save("qkv", row)
        ok_all &= ok and okk
    assert ok_all


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
@torch.no_grad()
def test_kvw_one_chip(mesh_device):
    if "kvw" not in ONLY:
        pytest.skip("DRAFT_ONLY")
    md = mesh_device
    ok_all = True
    cases = [("draft", U, MTP.BLOCK) for U in SERVED_U] + [("main", U, n) for U in SERVED_U for n in (4, 6)]
    for kind, U, n in cases:
        g = torch.Generator().manual_seed(400 + 10 * U + n)
        if kind == "draft":  # DraftAttention: row i*U+u -> page u, call i writes block slot RING + i of rows i*U .. i*U+U-1
            T = MTP.BLOCK * U
            pt = torch.arange(U).repeat(MTP.BLOCK).reshape(T, 1)
            idxs = []
            for i in range(MTP.BLOCK):
                v = torch.full((T,), -1)
                v[i * U : (i + 1) * U] = MTP.RING + i
                idxs.append(v)
            groups = [[i * U + u for i in range(MTP.BLOCK)] for u in range(U)]
            R = NH
        else:  # write_main: row u*n+j -> page u, call j writes the ring slot of row u*n+j only
            T = U * n
            pt = torch.arange(U).repeat_interleave(n).reshape(T, 1)
            pos = torch.randint(0, 1 << 20, (U,), generator=g).repeat_interleave(n) + torch.arange(n).repeat(U)
            slot = pos % MTP.RING
            idxs = [torch.where(torch.arange(T) % n == j, slot, torch.full((T,), -1)) for j in range(n)]
            groups = [[u * n + j for j in range(n)] for u in range(U)]
            R = 32
        cache0 = torch.randn(U, 1, MTP.L_D, HEAD_DIM, generator=g)
        src = _up(md, torch.randn(1, T, R, HEAD_DIM, generator=g))
        pt_d = _i32(md, pt)
        idx_d = [_i32(md, v) for v in idxs]
        ucfg = MTP._ucfg_rows(T)

        def stock(cache):
            kv = ttnn.to_memory_config(src, ucfg)
            for idx in idx_d:
                ttnn.experimental.paged_update_cache(cache, kv, update_idxs_tensor=idx, page_table=pt_d)
            ttnn.deallocate(kv)

        def fused(cache):
            DF.kv_rows_write(cache, src, idx_d, pt_d, groups)

        c_s, c_f = _up(md, cache0), _up(md, cache0)
        stock(c_s)
        fused(c_f)
        hs, hf = _host(c_s), _host(c_f)
        ok, why = _cmp(hs, hf)
        changed = int((_bits(hs) != _bits(cache0.to(torch.bfloat16))).any(-1).sum())
        ms_s, p_s = _trace_ms(md, lambda: stock(c_s))
        ms_f, p_f = _trace_ms(md, lambda: fused(c_f))
        row = dict(
            kind=kind,
            U=U,
            n=n,
            T=T,
            calls=len(idxs),
            bitexact=ok,
            why=why,
            rows_written=changed,
            stock_ms=round(ms_s, 4),
            fused_ms=round(ms_f, 4),
            stock_progs=p_s,
            fused_progs=p_f,
        )
        _save("kvw", row)
        ok_all &= ok and changed == T  # every input row lands on its own cache row
    assert ok_all


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
@torch.no_grad()
def test_wmrows_one_chip(mesh_device):
    if "wmrows" not in ONLY:
        pytest.skip("DRAFT_ONLY")
    from models.demos.blackhole.deepseek_v41_flash.tt.attn_pre import qk_heads

    md = mesh_device
    os.environ["DSV41_DRAFT_WM_FUSED_ROPE"] = "1"
    os.environ["DSV41_DRAFT_WMROWS"] = "1"
    ok_all = True
    for T in (4, 6, 8, 12, 16, 24):
        assert DF.wm_rows_fused(T)
        g = torch.Generator().manual_seed(600 + T)
        a = _attn(md, T, g)
        st = _tables(md, T, g)
        kv = _up(md, torch.randn(1, 1, T, HEAD_DIM, generator=g))
        zq = _up(md, torch.zeros(1, 1, T, LOCAL_HEADS * HEAD_DIM))

        def stock():  # DSparkDrafter.write_main, one stage
            rm = ttnn.reshape(ttnn.to_layout(kv, ttnn.ROW_MAJOR_LAYOUT), [1, T, 1, HEAD_DIM])
            rows = ttnn.to_layout(ttnn.pad(rm, [(0, 0), (0, 0), (0, 31), (0, 0)], 0.0), ttnn.TILE_LAYOUT)
            return a._rope_heads(rows, st["Ch"], st["Sh"], fused_users=T)

        def fused():
            return qk_heads(kv, zq, st["Ch"], st["Sh"], T)

        hs, hf = _host(stock()), _host(fused())
        ok, why = _cmp(hs[:, :, 0, :].contiguous(), hf[:, :, 0, :].contiguous())
        ms_s, p_s = _trace_ms(md, stock)
        ms_f, p_f = _trace_ms(md, fused)
        row = dict(
            T=T, bitexact=ok, why=why, stock_ms=round(ms_s, 4), fused_ms=round(ms_f, 4), stock_progs=p_s, fused_progs=p_f
        )
        _save("wmrows", row)
        ok_all &= ok
    assert ok_all


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
@torch.no_grad()
def test_roperows_one_chip(mesh_device):
    if "roperows" not in ONLY:
        pytest.skip("DRAFT_ONLY")
    from models.demos.blackhole.deepseek_v41_flash.tt.rope_compact import CompactRope

    md = mesh_device
    P = 1 << 16
    pos = torch.arange(P).double()
    inv = 1.0 / (10000.0 ** (torch.arange(0, 64, 2).double() / 64))
    ang = pos[:, None] * inv[None, :]
    c, s = torch.ones(P, HEAD_DIM), torch.zeros(P, HEAD_DIM)
    c[:, HEAD_DIM - 64 :] = torch.cos(ang).repeat_interleave(2, dim=1).float()
    s[:, HEAD_DIM - 64 :] = torch.sin(ang).repeat_interleave(2, dim=1).float()
    # signed zeros in the tables (absent from real ones): which outputs of the stock chain keep -0.0
    s[:, HEAD_DIM - 64] = -0.0
    c[:, HEAD_DIM - 63] = -0.0
    rope = CompactRope(md, c, s)
    assert not rope.sharded
    u32 = lambda v: ttnn.from_torch(
        v.reshape(-1, 1).to(torch.int32).contiguous(),
        device=md,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(md),
    )
    ok_all = True
    for B, k in ((4, 3), (4, 5), (8, 3), (8, 5), (16, 3), (16, 5)):
        U = B // 4
        Tv, Td = U * (k + 1), MTP.BLOCK * U
        g = torch.Generator().manual_seed(500 + B + k)
        pv = torch.randint(0, P - 8, (U,), generator=g)
        idx_v = u32(pv.repeat_interleave(k + 1) + torch.arange(k + 1).repeat(U))
        idx_d = u32((pv + k + 1).repeat(MTP.BLOCK) + torch.arange(Td) // U + 1)

        def stock():
            (cv, sv), (cd, sd) = rope.lookup([idx_v, idx_d])
            out = []
            for T, c_, sn in ((Tv, cv, sv), (Td, cd, sd)):
                sh = rope.full("S", sn, [1, T, 1, HEAD_DIM])
                out.append((rope.full("C", c_, [1, T, 1, HEAD_DIM]), sh, ttnn.neg(sh)))
            return out

        def fused():
            return DF.rope_rows(rope.t["C"], rope.t["S"], [idx_v, idx_d])

        so, fo = stock(), fused()
        res = []
        for set_name, a_set, b_set in zip(("v", "d"), so, fo):
            for out_name, a, b in zip(("Ch", "Sh", "nSh"), a_set, b_set):
                ok_l, _ = _cmp(_host(a), _host(b))
                ok_p, why_p = _cmp(_host_padded(a), _host_padded(b))
                neg0 = int((_host_padded(a).contiguous().view(torch.int16) == -0x8000).sum())
                res.append((ok_l, ok_p, f"{set_name}.{out_name}: {why_p}, stock -0.0 count {neg0}"))
        ms_s, p_s = _trace_ms(md, stock)
        ms_f, p_f = _trace_ms(md, fused)
        row = dict(
            B=B,
            k=k,
            Tv=Tv,
            Td=Td,
            bitexact=all(r[0] for r in res),
            padded_bitexact=all(r[1] for r in res),
            why=[r[2] for r in res if not r[1]] or [r[2] for r in res],
            stock_ms=round(ms_s, 4),
            fused_ms=round(ms_f, 4),
            stock_progs=p_s,
            fused_progs=p_f,
        )
        _save("roperows", row)
        ok_all &= row["bitexact"]
    assert ok_all



class _RopeSrc:
    """attention stand-in for DraftState: only ``_rope_inputs`` (plain RoPE on the last 64 dims, theta 10000) is read."""

    def _rope_inputs(self, pos):
        ang = pos.double()[:, None] * (1.0 / (10000.0 ** (torch.arange(0, 64, 2).double() / 64)))[None, :]
        c, s = torch.ones(len(pos), HEAD_DIM), torch.zeros(len(pos), HEAD_DIM)
        c[:, HEAD_DIM - 64 :] = torch.cos(ang).repeat_interleave(2, dim=1).float()
        s[:, HEAD_DIM - 64 :] = torch.sin(ang).repeat_interleave(2, dim=1).float()
        return c, s


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
@torch.no_grad()
def test_statefuse_one_chip(mesh_device):
    if "statefuse" not in ONLY:
        pytest.skip("DRAFT_ONLY")
    md = mesh_device
    P = 1 << 16
    ok_all = True
    for B, k in ((4, 3), (4, 5), (8, 3), (8, 5), (16, 3), (16, 5)):
        U, n = B // 4, k + 1
        Tv, Td = U * n, MTP.BLOCK * U
        ds = MTP.DraftState(md, _RopeSrc(), U, n, max_pos=P)
        assert ds.rope is not None and not ds.rope.sharded
        g = torch.Generator().manual_seed(700 + B + k)
        pv = torch.randint(0, P - 8, (U,), generator=g)
        # pos_v as the round passes it (reshape of a [T,1] slice to [T]); f_rows as DSparkDrafter._f_rows builds it
        pos_v = ttnn.reshape(_i32(md, (pv.repeat_interleave(n) + torch.arange(n).repeat(U)).reshape(Tv, 1)), [Tv])
        f_next = _i32(md, torch.randint(0, P - 8, (U, 1), generator=g))
        f_rows = ttnn.reshape(ttnn.concat([f_next] * MTP.BLOCK, dim=0), [Td])

        def run(on):
            os.environ["DSV41_DRAFT_STATEFUSE"] = "1" if on else "0"
            try:
                return ds.build_both(pos_v, f_rows)
            finally:
                os.environ["DSV41_DRAFT_STATEFUSE"] = "0"

        so, fo = run(False), run(True)
        res = []
        for set_name, a_set, b_set in (("v", so[0], fo[0]), ("d", so[1], fo[1])):
            assert set(a_set) == set(b_set), (sorted(a_set), sorted(b_set))
            for key in sorted(a_set):
                pairs = list(zip(a_set[key], b_set[key])) if key == "ring_j" else [(a_set[key], b_set[key])]
                for j, (a, b) in enumerate(pairs):
                    name = f"{set_name}.{key}{j if key == 'ring_j' else ''}"
                    meta = (tuple(a.shape), a.dtype, a.layout) == (tuple(b.shape), b.dtype, b.layout)
                    ok_l, why_l = _cmp(_host(a), _host(b))
                    ok_p, why_p = (ok_l, why_l) if a.layout == ttnn.ROW_MAJOR_LAYOUT else _cmp(_host_padded(a), _host_padded(b))
                    res.append((name, meta and ok_l, ok_p, f"{name}: meta {meta}, {why_l}, padded {why_p}"))
        ms_s, p_s = _trace_ms(md, lambda: run(False))
        ms_f, p_f = _trace_ms(md, lambda: run(True))
        row = dict(
            B=B,
            k=k,
            Tv=Tv,
            Td=Td,
            pos_page=int(pos_v.buffer_page_size()),
            bitexact=all(r[1] for r in res),
            padded_bitexact=all(r[2] for r in res),
            why=[r[3] for r in res if not (r[1] and r[2])],
            stock_ms=round(ms_s, 4),
            fused_ms=round(ms_f, 4),
            stock_progs=p_s,
            fused_progs=p_f,
        )
        _save("statefuse", row)
        ok_all &= row["bitexact"]
    assert ok_all


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
@torch.no_grad()
def test_pairselt_one_chip(mesh_device):
    if "pairselt" not in ONLY:
        pytest.skip("DRAFT_ONLY")
    from models.demos.blackhole.deepseek_v41_flash.tt.pair_select import pair_select

    md = mesh_device
    cols, E = 8, 256
    g = torch.Generator().manual_seed(900)
    emb = torch.randn(cols * V8, E, generator=g).to(torch.bfloat16)
    emb[:, 5] = -0.0  # signed zeros in the markov table (column 5 of every row): what the stock tilize keeps
    emb[:, 6] = 0.0
    emb_d = _up(md, emb, layout=ttnn.ROW_MAJOR_LAYOUT)
    ok_all = True
    for U in SERVED_U:
        mx = torch.randn(U, cols, generator=g)
        mx[0, 3] = mx[0, 5] = 100.0  # tie across columns: the lower column wins
        idx = torch.randint(0, V8, (U, cols), generator=g).float()
        pt = torch.zeros(1, 1, U, 64 * cols)
        for c in range(cols):
            pt[0, 0, :, 64 * c] = mx[:, c]
            pt[0, 0, :, 64 * c + 32] = idx[:, c]
        pair = _up(md, pt, dtype=ttnn.float32)

        def stock():
            tok, e = pair_select(pair, V8, emb_d, tile_pairs=True)
            return tok, e, ttnn.to_layout(e, ttnn.TILE_LAYOUT)

        def fused():
            return pair_select(pair, V8, emb_d, tile_pairs=True, tile_out=True)

        so, fo = stock(), fused()
        best = mx.argmax(-1)
        want = (best * V8 + idx[torch.arange(U), best].long()).reshape(U, 1)
        res = [("tok_value", torch.equal(_host(so[0]).long().reshape(U, 1), want), True, "stock tok vs host argmax")]
        for name, a, b in zip(("tok", "emb", "emb_t"), so, fo):
            ok_l, why_l = _cmp(_host(a), _host(b))
            ok_p, why_p = (ok_l, why_l) if a.layout == ttnn.ROW_MAJOR_LAYOUT else _cmp(_host_padded(a), _host_padded(b))
            res.append((name, ok_l, ok_p, f"{name}: {why_l}, padded {why_p}"))
        neg0 = int((_host_padded(so[2]).contiguous().view(torch.int16) == -0x8000).sum())
        ms_s, p_s = _trace_ms(md, stock)
        ms_f, p_f = _trace_ms(md, fused)
        row = dict(
            U=U,
            bitexact=all(r[1] for r in res),
            padded_bitexact=all(r[2] for r in res),
            why=[r[3] for r in res if not (r[1] and r[2])],
            stock_tile_neg0=neg0,
            stock_ms=round(ms_s, 4),
            fused_ms=round(ms_f, 4),
            stock_progs=p_s,
            fused_progs=p_f,
        )
        _save("pairselt", row)
        ok_all &= row["bitexact"]
    assert ok_all

@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
@torch.no_grad()
def test_norms_one_chip(mesh_device):
    """DSV41_DRAFT_NORMS: row_norm vs ttnn.rms_norm for the drafter's 5120-wide norms (write_main main_norm at T_v, the head norm at T_d) and
    the three kv norms of write_main (slice + rms_norm of each 512-column stage segment of kvc). The stock op picks its large-tensor
    kernel when its circular buffers do not fit the free L1 (the live allocator state counts): the stock is also run with an L1 filler
    (large kernel) and both stock results are compared with the fused one."""
    if "norms" not in ONLY:
        pytest.skip("DRAFT_ONLY")
    md = mesh_device
    g = torch.Generator().manual_seed(1200)
    nb = ttnn.get_memory_view(md, ttnn.BufferType.L1).num_banks
    fill_tiles = int(os.environ.get("DRAFT_L1_FILL_TILES", "320"))
    gw = _up(md, (torch.rand(1, 1, 1, 5120, generator=g) + 0.5).to(torch.bfloat16))
    gk = [_up(md, (torch.rand(1, 1, 1, HEAD_DIM, generator=g) + 0.5).to(torch.bfloat16)) for _ in range(3)]
    gkc = ttnn.concat(gk, dim=3)
    ok_all = True
    cases = [("wide", T) for T in (4, 5, 6, 8, 10, 12, 16, 20, 24)] + [("kv", T) for T in (4, 6, 8, 12, 16, 24)]
    for kind, T in cases:
        W = 5120 if kind == "wide" else 3 * HEAD_DIM
        x = torch.randn(1, 1, T, W, generator=g) * torch.exp(torch.randn(1, 1, T, 1, generator=g))
        y = _up(md, x.to(torch.bfloat16))

        if kind == "wide":

            def stock():
                return [ttnn.rms_norm(y, weight=gw, epsilon=1e-20)]

            def fused():
                return DF.row_norm(y, gw, T, [(0, 160, 16)])

        else:

            def stock():
                return [
                    ttnn.rms_norm(ttnn.slice(y, [0, 0, 0, s * HEAD_DIM], [1, 1, T, (s + 1) * HEAD_DIM]), weight=gk[s], epsilon=1e-20)
                    for s in range(3)
                ]

            def fused():
                return DF.row_norm(y, gkc, T, [(16 * s, 16, 4) for s in range(3)])

        so, fo = stock(), fused()
        filler = ttnn.empty([1, 1, 32, 32 * nb * fill_tiles], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.L1_MEMORY_CONFIG)
        sl = stock()
        ttnn.synchronize_device(md)
        lo = [_host(t) for t in sl]
        ttnn.deallocate(filler)
        res = []
        for i, (a, b, c) in enumerate(zip(so, fo, lo)):
            ha, hb = _host(a), _host(b)
            ok, why = _cmp(ha, hb)
            okl, whyl = _cmp(c, hb)
            oks, whys = _cmp(ha, c)
            res.append((ok, okl, f"seg {i}: fused vs stock {why}; fused vs stock-large {whyl}; stock vs stock-large {whys}"))
        ms_s, p_s = _trace_ms(md, stock)
        ms_f, p_f = _trace_ms(md, fused)
        row = dict(
            kind=kind,
            T=T,
            bitexact=all(r[0] for r in res),
            bitexact_vs_large=all(r[1] for r in res),
            why=[r[2] for r in res if not (r[0] and r[1])],
            stock_ms=round(ms_s, 4),
            fused_ms=round(ms_f, 4),
            stock_progs=p_s,
            fused_progs=p_f,
        )
        _save("norms", row)
        ok_all &= row["bitexact"]
    assert ok_all


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
@torch.no_grad()
def test_stream4_one_chip(mesh_device):
    """DSV41_DRAFT_STREAM4 / DSV41_HEAD_STREAM4: stream4 vs embedding (row-major) + concat x 4 + to_layout(TILE, fp32) at the drafter rows
    T_d = 5 / 10 / 20 and the verify rows T = 4 / 6 / 8 / 12 / 16 / 24 (env DRAFT_S4_T overrides). The table has -0.0,
    +0.0, bf16 denormals of both signs and the smallest normal in columns 7..11 of every row: the stock bits there decide the zero / denormal
    policy (both kernel policies are compared)."""
    if "stream4" not in ONLY:
        pytest.skip("DRAFT_ONLY")
    md = mesh_device
    g = torch.Generator().manual_seed(1300)
    V = 4096
    tab = torch.randn(V, 5120, generator=g).to(torch.bfloat16)
    bits = tab.view(torch.int16)
    for col, b in ((7, -0x8000), (8, 0), (9, 0x0001), (10, -0x7FFF), (11, 0x0080)):  # -0, +0, +denormal, -denormal (0x8001), min normal
        bits[:, col] = b
    tab_d = _up(md, tab, layout=ttnn.ROW_MAJOR_LAYOUT)
    ok_all = True
    for T in [int(v) for v in os.environ.get("DRAFT_S4_T", "5,10,20,4,6,8,12,16,24").split(",")]:
        ids = torch.randint(0, V, (T, 1), generator=g, dtype=torch.int32)
        tok = ttnn.from_torch(
            ids,
            device=md,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )

        def stock():
            e = ttnn.reshape(ttnn.embedding(tok, tab_d, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16), [T, 1, 1, 5120])
            return ttnn.to_layout(ttnn.concat([e, e, e, e], dim=2), ttnn.TILE_LAYOUT, dtype=ttnn.float32)

        hs = _host(stock())
        hsp = _host_padded(stock())
        special = {c: hex(int(hs[0, 0, 0, c].view(torch.int32)) & 0xFFFFFFFF) for c in (7, 8, 9, 10, 11)}
        res = {}
        for fl in (False, True):
            f = DF.stream4(tab_d, tok, flush_denorm=fl)
            ok_l, why_l = _cmp(hs, _host(f))
            ok_p, why_p = _cmp(hsp, _host_padded(f))
            res[fl] = (ok_l, ok_p, f"flush_denorm={fl}: {why_l}, padded {why_p}")
        best = True if res[True][0] and not res[False][0] else False
        ms_s, p_s = _trace_ms(md, stock)
        ms_f, p_f = _trace_ms(md, lambda: DF.stream4(tab_d, tok, flush_denorm=best))
        row = dict(
            T=T,
            bitexact=res[best][0],
            padded_bitexact=res[best][1],
            flush_denorm=best,
            why=[r[2] for r in res.values()],
            stock_special_bits=special,
            stock_ms=round(ms_s, 4),
            fused_ms=round(ms_f, 4),
            stock_progs=p_s,
            fused_progs=p_f,
        )
        _save("stream4", row)
        ok_all &= row["bitexact"]
    assert ok_all


class _NoGather:
    """mesh_config stand-in: sample_pair_rm's all-gather over the 8 mesh columns is the identity on one chip."""

    def allgather(self, t, ccl, axis, dim, **kw):
        return t


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
@torch.no_grad()
def test_argpack_one_chip(mesh_device):
    if "argpack" not in ONLY:
        pytest.skip("DRAFT_ONLY")
    md = mesh_device
    mc = _NoGather()
    ok_all = True
    for U in SERVED_U:
        R = 5 * U
        for case in ("random", "ties", "zeros", "neg_inf", "bf16"):
            g = torch.Generator().manual_seed(300 + 10 * U + len(case))
            full = torch.randn(1, 1, R, V8, generator=g) * 6.0
            bias = torch.randn(1, 1, U, V8, generator=g) * 0.5
            if case == "ties":
                full[..., [7, 3001, 8191, 12345, V8 - 1]] = 90.0
                bias[..., [7, 3001, 8191, 12345, V8 - 1]] = 0.0
            elif case == "zeros":
                full = -torch.rand(1, 1, R, V8, generator=g) - 1.0
                bias.zero_()
                full[..., 500] = -0.0
                full[..., 9000] = 0.0
            elif case == "neg_inf":
                full[...] = float("-inf")
                bias.zero_()
            elif case == "bf16":
                full = (torch.randn(1, 1, R, V8, generator=g) * 2.0).to(torch.bfloat16).float()
                bias = (torch.randn(1, 1, U, V8, generator=g) * 0.1).to(torch.bfloat16).float()
            # the markov loop's row-major logits: untilize once, slice step i's rows, add the untilized bias
            lt = _up(md, full, dtype=ttnn.float32)
            lrm = ttnn.to_layout(lt, ttnn.ROW_MAJOR_LAYOUT)
            bt = _up(md, bias, dtype=ttnn.float32)
            brm = ttnn.to_layout(bt, ttnn.ROW_MAJOR_LAYOUT)
            i = 2  # a middle block index
            lg = ttnn.add(ttnn.slice(lrm, [0, 0, i * U, 0], [1, 1, (i + 1) * U, V8]), brm)
            s = _host(DSV41DeviceHead.sample_pair_rm(None, lg, mc, None, tile_pairs=True))
            f = _host(DF.argpack(lg))
            f2 = _host(DF.argpack(lg))
            ok, why = _cmp(s, f)
            ok2, _ = _cmp(f, f2)
            row = dict(U=U, case=case, bitexact=ok, why=why, repeat_equal=ok2)
            if case == "random":
                ms_s, p_s = _trace_ms(md, lambda: DSV41DeviceHead.sample_pair_rm(None, lg, mc, None, tile_pairs=True))
                ms_f, p_f = _trace_ms(md, lambda: DF.argpack(lg))
                row.update(stock_ms=round(ms_s, 4), fused_ms=round(ms_f, 4), stock_progs=p_s, fused_progs=p_f)
            if not ok:
                row["stock_rows"] = s[0, 0, :U, [0, 32]].tolist()
                row["fused_rows"] = f[0, 0, :U, [0, 32]].tolist()
            _save("argpack", row)
            ok_all &= ok and ok2
            for t in (lt, lrm, bt, brm, lg):
                ttnn.deallocate(t)
    assert ok_all


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
@torch.no_grad()
def test_madd_one_chip(mesh_device):
    """DSV41_DRAFT_MADD: madd_argpack(lrm, i U, bias) vs argpack(add(slice(lrm), to_layout(bias, ROW_MAJOR))): the pair tile, and every sum
    (the kernel's debug output) against the stock ttnn.add result, bit for bit. The special case puts -0 / +0 pairs, denormals, overflow to inf,
    inf - inf, a NaN and round-to-nearest-even ties into fixed columns."""
    if "madd" not in ONLY:
        pytest.skip("DRAFT_ONLY")
    md = mesh_device
    ok_all = True
    for U in SERVED_U:
        R = 5 * U
        for case in ("random", "special", "ties", "bf16"):
            g = torch.Generator().manual_seed(1400 + 10 * U + len(case))
            full = torch.randn(1, 1, R, V8, generator=g) * 6.0
            bias = torch.randn(1, 1, U, V8, generator=g) * 0.5
            i = 2
            rows = slice(i * U, (i + 1) * U)
            if case == "special":
                f32 = lambda b: struct.unpack("<f", struct.pack("<I", b))[0]  # noqa: E731
                pairs = [
                    (-0.0, 0.0), (0.0, -0.0), (-0.0, -0.0), (f32(1), 0.0), (f32(1), f32(1)), (f32(0x80000001), f32(1)),
                    (3e38, 3e38), (float("inf"), float("-inf")), (float("nan"), 1.0), (1.0, 2.0 ** -24), (1.0 + 2.0 ** -23, 2.0 ** -24),
                    (-1.0, -(2.0 ** -24)), (f32(0x00800000), -f32(0x00000001)),
                ]
                for k, (a, b) in enumerate(pairs):
                    full[0, 0, rows, 100 + k] = a
                    bias[0, 0, :, 100 + k] = b
            elif case == "ties":
                full[..., [7, 3001, 8191, 12345, V8 - 1]] = 90.0
                bias[..., [7, 3001, 8191, 12345, V8 - 1]] = 0.0
            elif case == "bf16":
                full = (torch.randn(1, 1, R, V8, generator=g) * 2.0).to(torch.bfloat16).float()
                bias = (torch.randn(1, 1, U, V8, generator=g) * 0.1).to(torch.bfloat16).float()
            lt = _up(md, full, dtype=ttnn.float32)
            lrm = ttnn.to_layout(lt, ttnn.ROW_MAJOR_LAYOUT)
            bt = _up(md, bias, dtype=ttnn.float32)
            dbg = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, U, V8]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG)

            def stock():
                lg = ttnn.add(ttnn.slice(lrm, [0, 0, i * U, 0], [1, 1, (i + 1) * U, V8]), ttnn.to_layout(bt, ttnn.ROW_MAJOR_LAYOUT))
                return lg, DF.argpack(lg)

            lg, sp = stock()
            fp = DF.madd_argpack(lrm, i * U, bt, dbg=dbg)
            ok_p, why_p = _cmp(_host(sp), _host(fp))
            ok_s, why_s = _cmp(_host(lg), _host(dbg))
            row = dict(U=U, case=case, bitexact=ok_p and ok_s, why=[f"pair: {why_p}", f"sums: {why_s}"])
            if case == "random":
                ms_s, p_s = _trace_ms(md, lambda: stock()[1])
                ms_f, p_f = _trace_ms(md, lambda: DF.madd_argpack(lrm, i * U, bt))
                row.update(stock_ms=round(ms_s, 4), fused_ms=round(ms_f, 4), stock_progs=p_s, fused_progs=p_f)
            if case == "special":
                hs, hf = _host(lg)[0, 0, 0, 100:113], _host(dbg)[0, 0, 0, 100:113]
                row["special_stock_bits"] = [hex(int(v) & 0xFFFFFFFF) for v in hs.view(torch.int32)]
                row["special_fused_bits"] = [hex(int(v) & 0xFFFFFFFF) for v in hf.view(torch.int32)]
            _save("madd", row)
            ok_all &= row["bitexact"]
            for t in (lt, lrm, bt, dbg, lg):
                ttnn.deallocate(t)
    assert ok_all


def _pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-300))


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
def test_sdpa_sweep_one_chip(mesh_device):
    """The drafter's paged SDPA (DraftAttention.forward) at T_d = 5 / 10 / 20 over k_chunk x cores per head: time per call, bit-exactness
    against the served config (k_chunk 64, one core per head) and PCC of every config against a float64 reference. Not in the default
    DRAFT_ONLY: any change of k_chunk or cores reorders the online softmax, so the result is for the user's numerics decision."""
    if "sdpa" not in ONLY:
        pytest.skip("DRAFT_ONLY")
    md = mesh_device
    a = object.__new__(MTP.DraftAttention)
    a.mesh_device = md
    ckc = ttnn.init_device_compute_kernel_config(
        md.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )
    configs = [(int(c.split("x")[0]), int(c.split("x")[1])) for c in os.environ.get("DRAFT_SDPA_CFGS", "64x1,32x1,96x1,192x1,64x2,192x2").split(",")]
    for T in SERVED_TD:
        U = T // MTP.BLOCK
        g = torch.Generator().manual_seed(1500 + T)
        q = torch.randn(1, T, NH, HEAD_DIM, generator=g).to(torch.bfloat16)
        kc = torch.randn(U, 1, MTP.L_D, HEAD_DIM, generator=g).to(torch.bfloat16)
        mrow = MTP.draft_mask(512)
        front = [40 + 97 * u for u in range(U)]  # frontier positions: the first users' rings are partly empty
        mask = torch.stack([mrow[front[t % U]] for t in range(T)]).reshape(T, 1, 1, MTP.L_D).repeat(1, 1, NH, 1).to(torch.bfloat16)
        sink = torch.zeros(32, 32)
        sink[1:NH, 0] = torch.randn(NH - 1, generator=g) * 2.0
        scale = HEAD_DIM**-0.5
        qd, kd, md_ = _up(md, q), _up(md, kc), _up(md, mask)
        sd = _up(md, sink)
        pt = _i32(md, torch.arange(U).repeat(MTP.BLOCK).reshape(T, 1))
        # float64 reference: softmax over [scores + mask | sink * scale] (the kernel multiplies the sink by scale), V = K
        ref = torch.zeros(T, NH, HEAD_DIM, dtype=torch.float64)
        for t in range(T):
            K = kc[t % U, 0].double()
            s = q[0, t].double() @ K.T * scale + mask[t, 0].double()
            s = torch.cat([s, (sink[:NH, 0].double() * scale).reshape(NH, 1)], dim=1)
            p = torch.softmax(s, dim=1)
            ref[t] = p[:, :-1] @ K
        base = None
        for kch, mc in configs:
            n = T * mc
            pc = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(min(n, 8), (n + 7) // 8),
                q_chunk_size=0,
                k_chunk_size=kch,
                exp_approx_mode=False,
                max_cores_per_head_batch=mc,
            )

            def run():
                return ttnn.transformer.paged_scaled_dot_product_attention_decode(
                    qd, kd, kd, page_table_tensor=pt, is_causal=False, attn_mask=md_, attention_sink=sd, scale=scale,
                    program_config=pc, compute_kernel_config=ckc, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )

            row = {"T": T, "k_chunk": kch, "cores_per_head": mc}
            try:
                o = _host(run())[0, :, :NH].float()
                ms, progs = _trace_ms(md, run)
            except Exception as e:  # noqa: BLE001 (an L1 / config limit is a result of the sweep)
                row["error"] = str(e).splitlines()[0][:300]
                _save("sdpa", row)
                continue
            if base is None:
                base = o
            ok, txt = _cmp(o.to(torch.bfloat16), base.to(torch.bfloat16))
            row.update(
                ms=round(ms, 4), programs=progs, bitexact_vs_served=ok, diff_vs_served=txt,
                pcc_vs_ref=round(_pcc(o, ref), 8), pcc_vs_served=round(_pcc(o, base), 8),
                max_abs_vs_ref=round(float((o.double() - ref).abs().max()), 5),
            )
            _save("sdpa", row)


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
def test_confbf_one_chip(mesh_device):
    """DSV41_DRAFT_CONFBF: the confidence head with bf16 operands and fp32 output (the checkpoint's confidence weights, the pre-norm rows xb
    and the markov embeddings are all bf16) vs the stock fp32 operands (typecast(xb), conf_x fp32, me_all tilized as fp32), at R = 5 / 10 / 20,
    the [R,32] fp32 output bit for bit. The stock matmul is also timed with its operands in L1 (is the one-core matmul read-bound?)."""
    if "confbf" not in ONLY:
        pytest.skip("DRAFT_ONLY")
    md = mesh_device
    ckc = ttnn.init_device_compute_kernel_config(
        md.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )
    L1 = ttnn.L1_MEMORY_CONFIG
    for R in SERVED_TD:
        U = R // MTP.BLOCK
        for case in ("random", "wide"):
            g = torch.Generator().manual_seed(1600 + R + len(case))
            cw = (torch.randn(5376, generator=g) * 0.02).to(torch.bfloat16).float()
            xb = torch.randn(1, 1, R, 5120, generator=g)
            mes = [torch.randn(1, 1, U, 256, generator=g) * 0.5 for _ in range(MTP.BLOCK)]
            if case == "wide":  # every exponent range the bf16 operands can carry, signed zeros, a denormal weight
                xb = xb * torch.exp2(torch.randint(-60, 60, xb.shape, generator=g).float())
                xb[..., 7] = -0.0
                cw[11], cw[5125] = -0.0, 2.0**-130
            xb = xb.to(torch.bfloat16)
            pad = lambda v: torch.nn.functional.pad(v.reshape(-1, 1), (0, 31))  # noqa: E731
            cx32, cm32 = _up(md, pad(cw[:5120]).reshape(1, 1, 5120, 32), ttnn.float32), _up(md, pad(cw[5120:]).reshape(1, 1, 256, 32), ttnn.float32)
            cx16, cm16 = ttnn.typecast(cx32, ttnn.bfloat16), ttnn.typecast(cm32, ttnn.bfloat16)
            xd = _up(md, xb)
            md_rm = [_up(md, m, layout=ttnn.ROW_MAJOR_LAYOUT) for m in mes]

            def stock():
                me_all = ttnn.to_layout(ttnn.concat(md_rm, dim=2), ttnn.TILE_LAYOUT, dtype=ttnn.float32)
                return ttnn.add(
                    ttnn.matmul(ttnn.typecast(xd, ttnn.float32), cx32, compute_kernel_config=ckc),
                    ttnn.matmul(me_all, cm32, compute_kernel_config=ckc),
                )

            def fused():
                me_all = ttnn.to_layout(ttnn.concat(md_rm, dim=2), ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
                return ttnn.add(
                    ttnn.matmul(xd, cx16, compute_kernel_config=ckc, dtype=ttnn.float32),
                    ttnn.matmul(me_all, cm16, compute_kernel_config=ckc, dtype=ttnn.float32),
                )

            a, b = _host(stock()), _host(fused())
            ok, txt = _cmp(a, b)
            row = {"R": R, "case": case, "bitexact": ok, "diff": txt}
            if case == "random":
                x32 = ttnn.typecast(xd, ttnn.float32)
                x32l, cx32l = ttnn.to_memory_config(x32, L1), ttnn.to_memory_config(cx32, L1)
                row["stock_ms"], row["stock_programs"] = (round(v, 4) if isinstance(v, float) else v for v in _trace_ms(md, stock))
                row["fused_ms"], row["fused_programs"] = (round(v, 4) if isinstance(v, float) else v for v in _trace_ms(md, fused))
                row["mm_x_fp32_dram_ms"] = round(_trace_ms(md, lambda: ttnn.matmul(x32, cx32, compute_kernel_config=ckc))[0], 4)
                row["mm_x_fp32_l1_ms"] = round(_trace_ms(md, lambda: ttnn.matmul(x32l, cx32l, compute_kernel_config=ckc, memory_config=L1))[0], 4)
                row["mm_x_bf16_dram_ms"] = round(_trace_ms(md, lambda: ttnn.matmul(xd, cx16, compute_kernel_config=ckc, dtype=ttnn.float32))[0], 4)
            _save("confbf", row)


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
def test_router_pre_one_chip(mesh_device):
    """DSV41_DRAFT_ROUTER_PRE: DraftGate's add(logits, zero, softplus + sqrt activations) and add(score, bias) vs ``router_pre`` at T = 5 / 10 / 20,
    score and rank compared bit for bit with their padded tiles. Cases: the gate matmul of random rows, and constructed logits with signed zeros,
    the softplus threshold (20) and its neighbours, large negative values (exp underflow), denormals, a large range."""
    if "routerpre" not in ONLY:
        pytest.skip("DRAFT_ONLY")
    md = mesh_device
    L1 = ttnn.L1_MEMORY_CONFIG
    E = 128
    U, UT = ttnn.UnaryWithParam, ttnn.UnaryOpType
    acts = [U(UT.SOFTPLUS, 1.0, 20.0), U(UT.SQRT)]
    ckc = ttnn.init_device_compute_kernel_config(
        md.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )
    for T in SERVED_TD:
        for case in ("matmul", "special"):
            g = torch.Generator().manual_seed(1700 + T + len(case))
            bias = torch.randn(E, generator=g) * 0.3
            zero = _up(md, torch.zeros(1, 1, 1, E), dtype=ttnn.float32)
            bt = _up(md, bias.reshape(1, 1, 1, E), dtype=ttnn.float32)
            if case == "matmul":
                x = _up(md, torch.randn(1, 1, T, DIM, generator=g))
                w = _up(md, torch.randn(1, 1, DIM, E, generator=g) * 0.02)

                def logits_fn():
                    return ttnn.matmul(x, w, compute_kernel_config=ckc, dtype=ttnn.float32, core_grid=ttnn.CoreGrid(y=1, x=4), memory_config=L1)

            else:
                f32 = lambda b: struct.unpack("<f", struct.pack("<I", b))[0]  # noqa: E731
                lg = torch.randn(1, 1, T, E, generator=g) * 8.0
                special = [0.0, -0.0, 20.0, 19.999998, 20.000002, -20.0, -87.0, -88.7, -100.0, -1e30, 1e30, f32(1), -f32(1), 2.0**-126, 1e-30, 88.0, 1e10]
                for k, v in enumerate(special):
                    lg[0, 0, :, 3 + k] = v
                lg[0, 0, :, 40:56] = torch.linspace(-30.0, 30.0, 16)
                lt = ttnn.to_memory_config(_up(md, lg, dtype=ttnn.float32), L1)

                def logits_fn():
                    return ttnn.clone(lt, memory_config=L1)

            def stock():
                lgt = logits_fn()
                score = ttnn.add(lgt, zero, input_tensor_a_activations=acts, memory_config=L1)
                ttnn.deallocate(lgt)
                return score, ttnn.add(score, bt, memory_config=L1)

            def fused():
                lgt = logits_fn()
                out = DF.router_pre(lgt, zero, bt)
                ttnn.deallocate(lgt)
                return out

            (s0, r0), (s1, r1) = stock(), fused()
            oks, txs = _cmp(_host_padded(s0), _host_padded(s1))
            okr, txr = _cmp(_host_padded(r0), _host_padded(r1))
            row = {"T": T, "case": case, "bitexact": oks and okr, "score": txs, "rank": txr}
            ms0, p0 = _trace_ms(md, stock)
            ms1, p1 = _trace_ms(md, fused)
            row.update(stock_ms=round(ms0, 4), stock_programs=p0, fused_ms=round(ms1, 4), fused_programs=p1)
            _save("routerpre", row)


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
def test_confq_one_chip(mesh_device):
    """DSV41_DRAFT_CONFQ: DSparkDrafter._conf_quant (slice, sigmoid, multiply by 65535, untilize, typecast uint32, reshape) vs ``conf_quant`` at
    R = 5 / 10 / 20 (and 8 rows carried for 5), the uint32 [1, R] outputs bit for bit. Cases: random logits, and special logits (signed zeros,
    saturation, tiny values, values whose 65535 * sigmoid lands next to a rounding boundary)."""
    if "confq" not in ONLY:
        pytest.skip("DRAFT_ONLY")
    md = mesh_device
    for R, rows in ((5, 5), (5, 8), (10, 10), (20, 20)):
        for case in ("random", "special"):
            g = torch.Generator().manual_seed(1800 + 10 * R + rows + len(case))
            c = torch.randn(1, 1, rows, 32, generator=g) * 4.0
            if case == "special":
                vals = [0.0, -0.0, 100.0, -100.0, 1e-30, -1e-30, 17.0, -17.0, 30.0, -30.0, 1e-7, -1e-7]
                half = [0.5, 1.5, 2.5, 100.5, 32766.5, 32767.5, 65532.5, 65533.5, 65534.5]  # logits whose exact 65535 * sigmoid is v
                vals += [float(torch.log(torch.tensor(v / (65535.0 - v), dtype=torch.float64))) for v in half]
                for r in range(R):
                    c[0, 0, r, 0] = vals[r % len(vals)] if r < len(vals) else vals[(r * 7) % len(vals)]
            ct = _up(md, c, dtype=ttnn.float32)

            def stock():
                cs = ttnn.slice(ct, [0, 0, 0, 0], [1, 1, R, 1])
                q = ttnn.multiply(ttnn.sigmoid(cs), 65535.0)
                q = ttnn.typecast(ttnn.to_layout(ttnn.reshape(q, [R, 1]), ttnn.ROW_MAJOR_LAYOUT), ttnn.uint32)
                return ttnn.reshape(q, [1, R])

            def fused():
                return DF.conf_quant(ct, R, 65535.0)

            a, b = _host(stock()), _host(fused())
            ok, txt = _cmp(a.to(torch.int64), b.to(torch.int64))
            row = {"R": R, "rows": rows, "case": case, "bitexact": ok, "diff": txt, "stock": a.flatten()[:8].tolist(), "fused": b.flatten()[:8].tolist()}
            if case == "random":
                ms0, p0 = _trace_ms(md, stock)
                ms1, p1 = _trace_ms(md, fused)
                row.update(stock_ms=round(ms0, 4), stock_programs=p0, fused_ms=round(ms1, 4), fused_programs=p1)
            _save("confq", row)
