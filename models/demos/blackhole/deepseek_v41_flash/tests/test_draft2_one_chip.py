# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One chip (device or ttsim): the opt2 drafter / sampler fusions (lever draft2) against the stock op chains they replace, bit for bit.

sgreedy (DSV41_SAMP_ARGPACK): the spec sampler trace S's exact greedy tokens. Stock = ``DSV41DeviceSampler._greedy`` (the shared sampler's greedy
    helper: max, row-major argmax, typecasts, concat, all-gather, best-column argmax, gather arithmetic) vs argtile + all-gather + pair_tok, at the
    verify rows T = U (k + 1) of B = 4 / 8 / 16 x k = 3 / 5, 8 vocab columns of V = 16160 (the all-gather done on the host). Compared: the fp32
    [T,1] base the blend reads (``typecast(to_layout(tok, TILE), fp32)`` for the fused path) and the tokens against torch.argmax.
sfin (DSV41_SAMP_FIN): the shared sampler's tail (slot slice, typecasts, to_layouts, greedy / drawn blend, copy into a_in) vs ``samp_finish``,
    drawn tokens uint32 and int32, greedy flags random 0.0 / 1.0, all-greedy and all-sampled rows.
mchain (DSV41_DRAFT_MCHAIN): the drafter's 5 markov steps. Stock per step: bias matmul, madd_argpack per vocab column, all-gather (host),
    pair_select (tile_out), and at the end the token concat and the me_all tilize; fused: markov_step per column, all-gather (host),
    markov_final. Compared: every step's pair tile of every column, the 5U draft tokens, the bf16 TILE me_all [R, 256]. D2_MC_CFG
    ("<cols>x<shard>:<U list>;..."), D2_MC_CASES (random / ties / bf16), D2_MC_TRID (1 / 0: the head stream's transaction-id pipelining).
Comparison: integer views (catches -0.0 vs +0.0). Time (device only, D2_SIM unset): each variant captured D2_K times in one trace, D2_REPS
replays (median of 3) -> ms per call.
Run: pytest on a device (mesh_device (1, 1)), or ``python tests/test_draft2_one_chip.py`` under ttsim (opens a 1x1 mesh itself, no trace).
xmm (DSV41_XMM): the exact skinny matmul vs ttnn.matmul / ttnn.linear (D2_XMM_CFG, see _xmm_cfgs).
meanpad (DSV41_HEAD_MEANPAD): the verify head's mean with x * x over the full tile (one reduce) vs clone + fill_pad + reduce (D2_MP_T).
b1fuse (DSV41_SPLIT_B1FUSE): trace B1's glue (ctrl slices, accept_glue, keep copies, pack1 concat) vs b1_glue, U 1 / 2 / 4 x n 4 / 6.
ctrlsplit (DSV41_CTRL_SPLIT): the round's tokens / positions from ctrl (slice + typecast, slice + reshape) vs ctrl_split.
Env: D2_ONLY (comma list of sgreedy / sfin / mchain / xmm / meanpad / b1fuse / ctrlsplit), D2_K (default 16), D2_REPS (default 20), D2_OUT (json results file), D2_SIM=1 (no timing).
"""

import json
import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import draft_fused as DF
from models.demos.blackhole.deepseek_v41_flash.tt.device_sampler import DSV41DeviceSampler
from ttnn import _ttnn

K = int(os.environ.get("D2_K", "16"))
REPS = int(os.environ.get("D2_REPS", "20"))
ONLY = os.environ.get("D2_ONLY", "sgreedy,sfin,mchain,xmm,meanpad,b1fuse,ctrlsplit").split(",")
OUT = os.environ.get("D2_OUT", "")
SIM = os.environ.get("D2_SIM", "0") == "1"
V8 = 16160
SERVED_T = (4, 6, 8, 12, 16, 24)  # U (k + 1): U = 1 / 2 / 4 x k = 3 / 5
RES = {}
PARAMS = [pytest.param({"l1_small_size": 16384, "trace_region_size": 200_000_000}, id="t")]


def _log(m):
    print(m, flush=True)


def _save(key, row):
    RES.setdefault(key, []).append(row)
    _log(f"DRAFT2_1C {key} {json.dumps(row)}")
    if OUT:
        os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
        json.dump(RES, open(OUT, "w"), indent=1)


def _host(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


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
    return False, f"{int((ia != ib).sum())} of {a.numel()} differ"


def _up(md, t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT):
    tt = {
        ttnn.bfloat16: torch.bfloat16,
        ttnn.float32: torch.float32,
        ttnn.uint32: torch.int32,
        ttnn.int32: torch.int32,
    }[dtype]
    return ttnn.from_torch(
        t.to(tt).contiguous(),
        device=md,
        dtype=dtype,
        layout=layout,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(md),
    )


def _trace_ms(md, fn, k=K, reps=REPS):
    """fn captured k times in one trace -> (ms per call, programs per call); (None, programs) under ttsim (no trace)."""
    o0 = int(_ttnn.get_device_operation_id())
    fn()
    ttnn.synchronize_device(md)
    progs = int(_ttnn.get_device_operation_id()) - o0
    if SIM:
        return None, progs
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


class _Gathered(Exception):
    pass


class _HostGather:
    """mesh_config stand-in for the 8-column all-gather on one chip: records the gathered piece and raises _Gathered while ``ret`` is unset;
    then returns ``ret`` (the 8 columns' pieces concatenated on the host and uploaded)."""

    def __init__(self):
        self.rec, self.ret = [], None

    def allgather(self, t, ccl, axis, dim, **kw):
        self.rec.append(t)
        if self.ret is None:
            raise _Gathered
        return self.ret


def _logit_case(T, case, g):
    full = torch.randn(T, 8 * V8, generator=g) * 6.0
    if case == "ties":
        full[:, [V8 + 8191, V8 + 100, 3 * V8 + 7, 5 * V8 + 12345, 7 * V8 + V8 - 1]] = 90.0
    elif case == "ties_in_col":
        full[:, [2 * V8 + 31, 2 * V8 + 32, 2 * V8 + 9000]] = 77.0
    elif case == "zeros":
        full = -torch.rand(T, 8 * V8, generator=g) - 1.0
        full[:, 600] = -0.0
        full[:, 700] = 0.0
        full[:, V8 + 9000] = 0.0
        full[:, 2 * V8 + 500] = -0.0
    elif case == "neg_inf":
        full[...] = float("-inf")
    elif case == "bf16":
        full = (torch.randn(T, 8 * V8, generator=g) * 2.0).to(torch.bfloat16).float()
    elif case == "nan":
        full[T // 2, 4 * V8 + 50] = float("nan")
    return full


def _greedy_helper(md, T, mc):
    """The shared sampler's greedy helper (``DSV41DeviceSampler._greedy``) with only the attributes that method reads, 8 columns of V8."""
    h = object.__new__(DSV41DeviceSampler)
    h.md, h.mc, h.ccl, h.T, h.cols, h.shard = md, mc, None, T, 8, V8
    h.col_ids = _up(md, torch.arange(8, dtype=torch.float32).reshape(1, 1, 1, 8))
    return h


def case_sgreedy(md):
    ok_all = True
    for T in SERVED_T:
        for case in ("random", "ties", "ties_in_col", "zeros", "neg_inf", "bf16", "nan"):
            g = torch.Generator().manual_seed(4100 + T * 10 + len(case))
            full = _logit_case(T, case, g)
            lts = [_up(md, full[:, c * V8 : (c + 1) * V8].reshape(1, 1, T, V8)) for c in range(8)]
            # stock: the greedy helper's per-column half on each column, the gather on the host, then its tail
            hs = _HostGather()
            helper = _greedy_helper(md, T, hs)
            for lt in lts:
                try:
                    helper._greedy(lt, with_min=False)
                except _Gathered:
                    pass
            hs.ret = _up(md, torch.cat([_host(p).float() for p in hs.rec[:8]], dim=3))
            base_s = _host(ttnn.reshape(helper._greedy(lts[0], with_min=False)[2], [T, 1]))
            # fused: argtile per column, the gather on the host, pair_tok, then the adapter's base conversion
            pf = _up(md, torch.cat([_host(DF.argtile(lt)).float() for lt in lts], dim=3))
            tok_f = DF.pair_tok(pf, V8)
            base_f = _host(ttnn.typecast(ttnn.to_layout(tok_f, ttnn.TILE_LAYOUT), ttnn.float32))
            ok, why = _cmp(base_s, base_f)
            ref = torch.argmax(torch.nan_to_num(full, nan=float("inf")), dim=-1).to(torch.float32).reshape(T, 1)
            row = dict(
                T=T,
                case=case,
                bitexact=ok,
                base=why,
                fused_eq_torch=bool(torch.equal(base_f, ref)),
                stock_eq_torch=bool(torch.equal(base_s, ref)),
            )
            if not ok:
                row["stock"] = base_s.reshape(-1).tolist()[:8]
                row["fused"] = base_f.reshape(-1).tolist()[:8]
            if case == "random":

                def stock():
                    hs.rec.clear()
                    return helper._greedy(lts[0], with_min=False)

                def fused():
                    t = DF.pair_tok(pf, V8)
                    DF.argtile(lts[0])
                    return ttnn.typecast(ttnn.to_layout(t, ttnn.TILE_LAYOUT), ttnn.float32)

                ms_s, p_s = _trace_ms(md, stock)
                ms_f, p_f = _trace_ms(md, fused)
                row.update(
                    stock_ms=ms_s, stock_progs=p_s, fused_ms=ms_f, fused_progs=p_f, note="without the all-gather"
                )
            _save("sgreedy", row)
            ok_all &= ok or case == "nan"
            for t in lts + [hs.ret, pf]:
                ttnn.deallocate(t)
    return ok_all


def _stock_tail(drawn, params, base_tok, T, a_in, slots=32):
    """SharedSamplerAdapter.run after TTSampling.forward (base from the step trace / pair_tok), then forward_sampler's copy into a_in."""
    tok_s = ttnn.reshape(ttnn.slice(ttnn.reshape(drawn, [1, 1, 1, slots]), [0, 0, 0, 0], [1, 1, 1, T]), [T, 1])
    tok_s = ttnn.typecast(ttnn.to_layout(ttnn.typecast(tok_s, ttnn.uint32), ttnn.TILE_LAYOUT), ttnn.float32)
    greedy = ttnn.reshape(ttnn.slice(params, [0, 0, 0, 4], [1, 1, T, 5]), [T, 1])
    base = ttnn.typecast(ttnn.to_layout(base_tok, ttnn.TILE_LAYOUT), ttnn.float32)
    tok = ttnn.add(ttnn.multiply(greedy, base), ttnn.multiply(ttnn.subtract(1.0, greedy), tok_s))
    ttnn.copy(ttnn.to_layout(ttnn.typecast(tok, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT), a_in)
    return a_in


def case_sfin(md):
    ok_all = True
    for T in SERVED_T:
        for ddt in (ttnn.uint32, ttnn.int32):
            for gcase in ("mixed", "all_greedy", "all_sampled"):
                g = torch.Generator().manual_seed(5100 + T * 10 + len(gcase) + (ddt == ttnn.int32))
                drawn = torch.randint(0, 129280, (1, 1, 1, 32), generator=g)
                base = torch.randint(0, 129280, (T, 1), generator=g)
                prm = torch.rand(1, 1, T, 32, generator=g)
                gr = {
                    "mixed": (torch.rand(T, generator=g) < 0.5).float(),
                    "all_greedy": torch.ones(T),
                    "all_sampled": torch.zeros(T),
                }[gcase]
                prm[0, 0, :, 4] = gr
                d_t = _up(md, drawn, ddt, ttnn.ROW_MAJOR_LAYOUT)
                p_t = _up(md, prm)
                b_t = _up(md, base, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
                a_s = _up(md, torch.full((T, 1), 7), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
                a_f = _up(md, torch.full((T, 1), 9), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
                _stock_tail(d_t, p_t, b_t, T, a_s)
                assert DF.samp_finish_ok(d_t, p_t, b_t, a_f, T)
                DF.samp_finish(d_t, p_t, b_t, a_f, T)
                hs, hf = _host(a_s), _host(a_f)
                ok, why = _cmp(hs, hf)
                want = torch.where(gr.reshape(T, 1) > 0, base, drawn.reshape(-1)[:T].reshape(T, 1)).to(hs.dtype)
                row = dict(
                    T=T, drawn=str(ddt), greedy=gcase, bitexact=ok, a_in=why, fused_eq_want=bool(torch.equal(hf, want))
                )
                if T == 8 and ddt == ttnn.uint32 and gcase == "mixed":
                    ms_s, p_s = _trace_ms(md, lambda: _stock_tail(d_t, p_t, b_t, T, a_s))
                    ms_f, p_f = _trace_ms(md, lambda: DF.samp_finish(d_t, p_t, b_t, a_f, T))
                    row.update(stock_ms=ms_s, stock_progs=p_s, fused_ms=ms_f, fused_progs=p_f)
                _save("sfin", row)
                ok_all &= ok and row["fused_eq_want"]
                for t in (d_t, p_t, b_t, a_s, a_f):
                    ttnn.deallocate(t)
    return ok_all


# ---- mchain: the markov chain of the drafter, stock steps (bias matmul, madd_argpack, gather, pair_select) vs markov_step / markov_final
MC_CFG = os.environ.get(
    "D2_MC_CFG", "8x16160:1,2,4"
)  # "<cols>x<shard>:<U list>;..." (one chip emulates the columns; the gather on the host)


def _mc_cfgs():
    out = []
    for part in [p for p in MC_CFG.split(";") if p]:
        cs, _, us = part.partition(":")
        cols, shard = (int(x) for x in cs.split("x"))
        out += [(cols, shard, int(u)) for u in us.split(",")]
    return out


def _gather_up(md, pairs):
    """the all-gather of the per-column pair tiles [1,1,U,64] along dim 3, on the host"""
    return _up(md, torch.cat([_host(p).float() for p in pairs], dim=3))


def _mc_inputs(md, cols, shard, U, R, case, g):
    V = cols * shard
    emb = (torch.randn(V, 256, generator=g) * 0.5).to(torch.bfloat16)
    emb[:, 7] = -0.0
    emb[:, 9] = 0.0
    emb[3::5, 100] = -0.0
    heads, lrms, full = [], [], []
    for c in range(cols):
        hm = (torch.randn(256, shard, generator=g) * 0.08).to(torch.bfloat16)
        lg = torch.randn(R, shard, generator=g) * 4.0
        if case == "ties":
            lg[:, 5] = 40.0
            lg[:, shard - 1] = 40.0
            hm[:, 5] = 0.0
            hm[:, shard - 1] = 0.0
        elif case == "bf16":
            lg = lg.to(torch.bfloat16).float()
        heads.append(hm)
        lrms.append(lg)
    if case == "ties":  # equal maxima in several columns: the lowest column must win (all columns tie at 40 + 0)
        pass
    tok_rows = torch.randint(0, V, (5 * U, 1), generator=g, dtype=torch.int32)
    dev = dict(
        emb=_up(md, emb, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
        heads=[_up(md, h.reshape(1, 1, 256, shard), ttnn.bfloat16) for h in heads],
        lrms=[_up(md, l.reshape(1, 1, R, shard), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT) for l in lrms],
        tok=_up(md, tok_rows, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
    )
    return dev


def _mc_stock(md, d, cols, shard, U, R, ckc):
    from models.demos.blackhole.deepseek_v41_flash.tt.pair_select import pair_select

    T = 5 * U
    tok = ttnn.slice(d["tok"], [0, 0], [U, 1])
    me_next = me_next_t = None
    toks, mes, pairs = [], [], []
    for i in range(5):
        if me_next is not None:
            me_rm = me_next
        else:
            me_rm = ttnn.reshape(
                ttnn.embedding(tok, d["emb"], layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16), [1, 1, U, 256]
            )
        mes.append(me_rm)
        me = me_next_t if me_next_t is not None else ttnn.to_layout(me_rm, ttnn.TILE_LAYOUT)
        pc = []
        for c in range(cols):
            bias = ttnn.matmul(me, d["heads"][c], compute_kernel_config=ckc, dtype=ttnn.float32)
            pc.append(DF.madd_argpack(d["lrms"][c], i * U, bias))
        pairs.append([_host(p) for p in pc])
        pg = _gather_up(md, pc)
        if i + 1 < 5:
            tok, me_next, me_next_t = pair_select(pg, shard, d["emb"], tile_pairs=True, tile_out=True)
        else:
            tok, me_next = pair_select(pg, shard, d["emb"], tile_pairs=True)
        toks.append(tok)
    pad = [_up(md, torch.zeros(1, 1, R - T, 256), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)] if R != T else []
    me_all = ttnn.to_layout(ttnn.concat(mes + pad, dim=2), ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
    drafts = ttnn.concat(toks, dim=0)
    return pairs, _host(drafts), _host(me_all)


def _mc_fused(md, d, cols, shard, U, R, trid):
    T = 5 * U
    drafts, me_all = DF.mchain_alloc(md, U, R)
    src = d["tok"]
    pairs = []
    for i in range(5):
        pc = [
            DF.markov_step(i, src, d["lrms"][c], d["heads"][c], d["emb"], shard, cols, U, T, drafts, me_all, trid=trid)
            for c in range(cols)
        ]
        pairs.append([_host(p) for p in pc])
        src = _gather_up(md, pc)
    DF.markov_final(src, d["emb"], shard, cols, U, T, drafts)
    return pairs, _host(drafts), _host(me_all)


def case_mchain(md):
    ckc = ttnn.init_device_compute_kernel_config(
        md.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    ok_all = True
    trids = [int(x) for x in os.environ.get("D2_MC_TRID", "1").split(",")]
    for cols, shard, U in _mc_cfgs():
        T = 5 * U
        R = 8 if 5 <= T <= 7 else T
        for case in os.environ.get("D2_MC_CASES", "random,ties,bf16").split(","):
            g = torch.Generator().manual_seed(5200 + cols * 100 + U * 10 + len(case))
            d = _mc_inputs(md, cols, shard, U, R, case, g)
            p_s, dr_s, me_s = _mc_stock(md, d, cols, shard, U, R, ckc)
            for trid in trids:
                p_f, dr_f, me_f = _mc_fused(md, d, cols, shard, U, R, trid)
                pair_ok = all(_cmp(a, b)[0] for sa, sb in zip(p_s, p_f) for a, b in zip(sa, sb))
                bad_steps = [
                    i for i, (sa, sb) in enumerate(zip(p_s, p_f)) if not all(_cmp(a, b)[0] for a, b in zip(sa, sb))
                ]
                dr_ok, dr_txt = _cmp(dr_s.reshape(-1), dr_f.reshape(-1))
                me_ok, me_txt = _cmp(me_s.reshape(R, 256), me_f.reshape(R, 256))
                ok = pair_ok and dr_ok and me_ok
                ok_all &= ok
                row = dict(
                    cols=cols,
                    shard=shard,
                    U=U,
                    R=R,
                    case=case,
                    trid=trid,
                    bitexact=ok,
                    pairs=pair_ok,
                    bad_steps=bad_steps,
                    drafts=dr_txt,
                    me_all=me_txt,
                    drafts_stock=dr_s.reshape(-1).tolist()[:10],
                    drafts_fused=dr_f.reshape(-1).tolist()[:10],
                )
                if case == "random" and trid == trids[0]:
                    lr, hd, em, tk = d["lrms"][0], d["heads"][0], d["emb"], d["tok"]
                    me_t = ttnn.to_layout(
                        ttnn.reshape(
                            ttnn.embedding(
                                ttnn.slice(tk, [0, 0], [U, 1]), em, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16
                            ),
                            [1, 1, U, 256],
                        ),
                        ttnn.TILE_LAYOUT,
                    )
                    from models.demos.blackhole.deepseek_v41_flash.tt.pair_select import pair_select

                    dr2, me2 = DF.mchain_alloc(md, U, R)
                    pg = _gather_up(
                        md,
                        [DF.madd_argpack(lr, 0, ttnn.matmul(me_t, hd, compute_kernel_config=ckc, dtype=ttnn.float32))]
                        * cols,
                    )

                    def stock_step():
                        b = ttnn.matmul(me_t, hd, compute_kernel_config=ckc, dtype=ttnn.float32)
                        DF.madd_argpack(lr, U, b)
                        pair_select(pg, shard, em, tile_pairs=True, tile_out=True)

                    row["stock_ms"], row["stock_progs"] = _trace_ms(md, stock_step)
                    row["fused_ms"], row["fused_progs"] = _trace_ms(
                        md, lambda: DF.markov_step(1, pg, lr, hd, em, shard, cols, U, T, dr2, me2, trid=trid)
                    )
                    row["note"] = "one step without the all-gather: matmul + madd + pair_select vs markov_step"
                _save("mchain", row)
    return ok_all


# ---- xmm (DSV41_XMM): the exact skinny matmul vs the stock 1D-multicast matmul ----------------------------------------
def _xmm_cfgs():
    """D2_XMM_CFG: ';'-separated mode:T:K:N:wdt[:max_cores]; mode head (auto config, HiFi2, packer L1 acc, fp32 out = the LM head call),
    headrm (the same + row-major fp32 output = the drafter head's untilized logits), lin (1D config of attention._cfg_1d(K, N, max_cores),
    HiFi4, fp32 accumulation, no L1 acc, bf16 out = the drafter's attention projections), sh (the same with shared_expert_v2._cfg1d,
    sh:T:K:N:wdt:per_core_N:in0_block_w = the shared-expert linears), conf / gate / wkv (xmm_spill vs the drafter's spill-path matmuls, see
    case_xmm)."""
    d = "head:8:5120:1024:bfp8;headrm:10:5120:1024:bfp8;lin:10:5120:1792:bfp8:64;lin:10:1280:2048:bfp8:32;head:4:128:256:bfp8;head:4:64:256:bf16;head:6:96:320:bfp8;lin:5:512:512:bf16:8"
    out = []
    for part in [p for p in os.environ.get("D2_XMM_CFG", d).split(";") if p]:
        f = part.split(":")
        out.append((f[0], int(f[1]), int(f[2]), int(f[3]), f[4], tuple(int(v) for v in f[5:]) or (0,)))
    return out


def case_xmm(md):
    from models.demos.blackhole.deepseek_v41_flash.tt.attention import _cfg_1d

    g = torch.Generator().manual_seed(7)
    ok_all = True
    for mode, T, Kd, N, wdt, mc in _xmm_cfgs():
        wt = {"bfp8": ttnn.bfloat8_b, "bf16": ttnn.bfloat16}[wdt]
        x_h = torch.randn(1, 1, T, Kd, generator=g).to(torch.bfloat16)
        w_h = (torch.randn(1, 1, Kd, N, generator=g) / (Kd**0.5)).to(torch.bfloat16)
        x = _up(md, x_h, ttnn.bfloat16)
        w = ttnn.from_torch(
            w_h,
            device=md,
            dtype=wt,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
        spill = None
        if mode in ("conf", "gate", "wkv"):
            # xmm_spill vs the drafter's spill-path matmuls (HiFi4 / fp32 / no L1 acc): conf_x (auto config, 1 output tile), the MoE gate
            # (core_grid 1x4, fp32 out in L1, in0_block_w 40), wkv_cat (core_grid 2x8, bf16 out, in0_block_w 10); xmm uses its own block width
            fid, l1acc = ttnn.MathFidelity.HiFi4, False
            odt = ttnn.bfloat16 if mode == "wkv" else ttnn.float32
            ckc = ttnn.init_device_compute_kernel_config(
                md.arch(), math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
            )
            kw = {}
            if mode == "gate":
                x = ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
                kw = dict(core_grid=ttnn.CoreGrid(y=1, x=4), memory_config=ttnn.L1_MEMORY_CONFIG)
            elif mode == "wkv":
                kw = dict(core_grid=ttnn.CoreGrid(y=2, x=8))
            bw = max(d for d in range(1, 9) if (Kd // 32) % d == 0)
            stock = lambda: ttnn.matmul(x, w, compute_kernel_config=ckc, dtype=odt, **kw)  # noqa: E731
            spill = lambda: DF.xmm_spill(  # noqa: E731
                f"test_{mode}", x, w, ckc, odt, memory_config=kw.get("memory_config")
            )
        elif mode in ("head", "headrm"):
            fid, l1acc, odt = ttnn.MathFidelity.HiFi2, True, ttnn.float32
            ckc = ttnn.init_device_compute_kernel_config(
                md.arch(), math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
            )
            bw = 2 if (Kd // 32) % 2 == 0 else 1
            stock = lambda: ttnn.matmul(x, w, compute_kernel_config=ckc, dtype=ttnn.float32)  # noqa: E731
            if mode == "headrm":
                s0 = stock
                stock = lambda: ttnn.to_layout(s0(), ttnn.ROW_MAJOR_LAYOUT)  # noqa: E731
        else:
            fid, l1acc, odt = ttnn.MathFidelity.HiFi4, False, ttnn.bfloat16
            ckc = ttnn.init_device_compute_kernel_config(
                md.arch(), math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
            )
            if mode == "sh":  # shared_expert_tp's 1D configs: sh:T:K:N:wdt:per_core_N:in0_block_w
                from models.demos.blackhole.deepseek_v41_flash.tt.shared_expert_v2 import _cfg1d

                pc = _cfg1d((12, 8), N // 32, mc[0], Kd // 32, mc[1])
            else:
                pc = _cfg_1d(Kd, N, mc[0])
            bw = int(pc.in0_block_w)
            stock = lambda: ttnn.linear(x, w, compute_kernel_config=ckc, program_config=pc)  # noqa: E731
        ok = DF.xmm_ok(x, w, bw, odt, True)
        row = {"mode": mode, "T": T, "K": Kd, "N": N, "wdt": wdt, "bw": bw, "xmm_ok": ok}
        if not ok:
            ok_all = False
            _save("xmm", row)
            continue
        fused = spill or (lambda: DF.xmm(x, w, bw, fid, True, l1acc, odt, out_rm=(mode == "headrm")))  # noqa: E731
        skip = os.environ.get(
            "D2_XMM_SKIP", ""
        )  # debug: "fused" / "stock" runs only the other one (compared with itself)
        if skip == "fused":
            fused = stock
        elif skip == "stock":
            stock = fused
        _log(f"xmm {mode} T{T} K{Kd} N{N}: fused")
        b = _host(fused())
        _log(f"xmm {mode} T{T} K{Kd} N{N}: stock")
        a = _host(stock())
        a, b = a[..., :T, :N], b[..., :T, :N]
        eq, txt = _cmp(a, b)
        ref = (x_h.float() @ ttnn.to_torch(ttnn.get_device_tensors(w)[0]).float())[..., :T, :N]
        row.update(bitexact=eq, cmp=txt, max_abs_vs_torch=float((b.float() - ref).abs().max()))
        if not eq:
            d = (_bits(a) != _bits(b)).nonzero()[:5].tolist()
            row["first_diffs"] = d
        ms_s, pg_s = _trace_ms(md, stock)
        ms_f, pg_f = _trace_ms(md, fused)
        row.update(stock_ms=ms_s, stock_progs=pg_s, fused_ms=ms_f, fused_progs=pg_f)
        ok_all = ok_all and eq
        _save("xmm", row)
        # D2_XMM_SWEEP="depth:chunk_kb:nt:senders;...": the same call timed (and bit-checked) with other xmm geometries (0 = default)
        sweep_modes = os.environ.get("D2_XMM_SWEEP_MODES", "head,headrm,wkv").split(",")
        for sw in [v for v in os.environ.get("D2_XMM_SWEEP", "").split(";") if v and not SIM and mode in sweep_modes]:
            keys = ("DSV41_XMM_DEPTH", "DSV41_XMM_CHUNK_KB", "DSV41_XMM_NT", "DSV41_XMM_SENDERS")
            old_env = {k: os.environ.get(k) for k in keys}
            for k, v in zip(keys, sw.split(":")):
                if v != "0":
                    os.environ[k] = v
            try:
                eq2, _ = _cmp(a, _host(fused())[..., :T, :N])
                ms2, _ = _trace_ms(md, fused)
                _save(
                    "xmm_sweep",
                    {
                        "mode": mode,
                        "T": T,
                        "K": Kd,
                        "N": N,
                        "geom": sw,
                        "bitexact": eq2,
                        "fused_ms": ms2,
                        "stock_ms": ms_s,
                    },
                )
                ok_all = ok_all and eq2
            finally:
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
    return ok_all


def case_meanpad(md):
    """DSV41_HEAD_MEANPAD: the verify head's collapse (head_collapse_fused) -> ttnn.mean -> head_norm_apply chain with x * x of T rows (stock:
    clone + fill_implicit_tile_padding + reduce) vs x * x over the full tile (one reduce). Compared: the mean's first T rows and the bf16 norm
    output, bit for bit; programs and time per chain."""
    ok_all = True
    D, eps = 5120, 1e-6
    g = torch.Generator().manual_seed(7)
    ts = [int(v) for v in os.environ.get("D2_MP_T", ",".join(str(t) for t in SERVED_T)).split(",")]
    for T in ts:
        for case in ("random", "wide", "inf_row"):
            pre = torch.randn(T, 1, 1, 4, generator=g)
            st = torch.randn(T, 1, 4, D, generator=g) * (30.0 if case == "wide" else 1.0)
            if case == "inf_row":
                st[T // 2, 0, :, 7] = float("inf")
            w = torch.randn(1, 1, 1, D, generator=g)
            pre_t, st_t, w_t = _up(md, pre), _up(md, st), _up(md, w)
            w_rows = ttnn.repeat(w_t, [1, 1, 32, 1])
            if not DF.head_collfuse_ok(pre_t, st_t):
                _log(f"meanpad T{T}: head_collfuse_ok False, skipped")
                continue
            res = {}

            def run(xx_rows):
                x, xx = DF.head_collapse_fused(pre_t, st_t, xx_rows=xx_rows)
                ms = ttnn.mean(xx, dim=-1, keepdim=True)
                ok = DF.head_norm_ok(x, ms, w_t, ms_rows=None if int(ms.shape[2]) == T else int(ms.shape[2]))
                return ms, DF.head_norm_apply(x, ms, w_rows, eps), ok

            for tag, xr in (("stock", None), ("pad", 32)):
                ms, out, ok = run(xr)
                res[tag] = (_host(ms)[:, :, :T, :], _host(out), ok)
            b1, t1 = _cmp(res["stock"][0], res["pad"][0])
            b2, t2 = _cmp(res["stock"][1], res["pad"][1])
            ok = b1 and b2 and res["stock"][2] and res["pad"][2]
            row = dict(T=T, case=case, bitexact=ok, mean=t1, out=t2, norm_ok=[res["stock"][2], res["pad"][2]])
            if case == "random":
                for tag, xr in (("stock", None), ("pad", 32)):
                    ms_, progs = _trace_ms(md, lambda xr=xr: run(xr))
                    row[f"{tag}_ms"], row[f"{tag}_programs"] = ms_, progs
                # the reduce alone, x * x read from DRAM vs from L1 (is the one-core reduce bound by its reads or by its compute?)
                xx32 = DF.head_collapse_fused(pre_t, st_t, xx_rows=32)[1]
                xx_l1 = ttnn.to_memory_config(xx32, ttnn.L1_MEMORY_CONFIG)
                for tag, src in (("reduce_dram", xx32), ("reduce_l1", xx_l1)):
                    row[f"{tag}_ms"] = _trace_ms(md, lambda src=src: ttnn.mean(src, dim=-1, keepdim=True))[0]
                ttnn.deallocate(xx_l1)
            _save("meanpad", row)
            ok_all &= ok
    return ok_all


def _b1_inputs(md, U, n, W, case, g):
    """a [T,1] uint32, ctrl [T,W] int32 (col 0 tokens, col 1 positions), force / cap fp32 TILE [U,1] (cap None for most cases), keff."""
    T = U * n
    x = torch.randint(0, 129280, (T,), generator=g)
    if case == "neg":
        x[1::3] = -torch.randint(1, 1 << 30, (len(x[1::3]),), generator=g)
    a = torch.randint(0, 129280, (T,), generator=g)
    for u in range(U):  # leading run of matches of a random length per user
        run = int(torch.randint(0, n, (1,), generator=g))
        for j in range(run):
            a[u * n + j] = x[u * n + j + 1]
    pos = torch.randint(0, 1 << 20, (U,), generator=g).repeat_interleave(n) + torch.arange(n).repeat(U)
    ctrl = torch.zeros(T, W, dtype=torch.int32)
    ctrl[:, 0], ctrl[:, 1] = x.to(torch.int32), pos.to(torch.int32)
    ctrl[:, 2:] = torch.randint(-(1 << 30), 1 << 30, (T, W - 2), generator=g).to(torch.int32)
    force = torch.full((U, 1), -1.0)
    cap, keff = None, None
    if case == "force":
        force = torch.tensor([[float(v)] for v in torch.randint(-1, n, (U,), generator=g).tolist()])
        force[0, 0] = -0.0
    if case == "cap":
        cap = torch.tensor([[float(v)] for v in torch.randint(0, n + 1, (U,), generator=g).tolist()])
    if case == "keff":
        keff = max(1, n - 2)
    up_rm = lambda t, dt: ttnn.from_torch(  # noqa: E731
        t.contiguous(),
        device=md,
        dtype=dt,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(md),
    )
    return (
        up_rm(a.to(torch.int32).reshape(T, 1), ttnn.uint32),
        up_rm(ctrl, ttnn.int32),
        _up(md, force),
        _up(md, cap) if cap is not None else None,
        keff,
    )


def case_b1fuse(md):
    """DSV41_SPLIT_B1FUSE: trace B1's glue after the verify (slice / typecast / slice / reshape of ctrl, accept_glue, t_keep / f_keep copies,
    reshape / reshape / concat of pack1) vs b1_glue. Compared: the commit index, pack1, t_keep, f_keep, bit for bit; programs and time.
    """
    ok_all = True
    g = torch.Generator().manual_seed(11)
    for U in (1, 2, 4):
        for n in (4, 6):
            T = U * n
            for case in ("random", "force", "cap", "keff", "neg", "w48"):
                W = 48 if case == "w48" else 32
                a, ctrl, force, cap, keff = _b1_inputs(md, U, n, W, case, g)
                st = {}

                def stock():
                    tokens = ttnn.typecast(ttnn.slice(ctrl, [0, 0], [T, 1]), ttnn.uint32)
                    pos = ttnn.reshape(ttnn.slice(ctrl, [0, 1], [T, 2]), [T])
                    i3, m, t, f = DF.accept_glue(a, tokens, pos, force, cap, U, n, keff)
                    if "tk" not in st:
                        st["tk"], st["fk"] = ttnn.clone(t), ttnn.clone(f)
                    else:
                        ttnn.copy(t, st["tk"])
                        ttnn.copy(f, st["fk"])
                    return i3, ttnn.concat([ttnn.reshape(a, [1, T]), ttnn.reshape(m, [1, U])], dim=1)

                fk = {}

                def fused():
                    if "tk" not in fk:
                        fk["tk"], fk["fk"] = DF.b1_keep_alloc(md, U)
                    return DF.b1_glue(a, ctrl, force, cap, U, n, keff, fk["tk"], fk["fk"])

                if not DF.b1_ok(a, ctrl, force, cap, U, n):
                    _log(f"b1fuse U{U} n{n} {case}: b1_ok False")
                    ok_all = False
                    continue
                stock()  # (allocates the stock keep buffers like the compile pass)
                i3s, pks = stock()
                i3f, pkf = fused()
                res = [
                    _cmp(_host(i3s), _host(i3f)),
                    _cmp(_host(pks), _host(pkf)),
                    _cmp(_host(st["tk"]), _host(fk["tk"])),
                    _cmp(_host(st["fk"]), _host(fk["fk"])),
                ]
                ok = all(r[0] for r in res)
                row = dict(U=U, n=n, case=case, W=W, keff=keff, cap=cap is not None, bitexact=ok)
                row.update({k: r[1] for k, r in zip(("idx3", "pack1", "t_keep", "f_keep"), res)})
                if case == "random":
                    for tag, fn in (("stock", stock), ("fused", fused)):
                        row[f"{tag}_ms"], row[f"{tag}_programs"] = _trace_ms(md, fn)
                _save("b1fuse", row)
                ok_all &= ok
    return ok_all


def case_ctrlsplit(md):
    """DSV41_CTRL_SPLIT: the round's tokens / positions from ctrl (slice + typecast, slice + reshape) vs ctrl_split, bit for bit."""
    ok_all = True
    g = torch.Generator().manual_seed(13)
    for T in SERVED_T + (32,):
        for W in (32, 48):
            ctrl_h = torch.randint(-(1 << 31), (1 << 31) - 1, (T + 3, W), generator=g, dtype=torch.int64).to(
                torch.int32
            )
            ctrl = ttnn.from_torch(
                ctrl_h,
                device=md,
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(md),
            )
            stock = lambda: (  # noqa: E731
                ttnn.typecast(ttnn.slice(ctrl, [0, 0], [T, 1]), ttnn.uint32),
                ttnn.reshape(ttnn.slice(ctrl, [0, 1], [T, 2]), [T]),
            )
            fused = lambda: DF.ctrl_split(ctrl, T)  # noqa: E731
            if not DF.ctrl_split_ok(ctrl, T):
                _log(f"ctrlsplit T{T} W{W}: ctrl_split_ok False")
                ok_all = False
                continue
            (ts, ps), (tf, pf) = stock(), fused()
            r1, r2 = _cmp(_host(ts), _host(tf)), _cmp(_host(ps), _host(pf))
            ok = r1[0] and r2[0] and tuple(ts.shape) == tuple(tf.shape) and tuple(ps.shape) == tuple(pf.shape)
            row = dict(T=T, W=W, bitexact=ok, tokens=r1[1], pos=r2[1])
            if W == 32:
                for tag, fn in (("stock", stock), ("fused", fused)):
                    row[f"{tag}_ms"], row[f"{tag}_programs"] = _trace_ms(md, fn)
            _save("ctrlsplit", row)
            ok_all &= ok
    return ok_all


CASES = {
    "ctrlsplit": case_ctrlsplit,
    "sgreedy": case_sgreedy,
    "sfin": case_sfin,
    "mchain": case_mchain,
    "xmm": case_xmm,
    "meanpad": case_meanpad,
    "b1fuse": case_b1fuse,
}


def _run_all(md):
    ok = True
    for name, fn in CASES.items():
        if name in ONLY:
            r = fn(md)
            _log(f"DRAFT2_1C_RESULT {name} {'PASS' if r else 'FAIL'}")
            ok &= r
    return ok


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
@torch.no_grad()
def test_draft2_one_chip(mesh_device):
    assert _run_all(mesh_device)


if __name__ == "__main__":
    md = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=16384)
    try:
        with torch.no_grad():
            ok = _run_all(md)
        _log(f"DRAFT2_1C_ALL {'PASS' if ok else 'FAIL'}")
    finally:
        ttnn.close_mesh_device(md)
