# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_FZD=1 (default OFF, read at call time): fewer programs in the MTP drafter's trace B2 (lane fz_drafter).

Every lever here keeps the stock kernels, their arguments and their order of arithmetic; it only places programs that do not depend on
each other side by side in ONE program (ttnn.merge_program_descriptors, disjoint cores), or drops glue whose result nothing reads. So
every value the drafter writes is bit-identical to the stock B2. Sub-switches (each "1" unless set to "0"; only read with DSV41_FZD=1):
  DSV41_FZD_COMB: the deferred mHC comb Sinkhorn of the drafter's fronts (tt/comb_defer.py) rides on idle cores of the next drafter
      program that can host it (the attention's cache-row write, the MoE tail) instead of running alone after the sub-layer.
  DSV41_FZD_WM: write_main's three per-stage qk_heads programs as one program, and its three cache-row writes as one.
  DSV41_FZD_LANE (default "0"): the attention-side mHC expand of a drafter stage fused into its FFN-side front (DSV41MHC.expand_front,
      the LANEFUSE program of tt/mhc_lane.py: bit-identical to mhc_expand3 + mhc_mixes_cn) where it applies (T <= 16 rows: B=4 and B=8).
      Off by default: the fused program is slower than the two it replaces (+0.05 ms per B2 at B=8).
  DSV41_FZD_FFN (default "0"): the FFN front of a drafter stage, the shared expert's three programs (gate|up linear, SwiGLU glue, down
      linear) and the router's three (gate matmul, router_pre, router_select), as three programs that each run one step of both chains
      side by side. The two linears and the gate matmul run as xmm (draft_fused.xmm: the stock 1D-mcast / spill-path matmul bit for
      bit), the glue programs are the stock ones on other cores.
  DSV41_FZD_WO (default "0"): the attention output projections wo_a and wo_b of a drafter stage as ONE program: two xmm parts on
      disjoint grid rows, the wo_b part streaming its weights from the start and reading its input once every wo_a core has counted
      its tiles on the wo_b sender cores (written, read back on the writer's NoC, then counted).
  DSV41_FZD_EMB: the drafter's input streams where stream4 is not taken today (B=4's padded rows, B=16's sharded embedding table):
      stream4 itself on a replicated table, else stream4's kernel over the looked-up rows (concat x 4 + to_layout(TILE, fp32) as
      one program: the same widening, +0.0 for zeros and bf16 denormals as the stock tilize).
  DSV41_FZD_CONF: the x half of the drafter's confidence head (xb @ conf_x: a one-core ttnn matmul of ~42 us after the markov chain)
      runs as xmm (the spill-path matmul bit for bit, as DSV41_XMM_CONF in the old tail) on free grid rows of the chain's first step
      program, i.e. beside it instead of after the chain; the chain does not read it.
  DSV41_FZD_PACK: trace B2's read-back row [drafts | confidences] built by one single-core program instead of reshape (120 cores,
      6-11 us) + concat (pure data movement: the same bytes).
  DSV41_FZD_EMBG: the stream4 embedding of the draft rows (input of stage 0) runs on the free grid rows of draft_state, the first program
      of trace B2, instead of after write_main: it reads only the bonus tokens, which exist at the start of B2 (the same stream4 kernel
      and per-tile writes, over fewer cores).
  DSV41_FZD_GLUE: draft_full reuses the draft state built by write_main_full (it already holds the rows' frontier positions) instead of
      building the frontier rows again for nothing.
"""

import os

import ttnn

_ACTIVE = [0]
_DEFAULT = {"FFN": "0", "WO": "0", "LANE": "0"}  # sub-switches that stay off under DSV41_FZD=1 until set
_FAILED = set()


def on(name=None):
    if os.environ.get("DSV41_FZD", "0") != "1":
        return False
    return name is None or os.environ.get(f"DSV41_FZD_{name}", _DEFAULT.get(name, "1")) == "1"


class stage:
    """context of one drafter stage forward: comb jobs posted by its fronts may be hosted by its programs"""

    def __enter__(self):
        _ACTIVE[0] += 1
        return self

    def __exit__(self, *exc):
        _ACTIVE[0] -= 1
        return False


_NOTES = set()


def note(msg):
    """one log line per distinct message (which lever applied where, with DSV41_FZD on)"""
    if msg not in _NOTES:
        _NOTES.add(msg)
        print(f"DSV41_FZD: {msg}", flush=True)


def active():
    return _ACTIVE[0] > 0


def host_comb(md, io, prog):
    """(io, prog) with the pending comb job of the current drafter stage on idle cores of ``prog`` (unchanged when off / none pending)"""
    if not (on("COMB") and active()):
        return io, prog
    from models.demos.blackhole.deepseek_v41_flash.tt import comb_defer as _CD

    had = _CD.pending(md) is not None
    io, prog = _CD.host_prog(md, io, prog)
    if had:
        note(f"COMB hosted ({len(getattr(prog, 'kernels', ()))} kernels in the host program)")
    return io, prog


def _grid_n(md):
    g = md.compute_with_storage_grid_size()
    return int(g.x) * int(g.y)


def _merge(progs):
    from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _hash

    m = ttnn.merge_program_descriptors(progs)
    m.custom_program_hash = _hash(0xFD1, tuple(p.custom_program_hash for p in progs))
    return m


def _run_groups(md, parts, ncores):
    """parts: [(core_base -> (io, prog))] builders; consecutive builders share one program while their cores fit the grid"""
    total = _grid_n(md)
    i = 0
    while i < len(parts):
        base, grp = 0, []
        while i < len(parts) and base + ncores[i] <= total:
            grp.append(parts[i](base))
            base += ncores[i]
            i += 1
        if not grp:  # one part alone does not fit at base 0: impossible for the stock builders, which assert it
            grp.append(parts[i](0))
            i += 1
        note(f"merged {len(grp)} programs ({ncores[i - len(grp)]} cores each)")
        if len(grp) == 1:
            ttnn.generic_op(*grp[0])
        else:
            io = [t for g in grp for t in g[0][:-1]] + [grp[-1][0][-1]]
            ttnn.generic_op(io, _merge([g[1] for g in grp]))


def qk_heads_many(kvns, q, ch, sh, users):
    """[qk_heads(kv, q, ch, sh, users) for kv in kvns] in as few programs as fit (each on its own cores, stock kernels and jobs)"""
    from models.demos.blackhole.deepseek_v41_flash.tt.attn_pre import qk_heads_desc, qk_heads_ncores

    md = q.device()
    outs, parts = [], []
    for kv in kvns:

        def build(base, kv=kv):
            io, prog, out = qk_heads_desc(kv, q, ch, sh, users, core_base=base)
            outs.append(out)
            return io, prog

        parts.append(build)
    _run_groups(md, parts, [qk_heads_ncores(users)] * len(kvns))
    return outs


def kv_rows_write_many(jobs):
    """jobs: [(cache, src, idxs, pt, groups)] -> the kv_rows_write of each, in as few programs as fit"""
    from models.demos.blackhole.deepseek_v41_flash.tt.draft_fused import kv_rows_write_desc

    md = jobs[0][1].device()
    parts = [lambda base, j=j: kv_rows_write_desc(*j, core_base=base) for j in jobs]
    _run_groups(md, parts, [len(j[4]) for j in jobs])


def _xmm_cfg(x, w, ckc, pc=None):
    """(bw, fidelity, fp32, l1acc) of the xmm program equal to ttnn.linear / matmul(x, w, compute_kernel_config=ckc[, program_config=pc])
    (the rules of draft_fused.xmm_matmul with a 1D config, xmm_spill without one), or None"""
    from models.demos.blackhole.deepseek_v41_flash.tt import draft_fused as _DF

    try:
        fid, fp32, l1acc = ckc.math_fidelity, bool(ckc.fp32_dest_acc_en), bool(ckc.packer_l1_acc)
        if ckc.math_approx_mode or getattr(ckc, "dst_full_sync_en", False):
            return None
    except AttributeError:
        return None
    KT = int(x.shape[-1]) // 32
    if pc is not None:
        if not isinstance(pc, ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig) or not pc.mcast_in0:
            return None
        if int(pc.per_core_M) != 1 or pc.fused_activation is not None:
            return None
        bw = int(pc.in0_block_w)
    else:
        if not fp32 or l1acc:
            return None
        bw = max(d for d in range(1, 9) if KT % d == 0)
    if not _DF.xmm_ok(x, w, bw, ttnn.float32, fp32):
        return None
    return bw, fid, fp32, l1acc


def ffn_front(tp, moe, h):
    """DSV41_FZD_FFN: (shared-expert partial of this column, (w, idx) of the router) of a drafter stage in three programs; None where it
    does not apply (the caller runs the stock chains). tp: DSV41SharedExpertColTP, moe: DraftMoEBlock (its gate), h [1,1,T,5120] bf16.
    """
    if not on("FFN") or "ffn" in _FAILED:
        return None
    from models.demos.blackhole.deepseek_v41_flash.tt import draft_fused as _DF
    from models.demos.blackhole.deepseek_v41_flash.tt import fused_swiglu_glue as _SG
    from models.demos.blackhole.deepseek_v41_flash.tt.router import ROUTED_GAIN
    from models.demos.blackhole.deepseek_v41_flash.tt.router_select import router_select_desc

    gate = moe.gate
    md = h.device()
    T = int(h.shape[2])
    g = md.compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    if (
        tp.pc1 is None
        or tp.mid_dtype != ttnn.bfloat16
        or tp.out_dtype != ttnn.bfloat16
        or os.environ.get("DSV41_XMM_SHARED", "0") == "1"
        or not _DF.flag("DSV41_DRAFT_ROUTER_PRE")
        or os.environ.get("DSV41_DRAFT_ROUTER", "fused") != "fused"
        or not _SG.enabled()
        or T > 32
    ):
        return None
    c1 = _xmm_cfg(h, tp.w01, tp.ckc, tp.pc1)
    cg = _xmm_cfg(h, gate._w, gate.ckc)
    if c1 is None or cg is None or not c1[2]:
        return None
    try:
        # 1: gate|up linear (rows 0..) and the router's gate matmul (the next rows)
        r1 = _DF.xmm_rows(h, tp.w01)
        if r1 + _DF.xmm_rows(h, gate._w) > gy:
            return None
        io_a, pa, gu = _DF.xmm_desc(h, tp.w01, c1[0], c1[1], c1[2], c1[3], tp.mid_dtype)
        io_b, pb, logits = _DF.xmm_desc(
            h, gate._w, cg[0], cg[1], True, False, ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG, row0=r1
        )
        ttnn.generic_op(io_a[:-1] + io_b, _merge([pa, pb]))
        # 2: SwiGLU glue and router_pre
        if not (_SG.applies(gu, tp.ic, tp.mid_dtype) and _DF.router_pre_ok(logits, gate._zero, gate._bias)):
            raise RuntimeError("glue programs do not apply")
        n_sg = _SG.swiglu_glue_ncores(T, tp.ic)
        io_c, pc_, act = _SG.swiglu_glue_desc(gu, tp.ic, tp.limit)
        io_d, pd, (score, rank) = _DF.router_pre_desc(logits, gate._zero, gate._bias, 1.0, 20.0, core_base=n_sg)
        io, prog = io_c[:-1] + io_d, _merge([pc_, pd])
        io, prog = host_comb(md, io, prog)
        ttnn.generic_op(io, prog)
        ttnn.deallocate(gu)
        ttnn.deallocate(logits)
        # 3: down linear and router_select
        c2 = _xmm_cfg(act, tp.w2, tp.ckc, tp.pc2)
        if c2 is None:
            raise RuntimeError("down linear not xmm")
        r2 = _DF.xmm_rows(act, tp.w2)
        if r2 * gx + T > gx * gy:
            raise RuntimeError("no room for router_select")
        io_e, pe, part = _DF.xmm_desc(act, tp.w2, c2[0], c2[1], c2[2], c2[3], tp.out_dtype)
        io_f, pf, (w, idx) = router_select_desc(
            rank,
            score,
            gate.k,
            1e-20,
            gate.scale / ROUTED_GAIN,
            core_base=r2 * gx,
            idle=gate.idle_arg() if hasattr(gate, "idle_arg") else None,
        )
        ttnn.generic_op(io_e[:-1] + io_f, _merge([pe, pf]))
        ttnn.deallocate(act)
        ttnn.deallocate(rank)
        ttnn.deallocate(score)
    except (
        Exception
    ) as e:  # noqa: BLE001 (first call = the eager compile pass: remember and run the stock chains from then on)
        _FAILED.add("ffn")
        print(f"DSV41_FZD_FFN: stock programs from now on ({type(e).__name__}: {str(e)[:200]})", flush=True)
        return None
    note(f"FFN front as 3 programs (T={T})")
    return part, (w, idx)


CHAIN_SEM = 8  # semaphore id of a chain consumer's wait (xmm uses 0 .. S-1, S <= 4)


def xmm_pair(x, w1, c1, dt1, w2, c2, dt2, nt1=None, nt2=None, tag="pair"):
    """out = (x @ w1) @ w2 as ONE program of two xmm parts (configs c1 / c2 from _xmm_cfg, output dtypes dt1 / dt2), or None when the
    two rectangles do not fit the grid / the first call failed (the caller runs its stock ops)"""
    from models.demos.blackhole.deepseek_v41_flash.tt import draft_fused as _DF

    if tag in _FAILED:
        return None
    md = x.device()
    gy = int(md.compute_with_storage_grid_size().y)
    r1 = _DF.xmm_rows(x, w1, nt1)
    mid_shape = [1, 1, int(x.shape[2]), int(w1.shape[3])]

    class _Mid:  # shape stand-in for the plan of the second part
        shape = mid_shape

        def device(self):
            return md

    r2 = _DF.xmm_rows(_Mid(), w2, nt2)
    if r1 + r2 > gy:
        return None
    try:
        C1, _, _ = _DF.xmm_layout(x, w1, nt1)
        _, S2, cores2 = _DF.xmm_layout(_Mid(), w2, nt2, row0=r1)
        targets = []
        for cx, cy in cores2[:S2]:
            c = md.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))
            targets.append((int(c.x), int(c.y)))
        io_a, pa, mid = _DF.xmm_desc(x, w1, c1[0], c1[1], c1[2], c1[3], dt1, nt=nt1, sig=(CHAIN_SEM, targets))
        io_b, pb, out = _DF.xmm_desc(mid, w2, c2[0], c2[1], c2[2], c2[3], dt2, nt=nt2, row0=r1, wait=(CHAIN_SEM, C1))
        ttnn.generic_op(io_a[:-1] + io_b, _merge([pa, pb]))
    except Exception as e:  # noqa: BLE001 (first call = the eager compile pass)
        _FAILED.add(tag)
        print(f"DSV41_FZD {tag}: stock programs from now on ({type(e).__name__}: {str(e)[:200]})", flush=True)
        return None
    ttnn.deallocate(mid)
    note(f"xmm pair {tag}: rows {r1} + {r2}")
    return out


def wo_pair(attn, c):
    """DSV41_FZD_WO: attn._lin(attn._lin(c, wo_a, "OA"), wo_b, "OB") as one program, or None (stock path)"""
    if not on("WO"):
        return None
    if any(
        os.environ.get(k) in v
        for k, v in (
            ("DSV41_ATTN_LIN_LOFI", ("1", "fp32")),
            ("DSV41_ATTN_LIN_HIFI2", ("1",)),
            ("DSV41_ATTN_BFP4", ("1",)),
            ("DSV41_XMM_LIN", ("1",)),
        )
    ):
        return None
    if int(c.shape[-2]) > 32:
        return None
    pa, pb = attn._proj["OA"], attn._proj["OB"]
    if set(pa) - {"program_config"} or set(pb) - {"program_config"}:
        return None
    ca = _xmm_cfg(c, attn.wo_a, attn.ckc, pa.get("program_config"))
    if ca is None:
        return None

    class _Mid:
        shape = [1, 1, int(c.shape[2]), int(attn.wo_a.shape[3])]
        dtype, layout = c.dtype, ttnn.TILE_LAYOUT

        def device(self):
            return c.device()

    pcb = pb.get("program_config")
    if pcb is None or not isinstance(pcb, ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig) or not pcb.mcast_in0:
        return None
    if int(pcb.per_core_M) != 1 or pcb.fused_activation is not None:
        return None
    cb = (int(pcb.in0_block_w),) + ca[1:]  # same compute config (attn.ckc) for both
    w2 = attn.wo_b
    mc = w2.memory_config()
    if (
        (int(attn.wo_a.shape[3]) // 32) % cb[0]
        or w2.layout != ttnn.TILE_LAYOUT
        or w2.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b)
        or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
        or mc.buffer_type != ttnn.BufferType.DRAM
        or (int(attn.wo_a.shape[3]) // 32) * 2048 > 352 * 1024
    ):
        return None
    return xmm_pair(c, attn.wo_a, ca, c.dtype, attn.wo_b, cb, c.dtype, tag="wo")


_GUEST = {}


def post_guest(md, tag, rows, build):
    """a program that waits for a host: ``build(row0)`` -> (io, prog, out) on grid rows row0 .. row0 + rows - 1; the next program that
    calls host_guest with that many free rows takes it (its own cores and kernels unchanged)"""
    _GUEST[id(md)] = dict(tag=tag, rows=rows, build=build, out=None)


def host_guest(md, io, prog):
    g = _GUEST.get(id(md))
    if g is None or g["out"] is not None:
        return io, prog
    from models.demos.blackhole.deepseek_v41_flash.tt import comb_defer as _CD

    gy = int(md.compute_with_storage_grid_size().y)
    busy = {y for _, y in _CD._used(prog)}
    for r0 in range(gy - g["rows"], -1, -1):
        if not any(r in busy for r in range(r0, r0 + g["rows"])):
            gio, gprog, out = g["build"](r0)
            g["out"] = out
            note(f"{g['tag']} hosted on rows {r0}..{r0 + g['rows'] - 1}")
            return io[:-1] + gio + io[-1:], _merge([prog, gprog])
    return io, prog


def take_guest(md, tag):
    """the guest's output (run alone now if no program hosted it)"""
    g = _GUEST.pop(id(md), None)
    if g is None or g["tag"] != tag:
        return None
    if g["out"] is None:
        gio, gprog, out = g["build"](0)
        ttnn.generic_op(gio, gprog)
        note(f"{tag} ran alone")
        return out
    return g["out"]


def conf_guest(md, xb, cx, ckc):
    """DSV41_FZD_CONF: post xb @ cx (xmm, spill path) as a guest of the chain's first step; False where it does not apply"""
    if not on("CONF"):
        return False
    from models.demos.blackhole.deepseek_v41_flash.tt import draft_fused as _DF

    c = _xmm_cfg(xb, cx, ckc)
    if c is None:
        return False
    rows = _DF.xmm_rows(xb, cx)
    post_guest(
        md,
        "conf",
        rows,
        lambda r0: _DF.xmm_desc(xb, cx, c[0], c[1], True, False, ttnn.float32, row0=r0),
    )
    return True


def emb_guest(md, table, tok):
    """DSV41_FZD_EMBG: post stream4(table, tok) as a guest on the rows draft_state leaves free; False where it does not apply"""
    from models.demos.blackhole.deepseek_v41_flash.tt import draft_fused as _DF

    if not on("EMBG") or "emb" in _FAILED or not _DF.stream4_ok(table, tok):
        return False
    gy = int(md.compute_with_storage_grid_size().y)
    rows = gy - 2  # draft_state takes T_v + T_d + 1 <= 26 cores: rows 0..1
    post_guest(md, "emb", rows, lambda r0: _DF.stream4_desc(table, tok, row0=r0, rows=rows))
    return True
