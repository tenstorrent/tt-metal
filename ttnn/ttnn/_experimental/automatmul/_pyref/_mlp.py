# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Fused decode MLP: y = (silu(x @ W_gate) * (x @ W_up)) @ W_down in one program (F1, 2026-11-24).

Why: in a decode MLP the two weight streams (gate|up, then down) are each DRAM-bound. Run as two calls, the DRAM channels
idle across the program boundary: the gate|up program's tail after its last weight byte (the last K blocks' compute,
the SwiGLU of every pair and the output writes all come after it), the down program's launch, and its first DRAM
responses. One program streams the down weight right behind gate|up (the down strip has its own ring, filled while
the hidden is produced and exchanged), so only the part of that gap the ring cannot cover stays.

How (kernels mlp_wstream.cpp / mlp_astream.cpp / mlp_compute.cpp): the BANDS P = 1 kernels run twice, phase A on the
paired gate | up weight with the SwiGLU epilogue, phase B on the down weight. They are the same source files, included
once per phase with their compile-time / runtime args at a phase base (amm_phase.h). Phase A writes the hidden
[M, n] into an L1-interleaved tensor. Every phase-A writer then signals the phase-B activation senders (one semaphore
round), and phase B reads the hidden as an ordinary L1-interleaved activation.

Pricing (mlp_price): the two BANDS plans of the op's own model (estimate5, P1 c1 k1, half the CB room each),
composed. Saved: A's tail after its last weight byte, plus B's launch overhead, plus B's first-response head. Paid
back: the part of (A's tail + the hidden exchange) that B's weight ring cannot cover at B's per-core read rate. The
exchange is _cost_bands.xchg_cycles (N2, from _noc terms) and the composition _cost_bands.chain_price; the measured
value comes from zones H_SIGNAL / H_WAIT.
The fused program runs only when that price beats the two calls' own plans.
Restrictions: M <= 32, the same math fidelity for both weights (one compute kernel), strip layouts, interleaved
input / output; otherwise mlp() runs the two calls."""
import itertools
import math

import ttnn

from . import _debug
from ._hw import act_key, act_variant, bbox_cores, rects_crs

SEM_B = 8  # phase B's semaphore ids: phase A's + 8 (A uses 0..7, B 8..15)
SEM_H = 7  # the hidden barrier: phase A's K-split partial semaphore (id SEM_AV0 + S_MAX), unused at ks = 1
CB_B = {0: 2, 1: 3, 16: 17, 24: 26, 25: 27}  # phase B's CB ids (phase A keeps BANDS' 0 / 1 / 16 / 24 / 25)
# Hidden-exchange latency, from the last hidden tile packed to phase B's first hidden chunk in its ring, priced per
# mechanism (N1's _noc terms, MEAS_dm; replace by _noc's functions once it lands). Cycles at AICLK:
#   hidden write: NIU in 5 + 9 / hop + NIU out 5 + ~125 fixed (write ack round trip), ~10 hops;
#   atomic increments: one flit each way (same latency) + 10.3 cycles each serialized at the target (MEAS_dm s17.5),
#     NW writers on one sender;
#   first chunk: the sender's reads from L1 interleaved (one latency + bytes at 64 B / cycle), then its linked multicast:
#     path reservation 16.06 / hop, 257 flits + 11 per 16 KB, + 0.9 per destination.
# Measured by zones H_SIGNAL / H_WAIT (mlp_astream.cpp) [NM].
def x_xchg_cycles(nw=32, hops=10, chunk_bytes=16384, dests=100):
    lat = 5 + 9 * hops + 5 + 125
    atom = 2 * (5 + 9 * hops + 5) + 10.3 * nw
    rd = lat + chunk_bytes / 64
    mc = 16.06 * hops + 257 * chunk_bytes / 16384 + 11 + 0.9 * dests
    return lat + atom + rd + mc


X_XCHG_US = x_xchg_cycles() / 1350.0  # F1's first prediction (~1.4 us), superseded by _cost_bands.xchg_cycles (N2)


def _writers(gu, csA, variant):
    """Phase-A writers that signal every phase-B sender: one per member (P = 1, ks = 1), as program5 lays them out.
    F1 took 32 strips x csA; a narrow weight has fewer strips (fn gate | up: 5 pairs, so 5 writers, not 64), and each
    writer's atomic is serialized at the phase-B sender (F3, 2026-11-24)."""
    lay = gu.layout(1, csA, compact=variant.get("compact"))
    return sum(len(g["cores"]) for g in lay["groups"]) if lay else 32 * csA
def _splits(w, cs):
    """cs = 1, or a column split that splits at least one strip. A cs that splits nothing (a paired weight of one-pair
    strips: pairs stay whole) keeps the same cores and bytes but reads each strip row by row: 2-tile (~2 KB) requests
    instead of 16 KB blocks, so a reader with 8 requests in flight is latency-bound. Measured (F3, exabox 233310 /
    233420): small M=8 phase A at cs = 2 on 16 one-pair strips, weight read 5.21-5.31 us vs 2.79-3.63 us for the same
    16 cores at cs = 1, with or without the B gate; the model prices both alike (5.28 us)."""
    if cs == 1:
        return True
    ss = w.strip_set(cs)
    return ss is not None and len(ss) > len(w.G)


def _early_us(gu, dn, csA, csB, vA, vB, shB):
    """F3 M1 (exabox 233310 zones): without the B gate, phase B's readers on cores with no phase-A strip prefetch their
    ring at kernel start, sharing their bank's channel with phase A's weight stream. A's weight phase lengthens by the
    busiest channel's such ring bytes at the channel rate (_cost_bands.C.CH_GBPS). A resident ring is the whole strip."""
    from . import _cost_bands as CB

    layA, layB = gu.layout(1, csA, compact=vA.get("compact")), dn.layout(1, csB, compact=vB.get("compact"))
    if not layA or not layB:
        return 0.0
    coresA = {c for g in layA["groups"] for c in g["cores"]}
    per_bank = {}
    for g in layB["groups"]:
        if g["cores"][0] in coresA:
            continue
        st = g["strip"]
        ring = min(shB["D"], shB["NB"]) * shB["kb"] * st.w * dn.tb
        per_bank[st.bank] = per_bank.get(st.bank, 0) + ring
    return max(per_bank.values(), default=0) / (CB.C.CH_GBPS * 1e3)


ROOM_SPLITS = (0.2, 0.25, 0.3, 0.35, 0.4, 0.5)  # phase B's share of the CB room
CS = (1, 2, 3)  # column splits priced per phase (ks = 1 only: the K-split partial semaphore is the hidden barrier's)
NS_MAX = 8  # phase-B activation senders signalled by every writer (one group of <= 4, or two side groups)


class MLPWeight:
    """gate | up (paired, SwiGLU) and down AutoMatmulWeights of one MLP, plus the fused programs."""

    def __init__(self, gu, dn):
        if gu.n_half != dn.K:
            raise ValueError(f"hidden width {gu.n_half} (gate / up) does not match the down weight's K {dn.K}")
        self.gu, self.dn = gu, dn
        self.device = gu.device
        self._progs = {}
        self._plans = {}
        self.last_info = None


def prepare_mlp(device, w_gate, w_up, w_down, *, dtype=ttnn.bfloat8_b, down_dtype=None, math_fidelity="LoFi",
                gu_shard_dim=None, down_shard_dim=None):
    """torch W_gate, W_up [K, n] and W_down [n, K'] (y = x @ W) -> MLPWeight for mlp(). On a mesh, column-parallel TP is
    gu_shard_dim=1, down_shard_dim=0 (each device's partial output is then reduced by the caller); or pass per-device
    lists as prepare_weight takes them. One math fidelity for both (the fused program has one compute kernel)."""
    from . import prepare_weight

    gu = prepare_weight(device, (w_gate, w_up), swiglu=True, dtype=dtype, math_fidelity=math_fidelity,
                        mesh_shard_dim=gu_shard_dim)
    dn = prepare_weight(device, w_down, dtype=down_dtype or dtype, math_fidelity=math_fidelity,
                        mesh_shard_dim=down_shard_dim)
    return MLPWeight(gu, dn)


def _set_epi(wm):
    wm.gu.act, wm.gu.odt = act_variant(act_key("swiglu"), "bf16"), "bf16"
    wm.dn.act, wm.dn.odt = None, "bf16"


def fusable(wm, M):
    gu, dn = wm.gu, wm.dn
    return (M <= 32 and gu.fidelity == dn.fidelity and gu.layout_kind == "strips" and dn.layout_kind == "strips"
            and not gu.out_perm and not dn.out_perm)


def mlp_price(wm, M, th=32, io=(True, True), room=None):
    """-> (fused_us or None, split_us, details). io: (input in L1, output in L1); room: CB bytes per core the caller's
    L1 tensors leave (None: the full budget)."""
    gu, dn = wm.gu, wm.dn
    _set_epi(wm)
    gu.half32 = dn.half32 = False  # the MLP plans whole 32-row (or tiny) tiles, never the th = 16 view
    in_l1, out_l1 = io
    gu.cb_room = dn.cb_room = room
    gu.out_geo = dn.out_geo = None  # ISR-5: no shard geometry (the C++ mlp_price's CostEpi has none)
    sA, _ = gu.plan(M, th=th, io=(in_l1, True))
    sB, _ = dn.plan(M, th=th, io=(True, out_l1))
    split = sA.t_us + sB.t_us
    det = dict(split_A=sA.t_us, split_B=sB.t_us, split_modes=(sA.mode, sB.mode))
    if not fusable(wm, M):
        return None, split, det
    from . import _cost_bands as CB
    from ._bands import L1_BUDGET5

    total = L1_BUDGET5 if room is None else min(L1_BUDGET5, room)
    best = None
    for fb, csA, csB in itertools.product(ROOM_SPLITS, CS, CS):  # CB room split and column splits: priced
        if not (_splits(gu, csA) and _splits(dn, csB)):
            continue
        rA, rB = int(total * (1 - fb)), int(total * fb)
        gu.cb_room, dn.cb_room = rA, rB
        try:
            pA = gu.estimate5(M, 1, th, csA, 1, (in_l1, True))
            pB = dn.estimate5(M, 1, th, csB, 1, (True, out_l1))
            shB = dn.shape5(M, 1, th, csB, 1)
            plB = dn._build5(M, 1, th, csB, 1, True, out_l1, pB.terms["variant"]) if pB is not None else None
        except (ValueError, IndexError, AssertionError):  # a column split this strip set cannot build
            continue
        finally:
            gu.cb_room = dn.cb_room = room
        if pA is None or pB is None or shB is None:
            continue
        if pA.terms["variant"]["swap"] != pB.terms["variant"]["swap"]:
            continue  # one kernel per RISC for both phases: both must put the activation on the same NoC
        # N2's hooks (DESIGN §2.18): the exchange from _noc's mechanisms, the composition in _cost_bands.chain_price.
        # B's ring: D blocks of kb K-rows of its widest strip; the busiest reader streams Kt rows of it in t_bank
        # (column split: a core reads 1 / csB of its strip's rows, at 1 / csB of the strip's rate)
        b = pB.terms
        wmax = max(st.w for st in dn.strips)
        ring_b = shB["D"] * shB["kb"] * wmax * dn.tb
        # N5's hooks (2026-11-24, from F3's zones): the exchange's first chunk is B's own (Ga blocks of m_r x kb tiles);
        # the writers' atomics arrive spread out (xchg_cycles' default)
        chunk = (min(plB["Ga"], plB["NB"]) * plB["m_r"] * plB["kb"] * plB["act_tb"]) if plB else 16384
        # the B sender issues up to ACT_AHEAD chunks of reads (astream_out ACT_RA, 2 since R1; 4 in F3's zones, N5's
        # hook) before chunk 0's barrier
        ahead = max(1, min(CB.C.ACT_AHEAD, plB["nchunk"], plB["Da"] // plB["Ga"])) if plB else 1
        x_us = CB.xchg_cycles(nw=_writers(gu, csA, pA.terms["variant"]), tile_bytes=th * 64, chunk_bytes=chunk,
                              dests=b.get("cores", 100), ahead_chunks=ahead) / (1000.0 * b["clk"])
        early = _early_us(gu, dn, csA, csB, pA.terms["variant"], pB.terms["variant"], shB)
        fused, parts = CB.chain_price(pA, pB, ring_b, dn.Kt * wmax * dn.tb, x_us, early_us=early)
        if best is None or fused < best[0]:
            best = (fused, dict(parts, pA=pA, pB=pB, roomA=rA, roomB=rB, csA=csA, csB=csB))
    if best is None:
        return None, split, det
    det.update(best[1])
    return best[0], split, det


FUSED_AUTO = False  # set True only after the fused program passes on hardware (DESIGN.md §2.12)


def mlp(a, wm, *, memory_config=None, plan=None):
    """y = (silu(a @ W_gate) * (a @ W_up)) @ W_down. a: [1, 1, M, K] bf16 TILE, DRAM or L1 interleaved. memory_config:
    output placement (interleaved; default DRAM). plan: None (priced), "fused" or "split" (experiments)."""
    from . import _cb_room, _rows, matmul

    if not isinstance(wm, MLPWeight):
        raise TypeError("wm must come from automatmul.prepare_mlp")
    M = _rows(a)
    # FIX-7 (2026-11-27): the fused program reads a without automatmul.matmul's checks; the same ones here
    if a.shape[-1] != wm.gu.K:
        raise ValueError(f"input K = {a.shape[-1]} does not match the MLP's K = {wm.gu.K}")
    if a.dtype != ttnn.bfloat16 or a.layout != ttnn.TILE_LAYOUT or a.tile.tile_shape[1] != 32:
        raise ValueError(f"input must be bfloat16 in TILE layout with [8|16|32, 32] tiles, got {a.dtype}, {a.layout}, "
                         f"tile {list(a.tile.tile_shape)}")
    th = a.tile.tile_shape[0]
    omc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    L1 = ttnn.BufferType.L1
    io = (a.memory_config().buffer_type == L1, omc.buffer_type == L1)
    il = ttnn.TensorMemoryLayout.INTERLEAVED
    gu, dn = wm.gu, wm.dn
    _set_epi(wm)
    room = _cb_room(a, dn, M, th, omc, None)
    key = (M, th, io, room)
    if key not in wm._plans:
        fused, split, det = mlp_price(wm, M, th, io, room)
        wm._plans[key] = ("fused" if fused is not None and fused < split else "split", det)
    pick, det = wm._plans[key]
    if not FUSED_AUTO:  # the fused program hung its first device run (F1, f1rerun 2026-11-24); only an explicit
        pick = "split"  # plan="fused" (debug) runs it until it passes on hardware
    if plan is not None:
        pick = plan
    if (pick == "fused" and fusable(wm, M) and a.memory_config().memory_layout == il and omc.memory_layout == il
            and "pA" in det):
        return _run_fused(a, wm, M, th, det, omc)
    h = matmul(a, gu, activation="swiglu", memory_config=ttnn.L1_MEMORY_CONFIG)
    y = matmul(h, dn, memory_config=omc)
    ttnn.deallocate(h)
    wm.last_info = dict(mode="MLP_SPLIT", price=det)
    return y


def _cores(crs):
    return [(c.x, c.y) for c in ttnn.corerange_to_cores(crs)]


def _remap_ct(kind, ct):
    """Phase B's compile-time args with its CB and semaphore ids moved (see SEM_B / CB_B)."""
    ct = list(ct)
    if kind == "w":  # wstream: [cb_in1, tile_bytes, 0, SEM_WV, SEM_WC, skip]
        ct[0] = CB_B[ct[0]]
        ct[3] += SEM_B
        ct[4] += SEM_B
    elif kind == "a":  # astream_out: [cb_in0, cb_out, .., Da, SEM_AV0, SEM_AC, ..] + accessors + [cb_part, cb_recv, sem]
        ct[0], ct[1] = CB_B[ct[0]], CB_B[ct[1]]
        ct[5] += SEM_B
        ct[6] += SEM_B
        ct[-3], ct[-2] = CB_B[ct[-3]], CB_B[ct[-2]]
        ct[-1] += SEM_B
    else:  # compute: [cb_in0, cb_in1, cb_out, cb_part, ..., cb_recv]
        for i in (0, 1, 2, 3, 18):
            ct[i] = CB_B[ct[i]]
    return ct


A_DEFS = {"AMM_SWIGLU": "AMMA_SWIGLU", "AMM_ACT_HALF": "AMMA_ACT_HALF", "AMM_ACT_ROWS": "AMMA_ACT_ROWS",
          "AMM_ACT_FAST": "AMMA_ACT_FAST", "AMM_OUT_PAIR": "AMMA_OUT_PAIR"}


def _defs(k):
    d = k.defines or []
    return list(d.items()) if hasattr(d, "items") else [(n, v) for n, v in d]


# Debug hooks (_debug): MLP_ONLY=A runs phase A alone (phase B's args zeroed: every B role 0), =B phase B alone (A's
# args zeroed, B senders do not wait); the output is then wrong, it isolates which phase / handshake hangs (F1).
# MLP_XZONE=1 zones each of phase B's chunk read issues (A_ISSUE; F3 for N5, 2026-11-24).
# (The B gate, B-only weight readers waiting for their bank's A readers, and the B hold, phase-B readers held until B's
# first chunk, were measured and removed: DESIGN.md 3.)


def _merge(pa_, pb_, a_members, b_senders, xyof=None):
    """One ProgramDescriptor from phase A's and phase B's BANDS P = 1 programs (program5), on the union of their cores."""
    ka, kb_ = pa_.kernels, pb_.kernels
    union = bbox_cores(sorted(set().union(*[set(_cores(k.core_ranges)) for k in list(ka) + list(kb_)])))
    crs = rects_crs(union)
    kinds = ["w", "a", "c"]
    kernels = []
    for i, kind in enumerate(kinds):
        A, B = ka[i], kb_[i]
        ctA, ctB = list(A.compile_time_args), _remap_ct(kind, B.compile_time_args)
        setA, setB = set(_cores(A.core_ranges)), set(_cores(B.core_ranges))
        nA = len(next(iter(A.runtime_args[x][y] for x, y in setA)))
        nB = len(next(iter(B.runtime_args[x][y] for x, y in setB)))
        rt = ttnn.RuntimeArgs()
        ONLY = _debug.get("MLP_ONLY", "")
        for x, y in union:
            ra = list(A.runtime_args[x][y]) if (x, y) in setA and ONLY != "B" else [0] * nA
            rb = list(B.runtime_args[x][y]) if (x, y) in setB and ONLY != "A" else [0] * nB
            extra = []
            if kind == "a":
                extra = [len(b_senders)] + b_senders + [0] * (NS_MAX - len(b_senders))
            rt[x][y] = ra + rb + extra
        defs = [(A_DEFS.get(n, n), v) for n, v in _defs(A)]
        dB = _defs(B)
        if kind == "a" and "AMM_OUT_WVC" in dict(dB):
            # BSM3: program5 splits a DRAM output's write VCs when it writes on NoC1 (_bands.out_wvc_defines). In the
            # fused kernel the phase-B copy of astream_out gets it as AMMB_OUT_WVC (mlp_astream.cpp defines AMM_OUT_WVC
            # for phase B only; phase A writes the L1 hidden on the default VC). The merged kernel runs on phase A's NoC,
            # which _run_fused requires to equal phase B's (the NoC the define was chosen for)
            dB = [(n, v) for n, v in dB if n != "AMM_OUT_WVC"]
            defs += [("AMMB_OUT_WVC", "1")]
        assert "AMM_OUT_WVC" not in dict(defs), "phase A's defines reach both phases: AMM_OUT_WVC must be phase B's"
        assert all(n in ("AMM_FAST_MM",) for n, _ in dB), f"phase B defines {dB} unsupported"
        assert dict(dB).get("AMM_FAST_MM") == dict(defs).get("AMM_FAST_MM"), "both phases must share AMM_FAST_MM"
        defs += [("AMM_CT_B", str(len(ctA))), ("AMM_RT_B", str(nA))]
        if kind == "a":
            defs += [("AMM_RT_X", str(nA + nB)), ("AMM_MLP_SEMH", str(SEM_H)),
                     ("AMM_MLP_NW", str(0 if ONLY == "B" else a_members))]
            if _debug.get("MLP_XZONE") == "1":
                defs += [("AMMB_XZONE", "1")]
        src = A.kernel_source.replace(("wstream.cpp", "astream_out.cpp", "compute.cpp")[i],
                                      ("mlp_wstream.cpp", "mlp_astream.cpp", "mlp_compute.cpp")[i])
        kw = dict(kernel_source=src, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                  compile_time_args=ctA + ctB, runtime_args=rt, defines=defs, config=A.config)
        if kind == "c":
            cc = A.config
            modes = list(cc.unpack_to_dest_mode) if cc.unpack_to_dest_mode else []
            if modes:
                for s, d in CB_B.items():
                    modes[d] = modes[s]
                cc.unpack_to_dest_mode = modes
            kw["config"] = cc
        kernels.append(ttnn.KernelDescriptor(**kw))
    # the CB descriptors are reused in place (their data_format getter does not convert back to Python): phase B's
    # buffer indices remapped, every CB on the union of the cores
    cbs = []
    for c, remap in [(c, False) for c in pa_.cbs] + [(c, True) for c in pb_.cbs]:
        if remap:
            for f in c.format_descriptors:
                f.buffer_index = CB_B[f.buffer_index]
        c.core_ranges = crs
        cbs.append(c)
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=crs, initial_value=0) for i in range(2 * SEM_B)]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs), union


def _run_fused(a, wm, M, th, det, omc):
    gu, dn = wm.gu, wm.dn
    pA, pB = det["pA"], det["pB"]
    shape = list(a.shape)
    hshape = shape[:-1] + [gu.n_half]
    hidden = ttnn.allocate_tensor_on_device(
        ttnn.TensorSpec(ttnn.Shape(hshape), ttnn.bfloat16, ttnn.TILE_LAYOUT, buffer_type=ttnn.BufferType.L1,
                        tile=ttnn.Tile((th, 32))), wm.device)
    out = ttnn.allocate_tensor_on_device(dn.output_spec(a, pB, omc), wm.device)
    key = (M, th, a.memory_config().buffer_type, omc.buffer_type, gu.cb_room, _debug.key())
    ent = wm._progs.get(key)
    if ent is None:
        room = gu.cb_room
        gu.cb_room, dn.cb_room = det["roomA"], det["roomB"]
        try:
            progA, infoA = gu.program5(M, 1, a, hidden, th, det["csA"], 1, variant=pA.terms["variant"])
            progB, infoB = dn.program5(M, 1, hidden, out, th, det["csB"], 1, variant=pB.terms["variant"])
        finally:
            gu.cb_room = dn.cb_room = room
        # one kernel per RISC runs both phases with phase A's processor / NoC (_merge): phase B's NoC-ordered args
        # (multicast rectangles, DRAM endpoints) are only valid when B was built for the same NoCs (F2, 2026-11-24)
        if infoA["noc_a"] != infoB["noc_a"]:
            raise RuntimeError(f"fused MLP: phase A activation NoC {infoA['noc_a']} != phase B's {infoB['noc_a']}")
        a_members = infoA["members"]
        k1 = progB.kernels[1]
        sB = []  # every phase-B activation sender (all groups)
        for x, y in _cores(k1.core_ranges):
            r = list(k1.runtime_args[x][y])
            if r and r[0] != 0:
                sB += [v for v in r[9:9 + r[7]] if v not in sB]
        assert 0 < len(sB) <= NS_MAX, sB
        co = gu.co
        prog, union = _merge(progA, progB, a_members, sB, lambda c: (co[c][0] << 16) | co[c][1])
        nA = len(next(iter(progA.kernels[1].runtime_args[x][y] for x, y in _cores(progA.kernels[1].core_ranges))))
        # address slots, O1's _dispatch contract: (kernel index, x, y, arg index, io index into
        # [x, W_gu, W_down, hidden, out]); the value is that tensor's address + the arg's offset from it at build
        IO = dict(x=0, wgu=1, wdn=2, h=3, y=4)
        slots = [(1, x, y, i, IO[{"a": "x", "o": "h"}[t]]) for ki, x, y, i, t in infoA["addr_slots"] if ki == 1]
        slots += [(1, x, y, nA + i, IO[{"a": "h", "o": "y"}[t]]) for ki, x, y, i, t in infoB["addr_slots"] if ki == 1]
        nAw = len(next(iter(progA.kernels[0].runtime_args[x][y] for x, y in _cores(progA.kernels[0].core_ranges))))
        for k_, base_, io_ in ((progA.kernels[0], 0, "wgu"), (progB.kernels[0], nAw, "wdn")):
            for x, y in _cores(k_.core_ranges):
                r = list(k_.runtime_args[x][y])
                if r and r[0] == 1 and r[3] == 0:  # a DRAM strip reader: arg 5 = strip address (weight base + offset)
                    slots.append((0, x, y, base_ + 5, IO[io_]))
        bases = [a.buffer_address(), gu.W.buffer_address(), dn.W.buffer_address(), hidden.buffer_address(),
                 out.buffer_address()]
        rt_ = prog.kernels
        slots = [(ki, x, y, i, io, rt_[ki].runtime_args[x][y][i] - bases[io]) for ki, x, y, i, io in slots
                 if not _debug.get("MLP_ONLY") or rt_[ki].runtime_args[x][y][i]]  # MLP_ONLY zeroes a phase's args
        info = dict(mode="MLP_FUSED", A=infoA, B=infoB, price={k: v for k, v in det.items() if k not in ("pA", "pB")},
                    cores=len(union))
        io0 = [a, gu.W, dn.W, hidden, out]
        try:  # O1's low-overhead launch (per-core args in a persistent L1 table; validated on QB2 2026-11-24)
            from ._dispatch import Launcher

            ln = Launcher(wm.device, prog, [s_[:5] for s_ in slots], io0,
                          weights=((1, gu.w_extent()), (2, dn.w_extent())))
        except ImportError:  # an op tree without _dispatch.py (the frozen rc5 test package): patch slots per call
            ln = None
        ent = [prog, info, slots, None, ln]
        wm._progs[key] = ent
    prog, info, slots, last, ln = ent
    if ln is not None:
        wm.last_info = info
        ln.run([a, gu.W, dn.W, hidden, out])
        ttnn.deallocate(hidden)
        return out
    addr = (a.buffer_address(), gu.W.buffer_address(), dn.W.buffer_address(), hidden.buffer_address(),
            out.buffer_address())
    if last != addr:
        for ki, x, y, i, io, off in slots:
            prog.kernels[ki].runtime_args[x][y][i] = addr[io] + off
        ent[3] = addr
    wm.last_info = info
    ttnn.generic_op([a, gu.W, dn.W, hidden, out], prog)
    ttnn.deallocate(hidden)
    return out
