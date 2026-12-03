# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""E3: the routed_experts_combine's L1 plan at Ergo's H 8192, host only, with levers the C++ cannot express without a
rebuild (kAccMax / kHandoffDests, bf16 sums, quantized wire rows, H-halves, fewer down cores).

Mirrors (line numbers on mstaletovic/ws-cleanup a2ab1987239):
  routed_experts_combine/device/combine_host.cpp
    row_slot                 17-23     state_layout   25-46     acc_cb_bytes 48-52
    combine_l1_layout        54-133    combine_auto   135-215   combine_choice_key 217-226
    exchange_arena_reserve / exchange_arena_bytes 247-262
  routed_experts_combine/device/combine_host.hpp   kAccMax (plan words), kHandoffDests 49, kTabCbBytes, kPoolRows
  flat_routed_expert/device/flat_routed_expert_plan.cpp
    make_plan's arena (~"---- arena" .. arena_tiles), make_flat_routed_expert_plan's fit loop, free_l1
  quantized rows: origin/mstaletovic/flat-expert-quantize-lb combine_host.cpp row_slot / acc_cb_bytes,
    common/kernels/quantized_row.hpp (row_bytes, row_page_bytes, factor_page_bytes, cells_bytes)

`python models/demos/moe_block/lab_ergo/combine_plan_model.py --validate` checks the mirror against the bound C++
(ttnn.experimental.moe_block.combine_auto: bit-for-bit dict equality over a sweep) and the flat arena mirror against
the device probe (results/e3_probe.json, test_e3_plan_probe.py). Without --validate it prints the E3 tables.
"""
import argparse
import itertools
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- combine_host.hpp
kTile = 2048
kNumHeaders, kHeaderStride, kMiscBytes = 8, 128, 2048
kAccMax = 32
kHandoffDests = 32
kTabCbBytes = 256 * 10 + 128
kWriterWordsRows, kArgsRows = 192, 128
kGrants = 4
kSharedPslMax, kSharedFlatPslMax = 254, 1024
kPoolRows = 4

# ---- quantized_row.hpp (branch flat-expert-quantize-lb)
BF16, FP8, INT8 = 0, 1, 2


def a64(v):
    return (v + 63) // 64 * 64


def fdiv(a, b):  # Python floor division (the C++ mirrors it)
    return a // b


def row_slot(W, fmt=BF16, producers=0):
    """combine_host.cpp row_slot (main: bf16 only; the branch: quantized formats)."""
    q = fmt != BF16
    cells = producers * 16 if q else 0
    row_bytes = W * (1 if q else 2) + cells
    return dict(
        W=W, fmt=fmt, row_bytes=row_bytes, NT=(W + 1023) // 1024, slot=a64(a64(row_bytes) + 32),
        row_page=2048 if fmt == BF16 else (1024 if fmt == FP8 else 64 + 1024),
        factor_page=2048 if fmt == FP8 else 0, cells=cells,
    )  # fmt: skip


def state_layout(N, A, G=0):
    AP = (A + 3) // 4 * 4
    rw = a64(4 * N * AP)
    CNT = 6 * rw
    if G:
        GIDH = CNT
        GREC = a64(GIDH + 4 * N * AP * G)
        CNT = a64(GREC + 4 * N * AP * (1 + G))
    MISC = CNT + 512
    HDRS = MISC + kMiscBytes
    return a64(HDRS + N * kNumHeaders * kHeaderStride + kNumHeaders * 4 * AP * (1 + G))  # RINGS


def acc_cb_parts(S, A, rs, rows=2, tab=kTabCbBytes, sum_bytes=4):
    """acc_cb_bytes by component (main 48-52; the branch adds the fp8 factor CB and the cells scratch).
    sum_bytes: 4 fp32 (today: CB_ACC is MAXT x NT x 4096), 2 a bf16-sums what-if."""
    MAXT = (S + A - 1) // A
    NT = rs["NT"]
    return dict(
        tab=a64(tab), row=a64(rows * NT * rs["row_page"]), meta=a64(rows * 32), sums=a64(MAXT * NT * 1024 * sum_bytes),
        out=a64(2 * NT * kTile), w=a64(rows * kTile), factor=a64(rows * NT * rs["factor_page"]),
        cells=a64((rows + 1) * rs["cells"]),
    )  # fmt: skip


def acc_cb_bytes(*a, **k):
    return sum(acc_cb_parts(*a, **k).values())


def combine_l1_layout(N, S, rs, A, arena, acc_on_ports=False, inj_slots=64, depth=8, local_keep=8, shared=False,
                      pool_slots=0, sum_bytes=4):  # fmt: skip
    """combine_host.cpp combine_l1_layout (54-133)."""
    ISLOT = SLOT = rs["slot"]
    RINGS = state_layout(N, A, kGrants if shared else 0)
    MAXT = (S + A - 1) // A
    flat_pool = pool_slots > 0
    rows = kPoolRows if flat_pool else 2
    parts = acc_cb_parts(S, A, rs, rows, sum_bytes=sum_bytes)
    acc_cbs = sum(parts.values())
    out = dict(slot=rs["slot"], acc_fp32=MAXT * rs["NT"] * 1024 * sum_bytes, acc_cbs=acc_cbs, rings=RINGS,
               fits=True, why="", parts=parts, MAXT=MAXT)  # fmt: skip
    QP = inj_slots
    keep = (local_keep + min(32, QP)) * ISLOT if acc_on_ports else local_keep * ISLOT
    fit = pool_slots // A if flat_pool else fdiv(arena - RINGS - acc_cbs - keep, SLOT)
    cap = math.inf if not shared else (kSharedFlatPslMax if flat_pool else kSharedPslMax)
    PSL = int(min(depth * (N - 1), fit, cap))
    if shared and flat_pool:
        tab = max(kTabCbBytes, a64(1600 + 4 + 3 * PSL + 64))
        parts = acc_cb_parts(S, A, rs, kPoolRows, tab=tab, sum_bytes=sum_bytes)
        acc_cbs = out["acc_cbs"] = sum(parts.values())
        out["parts"] = parts
    out["PSL"] = PSL
    out["D"] = fdiv(PSL, N - 1) if N > 1 else 0
    if PSL < N - 1:
        return {**out, "fits": False, "why": f"landing pool {PSL} < {N - 1} slots (one per source chip)"}
    if PSL >= 4096:
        return {**out, "fits": False, "why": "landing pool >= 4096 slots (12-bit ring fields)"}
    acc_area = RINGS + (0 if flat_pool else PSL * SLOT)
    a_end = a64(acc_area) + acc_cbs
    if acc_on_ports:
        QL = min(16, fdiv(arena - a_end - min(32, QP) * ISLOT, ISLOT))
        QP = min(QP, fdiv(arena - a_end - QL * ISLOT, ISLOT))
        if QL < 2 or QP < 8:
            return {**out, "fits": False, "why": f"acc_on_ports: local ring {QL} / injection ring {QP} slots"}
        acc_used = a_end + QL * ISLOT + QP * ISLOT
        port_used = acc_used
    else:
        QL = min(16, fdiv(arena - a_end, ISLOT))
        if QL < 2:
            return {**out, "fits": False, "why": f"no room for the accumulators' local ring ({QL} slots)"}
        acc_used = a_end + QL * ISLOT
        port_used = a64(RINGS + QP * ISLOT) + kTabCbBytes
        if port_used > arena:
            return {**out, "fits": False, "why": f"port: {port_used >> 10} KB > the arena's {arena >> 10} KB"}
    out.update(QP=QP, QL=QL, acc_used=acc_used, port_used=port_used, landing=0 if flat_pool else PSL * SLOT)
    return out


def combine_choice_key(c, a_ref):
    L = c["layout"]
    return (min(L["D"], 3), 2 * c["n_acc"] >= a_ref, min(L["QP"], 64), L["D"], c["n_acc"], L["QL"])


def combine_auto(N, S, rs, n_cells, port_cells, arena, depth=8, a_max=kAccMax, mode=None, shared=False,
                 pool_slots=0, handoff=kHandoffDests, sum_bytes=4):  # fmt: skip
    """combine_host.cpp combine_auto (135-215). mode: None, 'apart', 'on_ports'. handoff: kHandoffDests."""
    score = lambda c: (min(c["layout"]["D"], 3), min(c["layout"]["QP"], 64), c["layout"]["D"], c["local_keep"],
                       c["layout"]["PSL"])  # fmt: skip
    res, why = dict(fits=False, best=None, modes={}), []
    for on_ports in (False, True):
        cells = n_cells if on_ports else n_cells - port_cells
        A = min(a_max, cells, handoff - port_cells)
        name = "acc_on_ports" if on_ports else "ports apart"
        if mode is not None and mode != ("on_ports" if on_ports else "apart"):
            continue
        if A < 1 or (on_ports and port_cells > A):
            why.append(f"{name}: {A} accumulator cells")
            continue
        best, last = None, None
        for keep in (8, 2):
            for qp in (64, 32, 16, 8):
                lay = combine_l1_layout(N, S, rs, A, arena, on_ports, qp, depth, keep, shared, pool_slots, sum_bytes)
                if not lay["fits"]:
                    last = lay
                    continue
                cand = dict(acc_on_ports=on_ports, n_acc=A, inj_slots=qp, depth=depth, local_keep=keep,
                            shared=shared, layout=lay)  # fmt: skip
                if best is None or score(cand) > score(best):
                    best = cand
        if best is None:
            why.append(f"{name} A {A}: {last['why']} at the shallowest rings")
            continue
        res["modes"][name] = best
    for m in ("ports apart", "acc_on_ports"):
        if m not in res["modes"]:
            continue
        c = res["modes"][m]
        a_ref = max(x["n_acc"] for x in res["modes"].values())
        if res["best"] is None or combine_choice_key(c, a_ref) > combine_choice_key(res["best"], a_ref):
            res["best"] = c
    res["fits"] = res["best"] is not None
    res["why"] = "; ".join(why)
    return res


def plan_with_landing(N, S, rs, n_cells, port_cells, arena, pool_slots, landing="auto", **kw):
    """make_combine_plan's landing pick (combine_program.cpp ~276-294): Rings, FlatCores, or auto (both, the higher
    combine_choice_key)."""
    if landing == "rings":
        return combine_auto(N, S, rs, n_cells, port_cells, arena, **kw), "rings"
    fc = combine_auto(N, S, rs, n_cells, port_cells, arena, pool_slots=pool_slots, **kw)
    if landing == "flat":
        return fc, "flat"
    au = combine_auto(N, S, rs, n_cells, port_cells, arena, **kw)
    if pool_slots > 0 and fc["fits"]:
        a_ref = max(au["best"]["n_acc"] if au["fits"] else 0, fc["best"]["n_acc"])
        if not au["fits"] or combine_choice_key(fc["best"], a_ref) > combine_choice_key(au["best"], a_ref):
            return fc, "flat"
    return au, "rings"


def exchange_arena_bytes(largest_free, static_cb_bytes=0):
    """combine_host.cpp 247-262: the combine's arena a core from the largest free L1 block."""
    reserve = a64(static_cb_bytes) + kWriterWordsRows * 64 + 2048 + 1024
    rows = (largest_free - reserve) // 64 // 32 * 32 - kWriterWordsRows - kArgsRows
    return rows * 64


# ---- the flat expert's arena and free L1 (flat_routed_expert_plan.cpp), for the pair split (np 1: GLM-5.3, Ergo's
# gated-I-2048 proxy) on the 12 x 10 grid: 64 gate/up, 32 down, 4 relays, the spare reader cell; 19 cells left
def al2k(b):
    return (b + 2047) // 2048 * 2048


def kd_of(pcd, it):
    for k in (8, 4, 2, 1):
        if k * pcd <= 16 and it % k == 0:
            return k
    raise ValueError


def flat_arena(H, I, E, NG=256, budget=1 << 30, mt_cap=4, w_tile=576, x_tile=1088, h_tile=1088, n_down=32, x_slots=24,
               dring=2.0):  # fmt: skip
    """make_flat_routed_expert_plan's fit loop (mt 4 / 2 / 1, h buffers 3 / 2) over make_plan's arena (np 1 pairs).
    mt_cap: the gate/up DST rule's cap (min(dst_tiles / gwt, 4)) - read from the device probe (Ergo H 8192: 2, GLM: 4)."""
    Ht, It = H // 32, I // 32
    np_, gwt, hpc = 1, 2, 1
    for mt_max in (4, 2, 1):
        for hbuf_max in (3, 2):
            mt = min(mt_cap, mt_max)
            # (the even split's x ring: the first of 24 / 16 / 12 slots whose weight ring + x ring fit the budget)
            xs = next((x for x in (24, 16, 12) if 2 * Ht * gwt * w_tile + x * mt * 8 * x_tile <= budget), None)
            if xs is None:
                continue
            x_slots = xs
            pcd = math.ceil(Ht / n_down)
            nk_gu = Ht // 8
            slot, ring_g = 8 * gwt, 2 * nk_gu
            x_bytes = mt * 8 * x_tile
            x_off = al2k(ring_g * slot * w_tile)
            hl_off = x_off + al2k(x_slots * x_bytes)
            kd = kd_of(pcd, It)
            dn_ring_max = round(dring * (It / kd)) * kd * pcd
            h_off = al2k(dn_ring_max * w_tile)
            h_tiles, out_tiles = It * mt, mt * pcd
            out_bytes = al2k(2 * out_tiles * 1088)
            dyn_half = 512
            while dyn_half < a64(NG * 4) + a64(4 * E):
                dyn_half *= 2
            hbuf = 3 if hbuf_max >= 3 and h_off + al2k(3 * h_tiles * h_tile) + out_bytes + 2048 <= budget else 2
            o_off = h_off + al2k(hbuf * h_tiles * h_tile)
            dn_bytes = min(o_off + out_bytes + 2048, budget)
            hp_off = hl_off + al2k(hbuf * mt * hpc * h_tile)
            gu_bytes = hp_off + al2k(2048)
            se = 16 if E <= 16 else (32 if E <= 32 else 64)
            meta_bytes = {16: 512, 32: 1024, 64: 2048}[se]
            dyn_bytes = 4 * dyn_half
            sbt = next(t for t in (32, 16, 8) if Ht % t == 0)
            seg = sbt * 64
            sb_off = al2k(4 * 32 * seg)
            land_off = sb_off + al2k(3 * mt * sbt * x_tile)
            relay_bytes = land_off + al2k(2 * 2 * mt * sbt * x_tile)
            meta_off = al2k(max(gu_bytes, dn_bytes, relay_bytes))
            dyn_off = meta_off + al2k(meta_bytes)
            arena = (dyn_off + al2k(dyn_bytes) + 2047) // 2048 * 2048
            if arena <= budget:
                return dict(arena=arena, mt=mt, hbuf=hbuf, gu_bytes=gu_bytes, dn_bytes=dn_bytes, relay_bytes=relay_bytes,
                            land_off=land_off, meta_off=meta_off, dyn_off=dyn_off, dyn_bytes=dyn_bytes)  # fmt: skip
            mt_cap = min(mt_cap, mt)
    raise ValueError("no flat plan fits")


def flat_free_classes(fp, arena_end, n_gu=64, n_down=32, n_prim=2, n_help=2, n_idle=1):
    """FlatRoutedExpertPlan::free_l1 (flat_routed_expert_plan.cpp): (cells, spans) per role class."""
    tail = a64(fp["dyn_off"] + fp["dyn_bytes"])
    cls = [
        ("gate/up", n_gu, [(fp["gu_bytes"], fp["meta_off"]), (tail, arena_end)]),
        ("down", n_down, [(tail, arena_end)]),
        ("primary relays", n_prim, [(0, fp["land_off"]), (fp["relay_bytes"], fp["meta_off"]), (tail, arena_end)]),
        ("helper relays", n_help, [(fp["land_off"], fp["meta_off"]), (tail, arena_end)]),
        ("idle / spare", n_idle, [(0, arena_end)]),
    ]
    return [(n, c, [(a64(b), e) for b, e in sp if e > a64(b)]) for n, c, sp in cls]


def pool_slots(classes, slot):
    """make_combine_plan's pool (combine_program.cpp ~205-240): whole slots a span, x the class's cells."""
    return sum(c * sum(min((e - b) // slot, 0xFFFF) for b, e in sp) for _, c, sp in classes)


# ------------------------------------------------------------------------------------------------------- validation
def validate():
    import ttnn  # noqa: F401  (host only: the bound C++ math, no device)

    mb = ttnn.experimental.moe_block
    n = bad = 0
    shapes = [(N, S, W) for N in (2, 4, 8, 16, 32) for S in (64, 160, 320, 640, 1280) for W in (2048, 4096, 6144, 8192)]
    arenas = [400 << 10, 900 << 10, 1200 << 10, 1382 << 10, 1415168]
    for (N, S, W), ar, (cells, ports), pool in itertools.product(shapes, arenas, ((19, 8), (30, 8), (19, 4)), (0, 2408)):
        for landing, shared in (("Rings", False), ("FlatCores", False), ("Shared", True)):
            got = mb.combine_auto(N, S, W, cells, ports, arena_bytes=ar, landing=getattr(mb.CombineLanding, landing),
                                  pool_slots=pool)  # fmt: skip
            mine = combine_auto(N, S, row_slot(W), cells, ports, ar, shared=shared,
                                pool_slots=pool if landing == "FlatCores" else 0)  # fmt: skip
            n += 1
            ok = got["fits"] == mine["fits"]
            if ok and got["fits"]:
                g, m = got, mine["best"]
                gl, ml = g["layout"], m["layout"]
                ok = (g["n_acc"] == m["n_acc"] and bool(g["acc_on_ports"]) == m["acc_on_ports"]
                      and all(gl[k] == ml[k] for k in ("PSL", "D", "QP", "QL", "acc_used", "port_used", "acc_cbs",
                                                         "rings", "slot")))  # fmt: skip
            if not ok:
                bad += 1
                if bad <= 5:
                    print("MISMATCH", N, S, W, ar, cells, ports, pool, landing, got, mine.get("best"), mine["why"])
    print(f"combine_auto mirror vs C++: {n - bad}/{n} identical")
    probe = os.path.join(HERE, "results", "e3_probe.json")
    if os.path.exists(probe):
        rows = json.load(open(probe))
        fb = fbad = 0
        for r in rows:
            if r.get("kind") != "flat" or "error" in r:
                continue
            budget = r["budget"] if r["budget"] > 0 else rows[0]["l1_bank_size"]
            m = flat_arena(r["H"], r["I"], r["E"], budget=budget, mt_cap=2 if r["H"] == 8192 else 4)
            fb += 1
            if (m["arena"], m["mt"], m["hbuf"]) != (r["flat_arena"], r["mt"], r["hbuf"]):
                fbad += 1
                print("FLAT MISMATCH", r["model"], r["E"], r["budget"], (m["arena"], m["mt"], m["hbuf"]),
                      (r["flat_arena"], r["mt"], r["hbuf"]))  # fmt: skip
        print(f"flat arena mirror vs device plans: {fb - fbad}/{fb} identical")
    return bad == 0


# ----------------------------------------------------------------------------------------------------------- tables
STAGES = {"8x4": 32, "4x4": 16}
TS = (2560, 5120, 10240, 20480)
L1_BANK = 1452096  # the probe (chip 3, slow dispatch, 12 x 10): ttnn reports l1_bank_size
PORTS = 8  # 4 directions x 2 links (num_links 2) a Galaxy chip; the 4x4-y's TP-line end chips have 6, max is 8
CELLS = 19  # 120 - 64 gate/up - 32 down - 4 relays - 1 spare (probe: n_gu 64, n_down 32, n_relays 4)


def ergo_env(H=8192, I=2048, n_down=32, largest_free=L1_BANK):
    arena = exchange_arena_bytes(largest_free)
    fp = flat_arena(H, I, 8, budget=largest_free, mt_cap=2 if H == 8192 else 4, n_down=n_down)
    if fp["arena"] > arena:  # (routed_experts_combine.cpp plan_routed_experts_combine_l1: refitted to the arena)
        fp = flat_arena(H, I, 8, budget=arena, mt_cap=2 if H == 8192 else 4, n_down=n_down)
    classes = flat_free_classes(fp, arena, n_down=n_down)
    return dict(arena=arena, fp=fp, classes=classes, cells=120 - 64 - n_down - 4 - 1)


def row_formats(H):
    return {
        "bf16": dict(rs=row_slot(H), halves=False),
        "fp8": dict(rs=row_slot(H, FP8, 32), halves=False),
        "int8": dict(rs=row_slot(H, INT8, 32), halves=False),
        "bf16 halves": dict(rs=row_slot(H // 2), halves=True),
    }


def plan_row(N, T, fmt, env, landing="auto", a_max=kAccMax, handoff=kHandoffDests, sum_bytes=4, splits=1, extra=0):
    """One (stage, T, format, landing, levers) plan, as make_combine_plan would pick it. Halves: two combines of H / 2
    on the same cells, each with half the core's arena and its own accumulators (the y writers address ports + both
    halves' accumulators: one half's handoff budget is (handoff - ports) / 2 + ports). extra: bytes a core taken off
    the combine's arena (a combine-side norm's tables / CBs)."""
    S = T // N // splits
    cells = env["cells"]
    rs, halves = fmt["rs"], fmt["halves"]
    k = 2 if halves else 1
    arena = (env["arena"] - extra) // k // 64 * 64
    hd = (handoff - PORTS) // 2 + PORTS if halves else handoff
    ps = pool_slots(env["classes"], rs["slot"]) // k  # (FlatCores: the flat cells' slots; halves share them)
    r, used = plan_with_landing(N, S, rs, cells, PORTS, arena, ps, landing, a_max=a_max, handoff=hd, sum_bytes=sum_bytes)
    out = dict(N=N, T=T, S=S, fits=r["fits"], why=r["why"], landing=used, halves=halves, pool=ps)
    if r["fits"]:
        b = r["best"]
        L = b["layout"]
        p = L["parts"]
        out.update(
            A=b["n_acc"], on_ports=b["acc_on_ports"], MAXT=L["MAXT"], D=L["D"], PSL=L["PSL"], QP=L["QP"], QL=L["QL"],
            sums=k * p["sums"], landing_b=k * L["landing"], cbs=k * (L["acc_cbs"] - p["sums"]), state=k * L["rings"],
            rings=k * (L["QL"] + (L["QP"] if b["acc_on_ports"] else 0)) * L["slot"], total=k * L["acc_used"] + extra,
        )
    else:  # the least an accumulator core needs: the most accumulators, on the ports, one landing slot a source
        A = min(a_max, cells, hd - PORTS)
        lay = combine_l1_layout(N, S, rs, A, arena, True, 8, 1, 2, pool_slots=0, sum_bytes=sum_bytes)
        need = lay["rings"] + (N - 1) * rs["slot"] + lay["acc_cbs"] + (2 + 8) * rs["slot"]
        need_fc = lay["rings"] + acc_cb_bytes(S, A, rs, kPoolRows, sum_bytes=sum_bytes) + (2 + 8) * rs["slot"]
        out.update(A=A, MAXT=lay["MAXT"], sums=k * lay["parts"]["sums"], need=k * need + extra,
                   need_fc=k * need_fc + extra)  # fmt: skip
    return out


def wire_bytes(fmt):
    return fmt["rs"]["row_bytes"] * (2 if fmt["halves"] else 1)


def comb_us(stage, T, fmt):
    """roofline.py's combine link time, scaled by the wire row's bytes over bf16's 2H (halves: 2 x H / 2 rows, the
    same bytes; their packet headers not counted)."""
    sys.path.insert(0, HERE)
    import roofline

    return roofline.block(roofline.ERGO, stage, T)["comb"] * wire_bytes(fmt) / (8192 * 2)


def kb(b):
    return f"{b / 1024:.0f}"


def fit_table(fmts, env, landings=("auto", "rings", "flat"), **lev):
    out = ["| stage | T | o | format | landing (picked) | A | MAXT | D | QP / QL | sums | landing | CBs | state | "
           "local + inj rings | total KB / 1382 | fits | binding | comb us |",
           "|" + "---|" * 18]  # fmt: skip
    for st, N in STAGES.items():
        for T in TS:
            for fname, f in fmts.items():
                for landing in landings:
                    r = plan_row(N, T, f, env, landing, **lev)
                    c = comb_us(st, T, f)
                    if r["fits"]:
                        bind = ("ports apart: A 11 (19 cells - 8 ports)" if not r["on_ports"]
                                else "A 19 (every free cell)")  # fmt: skip
                        if r["D"] < 3:
                            bind += f"; landing D {r['D']}"
                        out.append(
                            f"| {st} | {T} | {r['S']} | {fname} | {landing} ({r['landing']}) | "
                            f"{r['A']}{' on ports' if r['on_ports'] else ''} | {r['MAXT']} | {r['D']} | "
                            f"{r['QP']} / {r['QL']} | {kb(r['sums'])} | {kb(r['landing_b'])} | {kb(r['cbs'])} | "
                            f"{kb(r['state'])} | {kb(r['rings'])} | {kb(r['total'])} | yes | {bind} | {c:.0f} |"
                        )
                    else:
                        why = "sums " + kb(r["sums"]) + " KB at A " + str(r["A"])
                        out.append(
                            f"| {st} | {T} | {r['S']} | {fname} | {landing} | {r['A']} max | {r['MAXT']} | - | - | "
                            f"{kb(r['sums'])} | | | | | need >= {kb(r['need'] if landing == 'rings' else r['need_fc'])}"
                            f" | NO | {why} | {c:.0f} |"
                        )
    return out


def largest_T(N, fmt, env, landing="auto", **lev):
    best = 0
    for T in range(N * 32, 81921, N * 32):
        if plan_row(N, T, fmt, env, landing, **lev)["fits"]:
            best = T
    return best


def lever_sets(H=8192):
    f = row_formats(H)
    return [
        ("fp8 rows (branch), today's planner", f["fp8"], {}, None),
        ("int8 rows (branch), today's planner", f["int8"], {}, None),
        ("bf16 H-halves (2 combines of 4096)", f["bf16 halves"], {}, None),
        ("bf16 rows (NOT runnable: 16416 B > 15232 payload) - reference", f["bf16"], {}, None),
        ("fp8 + kAccMax 64 + kHandoffDests 64", f["fp8"], dict(a_max=64, handoff=64), None),
        ("fp8 + bf16 sums", f["fp8"], dict(sum_bytes=2), None),
        ("fp8 + 24 down cores (27 cells) + kAccMax 64 / handoff 64", f["fp8"], dict(a_max=64, handoff=64), 24),
        ("fp8 + 16 down cores (35 cells) + kAccMax 64 / handoff 64", f["fp8"], dict(a_max=64, handoff=64), 16),
        ("fp8 + 16 down cores (35 cells), kAccMax 32 / handoff 32", f["fp8"], {}, 16),
        ("fp8 + chunk_splits 2", f["fp8"], dict(splits=2), None),
        # (a combine-side per-route norm: g[e] rows staged in a 2-deep 16 KB bf16 row CB (from DRAM, or from a g
        # table on the flat cells' free tails over the NoC), one more landed row held across the two passes
        # (fp8: 8 KB codes + 16 KB FP16 factor tiles + 2 KB weight; int8 8.5 KB + 2 KB), a 4 KB fp32 sum-of-squares
        # scratch; or the 4 MB g table sharded over all 120 cores, 34 KB on each accumulator core too)
        ("fp8 + combine norm: g table shard 34 KB + g row CB 32 KB + row + scratch", f["fp8"],
         dict(extra=34 * 1024 + 32768 + 26624 + 4096), None),
        ("fp8 + combine norm: g rows (DRAM / flat-cell table) 32 KB CB + row + scratch", f["fp8"],
         dict(extra=32768 + 26624 + 4096), None),
        ("int8 + combine norm: g rows 32 KB CB + row + scratch", f["int8"],
         dict(extra=32768 + 8704 + 2048 + 4096), None),
    ]


def tables():
    env = ergo_env()
    print(f"arena a core {env['arena']} B ({kb(env['arena'])} KB) from the L1 bank {L1_BANK}; flat arena "
          f"{env['fp']['arena']} B (mt {env['fp']['mt']}, hbuf {env['fp']['hbuf']}); combine cells {env['cells']}, "
          f"ports {PORTS}")  # fmt: skip
    for name, c, sp in env["classes"]:
        print(f"  flat free: {name:15} x{c:3}: " + ", ".join(f"[{b >> 10}, {e >> 10}) KB" for b, e in sp))
    fmts = row_formats(8192)
    for f, d in fmts.items():
        rs = d["rs"]
        print(f"  {f:12} wire row {rs['row_bytes']} B + 32 trailer = {rs['row_bytes'] + 32} B "
              f"(payload 15232: {'ok' if rs['row_bytes'] + 32 <= 15232 else 'TOO BIG'}), slot {rs['slot']}, "
              f"pool slots {pool_slots(env['classes'], rs['slot'])}")  # fmt: skip
    print("\n## Fit table (Ergo H 8192, gated-I-2048 flat proxy)\n")
    print("\n".join(fit_table(fmts, env)))
    print("\n## Largest T that fits (multiples of 32 N), planner's landing choice / rings only / FlatCores only\n")
    print("| lever set | 8x4 auto | 8x4 rings | 8x4 flat | 4x4 auto | 4x4 rings | 4x4 flat |\n|---|---|---|---|---|---|---|")
    for name, f, lev, n_down in lever_sets():
        e = env if n_down is None else ergo_env(n_down=n_down)
        cols = [largest_T(N, f, e, l, **lev) for N in STAGES.values() for l in ("auto", "rings", "flat")]
        print(f"| {name} | " + " | ".join(str(c) for c in cols) + " |")
    print("\n## GLM-5.3 (H 6144) with the same arena: what runs today on the Galaxy\n")
    genv = ergo_env(H=6144)
    g = {"bf16": dict(rs=row_slot(6144), halves=False)}
    for st, N in STAGES.items():
        for T in (5120, 7680, 10240, 15360):
            r = plan_row(N, T, g["bf16"], genv)
            print(f"GLM {st} T {T}: fits {r['fits']} A {r['A']} D {r.get('D')} QP {r.get('QP')} QL {r.get('QL')} "
                  f"landing {r['landing']} total {kb(r.get('total', r.get('need', 0)))} KB")  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    a = ap.parse_args()
    if a.validate:
        sys.exit(0 if validate() else 1)
    tables()
