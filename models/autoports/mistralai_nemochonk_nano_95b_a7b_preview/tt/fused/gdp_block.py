"""GDP mixer sublayer as one program per chip (v1: one program per sublayer; tt/fused/README.md).

hub: h = RMSNorm_{attention_norm}(read(X)) -> one multicast per hub core into the grid-wide `act` landing
streamers, job "proj": this chip's fused projection [B, 4640] = h @ W_proj (bfp8, LoFi); each core's output tiles go
    straight into the GDP landing slots of the cores of their head and row tile (tt/gdp/role.py producer contract)
GDP role (tt/gdp/role.py): conv, l2norm, decay/beta, 3 delta-rule updates, o_norm, gate per (user, local head); the
    recurrent and conv state stay in DRAM; p [B, 384] (rounded to 1+6 bits) unicast into the relay core's landing
relay: one multicast of the whole [B, 384] to the grid-wide `gdp_wo` landing
streamers, job "wo": partial [B, 3072] = p @ W_o[:, chip slice]^T (fp32) -> local hub z slots + CCL buffer
CCL: line all-gather of the partials; hub: X <- write(X, sum of the 4 partials) at the end of the program.

The landings are model-lifetime L1 tensors sharded over the whole grid (resident.Landings): GDP cores use all 32 CB
ids, so a CB-backed landing over a bounding box (dense_ffn) cannot cover them.
"""
from __future__ import annotations

import torch
import ttnn

from .ccl import LineAllGather, all_gather, ccl_cores, second_ccl
from .hub import D, Hub, ResidualState, hub_count, rows_for
from .program import KERNEL_DIR, NO_SEM, FusedProgram, Role, Variant, crs, tile_bytes
from .resident import Landings, grid_cores
from .streamer import EPI_NONE, Dest, Job, Streamers, noc_xy

PROJ_TILES = 145  # 4640 / 32
WO_K = 384  # 6 local heads x 64


def rect_cells(free, n, area, grid):
    """`n` disjoint free rectangles of `area` cells (lines first, then the squarest shapes): [[(x, y), ...], ...]."""
    free = set(free)
    shapes = sorted({(w, area // w) for w in range(1, area + 1) if area % w == 0},
                    key=lambda s: (min(s) != 1, -max(s) if min(s) == 1 else abs(s[0] - s[1]), -s[0]))
    out = []
    for w, h in shapes:
        for y0 in range(grid.y - h + 1):
            for x0 in range(grid.x - w + 1):
                if len(out) == n:
                    return out
                cells = [(x, y) for y in range(y0, y0 + h) for x in range(x0, x0 + w)]
                if all(c in free for c in cells):
                    out.append(cells)
                    free.difference_update(cells)
    if len(out) < n:
        raise RuntimeError(f"no room for {n} rectangles of {area} cores")
    return out



def gdp_placement(mesh, B, upc, taken):
    """{(h, g): core}: the cores of (head h, row tile rt) on one free rectangle (a line where possible): one multicast
    per (head, row tile) for every projection run."""
    from ..gdp import decode as gd

    R, RT = rows_for(B)
    grid = mesh.compute_with_storage_grid_size()
    free = [(x, y) for y in range(grid.y) for x in range(grid.x) if (x, y) not in taken]
    out = {}
    g0 = 0
    for rt in range(RT):
        users = min(R, B - rt * R)
        L = (users + upc - 1) // upc
        lines = rect_cells(free, gd.H_LOCAL, L, grid)
        for h, cells in enumerate(lines):
            for i, (x, y) in enumerate(cells):
                out[(h, g0 + i)] = ttnn.CoreCoord(x, y)
        used = {c for cells in lines for c in cells}
        free = [c for c in free if c not in used]
        g0 += L
    return out


def dests_to(mesh, cores, addr, sem, first, count, row_stride=0, rt_mask=0):
    """[(Dest, cores reached)]: one multicast if `cores` fill their bounding rectangle, else one unicast per core."""
    xs, ys = [c.x for c in cores], [c.y for c in cores]
    if len(cores) > 1 and (max(xs) - min(xs) + 1) * (max(ys) - min(ys) + 1) == len(cores):
        a = noc_xy(mesh, ttnn.CoreCoord(min(xs), min(ys)))
        b = noc_xy(mesh, ttnn.CoreCoord(max(xs), max(ys)))
        lo, hi = (min(a[0], b[0]), min(a[1], b[1])), (max(a[0], b[0]), max(a[1], b[1]))
        return [(Dest(1, *lo, *hi, addr, sem, len(cores), 0, first, count, row_stride, rt_mask), list(cores))]
    out = []
    for c in cores:
        x, y = noc_xy(mesh, c)
        out.append((Dest(0, x, y, x, y, addr, sem, 1, 0, first, count, row_stride, rt_mask), [c]))
    return out


def default_layout(mesh, B, upc, per_bank=4, hubs=None):
    """(streamer placement, hub cores, ccl core, relay core, GDP placement map): streamers next to the banks, then
    the first hub rectangle (squarest first, every position) that leaves room for the GDP rectangles."""
    from .streamer import dram_bank_cores

    hubs = hubs or hub_count(B)
    grid = mesh.compute_with_storage_grid_size()
    placement = dram_bank_cores(mesh, per_bank)
    taken0 = {(c.x, c.y) for _, c in placement}
    shapes = sorted(((w, hubs // w) for w in range(1, hubs + 1)
                     if hubs % w == 0 and w <= grid.x and hubs // w <= grid.y),
                    key=lambda s: (abs(s[0] - s[1]), -s[0]))
    for w, h in shapes:
        for y0 in range(grid.y - h + 1):
            for x0 in range(grid.x - w + 1):
                run = [(x, y) for y in range(y0, y0 + h) for x in range(x0, x0 + w)]
                if any(c in taken0 for c in run):
                    continue
                taken = taken0 | set(run)
                free = [(x, y) for y in range(grid.y) for x in range(grid.x) if (x, y) not in taken]
                ccl, relay = free[0], free[1]
                ccl2 = second_ccl(free[2:])  # NCF_CCL_LINKS=2
                try:
                    gmap = gdp_placement(mesh, B, upc, taken | {ccl, relay} | ({ccl2} if ccl2 else set()))
                except RuntimeError:
                    continue
                cc = lambda c: ttnn.CoreCoord(*c)  # noqa: E731
                return placement, [cc(c) for c in run], [cc(ccl), cc(ccl2)] if ccl2 else cc(ccl), cc(relay), gmap
    raise RuntimeError(f"no layout for B={B} upc={upc} per_bank={per_bank} hubs={hubs}")


class GdpMixer:
    def __init__(self, mesh, state: ResidualState, landings: Landings, gdp_resident, consts, slot_tab, weights, *,
                 gamma, read_logits, write_logits, retention_logits, placement, ccl_core, relay_core,
                 users_per_core=1, parity=0, block_tiles=12, ring_blocks=16, max_inflight=2, trace=True,
                 weight_tensor=None, wdtype=ttnn.bfloat8_b, head=None, cache_name=None, gather=None, ring_tensor=None,
                 ring_cores=None):
        """weights: tt/gdp/decode.py GdpWeights of the block (host fp32); consts: its GdpDecode (head constants +
        the layer's GdpState); gdp_resident: tt/gdp/role.py GdpResident (placement map, landing, constants);
        slot_tab: the [1, 32] uint32 slot table (row -> state slot).
        head: None = this program writes its own update at its tail (tail_write). Or (prev_write_logits,
        prev_retention_logits, zcount_prev): the hub writes the previous sublayer's update at its head and this
        program's update is left in z[parity] for the next program's head (zcount_out: its entry count per hub core;
        zcount_prev None = 0, host-written). "first": no write at all (the first program after the embedding).
        gather: the projection outputs go to an L1 buffer on the relay core (per (row tile, head): the head's landing
        slots, the gate tile in each), and the relay multicasts each head's slots to its column once (many small
        multicasts from the 32 streamers into overlapping columns serialise: 83 us at B=16)."""
        from ..gdp import decode as gd
        from ..gdp import role as gr

        self.mesh, self.state = mesh, state
        p = self.plan = state.plan
        B, R, RT = p.B, p.R, p.RT
        TP = int(mesh.shape[1])
        self.prog = prog = FusedProgram(mesh, f"gdp_mixer.p{parity}")
        grid = grid_cores(mesh)
        scores = [c for _, c in placement]
        S = len(scores)
        # two waves (GDP agent): wave 1 = q, k, gate (the recurrence's K4 and R steps start on it), wave 2 = v, z;
        # one streamer job each (every core streams its wave-1 tiles first), each wave on its own landing semaphore
        import inspect
        import os

        two = (os.environ.get("NEMO_GDP_WAVES", "2") == "2"  # default 2 after gdp_waves4, decode_combo (1: one wave)
               and "land_count2" in inspect.signature(gr.GdpRole.__init__).parameters)
        # wave 1 has 97 tiles: on S = 32 streamers one core would stream 4 (+1 tile time, ~6.5 us at B=1, on its
        # head's GDP core). A 33rd reader (a free core next to a bank) takes the gate tile: that bank reads 13 tiles
        # instead of 12 (NEMO_GDP_EXTRA_READER=0: off)
        extra = None
        # ring_tensor (resident ring, cross-program prefetch): the extra reader needs its core in the ring's cores
        # (ring_cores; DecodeStep allocates it on every bank core candidate)
        rc = None if ring_tensor is None else {(c.x, c.y) for c in (ring_cores or ())}
        if two and gdp_resident is not None and 97 % S == 1 \
                and os.environ.get("NEMO_GDP_EXTRA_READER", "1") == "1":
            from .streamer import dram_bank_cores

            taken = ({(c.x, c.y) for c in scores} | {(c.x, c.y) for c in p.cores}
                     | {(c.x, c.y) for c in gdp_resident.cores} | {(c.x, c.y) for c in ccl_cores(ccl_core)}
                     | {(relay_core.x, relay_core.y)})
            try:
                extra = next(((b, c) for b, c in dram_bank_cores(mesh, 5) if (c.x, c.y) not in taken
                              and (rc is None or (c.x, c.y) in rc)), None)
            except RuntimeError:
                extra = None
        self.extra_reader = extra
        if extra is not None:
            placement = list(placement) + [extra]
            scores = scores + [extra[1]]
        SC = len(scores)
        tb_act = tile_bytes(ttnn.bfloat16, R)
        tb_out = tile_bytes(ttnn.float32, R)
        gx0, gy0 = noc_xy(mesh, grid[0])
        gx1, gy1 = noc_xy(mesh, grid[-1])

        act, a_act, _ = landings.cb(prog, "act", D // 32, scores)
        wo_in, a_wo, _ = landings.cb(prog, "gdp_wo", WO_K // 32, scores, cb_name="wo_in")
        s_act = prog.sem("act", grid)
        s_wo = prog.sem("wo", grid)
        s_relay = prog.sem("relay", [relay_core])
        out_p = prog.cb("out_p", scores, ttnn.bfloat16, 2 * RT * 2, tile=(R, 32))
        out_w = prog.cb("out_w", scores, ttnn.float32, 2 * RT * 2, tile=(R, 32))

        # GDP role: p of every item unicast into the relay's copy of the gdp_wo landing
        rx, ry = noc_xy(mesh, relay_core)
        wo_dest = Dest(0, rx, ry, rx, ry, a_wo, s_relay, 1)
        land_counts = [{}, {}]
        kw = dict(land_count2=lambda chip, core: land_counts[1].get((core.x, core.y), 0)) if two else {}
        self.gdp = role = gr.GdpRole(prog, consts, slot_tab, batch=B, users_per_core=users_per_core,
                                     resident=gdp_resident, wo_dest=lambda chip: wo_dest,
                                     land_count=lambda chip, core: land_counts[0].get((core.x, core.y), 0), **kw)
        NS = gr.LAND_SLOTS
        if two:
            waves = [list(range(96)) + [PROJ_TILES - 1], list(range(96, PROJ_TILES - 1))]
            wave_slots = [[(0, 16), (gr.LAND_GATE, 1)], [(16, NS - 1 - 16)]]  # per head: v 16..21, z 22..23
            land_sems = [role.land_sem, role.land_sem2]
        else:
            waves = [list(range(PROJ_TILES))]
            wave_slots = [[(0, NS)]]
            land_sems = [role.land_sem]
        self.waves = len(waves)
        slot_of = {T: gr.landing_slot(T) for T in range(PROJ_TILES)}

        def split_of(n):
            base, extra = divmod(n, S)
            sp = [base + (1 if i < extra else 0) for i in range(S)]
            return sp, [sum(sp[:i]) for i in range(S)]

        if extra is not None:  # the extra reader streams the gate tile (the last of wave 1) and nothing else
            sp0 = split_of(len(waves[0]) - 1)[0] + [1]
            sp1 = split_of(len(waves[1]))[0] + [0]
            splits = [(sp, [sum(sp[:i]) for i in range(S + 1)]) for sp in (sp0, sp1)]
        else:
            splits = [split_of(len(wt)) for wt in waves]
        w_full = [gd.projection_weight(weights, c).T.contiguous() for c in range(TP)]  # [4640, 3072]
        w_waves = [[torch.cat([w_full[c][T * 32:(T + 1) * 32] for T in wt]) for c in range(TP)] for wt in waves]

        if gather is None:  # B=1: direct multicasts measured 71.9 us vs 75.5 gathered; B=16: 187 -> 143 us
            gather = B > 1
        HB = NS * tb_act  # one head's landing bytes
        # NCF_GDP_RELAYS=6 (opt-in, GDP agent): one relay per head column on the free core nearest it; each gathers
        # only its head's projection tiles and multicasts them to its column (wave 1 from BRISC, wave 2 from NCRISC),
        # the 6 in parallel (one relay serialised ~2.7 multicasts per head and wave at ~0.9 us each: B=16 wave-1
        # landing ~8 us after the projection). The main relay keeps the activation and p -> wo stages.
        self.head_relays = None
        if gather and os.environ.get("NCF_GDP_RELAYS", "1") == "6":
            from .ccl import ccl_cores as _ccl_cores

            used = ({(c.x, c.y) for c in scores} | {(c.x, c.y) for c in p.cores} | {(c.x, c.y) for c in role.cores}
                    | {(c.x, c.y) for c in _ccl_cores(ccl_core)} | {(relay_core.x, relay_core.y)})
            free = [c for c in grid if (c.x, c.y) not in used]
            picks = []
            for hh in range(gd.H_LOCAL):
                col = [c for rt in range(RT) for c in role.column(hh, rt)]
                cand = [c for c in free if (c.x, c.y) not in {(q.x, q.y) for q in picks}]
                if not cand:
                    raise RuntimeError("NCF_GDP_RELAYS=6: not enough free cores for the head relays")
                picks.append(min(cand, key=lambda c: (sum(abs(c.x - q.x) + abs(c.y - q.y) for q in col), c.y, c.x)))
            self.head_relays = picks
        HR = self.head_relays
        if HR:
            s_gath = [[prog.sem(f"gath{w}h{hh}", [HR[hh]]) for hh in range(gd.H_LOCAL)] for w in range(len(waves))]
        else:
            s_gath = [prog.sem(f"gath{w}", [relay_core]) for w in range(len(waves))] if gather else []
        if gather and HR:
            from .resident import LANDING_MODE, LOCAL_LANDINGS

            assert LANDING_MODE == "cb" and LOCAL_LANDINGS, "NCF_GDP_RELAYS=6 needs local program landings"
            hb_ = [prog.landing_addr(prog.local_landing(f"gdp.gather.h{hh}", HR[hh], RT * HB))
                   for hh in range(gd.H_LOCAL)]
            g_addr = lambda rt, hh, slot: hb_[hh] + rt * HB + slot * tb_act  # noqa: E731
        elif gather:
            from .ccl import scratch

            # in the shared scratch region: on the relay core, which no other staging of this program uses
            from .resident import LANDING_MODE

            gb = RT * gd.H_LOCAL * HB
            if LANDING_MODE == "cb":  # intra-program (streamers -> relay core): a program landing
                from .resident import LOCAL_LANDINGS

                g_base = (prog.landing_addr(prog.local_landing("gdp.gather", relay_core, gb)) if LOCAL_LANDINGS
                          else prog.landing("gdp.gather", ttnn.uint32, -(-gb // 4096), page=4096)[1])
            else:
                self.gather_buf = scratch(mesh, gb)
                prog.io_tensors.append(self.gather_buf)
                g_base = self.gather_buf.buffer_address()
            g_addr = lambda rt, hh, slot: (g_base  # noqa: E731
                                           + (rt * gd.H_LOCAL + hh) * HB + slot * tb_act)

        def groups(w, lo, hi):
            """(head or None, first slot, first local tile, count): runs of this core's tiles [lo, hi) of wave w that
            are consecutive projection tiles of one head landing in consecutive slots."""
            out = []
            for j in range(lo, hi):
                h, sl = slot_of[waves[w][j]]
                if out and h is not None and out[-1][0] == h and out[-1][1] + out[-1][3] == sl \
                        and waves[w][j - 1] + 1 == waves[w][j]:
                    out[-1][3] += 1
                else:
                    out.append([h, sl, j, 1])
            return out

        def proj_entries(w, ci):
            sp, n0 = splits[w]
            lo, hi = n0[ci], n0[ci] + sp[ci]
            out = []
            for h, sl, j, n in groups(w, lo, hi):
                for rt in range(RT):
                    heads = range(gd.H_LOCAL) if h is None else [h]
                    for hh in heads:  # the gate tile: once per head
                        if gather and HR:
                            hx, hy = noc_xy(mesh, HR[hh])
                            out.append((Dest(0, hx, hy, hx, hy, g_addr(rt, hh, sl), s_gath[w][hh], 1, 0, j - lo, n,
                                             0, 1 << rt), [("g", hh)]))
                        elif gather:
                            out.append((Dest(0, rx, ry, rx, ry, g_addr(rt, hh, sl), s_gath[w], 1, 0, j - lo, n, 0,
                                             1 << rt), []))
                        else:
                            out += dests_to(mesh, role.column(hh, rt), role.land_addr(sl), land_sems[w], j - lo, n,
                                            0, 1 << rt)
            return out

        gathered = [0] * len(waves)
        gathered_h = [[0] * gd.H_LOCAL for _ in waves]  # head relays: entries per (wave, head)
        for w in range(len(waves)):
            for ci in range(SC):
                for _, cores in proj_entries(w, ci):
                    gathered[w] += 1
                    for c in cores:
                        if isinstance(c, tuple):  # ("g", head): a gathered entry for that head's relay
                            gathered_h[w][c[1]] += 1
                            continue
                        land_counts[w][(c.x, c.y)] = land_counts[w].get((c.x, c.y), 0) + 1
        gather_stages = []
        nc_stages = []  # odd heads go out from NCRISC (the other NOC) at the same time
        n_br = n_nc = 0
        hr_stages = [[[], []] for _ in range(gd.H_LOCAL)]  # head relays: [BRISC (wave 1), NCRISC (wave 2)] words
        hr_n = [[0, 0] for _ in range(gd.H_LOCAL)]
        if gather and HR:
            for w in range(len(waves)):
                k = w if len(waves) == 2 else 0
                for hh in range(gd.H_LOCAL):
                    first = True
                    for rt in range(RT):
                        for sl, n in wave_slots[w]:
                            ds = dests_to(mesh, role.column(hh, rt), role.land_addr(sl), land_sems[w], 0, 0)
                            for _, cores in ds:
                                for c in cores:
                                    land_counts[w][(c.x, c.y)] = land_counts[w].get((c.x, c.y), 0) + 1
                            lst = hr_stages[hh][k]
                            lst += ([s_gath[w][hh], gathered_h[w][hh]] if first else [NO_SEM, 0]) \
                                + [g_addr(rt, hh, sl), 1, n * tb_act, len(ds)]
                            first = False
                            for d, _ in ds:
                                lst += d.words()
                            hr_n[hh][k] += 1
        elif gather:
            for w in range(len(waves)):
                first = [True, True]
                for rt in range(RT):
                    for hh in range(gd.H_LOCAL):
                        for sl, n in wave_slots[w]:
                            ds = dests_to(mesh, role.column(hh, rt), role.land_addr(sl), land_sems[w], 0, 0)
                            for _, cores in ds:
                                for c in cores:
                                    land_counts[w][(c.x, c.y)] = land_counts[w].get((c.x, c.y), 0) + 1
                            odd = hh % 2
                            lst = nc_stages if odd else gather_stages
                            lst += ([s_gath[w], gathered[w]] if first[odd] else [NO_SEM, 0]) \
                                + [g_addr(rt, hh, sl), 1, n * tb_act, len(ds)]
                            first[odd] = False
                            for d, _ in ds:
                                lst += d.words()
                            if odd:
                                n_nc += 1
                            else:
                                n_br += 1
        self.n_gather = n_br
        st = self.streamers = Streamers(prog, "gdp", placement, rows=R, row_tiles=RT, block_tiles=block_tiles,
                                        ring_blocks=ring_blocks, max_inflight=max_inflight, wdtype=wdtype,
                                        ring_tensor=ring_tensor)
        for w in range(len(waves)):
            st.add_job(Job(f"proj{w}", w_waves[w], act, s_act if w == 0 else NO_SEM, 1 if w == 0 else 0, out_p,
                           epi=EPI_NONE, ct=1, pop_act=(w == len(waves) - 1),
                           dests=lambda chip, ci, core, w=w: [d for d, _ in proj_entries(w, ci)], split=splits[w][0],
                           hifi=True))

        # wo: [3072, 384] per chip, 96 output tiles
        nw = D // 32
        base, extra = divmod(nw, S)
        split_w = [base + (1 if i < extra else 0) for i in range(S)] + [0] * (SC - S)
        n0w = [sum(split_w[:i]) for i in range(SC)]
        w_o = [weights.wo[:, c * WO_K:(c + 1) * WO_K].contiguous() for c in range(TP)]

        if head is None:
            hub = Hub(prog, state, gamma=gamma, read_logits=read_logits, write_logits=write_logits,
                      retention_logits=retention_logits, parity=parity, head_write=False, tail_write=True)
        elif head == "first":  # the first program after the embedding: nothing to write
            hub = Hub(prog, state, gamma=gamma, read_logits=read_logits, parity=parity, head_write=False,
                      tail_write=False)
        else:
            hub = Hub(prog, state, gamma=gamma, read_logits=read_logits, write_logits=list(head[0]),
                      retention_logits=list(head[1]), parity=parity, head_write=True, tail_write=False)
        self.hub = hub
        self.ccl = cc = all_gather(prog, ccl_core, hub)
        P = p.rtiles_per_hub
        hx = [noc_xy(mesh, c) for c in p.cores]

        def split_h(ci):
            lo0, hi0 = n0w[ci], n0w[ci] + split_w[ci]
            for h in range(p.H):
                lo, hi = max(lo0, h * P), min(hi0, (h + 1) * P)
                if lo < hi:
                    yield h, lo, hi, lo0

        local_entries = [0] * p.H
        ccl_entries = 0
        for ci in range(S):
            for h, _, _, _ in split_h(ci):
                local_entries[h] += 1
                ccl_entries += 1

        def wo_dests(chip, ci, core):
            out = []
            rank = chip[1]
            for h, lo, hi, lo0 in split_h(ci):
                m = lo - h * P
                out.append(Dest(0, *hx[h], *hx[h], hub.z_slot_addr(rank) + m * tb_out, hub.zsem, 1, 0,
                                lo - lo0, hi - lo, p.F * 4096))
                out.append(Dest(0, *cc.xy(h), *cc.xy(h), cc.buf_addr(h) + m * tb_out, cc.sem_of(h), 1, 0, lo - lo0, hi - lo,
                                p.F * 4096))
            return out

        ct_w = 2 if all(n % 2 == 0 for n in split_w) and RT <= 2 else 1
        st.add_job(Job("wo", w_o, wo_in, s_wo, 1, out_w, epi=EPI_NONE, ct=ct_w, dests=wo_dests, split=split_w, hifi=True))

        # relay: waits for the 6 B item signals, then one multicast of the [B, 384] landing to the grid
        row_bytes = (WO_K // 32) * tb_act
        relay_dest = Dest(1, gx0, gy0, gx1, gy1, a_wo, s_wo, len(grid), 1, 0, 0, row_bytes)
        # the hub's activation goes through the relay (one multicast to the grid instead of H)
        s_relay_act = prog.sem("relay_act", [relay_core])
        wait1 = hub.act_via_relay(relay_core, lambda off: a_act + off, s_relay_act)
        act_dest = Dest(1, gx0, gy0, gx1, gy1, a_act, s_act, len(grid), 1, 0, 0, 0)
        # s_relay counts the 6 B item signals (the gathered projection entries count on s_gath, one per wave)
        relay_args = ([2 + self.n_gather] + wait1 + [a_act, 1, RT * (D // 32) * tb_act, 1]
                      + act_dest.words() + gather_stages
                      + [s_relay, gd.H_LOCAL * B, a_wo, RT, row_bytes,
                         1] + relay_dest.words())
        nc_args = [n_nc] + nc_stages
        prog.add_role(Role("relay", f"{KERNEL_DIR}/feeder_role.cpp", {}, [Variant([relay_core])],
                           defines=["NC_SEND"] if n_nc else [],
                           per_core={"brisc": lambda chip, c: relay_args, "ncrisc": lambda chip, c: nc_args}))
        if HR:
            hidx = {(c.x, c.y): i for i, c in enumerate(HR)}
            prog.add_role(Role("head_relay", f"{KERNEL_DIR}/feeder_role.cpp", {}, [Variant(list(HR))],
                               defines=["NC_SEND"],
                               per_core={"brisc": lambda chip, c: [hr_n[hidx[(c.x, c.y)]][0]]
                                         + hr_stages[hidx[(c.x, c.y)]][0],
                                         "ncrisc": lambda chip, c: [hr_n[hidx[(c.x, c.y)]][1]]
                                         + hr_stages[hidx[(c.x, c.y)]][1]}))
        self.zcount_out = [local_entries[h] + (TP - 1) * cc.packets_per_hub() for h in range(p.H)]
        if head is None:
            hub.zcount = self.zcount_out
        elif head == "first":
            hub.zcount = [0] * p.H
        else:
            hub.zcount = list(head[2]) if head[2] is not None else [0] * p.H
        cc.set_ready(local_entries)

        if weight_tensor is not None:  # (tensor, core_offset) of the other parity's program
            st.weight_tensor, st.core_offset = weight_tensor
            prog.io_tensors.append(st.weight_tensor)
        else:
            from ..common import heartbeat

            with heartbeat("gdp_mixer weights", every=20):
                st.build_weights(cache_name)
        self.weights = (st.weight_tensor, st.core_offset)
        st.role()
        hub.role()
        cc.role()
        if trace:
            prog.enable_trace()
        self.floor_bytes = st.weight_bytes_per_chip()

    def run(self, **kw):
        return self.prog.run(**kw)
