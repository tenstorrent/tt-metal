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

import ttnn

from .ccl import LineAllGather
from .hub import D, Hub, ResidualState, rows_for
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


_GATHER = {}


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

    hubs = hubs or (3 if B <= 8 else 12)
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
                try:
                    gmap = gdp_placement(mesh, B, upc, taken | {ccl, relay})
                except RuntimeError:
                    continue
                cc = lambda c: ttnn.CoreCoord(*c)  # noqa: E731
                return placement, [cc(c) for c in run], cc(ccl), cc(relay), gmap
    raise RuntimeError(f"no layout for B={B} upc={upc} per_bank={per_bank} hubs={hubs}")


class GdpMixer:
    def __init__(self, mesh, state: ResidualState, landings: Landings, gdp_resident, consts, slot_tab, weights, *,
                 gamma, read_logits, write_logits, retention_logits, placement, ccl_core, relay_core,
                 users_per_core=1, parity=0, block_tiles=12, ring_blocks=16, max_inflight=2, trace=True,
                 weight_tensor=None, wdtype=ttnn.bfloat8_b, head=None, cache_name=None, gather=None, ring_tensor=None):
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
        tb_act = tile_bytes(ttnn.bfloat16, R)
        tb_out = tile_bytes(ttnn.float32, R)
        gx0, gy0 = noc_xy(mesh, grid[0])
        gx1, gy1 = noc_xy(mesh, grid[-1])

        L_act = landings.get("act", D // 32)
        L_wo = landings.get("gdp_wo", WO_K // 32)
        s_act = prog.sem("act", grid)
        s_wo = prog.sem("wo", grid)
        s_relay = prog.sem("relay", [relay_core])
        act = prog.cb("act", scores, ttnn.bfloat16, RT * (D // 32), tile=(R, 32), tensor=L_act)
        wo_in = prog.cb("wo_in", scores, ttnn.bfloat16, RT * (WO_K // 32), tile=(R, 32), tensor=L_wo)
        out_p = prog.cb("out_p", scores, ttnn.bfloat16, 2 * RT * 2, tile=(R, 32))
        out_w = prog.cb("out_w", scores, ttnn.float32, 2 * RT * 2, tile=(R, 32))

        # GDP role: p of every item unicast into the relay's copy of the gdp_wo landing
        rx, ry = noc_xy(mesh, relay_core)
        wo_dest = Dest(0, rx, ry, rx, ry, L_wo.buffer_address(), s_relay, 1)
        land_counts = {}
        self.gdp = role = gr.GdpRole(prog, consts, slot_tab, batch=B, users_per_core=users_per_core,
                                     resident=gdp_resident, wo_dest=lambda chip: wo_dest,
                                     land_count=lambda chip, core: land_counts[(core.x, core.y)])

        # proj: 145 output tiles, 5 or 4 per streamer core
        base, extra = divmod(PROJ_TILES, S)
        split_p = [base + (1 if i < extra else 0) for i in range(S)]
        n0p = [sum(split_p[:i]) for i in range(S)]
        w_proj = [gd.projection_weight(weights, c).T.contiguous() for c in range(TP)]  # [4640, 3072]
        runs = gr.landing_runs()  # (head or None, first tile, first slot, count)

        if gather is None:  # B=1: direct multicasts measured 71.9 us vs 75.5 gathered; B=16: 187 -> 143 us
            gather = B > 1
        NS = gr.LAND_SLOTS
        HB = NS * tb_act  # one head's landing bytes
        if gather:
            import torch

            gb = RT * gd.H_LOCAL * HB
            shard = ttnn.ShardSpec(crs([relay_core]), [1, gb // 2], ttnn.ShardOrientation.ROW_MAJOR)
            key = (id(mesh), relay_core.x, relay_core.y, gb)  # shared by the GDP programs (see ccl._STAGING)
            if key not in _GATHER:
                _GATHER[key] = ttnn.from_torch(
                    torch.zeros(1, gb // 2), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                    memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                                    shard),
                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            self.gather_buf = _GATHER[key]
            prog.io_tensors.append(self.gather_buf)
            g_addr = lambda rt, hh, slot: (self.gather_buf.buffer_address()  # noqa: E731
                                           + (rt * gd.H_LOCAL + hh) * HB + slot * tb_act)

        def proj_entries(ci):
            lo, hi = n0p[ci], n0p[ci] + split_p[ci]
            out = []
            for h, t0, s0, n in runs:
                a, b = max(lo, t0), min(hi, t0 + n)
                if a >= b:
                    continue
                for rt in range(RT):
                    heads = range(gd.H_LOCAL) if h is None else [h]
                    for hh in heads:  # the gate tile: once per head
                        if gather:
                            out.append((Dest(0, rx, ry, rx, ry, g_addr(rt, hh, s0 + (a - t0)), s_relay, 1, 0, a - lo,
                                             b - a, 0, 1 << rt), []))
                        else:
                            out += dests_to(mesh, role.column(hh, rt), role.land_addr(s0 + (a - t0)), role.land_sem,
                                            a - lo, b - a, 0, 1 << rt)
            return out

        gathered = 0
        for ci in range(S):
            for _, cores in proj_entries(ci):
                gathered += 1
                for c in cores:
                    land_counts[(c.x, c.y)] = land_counts.get((c.x, c.y), 0) + 1
        gather_stages = []
        nc_stages = []  # odd heads go out from NCRISC (the other NOC) at the same time
        if gather:
            for rt in range(RT):
                for hh in range(gd.H_LOCAL):
                    ds = dests_to(mesh, role.column(hh, rt), role.land_addr(0), role.land_sem, 0, 0)
                    for _, cores in ds:
                        for c in cores:
                            land_counts[(c.x, c.y)] = land_counts.get((c.x, c.y), 0) + 1
                    lst = nc_stages if hh % 2 else gather_stages
                    first = not lst
                    lst += ([s_relay, gathered] if first else [NO_SEM, 0]) + [g_addr(rt, hh, 0), 1, HB, len(ds)]
                    for d, _ in ds:
                        lst += d.words()
        self.n_gather = RT * ((gd.H_LOCAL + 1) // 2) if gather else 0
        n_nc = RT * (gd.H_LOCAL // 2) if gather else 0
        st = self.streamers = Streamers(prog, "gdp", placement, rows=R, row_tiles=RT, block_tiles=block_tiles,
                                        ring_blocks=ring_blocks, max_inflight=max_inflight, wdtype=wdtype,
                                        ring_tensor=ring_tensor)
        st.add_job(Job("proj", w_proj, act, s_act, 1, out_p, epi=EPI_NONE, ct=1,
                       dests=lambda chip, ci, core: [d for d, _ in proj_entries(ci)], split=split_p, hifi=True))

        # wo: [3072, 384] per chip, 96 output tiles
        nw = D // 32
        base, extra = divmod(nw, S)
        split_w = [base + (1 if i < extra else 0) for i in range(S)]
        n0w = [sum(split_w[:i]) for i in range(S)]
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
        self.ccl = cc = LineAllGather(prog, ccl_core, hub)
        P = p.rtiles_per_hub
        hx = [noc_xy(mesh, c) for c in p.cores]
        cx = noc_xy(mesh, ccl_core)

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
                out.append(Dest(0, *cx, *cx, cc.buf_addr(h) + m * tb_out, cc.sem, 1, 0, lo - lo0, hi - lo,
                                p.F * 4096))
            return out

        ct_w = 2 if all(n % 2 == 0 for n in split_w) and RT <= 2 else 1
        st.add_job(Job("wo", w_o, wo_in, s_wo, 1, out_w, epi=EPI_NONE, ct=ct_w, dests=wo_dests, split=split_w, hifi=True))

        # relay: waits for the 6 B item signals, then one multicast of the [B, 384] landing to the grid
        row_bytes = (WO_K // 32) * tb_act
        relay_dest = Dest(1, gx0, gy0, gx1, gy1, L_wo.buffer_address(), s_wo, len(grid), 1, 0, 0, row_bytes)
        # the hub's activation goes through the relay (one multicast to the grid instead of H)
        s_relay_act = prog.sem("relay_act", [relay_core])
        wait1 = hub.act_via_relay(relay_core, lambda off: L_act.buffer_address() + off, s_relay_act)
        act_dest = Dest(1, gx0, gy0, gx1, gy1, L_act.buffer_address(), s_act, len(grid), 1, 0, 0, 0)
        # s_relay is cumulative: the gathered projection entries first (all arrive before any item can finish),
        # then the 6 B item signals
        relay_args = ([2 + self.n_gather] + wait1 + [L_act.buffer_address(), 1, RT * (D // 32) * tb_act, 1]
                      + act_dest.words() + gather_stages
                      + [s_relay, gd.H_LOCAL * B + (gathered if gather else 0), L_wo.buffer_address(), RT, row_bytes,
                         1] + relay_dest.words())
        nc_args = [n_nc] + nc_stages
        prog.add_role(Role("relay", f"{KERNEL_DIR}/feeder_role.cpp", {}, [Variant([relay_core])],
                           defines=["NC_SEND"] if n_nc else [],
                           per_core={"brisc": lambda chip, c: relay_args, "ncrisc": lambda chip, c: nc_args}))
        self.zcount_out = [local_entries[h] + (TP - 1) * cc.packets_per_hub() for h in range(p.H)]
        if head is None:
            hub.zcount = self.zcount_out
        elif head == "first":
            hub.zcount = [0] * p.H
        else:
            hub.zcount = list(head[2]) if head[2] is not None else [0] * p.H
        cc.ready_count = ccl_entries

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
