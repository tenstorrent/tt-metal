"""The dense-FFN sublayer as one fused program per chip (TP = mesh columns: 4 on the QB2, 2 on one card for tests):

    hub read+norm -> act1 (all streamers) -> w1 (column slice 3072/chip) + clamped squared ReLU -> act2 (all
    streamers) -> w2 (row slice) -> partial (fp32) -> local hub slot + CCL core -> fabric -> peers' hub slots ->
    hub write (sum of the 4 partials, retention, write weights) into the persistent fp32 residual streams.

Weights: nn.Linear layout, W1 [12288, 3072], W2 [3072, 12288], fp32 at deployed values (MXFP8 rounding applied by
the caller); stored bfp8_b per tile, transposed tiles (K along the shared exponent).
"""
from __future__ import annotations

import ttnn

from .ccl import LineAllGather, all_gather, ccl_cores, second_ccl
from .hub import D, Hub, HubPlan, ResidualState
from .program import KERNEL_DIR, FusedProgram, NO_SEM, Role, Variant, cb_addr, tile_bytes
from .streamer import EPI_CLAMPED_SQ_RELU, EPI_ROUND, Dest, Job, Streamers, dram_bank_cores, noc_xy

FF = 12288


def default_cores(mesh, per_bank, hubs):
    """Streamers next to the DRAM banks; from the remaining cores: hub cores (the most compact free rectangle of
    `hubs` cores, widest first: their parts exchange is one multicast), then the CCL core and the relay core (gathers
    the w1 outputs and multicasts them once)."""
    placement = dram_bank_cores(mesh, per_bank)
    taken = {(c.x, c.y) for _, c in placement}
    grid = mesh.compute_with_storage_grid_size()
    shapes = sorted(((w, hubs // w) for w in range(1, hubs + 1) if hubs % w == 0 and w <= grid.x and hubs // w <= grid.y),
                    key=lambda s: (abs(s[0] - s[1]), -s[0]))
    for w, h in shapes:
        for y0 in range(grid.y - h + 1):
            for x0 in range(grid.x - w + 1):
                run = [(x, y) for y in range(y0, y0 + h) for x in range(x0, x0 + w)]
                if all(p not in taken for p in run):
                    hub = [ttnn.CoreCoord(x, y) for x, y in run]
                    taken |= set(run)
                    free = [ttnn.CoreCoord(xx, yy) for yy in range(grid.y) for xx in range(grid.x)
                            if (xx, yy) not in taken]
                    c2 = second_ccl(free[2:])  # NCF_CCL_LINKS=2
                    return placement, hub, [free[0], c2] if c2 else free[0], free[1]
    raise RuntimeError("no room for the hub")


class DenseFFN:
    def __init__(self, mesh, state: ResidualState, w1, w2, *, gamma, read_logits, write_logits, retention_logits,
                 placement, ccl_core, relay_core, parity=0, block_tiles=8, ring_blocks=24, max_inflight=2, noc1_share=0.0,
                 trace=True, weight_tensor=None, head=None, cache_name=None,
                 ring_tensor=None):
        """
        head: None = this program writes its own update at its tail (tail_write). Or (prev_write_logits,
        prev_retention_logits, zcount_prev): the hub writes the previous sublayer's update at its head and this
        program's update is left in z[parity] for the next program's head (zcount_out: its entry count per hub core;
        zcount_prev None = 0, host-written). "first": no write at all (the first program after the embedding).
        """
        self.mesh = mesh
        self.state = state
        p = self.plan = state.plan
        R, RT = p.R, p.RT
        self.prog = prog = FusedProgram(mesh, f"dense_ffn.p{parity}")
        ccl = ccl_core
        self.ccl_core = ccl
        scores = [c for _, c in placement]
        S = len(scores)
        allc = scores + list(p.cores) + ccl_cores(ccl) + [relay_core]
        xs, ys = [c.x for c in allc], [c.y for c in allc]
        box = [ttnn.CoreCoord(x, y) for y in range(min(ys), max(ys) + 1) for x in range(min(xs), max(xs) + 1)]
        bx0, by0 = noc_xy(mesh, ttnn.CoreCoord(min(xs), min(ys)))
        bx1, by1 = noc_xy(mesh, ttnn.CoreCoord(max(xs), max(ys)))
        nbox = len(box)
        TP = int(mesh.shape[1])
        kt1, kt2 = D // 32, (FF // TP) // 32
        tb_act = tile_bytes(ttnn.bfloat16, R)
        tb_out2 = tile_bytes(ttnn.float32, R)
        # landings on the bounding box (multicast rectangles; CB-relative addresses resolve on any core of the box)
        act1 = prog.cb("act1", box, ttnn.bfloat16, RT * kt1, tile=(R, 32))
        act2 = prog.cb("act2", box, ttnn.bfloat16, RT * kt2, tile=(R, 32))
        s_act1 = prog.sem("act1", box)
        s_act2 = prog.sem("act2", box)
        out1 = prog.cb("out1", scores, ttnn.bfloat16, 2 * RT * 2, tile=(R, 32))
        out2 = prog.cb("out2", scores, ttnn.float32, 2 * RT * 2, tile=(R, 32))

        noc1 = [c for i, (_, c) in enumerate(placement) if noc1_share and (i % round(1 / noc1_share) == 0)]
        st = self.streamers = Streamers(prog, "ffn", placement, rows=R, row_tiles=RT, block_tiles=block_tiles,
                                        ring_blocks=ring_blocks, max_inflight=max_inflight, noc1_cores=noc1,
                                        ring_tensor=ring_tensor)
        w1c = [w1[c * (FF // TP):(c + 1) * (FF // TP), :] for c in range(TP)]
        w2c = [w2[:, c * (FF // TP):(c + 1) * (FF // TP)] for c in range(TP)]
        nt1 = (FF // TP) // 32 // S
        nt2 = D // 32 // S
        ct1 = 2 if (nt1 % 2 == 0 and RT <= 2 and block_tiles % 2 == 0) else 1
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
        self.ccl = cc = all_gather(prog, ccl, hub)
        P = p.rtiles_per_hub  # [R,32] tiles of a row tile per hub core
        ct2 = 1

        # w1 outputs gather on the relay core (unicast), which multicasts the whole act2 once: one multicast per
        # producer serialises (measured ~1.5 us each; 64 of them ~95 us)
        s_relay = prog.sem("relay", box)
        rx, ry = noc_xy(mesh, relay_core)

        def d1(chip, ci, core):
            return [Dest(0, rx, ry, rx, ry, cb_addr(act2, ci * nt1 * tb_act), s_relay, 1, 0, 0, nt1, kt2 * tb_act)]

        hx = [noc_xy(mesh, c) for c in p.cores]
        local_entries = [0] * p.H
        ccl_entries = 0

        def split(ci):
            lo0, hi0 = ci * nt2, (ci + 1) * nt2
            for h in range(p.H):
                lo, hi = max(lo0, h * P), min(hi0, (h + 1) * P)
                if lo < hi:
                    yield h, lo, hi, lo0

        for ci in range(S):
            for h, lo, hi, lo0 in split(ci):
                local_entries[h] += 1
                ccl_entries += 1

        def d2(chip, ci, core):
            out = []
            rank = chip[1]
            for h, lo, hi, lo0 in split(ci):
                m = lo - h * P
                out.append(Dest(0, *hx[h], *hx[h], hub.z_slot_addr(rank) + m * tb_out2, hub.zsem, 1, 0,
                                lo - lo0, hi - lo, p.F * 4096))
                out.append(Dest(0, *cc.xy(h), *cc.xy(h), cc.buf_addr(h) + m * tb_out2, cc.sem_of(h), 1, 0, lo - lo0, hi - lo,
                                p.F * 4096))
            return out

        st.add_job(Job("w1", w1c, act1, s_act1, 1, out1, epi=EPI_CLAMPED_SQ_RELU | EPI_ROUND, ct=ct1, dests=d1))
        st.add_job(Job("w2", w2c, act2, s_act2, 1, out2, ct=ct2, dests=d2))
        # the hub's activation goes through the relay too (one multicast instead of H)
        s_relay_act = prog.sem("relay_act", [relay_core])
        wait1 = hub.act_via_relay(relay_core, lambda off: cb_addr(act1, off), s_relay_act)
        act1_dest = Dest(1, bx0, by0, bx1, by1, cb_addr(act1), s_act1, nbox, 1, 0, 0, 0)
        relay_dest = Dest(1, bx0, by0, bx1, by1, cb_addr(act2), s_act2, nbox, 1, 0, 0, kt2 * tb_act)
        relay_args = ([2] + wait1 + [cb_addr(act1), 1, RT * kt1 * tb_act, 1] + act1_dest.words()
                      + [s_relay, S, cb_addr(act2), RT, kt2 * tb_act, 1] + relay_dest.words())
        prog.add_role(Role("relay", f"{KERNEL_DIR}/feeder_role.cpp", {}, [Variant([relay_core])],
                           per_core={"brisc": lambda chip, c: relay_args, "ncrisc": lambda chip, c: [0]}))
        self.zcount_out = [local_entries[h] + (TP - 1) * cc.packets_per_hub() for h in range(p.H)]
        if head is None:
            hub.zcount = self.zcount_out
        elif head == "first":
            hub.zcount = [0] * p.H
        else:
            hub.zcount = list(head[2]) if head[2] is not None else [0] * p.H
        cc.set_ready(local_entries)
        if weight_tensor is not None:  # (tensor, core_offset) of another parity's program over the same weights
            st.weight_tensor, st.core_offset = weight_tensor
            prog.io_tensors.append(st.weight_tensor)
        else:
            from ..common import heartbeat

            with heartbeat("dense_ffn weights", every=20):
                st.build_weights(cache_name)
        self.weights = (st.weight_tensor, st.core_offset)
        st.role()
        hub.role()
        cc.role()
        if trace:
            prog.enable_trace()
        self.floor_bytes = st.weight_bytes_per_chip()

    def run(self):
        return self.prog.run()
