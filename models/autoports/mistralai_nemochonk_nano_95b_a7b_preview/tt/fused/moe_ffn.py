"""The latent shortcut MoE FFN sublayer as one fused program per chip (TP = mesh columns).

    hub: pre-read u = norm_sc(read_sc(X)) -> relay -> act_u (streamers)
         head write of the mixer's partials (z[1-parity]) -> read g = norm_ffn(read(X')) -> relay -> act_g
    streamers, in table order:
      J_gate  act_u @ gate[chip experts]^T   fp32 -> the MoE router cores' logits landing (moe.sem_logits)
      J_down  act_u @ down[chip latent]^T    bf16 rounded 1+6 -> the MoE red core's x landing (moe.sem_x)
      w1s     act_g @ W1s[chip hidden]^T     clamped squared ReLU, rounded -> relay (act2 [0, KS))
      w2up    act2 @ [W2s slice | 0 | W_up latent slice]^T  fp32 partial -> hub z[parity] slots + CCL
    MoE roles (tt/moe/role.py): router, experts, combine, red -> rn slice multicast to the streamers (act2 [KS + P, K2))
    relay: one multicast per landing (u, g; act2's w1s part per row tile) to the streamers' bounding box.

The FFN partial is not written here: the next program's hub writes it at its head (head_write; all decode programs
defer their write that way, so the block-start X the shortcut reads is the one the mixer saw).

act2 holds K2 = KS + P + S tiles per row tile: the shared hidden slice (KS), P zero tiles (the w1s job's zero weight
rows; they keep K2 a multiple of the streamer's K block) and the chip's rn slice (S).
"""
from __future__ import annotations

import os

import torch

import ttnn

from ..moe import role as MR
from .ccl import LineAllGather, all_gather
from .hub import D, Hub, ResidualState
from .program import KERNEL_DIR, FusedProgram, Role, Variant, tile_bytes
from .streamer import EPI_CLAMPED_SQ_RELU, EPI_ROUND, Dest, Job, Streamers, dram_bank_cores, noc_xy

E, LATENT, SHARED = 512, 768, 4096


def rect_of(free, n, grid, prefer_w=None):
    """The first free w x h rectangle of n cores (squarest first), else None."""
    shapes = sorted(((w, n // w) for w in range(1, n + 1) if n % w == 0 and w <= grid.x and n // w <= grid.y),
                    key=lambda s: (abs(s[0] - s[1]), -s[0]))
    for w, h in shapes:
        for y0 in range(grid.y - h + 1):
            for x0 in range(grid.x - w + 1):
                run = [(x, y) for y in range(y0, y0 + h) for x in range(x0, x0 + w)]
                if all(p in free for p in run):
                    return run
    return None


EXPERTS_PER_BANK = int(os.environ.get("NEMO_MOE_EPB", "2"))  # B <= 8
# B > 8: default 2. 4 workers per bank (moe_epb16, a654a42) halve the expert TRISC's unpack time (3.35 us per (expert, row tile)
# on 2 workers vs 3.26 us of DRAM per expert; moe_b16tr2, tt/moe/README.md), but hung the device twice in serving
# (rc_served 08:38Z, rc_served2 09:54Z: both triages show a NoC write never completing on chip 1's core (8,0): the MoE CCL core
# (fabric writes, link 0) of the EPB16=4 layout and a GDP core in every layout; no other triage shows it); NEMO_MOE_EPB16=4 opts in until that is found and fixed
EXPERTS_PER_BANK_B16 = int(os.environ.get("NEMO_MOE_EPB16", "2"))


def epb_for(B):
    """Expert workers per DRAM bank of a B-row decode layout (NEMO_MOE_EPB for B <= 8, NEMO_MOE_EPB16 above)."""
    return EXPERTS_PER_BANK if B is None or B <= 8 else EXPERTS_PER_BANK_B16


def moe_bank_cores(mesh, per_bank=3, epb=None, avoid=(), B=None):
    """(experts, streamers) of the MoE FFN program, both [(bank, core)], banks interleaved: `epb` expert workers per
    DRAM bank (2 or 4) on the bank's first cores, then `per_bank` streamers per bank on the next cores of its row, or
    (rows holding two banks, or a row core in `avoid`) on the free cores nearest the bank's optimal core outside
    `avoid` {(x, y)} (the hub: EPB=4 at B=16 leaves no hub rectangle clear of row-placed streamers). epb None:
    epb_for(B)."""
    epb = epb_for(B) if epb is None else epb
    experts = dram_bank_cores(mesh, epb)
    avoid = set(avoid)
    try:
        st = dram_bank_cores(mesh, per_bank, skip=epb)
        if not any((c.x, c.y) in avoid for _, c in st):
            return experts, st
    except RuntimeError:
        pass
    grid = mesh.compute_with_storage_grid_size()
    opt = mesh.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    taken = {(c.x, c.y) for _, c in experts} | avoid
    per = [[] for _ in opt]
    for i in range(per_bank):  # round-robin over banks so no bank's row is emptied by another bank first
        for b, o in enumerate(opt):
            cand = [(x, y) for y in range(grid.y) for x in range(grid.x) if (x, y) not in taken]
            if not cand:
                raise RuntimeError(f"no free core for MoE streamer {i} of bank {b}")
            x, y = min(cand, key=lambda p: (abs(p[1] - o.y) * 2 + abs(p[0] - o.x), p[1], p[0]))
            taken.add((x, y))
            per[b].append(ttnn.CoreCoord(x, y))
    return experts, [(b, per[b][i]) for i in range(per_bank) for b in range(len(opt))]


def moe_fixed_cores(mesh, per_bank=3, epb=None, B=None):
    """{(x, y)} of the MoE FFN program that do not depend on the hub, which every hub rectangle must avoid. B <= 8:
    every expert and streamer core (moe_bank_cores). B > 8: the expert workers, plus the streamers when they fit on
    their banks' rows (EPB=2); otherwise (EPB=4) moe_layout places the streamers around the hub and the routers."""
    epb = epb_for(B) if epb is None else epb
    if B is None or B <= 8:
        return {(c.x, c.y) for _, c in sum(moe_bank_cores(mesh, per_bank, epb), [])}
    fixed = {(c.x, c.y) for _, c in dram_bank_cores(mesh, epb)}
    try:
        fixed |= {(c.x, c.y) for _, c in dram_bank_cores(mesh, per_bank, skip=epb)}
    except RuntimeError:
        pass
    return fixed


def moe_layout(mesh, B, hub_cores, per_bank=3, nc=None, epb=None):
    """Cores of the MoE FFN program around fixed hub cores: experts (epb per bank, default epb_for(B), next to
    the banks), streamers (per_bank per bank, moe_bank_cores), router rectangle (B cores), red, CCL, relay, combine
    (nc, fewer if the grid is short; default 24, at B = 1 NEMO_MOE_NC1: fewer combine cores = fewer y-slice writes and
    semaphore increments per expert worker, more partial tiles summed per combine core)."""
    if nc is None:
        nc = int(os.environ.get("NEMO_MOE_NC1", "24")) if B == 1 else 24
    grid = mesh.compute_with_storage_grid_size()
    hub = {(c.x, c.y) for c in hub_cores}
    allc = {(x, y) for y in range(grid.y) for x in range(grid.x)}
    nr = B * MR.router_split(B, int(mesh.shape[1]))  # router cores: NSUB sub-routers per token
    epb = epb_for(B) if epb is None else epb
    run = None
    if B > 8 and len(moe_fixed_cores(mesh, per_bank, epb, B)) == len(dram_bank_cores(mesh, epb)):
        # streamers around the hub (EPB=4 at B=16): the router rectangle first, so J_gate keeps one multicast
        run = rect_of(allc - moe_fixed_cores(mesh, per_bank, epb, B) - hub, nr, grid)
        experts, streamers = moe_bank_cores(mesh, per_bank, epb, avoid=hub | set(run or ()))
    else:
        experts, streamers = moe_bank_cores(mesh, per_bank, epb)
    taken = {(c.x, c.y) for _, c in experts + streamers} | hub
    free = allc - taken
    if run is None:
        run = rect_of(free, nr, grid)
    if run is None:  # several rectangles (J_gate multicasts one per rectangle: rect_dests)
        cols = sorted(free, key=lambda p: (p[0], p[1]))
        run = cols[:nr]
    free -= set(run)
    # NEMO_MOE_AVOID="x,y[;x,y]" (opt-in, experiment moe_avoid1): cores the red / CCL / relay / combine roles leave
    # idle. Both served hangs and hang_e5 (EPB16=4) stuck a NoC write on chip 1 core (8,0), the EPB16=4 CCL core;
    # NEMO_MOE_AVOID=8,0 moves the CCL role to (9,0) and the relay to (10,0)
    avoid = {tuple(int(v) for v in c.split(",")) for c in os.environ.get("NEMO_MOE_AVOID", "").split(";") if c.strip()}
    order = sorted(free - avoid, key=lambda p: (p[1], p[0]))
    red, ccl, relay = order[:3]
    rest = order[3:]
    while nc > len(rest) or 24 % nc:
        nc -= 1
    cc = lambda p: ttnn.CoreCoord(*p)  # noqa: E731
    return dict(experts=experts, streamers=streamers, routers=[cc(p) for p in run], red=cc(red), ccl=cc(ccl),
                relay=cc(relay), combine=[cc(p) for p in rest[:nc]])


class MoEWeights:
    """Torch weights of one MoE block's FFN (deployed values) and its connection parameters."""

    def __init__(self, block):
        from .. import ckpt

        p = ckpt.sub(block, "ffn")
        self.block = block
        self.gate = ckpt.linear(p + "gate").float()  # [512, 3072]
        self.down = ckpt.linear(p + "routed_expert_down_proj").float()  # [768, 3072]
        self.up = ckpt.linear(p + "routed_expert_up_proj").float()  # [3072, 768]
        self.w1s = ckpt.linear(p + "shared_experts.w1").float()  # [4096, 3072]
        self.w2s = ckpt.linear(p + "shared_experts.w2").float()  # [3072, 4096]
        self.gamma = ckpt.vec(p + "ffn_norm.weight")
        self.read = ckpt.vec(p + "ffn_connection.reader.read_logit")
        self.write = ckpt.vec(p + "ffn_connection.writer.write_logit")
        self.ret = ckpt.vec(p + "ffn_connection.writer.discount.retention_logit")
        self.gamma_sc = ckpt.vec(p + "shortcut_moe_pre_norm.weight")
        self.read_sc = ckpt.vec(p + "shortcut_moe_reader.read_logit")


class MoEFFN:
    def __init__(self, mesh, state: ResidualState, landings, res: MR.MoEResident, mw: MR.MoEDecodeWeights,
                 w: MoEWeights, layout, *, prev_write_logits, prev_retention_logits, parity=0, zcount_prev=None,
                 block_tiles=8, ring_blocks=24, max_inflight=2, pos_addr=0, moe_link=None, trace=True,
                 weight_tensor=None, cache_name=None):
        """layout: moe_layout(); prev_*: the write of the previous sublayer (the mixer), applied at the head;
        zcount_prev: per hub core, the partial-entry count of that sublayer's program (None: 0, host-written)."""
        self.mesh, self.state = mesh, state
        p = self.plan = state.plan
        R, RT, H = p.R, p.RT, p.H
        TP = int(mesh.shape[1])
        EPC, S = E // TP, (LATENT // 32) // TP
        KS = SHARED // TP // 32
        P = (-(KS + S)) % block_tiles
        K2 = KS + P + S
        self.K2, self.KS, self.P, self.S = K2, KS, P, S
        self.prog = prog = FusedProgram(mesh, f"moe_ffn.p{parity}")
        st_place = layout["streamers"]
        scores = [c for _, c in st_place]
        SC = len(scores)
        relay, ccl = layout["relay"], layout["ccl"]
        tb = tile_bytes(ttnn.bfloat16, R)
        tb32 = tile_bytes(ttnn.float32, R)

        # ---- landings (program landings, resident.Landings.cb: fixed addresses, writable from any role) read as CBs
        cb_u, a_u, _ = landings.cb(prog, "act", D // 32, scores, cb_name="ffn.u")
        cb_g, a_g, _ = landings.cb(prog, "act_b", D // 32, scores, cb_name="ffn.g")
        cb_2, a_2, _ = landings.cb(prog, f"moe_act2_{TP}", K2, scores, cb_name="ffn.a2")
        box_c = scores + [relay]
        xs, ys = [c.x for c in box_c], [c.y for c in box_c]
        box = [ttnn.CoreCoord(x, y) for y in range(min(ys), max(ys) + 1) for x in range(min(xs), max(xs) + 1)]
        bx0, by0 = noc_xy(mesh, ttnn.CoreCoord(min(xs), min(ys)))
        bx1, by1 = noc_xy(mesh, ttnn.CoreCoord(max(xs), max(ys)))
        # one cumulative semaphore per consumer: streamers see u at 1, g at 2, act2 at 3; the relay counts the hub's
        # u slices (H), g slices (2H), then the w1s producers and the rn slice
        s_act = prog.sem("ffn.act", box)
        s_relay = prog.sem("ffn.relay", [relay])
        # act2: the relay's multicast of the w1s part (one per row tile) and the RED core's rn slice multicast
        # straight to the streamers (no relay hop) both count on their own semaphore: w2up waits for RT + 1
        s_rn = prog.sem("ffn.rn", box)
        red_xy = (layout["red"].x, layout["red"].y)
        red_in_box = red_xy in {(c.x, c.y) for c in box}
        out_g = prog.cb("ffn.out_g", scores, ttnn.float32, 2 * RT, tile=(R, 32))
        out_b = prog.cb("ffn.out_b", scores, ttnn.bfloat16, 2 * RT * 2, tile=(R, 32))
        out_z = prog.cb("ffn.out_z", scores, ttnn.float32, 2 * RT * 2, tile=(R, 32))

        # ---- hub
        hub = self.hub = Hub(prog, state, gamma=w.gamma, read_logits=w.read.tolist(),
                             write_logits=list(prev_write_logits), retention_logits=list(prev_retention_logits),
                             parity=parity, head_write=True, tail_write=False, pre_gamma=w.gamma_sc,
                             pre_read_logits=w.read_sc.tolist())
        hub.act_via_relay(relay, lambda off: a_u + off, s_relay, pre=True)
        hub.act_via_relay(relay, lambda off: a_g + off, s_relay)
        # one link: the MoE red role holds the other (moe_link) for the program
        self.ccl = cc = all_gather(prog, ccl, hub)

        # ---- options: NCF_W2UP_STAGE (default on, =0 restores) w2up accumulates the W2s K part before rn lands
        # (kmajor + stage; logits sha equal at B=1 and B=16; B=1 -0.053 ms/step (moe_final2), B=16 three alternating
        # pairs +0.057 / -0.173 / -0.058 ms (moe_w2up16, moe_w2up16b)); NCF_GATE_KSPLIT=1 (opt-in) J_gate split over K
        # on 2 x ng cores (partial planes summed by the routers, MoEDecode gate_parts=2)
        w2up_stage = os.environ.get("NCF_W2UP_STAGE", "1") == "1"
        GP = 2 if os.environ.get("NCF_GATE_KSPLIT", "0") == "1" else 1
        self.options = dict(w2up_stage=w2up_stage, gate_parts=GP)

        # ---- job splits
        ng, nd, n1 = EPC // 32, S, KS + P
        assert GP * ng + nd <= SC, "gate (parts) and down tiles on distinct streamer cores"
        split_gp = [[1 if p_ * ng <= i < (p_ + 1) * ng else 0 for i in range(SC)] for p_ in range(GP)]
        split_d = [1 if GP * ng <= i < GP * ng + nd else 0 for i in range(SC)]
        split_1 = [n1 // SC + (1 if i < n1 % SC else 0) for i in range(SC)]
        n1_cores = sum(1 for v in split_1 if v)
        nz = D // 32
        assert nz % SC == 0
        nt_z = nz // SC

        # ---- MoE roles (their reduce-scatter on the second fabric link when there is one: the CCL core has link 0)
        if moe_link is None:
            from .mesh import line

            moe_link = 1 if line(mesh).links > 1 else 0
        self.moe = moe = MR.MoEDecode(
            prog, res, mw, router_cores=layout["routers"], expert_cores=layout["experts"],
            combine_cores=layout["combine"], logits_count=lambda chip, core: GP * ng, x_count=lambda chip, core: nd,
            up_act_dest=lambda chip: Dest(1, bx0, by0, bx1, by1, a_2 + (KS + P) * tb, s_rn, len(box),
                                          int(red_in_box), 0, 0, K2 * tb),
            pos_addr=pos_addr, link=moe_link, **({"gate_parts": GP} if GP > 1 else {}))

        # ---- weights per chip
        def chip_rows(t, c, n):
            return t[c * n:(c + 1) * n]

        gate_c = [chip_rows(w.gate, c, EPC) for c in range(TP)]
        down_c = [chip_rows(w.down, c, S * 32) for c in range(TP)]
        w1_c = [torch.cat([chip_rows(w.w1s, c, KS * 32), torch.zeros(P * 32, D)]) for c in range(TP)]
        w2up_c = [torch.cat([w.w2s[:, c * KS * 32:(c + 1) * KS * 32], torch.zeros(D, P * 32),
                             w.up[:, c * S * 32:(c + 1) * S * 32]], dim=1) for c in range(TP)]

        st = self.streamers = Streamers(prog, "ffn", st_place, rows=R, row_tiles=RT, block_tiles=block_tiles,
                                        ring_blocks=ring_blocks, max_inflight=max_inflight)
        routers = layout["routers"]

        def d_gate_p(p_):
            def d_gate(chip, ci, core):
                if not split_gp[p_][ci]:
                    return []
                addr = moe.addr("logits") + res.logits_off(st.n0(jgs[p_], ci), 0) + (p_ * moe.logits_plane if GP > 1
                                                                                      else 0)
                out = []
                for d in MR.rect_dests(mesh, routers, addr, moe.sem_logits):
                    d.first, d.count, d.row_stride = 0, 1, res.LT * tb32
                    out.append(d)
                return out
            return d_gate

        rx, ry = noc_xy(mesh, res.red)

        def d_down(chip, ci, core):
            if not split_d[ci]:
                return []
            n = st.n0(jd, ci)
            return [Dest(0, rx, ry, rx, ry, moe.addr("x") + res.x_off(chip[1], n, 0), moe.sem_x, 1, 0, 0, 1,
                         24 * tb)]

        lx, ly = noc_xy(mesh, relay)

        def d_w1(chip, ci, core):
            if not split_1[ci]:
                return []
            return [Dest(0, lx, ly, lx, ly, a_2 + st.n0(j1, ci) * tb, s_relay, 1, 0, 0, split_1[ci], K2 * tb)]

        hx = [noc_xy(mesh, c) for c in p.cores]
        PH = p.rtiles_per_hub
        local_entries = [0] * H
        ccl_entries = 0

        def zsplit(ci):
            lo0, hi0 = ci * nt_z, (ci + 1) * nt_z
            for h in range(H):
                lo, hi = max(lo0, h * PH), min(hi0, (h + 1) * PH)
                if lo < hi:
                    yield h, lo, hi, lo0

        for ci in range(SC):
            for h, *_ in zsplit(ci):
                local_entries[h] += 1
                ccl_entries += 1

        def d_z(chip, ci, core):
            out = []
            rank = chip[1]
            for h, lo, hi, lo0 in zsplit(ci):
                m = lo - h * PH
                out.append(Dest(0, *hx[h], *hx[h], hub.z_slot_addr(rank) + m * tb32, hub.zsem, 1, 0, lo - lo0, hi - lo,
                                p.F * 4096))
                out.append(Dest(0, *cc.xy(h), *cc.xy(h), cc.buf_addr(h) + m * tb32, cc.sem_of(h), 1, 0, lo - lo0, hi - lo,
                                p.F * 4096))
            return out

        from .program import NO_SEM

        KD = D // 32
        if GP == 1:
            jgs = [st.add_job(Job("gate", gate_c, cb_u, s_act, 1, out_g, ct=1, dests=d_gate_p(0), split=split_gp[0],
                                  pop_act=False))]
        else:  # part p: K tiles [p KD / GP, (p + 1) KD / GP) of u on its own ng cores
            kp = KD // GP
            jgs = [st.add_job(Job(f"gate{p_}", [g[:, p_ * kp * 32:(p_ + 1) * kp * 32] for g in gate_c], cb_u,
                                  s_act if p_ == 0 else NO_SEM, 1 if p_ == 0 else 0, out_g, ct=1, dests=d_gate_p(p_),
                                  split=split_gp[p_], pop_act=False, k_range=(p_ * kp, KD))) for p_ in range(GP)]
        jd = st.add_job(Job("down", down_c, cb_u, NO_SEM, 0, out_b, epi=EPI_ROUND, ct=1, dests=d_down,
                            split=split_d))
        j1 = st.add_job(Job("w1s", w1_c, cb_g, s_act, 2, out_b, epi=EPI_CLAMPED_SQ_RELU | EPI_ROUND, ct=1,
                            dests=d_w1, split=split_1))
        st.add_job(Job("w2up", w2up_c, cb_2, s_rn, RT + 1, out_z, ct=1, dests=d_z,
                       **(dict(kmajor=True, stage=(KS, RT)) if w2up_stage else {})))

        # ---- relay: u, g, act2 (one multicast each)
        def mc(addr):
            return Dest(1, bx0, by0, bx1, by1, addr, s_act, len(box), 1, 0, 0, 0)

        relay_args = [2 + RT] + [s_relay, H, a_u, 1, RT * (D // 32) * tb, 1] + mc(a_u).words() \
            + [s_relay, 2 * H, a_g, 1, RT * (D // 32) * tb, 1] + mc(a_g).words()
        for rt in range(RT):  # the w1s part [0, KS + P) of row tile rt (the rn part comes from RED)
            a = a_2 + rt * K2 * tb
            relay_args += [s_relay, 2 * H + n1_cores, a, 1, (KS + P) * tb, 1] \
                + Dest(1, bx0, by0, bx1, by1, a, s_rn, len(box), 1, 0, 0, 0).words()
        prog.add_role(Role("relay", f"{KERNEL_DIR}/feeder_role.cpp", {}, [Variant([relay])],
                           per_core={"brisc": lambda chip, c: relay_args, "ncrisc": lambda chip, c: [0]}))

        hub.zcount = list(zcount_prev) if zcount_prev is not None else [0] * H
        cc.set_ready(local_entries)
        self.zcount_out = [local_entries[h] + (TP - 1) * cc.packets_per_hub() for h in range(H)]
        if weight_tensor is not None:
            st.weight_tensor, st.core_offset = weight_tensor
            prog.io_tensors.append(st.weight_tensor)
        else:
            from ..common import heartbeat

            with heartbeat("moe_ffn weights", every=20):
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
