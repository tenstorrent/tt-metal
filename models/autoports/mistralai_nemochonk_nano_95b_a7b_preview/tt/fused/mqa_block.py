"""The sparse-MQA mixer sublayer for decode, INTERIM form (until the MQA stage is a role of one fused program):

    P1 mqa_pre (fused): hub [head write] + read h -> relay -> streamers: q (this chip's 4 heads), K|V, indexer k raw
       (fp32), indexer head weights -> DRAM tiles; the relay's NCRISC writes the h rows to DRAM.
    ttnn ops: q-LayerNorm of h (affine folded into i_wq, prefill weights) -> qI; k-LayerNorm -> kI; all inputs to the
       stage's ROW_MAJOR io tensors.
    P2 the MQA stage program (tt/mqa/decode.py MQADecode; KV / indexer-key append, selection, attention).
    P3 mqa_wo (fused): relay reads the attention rows (DRAM), rounds them to 1+6 bits, lays them out as [R,32] tiles,
       multicasts -> wo streamers (row slice) -> partial -> hub z[parity] + CCL. No hub role: the next program's hub
       writes the update at its head.

Why separate programs: the MQA stage is its own fused program today; its role form (inputs from a landing, output to
the relay) is the MQA stage's next step (tt/mqa/README.md); P1 and P3 then merge into one program with it.
"""
from __future__ import annotations

import torch

import ttnn

from .ccl import LineAllGather, all_gather, ccl_cores
from .hub import D, Hub, ResidualState
from .program import KERNEL_DIR, NO_SEM, FusedProgram, Role, Variant, tile_bytes
from .streamer import Dest, Job, Streamers, dram_tiles_dest, noc_xy

A_D, I_H, I_D = 256, 4, 128
W_SCALE = I_D ** -0.5 * I_H ** -0.5
I_EPS = 1e-6


def qi_weight(w):
    """The indexer-query weight the MQA role's streamers hold: Wqi = i_wq * i_qn_w (LayerNorm gain folded in; fp32
    [512, 3072]) and its deployed values (bfp8_b, tile rows of N with 16-element exponent groups along K, exactly as
    in the stream). The role's LayerNorm constant c1[n] = deployed[n, :].sum()."""
    wf = (w["i_wq"].float() * w["i_qn_w"].float()[None, :]).contiguous()
    dep = ttnn.to_torch(ttnn.from_torch(wf, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)).float()
    return wf, dep


def mqa_const(mesh):
    """The MQA stage's constant tiles (part of its io dict)."""
    from ..mqa.decode import const_tiles

    return ttnn.from_torch(const_tiles(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


class _HubAddrs:
    """What the CCL / partial dests need of a hub (z slots, z semaphore), without a hub role in the program."""

    def __init__(self, state, parity):
        self.state, self.plan, self.parity = state, state.plan, parity

    z_slot_addr = Hub.z_slot_addr
    zsem = Hub.zsem


def _box(mesh, cores):
    xs, ys = [c.x for c in cores], [c.y for c in cores]
    box = [ttnn.CoreCoord(x, y) for y in range(min(ys), max(ys) + 1) for x in range(min(xs), max(xs) + 1)]
    a = noc_xy(mesh, ttnn.CoreCoord(min(xs), min(ys)))
    b = noc_xy(mesh, ttnn.CoreCoord(max(xs), max(ys)))
    return box, a, b


def _tiles(mesh, n, dtype, sharded):
    """DRAM [32, n] TILE tensor per chip (sharded: [32, n * TP] split by chip)."""
    TP = int(mesh.shape[1])
    if sharded:
        return ttnn.from_torch(torch.zeros(32, n * TP), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=1))
    return ttnn.from_torch(torch.zeros(32, n), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


def _rows_role(prog, core, cb_stage, R, RT, ncrisc_args, brisc_args, name):
    return prog.add_role(Role(name, f"{KERNEL_DIR}/rows_role.cpp", dict(rows_cb_stage=cb_stage, rows_R=R, rows_RT=RT),
                              [Variant([core])], per_core={"ncrisc": lambda chip, c: ncrisc_args,
                                                           "brisc": lambda chip, c: brisc_args}))


class MqaMixer:
    def __init__(self, mesh, state: ResidualState, landings, cache, w, pw, io, *, max_ctx, gamma, read_logits,
                 placement, ccl_core, relay_core, parity=0, head="first", block_tiles=8, ring_blocks=16,
                 weight_tensors=None, cache_name=None, trace=True, ring_tensors=(None, None)):
        """w: tt/mqa/golden.py load_weights(block) (host fp32, deployed); pw: the block's prefill weights
        (tt/mqa/prefill.py: i_wq folded, i_wq_b, i_kn_w / i_kn_b); io: the MQA stage's persistent io tensors (shared
        by the MQA blocks: q, qi, wi, kvnew, kinew, pos, pt, out); head: as in GdpMixer."""
        from ..mqa.decode import MQADecode

        self.mesh, self.state = mesh, state
        p = self.plan = state.plan
        B, R, RT, H = p.B, p.R, p.RT, p.H
        TP = int(mesh.shape[1])
        self.io, self.pw = io, pw
        scores = [c for _, c in placement]
        S = len(scores)
        tb = tile_bytes(ttnn.bfloat16, R)
        tb32 = tile_bytes(ttnn.float32, R)

        # ---------------- P1: hub + projections
        self.p1 = p1 = FusedProgram(mesh, f"mqa_pre.p{parity}")
        if head == "first":
            hub = Hub(p1, state, gamma=gamma, read_logits=read_logits, parity=parity, head_write=False,
                      tail_write=False)
            hub.zcount = [0] * H
        else:
            hub = Hub(p1, state, gamma=gamma, read_logits=read_logits, write_logits=list(head[0]),
                      retention_logits=list(head[1]), parity=parity, head_write=True, tail_write=False)
            hub.zcount = list(head[2]) if head[2] is not None else [0] * H
        self.hub = hub
        cb_h, a_h, _ = landings.cb(p1, "act", D // 32, scores, cb_name="mqa.h")
        box, (bx0, by0), (bx1, by1) = _box(mesh, scores + [relay_core])
        s_act = p1.sem("mqa.act", box)
        s_relay = p1.sem("mqa.relay", [relay_core])
        hub.act_via_relay(relay_core, lambda off: a_h + off, s_relay)
        self.h_rm = ttnn.from_torch(torch.zeros(B, D), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        self.q_t = _tiles(mesh, 1024, ttnn.bfloat16, True)
        self.kv_t = _tiles(mesh, 2 * A_D, ttnn.bfloat16, False)
        self.ki_t = _tiles(mesh, I_D, ttnn.float32, False)
        self.wi_t = _tiles(mesh, 32, ttnn.bfloat16, False)
        p1.io_tensors += [self.h_rm, self.q_t, self.kv_t, self.ki_t, self.wi_t]
        wq_c = [w["wq"][c * 1024:(c + 1) * 1024] for c in range(TP)]
        wkv = torch.cat([w["wk"], w["wv"]])
        wwp = torch.zeros(32, D)
        wwp[:I_H] = w["i_ww"] * W_SCALE
        # tiles round-robin over the cores, each job continuing where the previous ended
        jobs = [("q", wq_c, 32, self.q_t), ("kv", wkv, 16, self.kv_t), ("ki", w["i_wk"], 4, self.ki_t),
                ("wi", wwp, 1, self.wi_t)]
        st = self.st1 = Streamers(p1, "mqa", placement, rows=R, row_tiles=RT, block_tiles=block_tiles,
                                  ring_blocks=ring_blocks, ring_tensor=ring_tensors[0])
        outs = {ttnn.bfloat16: p1.cb("mqa.o16", scores, ttnn.bfloat16, 2 * RT, tile=(R, 32)),
                ttnn.float32: p1.cb("mqa.o32", scores, ttnn.float32, 2 * RT, tile=(R, 32))}
        nxt = 0
        for k, (name, wt, nt, tens) in enumerate(jobs):
            split = [0] * S
            for t in range(nt):
                split[(nxt + t) % S] += 1
            nxt += nt
            n0 = [sum(split[:i]) for i in range(S)]

            def dests(chip, ci, core, split=split, n0=n0, tens=tens):
                return [dram_tiles_dest(tens, n0[ci], 0, split[ci], mesh)] if split[ci] else []

            st.add_job(Job(name, wt, cb_h, s_act if k == 0 else NO_SEM, 1 if k == 0 else 0, outs[tens.dtype],
                           dests=dests, split=split, pop_act=(k == len(jobs) - 1)))
        mc = Dest(1, bx0, by0, bx1, by1, a_h, s_act, len(box), 1, 0, 0, 0)
        cb_stage = p1.cb("mqa.stage", [relay_core], ttnn.uint32, 1, page=D * 2)
        _rows_role(p1, relay_core, cb_stage, R, RT,
                   [0, s_relay, H, a_h, D, B, self.h_rm.buffer_address(), 0, NO_SEM],
                   [1, s_relay, H, a_h, 1, RT * (D // 32) * tb, 1] + mc.words(), "mqa.relay")
        if weight_tensors is not None:
            st.weight_tensor, st.core_offset = weight_tensors[0]
            p1.io_tensors.append(st.weight_tensor)
        else:
            st.build_weights(cache_name and cache_name + "_pre")
        st.role()
        hub.role()
        if trace:
            p1.enable_trace()

        # ---------------- P2: the MQA stage
        self.stage = MQADecode(mesh, cache, B, max_ctx, ncores=32, io=io, trace=trace)  # G=32 at B=1 (MQA agent: faster than 64)

        # ---------------- P3: wo
        self.p3 = p3 = FusedProgram(mesh, f"mqa_wo.p{parity}")
        hub3 = _HubAddrs(state, parity)  # addresses only: P3 has no hub role (a Hub would add CBs on idle cores)
        cb_o, a_o, L_o = landings.cb(p3, "mqa_o", 1024 // 32, scores, cb_name="mqa.o")
        box3, (cx0, cy0), (cx1, cy1) = _box(mesh, scores + [relay_core])
        s_act3 = p3.sem("mqa.act3", box3)
        s_done = p3.sem("mqa.done", [relay_core])
        out_z = p3.cb("mqa.z", scores, ttnn.float32, 2 * RT * 2, tile=(R, 32))
        cc = self.ccl = all_gather(p3, ccl_core, hub3)
        st3 = self.st3 = Streamers(p3, "mqa_wo", placement, rows=R, row_tiles=RT, block_tiles=block_tiles,
                                   ring_blocks=ring_blocks, ring_tensor=ring_tensors[1])
        wo_c = [w["wo"][:, c * 1024:(c + 1) * 1024].contiguous() for c in range(TP)]
        nz = D // 32
        base, extra = divmod(nz, S)
        split_z = [base + (1 if i < extra else 0) for i in range(S)]
        n0z = [sum(split_z[:i]) for i in range(S)]
        PH = p.rtiles_per_hub
        hx = [noc_xy(mesh, c) for c in p.cores]

        def zsplit(ci):
            lo0, hi0 = n0z[ci], n0z[ci] + split_z[ci]
            for h in range(H):
                lo, hi = max(lo0, h * PH), min(hi0, (h + 1) * PH)
                if lo < hi:
                    yield h, lo, hi, lo0

        local_entries = [0] * H
        ccl_entries = 0
        for ci in range(S):
            for h, *_ in zsplit(ci):
                local_entries[h] += 1
                ccl_entries += 1

        def d_z(chip, ci, core):
            out = []
            for h, lo, hi, lo0 in zsplit(ci):
                m = lo - h * PH
                out.append(Dest(0, *hx[h], *hx[h], hub3.z_slot_addr(chip[1]) + m * tb32, hub3.zsem, 1, 0, lo - lo0,
                                hi - lo, p.F * 4096))
                out.append(Dest(0, *cc.xy(h), *cc.xy(h), cc.buf_addr(h) + m * tb32, cc.sem_of(h), 1, 0, lo - lo0, hi - lo,
                                p.F * 4096))
            return out

        st3.add_job(Job("wo", wo_c, cb_o, s_act3, 1, out_z, dests=d_z, split=split_z))
        mc3 = Dest(1, cx0, cy0, cx1, cy1, a_o, s_act3, len(box3), 1, 0, 0, 0)
        cb_stage3 = p3.cb("mqa.stage3", [relay_core], ttnn.uint32, 1, page=2048)
        _rows_role(p3, relay_core, cb_stage3, R, RT,
                   [1, NO_SEM, 0, a_o, 1024, B, io["out"].buffer_address(), 1, s_done],
                   [1, s_done, 1, a_o, 1, RT * 32 * tb, 1] + mc3.words(), "mqa.relay3")
        p3.io_tensors += [io["out"]] + ([L_o] if L_o is not None else [])
        if weight_tensors is not None:
            st3.weight_tensor, st3.core_offset = weight_tensors[1]
            p3.io_tensors.append(st3.weight_tensor)
        else:
            st3.build_weights(cache_name and cache_name + "_wo")
        st3.role()
        cc.set_ready(local_entries)
        cc.role()
        if trace:
            p3.enable_trace()
        self.zcount_out = [local_entries[h] + (TP - 1) * cc.packets_per_hub() for h in range(H)]
        self.weights = ((st.weight_tensor, st.core_offset), (st3.weight_tensor, st3.core_offset))
        self.floor_bytes = st.weight_bytes_per_chip() + st3.weight_bytes_per_chip()
        self._ck = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                    fp32_dest_acc_en=True, packer_l1_acc=False)
        self._d1 = self._d3 = None

    # ---------------- ttnn glue: LayerNorms and the stage inputs
    def _glue(self):
        io, pw, B = self.io, self.pw, self.plan.B
        h = ttnn.to_layout(ttnn.reshape(self.h_rm, [1, 1, B, D]), ttnn.TILE_LAYOUT)
        mu = ttnn.mean(h, dim=-1, keepdim=True)
        hc = ttnn.subtract(h, mu)
        var = ttnn.mean(ttnn.multiply(hc, hc), dim=-1, keepdim=True)
        hn = ttnn.multiply(hc, ttnn.rsqrt(ttnn.add(var, I_EPS)))
        qi = ttnn.linear(hn, pw["i_wq"], bias=pw["i_wq_b"], compute_kernel_config=self._ck, dtype=ttnn.bfloat16)
        ki = ttnn.reshape(self.ki_t, [1, 1, 32, I_D])
        ki = ttnn.layer_norm(ki, epsilon=I_EPS, weight=pw["i_kn_w"], bias=pw["i_kn_b"], compute_kernel_config=self._ck)

        def put(t, name, n):
            t = ttnn.reshape(t, [1, 1, t.shape[-2], n]) if len(t.shape) == 2 else t
            r = ttnn.to_layout(ttnn.slice(ttnn.typecast(t, ttnn.bfloat16) if t.dtype != ttnn.bfloat16 else t,
                                          [0, 0, 0, 0], [1, 1, B, n]), ttnn.ROW_MAJOR_LAYOUT)
            ttnn.copy(ttnn.reshape(r, [B, n]), io[name])

        put(self.q_t, "q", 1024)
        put(qi, "qi", 512)
        put(self.wi_t, "wi", 32)
        put(self.kv_t, "kvnew", 2 * A_D)
        put(ki, "kinew", I_D)

    def run(self):
        if self._d1 is None:
            self._d1, self._d3 = self.p1.descriptor(), self.p3.descriptor()
        self.p1.run(descriptor=self._d1)
        self._glue()
        self.stage.run()
        self.p3.run(descriptor=self._d3)


MQA_ROWS = (2, 5, 8)  # core rows the MQA role takes in the decode layout (free of streamers on this grid)


def mqa_role_cores(mesh):
    """The MQA role's 32 worker cores (rows 2, 5, 8; MQA agent's line_rects order) and its CCL core."""
    g = mesh.compute_with_storage_grid_size()
    cores = [(x, y) for y in MQA_ROWS for x in range(g.x)]
    return cores[:32], cores[32]


def mqa_placement(grid, B, taken, rows=()):
    """(rects, ccl): the fused MQA role's cores in a program whose other roles take `taken` {(x, y)}.
    rects: per user a list of <= MAXR rectangles (x0, y0, x1, y1), G cores each (tt/mqa/decode.py MQADecode rects=);
    ccl: the role's CCL core, outside every group.
    rows given (B <= 8, the checked path): the first 32 cores of those whole rows, G = 32 / B (line_rects), CCL = core
    33. Otherwise the free cores: CCL nearest the grid centre (row grid.y // 2 first), then G = 64 / B, else 32 / B,
    cores per user: 1 x G runs carved left to right from each row's free runs, leftovers in row-major order with at
    most MAXR rectangles per group. RuntimeError if neither fits."""
    from ..mqa import decode as MD

    if rows:
        cores = [(x, y) for y in rows for x in range(grid.x)]
        if any(c in taken for c in cores[:33]):
            raise RuntimeError(f"MQA rows {rows} overlap the program's other roles")
        return MD.line_rects(B, cores, 32), cores[32]
    free = [(x, y) for y in range(grid.y) for x in range(grid.x) if (x, y) not in taken]
    if not free:
        raise RuntimeError("no free core for the MQA role")
    ccl = min(free, key=lambda p: (abs(p[1] - grid.y // 2), abs(p[0] - grid.x // 2), p[1], p[0]))
    free.remove(ccl)
    for total in (64, 32):
        G = total // B
        if G < 1 or G * B != total or total > len(free):
            continue
        groups, left = [], []
        for y in range(grid.y):  # maximal runs of consecutive free x in each row
            xs = [x for x, yy in free if yy == y]
            runs, cur = [], []
            for x in xs:
                if cur and x != cur[-1] + 1:
                    runs.append(cur)
                    cur = []
                cur.append(x)
            if cur:
                runs.append(cur)
            for run in runs:
                k = len(run) // G
                groups += [[(run[i * G], y, run[i * G + G - 1], y)] for i in range(k)]
                left += [(x, y) for x in run[k * G:]]
        need = B - len(groups)
        if need > 0:
            more = MD.line_rects(need, left, need * G) if len(left) >= need * G else None
            if more is None or any(len(r) > MD.MAXR for r in more):
                continue
            groups += more
        return groups[:B], ccl
    raise RuntimeError(f"fused MQA does not place at B={B}: {len(free)} free cores")


def mqa_row_runs(rects):
    """The MQA role's cores as maximal same-row runs (x0, y, x1, y): one multicast each (relay idx / qkv)."""
    cores = sorted({(x, y) for rl in rects for x0, y0, x1, y1 in rl for y in range(y0, y1 + 1)
                    for x in range(x0, x1 + 1)}, key=lambda p: (p[1], p[0]))
    out = []
    for x, y in cores:
        if out and out[-1][1] == y and out[-1][2] == x - 1:
            out[-1] = (out[-1][0], y, x, y)
        else:
            out.append((x, y, x, y))
    return out


def _rect_dests(mesh, rects, addr, sem):
    """One multicast Dest per logical rectangle (x0, y0, x1, y1)."""
    out = []
    for x0, y0, x1, y1 in rects:
        a = noc_xy(mesh, ttnn.CoreCoord(x0, y0))
        b = noc_xy(mesh, ttnn.CoreCoord(x1, y1))
        lo, hi = (min(a[0], b[0]), min(a[1], b[1])), (max(a[0], b[0]), max(a[1], b[1]))
        n = (x1 - x0 + 1) * (y1 - y0 + 1)
        out.append(Dest(1 if n > 1 else 0, *lo, *hi, addr, sem, n, 0, 0, 0, 0))
    return out


class MqaMixerFused:
    """The MQA mixer sublayer as ONE program: hub [head write] + read -> relay -> grid (h) -> streamers: job idx
    (qi_raw | ki_raw | wi, fp32) then job qkv (q of this chip's 4 heads | K | V, bf16), each core's tiles unicast into
    the relay's copy of the landing; the relay multicasts mqa_idx, then mqa_qkv, to the MQA role's 3 core rows; the
    MQA role (tt/mqa/decode.py, landing mode) writes the attention rows into the relay's mqa_o landing (B increments);
    the relay multicasts mqa_o -> streamers job wo -> z[parity] + CCL (the next program's head writes it)."""

    def __init__(self, mesh, state: ResidualState, landings, cache, w, io, *, max_ctx, gamma, read_logits, placement,
                 ccl_core, relay_core, parity=0, head="first", block_tiles=8, ring_blocks=16, weight_tensor=None,
                 cache_name=None, ring_tensor=None, trace=True, mqa=None):
        """mqa: (rects, ccl) of the MQA role (mqa_placement; decode_layout's "mqa"); None = rows MQA_ROWS."""
        from ..mqa import decode as MD
        from .resident import grid_cores
        from .streamer import EPI_RNE16

        self.mesh, self.state = mesh, state
        p = self.plan = state.plan
        B, R, RT, H = p.B, p.R, p.RT, p.H
        TP = int(mesh.shape[1])
        scores = [c for _, c in placement]
        S = len(scores)
        tb = tile_bytes(ttnn.bfloat16, R)
        tb32 = tile_bytes(ttnn.float32, R)
        grid = grid_cores(mesh)
        gx0, gy0 = noc_xy(mesh, grid[0])
        gx1, gy1 = noc_xy(mesh, grid[-1])
        self.prog = prog = FusedProgram(mesh, f"mqa_mixer.p{parity}")
        if head == "first":
            hub = Hub(prog, state, gamma=gamma, read_logits=read_logits, parity=parity, head_write=False,
                      tail_write=False)
            hub.zcount = [0] * H
        else:
            hub = Hub(prog, state, gamma=gamma, read_logits=read_logits, write_logits=list(head[0]),
                      retention_logits=list(head[1]), parity=parity, head_write=True, tail_write=False)
            hub.zcount = list(head[2]) if head[2] is not None else [0] * H
        self.hub = hub
        ccl_core = ccl_cores(ccl_core)[0]  # one link: the MQA role's CCL holds link 0 for the whole program
        taken = {(c.x, c.y) for c in scores + list(p.cores) + [relay_core, ccl_core]}
        rects_u, mccl = mqa if mqa is not None else mqa_placement(mesh.compute_with_storage_grid_size(), B, taken,
                                                                     rows=MQA_ROWS)
        row_rects = mqa_row_runs(rects_u)
        mcores = [(x, y) for x0, y, x1, _ in row_rects for x in range(x0, x1 + 1)]
        mq = [ttnn.CoreCoord(x, y) for x, y in mcores]
        assert not taken & (set(mcores) | {tuple(mccl)}), "MQA role cores overlap the streamers / hub / relay / CCL"

        act, a_act, L_act = landings.cb(prog, "act", D // 32, scores)
        o_in, a_o, L_o = landings.cb(prog, "mqa_o", 32, scores, cb_name="o_in")
        a_idx, L_idx = landings.raw(prog, "mqa_idx", 21, ttnn.float32)
        a_qkv, L_qkv = landings.raw(prog, "mqa_qkv", 48)
        s_act = prog.sem("act", grid)  # h on every core (streamers, MQA role)
        s_o = prog.sem("o", grid)  # the attention rows on the streamers
        s_relay_act = prog.sem("relay_act", [relay_core])
        s_relay = prog.sem("relay", [relay_core])  # cumulative: idx entries, then qkv entries
        s_out = prog.sem("mqa_out", [relay_core])  # B increments from the MQA role
        s_lidx = prog.sem("lidx", mq)
        s_lqkv = prog.sem("lqkv", mq)
        rx, ry = noc_xy(mesh, relay_core)

        # ---- streamers: idx job then qkv job (same activation), then wo
        out32 = prog.cb("out32", scores, ttnn.float32, 2 * RT * 2, tile=(R, 32))
        out16 = prog.cb("out16", scores, ttnn.bfloat16, 2 * RT * 2, tile=(R, 32))
        wqi, self.wqi_dep = qi_weight(w)
        wwp = torch.zeros(32, D)
        wwp[:I_H] = w["i_ww"] * W_SCALE
        w_idx = torch.cat([wqi, w["i_wk"].float(), wwp])  # [672, 3072]: 21 tiles
        w_qkv = [torch.cat([w["wq"][c * 1024:(c + 1) * 1024], w["wk"], w["wv"]]).float() for c in range(TP)]  # 48
        st = self.streamers = Streamers(prog, "mqa", placement, rows=R, row_tiles=RT, block_tiles=block_tiles,
                                        ring_blocks=ring_blocks, ring_tensor=ring_tensor)
        entries = []
        nxt = 0
        for k, (name, wt, nt, ldaddr, ntl, ttb, out_cb, epi) in enumerate(
                [("idx", w_idx, 21, a_idx, 21, tb32, out32, 0), ("qkv", w_qkv, 48, a_qkv, 48, tb, out16, EPI_RNE16)]):
            split = [0] * S
            for t in range(nt):
                split[(nxt + t) % S] += 1
            nxt += nt
            n0 = [sum(split[:i]) for i in range(S)]
            entries.append(sum(1 for v in split if v))

            def dests(chip, ci, core, split=split, n0=n0, ldaddr=ldaddr, ntl=ntl, ttb=ttb):
                if not split[ci]:
                    return []
                return [Dest(0, rx, ry, rx, ry, ldaddr + n0[ci] * ttb, s_relay, 1, 0, 0, split[ci], ntl * ttb)]

            st.add_job(Job(name, wt, act, s_act if k == 0 else NO_SEM, 1 if k == 0 else 0, out_cb, epi=epi,
                           dests=dests, split=split, pop_act=(k == 1)))
        n_idx, n_qkv = entries

        # wo: [3072, 1024] per chip -> z[parity] slots + CCL
        # the MQA role's own CCL holds a connection on fabric link 0 for the whole program (opened at its start);
        # two workers on one EDM sender channel deadlocked (card: main CCL on both chips + MQA CCL on one waiting)
        from .mesh import line

        assert line(mesh).links > 1, "fused MQA mixer: needs a second fabric link for the sublayer all-reduce"
        cc = self.ccl = LineAllGather(prog, ccl_core, hub, link=1)
        wo_c = [w["wo"][:, c * 1024:(c + 1) * 1024].contiguous() for c in range(TP)]
        nz = D // 32
        base, extra = divmod(nz, S)
        split_z = [base + (1 if i < extra else 0) for i in range(S)]
        n0z = [sum(split_z[:i]) for i in range(S)]
        PH = p.rtiles_per_hub
        hx = [noc_xy(mesh, c) for c in p.cores]
        cx = noc_xy(mesh, ccl_core)

        def zsplit(ci):
            lo0, hi0 = n0z[ci], n0z[ci] + split_z[ci]
            for h in range(H):
                lo, hi = max(lo0, h * PH), min(hi0, (h + 1) * PH)
                if lo < hi:
                    yield h, lo, hi, lo0

        local_entries = [0] * H
        ccl_entries = 0
        for ci in range(S):
            for h, *_ in zsplit(ci):
                local_entries[h] += 1
                ccl_entries += 1

        def d_z(chip, ci, core):
            out = []
            for h, lo, hi, lo0 in zsplit(ci):
                m = lo - h * PH
                out.append(Dest(0, *hx[h], *hx[h], hub.z_slot_addr(chip[1]) + m * tb32, hub.zsem, 1, 0, lo - lo0,
                                hi - lo, p.F * 4096))
                out.append(Dest(0, *cx, *cx, cc.buf_addr(h) + m * tb32, cc.sem, 1, 0, lo - lo0, hi - lo, p.F * 4096))
            return out

        st.add_job(Job("wo", wo_c, o_in, s_o, 1, out32, dests=d_z, split=split_z))

        # ---- relay: h -> grid; idx -> MQA rows; qkv -> MQA rows; attention rows -> grid
        wait_act = hub.act_via_relay(relay_core, lambda off: a_act + off, s_relay_act)
        g_dest = lambda addr, sem: Dest(1, gx0, gy0, gx1, gy1, addr, sem, len(grid), 1, 0, 0, 0)  # noqa: E731
        d_idx = _rect_dests(mesh, row_rects, a_idx, s_lidx)
        d_qkv = _rect_dests(mesh, row_rects, a_qkv, s_lqkv)
        relay_args = [4]
        relay_args += wait_act + [a_act, 1, RT * (D // 32) * tb, 1] + g_dest(a_act, s_act).words()
        relay_args += [s_relay, n_idx, a_idx, 1, RT * 21 * tb32, len(d_idx)] + [x for d in d_idx for x in d.words()]
        relay_args += ([s_relay, n_idx + n_qkv, a_qkv, 1, RT * 48 * tb, len(d_qkv)]
                       + [x for d in d_qkv for x in d.words()])
        # output increments per user on s_out: 1, or min(G, 8) with NEMO_MQA_EXP=mcomb (one per combiner; the MQA
        # role checks land['out_incs'] against its own G)
        import os

        r0 = [rects_u[0]] if isinstance(rects_u[0][0], int) else rects_u[0]
        G_u = sum((q[2] - q[0] + 1) * (q[3] - q[1] + 1) for q in r0)
        out_incs = min(G_u, 8) if "mcomb" in os.environ.get("NEMO_MQA_EXP", "").split(",") else 1
        relay_args += [s_out, B * out_incs, a_o, 1, RT * 32 * tb, 1] + g_dest(a_o, s_o).words()
        prog.add_role(Role("relay", f"{KERNEL_DIR}/feeder_role.cpp", {}, [Variant([relay_core])],
                           per_core={"brisc": lambda chip, c: relay_args, "ncrisc": lambda chip, c: [0]}))

        # ---- the MQA role
        self.stage = MD.MQADecode(
            mesh, cache, B, max_ctx, rects=rects_u, ccl_core=tuple(mccl), prog=prog,
            land=dict(act=(a_act, s_act, 1), idx=(a_idx, s_lidx, 1), qkv=(a_qkv, s_lqkv, 1),
                      out=(a_o, s_out, (relay_core.x, relay_core.y)), out_incs=out_incs),
            ln=MD.ln_consts(w, wqi=self.wqi_dep), io=io)
        self.extra = list(self.stage.extra) + [t for t in (L_act, L_idx, L_qkv, L_o) if t is not None]

        if weight_tensor is not None:
            st.weight_tensor, st.core_offset = weight_tensor
            prog.io_tensors.append(st.weight_tensor)
        else:
            st.build_weights(cache_name)
        self.weights = (st.weight_tensor, st.core_offset)
        st.role()
        hub.role()
        cc.ready_count = ccl_entries
        cc.role()
        if trace:
            prog.enable_trace()
        self.zcount_out = [local_entries[h] + (TP - 1) * cc.packets_per_hub() for h in range(H)]
        self.floor_bytes = st.weight_bytes_per_chip()
        self._d = None

    def run(self, **kw):
        if self._d is None:
            self._d = self.prog.descriptor()
        return self.prog.run(self.extra, descriptor=self._d)
