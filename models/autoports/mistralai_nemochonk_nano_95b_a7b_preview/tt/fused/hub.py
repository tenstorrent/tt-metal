"""HUB role, host side: the persistent wide-residual state (fp32, in the hub cores' L1) and the per-sublayer hub
role (read + RMSNorm -> activation multicast; write of the all-reduced update).  Layout: kernels/hub.hpp."""
from __future__ import annotations

import math
import os
import struct

import torch
import ttnn

from .program import Role, Variant, KERNEL_DIR, crs, cb_addr
from .streamer import Dest, noc_xy

D = 3072
# reducer exchange of the RMSNorm statistics (kernels/hub.hpp Cfg::reducer), opt-in
REDUCER = os.environ.get("NCF_HUB_REDUCER", "0") == "1"
# gamma read as F pages (identical for every row tile), waited after the statistics (kernels/hub.hpp), opt-in
GAMMA_LATE = os.environ.get("NCF_HUB_GAMMA_LATE", "0") == "1"


def hub_count(B):
    """Hub cores of the decode layouts: 3 for B <= 8, else NCF_HUB_H16 (default 12; 24 = one flat tile per core at
    B=16, for the reducer exchange: the all-to-all one grows as H^2)."""
    return 3 if B <= 8 else int(os.environ.get("NCF_HUB_H16", "12"))
NSTREAM = 3
NCHIP = 4


def f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def rows_for(B):
    """Activation tiling for batch B: (R rows per [R,32] tile, RT row tiles)."""
    if B <= 8:
        R = 1
        while R < B:
            R *= 2
        return R, 1
    return 8, (B + 7) // 8


def to_rtiles(x, R, RT):
    """[B, K] -> flat element order of RT row tiles x (K/32) [R,32] tiles (per tile: face0 R x 16, face1 R x 16)."""
    B, K = x.shape
    xp = torch.zeros(RT * R, K, dtype=x.dtype)
    xp[:B] = x
    out = []
    for rt in range(RT):
        blk = xp[rt * R:(rt + 1) * R]
        out.append(blk.reshape(R, K // 32, 2, 16).permute(1, 2, 0, 3).reshape(-1))
    return torch.cat(out)


def from_rtiles(flat, R, RT, K, B):
    per = flat.reshape(RT, K // 32, 2, R, 16)
    return torch.cat([per[rt].permute(2, 0, 1, 3).reshape(R, K) for rt in range(RT)])[:B]


class HubPlan:
    """Hub geometry for batch B: H hub cores owning F flat tiles (1024 elements) of each of RT row tiles."""

    def __init__(self, mesh, B, cores):
        self.mesh = mesh
        self.B = B
        self.R, self.RT = rows_for(B)
        self.flat = 3 * self.R  # flat tiles per row tile (96 [R,32] tiles)
        self.cores = list(cores)
        self.H = len(self.cores)
        if self.flat % self.H:
            raise ValueError(f"{self.H} hub cores do not split {self.flat} flat tiles")
        self.F = self.flat // self.H
        self.row_bytes_bf16 = 96 * self.R * 32 * 2  # one row tile of the bf16 activation
        self.row_bytes_f32 = 96 * self.R * 32 * 4

    def hub_of_rtile(self, n):
        """Hub core index owning [R,32] tile n of a row tile, and the tile's index inside that hub's range."""
        per = self.F * 32 // self.R
        return n // per, n % per

    @property
    def rtiles_per_hub(self):
        return self.F * 32 // self.R


class ResidualState:
    """The 3 residual streams X (fp32) and the partial-update landings Z (one tensor per parity, 4 chip slots each),
    in the hub cores' L1, plus a global semaphore per parity. Consecutive sublayer programs alternate parities, so a
    fast chip's partials for the next sublayer never land in a slot the previous one is still reading. Created once per mesh, before any trace capture."""

    def __init__(self, plan: HubPlan):
        self.plan = plan
        mesh = plan.mesh
        p = plan
        cores = crs(p.cores)

        def l1(rows):
            shard = ttnn.ShardSpec(cores, [rows, 1024], ttnn.ShardOrientation.ROW_MAJOR)
            mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
            return ttnn.allocate_tensor_on_device(
                ttnn.Shape([rows * p.H, 1024]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh, mc)

        self.x = l1(NSTREAM * p.RT * p.F)
        self.z = [l1(NCHIP * p.RT * p.F) for _ in range(2)]  # per parity
        # with fewer than 4 chips (one-card tests) the unused slots must read as zero (the hub sums all 4)
        zeros = ttnn.from_torch(torch.zeros(NCHIP * p.RT * p.F * p.H, 1024), dtype=ttnn.float32,
                                layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        for z in self.z:
            ttnn.copy_host_to_device_tensor(zeros, z)
        # the stats constants (fp32 tiles): J = ones (row sums), P[i, j] = (i % R == j % R) (sums over the R-row
        # groups of the flat layout); resident, so no program fills them (an NCRISC fill took ~7 us per tile)
        i = torch.arange(32)
        consts = {"j": torch.ones(32, 32), "p": ((i[:, None] % p.R) == (i[None, :] % p.R)).float()}
        tmc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                ttnn.ShardSpec(cores, [32, 32], ttnn.ShardOrientation.ROW_MAJOR))
        self.consts = {k: ttnn.from_torch(v.repeat(p.H, 1), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                                          memory_config=tmc, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
                       for k, v in consts.items()}
        grid = mesh.compute_with_storage_grid_size()
        allc = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
        self.zsem_handles = [ttnn.create_global_semaphore(mesh, allc, 0) for _ in range(2)]
        self.zsem = [int(ttnn.get_global_semaphore_address(s)) for s in self.zsem_handles]
        # X and Z reserve their range on every core (lockstep L1): other cores may use it (resident.Shadow)
        from .resident import set_shadow

        fb = p.RT * p.F * 4096
        self.shadow = set_shadow(mesh, p.cores, [(self.x.buffer_address(), NSTREAM * fb, self.x)]
                                 + [(z.buffer_address(), NCHIP * fb, z) for z in self.z], batch=p.B)

    # ------------------------------------------------------------------ host access (tests)
    def x_layout(self, X):
        """X [B, 3, D] fp32 -> per-hub-core shards [H * 3*RT*F, 1024] in [h][s][rt][f] order."""
        p = self.plan
        streams = [to_rtiles(X[:, s, :].float(), p.R, p.RT).reshape(p.RT, p.flat, 1024) for s in range(NSTREAM)]
        shards = []
        for h in range(p.H):
            for s in range(NSTREAM):
                shards.append(streams[s][:, h * p.F:(h + 1) * p.F].reshape(-1, 1024))
        return torch.cat(shards)

    def x_from_layout(self, t):
        p = self.plan
        t = t.reshape(p.H, NSTREAM, p.RT, p.F, 1024)
        out = []
        for s in range(NSTREAM):
            flat = t[:, s].permute(1, 0, 2, 3).reshape(-1)  # [rt][h][f][1024]
            out.append(from_rtiles(flat, p.R, p.RT, D, p.B))
        return torch.stack(out, 1)

    def write_x(self, X):
        """Write X [B, 3, D] (replicated on every chip)."""
        host = ttnn.from_torch(self.x_layout(X), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(self.plan.mesh))
        ttnn.copy_host_to_device_tensor(host, self.x)

    def read_x(self, chip=0):
        t = ttnn.to_torch(ttnn.get_device_tensors(self.x)[chip]).float()
        return self.x_from_layout(t)


def gamma_tensor(mesh, plan: HubPlan, gamma, per_rt=True):
    """Norm weight [D] -> DRAM interleaved fp32 pages (4096 B = one flat tile) in [h][rt][f] order (per_rt=False:
    [h][f], the row tiles' copies being identical)."""
    p = plan
    g = to_rtiles(gamma.float().reshape(1, D).expand(p.R, D).contiguous(), p.R, 1).reshape(p.flat, 1024)
    pages = []
    for h in range(p.H):
        for rt in range(p.RT if per_rt else 1):
            pages.append(g[h * p.F:(h + 1) * p.F])
    t = torch.cat(pages).float()
    return ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


def read_coeffs(read_logits):
    return [torch.sigmoid(torch.tensor(float(r))).item() for r in read_logits]


def write_coeffs(write_logits, retention_logits, max_forget=0.1):
    alpha = [1.0 - max_forget * torch.sigmoid(-torch.tensor(float(r))).item() for r in retention_logits]
    beta = [2.0 * torch.sigmoid(torch.tensor(float(w))).item() for w in write_logits]
    return alpha, beta


class Hub:
    """The HUB role of one sublayer program."""

    def __init__(self, prog, state: ResidualState, *, gamma=None, read_logits=None, write_logits=None,
                 retention_logits=None, parity=0, head_write=False, tail_write=True, eps=1e-5, debug=0, dump=False,
                 pre_gamma=None, pre_read_logits=None):
        """parity: this sublayer's; its partials land in z[parity] (z_slot_addr, zsem). The write consumes
        z[parity] (tail_write: this sublayer's update, at the end of this program) or z[1 - parity] (head_write:
        the previous sublayer's update, deferred to the head of this program and fused with the read; then
        write_logits / retention_logits are the previous sublayer's).
        pre_gamma / pre_read_logits (MoE blocks): a first read + norm of X before the head write (the block-start
        shortcut u); its activation goes to `pre_act_dests` (pre_via_relay), the main read's to `act_dests`."""
        assert not (head_write and tail_write)
        self.prog = prog
        self.state = state
        p = self.plan = state.plan
        mesh = prog.mesh
        self.parity = parity
        self.zin = 1 - parity if head_write else parity
        self.debug = debug
        self.head_write, self.tail_write = head_write, tail_write
        self.do_read = gamma is not None
        self.pre_read = pre_gamma is not None
        assert not self.pre_read or self.do_read
        nr = 2 if self.pre_read else 1
        hc = p.cores
        c = prog.cb
        self.cb_x = c("hub.x", hc, ttnn.float32, 3 * p.RT * p.F, tensor=state.x)
        self.cb_xo = c("hub.xo", hc, ttnn.float32, 3 * p.RT * p.F, tensor=state.x)
        self.cb_z = c("hub.z", hc, ttnn.float32, 4 * p.RT * p.F, tensor=state.z[self.zin])
        self.gamma_late = GAMMA_LATE
        self.ng = p.F if self.gamma_late else p.RT * p.F  # gamma pages per read
        self.cb_gamma = c("hub.gamma", hc, ttnn.float32, nr * self.ng)
        self.cb_a = c("hub.a", hc, ttnn.float32, p.RT * p.F)
        # dump (tests): the statistics CBs sit on L1 tensors that the host reads after the run (self.dumps)
        self.dumps = {}

        def dc(name, pages):
            t = None
            if dump:
                shard = ttnn.ShardSpec(crs(hc), [pages * 32, 32], ttnn.ShardOrientation.ROW_MAJOR)
                mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
                t = ttnn.allocate_tensor_on_device(ttnn.Shape([p.H * pages * 32, 32]), ttnn.float32,
                                                   ttnn.ROW_MAJOR_LAYOUT, mesh, mc)
                self.dumps[name] = (t, pages)
            return c(f"hub.{name}", hc, ttnn.float32, pages, tensor=t)

        self.cb_sq = dc("sq", p.RT * p.F)
        self.cb_part = dc("part", p.RT)
        self.cb_parts = dc("parts", nr * p.H * p.RT)
        self.cb_j = c("hub.j", hc, ttnn.float32, 1, tensor=state.consts["j"])
        self.cb_p = c("hub.p", hc, ttnn.float32, 1, tensor=state.consts["p"])
        if dump:
            self.dumps["j"], self.dumps["p"] = (state.consts["j"], 1), (state.consts["p"], 1)
        self.cb_rs = dc("rs", p.RT)
        # reducer exchange (NCF_HUB_REDUCER=1, opt-in): parts to hub core 0 only, rs multicast back (kernels/hub.hpp)
        self.reducer = REDUCER and self.do_read and p.H >= p.RT
        self.cb_rsl = c("hub.rsl", hc, ttnn.float32, nr * p.RT) if self.reducer else self.cb_rs
        self.s_rs = prog.sem("hub.rs", hc) if self.reducer else 0
        self.cb_act = c("hub.act", hc, ttnn.bfloat16, p.RT * p.F)
        self.s_parts = prog.sem("hub.parts", hc)
        self.gamma_t = gamma_tensor(mesh, p, gamma, not self.gamma_late) if self.do_read else None
        if self.gamma_t is not None:
            prog.io_tensors.append(self.gamma_t)
        self.pre_gamma_t = gamma_tensor(mesh, p, pre_gamma, not self.gamma_late) if self.pre_read else None
        if self.pre_read:
            prog.io_tensors.append(self.pre_gamma_t)
        rc = read_coeffs(read_logits) if read_logits is not None else [0.0] * 3
        if write_logits is not None:
            al, be = write_coeffs(write_logits, retention_logits)
        else:
            al, be = [1.0] * 3, [0.0] * 3
        self.coeff_words = [f32_bits(v) for v in al + be + rc] + [f32_bits(1.0 / D), f32_bits(eps)]
        if self.pre_read:
            self.coeff_words += [f32_bits(v) for v in read_coeffs(pre_read_logits)]
        self.act_dests = []  # callables(chip, h, core) -> list[Dest]
        self.pre_act_dests = []
        self.zcount = None  # per hub core index -> count

    def z_slot_addr(self, chip_rank, rt=0, f=0):
        """L1 address (on hub cores) of the partials slot of chip `chip_rank`, at row tile rt, flat tile f."""
        p = self.plan
        return self.state.z[self.parity].buffer_address() + (chip_rank * p.RT * p.F + rt * p.F + f) * 4096

    def act_via_relay(self, relay_core, land_addr, relay_sem, pre=False):
        """Route the activation through `relay_core`: every hub core unicasts its slice into the relay's copy of the
        landing (land_addr(byte offset) -> address, same layout as the consumers'), one `relay_sem` increment each;
        the relay then multicasts the whole landing once (relay_stage). Several hub multicasts to a large rectangle
        serialise (~1.5-4 us each)."""
        p = self.plan
        rx, ry = noc_xy(self.prog.mesh, relay_core)
        tb = 64 * p.R  # bf16 [R, 32] tile
        (self.pre_act_dests if pre else self.act_dests).append(
            lambda chip, h, core: [Dest(0, rx, ry, rx, ry, land_addr(h * p.F * 2048), relay_sem, 1, 0, 0, 0,
                                        (D // 32) * tb)])
        return [relay_sem, p.H]

    def _rs_dests(self, addr):
        """A reducer -> the rsl landing of every hub core, itself included: one loopback multicast if the
        hub cores fill their bounding rectangle, else one unicast each."""
        p = self.plan
        mesh = self.prog.mesh
        xs, ys = [c.x for c in p.cores], [c.y for c in p.cores]
        if p.H > 1 and (max(xs) - min(xs) + 1) * (max(ys) - min(ys) + 1) == p.H:
            a = noc_xy(mesh, ttnn.CoreCoord(min(xs), min(ys)))
            b = noc_xy(mesh, ttnn.CoreCoord(max(xs), max(ys)))
            lo, hi = (min(a[0], b[0]), min(a[1], b[1])), (max(a[0], b[0]), max(a[1], b[1]))
            return [Dest(1, *lo, *hi, addr, self.s_rs, p.H, 1)]
        return [Dest(0, *noc_xy(mesh, c), *noc_xy(mesh, c), addr, self.s_rs) for c in p.cores]

    @property
    def zsem(self):
        return self.state.zsem[self.parity]

    def role(self):
        p = self.plan
        mesh = self.prog.mesh
        hx = [noc_xy(mesh, c) for c in p.cores]
        xs = [c.x for c in p.cores]
        ys = [c.y for c in p.cores]
        named = dict(hub_cb_x=self.cb_x, hub_cb_xo=self.cb_xo, hub_cb_z=self.cb_z, hub_cb_gamma=self.cb_gamma,
                     hub_cb_a=self.cb_a, hub_cb_sq=self.cb_sq, hub_cb_part=self.cb_part, hub_cb_parts=self.cb_parts,
                     hub_cb_j=self.cb_j, hub_cb_p=self.cb_p, hub_cb_rs=self.cb_rs, hub_cb_act=self.cb_act,
                     hub_rt=p.RT, hub_f=p.F, hub_h=p.H, hub_r=p.R, hub_head_write=int(self.head_write),
                     hub_tail_write=int(self.tail_write), hub_read=int(self.do_read), hub_debug=self.debug,
                     hub_pre_read=int(self.pre_read), hub_reducer=int(self.reducer), hub_cb_rsl=self.cb_rsl,
                     hub_gamma_late=int(self.gamma_late))
        nbanks = mesh.dram_grid_size().x
        cidx = {(c.x, c.y): i for i, c in enumerate(p.cores)}

        def ncrisc(chip, core):
            h = cidx[(core.x, core.y)]
            zc = self.zcount[h] if self.zcount is not None else 0
            gaddr = self.gamma_t.buffer_address() if self.gamma_t is not None else 0
            gsc = self.pre_gamma_t.buffer_address() if self.pre_read else 0
            return [self.state.zsem[self.zin], zc, self.s_parts, gaddr, nbanks, h * self.ng, gsc, self.s_rs]

        def brisc(chip, core):
            h = cidx[(core.x, core.y)]
            if not self.do_read:
                return []
            words = []
            rounds = [self.pre_act_dests, self.act_dests] if self.pre_read else [self.act_dests]
            for rnd, dests in enumerate(rounds):
                # reducer mode: part tile r to the reducer of row tile r (hub core r), slot rnd * H + h of its parts
                slot = (rnd * p.H + h) * (4096 if self.reducer else p.RT * 4096)
                to = range(p.RT) if self.reducer else range(p.H)
                words.append(len(to))
                for k in to:
                    words += Dest(0, *hx[k], *hx[k], cb_addr(self.cb_parts, slot), self.s_parts).words()
                rds = (self._rs_dests(cb_addr(self.cb_rsl, (rnd * p.RT + h) * 4096))
                       if self.reducer and h < p.RT else [])
                words.append(len(rds))
                for d in rds:
                    words += d.words()
                ds = [d for fn in dests for d in fn(chip, h, core)]
                words.append(len(ds))
                for d in ds:
                    words += d.words()
            return words

        if self.reducer:  # hub core r < RT reduces row tile r
            variants = [Variant(cores=[p.cores[r]], named={"hub_red_rt": r}) for r in range(p.RT)]
            if p.H > p.RT:
                variants.append(Variant(cores=p.cores[p.RT:], named={"hub_red_rt": p.RT}))
        else:
            variants = [Variant(cores=p.cores, named={"hub_red_rt": p.RT})]
        role = Role(
            name="hub",
            source=f"{KERNEL_DIR}/hub_role.cpp",
            named=named,
            variants=variants,
            fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest=True,
            dst_full_sync=True,
            unpack_fp32_cbs=tuple(dict.fromkeys((self.cb_x, self.cb_z, self.cb_a, self.cb_rs, self.cb_gamma,
                                                 self.cb_rsl))),
            common={"trisc": self.coeff_words},
            per_core={"ncrisc": ncrisc, "brisc": brisc},
        )
        return self.prog.add_role(role)
