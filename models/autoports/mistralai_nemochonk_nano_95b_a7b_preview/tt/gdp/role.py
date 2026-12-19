"""GDP decode stage as a role of a fused block program (tt/fused/program.py FusedProgram; kernels/gdp_role.cpp).

Placement: a grid of 6 columns (local head h) x B / users_per_core rows (user groups) starting at `origin`; core
(origin.x + h, origin.y + g) runs the items (user u, head h) for u in group g = users g*upc .. g*upc + upc - 1.
A user group never straddles an activation row tile (upc divides R), so the cores of (head h, row tile rt) are one
vertical line: `column(h, rt)`; the gate tile goes to the 6 x R/upc rectangle of the row tile: `gate_rect(rt)`.

Producer contract (projection streamers -> GDP), one landing per core, LAND_SLOTS [R, 32] bf16 tiles:
  projection tile T (this chip's [B, 4640] projection, 145 tiles per row tile) lands in slot `landing_slot(T)`
  of the cores of its head on its row tile: address `land_addr(slot)`; the gate tile (T = 144) on all 6 heads'
  cores of the row tile. `landing_runs()` lists the runs of consecutive tiles that land in consecutive slots.
  Each write is followed by an increment of the program semaphore `land_sem` on the destination cores; the item core
  waits for `land_count(chip, core)` increments (a callable from the block builder: one per Dest signal).
Output: p of (u, h) = row u % R of tiles 2h, 2h+1 of row tile u // R of the wo activation [B, 384] (R x 32 tiles,
  row_tile_bytes = 12 R 64), written through the `wo_dest(chip)` Dest (addr = the landing base; first/count unused),
  then one semaphore increment per item (the wo job waits 6 B). p is rounded to 1+6 mantissa bits before the
  bf16 pack (LoFi srcB, tt/fused/kernels/sfpu_round.h).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import ttnn

from .. import common
from ..fused.hub import rows_for
from ..fused.program import CB, Role, Variant, crs
from . import decode as gd

KERNEL = gd._rel("gdp_role.cpp")
# TRISCs built at Os (bit 0 unpack, 1 math, 2 pack; gdp_role.cpp): kernel-config ring size vs speed. Measured B=1
# GDP program (card, back-to-back): O3 46.7 KB of objects per role core: 56.7 us with the ring enlarged by 64 KB,
# 71.2 us with the stock 69 KB ring (15.5 us dispatch gap: the next program's binaries wait); all Os 34 KB: fits the
# stock ring twice (gap 0.4 us) but the compute is 1.6x slower: 66.2 us (unpack+pack Os 60.5, math Os 63.5). So O3
# when the model opens the mesh with the enlarged ring (common.KCFG_EXTRA_KB, NEMOCHONK_KCFG_EXTRA_KB), else Os.
_RING_EXTRA_KB = int(os.environ.get("NEMOCHONK_KCFG_EXTRA_KB", common.KCFG_EXTRA_KB))
OS_MASK = int(os.environ.get("NEMO_GDP_OS", "0" if _RING_EXTRA_KB > 0 else "7"))
# NEMO_GDP_CONV_ROWS (default 1 after gdp_convrows2, 9812e61): the conv's SFPU passes only on the rows read later
# (wave 1: q / k rows 0..15, wave 2: v rows 16..23; gdp_compute.h conv_sfpu). Results bit-identical to 0; two waves
# B=1 50.40 -> 49.20, B=16 upc2 112.09 -> 106.15 us/program; one wave 56.76 -> 56.39, 112.7 -> 112.1
CONV_ROWS = os.environ.get("NEMO_GDP_CONV_ROWS", "1") == "1"
# NEMO_GDP_ILV (default 1 after gdp_ilv, 398b329; two waves only): a core's items run section by section in turn
# (gdp_compute.h items_ilv) so one item's math overlaps the other's pack / unpack. Bit-identical updates; B=16 upc2
# 105.91 -> 103.57 us/program (GDP compute 25.3 -> 22.6 us: the sections are SFPU bound, not pack / unpack latency
# bound), B=1 unchanged (one item). The section-to-section CBs (PER_ITEM_ILV) hold a page set per item.
ILV = os.environ.get("NEMO_GDP_ILV", "1") == "1"
# NEMO_GDP_STATE_BR (opt-in, default 0): the BRISC (idle until the first p) reads every item's fp32 state instead of
# the NCRISC, so the NCRISC's landing wait and item tiles no longer sit behind the state's DRAM reads (gdp_relays2:
# B=16 upc2 0x602 state-in med 46.6 us, the landing wait 0x603 returns 0.02 us later; the relays are done by 38-40).
# The compute needs the state first at r1 (after gates, conv, sel: ~7.8 us at upc 2).
STATE_BR = os.environ.get("NEMO_GDP_STATE_BR", "0") == "1"
# NEMO_GDP_PRE_BR (opt-in, default 0; two waves): gdp_statebr showed the NCRISC's DRAM reads queue behind the weight
# stream on its NoC (with STATE_BR its small conv-history / head-constant reads alone end at 48 us, while the BRISC's
# 128 KB of states end at 12, but those state bytes then slow the weights: projection +2.5 us, 102.83 -> 104.92).
# PRE_BR: the BRISC reads the conv history and head constants (small, early); the NCRISC keeps the state reads
# (trid 1, ending near the weight stream's end) and its landing reads wait on trid 2 only.
PRE_BR = os.environ.get("NEMO_GDP_PRE_BR", "0") == "1"
LAND_SLOTS, LAND_Z, LAND_GATE = 25, 22, 24
# the two landing waves in projection tiles (gdp_role.cpp): the role runs every item's gate, conv, K4 and the
# recurrence up to M on wave 1 while wave 2 streams; v enters only at U4 = M1 Vr + M2 R, z at the output
WAVE1_TILES = tuple(range(0, 96)) + (gd.GATE_COL0 // 32,)  # q 0..23, k 24..95, gates 144
WAVE2_TILES = tuple(range(96, 144))  # v 96..131, z 132..143
ROW_TILE_TILES = gd.H_LOCAL * gd.V // 32  # 12 tiles of the wo activation per row tile


def proj_tile_of_row(h: int, r: int) -> int:
    """Mirror of kernels/gdp_dataflow.h proj_tile_of_row."""
    if r < 4:
        return 4 * h + r
    if r < 16:
        j, kt = divmod(r - 4, 4)
        return 24 + (6 * j + h) * 4 + kt
    j, vt = divmod(r - 16, 2)
    return 96 + (6 * j + h) * 2 + vt


def landing_slot(T: int):
    """Projection tile T (0..144) -> (local head or None for all heads, landing slot)."""
    if T == gd.GATE_COL0 // 32:
        return None, LAND_GATE
    if 132 <= T < 144:
        h, t = divmod(T - 132, 2)
        return h, LAND_Z + t
    for h in range(gd.H_LOCAL):
        for r in range(22):
            if proj_tile_of_row(h, r) == T:
                return h, r
    raise ValueError(T)


def landing_runs():
    """[(head or None, first tile, first slot, count)]: maximal runs of consecutive projection tiles of one head that
    land in consecutive slots (q: 4 tiles, k_j: 4, v_j: 2, z: 2, gate: 1)."""
    runs = []
    for T in range(gd.PROJ_W // 32):
        h, s = landing_slot(T)
        if runs and runs[-1][0] == h and h is not None and runs[-1][1] + runs[-1][3] == T \
                and runs[-1][2] + runs[-1][3] == s:
            runs[-1][3] += 1
        else:
            runs.append([h, T, s, 1])
    return [tuple(r) for r in runs]


@dataclass
class AliasCB(CB):
    """A CB with several ids on one L1 allocation (copy / matmul views of the same tiles)."""

    ids: tuple = ()

    def descriptor(self, chip_tensor=None):
        tile = ttnn.TileDescriptor(32, 32, False)
        return ttnn.CBDescriptor(
            total_size=self.page * self.pages,
            core_ranges=crs(self.cores),
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=self.dtype, page_size=self.page, tile=tile)
                for i in self.ids
            ],
        )


def placement(batch: int, origin=(0, 0), users_per_core=1):
    """Default {(h, g): core}: the grid of 6 columns x ceil(B / upc) rows from origin. Any map (h, g) -> core works
    (GdpResident / GdpRole `placement=`); producers then multicast where column(h, rt) forms a rectangle."""
    groups = (batch + users_per_core - 1) // users_per_core
    ox, oy = origin
    return {(h, g): ttnn.CoreCoord(ox + h, oy + g) for h in range(gd.H_LOCAL) for g in range(groups)}


class GdpResident:
    """L1 tensors on the GDP cores that live for the whole model (allocate once per mesh, before any program, and
    pass to every GDP block's GdpRole; all GDP blocks then use the same placement): the projection landing, and the
    layer-independent constant tiles (gdp_cbs.h cb_cb, cb_cf) loaded once, so no GDP program reads them from DRAM."""

    def __init__(self, mesh, batch: int, origin=(0, 0), users_per_core=1, placement_map=None):
        import torch

        self.batch, self.upc = batch, users_per_core
        self.R, self.RT = rows_for(batch)
        self.map = dict(placement_map or placement(batch, origin, users_per_core))
        groups = (batch + users_per_core - 1) // users_per_core
        assert set(self.map) == {(h, g) for h in range(gd.H_LOCAL) for g in range(groups)}, "placement keys"
        assert len({(c.x, c.y) for c in self.map.values()}) == len(self.map), "placement cores not distinct"
        self.cores = [self.map[(h, g)] for g in range(groups) for h in range(gd.H_LOCAL)]
        n = len(self.cores)
        rs = crs(self.cores)

        def sharded(host, shard_shape, dtype, layout):
            mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                   ttnn.ShardSpec(rs, shard_shape, ttnn.ShardOrientation.ROW_MAJOR))
            if host is None:
                return ttnn.allocate_tensor_on_device(ttnn.Shape([n * shard_shape[0], shard_shape[1]]), dtype, layout,
                                                      mesh, mc)
            return ttnn.from_torch(host, dtype=dtype, layout=layout, device=mesh, memory_config=mc,
                                   mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))

        self.land_bytes = LAND_SLOTS * self.R * 64
        from ..fused.resident import LANDING_MODE

        # resident landing only for NCF_LANDINGS=resident (fused programs otherwise declare a program landing)
        self.landing = (sharded(None, [1, self.land_bytes // 2], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
                        if LANDING_MODE != "cb" else None)
        cb = gd.const_tiles_bf16()  # [14*32, 32]
        cf = gd.const_tiles_fp32()  # [2*32, 32]
        # the constant tiles: in the hub state's shadow when the GDP cores are not hub cores (resident.Shadow: no L1
        # of their own; loaded once from DRAM), else resident tensors on the GDP cores
        from ..fused.resident import load_l1, shadow

        sh = shadow(mesh)
        nb, nf = cb.shape[0] * 32 * 2, cf.shape[0] * 32 * 4
        if sh is not None and not ({(c.x, c.y) for c in self.cores} & sh.owner):
            ab, af = sh.take("gdp.ccb", self.cores, nb), sh.take("gdp.ccf", self.cores, nf)
        else:
            ab = af = None
        bb = sh.backing(ab, nb) if ab is not None else None
        bf = sh.backing(af, nf) if af is not None else None
        if bb is not None and bf is not None:
            dram = [ttnn.from_torch(cb, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)),
                    ttnn.from_torch(cf, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))]
            load_l1(mesh, self.cores, [(dram[0], 2048, nb // 2048, ab), (dram[1], 4096, nf // 4096, af)])
            self.ccb_at, self.ccf_at = bb, bf
            self.ccb = self.ccf = None
        else:
            self.ccb = sharded(torch.cat([cb] * n), [cb.shape[0], 32], ttnn.bfloat16, ttnn.TILE_LAYOUT)
            self.ccf = sharded(torch.cat([cf] * n), [cf.shape[0], 32], ttnn.float32, ttnn.TILE_LAYOUT)
            self.ccb_at, self.ccf_at = (self.ccb, 0), (self.ccf, 0)

    def matches(self, batch, users_per_core, placement_map):
        key = lambda m: {k: (c.x, c.y) for k, c in m.items()}  # noqa: E731
        return (batch, users_per_core) == (self.batch, self.upc) and key(placement_map) == key(self.map)


class GdpRole:
    """The GDP stage of one block on its cores: CBs, landing, semaphore, Role (added to `prog`)."""

    # CBS entries (first id) whose pages scale with the items per core (12 rk, 13 n, 18 gb, 25 U4: kept until the deferred
    # state updates)
    PER_ITEM = {0: 1, 1: 3, 4: 2, 5: 3, 6: 8, 12: 2, 13: 1, 18: 4, 25: 2}
    # two waves: also 19 R, 24 M (kept from an item's wave-1 part until its wave-2 part; every item's wave 1 first)
    PER_ITEM_2W = {**PER_ITEM, 19: 2, 24: 2}
    PAGES_2W = {24: 3}  # cb_m: M2, M1F_0, M1F_1 per item (gdp_compute.h v_u4_stage)
    # ILV: also 10 c, 11 c2, 14 nt, 15 k4, 21 na, 22 x1, 23 x2, 27 p, 28 p2, 29 out: +60 KB per extra item (upc 2:
    # 359 -> 419 KB of CBs per core, below the ~1230 KB under the 320 KB resident share)
    PER_ITEM_ILV = {**PER_ITEM_2W, 10: 1, 11: 1, 14: 1, 15: 4, 21: 1, 22: 1, 23: 1, 27: 2, 28: 2, 29: 2}

    def __init__(self, prog, consts: "gd.GdpDecode", slot_tab, *, batch: int, origin=(0, 0), users_per_core=1,
                 placement: dict | None = None,
                 wo_dest=None, land_count=None, land_count2=None, name="gdp", cb_base=0,
                 resident: GdpResident | None = None):
        mesh = prog.mesh
        self.prog, self.c, self.slot_tab, self.name = prog, consts, slot_tab, name
        self.B, self.upc = batch, users_per_core
        self.R, self.RT = rows_for(batch)
        assert self.R % self.upc == 0 or self.B <= self.upc, "a user group must not straddle a row tile"
        self.groups = (batch + self.upc - 1) // self.upc
        if resident is not None and placement is None:
            placement = resident.map
        if placement is None:
            grid = mesh.compute_with_storage_grid_size()
            ox, oy = origin
            assert ox + gd.H_LOCAL <= grid.x and oy + self.groups <= grid.y, "GDP grid does not fit"
            placement = globals()["placement"](batch, origin, users_per_core)
        self.core = dict(placement)
        self.users = {(h, g): [u for u in range(g * self.upc, min(batch, (g + 1) * self.upc))]
                      for (h, g) in self.core}
        assert all(len(v) == self.upc for v in self.users.values()), "batch must be a multiple of users_per_core"

        # landing and constants: model-lifetime L1 tensors (GdpResident)
        self.res = resident or GdpResident(mesh, batch, users_per_core=users_per_core, placement_map=self.core)
        assert self.res.matches(batch, users_per_core, self.core), "GdpResident placement differs"
        self.cores = list(self.res.cores)
        self.land_bytes = self.res.land_bytes
        if self.res.landing is None:
            assert hasattr(prog, "landing"), "GdpRole outside a FusedProgram needs NCF_LANDINGS=resident"
            # written by this program's projection streamers, read by its GDP cores: a program landing (L1 contract)
            self.landing = None
            self.land_base = prog.landing(f"{name}.landing", ttnn.uint32, 1, page=self.land_bytes)[1]
        else:
            self.landing = self.res.landing
            self.land_base = self.landing.buffer_address()
            prog.io_tensors.append(self.landing)
        prog.io_tensors += [self.res.ccb_at[0], self.res.ccf_at[0], consts.st.conv, consts.st.rec, consts.hcb,
                            consts.hcf, slot_tab]
        # two landing waves (WAVE1_TILES / WAVE2_TILES): the producer signals land_sem per wave-1 write and land_sem2
        # per wave-2 write; without land_count2 it is a one-wave producer (every write on land_sem, land_count the
        # total) and the role's second wait is on land_sem again (passes at once)
        self.two_wave = land_count2 is not None
        self.land_sem = prog.sem(f"{name}.land", self.cores)
        self.land_sem2 = prog.sem(f"{name}.land2", self.cores) if self.two_wave else self.land_sem
        self.pre_br = PRE_BR and self.two_wave
        self.pre_sem = prog.sem(f"{name}.pre", self.cores) if self.pre_br else None
        self.ilv = ILV and self.two_wave

        # CBs (ids gdp_cbs.h + cb_base), item-scaled pages for the reader-filled inputs and the state
        resident_cb = {8: self.res.ccb_at, 9: self.res.ccf_at}  # gdp_cbs.h cb_cb, cb_cf: (tensor, offset)
        for ids, dt, pages in gd.CBS:
            if self.two_wave:
                pages = self.PAGES_2W.get(ids[0], pages)
            scaled = (self.PER_ITEM_ILV if self.ilv else self.PER_ITEM_2W) if self.two_wave else self.PER_ITEM
            pages = pages * (self.upc if ids[0] in scaled else 1)
            cname = f"{name}.cb{ids[0]}"
            if ids[0] in resident_cb:
                t, off = resident_cb[ids[0]]
                prog.cbs[cname] = CB(ids[0] + cb_base, cname, self.cores, gd.TB[dt], pages, dt, (32, 32), t,
                                     offset=off)
                continue
            ids = tuple(i + cb_base for i in ids)
            prog.cbs[cname] = AliasCB(ids[0], cname, self.cores, gd.TB[dt], pages, dt, (32, 32), None, ids=ids)
        scratch = 256 + self.upc * 4 * 1408
        cname = f"{name}.scratch"
        prog.cbs[cname] = AliasCB(gd.CB_PRJ + cb_base, cname, self.cores, scratch, 1, gd.BF16, (32, 32), None,
                                  ids=(gd.CB_PRJ + cb_base,))

        land_count = land_count or (lambda chip, core: 1)
        land_count2 = land_count2 or land_count
        wo_dest = wo_dest or (lambda chip: None)
        c, st = consts, consts.st
        rd_addr = [st.conv.buffer_address(), st.rec.buffer_address(), c.hcb.buffer_address(), c.hcf.buffer_address(),
                   slot_tab.buffer_address()]
        hg = {(v.x, v.y): k for k, v in self.core.items()}
        land = self.land_base

        def ncrisc(chip, core):
            h, g = hg[(core.x, core.y)]
            return [*rd_addr, land, self.land_sem, land_count(chip, core), self.land_sem2, land_count2(chip, core), h,
                    *self.users[(h, g)]] + ([self.pre_sem] if self.pre_br else [])

        def brisc(chip, core):
            h, g = hg[(core.x, core.y)]
            d = wo_dest(chip)
            assert d is not None, "wo_dest(chip) must give the wo activation landing Dest"
            return [st.rec.buffer_address(), slot_tab.buffer_address(), h, ROW_TILE_TILES * self.R * 64,
                    *self.users[(h, g)], *d.words()] + ([rd_addr[0], rd_addr[2], rd_addr[3], self.pre_sem]
                                                         if self.pre_br else [])

        self.role = Role(
            name, KERNEL, {"gdp_R": self.R, "gdp_items": self.upc}, [Variant(self.cores)],
            fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True, approx=False,
            unpack_fp32_cbs=tuple(i + cb_base for i in gd.COPY_FP32_CBS),
            defines=[("GDP_CB_BASE", str(cb_base)), "GDP_ROUND_SRCB", ("GDP_OS", str(OS_MASK)),
                     ("GDP_WAVES", "2" if self.two_wave else "1")] + (["GDP_CONV_ROWS"] if CONV_ROWS else []) + (["GDP_ILV"] if self.ilv else []) + (["GDP_STATE_BR"] if STATE_BR else []) + (["GDP_PRE_BR"] if self.pre_br else []),
            per_core={"ncrisc": ncrisc, "brisc": brisc},
        )
        prog.add_role(self.role)

    # ---------------------------------------------------------------- geometry for the producers' Dests
    def column(self, h: int, rt: int):
        """Cores of (head h, row tile rt), top to bottom."""
        per = self.R // self.upc if self.B > self.upc else 1
        return [self.core[(h, g)] for g in range(rt * per, min(self.groups, (rt + 1) * per))]

    def gate_cores(self, rt: int):
        return [c for h in range(gd.H_LOCAL) for c in self.column(h, rt)]

    def land_addr(self, slot: int) -> int:
        return self.land_base + slot * self.R * 64
