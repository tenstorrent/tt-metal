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

from dataclasses import dataclass

import ttnn

from ..fused.hub import rows_for
from ..fused.program import CB, Role, Variant, crs
from . import decode as gd

KERNEL = gd._rel("gdp_role.cpp")
LAND_SLOTS, LAND_Z, LAND_GATE = 25, 22, 24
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


class GdpRole:
    """The GDP stage of one block on its cores: CBs, landing, semaphore, Role (added to `prog`)."""

    PER_ITEM = {0: 1, 1: 3, 4: 2, 5: 3, 6: 8}  # CBS entries (first id) whose pages scale with the items per core

    def __init__(self, prog, consts: "gd.GdpDecode", slot_tab, *, batch: int, origin=(0, 0), users_per_core=1,
                 wo_dest=None, land_count=None, name="gdp", cb_base=0):
        mesh = prog.mesh
        self.prog, self.c, self.slot_tab, self.name = prog, consts, slot_tab, name
        self.B, self.upc = batch, users_per_core
        self.R, self.RT = rows_for(batch)
        assert self.R % self.upc == 0 or self.B <= self.upc, "a user group must not straddle a row tile"
        self.groups = (batch + self.upc - 1) // self.upc
        grid = mesh.compute_with_storage_grid_size()
        ox, oy = origin
        assert ox + gd.H_LOCAL <= grid.x and oy + self.groups <= grid.y, "GDP grid does not fit"
        self.origin = origin
        self.core = {(h, g): ttnn.CoreCoord(ox + h, oy + g) for h in range(gd.H_LOCAL) for g in range(self.groups)}
        self.cores = list(self.core.values())
        self.users = {(h, g): [u for u in range(g * self.upc, min(batch, (g + 1) * self.upc))]
                      for (h, g) in self.core}
        assert all(len(v) == self.upc for v in self.users.values()), "batch must be a multiple of users_per_core"

        # landing: L1 tensor over the GDP cores, LAND_SLOTS [R, 32] bf16 tiles each (same address on every core)
        self.land_bytes = LAND_SLOTS * self.R * 64
        shard = ttnn.ShardSpec(crs(self.cores), [1, self.land_bytes // 2], ttnn.ShardOrientation.ROW_MAJOR)
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
        self.landing = ttnn.allocate_tensor_on_device(
            ttnn.Shape([len(self.cores), self.land_bytes // 2]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, mc)
        prog.io_tensors += [self.landing, consts.st.conv, consts.st.rec, consts.hcb, consts.hcf, consts.ccb,
                            consts.ccf, slot_tab]
        self.land_sem = prog.sem(f"{name}.land", self.cores)

        # CBs (ids gdp_cbs.h + cb_base), item-scaled pages for the reader-filled inputs and the state
        for ids, dt, pages in gd.CBS:
            pages = pages * (self.upc if ids[0] in self.PER_ITEM else 1)
            ids = tuple(i + cb_base for i in ids)
            cname = f"{name}.cb{ids[0] - cb_base}"
            prog.cbs[cname] = AliasCB(ids[0], cname, self.cores, gd.TB[dt], pages, dt, (32, 32), None, ids)
        scratch = 256 + self.upc * 4 * 1408
        cname = f"{name}.scratch"
        prog.cbs[cname] = AliasCB(gd.CB_PRJ + cb_base, cname, self.cores, scratch, 1, gd.BF16, (32, 32), None,
                                  (gd.CB_PRJ + cb_base,))

        land_count = land_count or (lambda chip, core: 1)
        wo_dest = wo_dest or (lambda chip: None)
        c, st = consts, consts.st
        rd_addr = [st.conv.buffer_address(), st.rec.buffer_address(), c.hcb.buffer_address(), c.hcf.buffer_address(),
                   c.ccb.buffer_address(), c.ccf.buffer_address(), slot_tab.buffer_address()]
        hg = {(v.x, v.y): k for k, v in self.core.items()}
        land = self.landing.buffer_address()

        def ncrisc(chip, core):
            h, g = hg[(core.x, core.y)]
            return [*rd_addr, land, self.land_sem, land_count(chip, core), h, *self.users[(h, g)]]

        def brisc(chip, core):
            h, g = hg[(core.x, core.y)]
            d = wo_dest(chip)
            assert d is not None, "wo_dest(chip) must give the wo activation landing Dest"
            return [st.rec.buffer_address(), slot_tab.buffer_address(), h, ROW_TILE_TILES * self.R * 64,
                    *self.users[(h, g)], *d.words()]

        self.role = Role(
            name, KERNEL, {"gdp_R": self.R, "gdp_items": self.upc}, [Variant(self.cores)],
            fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True, approx=False,
            unpack_fp32_cbs=tuple(i + cb_base for i in gd.COPY_FP32_CBS),
            defines=[("GDP_CB_BASE", str(cb_base)), "GDP_ROUND_SRCB"],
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
        return self.landing.buffer_address() + slot * self.R * 64
