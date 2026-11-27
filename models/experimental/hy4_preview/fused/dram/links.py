# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""NoC link model of one Blackhole chip's DRAM read streams: which links carry how much of which bank.

A DRAM read's data travels from the bank's endpoint on the reader's NoC to the reader, dimension-ordered
(tt_metal/impl/device/experimental/device.cpp noc_hop_distance): NoC 0 east (+x) along the endpoint's row, then south
(+y) down the reader's column; NoC 1 north (-y) up the endpoint's own column (the DRAM column), then west (-x) along
the reader's row. Both wrap (a torus of 17 x 12 nodes). The model adds up, per directed link, the fraction of each
bank's stream that passes it ("bank units": 1.0 = one bank's whole stream).

Numbers the model compares with (all per AICLK cycle at 1.35 GHz): a link moves about 64 B (tenstorrent/tt-metal
PR 67360), a GDDR6 bank at 16 Gb/s x 32 pins delivers 64 GB/s = 47.4 B. So a link holds 1.35 banks, and a set of
streams whose worst link carries L bank units is capped at min(1, 1.35 / L) of the banks' rate when every bank is
loaded alike.

Geometry (tt_metal/soc_descriptors/blackhole_140_arch.yaml): Tensix columns x = 1..7 and 10..16, rows y = 2..11;
DRAM columns x = 0 (banks 0..3) and x = 9 (banks 4..7), three NoC nodes a bank; a harvested Tensix column is skipped
by the logical numbering (bit i of the harvesting mask = the i-th Tensix column), and the worker grid of a mesh is
the first `grid_x` good columns. The endpoint a bank answers on per NoC comes from one of two tables (the firmware's
MRISC port telemetry picks it): "legacy" (worker_endpoint) or "relocated" (relocated_worker_endpoint).

No device and no ttnn here: placements are lists of (bank, noc, (logical x, y), share of the bank's bytes)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

GX, GY = 17, 12
TENSIX_COLS = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16]
ROW0 = 2  # physical y of logical row 0
ROWS = 10
BANKS = 8
DRAM_NODES = [
    [(0, 0), (0, 1), (0, 11)],
    [(0, 2), (0, 10), (0, 3)],
    [(0, 9), (0, 4), (0, 8)],
    [(0, 5), (0, 7), (0, 6)],
    [(9, 0), (9, 1), (9, 11)],
    [(9, 2), (9, 10), (9, 3)],
    [(9, 9), (9, 4), (9, 8)],
    [(9, 5), (9, 7), (9, 6)],
]
# index into DRAM_NODES[bank] for (NoC 0, NoC 1)
ENDPOINTS = {
    "legacy": [(2, 1), (0, 1), (0, 1), (0, 1), (2, 1), (2, 1), (2, 1), (2, 1)],
    "relocated": [(0, 2), (1, 2), (1, 2), (1, 2), (2, 0), (2, 0), (2, 0), (2, 0)],
}
AICLK_HZ = 1.35e9
LINK_B_PER_CYCLE = 64.0
BANK_GBS = 64.0
BANK_B_PER_CYCLE = BANK_GBS * 1e9 / AICLK_HZ  # 47.4
LINK_BANKS = LINK_B_PER_CYCLE / BANK_B_PER_CYCLE  # 1.35


@dataclass(frozen=True)
class Chip:
    """A chip by its harvesting mask (bit i: the i-th Tensix column is harvested) and endpoint table."""

    harvest_mask: int = 0
    grid_x: int = 12
    table: str = "legacy"

    @property
    def col_x(self):
        """Physical x of the logical worker columns."""
        good = [x for i, x in enumerate(TENSIX_COLS) if not (self.harvest_mask >> i) & 1]
        assert len(good) >= self.grid_x, (self.harvest_mask, self.grid_x)
        return good[: self.grid_x]

    @property
    def left(self):
        """Logical columns west of the right DRAM column."""
        return sum(1 for x in self.col_x if x < 9)

    def phys(self, core):
        return (self.col_x[core[0]], core[1] + ROW0)

    def endpoint(self, bank, noc):
        return DRAM_NODES[bank][ENDPOINTS[self.table][bank][noc]]

    def anchor(self, bank, noc=0):
        """The logical worker next to the bank's endpoint as tt-metal reports it (the first good column east of the
        endpoint, on the endpoint's row or the nearest worker row): get_optimal_dram_bank_to_logical_worker_assignment."""
        ex, ey = self.endpoint(bank, noc)
        lx = next(i for i, x in enumerate(self.col_x) if x > ex) if any(x > ex for x in self.col_x) else 0
        return (lx, min(max(ey, ROW0), ROW0 + ROWS - 1) - ROW0)

    def anchors(self, noc=0):
        return [self.anchor(b, noc) for b in range(BANKS)]

    def col_hops(self):
        """NoC 0 hops from logical column 0 to every logical column (what the board probe logs)."""
        xs = self.col_x
        return [x - xs[0] for x in xs]

    def route(self, bank, noc, core):
        """The directed links ((x, y), (x2, y2)) the bank's data takes to the logical worker ``core`` on ``noc``."""
        (x, y), (tx, ty) = self.endpoint(bank, noc), self.phys(core)
        links = []
        if noc == 0:
            while x != tx:
                nx = (x + 1) % GX
                links.append(((x, y), (nx, y)))
                x = nx
            while y != ty:
                ny = (y + 1) % GY
                links.append(((x, y), (x, ny)))
                y = ny
        else:
            while y != ty:
                ny = (y - 1) % GY
                links.append(((x, y), (x, ny)))
                y = ny
            while x != tx:
                nx = (x - 1) % GX
                links.append(((x, y), (nx, y)))
                x = nx
        return links


def loads(chip: Chip, readers):
    """readers: [(bank, noc, (lx, ly), share)] -> {(noc, link): {bank: bank units}}. A NoC's links are its own."""
    out = defaultdict(lambda: defaultdict(float))
    for bank, noc, core, share in readers:
        for link in chip.route(bank, noc, core):
            out[(noc, link)][bank] += share
    return out


def worst(chip: Chip, readers):
    """(bank units on the most loaded link, the banks on it, (noc, link), links above one link's capacity)."""
    ld = loads(chip, readers)
    if not ld:
        return 0.0, [], None, 0
    key = max(ld, key=lambda k: (round(sum(ld[k].values()), 6), len(ld[k])))
    over = sum(1 for k in ld if sum(ld[k].values()) > LINK_BANKS + 1e-9)
    return sum(ld[key].values()), sorted(ld[key]), key, over


def bank_caps(chip: Chip, readers):
    """Per bank the fraction of its own rate its most loaded link leaves it when every bank on a link is throttled
    alike: min over its links of min(1, LINK_BANKS / load)."""
    ld = loads(chip, readers)
    cap = {}
    for (_, _), per_bank in ld.items():
        total = sum(per_bank.values())
        f = min(1.0, LINK_BANKS / total)
        for b in per_bank:
            cap[b] = min(cap.get(b, 1.0), f)
    return cap


def predicted(chip: Chip, readers, bytes_per_bank=None):
    """(GB/s of the chip while every bank streams, GB/s over the whole stream when the slowest bank ends it).
    bytes_per_bank: relative bytes per bank (default: equal)."""
    cap = bank_caps(chip, readers)
    banks = sorted(cap)
    w = {b: 1.0 for b in banks} if bytes_per_bank is None else bytes_per_bank
    peak = sum(cap[b] * BANK_GBS for b in banks)
    t_end = max(w[b] / (cap[b] * BANK_GBS) for b in banks)
    return peak, sum(w[b] for b in banks) / t_end


def off_row(chip: Chip, readers):
    """Readers whose data turns into a column with worker links (NoC 0: the reader is not on its endpoint's row)."""
    n = 0
    for bank, noc, core, _ in readers:
        ey = chip.endpoint(bank, noc)[1]
        if noc == 0 and chip.phys(core)[1] != ey:
            n += 1
    return n


def turns_shared(chip: Chip, readers):
    """The largest number of DIFFERENT banks whose streams pass one link (arbitration between banks)."""
    ld = loads(chip, readers)
    return max((len(v) for v in ld.values()), default=0)


# ----------------------------------------------------------------------------------------------------------------
# Placements (logical cores). ``ref``: the chip whose anchors the placement is computed from (the programs compute
# one placement, from mesh chip (0, 0), and run it on every chip).


def _bank_rows():
    try:
        from ..moe.place_rows import bank_rows
    except ImportError:  # (run as a plain script, without the package: the file next door)
        import importlib.util
        from pathlib import Path

        spec = importlib.util.spec_from_file_location("place_rows", Path(__file__).parent.parent / "moe" / "place_rows.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        bank_rows = mod.bank_rows
    return bank_rows


def expert_cores(ref: Chip, route=False, reserved=None, gate_up_cols=3, down_cols=2):
    """fused/moe/program.py place_rect: {bank: (gate|up cores, down cores)}, nearest first."""
    a = ref.anchors(0)
    half, _ = _bank_rows()(a, ref.grid_x, ROWS, 2, route=route, reserved=reserved)
    out = {}
    for b in range(BANKS):
        g = [(x, y) for sx, y in half[b] for x in range(sx, sx + gate_up_cols)]
        d = [(x, y) for sx, y in half[b] for x in range(sx + gate_up_cols, sx + gate_up_cols + down_cols)]
        out[b] = (g, d)
    return out


def experts(ref: Chip, route=False, reserved=None, gate_up_cols=3, down_cols=2, n=None):
    """The expert readers: per bank the gate|up cores share 2 / 3 of the bank's bytes and the down cores 1 / 3.
    n: only the n nearest (a half row west to east, then the next): every reader 1 / n (a stream-only probe)."""
    cores = expert_cores(ref, route, reserved, gate_up_cols, down_cols)
    out = []
    for b in range(BANKS):
        g, d = cores[b]
        if n is None:
            out += [(b, 0, c, 2 / 3 / len(g)) for c in g] + [(b, 0, c, 1 / 3 / len(d)) for c in d]
        else:
            per = gate_up_cols + down_cols
            order = [c for h in range(len(g) // gate_up_cols) for c in
                     g[h * gate_up_cols:(h + 1) * gate_up_cols] + d[h * down_cols:(h + 1) * down_cols]]  # fmt: skip
            assert len(order) == 2 * per
            out += [(b, 0, c, 1 / n) for c in order[:n]]
    return out


def row_cores(ref: Chip, n, spare_rows=None):
    """"route": every bank's n readers downstream of its NoC 0 endpoint on the endpoint's own row: from its anchor
    east. A row two banks share is split at the right bank's anchor; a row one bank has to itself is the bank's all
    the way round (the stream passes the other DRAM column and wraps). A bank short of cores takes them on the first
    spare row south of its endpoint (wrapping), on its own segment first. {bank: [(x, y)]}, nearest first."""
    a = ref.anchors(0)
    gx = ref.grid_x
    used, out = set(), {}
    for b in range(BANKS):
        ax, ay = a[b]
        mates = sorted(a[m][0] for m in range(BANKS) if a[m][1] == ay)
        if len(mates) > 1:
            k = mates.index(ax)
            xs = list(range(ax, mates[k + 1] if k + 1 < len(mates) else gx))
        else:
            xs = [(ax + i) % gx for i in range(gx)]
        out[b] = [(x, ay) for x in xs][:n]
        used.update(out[b])
    anchor_rows = {c[1] for c in a}
    for b in range(BANKS):
        ax, ay = a[b]
        later = sorted(c[0] for c in a if c[0] > ax)
        seg = list(range(ax, later[0] if later else gx))
        y = ay
        for _ in range(ROWS):
            if len(out[b]) >= n:
                break
            y = (y + 1) % ROWS
            if y in anchor_rows or (spare_rows is not None and y not in spare_rows):
                continue
            for x in seg + [x for x in range(gx) if x not in seg]:
                if len(out[b]) < n and (x, y) not in used:
                    used.add((x, y))
                    out[b].append((x, y))
        assert len(out[b]) == n, f"bank {b}: {len(out[b])} of {n} cores"
    return out


def experts_row(ref: Chip, n=10, g=6):
    """The "route" placement as expert readers: n a bank, the first g gate|up (2 / 3 of the bytes), the rest down;
    g None: every reader 1 / n."""
    cores = row_cores(ref, n)
    out = []
    for b in range(BANKS):
        for i, c in enumerate(cores[b]):
            share = 1 / n if g is None else (2 / 3 / g if i < g else 1 / 3 / (n - g))
            out.append((b, 0, c, share))
    return out


def noc1_rows(ref: Chip):
    """Per bank the logical row its NoC 1 endpoint reaches with the fewest hops up its DRAM column."""
    out = {}
    for b in range(BANKS):
        y = ref.endpoint(b, 1)[1]
        while not ROW0 <= y < ROW0 + ROWS:
            y = (y - 1) % GY
        out[b] = y - ROW0
    return out


def two_noc(ref: Chip, n0, n1, g=None):
    """n0 readers a bank on NoC 0 (row_cores) and n1 on NoC 1: on the row of the bank's NoC 1 endpoint, from the
    first worker column WEST of the bank's DRAM column westwards (a left bank's NoC 1 stream wraps to the chip's east
    edge first, a right bank's enters the left half), skipping cores the NoC 0 readers hold."""
    c0 = row_cores(ref, n0) if n0 else {b: [] for b in range(BANKS)}
    used = {c for cs in c0.values() for c in cs}
    rows1 = noc1_rows(ref)
    gx, xs = ref.grid_x, ref.col_x
    out = []
    for b in range(BANKS):
        ex = ref.endpoint(b, 1)[0]
        west = sorted(range(gx), key=lambda lx: (ex - xs[lx]) % GX)  # hops west of the DRAM column
        mine = []
        y = rows1[b]
        for dy in range(ROWS):
            for lx in west:
                c = (lx, (y - dy) % ROWS)
                if len(mine) < n1 and c not in used:
                    used.add(c)
                    mine.append(c)
        n = n0 + n1
        for i, c in enumerate(c0[b]):
            out.append((b, 0, c, 1 / n))
        for c in mine:
            out.append((b, 1, c, 1 / n))
    return out


def router_column(ref: Chip, column=None, rows=8):
    """The router cores: core c (column ``column`` of the first side's spare columns, row c) streams bank c."""
    a = ref.anchors(0)
    x0 = min(c[0] for c in a)
    column = x0 + 3 + 2 + 1 if column is None else column  # place_rect: free[1]
    return [(c, 0, (column, c), 1.0) for c in range(rows)]


def scan_grid(users=8):
    """fused/indexer_scan placement "grid": core (user, bank), every user 1 / users of each bank's keys."""
    return [(b, 0, (u, b), 1 / users) for b in range(BANKS) for u in range(users)]


def head_units(ref: Chip, units_per_bank=8, exclude_columns=(5, 6)):
    """fused/model/ends_fused.py unit_cores: 8 units a bank by the "side" rule outside columns 5 and 6; 7 units of
    two tile columns and one of one (2 / 15 and 1 / 15 of the bank's bytes)."""
    a = ref.anchors(0)
    cols = sorted({c[0] for c in a})
    gx = ref.grid_x

    def cost(b, x, y):
        ax, ay = a[b]
        later = [c for c in cols if c > ax]
        seg = range(ax, later[0] if later else gx)
        return (0 if x in seg else 1, (y - ay) % ROWS, (x - ax) % gx)

    cells = [(x, y) for x in range(gx) for y in range(ROWS) if x not in exclude_columns]
    order = {b: sorted(cells, key=lambda c: cost(b, *c)) for b in range(BANKS)}
    used, out = set(), {b: [] for b in range(BANKS)}
    for _ in range(units_per_bank):
        for b in range(BANKS):
            c = next(c for c in order[b] if c not in used)
            used.add(c)
            out[b].append(c)
    return [(b, 0, c, (2 if j < 7 else 1) / 15) for b in range(BANKS) for j, c in enumerate(out[b])]


def pr_matmul(ref: Chip, per_bank=2, fixed=False):
    """ttnn's DRAM-sharded matmul before / after tt-metal PR 67360 with no excluded cores: the primary reader on the
    bank's anchor; before, each extra reader on the nearest free core by NoC 0 hops FROM the candidate TO the primary
    (the core north of it); after, by hops from the primary to the candidate, ties to the primary's row."""
    a = ref.anchors(0)
    gx, xs = ref.grid_x, ref.col_x
    used = set(a)
    out = [(b, 0, a[b], 1 / per_bank) for b in range(BANKS)]

    def hops(src, dst):
        (sx, sy), (dx, dy) = (xs[src[0]], src[1] + ROW0), (xs[dst[0]], dst[1] + ROW0)
        return (dx - sx) % GX + (dy - sy) % GY

    for _ in range(per_bank - 1):
        for b in range(BANKS):
            best = None
            for x in range(gx):
                for y in range(ROWS):
                    c = (x, y)
                    if c in used:
                        continue
                    if fixed:
                        cost = hops(a[b], c) * ROWS + (y - a[b][1]) % ROWS
                    else:
                        cost = hops(c, a[b])
                    if best is None or cost < best[0]:
                        best = (cost, c)
            used.add(best[1])
            out.append((b, 0, best[1], 1 / per_bank))
    return out


def describe(chip: Chip, readers):
    """One row of the table: cores a bank, worst link (bank units, banks on it), links over capacity, the cap."""
    per_bank = defaultdict(int)
    for b, _, _, _ in readers:
        per_bank[b] += 1
    w, banks, key, over = worst(chip, readers)
    peak, whole = predicted(chip, readers)
    return {
        "cores_per_bank": sorted(set(per_bank.values())),
        "worst_load": round(w, 3),
        "worst_banks": banks,
        "worst_link": key,
        "links_over": over,
        "banks_on_a_link": turns_shared(chip, readers),
        "off_row": off_row(chip, readers),
        "cap": round(min(1.0, LINK_BANKS / w) if w else 1.0, 3),
        "peak_gbs": round(peak, 1),
        "whole_gbs": round(whole, 1),
    }
