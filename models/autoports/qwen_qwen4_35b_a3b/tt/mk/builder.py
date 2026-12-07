# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""qmk program builder: one fused per-chip program (a MeshProgramDescriptor over the 1x4 mesh, launched by
ttnn.generic_op) assembled from an ordered list of stages. Contract: doc/MK_DESIGN.md ("Composition contract").

    b = MkBuilder(mesh, batch=B)              # tile rows TR from B, reader placement (ReaderSet)
    b.add(XFeed(...)); b.add(Matvec(...)); ...
    prog = b.build()                          # descriptors + persistent buffers, no device work
    prog.run()                                # one generic_op (trace-capturable: no host work besides the call)

What the builder owns:
  roles      named core sets, disjoint. "readers" (the weight-streaming cores next to the DRAM banks, ReaderSet) is
             created by the builder; stages add their own (b.role(name, cores)).
  CBs        b.cb(key, cores, dtype, pages, tile_rows=..) -> index. The same key always returns the same index (the
             stages that share it must use it sequentially and leave it empty); different keys never share an index
             on a core both use. A CB backed by a tensor: b.cb_tensor(key, tensor).
  semaphores b.sem(key, cores) -> id; b.sem_add(key, core, n) -> the cumulative target a waiter on `core` waits for
             (semaphores only grow inside a launch and are re-initialised at every launch).
  sources    one generated kernel source per (role, RISC): the stage headers inlined (SOURCE_CODE: the text is the
             JIT hash, so a header edit recompiles), then per stage call a `struct S<i>_<fn>` of constexpr constants,
             then kernel_main() calling the stage functions in order: fn<S<i>_<fn>>().
  args       per core one runtime-arg array per kernel: each call's slice starts at its constexpr RT offset (padded to
             the widest core); compile-time args (TensorAccessorArgs) likewise at CT.
  probe      MkBuilder(probe=True): a 512-word L1 array per core (QMK_PROBE_ADDR); qmk::mark(i) stores the wall clock
             (legacy words for i < 32: BRISC 0-31, NCRISC 32-63, TRISC/pack 64-95; word 127 the core's NoC x << 16 | y;
             every i < 128 also at MkProgram.mark_word(risc, i) = 128 / 256 / 384 + i) -> marks().
"""

from __future__ import annotations

import math
import os
from collections import defaultdict
from dataclasses import dataclass, field

import torch

import ttnn

KDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "kernels")
TILE = 32
NBANKS = 8
MAX_CB, MAX_SEM = 64, 16
DTYPES = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b, "fp32": ttnn.float32,
          "u32": ttnn.uint32}  # fmt: skip
RISCS = ("br", "nc", "tr")
STREAMERS = ("mv_stream", "xp_stream")  # BRISC stage functions that use the weight stream (qmk::stream_*)


def tile_rows_for(batch: int) -> int:
    """activation tile rows for a batch: 16 (B <= 16) / 32. Fewer rows cost proportionally less FPU time, but 8-row
    tiles are NOT used: an fp32 [8, 32] tile packed from a matmul and unpacked to DST (UnpackToDestFp32) comes back with
    columns 16-31 wrong (measured: the split-column reduction, tests/test_mk_matvec.py; tt-metal #42927 lists faces below
    16 rows as not validated for these paths)"""
    for tr in (16, 32):
        if batch <= tr:
            return tr
    raise ValueError(f"batch {batch} > 32")


def tiny_rows_for(batch: int) -> int:
    """tiny activation tiles (MkBuilder(tiny=True)): the smallest of 1 / 2 / 4 / 8 / 16 / 32 rows >= batch. Only the
    bf16 activations (x, outputs, act) use them; fp32 partials that are unpacked to DST stay >= 16 rows (b.ptr)"""
    lo = int(os.environ.get("QMK_TINY_MIN", "1"))  # decode buckets: B 1 / 2 stacks on 4-row tiles like B 4
    for tr in (1, 2, 4, 8, 16, 32):
        if batch <= tr and tr >= lo:
            return tr
    raise ValueError(f"batch {batch} > 32")


def tile_bytes(dtype: str, rows: int = TILE) -> int:
    return int(ttnn.Tile([rows, TILE]).get_tile_size(DTYPES[dtype]))


def crs(cores) -> ttnn.CoreRangeSet:
    """CoreRangeSet of logical (x, y) cores: row runs, then equal runs on consecutive rows merged into rectangles (each
    range costs dispatch time, doc/MK_DESIGN.md "Program launch cost")"""
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))
                              for x0, y0, x1, y1 in rects_of(cores)])  # fmt: skip


def rects_of(cores) -> list:
    """[(x0, y0, x1, y1)] covering the cores exactly: row runs merged down while the run below is identical"""
    cores = sorted(set((int(x), int(y)) for x, y in cores), key=lambda c: (c[1], c[0]))
    runs, i = [], 0
    while i < len(cores):
        x0, y = cores[i]
        x1 = x0
        while i + 1 < len(cores) and cores[i + 1] == (x1 + 1, y):
            i += 1
            x1 += 1
        runs.append((x0, x1, y))
        i += 1
    open_, out = {}, []  # (x0, x1) -> [x0, y0, x1, y1] still extendable
    for x0, x1, y in runs:
        r = open_.get((x0, x1))
        if r is not None and r[3] == y - 1:
            r[3] = y
        else:
            if r is not None:
                out.append(tuple(r))
            open_[(x0, x1)] = [x0, y, x1, y]
    out += [tuple(r) for r in open_.values()]
    return sorted(out, key=lambda r: (r[1], r[0]))


PROBE_WORDS = 512  # per-core probe array (qmk::mark): legacy words 0-127 + 128 / 256 / 384 + i per RISC


# ---------------------------------------------------------------------------------------------------------------------
# reader placement
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class ReaderSet:
    """R = rpb readers per DRAM bank. Reader (bank b, j): logical core, its NoC (the weight streamer's). Rank order (the
    stream-K order of every matvec) = bank-major: rank = b * rpb + j.
    Placement "row" (default, measured best on the QB2, doc/MK_DESIGN.md): the bank's base core is the first logical
    column east of the bank's DRAM column on EVERY chip of the mesh (max over chips of the optimal NOC0 worker), extra
    readers along the base's row (+x). All weight streams on NOC0."""

    cores: list  # [(x, y)] in rank order
    banks: list  # bank per rank
    idx: list  # index in bank per rank
    nocs: list  # 0 / 1 per rank
    rpb: int
    rects: list  # [(x0, y0, x1, y1)] logical rectangles covering the readers (x broadcast targets)

    @property
    def n(self):
        return len(self.cores)


def optimal_per_chip(mesh) -> list:
    out = []
    for c in range(int(mesh.shape[1])):
        a = mesh.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0, ttnn.MeshCoordinate(0, c))
        items = a.items() if hasattr(a, "items") else enumerate(a)
        out.append({int(b): (int(v.x), int(v.y)) for b, v in items})
    return out


# QMK_RPB: matvec readers per DRAM bank for builders that do not pass rpb (the decode stack). Default 3 (24 readers per
# chip). 4 (32 readers) fits only at B <= 8: its reader rectangles leave 29 free cores, the GR glue needs 32 at B 16 / 32;
# it moves the AR lanes (far_stage.DEFAULT_LANES), needs a weight cache built at rpb 4 (variants 1 / 8) and
# QMK_MV_OUT_ALIGN=1 (CB_OUT NC-block overrun at nc > 1, fa830f81800).
DEFAULT_RPB = int(os.environ.get("QMK_RPB", "3"))


def place_readers(mesh, rpb: int = 3, mode: str = "row", noc1_every: int = 0) -> ReaderSet:
    g = mesh.compute_with_storage_grid_size()
    W, H = int(g.x), int(g.y)
    opts = optimal_per_chip(mesh)
    base = {b: (max(o[b][0] for o in opts), max(o[b][1] for o in opts)) for b in range(NBANKS)}
    taken, per_bank = set(), {}
    for b in range(NBANKS):
        bx, by = base[b]
        if mode == "row":
            cand = [(x, by) for x in range(bx, W)]
        elif mode == "col":
            cand = [(bx, by)] + [(bx + dx, by + dy) for dx in range(0, W - bx) for dy in (1, -1, 2, -2)]
        else:
            raise ValueError(mode)
        cells = []
        for c in cand:
            if len(cells) == rpb:
                break
            if 0 <= c[0] < W and 0 <= c[1] < H and c not in taken:
                taken.add(c)
                cells.append(c)
        if len(cells) < rpb:
            raise ValueError(f"reader placement: bank {b} has {len(cells)} free cells")
        per_bank[b] = cells
    cores, banks, idx, nocs = [], [], [], []
    for b in range(NBANKS):
        for j, c in enumerate(per_bank[b]):
            cores.append(c)
            banks.append(b)
            idx.append(j)
            nocs.append(1 if noc1_every and (j % noc1_every == noc1_every - 1) else 0)
    # broadcast rectangles: the column span of the west readers and of the east readers, all rows
    xs = sorted({x for x, _ in cores})
    groups, cur = [], [xs[0]]
    for x in xs[1:]:
        if x == cur[-1] + 1:
            cur.append(x)
        else:
            groups.append(cur)
            cur = [x]
    groups.append(cur)
    rects = [(gx[0], 0, gx[-1], H - 1) for gx in groups]
    return ReaderSet(cores=cores, banks=banks, idx=idx, nocs=nocs, rpb=rpb, rects=rects)


# ---------------------------------------------------------------------------------------------------------------------
# builder
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class Call:
    """one stage function call in the kernel of (role, risc)"""

    role: str
    risc: str  # "br" | "nc" | "tr"
    fn: str  # C++ function template name: fn<Consts>()
    consts: dict  # name -> int (emitted as static constexpr uint32_t)
    rt: object = None  # callable(chip, core) -> [int] (this call's runtime args on that core)
    ct: list = field(default_factory=list)  # compile-time args (TensorAccessorArgs) -> constexpr CT offset
    stage: object = None


class Stage:
    """A stage: setup(b) at add (declare roles / CBs / semaphores / tensors), calls(b) at build (after the builder's
    shared buffers exist) -> [Call]. headers: kernel headers to inline, paths relative to kernels/ (e.g.
    "stages/matvec.hpp"); kernels/mk/qmk_common.hpp always comes first."""

    name = "stage"
    headers: tuple = ()

    def setup(self, b: "MkBuilder"):
        pass

    def finalize(self, b: "MkBuilder"):
        """after every stage's setup, before the builder allocates its shared buffers"""

    def calls(self, b: "MkBuilder") -> list:
        return []

    def tensors(self) -> list:
        return []


class MkBuilder:
    def __init__(self, mesh, *, batch: int = 1, tile_rows: int | None = None, readers: ReaderSet | None = None,
                 rpb: int | None = None, probe: bool = False, ring_kb: int = 400, chunk_bytes: int = 16384,
                 max_tx: int = 16384, tiny: bool = False):  # fmt: skip
        self.mesh = mesh
        self.chips = int(mesh.shape[0]) * int(mesh.shape[1])
        self.batch = batch
        self.tr = tile_rows or (tiny_rows_for(batch) if tiny else tile_rows_for(batch))
        # rows of fp32 tiles that are packed from DST and unpacked back to DST (partials, accumulators): >= 16 (a
        # tiny fp32 tile unpacked to DST comes back with its second face misplaced). A [TR, 32] matmul result packs
        # into a [16, 32] tile (rows >= TR junk) and a [16, 32] DST tile packs into a [TR, 32] tile (first TR rows)
        self.ptr = max(self.tr, 16)
        self.readers = readers or place_readers(mesh, rpb or DEFAULT_RPB)
        self.ring_kb, self.chunk_bytes, self.max_tx = ring_kb, chunk_bytes, max_tx
        self.probe = probe
        g = mesh.compute_with_storage_grid_size()
        self.grid = (int(g.x), int(g.y))
        self.roles: dict = {}
        # guest roles: name -> host role. A guest's cores are a subset of its host's; its calls run inside the host's
        # kernels (stage order), each behind a per-core run flag (runtime arg): stages that run at different times
        # of the program (e.g. GDN, then the MoE router) share cores. Set before the guest's b.role() call.
        self.guest_of: dict = {}
        self.role_nocs: dict = {}
        self.cb_reqs: dict = {}  # key -> dict(idx, cores, dtype, rows, pages, tensor, fp32_dest)
        self.sem_reqs: dict = {}  # key -> dict(id, cores)
        self.sem_counts = defaultdict(int)
        self.stages: list = []
        self.extra_tensors: list = []
        self.state: dict = {}  # stage-shared bookkeeping (x epochs, inbox slots, rings ...)
        rd = self.readers
        self.role("readers", rd.cores, nocs=dict(zip(rd.cores, rd.nocs)))
        self.rect_cores = [(x, y) for x0, y0, x1, y1 in rd.rects for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
        self.built = False

    # ---- declarations ------------------------------------------------------------------------------------------
    def role(self, name: str, cores, nocs: dict | None = None):
        cores = [(int(x), int(y)) for x, y in cores]
        host = self.guest_of.get(name)
        if host is not None:
            if host not in self.roles:
                raise ValueError(f"guest role {name}: host role {host} not declared yet")
            if not set(cores) <= set(self.roles[host]):
                raise ValueError(f"guest role {name}: cores {sorted(set(cores) - set(self.roles[host]))} not in {host}")
            hn = self.role_nocs[host]
            if nocs and any(nocs.get(c, 0) != hn.get(c, 0) for c in cores):
                raise ValueError(f"guest role {name}: NoC assignment differs from host {host}")
            self.roles[name] = cores
            self.role_nocs[name] = {c: hn.get(c, 0) for c in cores}
            return cores
        for other, oc in self.roles.items():
            if other != name and other not in self.guest_of and set(oc) & set(cores):
                raise ValueError(f"role {name} overlaps role {other}: {sorted(set(oc) & set(cores))}")
        self.roles[name] = cores
        self.role_nocs[name] = nocs or {c: 0 for c in cores}
        return cores

    def rect_idle_cores(self, exclude=()) -> list:
        """the reader rectangles' cores that are not readers and in no role (yet): they only receive the x feeds
        (x_land), so a stage that runs between feeds (GDN) can use them. Column-major order."""
        busy = set(self.readers.cores) | {c for cs in self.roles.values() for c in cs} | {tuple(c) for c in exclude}
        return sorted({tuple(c) for c in self.rect_cores} - busy)

    def role_of(self, core):
        for n, cs in self.roles.items():
            if tuple(core) in cs:
                return n
        return None

    def noc_xy(self, core) -> tuple:
        w = self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(int(core[0]), int(core[1])))
        return int(w.x), int(w.y)

    def _free_index(self, table, cores, limit, what):
        cores = set(cores)
        for i in range(limit):
            if all(not (r["cores"] & cores) for r in table.values() if r["idx"] == i):
                return i
        raise ValueError(f"out of {what} indices")

    def cb(
        self,
        key,
        cores,
        dtype: str,
        pages: int,
        *,
        tile_rows: int = TILE,
        fp32_dest: bool = False,
        page_bytes: int | None = None,
        alias=None,
    ) -> int:
        """a program-local CB (same key -> same index, size = the largest request); page = one [tile_rows, 32] tile
        of dtype, or page_bytes (raw words).
        alias: CBs with the same alias key (and the same cores) share ONE L1 region (one CB descriptor, several
        indices): the caller guarantees their lifetimes do not overlap on any RISC of a core (each user leaves the
        region before the next one writes it). Region = the largest member, rounded up so every member's page divides
        it: a member's capacity is region / page >= its request (use counts, not fifo_size, for wrap logic)."""
        cores = set((int(x), int(y)) for x, y in cores)
        if key in self.cb_reqs:
            r = self.cb_reqs[key]
            if r["dtype"] != dtype or r["rows"] != tile_rows or r.get("tensor") is not None:
                raise ValueError(f"CB {key}: format mismatch")
            if not cores <= r["cores"]:
                raise ValueError(f"CB {key}: cores grow after the index was assigned")
            if r.get("alias") != alias:
                raise ValueError(f"CB {key}: alias mismatch")
            r["pages"] = max(r["pages"], pages)
            r["fp32_dest"] |= fp32_dest
            return r["idx"]
        idx = self._free_index(self.cb_reqs, cores, MAX_CB, "CB")
        self.cb_reqs[key] = dict(idx=idx, cores=cores, dtype=dtype, rows=tile_rows, pages=pages, tensor=None,
                                 fp32_dest=fp32_dest, page_bytes=page_bytes, alias=alias,
                                 stage=getattr(self, "_cur_stage", None))  # fmt: skip
        return idx

    def _alias_groups(self):
        """{alias key: [cb_reqs keys]} of the aliased static CBs (members must have identical core sets)"""
        groups = defaultdict(list)
        for k, r in self.cb_reqs.items():
            if r["tensor"] is None and r.get("alias") is not None:
                groups[r["alias"]].append(k)
        for a, ks in groups.items():
            cs = {frozenset(self.cb_reqs[k]["cores"]) for k in ks}
            if len(cs) != 1:
                raise ValueError(f"CB alias {a}: members on different core sets {ks}")
        return groups

    def _cb_page(self, r) -> int:
        return r.get("page_bytes") or tile_bytes(r["dtype"], r["rows"])

    def _alias_size(self, ks) -> int:
        """region bytes of an alias group: >= every member, a multiple of every member's page"""
        rs = [self.cb_reqs[k] for k in ks]
        step = math.lcm(*[self._cb_page(r) for r in rs])
        need = max(self._cb_page(r) * r["pages"] for r in rs)
        return -(-need // step) * step

    def cb_bytes(self, core) -> int:
        """static CB bytes on a core (aliased groups counted once)"""
        n, seen = 0, set()
        for k, r in self.cb_reqs.items():
            if r["tensor"] is not None or tuple(core) not in r["cores"]:
                continue
            a = r.get("alias")
            if a is None:
                n += self._cb_page(r) * r["pages"]
            elif a not in seen:
                seen.add(a)
                n += self._alias_size(self._alias_groups()[a])
        return n

    def cb_tensor(self, key, cores, dtype: str, tile_rows: int = TILE, fp32_dest: bool = False) -> int:
        """a CB backed by a sharded L1 tensor (bound at build: b.bind_cb(key, tensor)); its address is the tensor's,
        known to every core (remote writers address it directly)"""
        cores = set((int(x), int(y)) for x, y in cores)
        if key in self.cb_reqs:
            return self.cb_reqs[key]["idx"]
        idx = self._free_index(self.cb_reqs, cores, MAX_CB, "CB")
        self.cb_reqs[key] = dict(idx=idx, cores=cores, dtype=dtype, rows=tile_rows, pages=0, tensor="unbound",
                                 fp32_dest=fp32_dest)  # fmt: skip
        return idx

    def bind_cb(self, key, tensor):
        self.cb_reqs[key]["tensor"] = tensor

    def cb_index(self, key) -> int:
        return self.cb_reqs[key]["idx"]

    def sem(self, key, cores) -> int:
        cores = set((int(x), int(y)) for x, y in cores)
        if key in self.sem_reqs:
            r = self.sem_reqs[key]
            if not cores <= r["cores"]:
                raise ValueError(f"semaphore {key}: cores grow after the id was assigned")
            return r["idx"]
        idx = self._free_index(self.sem_reqs, cores, MAX_SEM, "semaphore")
        self.sem_reqs[key] = dict(idx=idx, cores=cores, stage=getattr(self, "_cur_stage", None))
        return idx

    def sem_add(self, key, core, n: int = 1) -> int:
        """n more increments will arrive at semaphore `key` on `core`; returns the cumulative count to wait for"""
        self.sem_counts[(key, tuple(core))] += n
        return self.sem_counts[(key, tuple(core))]

    def add(self, stage: Stage) -> Stage:
        if self.built:
            raise RuntimeError("add after build")
        stage.index = len(self.stages)
        self.stages.append(stage)
        self._cur_stage = getattr(stage, "name", type(stage).__name__)
        try:
            stage.setup(self)
        finally:
            self._cur_stage = None
        return stage

    # ---- shared buffers -----------------------------------------------------------------------------------------
    def l1_sharded(self, cores, shard_shape, dtype: str, tile_rows: int | None = None, layout=None):
        """a persistent L1 tensor with one shard [shard_shape] per core (same address on every core), replicated over
        the mesh. Rows-major core order = the order of `cores` as given."""
        cores = [(int(x), int(y)) for x, y in cores]
        n = len(cores)
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cores])
        spec = ttnn.ShardSpec(grid, list(shard_shape), ttnn.ShardOrientation.ROW_MAJOR)
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
        lay = layout or (ttnn.ROW_MAJOR_LAYOUT if dtype == "u32" else ttnn.TILE_LAYOUT)
        shape = [n * shard_shape[0], shard_shape[1]]
        kw = {}
        if lay == ttnn.TILE_LAYOUT and tile_rows is not None:
            kw["tile"] = ttnn.Tile([tile_rows, TILE])
        torch_dt = torch.int32 if dtype == "u32" else torch.float32
        host = torch.zeros(shape, dtype=torch_dt)
        # tilize on the host: a device tilize allocates a row-major L1 temporary of the same size first (L1 allocates
        # top-down), leaving a hole of the tensor's size above it
        h = ttnn.from_torch(
            host, dtype=DTYPES[dtype], layout=lay, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh), **kw
        )
        t = ttnn.to_device(h, self.mesh, memory_config=mc)
        self.extra_tensors.append(t)
        return t

    # ---- build ----------------------------------------------------------------------------------------------------
    def build(self) -> "MkProgram":
        self.kstats = dict(kernels=0, ranges=0, rt_words=0, rt_max_core=0, src_kb=0.0)  # _kernels fills it (chip 0)
        for s in self.stages:
            s.finalize(self)
        for fn in self.state.get("pre_build", []):
            fn(self)
        probe_t = None
        all_cores = sorted({c for cs in self.roles.values() for c in cs})
        if any(h in self.guest_of for h in self.guest_of.values()):
            raise ValueError("guest roles: a host may not itself be a guest")
        if self.probe:
            probe_t = self.l1_sharded(all_cores, [1, PROBE_WORDS], "u32")
        self._fit_rings()
        calls = []
        for s in self.stages:
            for c in s.calls(self):
                c.stage = s
                c.guest = None
                if c.role in self.guest_of:  # run inside the host's kernel, gated per core
                    c.guest, c.role = c.role, self.guest_of[c.role]
                calls.append(c)
        # per (role, risc): ordered calls
        by = defaultdict(list)
        for c in calls:
            by[(c.role, c.risc)].append(c)
        progs = []
        for chip in range(self.chips):
            kernels = []
            for (role, risc), cl in by.items():
                kernels += self._kernels(role, risc, cl, chip, probe_t)
            cbs = self._cb_descriptors()
            sems = [ttnn.SemaphoreDescriptor(id=r["idx"], core_ranges=crs(r["cores"]), initial_value=0)
                    for r in self.sem_reqs.values()]  # fmt: skip
            if chip == 0:  # launch cost drivers (tests/time_mk_boundary.py: ~2 us + ~0.075 us per kernel x core range)
                self.dispatch_stats = dict(
                    kernels=len(kernels),
                    kernel_ranges=sum(len(k.core_ranges.ranges()) for k in kernels),
                    cbs=len(cbs), cb_ranges=sum(len(c.core_ranges.ranges()) for c in cbs),
                    sems=len(sems), sem_ranges=sum(len(x.core_ranges.ranges()) for x in sems), cores=len(all_cores),
                    role_rects={n: len(rects_of(cs)) for n, cs in self.roles.items()})  # fmt: skip
                if os.environ.get("QMK_DISPATCH_STATS"):
                    print(f"QMK_DISPATCH_STATS {self.dispatch_stats}", flush=True)
            progs.append(ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        mpd = ttnn.MeshProgramDescriptor()
        for chip, p in enumerate(progs):
            m = ttnn.MeshCoordinate(chip // int(self.mesh.shape[1]), chip % int(self.mesh.shape[1]))
            mpd[ttnn.MeshCoordinateRange(m, m)] = p
        io = []
        seen = set()
        for t in [t for s in self.stages for t in s.tensors()] + self.extra_tensors + \
                [r["tensor"] for r in self.cb_reqs.values() if r["tensor"] is not None]:  # fmt: skip
            if id(t) not in seen:
                seen.add(id(t))
                io.append(t)
        self._calls = calls
        self._check_l1_overlap(io + [t for t in self.extra_tensors if id(t) not in seen])
        self.built = True
        self.sources = {k: self._source(k[0], k[1], v, probe_t) for k, v in by.items()}
        return MkProgram(self, mpd, io, probe_t, all_cores)

    # ---- per-core L1 / role audit ---------------------------------------------------------------------------------
    @staticmethod
    def _l1_span(t):
        """(cores, address, bytes per shard) of a sharded L1 tensor (or an arena view), else None"""
        if hasattr(t, "shard_bytes") and hasattr(t, "arena"):  # layer.ArenaView
            return frozenset(t.cores), int(t.buffer_address()), int(t.shard_bytes())
        mc = t.memory_config()
        if mc.buffer_type != ttnn.BufferType.L1 or mc.shard_spec is None:
            return None
        cores = frozenset((x, y) for r in mc.shard_spec.grid.ranges() for x in range(r.start.x, r.end.x + 1)
                          for y in range(r.start.y, r.end.y + 1))  # fmt: skip
        h, w = (int(v) for v in mc.shard_spec.shape)
        if t.layout == ttnn.TILE_LAYOUT:
            th, tw = (int(v) for v in t.tile.tile_shape)
            nb = -(-h // th) * -(-w // tw) * int(t.tile.get_tile_size(t.dtype))
        else:
            nb = h * w * int(t.element_size())
        return cores, int(t.buffer_address()), nb

    def _check_l1_overlap(self, tensors):
        """no two different L1 tensors of the program (or of the live programs in extra_tensors) share bytes on a core
        both are on (the same buffer twice, e.g. a shared result buffer, is one span). Arena bases are skipped: their
        views are the program's tensors. Views of an arena not allocated yet (build_programs pass 1: they address a
        64 B placeholder) have no real bytes: not checked, and the program may not run (MkProgram.run raises)."""
        views = [t for t in tensors if hasattr(t, "arena") and hasattr(t, "shard_bytes")]
        bases = {id(t.arena.base()) for t in views}
        self.arena_placeholder = any(t.arena.t is None for t in views)
        spans, seen = [], set()
        for t in tensors:
            if id(t) in bases or (hasattr(t, "arena") and hasattr(t, "shard_bytes") and t.arena.t is None):
                continue
            try:
                sp = self._l1_span(t)
            except Exception:  # noqa: BLE001  (a tensor without a readable spec: not checked)
                continue
            if sp is None or sp in seen:
                continue
            seen.add(sp)
            spans.append(sp)
        spans.sort(key=lambda s: s[1])
        for i, (ca, a, na) in enumerate(spans):
            for cb_, b_, nb_ in spans[i + 1 :]:
                if b_ >= a + na:
                    break
                both = ca & cb_
                if both:
                    raise ValueError(f"L1 tensors overlap on {len(both)} cores (e.g. {sorted(both)[:4]}): "
                                     f"[{a}, {a + na}) and [{b_}, {b_ + nb_})")  # fmt: skip
        self.l1_spans = spans

    def core_report(self, core) -> str:
        """what a core holds in this program: roles, the stage calls per RISC, static CBs, semaphores, L1 tensors"""
        core = tuple(core)
        roles = [n for n, cs in self.roles.items() if core in cs]
        calls = sorted({(c.risc, getattr(c.stage, "name", "?"), c.guest or "") for c in getattr(self, "_calls", [])
                        if c.role in roles or (c.guest and core in self.roles.get(c.guest, ()))})  # fmt: skip
        cbs = [(k, r["idx"], r.get("stage"), self._cb_page(r) * r["pages"] if r["tensor"] is None else "tensor")
               for k, r in self.cb_reqs.items() if core in r["cores"]]  # fmt: skip
        sems = [(k, r["idx"], r.get("stage")) for k, r in self.sem_reqs.items() if core in r["cores"]]
        l1 = [(a, n) for cs, a, n in getattr(self, "l1_spans", []) if core in cs]
        return (f"core {core}: roles {roles}; calls {calls}; CBs {cbs} ({self.cb_bytes(core)} B static); "
                f"sems {sems}; L1 tensors (addr, bytes) {sorted(l1)}")  # fmt: skip

    def _l1_base(self) -> int:
        try:
            return int(ttnn._ttnn.device.GetAllocatorBaseAddress(self.mesh, ttnn.BufferType.L1))
        except Exception:  # noqa: BLE001  (binding moved: the measured Blackhole value)
            return 47040

    def _fit_rings(self):
        """shrink the weight rings (keys ("ring", dtype)) so every core's static CB region ends below the lowest L1
        tensor address (the L1 allocator is lockstep over all cores, so that address holds on every core); stages read
        the final ring pages in calls()"""
        rings = {k: r for k, r in self.cb_reqs.items() if isinstance(k, tuple) and k and k[0] == "ring"}
        if not rings:
            return
        addrs = [t.buffer_address() for t in self.extra_tensors]
        addrs += [r["tensor"].buffer_address() for r in self.cb_reqs.values()
                  if r["tensor"] is not None and not isinstance(r["tensor"], str)]  # fmt: skip
        if not addrs:
            return
        top = min(addrs) - 1024  # margin
        ring_cores = set().union(*(r["cores"] for r in rings.values()))
        ring_bytes = {c: sum(tile_bytes(r["dtype"]) * r["pages"] for r in rings.values() if c in r["cores"])
                      for c in ring_cores}  # fmt: skip
        avail = top - self._l1_base() - max(self.cb_bytes(c) - ring_bytes[c] for c in ring_cores)
        want = sum(tile_bytes(r["dtype"]) * r["pages"] for r in rings.values())
        if want <= avail:
            return
        scale = avail / want
        for k, r in rings.items():
            tb = tile_bytes(r["dtype"])
            floor = 3 * max(1, self.chunk_bytes // tb)
            r["pages"] = max(floor, int(r["pages"] * scale))
        self.ring_fit = {k[1]: r["pages"] * tile_bytes(r["dtype"]) for k, r in rings.items()}

    def _cb_descriptors(self):
        out = []
        groups = self._alias_groups()
        for a, ks in groups.items():  # one descriptor per alias group: every member's index on one region
            fmts = []
            for k in ks:
                r = self.cb_reqs[k]
                fmt = ttnn.CBFormatDescriptor(buffer_index=r["idx"], data_format=DTYPES[r["dtype"]],
                                              page_size=self._cb_page(r))  # fmt: skip
                if r["rows"] != TILE and not r.get("page_bytes"):
                    fmt.tile = ttnn.TileDescriptor(ttnn.Tile([r["rows"], TILE]))
                fmts.append(fmt)
            out.append(ttnn.CBDescriptor(total_size=self._alias_size(ks), core_ranges=crs(self.cb_reqs[ks[0]]["cores"]),
                                         format_descriptors=fmts))  # fmt: skip
        for key, r in self.cb_reqs.items():
            if r["tensor"] is None and r.get("alias") is not None:
                continue
            dt = DTYPES[r["dtype"]]
            if r["tensor"] is not None:
                if isinstance(r["tensor"], str):
                    raise ValueError(f"CB {key} not bound to a tensor")
                d = ttnn.cb_descriptor_from_sharded_tensor(r["idx"], r["tensor"])
                out.append(d)
                continue
            page = r.get("page_bytes") or tile_bytes(r["dtype"], r["rows"])
            fmt = ttnn.CBFormatDescriptor(buffer_index=r["idx"], data_format=dt, page_size=page)
            if r["rows"] != TILE and not r.get("page_bytes"):
                fmt.tile = ttnn.TileDescriptor(ttnn.Tile([r["rows"], TILE]))
            out.append(ttnn.CBDescriptor(total_size=page * r["pages"], core_ranges=crs(r["cores"]),
                                         format_descriptors=[fmt]))  # fmt: skip
        return out

    def _layout(self, cl, cores, chip):
        """per call: RT offset, CT offset; per core: the runtime arg array"""
        rt_off, ct_off, ct_all = [], [], []
        per_core = {c: [] for c in cores}
        n = 0
        for c in cl:
            guest = getattr(c, "guest", None)
            if guest is None:
                rows = {core: [int(v) for v in (c.rt(chip, core) if c.rt else [])] for core in cores}
                width = max(len(v) for v in rows.values())
                rt_off.append(n)
            else:  # [run flag, the call's args] on the guest's cores, [0] elsewhere; the call's args after the flag
                g_rows = {
                    core: [1] + [int(v) for v in (c.rt(chip, core) if c.rt else [])] for core in self.roles[guest]
                }
                width = max(len(v) for v in g_rows.values())  # from the guest's cores even if `cores` has none
                rows = {core: g_rows.get(core, [0]) for core in cores}
                rt_off.append(n + 1)
            for core in cores:
                per_core[core] += rows[core] + [0] * (width - len(rows[core]))
            n += width
            ct_off.append(len(ct_all))
            ct_all += [int(v) for v in c.ct]
        return rt_off, ct_off, ct_all, per_core

    def _source(self, role, risc, cl, probe_t, rt_off=None, ct_off=None):
        if rt_off is None:
            rt_off, ct_off, _, _ = self._layout(cl, self.roles[role][:1], 0)
        lines = ["// generated by tt/mk/builder.py: role %s, RISC %s" % (role, risc), "#include <cstdint>"]
        if probe_t is not None:
            lines.append(f"#define QMK_PROBE_ADDR {int(probe_t.buffer_address())}u")
        if risc == "tr":
            lines += ['#include "api/compute/common.h"', '#include "api/compute/compute_kernel_api.h"',
                      '#include "api/compute/compute_kernel_hw_startup.h"', '#include "api/compute/matmul.h"',
                      '#include "api/compute/pack.h"', '#include "api/compute/reconfig_data_format.h"',
                      '#include "api/compute/tile_move_copy.h"', '#include "api/compute/eltwise_binary_sfpu.h"',
                      '#include "api/compute/eltwise_unary/eltwise_unary.h"',
                      '#include "api/compute/sfpu_binary_bcast.h"', '#include "api/compute/cb_api.h"']  # fmt: skip
        else:
            lines += ['#include "api/dataflow/dataflow_api.h"']
        headers = ["mk/qmk_common.hpp", "compat/pin_compute.hpp"]  # compat: TRISC-only, empty on newer tt-metal
        for c in cl:
            for h in c.stage.headers:
                if h not in headers:
                    headers.append(h)
        for h in headers:
            lines.append(_inline_header(h))
        body = []
        for i, (c, ro, co) in enumerate(zip(cl, rt_off, ct_off)):
            sname = f"S{c.stage.index}_{c.fn}_{i}"
            consts = dict(c.consts)
            consts["RT"] = ro
            consts["CT"] = co
            consts.setdefault("MARK", c.stage.index)
            lines.append(f"struct {sname} {{")
            for k, v in consts.items():
                lines.append(f"    static constexpr uint32_t {k} = {int(v)}u;")
            lines.append("};")
            if getattr(c, "guest", None) is not None:  # guest role call: its run flag precedes its args
                body.append(f"    if (get_arg_val<uint32_t>({ro - 1})) {{ {c.fn}<{sname}>(); }}")
            else:
                body.append(f"    {c.fn}<{sname}>();")
        pro, epi = self._prologue(role, risc, cl)
        lines.append("void kernel_main() {")
        lines += pro + body + epi
        lines.append("}")
        return "\n".join(lines) + "\n"

    def _prologue(self, role, risc, cl):
        pro, epi = ["    qmk::probe_id();"], []
        if risc == "br" and any(c.fn in STREAMERS for c in cl):
            pro.append("    qmk::stream_init();")
            epi.append("    qmk::stream_end(get_noc_addr_from_bank_id<true>(0, 0));")
        if risc in ("br", "nc"):
            # nothing of this launch may land after it ends (the next launch re-initialises the semaphores)
            epi += ["    noc_async_write_barrier();", "    noc_async_atomic_barrier();"]
        if risc == "tr":
            first = cl[0].consts
            a, b_, o = first.get("HW_A", 0), first.get("HW_B", 0), first.get("HW_OUT", 0)
            pro.append(f"    compute_kernel_hw_startup<SrcOrder::Reverse>({a}, {b_}, {o});")
        return pro, epi

    def _kernels(self, role, risc, cl, chip, probe_t):
        cores = self.roles[role]
        rt_off, ct_off, ct_all, per_core = self._layout(cl, cores, chip)
        src = self._source(role, risc, cl, probe_t, rt_off, ct_off)
        out = []
        if risc == "tr":
            # roles in state["dst_full_sync"] (e.g. GDN: 8 fp32 DST tiles) run with DST full sync
            cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                              fp32_dest_acc_en=True,
                                              dst_full_sync_en=role in self.state.get("dst_full_sync", ()))  # fmt: skip
            modes = [ttnn.UnpackToDestMode.Default] * MAX_CB
            for r in self.cb_reqs.values():  # this role's CBs only: indices are per core, other roles reuse them
                if r["fp32_dest"] and set(r["cores"]) & set(cores):
                    modes[r["idx"]] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cc.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
            groups = [(cores, cc)]
        else:
            groups = []
            for noc in (0, 1):
                gc = [c for c in cores if (self.role_nocs[role].get(c, 0) == noc) == (risc == "br")]
                if not gc:
                    continue
                cfg = ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0
                    if risc == "br"
                    else ttnn.DataMovementProcessor.RISCV_1,
                    noc=ttnn.NOC.NOC_0 if noc == 0 else ttnn.NOC.NOC_1,
                )
                groups.append((gc, cfg))
        for gc, cfg in groups:
            rta = ttnn.RuntimeArgs()
            for x, y in gc:
                rta[x][y] = per_core[(x, y)]
            out.append(ttnn.KernelDescriptor(kernel_source=src, source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                                             core_ranges=crs(gc), compile_time_args=ct_all, runtime_args=rta,
                                             config=cfg))  # fmt: skip
        if chip == 0:  # dispatch payload per program (tests/test_decode_stack --gaps prints it next to the gap)
            ks = self.kstats
            ks["kernels"] += len(groups)
            ks["ranges"] += sum(len(rects_of(gc)) for gc, _ in groups)
            ks["rt_words"] += sum(len(per_core[c]) for gc, _ in groups for c in gc)
            ks["rt_max_core"] = max([ks["rt_max_core"]] + [len(per_core[c]) for gc, _ in groups for c in gc])
            ks["src_kb"] += len(src) / 1024
        return out


_HDR_CACHE: dict = {}


def _inline_header(name: str) -> str:
    """kernels/<name>, include-guarded, with its model-folder includes inlined recursively (tt/mk/ksrc.py): the
    generated source never reaches the live tree through the JIT include path"""
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.ksrc import inline_header

    return inline_header(os.path.join(KDIR, name))


class MkProgram:
    """a built program: run() launches it (one generic_op over the mesh)"""

    def __init__(self, b: MkBuilder, mpd, io, probe_t, cores):
        self.b, self.mpd, self.io, self.probe_t, self.cores = b, mpd, io, probe_t, cores

    def run(self):
        if getattr(self.b, "arena_placeholder", False):
            raise RuntimeError("a program built against the L1 arena's placeholder (build_programs pass 1) never runs")
        if getattr(self, "_cb_dirty", False):  # restore_l1 with QWEN4_RESTORE_LAZY_CB=1: rebind before any launch
            self.rebind_cbs()
        ttnn.generic_op(self.io, self.mpd)

    def rebind_cbs(self):
        """rebuild the CB descriptors from the builder (its cb_reqs hold the current tensors) into a fresh
        MeshProgramDescriptor (the descriptors of CBs on sharded tensors hold the tensor's buffer)"""
        b = self.b
        cbs = b._cb_descriptors()
        mpd = ttnn.MeshProgramDescriptor()
        for chip in range(b.chips):
            m = ttnn.MeshCoordinate(chip // int(b.mesh.shape[1]), chip % int(b.mesh.shape[1]))
            rng = ttnn.MeshCoordinateRange(m, m)
            pd = self.mpd[rng]
            pd.cbs = cbs
            mpd[rng] = pd
        self.mpd = mpd
        self._cb_dirty = False

    @staticmethod
    def mark_word(risc: str, i: int) -> int:
        """probe word of qmk::mark(i) (i < 128, e.g. a stage index) on risc "br" / "nc" / "tr" (TRISC pack thread)"""
        assert 0 <= i < 128, i
        return {"br": 128, "nc": 256, "tr": 384}[risc] + i

    def marks(self):
        """{chip: {logical core: int64 tensor[PROBE_WORDS]}} of the probe array (legacy: BRISC 0-31, NCRISC 32-63,
        TRISC 64-95 for marks < 32; every mark at mark_word(risc, i)), keyed by the NoC id each core wrote into word
        127"""
        if self.probe_t is None:
            return None
        noc = {self.b.noc_xy(c): c for c in self.cores}
        out = {}
        for chip, t in enumerate(ttnn.get_device_tensors(self.probe_t)):
            a = ttnn.to_torch(t).reshape(-1, PROBE_WORDS).to(torch.int64) & 0xFFFFFFFF
            rows = {}
            for i in range(a.shape[0]):
                ident = int(a[i, 127])
                rows[noc.get((ident >> 16, ident & 0xFFFF), ("?", i))] = a[i]
            out[chip] = rows
        return out
