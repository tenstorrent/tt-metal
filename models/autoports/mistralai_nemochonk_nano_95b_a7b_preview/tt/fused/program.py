"""Builder of one fused program per block per chip, on ttnn.generic_op + MeshProgramDescriptor.

A *role* is a set of cores running the same kernel source (compiled for NCRISC, BRISC and TRISC); a role may have
*variants* (core subsets with different compile-time args or NoC assignment, e.g. streamers reading on NOC0 vs NOC1).
CBs and semaphores are allocated by name from the program's pools; per-core runtime args are tables the stage
authors fill per chip (TP slices, fabric connections). README.md states the conventions.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable

import ttnn

# absolute, so a device job can run from a snapshot worktree (tools/snapjob.sh) while this tree is edited
KERNEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
MAX_CB = 32  # custom_mm and most compute APIs take CB ids 0..31
NUM_CB = 64  # CB ids on Blackhole (ids >= MAX_CB: no compute API use; landing padding)
CB_ALIGN = 64  # static CB address alignment (tt-metal allocate_dfb: the DRAM alignment)
_CB_BASE = {}


def cb_base(mesh) -> int:
    """Address of the first static CB of a program (the allocator's L1 base: no persistent L1 in this process)."""
    key = id(mesh)
    if key not in _CB_BASE:
        from ttnn._ttnn import reports

        _CB_BASE[key] = int(reports.get_device_info(mesh).address_at_first_l1_cb_buffer)
    return _CB_BASE[key]
MAX_SEM = 16  # NUM_SEMAPHORES per core
TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.float32: 4096, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576, ttnn.uint32: 4096}
NO_SEM = 0xFFFFFFFF
CB_ADDR_FLAG = 0x80000000


def cb_addr(cb_id: int, offset: int = 0) -> int:
    """An address field naming offset `offset` of CB `cb_id` (resolved on the producer core, kernels resolve_addr)."""
    assert 0 <= cb_id < 64 and 0 <= offset < (1 << 24)
    return CB_ADDR_FLAG | (cb_id << 24) | offset


def tile_bytes(dtype, rows: int = 32) -> int:
    """Bytes of one [rows, 32] tile (tiny tiles for bf16/fp32 only)."""
    if rows == 32:
        return TILE_BYTES[dtype]
    elem = {ttnn.bfloat16: 2, ttnn.float32: 4}[dtype]
    return rows * 32 * elem


def rects(cores):
    """Cover a core set with few rectangles: runs along each row, then equal runs of consecutive rows merged.
    The dispatcher writes kernel binaries and common args once per range, so this sets program launch time
    (measured: 32 streamers as 32 single-core ranges cost ~10 us more per program than 16)."""
    pts = sorted({(c.x, c.y) for c in cores}, key=lambda p: (p[1], p[0]))
    runs = []  # (x0, x1, y)
    for x, y in pts:
        if runs and runs[-1][2] == y and runs[-1][1] == x - 1:
            runs[-1] = (runs[-1][0], x, y)
        else:
            runs.append((x, x, y))
    out = []  # [x0, x1, y0, y1]
    for x0, x1, y in runs:
        for r in out:
            if r[0] == x0 and r[1] == x1 and r[3] == y - 1:
                r[3] = y
                break
        else:
            out.append([x0, x1, y, y])
    return out


def crs(cores) -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1)) for x0, x1, y0, y1 in rects(cores)]
    )


def bbox(cores) -> ttnn.CoreRangeSet:
    xs = [c.x for c in cores]
    ys = [c.y for c in cores]
    return ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(min(xs), min(ys)), ttnn.CoreCoord(max(xs), max(ys)))]
    )


@dataclass
class CB:
    id: int
    name: str
    cores: list
    page: int
    pages: int
    dtype: object
    tile: tuple
    tensor: object = None  # tensor-backed CB (address = tensor's)
    landing: bool = False  # program landing: allocated first, on every kernel core of the program (FusedProgram.landing)
    pad_id: int = -1  # landing: CB id of its padding copy on the program's other kernel cores (>= MAX_CB)
    offset: int = 0  # tensor-backed: byte offset into the tensor's shard (resident.Shadow.backing)

    def descriptor(self, chip_tensor=None):
        tile = ttnn.TileDescriptor(self.tile[0], self.tile[1], False)
        if self.tensor is not None:
            d = ttnn.cb_descriptor_from_sharded_tensor(self.id, chip_tensor if chip_tensor is not None else self.tensor)
            d.core_ranges = crs(self.cores)
            d.total_size = self.page * self.pages
            if self.offset:
                d.address_offset = self.offset
            d.format_descriptors = [
                ttnn.CBFormatDescriptor(buffer_index=self.id, data_format=self.dtype, page_size=self.page, tile=tile)
            ]
            return d
        return ttnn.CBDescriptor(
            total_size=self.page * self.pages,
            core_ranges=crs(self.cores),
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=self.id, data_format=self.dtype, page_size=self.page, tile=tile)
            ],
        )


@dataclass
class Variant:
    cores: list
    named: dict = field(default_factory=dict)  # extra named compile-time args (all RISCs)
    ncrisc_noc: object = None  # NOC of NCRISC (default NOC_0); BRISC gets the other one
    defines: list = field(default_factory=list)


@dataclass
class Role:
    name: str
    source: str
    named: dict
    variants: list
    fidelity: object = ttnn.MathFidelity.LoFi
    fp32_dest: bool = True
    approx: bool = False
    dst_full_sync: bool = False
    unpack_fp32_cbs: tuple = ()
    defines: list = field(default_factory=list)
    # common runtime args per RISC ("ncrisc"/"brisc"/"trisc"): list, or callable(chip) -> list
    common: dict = field(default_factory=dict)
    # per-core runtime args per RISC: callable(chip, core) -> list
    per_core: dict = field(default_factory=dict)
    # fabric(chip, seed_descriptor) -> {risc: {(x, y): [args]}}: fabric connections (ttnn.setup_fabric_connection
    # on the seed, which holds the program's semaphores and CBs); the args are appended to the per-core args
    fabric: Callable | None = None

    @property
    def cores(self):
        return [c for v in self.variants for c in v.cores]


class FusedProgram:
    """One program per chip of the mesh. Build with roles/CBs/semaphores, then `descriptor()` / `run()`."""

    def __init__(self, mesh, name: str):
        self.mesh = mesh
        self.name = name
        self.roles: list[Role] = []
        self.cbs: dict[str, CB] = {}
        self.sems: dict[str, tuple] = {}  # name -> (id, cores, initial)
        self.trace_tensor = None
        self.trace_cores = None
        self.trace_slot = 0  # word offset per core into a shared step trace (StepTrace)
        self.io_tensors: list = []
        self._land_end = 0  # bytes of landing CBs so far (from the CB base)
        self._local = {}  # name -> (core, bytes): one-core landings, after the program-wide ones (local_landing)
        self._local_frozen = False  # a local landing's address was resolved: no program-wide landing may follow
        self._next_cb = 0
        self._next_sem = 0
        self.chips = [ttnn.MeshCoordinate(0, c) for c in range(mesh.shape[1])]

    # ------------------------------------------------------------------ resources
    def local_landing(self, name, core, nbytes):
        """A landing on one core only (a staging buffer only that core reads, written by same-chip producers): a
        static CB on `core` emitted right after the program-wide landings, so it costs L1 on that core only. Its
        address (landing_addr) = CB base + all program-wide landings + the local landings declared before it on the
        same core; resolve it once every program-wide landing is declared (later ones raise)."""
        if name in self._local or name in self.cbs:
            raise ValueError(f"landing {name} declared twice")
        self._local[name] = (core, -(-nbytes // CB_ALIGN) * CB_ALIGN)
        return name

    def landing_addr(self, name):
        self._local_frozen = True
        core, _ = self._local[name]
        off = 0
        for n, (c, nb) in self._local.items():
            if n == name:
                break
            if (c.x, c.y) == (core.x, core.y):
                off += nb
        return cb_base(self.mesh) + self._land_end + off

    def landing(self, name, dtype, pages, tile=(32, 32), page=None, consumers=()):
        """A program-local landing: static CBs emitted before every other CB of the program, covering every kernel
        core, so its address is the CB base plus the landings declared before it (the same on every core, known on
        the host: remote writers get it as an argument like a resident's). It holds data produced and consumed
        inside this program (L1 contract: no resident needed); a multicast over a rectangle may hit any kernel core.
        `consumers`: cores that read it as a CB (id < MAX_CB, returned); the program's other kernel cores get a
        padding CB of the same size with an id >= MAX_CB (stage roles use all 32 compute ids).
        Returns (cb_id or None, address)."""
        if name in self.cbs:
            raise ValueError(f"CB {name} allocated twice")
        page = page if page is not None else tile_bytes(dtype, tile[0])
        size = page * pages
        if self._local_frozen:
            raise ValueError(f"landing {name}: program-wide landings must be declared before a local landing's "
                             "address is resolved")
        addr = cb_base(self.mesh) + self._land_end
        self._land_end += -(-size // CB_ALIGN) * CB_ALIGN
        nland = sum(1 for c in self.cbs.values() if c.landing)
        cb_id = -1
        if consumers:
            mine = {(c.x, c.y) for c in consumers}
            used = {i for o in self.cbs.values() if mine & {(c.x, c.y) for c in o.cores} for i in (o.id, o.pad_id)}
            cb_id = next(i for i in range(MAX_CB - 1, -1, -1) if i not in used)
        self.cbs[name] = CB(cb_id, name, list(consumers), page, pages, dtype, tile, None, landing=True,
                            pad_id=NUM_CB - 1 - nland)
        return (cb_id if consumers else None), addr

    def cb(self, name, cores, dtype, pages, tile=(32, 32), page=None, tensor=None, cb_id=None) -> int:
        if name in self.cbs:
            raise ValueError(f"CB {name} allocated twice")
        if cb_id is None:  # lowest id free on every core of this set (disjoint core sets reuse ids)
            mine = {(c.x, c.y) for c in cores}
            used = set()
            for other in self.cbs.values():
                if mine & {(c.x, c.y) for c in other.cores}:
                    used.update(getattr(other, "ids", ()) or (other.id,))
            cb_id = next(i for i in range(MAX_CB + 1) if i not in used)
        else:
            mine = {(c.x, c.y) for c in cores}
            for other in self.cbs.values():
                if cb_id in (getattr(other, "ids", ()) or (other.id,)) and mine & {(c.x, c.y) for c in other.cores}:
                    raise ValueError(f"CB id {cb_id} of {name} clashes with {other.name} on shared cores")
        if cb_id >= MAX_CB:
            raise ValueError(f"out of CB ids ({MAX_CB}); reuse ids by stage lifetime")
        page = page if page is not None else tile_bytes(dtype, tile[0])
        self.cbs[name] = CB(cb_id, name, list(cores), page, pages, dtype, tile, tensor)
        if tensor is not None:
            self.io_tensors.append(tensor)
        return cb_id

    def sem(self, name, cores, initial=0) -> int:
        if name in self.sems:
            raise ValueError(f"semaphore {name} allocated twice")
        # lowest id free on every core of this set (semaphore addresses are id-indexed and the same on every core;
        # a sender only targets cores of the semaphore's own set, so disjoint sets may share ids). Fabric
        # connections add theirs the same way (find_available_semaphore_id).
        mine = {(c.x, c.y) for c in cores}
        used = {sid for sid, cs, _ in self.sems.values() if mine & {(c.x, c.y) for c in cs}}
        sid = next((i for i in range(MAX_SEM) if i not in used), None)
        if sid is None:
            raise ValueError(f"semaphore {name}: all {MAX_SEM} ids in use on its cores")
        self._next_sem = max(self._next_sem, sid + 1)
        self.sems[name] = (sid, list(cores), initial)
        return sid

    def add_role(self, role: Role) -> Role:
        mine = {(c.x, c.y) for c in role.cores}
        for r in self.roles:
            clash = mine & {(c.x, c.y) for c in r.cores}
            if clash:
                raise ValueError(f"roles {role.name} and {r.name} share cores {sorted(clash)}")
        self.roles.append(role)
        return role

    def enable_trace(self, shared=None):
        """Per-core stage timestamps: an L1 tensor sharded over every core of the program (ncf::Tracer).
        shared=(StepTrace, k): slot k of one grid-wide tensor shared by the programs of a decode step."""
        if shared is not None:
            st, k = shared
            from .kernels_layout import TRACE_WORDS_PER_CORE

            self.trace_tensor, self.trace_cores = st.tensor, st.cores
            self.trace_slot = k * TRACE_WORDS_PER_CORE
            self.io_tensors.append(st.tensor)
            return
        cores = [c for r in self.roles for c in r.cores]
        # shard k sits on the k-th core of the CoreRangeSet (ranges in order, each row-major), not in role order
        self.trace_cores = list(ttnn.corerange_to_cores(crs(cores), None, True))
        from .kernels_layout import TRACE_WORDS_PER_CORE

        shard = ttnn.ShardSpec(crs(cores), [1, TRACE_WORDS_PER_CORE], ttnn.ShardOrientation.ROW_MAJOR)
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
        self.trace_tensor = ttnn.allocate_tensor_on_device(
            ttnn.Shape([len(cores), TRACE_WORDS_PER_CORE]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, mc
        )
        self.io_tensors.append(self.trace_tensor)

    def footprint(self, chip=None) -> dict:  # noqa: D401
        """What the dispatcher writes for one launch (per chip): kernels (3 per variant), core ranges over all
        kernels, per-core runtime-arg words (all cores, RISCs), common words, CBs, semaphores, cores."""
        chip = chip if chip is not None else self.chips[0]
        k = ranges = rt = com = 0
        for role in self.roles:
            for v in role.variants:
                nr = len(rects(v.cores))
                k += 3
                ranges += 3 * nr
                for risc in ("ncrisc", "brisc", "trisc"):
                    fn = role.per_core.get(risc)
                    if fn is not None:
                        rt += sum(len(fn(chip, c)) for c in v.cores)
                    cv = role.common.get(risc, [])
                    com += len(cv(chip) if callable(cv) else cv)
        cores = {(c.x, c.y) for r in self.roles for c in r.cores}
        return dict(kernels=k, ranges=ranges, rt_words=rt, common_words=com, cbs=len(self.cbs), sems=len(self.sems),
                    cores=len(cores))

    # ------------------------------------------------------------------ descriptors
    def _kernels(self, chip, role: Role, variant: Variant, extra=None):
        cores = crs(variant.cores)
        named = dict(role.named)
        named.update(variant.named)
        named["trace_addr"] = (self.trace_tensor.buffer_address() + 4 * self.trace_slot
                               if self.trace_tensor is not None else 0)
        named_list = [(k, int(v)) for k, v in named.items()]
        defines = [(d, "1") if isinstance(d, str) else d for d in role.defines + variant.defines]
        extra = extra or {}

        def rt(risc):
            fn = role.per_core.get(risc)
            more = extra.get(risc, {})
            if fn is None and not more:
                return []
            out = []
            for c in variant.cores:
                a = [int(v) for v in fn(chip, c)] if fn else []
                a += [int(v) for v in more.get((c.x, c.y), [])]
                out.append((c, a))
            return out

        def common(risc):
            v = role.common.get(risc, [])
            v = v(chip) if callable(v) else v
            return [int(a) for a in v]

        ncrisc_noc = variant.ncrisc_noc or ttnn.NOC.NOC_0
        brisc_noc = ttnn.NOC.NOC_1 if ncrisc_noc == ttnn.NOC.NOC_0 else ttnn.NOC.NOC_0
        ks = []
        for risc, proc, noc in (
            ("ncrisc", ttnn.DataMovementProcessor.RISCV_1, ncrisc_noc),
            ("brisc", ttnn.DataMovementProcessor.RISCV_0, brisc_noc),
        ):
            ks.append(
                ttnn.KernelDescriptor(
                    kernel_source=role.source,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=cores,
                    compile_time_args=[],
                    named_compile_time_args=named_list,
                    defines=defines,
                    common_runtime_args=common(risc),
                    runtime_args=rt(risc),
                    config=ttnn.DataMovementConfigDescriptor(processor=proc, noc=noc),
                )
            )
        cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=role.fidelity,
            fp32_dest_acc_en=role.fp32_dest,
            math_approx_mode=role.approx,
            dst_full_sync_en=role.dst_full_sync,
        )
        if role.unpack_fp32_cbs:
            modes = [ttnn.UnpackToDestMode.Default] * 64
            for cbid in role.unpack_fp32_cbs:
                modes[cbid] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cfg.unpack_to_dest_mode = modes
        ks.append(
            ttnn.KernelDescriptor(
                kernel_source=role.source,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cores,
                compile_time_args=[],
                named_compile_time_args=named_list,
                defines=defines,
                common_runtime_args=common("trisc"),
                runtime_args=rt("trisc"),
                config=cfg,
            )
        )
        return ks

    def chip_descriptor(self, chip) -> ttnn.ProgramDescriptor:
        cbs = []
        lands = [cb for cb in self.cbs.values() if cb.landing]
        if lands:  # first, in declaration order, on every kernel core: addresses = CB base + prefix sums
            allc = {(c.x, c.y): c for r in self.roles for c in r.cores}
            for cb in lands:
                mine = {(c.x, c.y) for c in cb.cores}
                assert mine <= set(allc), f"landing {cb.name}: consumers outside the program's kernel cores"
                if cb.cores:
                    cbs.append(cb.descriptor())
                rest = [c for k, c in allc.items() if k not in mine]
                if rest:
                    cbs.append(CB(cb.pad_id, cb.name + ".pad", rest, cb.page, cb.pages, cb.dtype, cb.tile).descriptor())
        # one-core landings: right after, in declaration order per core (ids counted down after the landings' pads)
        allk = {(c.x, c.y) for r in self.roles for c in r.cores}
        nl = sum(1 for c in self.cbs.values() if c.landing)
        for k, (n, (core, nb)) in enumerate(self._local.items()):
            assert (core.x, core.y) in allk, f"local landing {n}: core {core} runs no kernel of the program"
            cbs.append(CB(NUM_CB - 1 - nl - k, n, [core], nb, 1, ttnn.uint32, (32, 32)).descriptor())
        for cb in self.cbs.values():
            if cb.landing:
                continue
            chip_tensor = None
            if cb.tensor is not None:
                chip_tensor = ttnn.get_device_tensors(cb.tensor)[chip[1]]
            cbs.append(cb.descriptor(chip_tensor))
        sems = [
            ttnn.SemaphoreDescriptor(id=sid, core_ranges=crs(cores), initial_value=init)
            for sid, cores, init in self.sems.values()
        ]
        extra = {}
        if any(r.fabric is not None for r in self.roles):
            seed = ttnn.ProgramDescriptor(kernels=[], semaphores=sems, cbs=cbs)
            for role in self.roles:
                if role.fabric is not None:
                    extra[role.name] = role.fabric(chip, seed)
            sems = list(seed.semaphores)
        kernels = []
        for role in self.roles:
            for v in role.variants:
                kernels += self._kernels(chip, role, v, extra.get(role.name))
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)

    def static_cb_layout(self):
        """Static CBs as chip_descriptor emits them: [(name, cores, bytes)], tensor-backed CBs left out (their address
        is the tensor's)."""
        out = []
        lands = [cb for cb in self.cbs.values() if cb.landing]
        allc = {(c.x, c.y): c for r in self.roles for c in r.cores}
        for cb in lands:
            mine = {(c.x, c.y) for c in cb.cores}
            if cb.cores:
                out.append((cb.name, list(cb.cores), cb.page * cb.pages))
            rest = [c for k, c in allc.items() if k not in mine]
            if rest:
                out.append((cb.name + ".pad", rest, cb.page * cb.pages))
        for n, (core, nb) in self._local.items():
            out.append((n, [core], nb))
        for cb in self.cbs.values():
            if not cb.landing and cb.tensor is None:
                out.append((cb.name, list(cb.cores), cb.page * cb.pages))
        return out

    def static_cb_end(self):
        """{(x, y): (end address of the static CB region, last CB placed there)}: tt-metal's static CB placement
        (program_allocation_support.cpp allocate_dfb: lock-step regions per CoreRange of each CB's CoreRangeSet, an
        address = the max region end over the CB's ranges aligned to the DRAM alignment, marked on every region its
        ranges intersect) from the CB base. tt-metal checks this region against the lowest L1 buffer only at the
        first enqueue (the served 1M clash); DecodeStep._check_l1 checks it at build against the L1 contract."""
        base = cb_base(self.mesh)
        layout = [(n, [(r.start.x, r.start.y, r.end.x, r.end.y) for r in crs(cores).ranges()], nb)
                  for n, cores, nb in self.static_cb_layout()]
        regions = {}  # (x0, y0, x1, y1) -> [first start, end, last CB name]
        for _, rs, _ in layout:
            for r in rs:
                regions.setdefault(r, [base, base, None])
        inter = lambda a, b: a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]  # noqa: E731
        for n, rs, nb in layout:
            addr = max(regions[r][1] for r in rs)
            addr = -(-addr // CB_ALIGN) * CB_ALIGN
            for r in rs:
                for k, reg in regions.items():
                    if not inter(k, r):
                        continue
                    if k != r and reg[1] > reg[0] and addr < reg[1]:
                        continue  # already marked at this address by another range (allocate_dfb)
                    reg[1] = max(reg[1], addr + nb)
                    reg[2] = n
        out = {}
        for (x0, y0, x1, y1), (_, end, name) in regions.items():
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    if end > out.get((x, y), (0, None))[0]:
                        out[(x, y)] = (end, name)
        return out

    def descriptor(self) -> ttnn.MeshProgramDescriptor:
        mpd = ttnn.MeshProgramDescriptor()
        for chip in self.chips:
            mpd[ttnn.MeshCoordinateRange(chip, chip)] = self.chip_descriptor(chip)
        return mpd

    def run(self, extra_tensors=(), descriptor=None):
        d = descriptor if descriptor is not None else self.descriptor()
        tensors, seen = [], set()
        for t in list(self.io_tensors) + list(extra_tensors):
            if id(t) not in seen:
                seen.add(id(t))
                tensors.append(t)
        return ttnn.generic_op(tensors, d)

    # ------------------------------------------------------------------ trace readback
    def read_trace(self):
        """{chip: {(x, y): {risc: [(event, t), ...]}}} from the trace tensor (call after the program ran)."""
        import torch

        from .kernels_layout import TRACE_WORDS_PER_RISC

        out = {}
        for ci, t in enumerate(ttnn.get_device_tensors(self.trace_tensor)):
            a = ttnn.to_torch(t).to(torch.int64) & 0xFFFFFFFF
            chip = {}
            for k, c in enumerate(self.trace_cores):
                rows = {}
                for r, name in enumerate(("ncrisc", "brisc", "trisc0", "trisc1", "trisc2")):
                    o = self.trace_slot + r * TRACE_WORDS_PER_RISC
                    w = a[k, o : o + TRACE_WORDS_PER_RISC].tolist()
                    ev = [(w[2 * i], w[2 * i + 1]) for i in range(len(w) // 2) if w[2 * i] != 0]
                    rows[name] = ev
                chip[(c.x, c.y)] = rows
            out[ci] = chip
        return out


class StepTrace:
    """One grid-wide L1 trace tensor with a slot per program of a decode step (profiling: ~1.25 KB per program per
    core). Program k's Tracer writes slot k; DecodeStep.timeline() reads every slot after a replay."""

    def __init__(self, mesh, nprog):
        from .kernels_layout import TRACE_WORDS_PER_CORE
        from .resident import grid_cores

        self.cores = grid_cores(mesh)
        self.nprog = nprog
        w = nprog * TRACE_WORDS_PER_CORE
        shard = ttnn.ShardSpec(crs(self.cores), [1, w], ttnn.ShardOrientation.ROW_MAJOR)
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
        # zero-filled: timeline() reads every core of every slot and only a program's own cores write its slot; an
        # uninitialized tensor kept earlier residents' words (decode_mqaf_b16g2d: negative starts, tens-of-ms spans)
        import torch

        self.tensor = ttnn.from_torch(torch.zeros(len(self.cores), w, dtype=torch.int32), dtype=ttnn.uint32,
                                      layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=mc,
                                      mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
