"""Model-lifetime L1 tensors shared by every block program of one batch size (allocate once per mesh, before any
program and before trace capture).

L1 buffers are allocated in lockstep: a buffer's address range is reserved on every core of the grid, whatever its
shard grid. So a landing written by one multicast over the whole grid is a tensor sharded over the whole grid (one
shard per core): every core owns that address range, and the cores that consume it put a tensor-backed CB on it.
CB-backed landings (one CB over a bounding box) would need a free CB id on every core of the box, which stage roles
that use all 32 ids (GDP, MQA) do not have.
"""
from __future__ import annotations

import ttnn

from .hub import rows_for
from .program import tile_bytes

import os

LANDING_MODE = os.environ.get("NCF_LANDINGS", "cb")
# one-core landings (FusedProgram.local_landing) for the CCL staging and the GDP gather; NCF_LOCAL_LANDINGS=0: program-wide
# landings on every kernel core (as before eecefcf)
LOCAL_LANDINGS = os.environ.get("NCF_LOCAL_LANDINGS", "1") == "1"  # default on after locland2, decode_loc, decode_combo


def grid_cores(mesh):
    g = mesh.compute_with_storage_grid_size()
    return [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]


class Landings:
    """Named [R,32]-tile landings, RT row tiles x `tiles` tiles each, one shard per grid core."""

    def __init__(self, mesh, B):
        self.mesh, self.B = mesh, B
        self.R, self.RT = rows_for(B)
        self.cores = grid_cores(mesh)
        self.t = {}

    def get(self, name, tiles, dtype=ttnn.bfloat16):
        """Landing `name` of RT x `tiles` [R,32] tiles (created on first use; same tensor afterwards)."""
        if name in self.t:
            t, n, dt = self.t[name]
            assert (n, dt) == (tiles, dtype), f"landing {name} redefined"
            return t
        from .program import crs

        nbytes = self.RT * tiles * tile_bytes(dtype, self.R)
        width = 32 if dtype == ttnn.float32 else 64  # one shard row of 128 B
        rows = nbytes // 128
        shard = ttnn.ShardSpec(crs(self.cores), [rows, width], ttnn.ShardOrientation.ROW_MAJOR)
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
        t = ttnn.allocate_tensor_on_device(ttnn.Shape([rows * len(self.cores), width]), dtype,
                                           ttnn.ROW_MAJOR_LAYOUT, self.mesh, mc)
        self.t[name] = (t, tiles, dtype)
        return t

    def addr(self, name):
        return self.t[name][0].buffer_address()

    # ---- per-program landings (L1 contract): NCF_LANDINGS=cb (default) puts a landing in the program's own static
    # CBs (FusedProgram.landing: CB base + prefix, no resident); =resident keeps the grid-wide tensor above
    def cb(self, prog, name, tiles, consumers, dtype=ttnn.bfloat16, cb_name=None):
        """Landing `name` read as a CB by `consumers` -> (cb_id, address, tensor or None for io)."""
        cb_name = cb_name or name
        if LANDING_MODE == "cb":
            cid, addr = prog.landing(cb_name, dtype, self.RT * tiles, tile=(self.R, 32), consumers=consumers)
            return cid, addr, None
        t = self.get(name, tiles, dtype)
        cid = prog.cb(cb_name, consumers, dtype, self.RT * tiles, tile=(self.R, 32), tensor=t)
        return cid, t.buffer_address(), t

    def raw(self, prog, name, tiles, dtype=ttnn.bfloat16):
        """Landing `name` addressed directly (not a CB) -> (address, tensor or None for io)."""
        if LANDING_MODE == "cb":
            return prog.landing(name, dtype, self.RT * tiles, tile=(self.R, 32))[1], None
        t = self.get(name, tiles, dtype)
        return t.buffer_address(), t


class Rings:
    """Two resident weight rings on the streamer cores (cross-program prefetch: a program streams from one and fills
    the next program's first blocks into the other). `nbytes` per core: the largest ring of the programs using them."""

    def __init__(self, mesh, cores, nbytes, n=2):
        import torch

        from .program import crs

        self.cores = list(cores)
        self.nbytes = (nbytes + 31) // 32 * 32
        shard = ttnn.ShardSpec(crs(self.cores), [1, self.nbytes // 2], ttnn.ShardOrientation.ROW_MAJOR)
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
        self.t = [ttnn.from_torch(torch.zeros(len(self.cores), self.nbytes // 2), dtype=ttnn.bfloat16,
                                  layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=mc,
                                  mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)) for _ in range(n)]

    def __getitem__(self, i):
        return self.t[i % len(self.t)]


_ENTRY = {}


def entry_sem(mesh, cores):
    """Entry handshake (README "Entry handshake"): the global semaphore (one word, the same address on every core of
    `cores`, zero at creation) into which peers announce that they entered the program whose landing this core's
    sender writes. One per writer core set, shared by every program using the protocol on those cores (counts are
    consumed by entry_wait, so consecutive programs reuse it). Returns its L1 address."""
    import ttnn as _t

    from .program import crs

    key = (id(mesh), tuple(sorted((c.x, c.y) for c in cores)))
    if key not in _ENTRY:
        h = _t.create_global_semaphore(mesh, crs(cores), 0)
        _ENTRY[key] = (h, int(_t.get_global_semaphore_address(h)))
    return _ENTRY[key][1]


_SHADOW = {}


class Shadow:
    """Address ranges reserved on every core by residents that live on a few cores only. L1 is allocated in lockstep,
    so the hub state (X, Z per parity: ~176 KB at B=16 on the hub cores) reserves its range on all cores; on every
    other core that range is free memory no allocator will hand out. `take` places a resident of other, disjoint
    cores there (raw address users; no host upload). The L1 contract then counts it once."""

    def __init__(self, mesh, owner_cores, spans):
        self.mesh = mesh
        self.owner = {(c.x, c.y) for c in owner_cores}
        self.tensors = [(a, n, t) for a, n, t in spans]  # (address, bytes per core, owner tensor)
        spans = sorted((a, n) for a, n, _ in spans)
        merged = []
        for a, n in spans:
            if merged and merged[-1][0] + merged[-1][1] == a:
                merged[-1][1] += n
            else:
                merged.append([a, n])
        self.base, self.size = max(merged, key=lambda m: m[1])
        self.fill = {}  # core -> bytes used from base
        self.named = {}  # name -> (address, bytes, cores)

    def take(self, name, cores, nbytes):
        """Address of `nbytes` on `cores` (disjoint from the owner's), the same for every call with `name`; None if
        it does not fit (callers then allocate their own resident)."""
        mine = {(c.x, c.y) for c in cores}
        assert not mine & self.owner, f"shadow {name}: cores overlap the owner's"
        if name in self.named:
            a, n, cs = self.named[name]
            if nbytes <= n and mine <= cs:
                return a
            raise ValueError(f"shadow {name}: re-taken with {nbytes} B on other cores or more bytes ({n})")
        off = max((self.fill.get(k, 0) for k in mine), default=0)
        off = -(-off // 64) * 64
        if off + nbytes > self.size:
            return None
        for k in mine:
            self.fill[k] = off + nbytes
        self.named[name] = (self.base + off, nbytes, mine)
        return self.base + off


    def backing(self, addr, nbytes):
        """(owner tensor, offset) holding [addr, addr + nbytes) within one of its shards: a tensor-backed CB on other
        cores at that range (CBDescriptor.address_offset)."""
        for a, n, t in self.tensors:
            if a <= addr and addr + nbytes <= a + n:
                return t, addr - a
        return None


def load_l1(mesh, cores, items):
    """Copy DRAM interleaved tensors into raw L1 addresses of `cores` (once, at build time): items =
    [(dram tensor, page bytes, pages, L1 address)]."""
    from .program import KERNEL_DIR, FusedProgram, Role, Variant

    prog = FusedProgram(mesh, "load_l1")
    words = [len(items)]
    for t, page, pages, dst in items:
        words += [t.buffer_address(), page, pages, dst]
    prog.add_role(Role("load", f"{KERNEL_DIR}/load_role.cpp", {}, [Variant(list(cores))],
                       per_core={"ncrisc": lambda chip, core: words}))
    prog.io_tensors += [t for t, *_ in items]
    prog.run()
    ttnn.synchronize_device(mesh)


def set_shadow(mesh, owner_cores, spans, batch=None):
    """Register the shadow of a hub state; per (mesh, batch): with decode buckets every bucket's ResidualState has
    its own, and a later bucket's must not replace an earlier one's (its programs are built later)."""
    sh = Shadow(mesh, owner_cores, spans)
    _SHADOW[id(mesh)] = sh
    if batch is not None:
        _SHADOW[(id(mesh), batch)] = sh
    return sh


def use_shadow(mesh, batch):
    """Make the shadow of `batch`'s hub state the current one (DecodeStep, before building its programs: with decode
    buckets the last ResidualState created is another bucket's)."""
    _SHADOW[id(mesh)] = _SHADOW[(id(mesh), batch)]


def shadow(mesh):
    return _SHADOW.get(id(mesh))
