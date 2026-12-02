# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""automatmul's launch path: a built program runs at ttnn-op host cost, with no device-time cost.

Why (O1, 2026-11-24; DESIGN.md "Dispatch"): on a program-cache hit, ttnn.generic_op spends ~0.2 us of host time per
(core, kernel) pair that carries per-core runtime args. It copies the descriptor twice and re-applies every per-core
vector. A 110-core BANDS program has ~330 such pairs (~70 us). Programs here carry no per-core runtime args:

* Each kernel's per-core args go into a persistent per-device L1 table (ArgArena: one HEIGHT_SHARDED L1 buffer over the
  whole grid, each core's shard at the same address). Every table row is
  [n, (idx | io << 16, offset) * n, args...]: the n fixups say which args are an io tensor's address plus an offset.
* The kernel source is wrapped (SOURCE_CODE: the real kernel included with kernel_main renamed). The wrapper's
  kernel_main runs amm_args_init() (kernels/amm_args.h) first. That points rta_l1_base at the core's row and writes
  each fixup arg = common_arg[1 + io] + offset into the row. The kernel then reads its args with get_arg_val /
  get_arg_addr unchanged, from local L1, as it would read normal runtime args (those also sit in L1, in the kernel
  config buffer). Device cost: n + 1 L1 reads and n L1 writes per kernel start (n <= 3).
  A table in DRAM would put one first-response round trip (CAT DRM-13, ~1.3 us) before every kernel's first read.
  That is the +2.5 us the 27B session measured.
* Each kernel's common runtime args are [row address, io0, io1, ...] (appended after any common args the kernel had).
  A call patches only these (one vector per kernel) and launches with a memoized custom_program_hash.
Weight-address args are found by value: an arg inside a weight's address range is stored as (weight io, offset). The
table content is then the same for every weight with the same program structure, so tables are shared (content-keyed).
That is correct for any detection outcome: a program uses a shared table only when its own abstracted rows are
identical, and the kernel rebuilds the values from its own io addresses.

AMM_DEBUG=ARGTAB=0 keeps per-core runtime args (the release's launch, address slots patched per call). The cost is host
time only; results are identical either way.
"""
import os
import re

import ttnn

from . import _debug
from ._hw import KDIR, num_devices


def enabled():
    """The argument tables (the debug hook ARGTAB=0 keeps every kernel on per-core runtime args: A/B, DESIGN.md
    2.16)."""
    return _debug.get("ARGTAB") != "0"


# Call-cache generation: memoized calls (automatmul.matmul) are valid for one generation. _debug.force() /
# _debug.reset_caches() and a newly seen device start a new one. The hooks and AMM_* switches a call was planned under
# are read when its signature is first planned (once per process per signature).
ENV_GEN = [0]
# Table store per core: the first chunk (allocated with the first weight on a device, normally while L1 is empty: the
# top of L1) is ARENA_KB0; each further chunk doubles the store (at least the table that needs it), up to ARENA_MAX_KB
# in all, but only while it would not land below a caller's L1 buffer (N13). A table that does not fit leaves its
# kernel on per-core runtime args: correct (X7: MeshLauncher), but not free: a traced replay writes every per-core arg
# through the dispatcher on each launch (rc7c tiny bf8 M=1 L1 4.54 -> 5.43 us), so the first chunk is sized for a whole
# model's tables (X7): 2.4-10.4 KB used across a 27B-like set (DESIGN.md 2.16) plus the fused collectives' per-die
# tables, which a 1 KB first chunk forced into growth chunks under the caller's L1 tensors (N13: refused).
ARENA_KB0 = 16.0
# a mesh that runs the fused collectives (prepare_ag_weight / prepare_rs_weight): per-die tables of ~1-2 KB per core
# per program (the 2D kernels plus the gather / RS workers' rows), a program per call shape and path
ARENA_CCL_KB = 32.0
ARENA_MAX_KB = 64.0
_ARGS_H = os.path.join(KDIR, "amm_args.h")
_IO_BITS = 16

try:  # the memoized program hash (skips generic_op's descriptor walk on every call)
    from ttnn._ttnn.operations.generic import compute_program_descriptor_hash as _phash
    from ttnn._ttnn.program_descriptor import ProgramDescriptor as _PD
except Exception:  # noqa: BLE001
    _phash = getattr(ttnn, "compute_program_descriptor_hash", None)
    _PD = getattr(ttnn, "ProgramDescriptor", None)


def _memo_hash(pd):
    """Memoize generic_op's program hash on a ProgramDescriptor. Only a real ttnn descriptor is hashed: the device-free
    tests (test_automatmul_kargs.py) build programs from a recording fake ttnn while the real ttnn is importable, and
    the real hash function rejects the fake descriptor with a TypeError (P2, exabox aa12bcf, 2026-11-24)."""
    if _phash is not None and (_PD is None or isinstance(pd, _PD)):
        pd.custom_program_hash = _phash(pd)


# ------------------------------------------------------------------------------------------------ kernel wrapping
_WRAPPABLE = {}


def _wrappable(path):
    """A kernel with a plain `void kernel_main()` (no NAMESPACE / MAIN wrapper) can be wrapped."""
    ok = _WRAPPABLE.get(path)
    if ok is None:
        try:
            with open(path) as f:
                src = f.read()
            ok = re.search(r"\bvoid\s+kernel_main\s*\(\s*\)", src) is not None and "namespace NAMESPACE" not in src
            # a kernel that redefines kernel_main itself (the MLP phase kernels) must save and restore the wrapper's
            # macro around its own: #pragma push_macro("kernel_main") / #undef / #define ... / #undef / pop_macro
            if re.search(r"#\s*define\s+kernel_main\b", src) and 'push_macro("kernel_main")' not in src:
                ok = False
        except OSError:
            ok = False
        _WRAPPABLE[path] = ok
    return ok


def wrapper_source(path, crta_base):
    """The wrapped kernel source: the kernel's own kernel_main runs after amm_args_init()."""
    return (
        f"// automatmul arg-table wrapper of {path}\n"
        f"#define AMM_CRTA_BASE {crta_base}\n"
        "#define kernel_main amm_wrapped_kernel_main\n"
        f'#include "{path}"\n'
        "#undef kernel_main\n"
        f'#include "{_ARGS_H}"\n'
        "void kernel_main() {\n    amm_args_init();\n    amm_wrapped_kernel_main();\n}\n"
    )


# ------------------------------------------------------------------------------------------------ the L1 arena
class _Chunk:
    """One table chunk: `words` uint32 per core at one L1 address on every core of every die. The host copy is
    [dies, cores, words]: a table used by one SPMD program holds the same rows on every die; a per-die program's table
    (X2: the fused collectives, whose fabric-connection args differ per die) holds each die's rows at the same offset,
    so the converted per-die programs are identical and launch as one SPMD program."""

    def __init__(self, device, words):
        import torch

        g = device.compute_with_storage_grid_size()
        self.gx, self.gy, self.words = g.x, g.y, words
        self.ncores = g.x * g.y
        self.nd = num_devices(device)
        self.host = torch.zeros(self.nd, self.ncores, words, dtype=torch.int32)
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
        self.mc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(crs, [1, words], ttnn.ShardOrientation.ROW_MAJOR),
        )
        # die d (row-major mesh order) gets rows [d * cores, (d + 1) * cores)
        self.mm = dict(mesh_mapper=ttnn.ShardTensorToMesh(device, dim=0)) if self.nd > 1 else {}
        self.device = device
        self.t = ttnn.from_torch(self._flat(), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device,
                                 memory_config=self.mc, **self.mm)
        self.addr = self.t.buffer_address()
        self.used = 0

    def _flat(self):
        return self.host.reshape(self.nd * self.ncores, self.words)

    def write(self):
        h = ttnn.from_torch(self._flat(), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, **self.mm)
        ttnn.copy_host_to_device_tensor(h, self.t)


class ArgArena:
    """Per-device store of argument tables in L1 (one row of `words` uint32 per core, at one address on every core).
    Tables are content-keyed and never freed. The first chunk is allocated when the device is first seen
    (prepare_weight), normally before the caller holds L1 tensors, so it sits at the top of L1, above every CB region.
    A full chunk gets a new one."""

    def __init__(self, device):
        self.device = device
        self.chunks = []
        self.tables = {}
        self.broken = False  # no table store can be made on this device (see _chunk)
        self.fallbacks = 0  # tables refused (store full, or a growth chunk would land under a caller buffer)

    def _chunk(self, need):
        """A chunk with room for `need` words, or None (the store would pass ARENA_MAX_KB)."""
        for c in self.chunks:
            if c.used + need <= c.words:
                return c
        have = sum(c.words for c in self.chunks)
        words = max(int(ARENA_KB0 * 256) if not self.chunks else have, -(-need // 64) * 64)
        if have + words > ARENA_MAX_KB * 256:
            words = (int(ARENA_MAX_KB * 256) - have) // 64 * 64
            if need > words or words <= 0:
                return None
        return self._alloc(words)

    def _alloc(self, words):
        """A new chunk of `words` per core, or None (no store on this device, or N13: it would land under a caller)."""
        if self.broken:
            return None
        before = self._l1_blocks()
        try:
            c = _Chunk(self.device, words)
        except (AttributeError, TypeError, ImportError) as e:
            # No table store on this device: a stand-in ttnn / torch (the device-free kargs test's recording fake,
            # whose tensors have no addresses and whose torch may be an empty stub) or a ttnn build without the
            # sharded uint32 upload. Every kernel then keeps its per-core runtime args (the release's launch: correct,
            # only the host time differs), as when the store is full. Said once per device.
            self.broken = True
            import warnings

            warnings.warn(f"automatmul arg tables unavailable on this device ({type(e).__name__}: {e}); "
                          "kernels keep per-core runtime args")
            return None
        after = self._l1_blocks()
        c.mv_addr = min(after - before) if before is not None and after is not None and after - before else None
        mine = {getattr(k, "mv_addr", None) for k in self.chunks}
        caller = [a for a in (before or ()) if a not in mine]
        # (the first chunk is always kept: refusing it leaves no store at all, and a later one lands no higher)
        if self.chunks and c.mv_addr is not None and caller and c.mv_addr < min(caller):
            # N13: L1 is allocated top-down, so a chunk made while the caller holds L1 tensors lands below them and
            # keeps that much of every later program's CB region (never freed): exabox vstt8 (rc7b, p01t01) ff1_8b
            # M=512 L1 I/O, the 1D plan's build grew the store under the activation, the next call's CB room fell
            # below the 1D plan's 1200 KB and it ran the 2D plan (295.2 vs 276.8 us; P32 on p03t08: 32 KB chunk under
            # a caller tensor, room 1248 -> 1152 KB, 1D 249.2 / 2D 275.4 us). Such a table stays per-core runtime args
            # until the store can grow above the caller's tensors. Not free (X7): a traced replay re-sends every
            # per-core arg on each launch (device time: rc7c tiny M=1 L1 +0.9 us), hence the larger first chunk.
            ttnn.deallocate(c.t)
            return None
        self.chunks.append(c)
        return c

    def _l1_blocks(self):
        """Addresses of the allocated L1 blocks (the allocator's view), or None without one (a stand-in device)."""
        try:
            mv = ttnn.get_memory_view(self.device, ttnn.BufferType.L1)
            return {int(b["address"]) for b in mv.block_table if b.get("allocated") == "yes"}
        except Exception:  # noqa: BLE001
            return None

    def place(self, rows, per_die=None):
        """rows: {(x, y): [uint32 ...]} for one table (every row the same length), written on every die; or per_die:
        {die index: rows} (X2: one table at one address, each die its own rows; dies not listed get nothing).
        -> L1 address of the table."""
        if per_die is None:
            key = tuple(sorted((xy, tuple(r)) for xy, r in rows.items()))
            dies = None
        else:
            key = ("dies",) + tuple(sorted((d, tuple(sorted((xy, tuple(r)) for xy, r in rw.items())))
                                           for d, rw in per_die.items()))
            dies = per_die
        addr = self.tables.get(key)
        if addr is not None:
            return addr
        width = max(len(r) for rw in ([rows] if dies is None else dies.values()) for r in rw.values())
        width = -(-width // 4) * 4  # 16 B aligned tables
        c = self._chunk(width)
        if c is None:
            self.fallbacks += 1
            return None
        off = c.used
        for d, rw in (((d, rows) for d in range(c.nd)) if dies is None else dies.items()):
            for (x, y), r in rw.items():
                i = y * c.gx + x
                c.host[d, i, off:off + len(r)] = _as_i32(r)
        c.used += width
        c.write()
        addr = c.addr + 4 * off
        self.tables[key] = addr
        return addr

    @property
    def bytes_per_core(self):
        """L1 held per core (every chunk)."""
        return sum(4 * c.words for c in self.chunks)

    @property
    def used_bytes_per_core(self):
        """L1 per core the placed tables use."""
        return sum(4 * c.used for c in self.chunks)


def _as_i32(r):
    import torch

    return torch.tensor([v - (1 << 32) if v >= (1 << 31) else v for v in r], dtype=torch.int32)


_ARENAS = {}


def arena(device):
    a = _ARENAS.get(id(device))
    if a is None:
        a = _ARENAS[id(device)] = ArgArena(device)
    return a


def reserve(device, kb=None):
    """Make the device's table store hold at least `kb` KB per core (default ARENA_KB0) now: called with every weight
    prepared on a device (the fused collectives' weights ask ARENA_CCL_KB), when L1 is normally still empty (model
    load), so the store sits at the top of L1, above every CB region, before the caller's tensors exist; tables built
    later then need no growth chunk under them (N13 refuses those: per-core args, X7). Capped at ARENA_MAX_KB."""
    if enabled():
        a = arena(device)
        want = int(min(ARENA_KB0 if kb is None else kb, ARENA_MAX_KB) * 256) // 64 * 64
        have = sum(c.words for c in a.chunks)
        if want > have:
            a._alloc(want if not a.chunks else want - have)


# ------------------------------------------------------------------------------------------------ launcher
def _cores(kd):
    for r in kd.core_ranges.ranges():
        for y in range(r.start.y, r.end.y + 1):
            for x in range(r.start.x, r.end.x + 1):
                yield x, y


def _core_args(kd, x, y):
    try:
        return [int(v) for v in kd.runtime_args[x][y]]
    except Exception:  # noqa: BLE001  (no args on this core)
        return []


def io_index(t, nio):
    """address-slot tensor tag -> index in the io list: 'a' 0, 'w' 1, 'o' last, or an int."""
    if isinstance(t, int):
        return t
    return {"a": 0, "w": 1, "o": nio - 1}[t]


class Launcher:
    """One program, ready to launch with new io tensors at a few us of host time.

    prog: the ProgramDescriptor as built (per-core runtime args); slots: [(kernel index, x, y, arg index, io)] for
    every per-core arg that is an io tensor's address (io: index into io or 'a' / 'w' / 'o'); io: the io tensors at
    build time; weights: io indices whose address range [addr, addr + extent) is searched for weight-address args
    (as (index, extent bytes)). The descriptor is converted in place."""

    def __init__(self, device, prog, slots, io, weights=()):
        from ._guards import check_program, launch_geometry  # K1 / K4 / X7 / K5-K7 once per built program
        from ._hw import probe_coords

        check_program(prog, geo=launch_geometry(probe_coords(device), device))
        self.prog = prog
        self.nio = len(io)
        addrs = [t.buffer_address() for t in io]
        self.table_kernels = []  # (kernel descriptor, crta prefix)
        # per-core slots of kernels left with runtime args: (kernel desc, x, y, i, io, offset). The offset is the arg's
        # value at build minus its io tensor's address (the fused MLP's weight-strip args are W + strip offset): a
        # patch writes address + offset. F3 (2026-11-24): patching the bare address put every phase's strip reads at
        # the weight base, so with the ARGTAB=0 debug hook (or a full table store) every fused-MLP call after the first
        # was wrong.
        self.core_slots = []
        by_k = {}
        for ki, x, y, i, t, *_ in slots:  # (a 6th element, an offset, is implied by the arg value)
            by_k.setdefault(ki, {}).setdefault((x, y), []).append((i, io_index(t, self.nio)))
        ranges = [(j, addrs[j], addrs[j] + ext) for j, ext in weights]
        kernels = prog.kernels
        for ki in range(len(kernels)):
            kd = kernels[ki]
            cores = list(_cores(kd))
            args = {c: _core_args(kd, *c) for c in cores}
            if not any(args.values()):
                continue
            src = kd.kernel_source
            convert = enabled() and kd.source_type == ttnn.KernelDescriptor.SourceType.FILE_PATH and _wrappable(src)
            if not convert:
                for (x, y), lst in by_k.get(ki, {}).items():
                    for i, j in lst:
                        self.core_slots.append((kd, x, y, i, j, args[(x, y)][i] - addrs[j]))
                continue
            rows = {}
            for c, v in args.items():
                fix = {i: j for i, j in by_k.get(ki, {}).get(c, ())}
                for i, val in enumerate(v):
                    if i in fix:
                        continue
                    for j, lo, hi in ranges:
                        if lo <= val < hi:
                            fix[i] = j
                            break
                head = [len(fix)]
                for i, j in sorted(fix.items()):
                    head += [i | (j << _IO_BITS), (v[i] - addrs[j]) & 0xFFFFFFFF]
                rows[c] = head + v
            width = max(len(r) for r in rows.values())
            rows = {c: r + [0] * (width - len(r)) for c, r in rows.items()}
            row_addr = arena(device).place(rows)
            if row_addr is None:  # the table store is full (ARENA_MAX_KB): this kernel keeps per-core args
                for (x, y), lst in by_k.get(ki, {}).items():
                    for i, j in lst:
                        self.core_slots.append((kd, x, y, i, j, args[(x, y)][i] - addrs[j]))
                continue
            pre = [int(v) for v in kd.common_runtime_args]
            kd.kernel_source = wrapper_source(src, len(pre))
            kd.source_type = ttnn.KernelDescriptor.SourceType.SOURCE_CODE
            kd.runtime_args = ttnn.RuntimeArgs()
            pre = pre + [row_addr]
            kd.common_runtime_args = pre + addrs
            self.table_kernels.append((kernels[ki], pre))
        self.last = tuple(addrs)
        _memo_hash(prog)

    def run(self, io):
        addrs = tuple(t.buffer_address() for t in io)
        if addrs != self.last:
            for kd, pre in self.table_kernels:
                kd.common_runtime_args = pre + list(addrs)
            for kd, x, y, i, j, off in self.core_slots:
                kd.runtime_args[x][y][i] = addrs[j] + off
            self.last = addrs
        ttnn.generic_op(io, self.prog)


def _kd_sig(kd):
    """What must agree between two dies' copies of a kernel for one SPMD program to run both (after conversion)."""
    return (kd.kernel_source, str(kd.source_type), tuple(int(v) for v in kd.compile_time_args),
            tuple(tuple(d) for d in kd.defines), tuple(tuple(n) for n in kd.named_compile_time_args),
            tuple(int(v) for v in kd.common_runtime_args), str(kd.core_ranges))  # config: the builder's, per die alike


def _pd_sig(pd):
    return (tuple(_kd_sig(k) for k in pd.kernels),
            # (format descriptors: data_format has no Python conversion; index and page size identify them here)
            tuple((c.total_size, str(c.core_ranges), str([(f.buffer_index, f.page_size) for f in c.format_descriptors]))
                  for c in pd.cbs),
            tuple((m.id, str(m.core_ranges), m.initial_value) for m in pd.semaphores))


class MeshLauncher:
    """X2: one call's program with a different ProgramDescriptor per die (the fused collectives: fabric connection
    arguments, eth channels and neighbour cores differ per die), launched at the cost of one SPMD program.

    progs: [(die index (row-major mesh order), MeshCoordinate, ProgramDescriptor)], every die's descriptor with the same
    kernels, CBs and semaphores, differing only in per-core runtime args. Each kernel's per-core args go into one
    per-die table (ArgArena.place(per_die=...): each die's rows at the same L1 address), so after conversion the dies'
    descriptors are identical and the program launches as one SPMD ProgramDescriptor (one hash, one copy, no per-core
    args). If a kernel cannot be converted (not wrappable, or the table store is full) the dies' descriptors stay
    distinct and launch as a MeshProgramDescriptor with per-core args patched per call (the slow path, still correct).
    slots: [(kernel index, x, y, arg index, io)] per-core io-address args (the same on every die); io / weights as
    Launcher."""

    def __init__(self, mesh, progs, slots, io, weights=()):
        self.nio = len(io)
        addrs = [t.buffer_address() for t in io]
        pds = [p for _, _, p in progs]
        from ._guards import check_program, launch_geometry  # K1 / K4 / X7 / K5-K7 on every die's program
        from ._hw import probe_coords

        geo = launch_geometry(probe_coords(mesh), mesh)
        for p in pds:
            check_program(p, "mesh program", geo=geo)
        nk = len(pds[0].kernels)
        if any(len(p.kernels) != nk for p in pds):
            raise ValueError("per-die programs with different kernel lists")
        by_k = {}
        for ki, x, y, i, t, *_ in slots:
            by_k.setdefault(ki, {}).setdefault((x, y), []).append((i, io_index(t, self.nio)))
        ranges = [(j, addrs[j], addrs[j] + ext) for j, ext in weights]
        self.table_kernels = []  # (kernel descriptor, crta prefix), every die's copy
        self.core_slots = []  # kernels left with per-core args: (kernel desc, x, y, i, io, offset) (see Launcher)
        for ki in range(nk):
            kds = [p.kernels[ki] for p in pds]
            src = kds[0].kernel_source
            per_die, any_args = {}, False
            for (d, _, _), kd in zip(progs, kds):
                rows = {}
                for c in _cores(kd):
                    v = _core_args(kd, *c)
                    any_args |= bool(v)
                    fix = {i: j for i, j in by_k.get(ki, {}).get(c, ())}
                    for i, val in enumerate(v):
                        if i in fix:
                            continue
                        for j, lo, hi in ranges:
                            if lo <= val < hi:
                                fix[i] = j
                                break
                    head = [len(fix)]
                    for i, j in sorted(fix.items()):
                        head += [i | (j << _IO_BITS), (v[i] - addrs[j]) & 0xFFFFFFFF]
                    rows[c] = head + v
                per_die[d] = rows
            if not any_args:
                continue
            convert = enabled() and all(kd.source_type == ttnn.KernelDescriptor.SourceType.FILE_PATH for kd in kds) \
                and _wrappable(src) and len({_kd_sig(kd) for kd in kds}) == 1
            row_addr = None
            if convert:
                width = max(len(r) for rows in per_die.values() for r in rows.values())
                per_die = {d: {c: r + [0] * (width - len(r)) for c, r in rows.items()} for d, rows in per_die.items()}
                row_addr = arena(mesh).place(None, per_die=per_die)
            if row_addr is None:
                for kd in kds:
                    for (x, y), lst in by_k.get(ki, {}).items():
                        for i, j in lst:
                            self.core_slots.append((kd, x, y, i, j, int(kd.runtime_args[x][y][i]) - addrs[j]))
                continue
            pre = [int(v) for v in kds[0].common_runtime_args]
            for kd in kds:
                kd.kernel_source = wrapper_source(src, len(pre))
                kd.source_type = ttnn.KernelDescriptor.SourceType.SOURCE_CODE
                kd.runtime_args = ttnn.RuntimeArgs()
                kd.common_runtime_args = pre + [row_addr] + addrs
                self.table_kernels.append((kd, pre + [row_addr]))
        self.spmd = not self.core_slots and len({_pd_sig(p) for p in pds}) == 1
        self.dies = [(coord, p) for _, coord, p in progs]  # the per-die descriptors the patches below edit
        if self.spmd:
            self.prog = pds[0]
            self.table_kernels = [(kd, pre) for kd, pre in self.table_kernels if any(kd is k for k in self.prog.kernels)]
        else:
            self.prog = self._mesh_prog()
        self.last = tuple(addrs)
        if self.spmd:
            _memo_hash(self.prog)

    def _mesh_prog(self):
        """A MeshProgramDescriptor of the per-die descriptors as they are now. Its __setitem__ stores a COPY of each
        ProgramDescriptor (ttnn program_descriptors.cpp: mesh_programs.emplace_back(key, value), aa12bcf and 27250736),
        so a patch of a die's descriptor reaches the launch only through a rebuilt one (X7 / rc7c: built once, the
        per-core-args path kept the first call's io addresses; the fused RS hung and the traced CCL test read garbage)."""
        mp = ttnn.MeshProgramDescriptor()
        for coord, p in self.dies:
            mp[ttnn.MeshCoordinateRange(coord, coord)] = p
        return mp

    def run(self, io):
        addrs = tuple(t.buffer_address() for t in io)
        if addrs != self.last:
            for kd, pre in self.table_kernels:
                kd.common_runtime_args = pre + list(addrs)
            for kd, x, y, i, j, off in self.core_slots:
                kd.runtime_args[x][y][i] = addrs[j] + off
            self.last = addrs
            if not self.spmd:
                self.prog = self._mesh_prog()
        ttnn.generic_op(io, self.prog)


# ------------------------------------------------------------------------------------------------ recording
_REC = None  # list of (launcher, io) while a call is recorded for the fast path


def launch(device, entry, io, weights=()):
    """Run a cached program entry [prog, info, ...] with io tensors (converted to a Launcher on first use)."""
    prog, info = entry[0], entry[1]
    ln = info.get("_launcher")
    if ln is None:
        ln = info["_launcher"] = Launcher(device, prog, info.get("addr_slots", ()), io, weights)
    ln.run(io)
    if _REC is not None:
        _REC.append((ln, io))
    return ln


def start_recording():
    global _REC
    _REC = []


def stop_recording():
    global _REC
    r, _REC = _REC, None
    return r
