# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""(DFLASH_B1_DEAD) L1 for buffers that must not lower the resident L1 floor.

L1 buffers are allocated in lockstep: a sharded buffer at [A, A + S) holds that range on every core, but only its shard
cores ever touch it. On any other core the range is dead for as long as the buffer lives. A buffer whose cores avoid an
owner's cores can sit there as a non-owning view (view_at below: ttnn.experimental_create_sram_tensor_view): the allocator never
sees it, so the lowest resident address (the prefill ops' circular-buffer limit, Model.set_prefill_l1_end) and every
other allocation stay exactly where they were.

DeadSpace(mesh).capture() relocates every L1-sharded tensor ttnn.from_torch makes inside the block: the tensor is
allocated as usual, a view at a dead address gets its contents, the original is freed. Owners must stay allocated for
the views' lifetime: only buffers alive at the scan are used, and check() asserts they still are (same address, size).
"""

import contextlib
import os

from loguru import logger

import ttnn

ALIGN = 32


class DeadSpace:
    def __init__(self, mesh):
        self.mesh = mesh
        self.owners = []  # (address, size per bank, frozenset of (x, y) cores)
        self.used = {}  # core -> [(lo, hi)] handed out on that core
        self.moved = 0
        self.kept = []  # (shape, reason) of L1 tensors left in place
        self.scan()

    def scan(self):
        rep = ttnn._ttnn.reports
        cores = {}
        for p in rep.get_buffer_pages(self.mesh):
            cores.setdefault(int(p.address), set()).add((int(p.core_x), int(p.core_y)))
        sizes = {
            int(b.address): int(b.max_size_per_bank)
            for b in rep.get_buffers(self.mesh)
            if "L1" in str(b.buffer_type) and "SMALL" not in str(b.buffer_type)
        }
        self.owners = sorted((a, sizes[a], frozenset(c)) for a, c in cores.items() if a in sizes)
        if os.environ.get("DFLASH_DEAD_DUMP", "0") == "1":
            import json as _j

            for i_ in range(0, len(self.owners), 8):
                logger.info("DEADDUMP " + _j.dumps([[a, s_, sorted(c)] for a, s_, c in self.owners[i_ : i_ + 8]]))
        logger.info(
            f"gpt-oss DFlash dead space: {len(self.owners)} resident L1 buffers, "
            f"lowest {min((a for a, _, _ in self.owners), default=0)}"
        )

    def check(self):
        """Every owner still allocated at the same address and size (else a view may be clobbered)."""
        rep = ttnn._ttnn.reports
        live = {int(b.address): int(b.max_size_per_bank) for b in rep.get_buffers(self.mesh)}
        bad = [(a, s) for a, s, _ in self._owners_used() if live.get(a) != s]
        assert not bad, f"dead space: owners freed or moved under live views: {bad[:4]}"
        return len(self._owners_used())

    def _owners_used(self):
        return [o for o in self.owners if getattr(self, "_uo", set()).__contains__(o[0])]

    def place(self, cores, size):
        """An address whose [a, a + size) is dead on every core in `cores` (inside a run of address-contiguous owners
        none of which is on those cores) and not yet handed out there."""
        size = -(-size // ALIGN) * ALIGN
        runs, cur = [], None
        for a0, s0, oc in self.owners:
            if oc & cores:
                cur = None
                continue
            if cur is not None and cur[1] >= a0 - ALIGN and cur[1] <= a0:
                cur[1] = a0 + s0
                cur[2].append(a0)
            else:
                cur = [a0, a0 + s0, [a0]]
                runs.append(cur)
        for lo0, hi0, ids in runs:
            a = lo0
            while a + size <= hi0:
                clash = [hi for c in cores for lo, hi in self.used.get(c, ()) if lo < a + size and a < hi]
                if not clash:
                    for c in cores:
                        self.used.setdefault(c, []).append((a, a + size))
                    sz = {o[0]: o[1] for o in self.owners}
                    self._uo = getattr(self, "_uo", set()) | {i for i in ids if i < a + size and i + sz[i] > a}
                    return a
                a = -(-max(clash) // ALIGN) * ALIGN
        return None

    def reserve(self, cores, addr, size):
        """Mark [addr, addr + size) handed out on `cores` (a view placed there by the caller)."""
        for c in cores:
            self.used.setdefault(c, []).append((addr, addr + size))

    def live(self):
        """{address: (size per bank, cores)} of the L1 buffers allocated now."""
        rep = ttnn._ttnn.reports
        cores = {}
        for p in rep.get_buffer_pages(self.mesh):
            cores.setdefault(int(p.address), set()).add((int(p.core_x), int(p.core_y)))
        return {
            int(b.address): (int(b.max_size_per_bank), frozenset(cores.get(int(b.address), ())))
            for b in rep.get_buffers(self.mesh)
            if "L1" in str(b.buffer_type) and "SMALL" not in str(b.buffer_type)
        }

    def relocate_tree(self, roots, new, what=""):
        """Relocate every tensor reachable from roots (objects, lists, dicts, tuples; model-code objects and module
        globals) whose buffer is in `new` (addresses allocated since a snapshot), replacing every reference found."""
        memo, seen = {}, set()

        def fix(x, depth):
            if isinstance(x, ttnn.Tensor):
                k = id(x)
                if k not in memo:
                    try:
                        hit = (
                            x.storage_type() == ttnn.StorageType.DEVICE
                            and x.is_allocated()
                            and x.buffer_address() in new
                        )
                    except Exception:
                        hit = False
                    memo[k] = (x, self.relocate(x, what) if hit else x)
                return memo[k][1]
            if depth > 8 or id(x) in seen:
                return x
            if isinstance(x, list):
                seen.add(id(x))
                for i, y in enumerate(x):
                    x[i] = fix(y, depth + 1)
                return x
            if isinstance(x, dict):
                seen.add(id(x))
                for kk in list(x):
                    x[kk] = fix(x[kk], depth + 1)
                return x
            if isinstance(x, tuple):
                ys = tuple(fix(y, depth + 1) for y in x)
                return ys if any(a is not b for a, b in zip(ys, x)) else x
            mod = getattr(type(x), "__module__", "") or ""
            if mod.startswith("models.") and hasattr(x, "__dict__"):
                seen.add(id(x))
                for kk, y in list(vars(x).items()):
                    z = fix(y, depth + 1)
                    if z is not y:
                        setattr(x, kk, z)
                return x
            return x

        for r_ in roots:
            fix(r_, 0)
        import sys as _sys

        for name, m in list(_sys.modules.items()):
            if name.startswith("models.demos.gpt_oss") and m is not None:
                for kk, y in list(vars(m).items()):
                    if isinstance(y, (dict, list)):
                        fix(y, 1)
                    elif isinstance(y, type) and getattr(y, "__module__", "") == name:
                        for ck, cy in list(vars(y).items()):
                            if isinstance(cy, (dict, list)):
                                fix(cy, 1)
        return sum(1 for a, b in memo.values() if a is not b)

    def relocate(self, t, what=""):
        mc = t.memory_config()
        if mc.buffer_type != ttnn.BufferType.L1 or not mc.is_sharded() or mc.shard_spec is None:
            if mc.buffer_type == ttnn.BufferType.L1:
                # (DFLASH_B2_R8_IL_DRAM, name kept from the removed 16-row two-user round: interleaved L1 to DRAM)
                if os.environ.get("DFLASH_B2_R8_IL_DRAM", "1") == "1":
                    was = getattr(self, "pause", False)
                    self.pause = True
                    try:
                        d = ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG)
                    finally:
                        self.pause = was
                    ttnn.deallocate(t)
                    self.kept.append((tuple(t.shape), "interleaved L1 -> DRAM " + what))
                    return d
                self.kept.append((tuple(t.shape), "interleaved L1 " + what))
            return t
        cores = frozenset((c.x, c.y) for r in mc.shard_spec.grid.ranges() for c in _cores(r))
        size = {int(b.address): int(b.max_size_per_bank) for b in ttnn._ttnn.reports.get_buffers(self.mesh)}.get(
            t.buffer_address()
        )
        if size is None:
            return t
        a = self.place(cores, size)
        if a is None:
            self.kept.append((tuple(t.shape), f"no dead range for {size} B on {len(cores)} cores {what}"))
            return t
        v = view_at(t, a)
        ttnn.copy_host_to_device_tensor(t.cpu(), v)
        ttnn.deallocate(t)
        self.moved += 1
        return v

    @contextlib.contextmanager
    def capture(self, what=""):
        """Relocate every L1-sharded tensor ttnn.from_torch makes in this block."""
        orig = ttnn.from_torch

        def from_torch(*a, **k):
            t = orig(*a, **k)
            if (
                not getattr(self, "pause", False)
                and k.get("device") is not None
                and isinstance(t, ttnn.Tensor)
                and t.storage_type() == ttnn.StorageType.DEVICE
            ):
                return self.relocate(t, what)
            return t

        ttnn.from_torch = from_torch
        try:
            yield self
        finally:
            ttnn.from_torch = orig


def _cores(r):
    for y in range(r.start.y, r.end.y + 1):
        for x in range(r.start.x, r.end.x + 1):
            yield ttnn.CoreCoord(x, y)


def _data_cores(t):
    """The cores that hold a shard of an L1-sharded device tensor, in shard order."""
    mc = t.memory_config()
    ss = mc.shard_spec
    row_wise = ss.orientation == ttnn.ShardOrientation.ROW_MAJOR
    cores = []
    for r in ss.grid.ranges():
        if row_wise:
            cores += [
                ttnn.CoreCoord(x, y) for y in range(r.start.y, r.end.y + 1) for x in range(r.start.x, r.end.x + 1)
            ]
        else:
            cores += [
                ttnn.CoreCoord(x, y) for x in range(r.start.x, r.end.x + 1) for y in range(r.start.y, r.end.y + 1)
            ]
    shape = list(t.padded_shape)
    h, w = 1, shape[-1]
    for d in shape[:-1]:
        h *= d
    sh, sw = ss.shape
    if mc.memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        return cores[: -(-h // sh)]
    if mc.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED:
        return cores[: -(-w // sw)]
    assert -(-h // sh) * -(-w // sw) == len(cores), "view_at: a block-sharded tensor must use its whole grid"
    return cores


def view_at(t, address):
    """A non-owning view of t's TensorSpec at another L1 address, the same address on every data core (like a lockstep
    allocation), via ttnn.experimental_create_sram_tensor_view. The allocator does not know the range: the caller keeps
    it unused while the view is live. Freeing the view frees nothing."""
    mesh = t.device()
    spec = t.spec
    cores = _data_cores(t)
    size = spec.compute_consumed_memory_bytes_per_bank(ttnn.get_l1_alignment(mesh), len(cores))
    rows, cols = tuple(mesh.shape)
    per_device = {
        ttnn.MeshCoordinate(r, c): ttnn.PerNodeDeviceLocalMemorySpan(
            {k: ttnn.NodeLocalSpan(address, size) for k in cores}
        )
        for r in range(rows)
        for c in range(cols)
    }
    return ttnn.experimental_create_sram_tensor_view(mesh, spec, ttnn.PerNodeMeshDeviceMemorySpan(per_device))


def leftover(dead, before, top=12):
    """New L1 buffers since `before` (a DeadSpace.live() snapshot): [(address, size per bank, cores)] largest first."""
    now = dead.live()
    new = [(a, s_, len(c)) for a, (s_, c) in now.items() if a not in before]
    return sorted(new, key=lambda x: -x[1])[:top], min([a for a, _, _ in new], default=None)
