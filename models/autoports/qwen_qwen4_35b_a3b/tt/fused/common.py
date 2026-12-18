# SPDX-License-Identifier: Apache-2.0
"""Helpers for the fused per-layer decode programs (ttnn.generic_op)."""

import os

import torch

import ttnn

GRID_X, GRID_Y = 11, 10
NUM_CORES = GRID_X * GRID_Y

TILE_BYTES = {"bf16": 2048, "fp32": 4096, "bfp8": 1088, "bfp4": 576}
DF = {
    "bf16": ttnn.bfloat16,
    "fp32": ttnn.float32,
    "bfp8": ttnn.bfloat8_b,
    "bfp4": ttnn.bfloat4_b,
}


def core(i):
    """Linear core index -> logical CoreCoord (row-major, x fastest)."""
    return ttnn.CoreCoord(i % GRID_X, i // GRID_X)


def crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def rect(x0, y0, x1, y1):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


def all_cores():
    return rect(0, 0, GRID_X - 1, GRID_Y - 1)


class CBAlloc:
    """One-shot circular buffers declared on every core of the program (same L1 address everywhere)."""

    def __init__(self, core_ranges):
        self.core_ranges = core_ranges
        self.ids = {}
        self.descs = []
        self.total = 0

    def add(self, name, fmt, ntiles, cores=None):
        """cores: optional CoreRangeSet subset. A CB that is a remote-write target must be declared on the
        sender cores too (the sender uses its own write pointer as the remote address)."""
        idx = len(self.ids)
        assert idx < 64, "out of CB ids"
        self.ids[name] = idx
        page = TILE_BYTES[fmt]
        f = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=DF[fmt], page_size=page)
        self.descs.append(
            ttnn.CBDescriptor(total_size=page * ntiles, core_ranges=cores or self.core_ranges, format_descriptors=[f])
        )
        self.total += page * ntiles
        return idx

    def named_args(self):
        return [(f"cb_{k}", v) for k, v in self.ids.items()]


def tile_row_tensor(t2d, fmt, mesh, shard=False):
    """Put a [rows, cols] (or [ndev, rows, cols] when shard) torch tensor on the mesh as TILE DRAM interleaved."""
    kw = dict(dtype=DF[fmt], layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if shard:
        t = ttnn.from_torch(t2d, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0), **kw)
    else:
        t = ttnn.from_torch(t2d, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), **kw)
    return ttnn.to_device(t, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def const_tiles():
    """Constant bf16 tiles: E_s (ones in column s, s=0..3), P_s (1 at [s,0]: moves column s to column 0),
    Q_s (1 at [0,s]: moves column 0 to column s)."""
    tiles = []
    for s in range(4):
        e = torch.zeros(32, 32)
        e[:, s] = 1.0
        tiles.append(e)
    for s in range(4):
        p = torch.zeros(32, 32)
        p[s, 0] = 1.0
        tiles.append(p)
    for s in range(4):
        q = torch.zeros(32, 32)
        q[0, s] = 1.0
        tiles.append(q)
    for s in range(32):  # P32_s: 1 at [s,0] (column s -> column 0; row 0 -> row s)
        p = torch.zeros(32, 32)
        p[s, 0] = 1.0
        tiles.append(p)
    for s in range(32):  # Q32_s: 1 at [0,s] (row s -> row 0; column 0 -> column s)
        q = torch.zeros(32, 32)
        q[0, s] = 1.0
        tiles.append(q)
    for s in range(32):  # R32_s: 1 at [1,s] (row s -> row 1)
        r = torch.zeros(32, 32)
        r[1, s] = 1.0
        tiles.append(r)
    return torch.cat(tiles, dim=1)  # [32, 32*108]


CONST_E, CONST_P, CONST_Q, CONST_P32, CONST_Q32, CONST_R32, N_CONST = 0, 4, 8, 12, 44, 76, 108


def f32_bits(x):
    import struct

    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def ts_tensor(mesh, ncores=110):
    """ROW_MAJOR bf16 DRAM tensor with one 2048-byte page per (core, RISC): written by kernels' ts_flush."""
    t = ttnn.from_torch(
        torch.zeros(mesh.get_num_devices() * 2 * ncores, 1024, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return ttnn.to_device(t, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def ts_read(t, mesh, ncores=110):
    """-> int64 numpy [chip, core, risc(0 NCRISC, 1 BRISC), 256] wall-clock stamps."""
    x = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).contiguous()
    return x.view(torch.int64).view(mesh.get_num_devices(), ncores, 2, 256).numpy()


class LayoutAlloc:
    """CBs placed per role, with L1 offsets known on the host.

    tt-metal allocates a CB on a set of single-core ranges at max(top of those cores), then bumps each core's top
    (program_allocation_support.cpp allocate_dfb; every range here is a single core, so regions never intersect).
    The first CB ("ts", on every core) sits at the common base, so a remote core's CB address is
    get_write_ptr(cb_ts) + off_<name>: senders need not declare the receiver's CBs. Named args: cb_<name>, off_<name>.
    """

    ALIGN = 64

    def __init__(self, ncores=NUM_CORES):
        self.ncores = ncores
        self.top = [0] * ncores
        self.ids, self.offs, self.descs, self.where = {}, {}, [], {}
        self.add("ts", "bf16", 2, range(ncores))

    def add(self, name, fmt, ntiles, cores):
        cores = sorted(set(cores))
        idx = len(self.ids)
        assert idx < 64, "out of CB ids"
        page = TILE_BYTES[fmt]
        off = max(self.top[c] for c in cores)
        off = (off + self.ALIGN - 1) // self.ALIGN * self.ALIGN
        for c in cores:
            self.top[c] = off + page * ntiles
        self.ids[name], self.offs[name], self.where[name] = idx, off, cores
        f = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=DF[fmt], page_size=page)
        self.descs.append(
            ttnn.CBDescriptor(
                total_size=page * ntiles, core_ranges=crs([core(c) for c in cores]), format_descriptors=[f]
            )
        )
        return idx

    def named_args(self):
        return [(f"cb_{k}", v) for k, v in self.ids.items()] + [(f"off_{k}", v) for k, v in self.offs.items()]

    def peak_kb(self):
        return max(self.top) / 1024

    def check_l1(self, md, l1_addrs, label=""):
        """Fail at build time if the CB region (allocator L1 base + peak) runs into an L1 buffer or global semaphore
        (addresses in l1_addrs). An overlap does not fail on device: it hangs or corrupts data silently."""
        base = None
        for dev_ in [md] + (list(md.get_devices()) if hasattr(md, "get_devices") else []):
            try:
                base = ttnn.get_allocator_base_address(dev_, ttnn.BufferType.L1)
                break
            except Exception as e:  # noqa: PERF203
                err = e
        if base is None:
            print(f"check_l1 {label}: allocator base unavailable ({err})")
            return None
        end = base + max(self.top)
        lim = min(l1_addrs) if l1_addrs else None
        print(
            f"check_l1 {label}: CB base {base:#x}, CB end {end:#x}, lowest L1 buffer {lim:#x}"
            if lim
            else f"check_l1 {label}: base {base:#x} end {end:#x}"
        )
        if lim is not None:
            assert end <= lim, (
                f"{label}: CBs end at {end:#x} (base {base:#x} + {max(self.top)/1024:.1f} KB) past the lowest L1 "
                f"buffer at {lim:#x}"
            )
        return end, lim

    def check(self, cbptr):
        """cbptr: [ncores, 64] write pointers read back from the device (kernel stores get_write_ptr(i) for i<64).
        Returns a list of mismatches (name, core, expected offset, got offset)."""
        bad = []
        for name, cores in self.where.items():
            i = self.ids[name]
            for c in cores:
                got = int(cbptr[c][i]) - int(cbptr[c][0])
                if got != self.offs[name]:
                    bad.append((name, c, self.offs[name], got))
        return bad


def active_tensor(md):
    """Persistent active-slot mask: [1, 32] int32 ROW_MAJOR, replicated (same format as the token-id tensor).
    Entry s = 1: slot s takes part in this decode step; 0: empty or mid-prefill, its decode-side state must not be
    touched. All ones at creation."""
    x = ttnn.from_torch(
        torch.ones(1, 32, dtype=torch.int32),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(md),
    )
    return ttnn.to_device(x, md, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def write_active(t, mask, md):
    """Host -> device update of the active mask (outside the trace, when batch membership changes).
    mask: 32 truthy values (or fewer: the rest are 0)."""
    m = torch.zeros(1, 32, dtype=torch.int32)
    vals = [1 if v else 0 for v in list(mask)[:32]]
    m[0, : len(vals)] = torch.tensor(vals, dtype=torch.int32)
    host = ttnn.from_torch(
        m, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(md)
    )
    ttnn.copy_host_to_device_tensor(host, t)


# Worker L1 given up to the kernel-config ring (dispatch). The ring = l1_unreserved_base - KERNEL_CONFIG base; at the
# 69 KB default the next fused program's config (several role-variant binaries) cannot be written while the current one
# runs, which cost ~66 us per program switch in a trace (decoder chain, 2026-12-18); +72 KB brought it to ~24 us.
KCFG_EXTRA_KB = int(os.environ.get("QWEN4_KCFG_EXTRA_KB", "72"))
BH_DEFAULT_WORKER_L1 = 1460288  # Blackhole default unreserved L1 (allocator base 0x1b7c0)


def open_q4_mesh(trace_region_size=256 << 20, **kw):
    """Open the 1x2 p300 mesh the way every Qwen4 test and the generator do (fabric 1D, enlarged config ring)."""
    import ttnn

    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    if KCFG_EXTRA_KB:
        kw.setdefault("worker_l1_size", BH_DEFAULT_WORKER_L1 - KCFG_EXTRA_KB * 1024)
    return ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=trace_region_size, **kw)
