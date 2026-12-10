# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Helpers shared by the weight-streaming layer's programs: kernel paths, core ranges and circular buffers, NoC
coordinates, the programs' L1 state tensors (zeroed from the host, or - inside a trace - by a device program), stamps,
the fabric's node ids and ring cycles, host-side quantization and checks."""

import os
import random
import struct
import sys

import torch

import ttnn

KERNELS = "models/demos/weight_streaming/kernels"

TILE_BYTES = {
    ttnn.bfloat16: 2048,
    ttnn.bfloat8_b: 1088,
    ttnn.bfloat4_b: 576,
    ttnn.float32: 4096,
}

# (kernels built for the fabric need FABRIC_2D: ttnn ops get it from the op infrastructure, generic_op kernels set it)
FABRIC_DEFINES = [("FABRIC_2D", "1")]


def activation_named_args(kind=0, beta=1.0, linear_beta=1.0, limit=7.0, alpha=1.702):
    """expert_activation.hpp's named compile-time args: the kind (0 SiLU) and its constants as fp32 bit patterns."""
    bits = lambda v: struct.unpack("<I", struct.pack("<f", v))[0]
    return [
        ("expert_activation", kind),
        ("expert_activation_beta_bits", bits(beta)),
        ("expert_activation_linear_beta_bits", bits(linear_beta)),
        ("expert_activation_limit_bits", bits(limit)),
        ("expert_activation_alpha_bits", bits(alpha)),
    ]


def kernel(name):
    return os.path.join(KERNELS, name)


def crs(cores):
    """CoreRangeSet of single-core ranges for a list of logical (x, y)."""
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])


def cb(index, dtype, n_tiles, core_ranges, page=None):
    """A circular buffer of n_tiles pages (tiles of dtype, or `page` bytes) on core_ranges."""
    page = page or TILE_BYTES[dtype]
    return ttnn.CBDescriptor(
        total_size=n_tiles * page,
        core_ranges=core_ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
    )


def noc(device, x, y):
    """The NoC (translated) coordinates of logical worker core (x, y)."""
    c = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
    return c.x, c.y


def noc_rects(device, cores):
    """Split a logical rectangle of cores into rectangles contiguous in NoC coordinates (Blackhole's Tensix columns
    jump over the DRAM / L2CPU columns): [(x0, y0, x1, y1, n_cores)]."""
    xs = sorted({c[0] for c in cores})
    ys = sorted({c[1] for c in cores})
    assert len(cores) == len(xs) * len(ys), "multicast targets must be a rectangle"
    runs, cur = [], [xs[0]]
    for x in xs[1:]:
        if noc(device, x, ys[0])[0] == noc(device, cur[-1], ys[0])[0] + 1:
            cur.append(x)
        else:
            runs.append(cur)
            cur = [x]
    runs.append(cur)
    out = []
    for run in runs:
        a = noc(device, run[0], ys[0])
        b = noc(device, run[-1], ys[-1])
        out.append((a[0], a[1], b[0], b[1], len(run) * len(ys)))
    return out


# ---------------------------------------------------------------- the programs' L1 state
#
# Every program keeps its state (flags, counters, tables, stamps) in HEIGHT_SHARDED L1 tensors at the same address on
# every core and chip, zeroed before it runs. Eagerly the zeros come from the host. Inside a trace there are no host
# writes: with DEVICE_ZERO set, zeroed_l1 allocates without writing and queues its uint32 tensors (the state words),
# and zero_pending() zeroes everything queued with one device program (kernels/zero_state.cpp) before the program that
# uses them. The other formats are data a program writes before it reads it (rings, staging): left unzeroed. Programs
# built inside self_zeroing() clear their own state words at the start of each launch: nothing is queued for them.

DEVICE_ZERO = False
_pending = []
_queue = [True]
L1_LOG = os.environ.get("WS_L1_LOG", "0") == "1"  # (log every state tensor's allocation: address, bytes a core)


def l1_log(msg):
    if L1_LOG:
        print(f"WSL1 {msg}", flush=True)


def zeroed_l1(device, cores, shard_shape, dtype, layout, torch_dtype=torch.float32):
    """A HEIGHT_SHARDED L1 tensor of shard_shape a core on cores, zeroed (from the host, or queued for
    zero_pending())."""
    mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(crs(cores), list(shard_shape), ttnn.ShardOrientation.ROW_MAJOR),
    )
    shape = [len(cores) * shard_shape[0], shard_shape[1]]
    if DEVICE_ZERO:
        t = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, device, mem)
        if dtype == ttnn.uint32 and _queue[-1]:
            _pending.append((device, list(cores), t))
    else:
        t = ttnn.from_torch(
            torch.zeros(shape, dtype=torch_dtype), dtype=dtype, layout=layout, device=device, memory_config=mem
        )
    l1_log(
        f"alloc {t.buffer_address()} shard {list(shard_shape)} {dtype} cores {len(cores)} first {cores[0]} "
        f"device_zero {DEVICE_ZERO}"
    )
    return t


sharded_l1 = zeroed_l1


def drop_pending():
    """Forget the queued tensors without zeroing them (their zeros come from an earlier zero_pending)."""
    _pending.clear()
    return 0


class self_zeroing:
    """Context: the programs built inside clear their own state words at the start of each launch, so DEVICE_ZERO
    queues nothing for them."""

    def __enter__(self):
        _queue.append(False)

    def __exit__(self, *a):
        _queue.pop()


def zero_pending():
    """Zero every tensor zeroed_l1 queued since the last call: one program over the union of their cores (per core
    its tensors' shards, the same address on every chip). Returns the most bytes a core zeroes."""
    if not _pending:
        return 0
    device = _pending[0][0]
    ranges = {}
    for _, cores, t in _pending:
        spec = t.memory_config().shard_spec
        nbytes = spec.shape[0] * spec.shape[1] * 4
        for c in cores:
            ranges.setdefault(c, []).extend([t.buffer_address(), nbytes])
    # (the range count a compile-time arg, every core's pairs padded to it: one cached program a count, its runtime
    # args always the same length)
    n = max(len(r) // 2 for r in ranges.values())
    rt = ttnn.RuntimeArgs()
    for (x, y), r in ranges.items():
        rt[x][y] = r + [0] * (2 * n - len(r))
    k = ttnn.KernelDescriptor(
        kernel_source=kernel("zero_state.cpp"),
        core_ranges=crs(list(ranges)),
        compile_time_args=[n],
        runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
    )
    R, Cn = tuple(device.shape)
    mpd = ttnn.MeshProgramDescriptor()
    mpd[
        ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(R - 1, Cn - 1))
    ] = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])
    io = [t for _, _, t in _pending]
    _pending.clear()
    ttnn.generic_op(io if len(io) >= 2 else io * 2, mpd)
    return max(sum(r[1::2]) for r in ranges.values())


def stamps_tensor(device, cores, words=64):
    """An L1 HEIGHT_SHARDED uint32 [len(cores) * 8, words] tensor: 8 x words stamp words per core (same address)."""
    return zeroed_l1(device, cores, [8, words], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)


# ---------------------------------------------------------------- fabric and mesh


def node(mesh, rc):
    """The fabric node id of mesh coordinate rc = (row, column)."""
    return mesh.get_fabric_node_id(ttnn.MeshCoordinate(*rc))


def snake(shape):
    """Row snake (0, 0)..(0, C-1), (1, C-1)..(1, 0), ...: a cycle over direct links for 2 rows (more rows need the Y
    wrap)."""
    R, C = shape
    return [(r, c) for r in range(R) for c in (range(C) if r % 2 == 0 else range(C - 1, -1, -1))]


def torus_cycles(rows, cols, seed=1):
    """Two edge-disjoint Hamiltonian cycles covering every edge of a rows x cols torus (both >= 3): randomized
    Warnsdorff search for cycle A, accepted when the leftover edges form one cycle B (the host construction of
    high_bw_all_gather's fabric factory)."""
    n = rows * cols
    nbrs = lambda v: [
        ((v // cols + 1) % rows) * cols + v % cols,
        ((v // cols - 1) % rows) * cols + v % cols,
        (v // cols) * cols + (v % cols + 1) % cols,
        (v // cols) * cols + (v % cols - 1) % cols,
    ]
    key = lambda a, b: (min(a, b), max(a, b))
    rng = random.Random(seed)
    sys.setrecursionlimit(max(10000, 4 * n))
    for _ in range(20000):
        cyc, seen, budget = [0], {0}, [200000]

        def extend():
            if budget[0] == 0:
                return False
            budget[0] -= 1
            if len(cyc) == n:
                return cyc[0] in nbrs(cyc[-1])
            cand = [v for v in nbrs(cyc[-1]) if v not in seen]
            rng.shuffle(cand)
            cand.sort(key=lambda v: sum(w not in seen for w in nbrs(v)))
            for v in cand:
                cyc.append(v)
                seen.add(v)
                if extend():
                    return True
                cyc.pop()
                seen.discard(v)
            return False

        if not extend():
            continue
        ea = {key(cyc[i], cyc[(i + 1) % n]) for i in range(n)}
        left = {v: [w for w in nbrs(v) if key(v, w) not in ea] for v in range(n)}
        if any(len(x) != 2 for x in left.values()):
            continue
        cb_, prev, cur = [0], None, 0
        while True:
            nxt = left[cur][0] if left[cur][0] != prev else left[cur][1]
            if nxt == 0:
                break
            cb_.append(nxt)
            prev, cur = cur, nxt
            if len(cb_) > n:
                break
        if len(cb_) != n:
            continue
        coords = lambda vs: [(v // cols, v % cols) for v in vs]
        return coords(cyc), coords(cb_)
    raise RuntimeError(f"no Hamiltonian decomposition of a {rows} x {cols} torus")


# ---------------------------------------------------------------- host-side numerics and telemetry


def interleave_gu(wg, wu):
    """[K, I] gate and up -> [K, 2 I] with 32-column tiles g0 u0 g1 u1 .."""
    K, I = wg.shape
    return torch.stack([wg.reshape(K, I // 32, 32), wu.reshape(K, I // 32, 32)], dim=2).reshape(K, 2 * I)


def quantize(t, dtype):
    """Round-trip t through a ttnn dtype on the host (what the device sees)."""
    if dtype == ttnn.bfloat16:
        return t.to(torch.bfloat16).float()
    return ttnn.to_torch(ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT)).float()


def pcc(a, b):
    a = a.flatten().double()
    b = b.flatten().double()
    a = a - a.mean()
    b = b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def aiclk_mhz(dev_id=0):
    """The chip's AICLK from sysfs (MHz; -1 if unreadable)."""
    try:
        with open(f"/sys/class/tenstorrent/tenstorrent!{dev_id}/tt_aiclk") as f:
            return int(f.read().strip())
    except OSError:
        return -1


def first_visible():
    """PCI index (/dev/tenstorrent/N, sysfs tenstorrent!N) of the first opened chip: TT_VISIBLE_DEVICES' first entry, or
    0 when every chip is open."""
    try:
        return int(os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0])
    except ValueError:
        return 0


def mclink_defines():
    """The BH-85 multicast pattern (kernels/mclink.hpp) for every hub multicast: on unless WS_MCLINK=0."""
    import os

    return [] if os.environ.get("WS_MCLINK", "1") == "0" else [("WS_MCLINK", "1")]
