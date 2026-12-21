# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
import os
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import ttnn

from . import kernel_args

KERNELS = os.path.join(os.path.dirname(__file__), "kernels")

TILE_BYTES = {
    ttnn.bfloat16: 2048,
    ttnn.bfloat8_b: 1088,
    ttnn.bfloat4_b: 576,
    ttnn.float32: 4096,
}

# (kernels built for the fabric need FABRIC_2D: ttnn ops get it from the op infrastructure, generic_op kernels set it)
FABRIC_DEFINES = [("FABRIC_2D", "1")]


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


# ---------------------------------------------------------------- the programs' L1 state
#
# Temporary state uses uniform addresses across workers and chips. Programs
# built in allocations() queue their uint32 shards for device zeroing. Other
# programs initialize their own state at the beginning of every invocation.

_state = ContextVar("moe_l1_state", default=None)


@contextmanager
def allocations():
    pending = []
    token = _state.set(pending)
    try:
        yield pending
    finally:
        _state.reset(token)


def sharded_l1(device, cores, shard_shape, dtype, layout, torch_dtype=torch.float32):
    """A HEIGHT_SHARDED L1 tensor of shard_shape a core on cores, queued for device zeroing when requested."""
    mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(crs(cores), list(shard_shape), ttnn.ShardOrientation.ROW_MAJOR),
    )
    shape = [len(cores) * shard_shape[0], shard_shape[1]]
    t = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, device, mem)
    if dtype == ttnn.uint32 and _state.get() is not None:
        _state.get().append((device, list(cores), t))
    return t


def zero_pending(_pending):
    """Zero every tensor sharded_l1 queued since the last call: one program over the union of their cores (per core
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
        rt[x][y] = kernel_args.ZERO_STATE_RT.pack(RANGES=r + [0] * (2 * n - len(r)))
    k = ttnn.KernelDescriptor(
        kernel_source=kernel("zero_state.cpp"),
        core_ranges=crs(list(ranges)),
        compile_time_args=kernel_args.ZERO_STATE_CT.pack(RANGES=n),
        runtime_args=rt,
        defines=kernel_args.defines(kernel_args.ZERO_STATE_CT, kernel_args.ZERO_STATE_RT),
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
    return sharded_l1(device, cores, [8, words], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)


# ---------------------------------------------------------------- fabric and mesh


def node(mesh, rc):
    """The fabric node id of mesh coordinate rc = (row, column)."""
    return mesh.get_fabric_node_id(ttnn.MeshCoordinate(*rc))


def end_cores(mesh):
    g = mesh.compute_with_storage_grid_size()
    return [(x, y) for y in range(g.y) for x in range(g.x)]


def token_ranges(T, C):
    n = [T // C + (1 if i < T % C else 0) for i in range(C)]
    starts = [sum(n[:i]) for i in range(C)]
    return list(zip(starts, n))


def dm(risc):
    """BRISC on NOC0 (0) or NCRISC on NOC1 (1)."""
    return ttnn.DataMovementConfigDescriptor(
        processor=ttnn.DataMovementProcessor.RISCV_0 if risc == 0 else ttnn.DataMovementProcessor.RISCV_1,
        noc=ttnn.NOC.NOC_0 if risc == 0 else ttnn.NOC.NOC_1,
    )


def free_l1(io, keep=()):
    protected = {t.buffer_address() for t in keep}
    scratch = {t.buffer_address(): t for t in io if t.memory_config().buffer_type == ttnn.BufferType.L1}
    for addr, t in scratch.items():
        if addr not in protected:
            ttnn.deallocate(t)


def submit(program, keep=()):
    descriptor, tensors = program[:2]
    ttnn.generic_op(tensors, descriptor)
    free_l1(tensors, keep)
