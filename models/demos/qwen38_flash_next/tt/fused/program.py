# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A thin layer over ttnn.generic_op for the model's fused programs.

A fused program is described from Python: kernel sources under tt/fused/kernels/<name>/ (paths relative to the
tt-metal root, which the JIT build resolves), circular buffers, semaphores and per-core runtime args. Kernels are
compiled at first use like any op's, so nothing is built ahead of time.

generic_op caches a program by its sources, compile-time args, CBs and the number of runtime args, not their values:
the buffer addresses are runtime args, so a launch with new tensors is a cache hit. A traced replay reuses the
addresses of the capture, as for every other op.

After upstream's models/demos/blackhole/qwen38_flash_next/ttnn/fused/program.py (Apache-2.0), trimmed to what this
model uses.
"""

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import ttnn

TILE = ttnn.TILE_SIZE
TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.float32: 4096}
REPO_ROOT = Path(__file__).resolve().parents[5]
KERNEL_ROOT = "models/demos/qwen38_flash_next/tt/fused/kernels"


def kernel_source(name, file):
    """tt/fused/kernels/<name>/<file> relative to the tt-metal root; the file must exist."""
    relative = f"{KERNEL_ROOT}/{name}/{file}"
    if not (REPO_ROOT / relative).is_file():
        raise FileNotFoundError(f"fused kernel source {relative} is absent under {REPO_ROOT}")
    return relative


def is_row_tile(tensor):
    """Whether tensor is one tile row [1, 1, rows, W] (1 <= rows <= 32, padded to 32), the decode activation form."""
    shape, padded = tuple(tensor.shape), tuple(tensor.padded_shape)
    return len(shape) == 4 and shape[:2] == (1, 1) and 1 <= shape[-2] <= TILE and padded[-2] == TILE


def tile_rows(tensor):
    """The tile rows of tensor [1, 1, rows, W] (rows padded to a multiple of 32), or None for any other shape: the
    activation form of decode (one tile row) and prefill (N / 32)."""
    shape, padded = tuple(tensor.shape), tuple(tensor.padded_shape)
    if len(shape) != 4 or shape[:2] != (1, 1) or shape[-2] < 1 or padded[-2] % TILE:
        return None
    return padded[-2] // TILE


@dataclass(frozen=True)
class CoreWork:
    core: ttnn.CoreCoord
    start: int
    count: int


def device_key(tensor):
    """What a cached program descriptor depends on besides the operands: the device's architecture and compute grid
    (the work split, the core ranges and the kernels' grid_y). Part of every fused program's cache key, so devices of
    another architecture or grid in the same process never share a descriptor."""
    device = tensor.device()
    grid = device.compute_with_storage_grid_size()
    return str(device.arch()), grid.x, grid.y


def split_work(units, grid, cores=None):
    """units work items over a compute grid (CoreCoord) in column-major core order, as evenly as possible; only the
    cores with work. cores caps the core count."""
    most = min(units, grid.x * grid.y)
    cores = most if cores is None else min(cores, most)
    base, extra = divmod(units, cores)
    work, start = [], 0
    for i in range(cores):
        count = base + (1 if i < extra else 0)
        work.append(CoreWork(ttnn.CoreCoord(i // grid.y, i % grid.y), start, count))
        start += count
    return work


def core_ranges(work, grid):
    """The cores of work (column-major from (0, 0)) as at most two CoreRanges: the full columns, then the partial one.
    Dispatch sends the binaries once per range, so fewer ranges launch faster."""
    columns, rest = divmod(len(work), grid.y)
    ranges = []
    if columns:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(columns - 1, grid.y - 1)))
    if rest:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(columns, 0), ttnn.CoreCoord(columns, rest - 1)))
    return ttnn.CoreRangeSet(ranges)


def merged_core_ranges(cores):
    """Any distinct cores as a CoreRangeSet of few rectangles: each column's contiguous runs, and neighbouring columns
    with the same runs as one rectangle. A column-major block from any core is at most three (partial column, full
    columns, partial column). CoreRangeSet does not merge single-core ranges itself, and dispatch sends a program's
    binaries and launch messages once per range: one range per core turns a multicast into a write per core."""
    coords = sorted({(c.x, c.y) for c in cores})
    if len(coords) != len(cores):
        raise ValueError(f"{len(cores) - len(coords)} repeated cores")
    runs = {}  # x -> the column's contiguous y runs, (first, last)
    for x, y in coords:
        column = runs.setdefault(x, [])
        if column and column[-1][1] == y - 1:
            column[-1] = (column[-1][0], y)
        else:
            column.append((y, y))
    rects = []  # [x0, x1, y0, y1]; open rectangles end at the previous column
    open_rects = {}
    for x in sorted(runs):
        still_open = {}
        for run in runs[x]:
            rect = open_rects.get(run)
            if rect is not None and rect[1] == x - 1:
                rect[1] = x
            else:
                rect = [x, x, *run]
                rects.append(rect)
            still_open[run] = rect
        open_rects = still_open
    return ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1)) for x0, x1, y0, y1 in rects]
    )


def accessor_args(tensor):
    return list(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())


def cb_descriptor(index, dtype, pages, cores):
    return shared_cb_descriptor((index,), dtype, pages, cores)


def shared_cb_descriptor(indices, dtype, pages, cores):
    """One L1 buffer of pages tiles seen through several CB indices (each kernel thread keeps its own pointers per
    index): a compute kernel reads the same tiles once as a matmul operand and once unpacked straight to an fp32 dest
    (compute_kernel's unpack_to_dest_fp32 is per index)."""
    page_bytes = TILE_BYTES[dtype]
    return ttnn.CBDescriptor(
        total_size=pages * page_bytes,
        core_ranges=cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_bytes) for index in indices
        ],
    )


def scratch_cb_descriptor(index, dtype, page_bytes, cores):
    """One page of page_bytes of dtype values (not a tile): a kernel's scratch space or a value handed to another
    kernel of the core."""
    return ttnn.CBDescriptor(
        total_size=page_bytes,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_bytes)],
    )


def _kernel(source, cores, compile_time_args, runtime_args, config, named, common_runtime_args=()):
    return ttnn.KernelDescriptor(
        kernel_source=source,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=[int(a) for a in compile_time_args],
        named_compile_time_args=[(str(k), int(v)) for k, v in dict(named).items()],
        defines=[],
        runtime_args=[(core, [int(a) for a in args]) for core, args in runtime_args],
        common_runtime_args=[int(a) for a in common_runtime_args],
        config=config,
    )


def reader_kernel(source, cores, compile_time_args, runtime_args, named=(), common_runtime_args=()):
    """common_runtime_args: the same on every core (get_common_arg_val), e.g. buffer addresses, so a cached descriptor
    takes new tensors by setting them alone."""
    config = ttnn.ReaderConfigDescriptor()
    return _kernel(source, cores, compile_time_args, runtime_args, config, named, common_runtime_args)


def writer_kernel(source, cores, compile_time_args, runtime_args, named=(), common_runtime_args=()):
    config = ttnn.WriterConfigDescriptor()
    return _kernel(source, cores, compile_time_args, runtime_args, config, named, common_runtime_args)


CB_COUNT = 64  # NUM_CIRCULAR_BUFFERS (the maximum over architectures): the length unpack_to_dest_mode must have


def compute_kernel(
    source, cores, runtime_args, named=(), *, fp32_dest=False, unpack_to_dest_fp32=(), common_runtime_args=()
):
    """unpack_to_dest_fp32: CB indices unpacked straight into an fp32 dest (exact fp32, for SFPU math on them); the
    FPU path would truncate fp32 inputs to tf32."""
    config = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=fp32_dest
    )
    if unpack_to_dest_fp32:
        modes = [ttnn.UnpackToDestMode.Default] * CB_COUNT
        for cb in unpack_to_dest_fp32:
            modes[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
        vector = getattr(ttnn, "VectorUnpackToDestMode", None) or ttnn._ttnn.program_descriptor.VectorUnpackToDestMode
        config.unpack_to_dest_mode = vector(modes)
    return _kernel(source, cores, [], runtime_args, config, named, common_runtime_args)


def semaphore(id, cores, initial=0):
    """A semaphore at one L1 address on every core of cores (get_semaphore(id) in a kernel), set to initial at each
    launch."""
    return ttnn.SemaphoreDescriptor(id=id, core_ranges=cores, initial_value=initial)


def noc_xy(mesh, core):
    """The NoC (virtual) coordinates of a logical worker core; the same on every chip of the mesh."""
    c = mesh.worker_core_from_logical_core(core)
    return c.x, c.y


# Held while a launch sets the common runtime args of cached kernel descriptors and copies them (run).
_LAUNCH_LOCK = threading.Lock()


def run(io_tensors: Sequence, kernels, cbs, semaphores=(), common_args=(), runtime_args=()):
    """Inputs first, the pre-allocated output last; returns the output.

    common_args: (kernel, args) pairs, this launch's common runtime args (buffer addresses) for kernels of kernels;
    runtime_args: (kernel, [(core, args)]) pairs, this launch's per-core runtime args for kernels whose cached
    descriptor holds buffer addresses per core (tt/fused/hc_read.py).
    The fused programs cache their kernel descriptors per shape and share them across launches, model instances and
    threads, so the args are set and the descriptors copied under one lock: ttnn.ProgramDescriptor copies them by value
    (C++ SmallVector<KernelDescriptor>), and generic_op (which releases the GIL) reads only this launch's copy, so no
    other launch's addresses can reach it."""
    with _LAUNCH_LOCK:
        for kernel, args in common_args:
            kernel.common_runtime_args = args
        for kernel, args in runtime_args:
            kernel.runtime_args = args
        descriptor = ttnn.ProgramDescriptor(kernels=list(kernels), semaphores=list(semaphores), cbs=list(cbs))
    return ttnn.generic_op(list(io_tensors), descriptor)
