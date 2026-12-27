# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Thin layer over ``ttnn.generic_op`` for this model's fused decode kernels.

A fused kernel is one program: kernel sources under ``ttnn/fused/<name>/kernels/*.cpp`` (paths relative to the
repository root), circular buffers, semaphores and per-core runtime args described from Python, run with
``run_program``.

Rows contract: every decode activation is one 32-row tile with ``rows`` valid rows (1 for decode, up to 32 for lanes
and MTP verify); ``rows_of`` reads and checks it.  A kernel takes the padded tile and produces only the valid rows.

generic_op leaves each output with its allocation's default placement, so a builder declares its outputs' placements
with ``program_meta`` and ``run_program`` stamps them after the launch.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import ttnn

TILE = ttnn.TILE_SIZE
FACE = 16
ROWS_MAX = TILE
CB_COUNT = (
    64  # NUM_CIRCULAR_BUFFERS, the maximum over architectures; the JIT wants unpack_to_dest_mode at least that long
)
REPO_ROOT = Path(__file__).resolve().parents[6]
KERNEL_ROOT = "models/demos/blackhole/qwen38_flash_next/ttnn/fused"
ELEMENT_BYTES = {ttnn.bfloat16: 2, ttnn.uint16: 2, ttnn.float32: 4, ttnn.uint32: 4, ttnn.int32: 4}
TILE_BYTES = {
    ttnn.bfloat16: 2048,
    ttnn.uint16: 2048,
    ttnn.float32: 4096,
    ttnn.uint32: 4096,
    ttnn.int32: 4096,
    ttnn.bfloat8_b: 1088,
    ttnn.bfloat4_b: 576,
}


def kernel_source(name: str, file: str) -> str:
    """``ttnn/fused/<name>/kernels/<file>`` relative to the repository root; the file must exist."""

    relative = f"{KERNEL_ROOT}/{name}/kernels/{file}"
    if not (REPO_ROOT / relative).is_file():
        raise FileNotFoundError(f"fused kernel source {relative} is absent under {REPO_ROOT}")
    return relative


def _padded_shape(tensor) -> tuple[int, ...]:
    return tuple(getattr(tensor, "padded_shape", tensor.shape))


def is_row_tile(tensor) -> bool:
    """Whether ``tensor`` is one row tile ``[1, 1, rows, W]`` with ``1 <= rows <= ROWS_MAX`` padded to ``TILE`` rows.

    The fused programs' input contract as a predicate, so a dispatcher can take the composed chain instead of
    raising."""

    shape, padded = tuple(tensor.shape), _padded_shape(tensor)
    return len(shape) == 4 and shape[:2] == (1, 1) and 1 <= shape[-2] <= ROWS_MAX and padded[-2] == TILE


def is_tile_width(tensor, width: int | None = None) -> bool:
    """Whether the last dimension is whole tiles, unpadded, and (when given) exactly ``width``."""

    actual, padded = tensor.shape[-1], _padded_shape(tensor)[-1]
    return actual % TILE == 0 and padded == actual and (width is None or actual == width)


def rows_of(tensor) -> int:
    """The valid rows of one row tile ``[1, 1, rows, W]`` (padded to 32 rows); rejects any other shape."""

    if not is_row_tile(tensor):
        raise ValueError(
            f"expected one row tile [1, 1, 1..{ROWS_MAX}, W] padded to {TILE} rows, got {tuple(tensor.shape)} padded "
            f"{_padded_shape(tensor)}"
        )
    return tensor.shape[-2]


def tile_width_of(tensor) -> int:
    """The width of a tensor whose last dimension is whole tiles."""

    if not is_tile_width(tensor):
        raise ValueError(f"expected a width of whole tiles, got {tensor.shape[-1]} padded {_padded_shape(tensor)[-1]}")
    return tensor.shape[-1]


@dataclass(frozen=True)
class CoreWork:
    core: ttnn.CoreCoord
    start: int
    count: int


def split_work(units: int, mesh, cores: int | None = None) -> list[CoreWork]:
    """``units`` work items over the compute grid in linear core order, as evenly as possible; cores with work only.

    ``cores`` caps the core count below one unit per core."""

    grid = mesh.compute_with_storage_grid_size()
    if units <= 0:
        raise ValueError(f"nothing to split: {units} units")
    most = min(units, grid.x * grid.y)
    cores = most if cores is None else cores
    if not 1 <= cores <= most:
        raise ValueError(f"cannot split {units} units over {cores} cores (grid {grid.x}x{grid.y})")
    base, extra = divmod(units, cores)
    work, start = [], 0
    for i in range(cores):
        count = base + (1 if i < extra else 0)
        work.append(CoreWork(ttnn.CoreCoord(i // grid.y, i % grid.y), start, count))
        start += count
    return work


def core_set(work: Iterable[CoreWork]) -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet([ttnn.CoreRange(w.core, w.core) for w in work])


def core_rectangle(work: Sequence[CoreWork], mesh=None) -> ttnn.CoreRangeSet:
    """The cores of ``work`` as few CoreRanges: one range when they fill a rectangle; with ``mesh``, the whole columns
    plus the partial one; otherwise the per-core set.

    Dispatch multicasts the binaries once per range, so fewer ranges launch faster."""

    cores = {(w.core.x, w.core.y) for w in work}
    xs, ys = sorted({x for x, _ in cores}), sorted({y for _, y in cores})
    if cores and len(cores) == len(xs) * len(ys) and all((x, y) in cores for x in xs for y in ys):
        return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(xs[0], ys[0]), ttnn.CoreCoord(xs[-1], ys[-1]))])
    if mesh is not None and work:
        grid = mesh.compute_with_storage_grid_size()
        if [(w.core.x, w.core.y) for w in work] == [(i // grid.y, i % grid.y) for i in range(len(work))]:
            columns, rest = divmod(len(work), grid.y)
            ranges = []
            if columns:
                ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(columns - 1, grid.y - 1)))
            if rest:
                ranges.append(ttnn.CoreRange(ttnn.CoreCoord(columns, 0), ttnn.CoreCoord(columns, rest - 1)))
            return ttnn.CoreRangeSet(ranges)
    return core_set(work)


def accessor_args(tensor) -> list[int]:
    return list(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())


def cb_descriptor(
    index: int,
    dtype,
    page_bytes: int,
    pages: int,
    cores: ttnn.CoreRangeSet,
    tile_rows: int | None = None,
    tile: tuple[int, int] | None = None,
) -> ttnn.CBDescriptor:
    """``tile`` = (height, width) of the CB's tiles when not 32 x 32; ``tile_rows`` = the height of a 32-wide tile, 1
    for the 1 x 32 tiles whose ``page_bytes`` is 64 (BF16) or 128 (FP32): the two valid-row chunks of row 0, face 0 then
    face 1."""

    if tile_rows is not None:
        tile = (tile_rows, TILE)
    tile_kwargs = {} if tile is None else {"tile": ttnn.TileDescriptor(*tile)}
    return ttnn.CBDescriptor(
        total_size=pages * page_bytes,
        core_ranges=cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_bytes, **tile_kwargs)
        ],
    )


def cb_on_tensor(index: int, tensor, dtype, page_bytes: int, pages: int, cores, tile=None) -> ttnn.CBDescriptor:
    """:func:`cb_descriptor` whose storage is ``tensor``'s L1 shard on every core of ``cores``."""

    descriptor = ttnn.cb_descriptor_from_sharded_tensor(index, tensor)
    fresh = cb_descriptor(index, dtype, page_bytes, pages, cores, tile=tile)
    descriptor.total_size = pages * page_bytes
    descriptor.core_ranges = cores
    descriptor.format_descriptors = fresh.format_descriptors
    return descriptor


def _named(named_compile_time_args) -> list[tuple[str, int]]:
    items = named_compile_time_args.items() if isinstance(named_compile_time_args, dict) else named_compile_time_args
    return [(str(name), int(value)) for name, value in items]


def _kernel(source, cores, compile_time_args, runtime_args, defines, config, named=()) -> ttnn.KernelDescriptor:
    """``named`` = named compile-time args (``get_named_compile_time_arg_val`` in the kernel), a dict or pairs."""

    return ttnn.KernelDescriptor(
        kernel_source=source,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=[int(a) for a in compile_time_args],
        named_compile_time_args=_named(named),
        defines=list(defines),
        runtime_args=[(core, [int(a) for a in args]) for core, args in runtime_args],
        config=config,
    )


def reader_kernel(source, cores, compile_time_args, runtime_args, defines=(), named=()) -> ttnn.KernelDescriptor:
    return _kernel(source, cores, compile_time_args, runtime_args, defines, ttnn.ReaderConfigDescriptor(), named)


def writer_kernel(source, cores, compile_time_args, runtime_args, defines=(), named=()) -> ttnn.KernelDescriptor:
    return _kernel(source, cores, compile_time_args, runtime_args, defines, ttnn.WriterConfigDescriptor(), named)


def data_kernel(source, cores, compile_time_args, runtime_args, defines=(), named=(), *, processor: int, noc: int):
    """A data-movement kernel on RISCV_<processor> (0 BRISC, 1 NCRISC) and NoC ``noc``; a core's two kernels take different
    NoCs."""

    config = ttnn.DataMovementConfigDescriptor(
        processor=ttnn.DataMovementProcessor.RISCV_1 if processor else ttnn.DataMovementProcessor.RISCV_0,
        noc=ttnn.NOC.NOC_1 if noc else ttnn.NOC.NOC_0,
    )
    return _kernel(source, cores, compile_time_args, runtime_args, defines, config, named)


def compute_kernel(
    source,
    cores,
    compile_time_args,
    runtime_args=(),
    defines=(),
    named=(),
    *,
    fidelity=ttnn.MathFidelity.HiFi4,
    fp32_dest: bool = False,
    approx: bool = False,
    dst_full_sync: bool = False,
    bfp8_pack_precise: bool = False,
    unpack_to_dest_fp32: Sequence[int] = (),
) -> ttnn.KernelDescriptor:
    """``unpack_to_dest_fp32`` = the CB indices unpacked to DST as exact fp32; the other CBs keep the default."""

    config = ttnn.ComputeConfigDescriptor(
        math_fidelity=fidelity,
        math_approx_mode=approx,
        fp32_dest_acc_en=fp32_dest,
        dst_full_sync_en=dst_full_sync,
        bfp8_pack_precise=bfp8_pack_precise,
    )
    if unpack_to_dest_fp32:
        modes = [ttnn.UnpackToDestMode.Default] * CB_COUNT
        for cb in unpack_to_dest_fp32:
            modes[int(cb)] = ttnn.UnpackToDestMode.UnpackToDestFp32
        vector = getattr(ttnn, "VectorUnpackToDestMode", None) or getattr(
            ttnn._ttnn.program_descriptor, "VectorUnpackToDestMode", None
        )
        config.unpack_to_dest_mode = vector(modes) if vector else modes
    return _kernel(source, cores, compile_time_args, runtime_args, defines, config, named)


def spread_rows(mesh, count: int) -> list:
    """``count`` cores as whole rows of the compute grid, the rows spread over its height. Cores that read the same pages
    should not stand side by side, but a program is dispatched per core range: 64 single cores take 40 us to launch."""

    grid = mesh.compute_with_storage_grid_size()
    width, height = int(grid.x), int(grid.y)
    rows = -(-count // width)
    if rows > height:
        raise ValueError(f"{count} cores do not fit a {width} x {height} grid")
    return [ttnn.CoreCoord(x, i * height // rows) for i in range(rows) for x in range(width)][:count]


def semaphore_descriptor(id: int, cores: ttnn.CoreRangeSet, initial: int = 0) -> ttnn.SemaphoreDescriptor:
    return ttnn.SemaphoreDescriptor(id=id, core_ranges=cores, initial_value=initial)


def program_descriptor(kernels: Sequence, cbs: Sequence = (), semaphores: Sequence = ()) -> ttnn.ProgramDescriptor:
    return ttnn.ProgramDescriptor(kernels=list(kernels), semaphores=list(semaphores), cbs=list(cbs))


def allocate(shape: Sequence[int], dtype, layout, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), dtype, layout, mesh, memory_config)


# ---------------------------------------------------------------- pinned zero-padded outputs
#
# A program that writes only row 0 of an output at rows == 1 leaves tile rows 1..31 as whatever the allocation held before.
# Row-local consumers do not care; the GDN step at ROWTRIM level 2 does (it must see finite dead rows).  A buffer allocated
# inside a trace capture cannot be zeroed once: the capture frees and reuses addresses, so another tenant of the address
# writes its bytes back in at every replay.  So the GDN decode's two row-0-only buffers (the projection;
# the gathered hidden is not pinned: a pinned gather output made the slab capture miss the program cache) are PINNED: one zero-padded tensor per (shape, dtype, layout, memory config), made eagerly before any capture
# and shared by all GDN layers (they run in stream order; each is dead before the next layer's call).  A pinned tensor is
# never deallocated (``is_pinned`` lets the model's deallocate helpers skip it) and no other tensor can take its address.

_PINNED: dict[tuple, "ttnn.Tensor"] = {}
_PINNED_IDS: set[int] = set()
_SCOPE_DEPTH = 0
_CAPTURE_DEPTH = 0


def _wrap_capture_calls() -> None:
    begin, end = ttnn.begin_trace_capture, ttnn.end_trace_capture
    if getattr(begin, "_pinned_wrapped", False):
        return

    def begin_wrapped(*args, **kwargs):
        global _CAPTURE_DEPTH
        result = begin(*args, **kwargs)
        _CAPTURE_DEPTH += 1
        return result

    def end_wrapped(*args, **kwargs):
        global _CAPTURE_DEPTH
        try:
            return end(*args, **kwargs)
        finally:
            _CAPTURE_DEPTH = max(0, _CAPTURE_DEPTH - 1)

    begin_wrapped._pinned_wrapped = True
    ttnn.begin_trace_capture, ttnn.end_trace_capture = begin_wrapped, end_wrapped


_wrap_capture_calls()


class pinned_scope:
    """Inside this scope a pin-aware program (``mm_stream``, ``mm_stream2``) at rows == 1 takes its output
    from ``pinned_output`` instead of ``allocate``.  The caller must not hold two live results of one call site."""

    def __enter__(self):
        global _SCOPE_DEPTH
        _SCOPE_DEPTH += 1

    def __exit__(self, *exc):
        global _SCOPE_DEPTH
        _SCOPE_DEPTH -= 1


def is_pinned(tensor) -> bool:
    return id(tensor) in _PINNED_IDS


def pinned_output(shape: Sequence[int], dtype, layout, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """``allocate`` for a row-0-only output; inside ``pinned_scope`` (rows == 1) the shared
    zero-padded tensor of this shape and layout.  Outside it, or when it is first asked for inside a trace capture, a plain
    allocation (not zeroed)."""

    if _SCOPE_DEPTH == 0 or int(shape[-2]) != 1:
        return allocate(shape, dtype, layout, mesh, memory_config)
    key = (tuple(int(v) for v in shape), dtype, layout, id(mesh), repr(memory_config))
    tensor = _PINNED.get(key)
    if tensor is None:
        if _CAPTURE_DEPTH:
            return allocate(shape, dtype, layout, mesh, memory_config)
        import torch

        tensor = ttnn.from_torch(  # from_torch pads the tile with zeros
            torch.zeros(tuple(shape), dtype=torch.float32),
            dtype=dtype,
            layout=layout,
            device=mesh,
            memory_config=memory_config,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        _PINNED[key] = tensor
        _PINNED_IDS.add(id(tensor))
    return tensor


def mark_pinned(tensor) -> None:
    """Declare ``tensor`` a zero padded input (tests; the model's pinned tensors come from ``pinned_output``)."""

    _PINNED_IDS.add(id(tensor))


def stamp_topology(tensor, reference, shard_dim: int | None = None):
    """Give a program's output the topology the chain's op would have produced; returns ``tensor``.

    ``reference``'s mesh and coordinates, replicated or sharded on ``shard_dim``; downstream collectives read it."""

    topology = reference.tensor_topology()
    placements = [
        ttnn.PlacementReplicate(),
        ttnn.PlacementReplicate() if shard_dim is None else ttnn.PlacementShard(shard_dim),
    ]
    tensor.update_tensor_topology(
        ttnn.TensorTopology(topology.distribution_shape(), placements, topology.mesh_coords())
    )
    return tensor


# ---------------------------------------------------------------- program metadata


@dataclass(frozen=True)
class FusedProgramMeta:
    """The written buffers of one fused program as its builder declares them.

    ``kernel`` is the registry name, ``variant`` the program form."""

    kernel: str
    variant: str
    # ``(tensor, placement)`` pairs for the written buffers: ``None`` replicated, an int the sharded dim, a tensor "as
    # that tensor's". ``run_program`` stamps them; generic_op leaves the allocation's default placement.
    outputs: tuple


def tensor_bytes(tensor) -> int:
    """The bytes of ``tensor``'s padded volume in its dtype (block floats by whole tiles)."""

    volume = math.prod(int(v) for v in _padded_shape(tensor))
    if tensor.dtype in ELEMENT_BYTES:
        return volume * ELEMENT_BYTES[tensor.dtype]
    if tensor.dtype in TILE_BYTES:
        return volume // (TILE * TILE) * TILE_BYTES[tensor.dtype]
    raise ValueError(f"no byte size for dtype {tensor.dtype}")


def in_l1(tensor) -> bool:
    """Whether ``tensor``'s buffer lives in L1 (a host fake without a memory config counts as DRAM)."""

    try:
        return tensor.memory_config().buffer_type == ttnn.BufferType.L1
    except (AttributeError, RuntimeError, TypeError):
        return False


def program_meta(
    kernel: str,
    variant: str,
    rows: int | None = None,
    *,
    reads: Iterable = (),
    writes: Iterable = (),
    partial: Iterable = (),
    flops: int = 0,
    dram_bytes: int = 0,
    l1_bytes: int = 0,
    cores: int = 0,
    outputs: Iterable = (),
) -> FusedProgramMeta:
    """The meta of one program: ``outputs`` the written buffers' declared placements.  ``rows`` and the byte/FLOP
    accounting keywords (``reads``, ``writes``, ``partial``, ``flops``, ``dram_bytes``, ``l1_bytes``, ``cores``) are
    accepted for the builders that state them and are not recorded: the census accounting is not part of this build."""

    declared = []
    for entry in outputs:
        tensor, placement = entry
        if not (placement is None or isinstance(placement, int) or hasattr(placement, "tensor_topology")):
            raise ValueError(
                f"program meta of {kernel}/{variant}: an output placement is None, a shard dim or a tensor"
            )
        declared.append((tensor, placement))
    return FusedProgramMeta(str(kernel), str(variant), tuple(declared))


def restamp_outputs(outputs, io_tensors: Sequence, result=None) -> None:
    """Give the launch's written buffers their declared placements on the first io tensor's mesh.

    ``result`` (the launch's returned handle) is stamped with the output it shares a buffer with."""

    if not outputs:
        return
    reference = next(t for t in io_tensors if hasattr(t, "tensor_topology"))
    for tensor, placement in outputs:
        targets = [tensor]
        if result is not None and result is not tensor and hasattr(result, "buffer_address"):
            if result.buffer_address() == tensor.buffer_address():
                targets.append(result)
        for target in targets:
            if placement is None or isinstance(placement, int):
                stamp_topology(target, reference, placement)
            else:
                target.update_tensor_topology(placement.tensor_topology())


@dataclass(frozen=True)
class Part:
    """A program that did not run yet: its tensors, descriptor and :func:`run_program`'s ``meta``."""

    io: tuple
    descriptor: Any
    meta: Any = None

    @property
    def cores(self) -> set:
        ranges = [r for kernel in self.descriptor.kernels for r in kernel.core_ranges.ranges()]
        return {(x, y) for r in ranges for x in range(r.start.x, r.end.x + 1) for y in range(r.start.y, r.end.y + 1)}


_COLLECTED: list | None = None


@contextlib.contextmanager
def collect():
    """Programs given to :func:`run_program` in here do not run: the list has them as :class:`Part`, for programs that do not
    need their results to run them beside themselves (:func:`join`)."""

    global _COLLECTED
    if _COLLECTED is not None:
        raise RuntimeError("programs are collected already")
    _COLLECTED = parts = []
    try:
        yield parts
    finally:
        _COLLECTED = None


def join(parts: Sequence, own: Sequence = ()) -> tuple[list, list, list, list]:
    """``(kernels, cbs, semaphores, tensors)`` of ``parts``, which share no core with each other or the ``own`` cores."""

    taken = {(int(x), int(y)) for x, y in own}
    kernels, cbs, semaphores, io = [], [], [], []
    for part in parts:
        cores = part.cores
        if cores & taken:
            raise ValueError(f"programs beside each other share the cores {sorted(cores & taken)}")
        taken |= cores
        kernels += part.descriptor.kernels
        cbs += part.descriptor.cbs
        semaphores += part.descriptor.semaphores
        io += [t for t in part.io if all(t is not other for other in io)]
    return kernels, cbs, semaphores, io


def stamp_parts(parts: Sequence) -> None:
    """What :func:`run_program` does after a program, for ``parts`` that ran beside another."""

    for part in parts:
        if part.meta is not None:
            restamp_outputs(part.meta.outputs, part.io)


def run_together(parts: Sequence) -> None:
    """``parts`` as one program."""

    kernels, cbs, semaphores, io = join(parts)
    ttnn.generic_op(io, program_descriptor(kernels, cbs=cbs, semaphores=semaphores))
    stamp_parts(parts)


def run_program(io_tensors: Sequence, descriptor, *, meta: FusedProgramMeta | None = None):
    """Inputs first, pre-allocated outputs last; returns the last tensor.

    ``descriptor`` is a ProgramDescriptor or a MeshProgramDescriptor; ``meta``'s ``outputs`` are stamped with their
    declared placements after the launch."""

    if _COLLECTED is not None:
        if not isinstance(descriptor, ttnn.ProgramDescriptor):
            raise RuntimeError("only programs that are the same on every device run beside others")
        _COLLECTED.append(Part(tuple(io_tensors), descriptor, meta))
        return io_tensors[-1]
    result = ttnn.generic_op(list(io_tensors), descriptor)
    if meta is not None:
        restamp_outputs(meta.outputs, io_tensors, result)
    return result
