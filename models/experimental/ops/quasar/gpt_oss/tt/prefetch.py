# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Prefetch the gpt-oss e2e matmuls from HBM through the tensor prefetcher.

Two switches, read on each call:

* ``PREFETCH_WITH_SPARSE_MATMUL=1`` — expert ``ttnn.sparse_matmul`` reads its weight over
  prefetcher pipes. The sparsity mask is the group selector, so only the selected experts move.
* ``PREFETCH_WITH_EXPERIMENTAL_MATMUL=1`` — dense projections (attention, router, lm_head) go
  through ``ttnn.experimental.quasar.matmul`` / ``linear`` with no program config. That is the
  call that selects the Quasar unified matmul, and the pipes' receivers are its cores.

Both use two compute nodes, the first rectangle that fits the device: ``(2, 1)`` when the grid
is at least two wide (a 3-cluster row keeps the third cluster idle; the 2-node emulator uses
both), otherwise ``(1, 2)`` on a column of three. A weight whose N is not a multiple of
``2 * tile_width``, or whose per-node slice cannot keep two K-blocks in a 1 MiB pipe, stays on
the ordinary op.

Limits:

* Device trace is not supported. Each sparse_matmul waits for its mask with a host synchronize, and a weight
  that is not yet in the two-node layout is read back to the host, both of which a trace region rejects. The
  demo turns trace off when either switch is set.
* A matmul over pipes keeps each receiver's slice of C, and its partial sums, for every row of A. A tall A (a long
  prefill) therefore runs in chunks of rows sized so both buffers fit the dataflow-buffer extent and the L1 budget;
  the outputs are joined. The sizing rounds the slice up to the planner's four compute threads and counts bf16 (or
  fp32) partial sums. It is a bound, not the planner's own check: a shape it admits can still be refused there.
* Weights should be prepared up front (``prepare_*``): that moves each once, and reserves the pipes' ring before
  the pipes exist. A weight first seen by a matmul call is moved then, once, and its original stays allocated.
* Multi-device meshes use the ordinary ops: the relayout reads a weight back without a mesh composer, which
  only works on one device.
"""

from __future__ import annotations

import os

from loguru import logger

import ttnn
from models.experimental.ops.quasar.gpt_oss.utils.general_utils import get_compute_grid_size

NUM_PREFETCH_NODES = 2
_TILE = 32
# Two K-blocks have to sit in the pipe while the matmul still has L1 for its own buffers.
_RING_BUDGET = 1 << 20
_MAX_IN0_BLOCK_W = 2

_SPARSE_FLAG = "PREFETCH_WITH_SPARSE_MATMUL"
_EXPERIMENTAL_FLAG = "PREFETCH_WITH_EXPERIMENTAL_MATMUL"

# A dataflow buffer one thread can address is at most this long (a 16-bit count of 16-byte units), which caps each
# of the C slice and the partial sums a matmul keeps per receiver.
_MAX_DFB_BYTES = 65535 * 16
# The unified matmul splits the C slice of each receiver across four compute threads and rounds its tiles up to a
# multiple of four, so a chunk is sized by the rounded count.
_COMPUTE_THREADS = 4
# Partial sums are bf16, or fp32 when the compute kernel accumulates in fp32. The matmul may alias them onto C when
# the formats match; sizing as if they were separate is the safe side.
_BF16_TILE_BYTES = 2048
_FP32_TILE_BYTES = 4096
# Share of a core's L1, after the pipes' ring, that one matmul's buffers may take. The rest is for tensors that stay
# live around the op and for the other circular buffers.
_L1_SHARE = 0.75

_sessions: dict[int, "_Session"] = {}
_warned: set[str] = set()
# Dense weights moved to the two-node layout by `prepare_dense_weight`, keyed by the id of the original. The
# original is kept so its id is not reused, and so a weight that is passed on every call moves only once.
_prepared_dense: dict[int, tuple] = {}


def sparse_matmul_prefetch_enabled() -> bool:
    return _flag(_SPARSE_FLAG)


def experimental_matmul_prefetch_enabled() -> bool:
    return _flag(_EXPERIMENTAL_FLAG)


class _Session:
    def __init__(self, device):
        self.device = device
        self.started = False
        self.space = None
        self.pipes = None
        self.ring_bytes = 0
        # The largest ring any prepared weight needs. The pipes are made at the first matmul, after every weight
        # has been prepared, so one ring serves them all.
        self.required_ring = 0
        self.receivers: list[tuple[int, int]] = []
        self.grid: tuple[int, int] = (1, 1)


def sparse_matmul(input_a, input_b, **kwargs):
    """``ttnn.sparse_matmul``, or the same call over prefetcher pipes when the flag is set."""
    if not sparse_matmul_prefetch_enabled():
        return ttnn.sparse_matmul(input_a, input_b, **kwargs)
    device = input_a.device()
    if _multi_device(device):
        _warn_once("multi-device", _MULTI_DEVICE_MESSAGE)
        return ttnn.sparse_matmul(input_a, input_b, **kwargs)
    weight = _as_grouped_weight(input_b)
    caller_config = kwargs.pop("program_config")
    program_config = _sparse_program_config(caller_config, weight)
    _ensure_started(device)
    pipes = _ensure_pipes(device, _sparse_ring_bytes(program_config, weight.dtype))
    # The prefetcher reads the mask from device memory on its own schedule, after this call has returned, not in
    # command-queue order. A mask this function makes (a DRAM copy or a per-group slice) must therefore stay
    # allocated until the device is idle, or a later allocation can reuse its address and the prefetcher reads
    # another mask: the number of experts then differs from nnz and the kernels deadlock.
    temporaries = []
    sparsity = kwargs.pop("sparsity")
    moved = _dram_mask(sparsity)
    if moved is not sparsity:
        temporaries.append(moved)
    sparsity = moved
    # The mask may have been written by an earlier op (a repeat, a slice, the copy above) that has not run yet.
    # The prefetcher reads it as soon as the request is queued, so it must be complete first.
    ttnn.synchronize_device(device)
    groups = 1
    for i in range(len(input_a.shape) - 2):
        groups *= input_a.shape[i]
    if groups == 1 or kwargs.get("is_input_a_sparse", False):
        out = _sparse_matmul_in_row_chunks(
            input_a, weight, sparsity, caller_config, program_config, pipes, device, kwargs
        )
        _release_after_idle(device, temporaries)
        return out
    # Over pipes the op reads one sparsity page, so each batch of input A (one tile group of tokens, with its own
    # mask row) is a separate call, and the weights stream once per group.
    a_shape = input_a.shape
    nnz = kwargs.pop("nnz", None)
    nnz = _split_nnz(nnz, groups)
    slices = []
    for g in range(groups):
        a_g = ttnn.slice(input_a, [0, g, 0, 0], [1, g + 1, a_shape[-2], a_shape[-1]])
        row = ttnn.slice(sparsity, [0, 0, g, 0], [1, 1, g + 1, sparsity.shape[-1]])
        s_g = _dram_mask(row)
        temporaries += [a_g, row, s_g]
        slices.append((a_g, s_g))
    ttnn.synchronize_device(device)  # every mask is written before any request reads it
    outs = []
    for a_g, s_g in slices:
        outs.append(
            ttnn.sparse_matmul(
                a_g,
                weight,
                sparsity=s_g,
                nnz=nnz,
                program_config=program_config,
                prefetcher_pipes=pipes,
                **kwargs,
            )
        )
    out = ttnn.concat(outs, dim=1, memory_config=kwargs.get("memory_config"))
    for o in outs:
        o.deallocate(True)
    _release_after_idle(device, temporaries)
    return out


def _sparse_matmul_in_row_chunks(input_a, weight, sparsity, caller_config, program_config, pipes, device, kwargs):
    """One sparse_matmul over pipes, or several over row chunks of A when one output block would not fit L1.

    Over pipes each worker computes one output block, the whole per-core output, so a tall A makes a block of
    ``per_core_M * per_core_N`` tiles, plus the partial sums. The mask is the same for every row of A (the batch
    dim is the expert dim), so each chunk takes the same mask and nnz.
    """
    # From A, as the dense path does: a caller config with a smaller per_core_M must not under-size the chunks.
    per_core_m = -(-int(input_a.shape[-2]) // _TILE)
    per_core_n = program_config.per_core_N
    c_dtype = kwargs.get("dtype") or input_a.dtype
    chunk_tiles = _sparse_chunk_tiles(
        per_core_m,
        per_core_n,
        c_dtype,
        _partial_tile_bytes(kwargs, c_dtype),
        _l1_budget(device),
    )
    if chunk_tiles >= per_core_m:
        if program_config.per_core_M != per_core_m:
            program_config = _sparse_program_config(caller_config, weight, per_core_m=per_core_m)
        return ttnn.sparse_matmul(
            input_a, weight, sparsity=sparsity, program_config=program_config, prefetcher_pipes=pipes, **kwargs
        )
    shape = [int(d) for d in input_a.shape]
    rows = shape[-2]
    chunk_rows = chunk_tiles * _TILE
    outs = []
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        chunk = ttnn.slice(input_a, [0] * (len(shape) - 2) + [start, 0], shape[:-2] + [end, shape[-1]])
        chunk_config = _sparse_program_config(caller_config, weight, per_core_m=-(-(end - start) // _TILE))
        outs.append(
            ttnn.sparse_matmul(
                chunk, weight, sparsity=sparsity, program_config=chunk_config, prefetcher_pipes=pipes, **kwargs
            )
        )
        chunk.deallocate(True)
    out = ttnn.concat(outs, dim=-2, memory_config=kwargs.get("memory_config"))
    for o in outs:
        o.deallocate(True)
    return out


def _split_nnz(nnz, groups):
    """The static nnz of one group, from the caller's nnz for all of them (``None`` stays ``None``, inferred).

    The caller's nnz counts the active experts of all groups. Splitting it evenly holds only when every group
    activates the same number of experts, as the prefill mask does (it selects every local expert for each group,
    see Experts._create_prefill_sparsity). A routing-dependent mask would give groups different counts, and a static
    nnz that differs from the mask's count deadlocks the kernels, so an uneven split is refused, not guessed.
    """
    if nnz is None:
        return None
    if nnz % groups != 0:
        raise ValueError(
            f"nnz={nnz} does not split evenly over {groups} groups; every group must have the same number of "
            "active experts, or pass nnz=None to infer the count at runtime"
        )
    return nnz // groups


def _release_after_idle(device, temporaries) -> None:
    """Wait for the device, then free ``temporaries`` (see the note in ``sparse_matmul``)."""
    if not temporaries:
        return
    ttnn.synchronize_device(device)
    for t in temporaries:
        if t.is_allocated():
            t.deallocate(True)


def _dram_mask(mask):
    """The prefetcher takes the group selector from DRAM (or one sharded L1 core), not interleaved L1."""
    if mask.is_sharded() or mask.memory_config().buffer_type != ttnn.BufferType.L1:
        return mask
    return ttnn.to_memory_config(mask, ttnn.DRAM_MEMORY_CONFIG)


def experimental_matmul(input_a, input_b, **kwargs):
    """``ttnn.matmul``, or ``ttnn.experimental.quasar.matmul`` with no program config over pipes."""
    if not experimental_matmul_prefetch_enabled():
        return ttnn.matmul(input_a, input_b, **kwargs)
    weight = prepare_dense_weight(input_b)
    if weight.memory_config().nd_shard_spec is None:
        return ttnn.matmul(input_a, input_b, **kwargs)
    return _experimental(ttnn.experimental.quasar.matmul, input_a, weight, **kwargs)


def experimental_linear(input_a, input_b, **kwargs):
    """``ttnn.linear``, or ``ttnn.experimental.quasar.linear`` with no program config over pipes."""
    if not experimental_matmul_prefetch_enabled():
        return ttnn.linear(input_a, input_b, **kwargs)
    weight = prepare_dense_weight(input_b)
    if weight.memory_config().nd_shard_spec is None:
        return ttnn.linear(input_a, input_b, **kwargs)
    return _experimental(ttnn.experimental.quasar.linear, input_a, weight, **kwargs)


def prepare_expert_weights(weights):
    """Move gate/up/down onto the two-node receiver-contiguous layout when sparse prefetch is on."""
    if not sparse_matmul_prefetch_enabled():
        return weights
    device = weights.gate_proj.device()
    if _multi_device(device):
        _warn_once("multi-device", _MULTI_DEVICE_MESSAGE)
        return weights
    for field in ("gate_proj", "up_proj", "down_proj"):
        _install(weights, field, grouped=True)
    _ensure_started(device)
    _reserve_ring(device, _expert_ring_bytes(weights.gate_proj))
    return weights


def prepare_attention_weights(weights):
    """Move QKV and the output projection onto the two-node layout when experimental prefetch is on."""
    if not experimental_matmul_prefetch_enabled():
        return weights
    if _multi_device(weights.wqkv.device()):
        _warn_once("multi-device", _MULTI_DEVICE_MESSAGE)
        return weights
    for field in ("wqkv", "o_proj"):
        _install(weights, field, grouped=False)
        _reserve_ring(getattr(weights, field).device(), _dense_ring_bytes(getattr(weights, field)))
    return weights


def prepare_dense_weight(weight):
    """Receiver-contiguous layout for one dense weight, or the weight unchanged when it cannot be split."""
    if not experimental_matmul_prefetch_enabled():
        return weight
    if weight.memory_config().nd_shard_spec is not None:
        return weight
    if _multi_device(weight.device()):
        _warn_once("multi-device", _MULTI_DEVICE_MESSAGE)
        return weight
    cached = _prepared_dense.get(id(weight))
    if cached is not None and cached[0] is weight:
        return cached[1]
    if not _width_fits(weight):
        _warn_once(
            f"dense {_shape(weight)}",
            f"PREFETCH_WITH_EXPERIMENTAL_MATMUL: leaving weight {_shape(weight)} on DRAM. "
            f"N must be a multiple of {NUM_PREFETCH_NODES * _TILE} and two K-blocks of one node's "
            f"slice must fit in {_RING_BUDGET} bytes.",
        )
        return weight
    prepared = _relayout(weight, grouped=False)
    _prepared_dense[id(weight)] = (weight, prepared)
    _reserve_ring(prepared.device(), _dense_ring_bytes(prepared))
    return prepared


def stop(device=None) -> None:
    """Stop the prefetcher. With no device, stop every one this process started."""
    keys = [id(device)] if device is not None else list(_sessions)
    for key in keys:
        session = _sessions.get(key)
        if session is None or not session.started:
            continue
        ttnn.experimental.stop_tensor_prefetcher(session.device)
        session.started = False
        session.pipes = None
        session.space = None
        session.ring_bytes = 0
        session.required_ring = 0
    _prepared_dense.clear()


def _experimental(op, input_a, weight, **kwargs):
    kwargs.pop("program_config", None)
    kwargs.pop("core_grid", None)
    memory_config = kwargs.get("memory_config")
    if memory_config is not None:
        kwargs["memory_config"] = _interleaved(memory_config)
    device = input_a.device()
    _ensure_started(device)
    n_tiles = _padded_shape(weight)[-1] // _TILE
    per_core_n = n_tiles // NUM_PREFETCH_NODES
    pipes = _ensure_pipes(device, _dense_ring_bytes(weight))
    # Each receiver holds its slice of C, and its partial sums, for every row of A at once, so a tall A runs in
    # chunks of rows that fit, and the outputs are joined.
    rows = int(input_a.shape[-2])
    c_dtype = kwargs.get("dtype") or input_a.dtype
    chunk_tiles = _dense_chunk_tiles(
        -(-rows // _TILE),
        per_core_n,
        c_dtype,
        _partial_tile_bytes(kwargs, c_dtype),
        _l1_budget(device),
    )
    chunk_rows = chunk_tiles * _TILE
    if rows <= chunk_rows:
        return op(input_a, weight, prefetcher_pipes=pipes, **kwargs)
    shape = [int(d) for d in input_a.shape]
    outs = []
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        chunk = ttnn.slice(input_a, [0] * (len(shape) - 2) + [start, 0], shape[:-2] + [end, shape[-1]])
        outs.append(op(chunk, weight, prefetcher_pipes=pipes, **kwargs))
        chunk.deallocate(True)
    out = ttnn.concat(outs, dim=-2, memory_config=kwargs.get("memory_config"))
    for o in outs:
        o.deallocate(True)
    return out


def _install(container, field: str, *, grouped: bool) -> None:
    old = getattr(container, field)
    if old.memory_config().nd_shard_spec is not None:
        return
    if not _width_fits(old):
        raise RuntimeError(
            f"{field} {_shape(old)} cannot be split across {NUM_PREFETCH_NODES} prefetch nodes: "
            f"N must be a multiple of {NUM_PREFETCH_NODES * _TILE}"
        )
    new = _relayout(old, grouped=grouped)
    object.__setattr__(container, field, new)
    old.deallocate(True)


def _as_grouped_weight(weight):
    if weight.memory_config().nd_shard_spec is not None:
        return weight
    if not _width_fits(weight):
        raise RuntimeError(
            f"PREFETCH_WITH_SPARSE_MATMUL: weight {_shape(weight)} cannot be split across "
            f"{NUM_PREFETCH_NODES} nodes"
        )
    return _relayout(weight, grouped=True)


def _relayout(weight, *, grouped: bool):
    host = ttnn.to_torch(weight)
    return ttnn.as_tensor(
        host,
        device=weight.device(),
        dtype=weight.dtype,
        layout=ttnn.TILE_LAYOUT,
        memory_config=_weight_memory_config(weight.device(), host.shape, grouped=grouped),
    )


def _weight_memory_config(device, shape, *, grouped: bool):
    banks = _dram_banks(device)
    k = int(shape[-2])
    n = int(shape[-1])
    n_per_node = n // NUM_PREFETCH_NODES
    dram_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    shard_shape = (
        [int(shape[-3]), k, n_per_node] if grouped and len(shape) >= 3 and int(shape[-3]) > 1 else [k, n_per_node]
    )
    spec = ttnn.NdShardSpec(
        ttnn.Shape(shard_shape),
        dram_grid,
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
    )
    return ttnn.MemoryConfig(ttnn.BufferType.DRAM, spec)


def _sparse_program_config(program_config, weight, per_core_m=None):
    """The caller's 1D config, placed on the two prefetch nodes with a K block the pipe can hold."""
    cols, rows = _receiver_grid(weight.device())
    n_tiles = _padded_shape(weight)[-1] // _TILE
    k_tiles = _padded_shape(weight)[-2] // _TILE
    per_core_n = n_tiles // NUM_PREFETCH_NODES
    in0_block_w = _in0_block_w(
        1 if program_config is None else getattr(program_config, "in0_block_w", 1),
        k_tiles,
        per_core_n,
        weight.dtype,
    )
    out_subblock_w = min(1 if program_config is None else getattr(program_config, "out_subblock_w", 1), 8, per_core_n)
    while per_core_n % out_subblock_w != 0:
        out_subblock_w -= 1
    if per_core_m is None:
        per_core_m = 1 if program_config is None else program_config.per_core_M
    # Over pipes each worker computes one output block, so the block is the whole per-core output.
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(cols, rows),
        in0_block_w=in0_block_w,
        out_subblock_h=1,
        out_subblock_w=out_subblock_w,
        out_block_h=per_core_m,
        out_block_w=per_core_n,
        per_core_M=per_core_m,
        per_core_N=per_core_n,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
        gather_in0=False,
        hop_cores=ttnn.CoreRangeSet([]),
        num_global_cb_receivers=rows,
        untilize_out=False,
        stream_in1=False,
    )


def _in0_block_w(requested: int, k_tiles: int, per_core_n: int, dtype) -> int:
    block = min(requested, _MAX_IN0_BLOCK_W, k_tiles)
    while block > 1 and (k_tiles % block != 0 or _block_bytes(block, per_core_n, dtype) * 2 > _RING_BUDGET):
        block -= 1
    if k_tiles % block != 0 or _block_bytes(block, per_core_n, dtype) * 2 > _RING_BUDGET:
        raise RuntimeError(
            f"no in0_block_w divides K of {k_tiles} tiles and keeps two blocks of {per_core_n} "
            f"N-tiles inside {_RING_BUDGET} bytes"
        )
    return block


def _expert_ring_bytes(weight) -> int:
    n_tiles = _padded_shape(weight)[-1] // _TILE
    k_tiles = _padded_shape(weight)[-2] // _TILE
    per_core_n = n_tiles // NUM_PREFETCH_NODES
    block = _in0_block_w(_MAX_IN0_BLOCK_W, k_tiles, per_core_n, weight.dtype)
    return _block_bytes(block, per_core_n, weight.dtype) * 2


def _l1_budget(device) -> int:
    """Bytes of one core's L1 that a matmul's output buffers may take: a share of what the pipes' ring leaves."""
    session = _sessions.get(id(device))
    ring = 0 if session is None else session.ring_bytes or session.required_ring
    l1_bank_size = ttnn._ttnn.reports.get_device_info(device).l1_bank_size
    return int(max(l1_bank_size - ring, 0) * _L1_SHARE)


def _partial_tile_bytes(kwargs, c_dtype=None) -> int:
    """Bytes of one partial-sum tile, as the planner's ``get_interm_data_format`` picks the format.

    fp32 accumulation keeps Float32 partials. Packer L1 accumulation keeps Float16_b (the planner enables it only
    with enough K chunks, which is not known here, so it is assumed whenever the config allows it, and no config
    is read as allowing it). Otherwise the partials take the output format, and Float16_b stands in for it when
    the output is block-float.
    """
    config = kwargs.get("compute_kernel_config")
    if config is not None and getattr(config, "fp32_dest_acc_en", False):
        return _FP32_TILE_BYTES
    if config is None or getattr(config, "packer_l1_acc", True):
        return _BF16_TILE_BYTES
    if c_dtype is None or c_dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b):
        return _BF16_TILE_BYTES
    return _tile_bytes(c_dtype)


def _output_slice_bytes(tiles: int, c_tile_bytes: int, partial_tile_bytes: int) -> tuple[int, int]:
    """Bytes of the C slice and of its partial sums for ``tiles`` output tiles per receiver."""
    entries = -(-tiles // _COMPUTE_THREADS) * _COMPUTE_THREADS
    return entries * c_tile_bytes, entries * partial_tile_bytes


def _chunk_tiles(rows_tiles: int, per_core_n: int, c_tile_bytes: int, partial_tile_bytes: int, l1_budget: int) -> int:
    """The most rows of tiles of A one op may take, so each receiver's C slice and partial sums fit.

    Each receiver computes every row of A for its ``per_core_n`` columns of N, so its C slice has
    ``rows * per_core_n`` tiles. Both buffers must fit the dataflow-buffer extent, and together they must fit the
    L1 budget. At least one row is always returned; whether a single row fits is for the op to say.
    """
    for rows in range(rows_tiles, 0, -1):
        c_bytes, partial_bytes = _output_slice_bytes(rows * per_core_n, c_tile_bytes, partial_tile_bytes)
        if max(c_bytes, partial_bytes) <= _MAX_DFB_BYTES and c_bytes + partial_bytes <= l1_budget:
            return rows
    return 1


def _dense_chunk_tiles(rows_tiles: int, per_core_n: int, c_dtype, partial_tile_bytes: int, l1_budget: int) -> int:
    return _chunk_tiles(rows_tiles, per_core_n, _tile_bytes(c_dtype), partial_tile_bytes, l1_budget)


def _sparse_chunk_tiles(rows_tiles: int, per_core_n: int, c_dtype, partial_tile_bytes: int, l1_budget: int) -> int:
    return _chunk_tiles(rows_tiles, per_core_n, _tile_bytes(c_dtype), partial_tile_bytes, l1_budget)


def _dense_ring_bytes(weight) -> int:
    per_core_n = (_padded_shape(weight)[-1] // _TILE) // NUM_PREFETCH_NODES
    return _block_bytes(1, per_core_n, weight.dtype) * 2


def _reserve_ring(device, ring_bytes: int) -> None:
    session = _sessions.setdefault(id(device), _Session(device))
    session.required_ring = max(session.required_ring, ring_bytes)


def _multi_device(device) -> bool:
    return hasattr(device, "get_num_devices") and device.get_num_devices() > 1


_MULTI_DEVICE_MESSAGE = "prefetch switches are ignored on a multi-device mesh: weights stay on the ordinary ops"


def _sparse_ring_bytes(program_config, dtype) -> int:
    return _block_bytes(program_config.in0_block_w, program_config.per_core_N, dtype) * 2


def _ensure_started(device) -> None:
    session = _sessions.setdefault(id(device), _Session(device))
    if session.started:
        return
    if not ttnn.experimental.is_tensor_prefetcher_supported(device):
        raise RuntimeError(
            "PREFETCH_WITH_SPARSE_MATMUL / PREFETCH_WITH_EXPERIMENTAL_MATMUL need a device whose "
            "tensor prefetcher can run"
        )
    ttnn.experimental.start_tensor_prefetcher(device)
    session.started = True


def _ensure_pipes(device, ring_bytes: int):
    session = _sessions.setdefault(id(device), _Session(device))
    ring_bytes = max(ring_bytes, 4096, session.required_ring)
    if session.pipes is not None:
        if session.ring_bytes < ring_bytes:
            raise RuntimeError(
                f"prefetcher pipes were created with a {session.ring_bytes} byte ring; this matmul needs {ring_bytes}"
            )
        return session.pipes
    receivers, (cols, rows) = _receivers(device)
    banks = _dram_banks(device)
    if banks == 1:
        bank_to_receivers = [(0, _core_ranges(receivers))]
    else:
        bank_to_receivers = [(bank, _core_ranges([receivers[bank]])) for bank in range(banks)]
    receiver_domain = _core_ranges(receivers)
    session.space = ttnn.experimental.create_prefetcher_pipe_space(
        device,
        sender_cores=ttnn.CoreRangeSet(set()),
        receiver_domain=receiver_domain,
        ring_size=ring_bytes,
        max_receivers_per_pipe=max(receivers.num_cores() for _, receivers in bank_to_receivers),
        num_dram_senders=2 * banks,
    )
    session.pipes = ttnn.experimental.create_prefetcher_pipes_for_tensor_prefetcher(
        session.space, bank_to_receivers, support_multi_receiver_shards=False
    )
    session.ring_bytes = ring_bytes
    session.receivers = receivers
    session.grid = (cols, rows)
    logger.info(
        f"gpt-oss prefetch: {NUM_PREFETCH_NODES} compute nodes on grid {cols}x{rows}, "
        f"{banks} DRAM bank(s), ring {ring_bytes} bytes"
    )
    return session.pipes


def _receivers(device) -> tuple[list[tuple[int, int]], tuple[int, int]]:
    cols, rows = _receiver_grid(device)
    cores = [(x, y) for y in range(rows) for x in range(cols)]
    return cores, (cols, rows)


def _receiver_grid(device) -> tuple[int, int]:
    grid = get_compute_grid_size(device)
    if grid.x >= NUM_PREFETCH_NODES:
        return NUM_PREFETCH_NODES, 1
    if grid.y >= NUM_PREFETCH_NODES:
        return 1, NUM_PREFETCH_NODES
    raise RuntimeError(f"prefetch uses {NUM_PREFETCH_NODES} compute nodes; this device grid is {grid.x}x{grid.y}")


def _dram_banks(device) -> int:
    dram = device.dram_grid_size()
    banks = max(int(dram.x), 1)
    # Two nodes share one bank when the device has a single DRAM channel, and take one bank each
    # when it has more. Extra banks stay unused so the shard map matches the two receivers.
    return min(banks, NUM_PREFETCH_NODES)


def _core_ranges(cores: list[tuple[int, int]]):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])


def _width_fits(weight) -> bool:
    n = _padded_shape(weight)[-1]
    if n % (NUM_PREFETCH_NODES * _TILE) != 0:
        return False
    per_core_n = (n // _TILE) // NUM_PREFETCH_NODES
    return _block_bytes(1, per_core_n, weight.dtype) * 2 <= _RING_BUDGET


def _padded_shape(weight):
    return weight.padded_shape if hasattr(weight, "padded_shape") else weight.shape


def _shape(weight) -> tuple:
    return tuple(int(dim) for dim in weight.shape)


def _block_bytes(k_tiles: int, n_tiles: int, dtype) -> int:
    return k_tiles * n_tiles * _tile_bytes(dtype)


def _tile_bytes(dtype) -> int:
    if dtype == ttnn.bfloat8_b:
        return 1088
    if dtype == ttnn.bfloat4_b:
        return 576
    return 2048


def _interleaved(memory_config):
    layout = getattr(memory_config, "memory_layout", None)
    if layout is not None and layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        return ttnn.DRAM_MEMORY_CONFIG
    return memory_config


def _flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in {"1", "true", "yes"}


def _warn_once(key: str, message: str) -> None:
    if key in _warned:
        return
    _warned.add(key)
    logger.warning(message)
