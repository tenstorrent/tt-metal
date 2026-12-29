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

* Device trace capture is supported when ``zero_sync_enabled()`` is True (the default on runtimes with hardware op
  signals). Set ``GPT_OSS_PREFETCH_ZERO_SYNC=0`` to fall back to host synchronization, which disables trace capture.
* A matmul over pipes keeps each receiver's slice of C, and its partial sums, for every row of A. A tall A (a long
  prefill) therefore runs in chunks of rows sized so both buffers fit the dataflow-buffer extent and the L1 budget;
  the outputs are joined. The sizing rounds the slice up to the planner's four compute threads and counts bf16 (or
  fp32) partial sums. It is a bound, not the planner's own check: a shape it admits can still be refused there.
* Weights should be loaded directly into ``weight_memory_config_for_load(...)`` (zero-copy native ``NdShardSpec``
  caching) and registered up front via ``prepare_*`` so each weight reserves the pipes' ring before the pipes exist.
  Multi-device meshes (e.g. ``1x8`` TP=8) use the same per-device ``NdShardSpec`` layout on every chip; any weight not
  loaded natively is relaid out per device via ``get_device_tensors`` + ``ShardTensorToMesh``.
"""

from __future__ import annotations

import os

import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_quasar
from models.experimental.ops.quasar.gpt_oss.utils.general_utils import get_compute_grid_size
from models.experimental.ops.quasar.gpt_oss.utils.quasar_dtype import is_mx_dtype, resolve_quasar_dtype

NUM_PREFETCH_NODES = 2
_NODES_ENV = "GPT_OSS_PREFETCH_NODES"
_DRAM_BANKS_ENV = "GPT_OSS_PREFETCH_DRAM_BANKS"
_ZERO_SYNC_ENV = "GPT_OSS_PREFETCH_ZERO_SYNC"
_INDEXED_DECODE_ENV = "GPT_OSS_PREFETCH_INDEXED_DECODE"
_MASK_SLOTS_ENV = "GPT_OSS_PREFETCH_MASK_SLOTS"
_DEFAULT_MASK_RING_SLOTS = 128
_OP_SIGNAL_ID = 0
_MAX_TILE_INDEX_LIST = 16  # face_width of a 32x32 tile (sparse_matmul TILE indices limit)
_TILE = 32
# Two K-blocks have to sit in the pipe while the matmul still has L1 for its own buffers.
_RING_BUDGET = 1 << 20
# Default ring expansion target: 16 K-blocks (capped at 512 KiB by default so 3 MiB Saturn L1 keeps
# >2.5 MiB headroom) lets the Dispatch-Engine pusher batch multi-block runs (half_ring = 8 vs 1 at 2
# blocks, measured 1.60x faster / -37.5% cycles on qsr_perf). Override via GPT_OSS_PREFETCH_RING_BLOCKS.
_RING_BLOCKS_ENV = "GPT_OSS_PREFETCH_RING_BLOCKS"
_DEFAULT_RING_BLOCKS = 16
_DEFAULT_RING_EXPANSION_CAP = _RING_BUDGET // 2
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


def zero_sync_enabled() -> bool:
    """Whether ``sparse_matmul`` orders masks via hardware op signals + persistent DRAM slots.

    Enabled by default when ``signal_tensor_prefetcher`` and ``queue_tensor_prefetcher_wait_for_signal``
    are available so prefetched decode needs zero host ``synchronize_device`` calls and can be trace-captured.
    Set ``GPT_OSS_PREFETCH_ZERO_SYNC=0`` to fall back to host synchronization.
    """
    raw = os.environ.get(_ZERO_SYNC_ENV, "").strip().lower()
    if raw in {"0", "false", "no"}:
        return False
    return hasattr(ttnn.experimental, "signal_tensor_prefetcher") and hasattr(
        ttnn.experimental, "queue_tensor_prefetcher_wait_for_signal"
    )


def indexed_decode_enabled() -> bool:
    """Whether B=1 MoE decode routes via ``ttnn.topk(..., prefetcher_signal_id=...)`` + ``INDEX_LIST``.

    Enabled by default on Quasar when sparse prefetch and zero-sync op signals are active so B=1
    decode skips mask staging/scatter and runs compact ``[1, k, ...]`` expert tensors.
    Set ``GPT_OSS_PREFETCH_INDEXED_DECODE=0`` to fall back to mask-mode decode.
    """
    raw = os.environ.get(_INDEXED_DECODE_ENV, "").strip().lower()
    if raw in {"0", "false", "no"}:
        return False
    return is_quasar() and sparse_matmul_prefetch_enabled() and zero_sync_enabled()


def index_signal_id() -> int:
    """Op signal id raised by ``ttnn.topk(..., prefetcher_signal_id=...)`` for indexed decode."""
    return _OP_SIGNAL_ID


def ensure_started(device) -> bool:
    """Ensure the Tensor prefetcher is running on ``device`` (needed before ``topk(prefetcher_signal_id=...)``)."""
    _ensure_started(device)
    return True


def weight_fits_sparse_prefetch(weight) -> bool:
    """True when ``weight`` can run over sparse prefetcher pipes."""
    if not sparse_matmul_prefetch_enabled():
        return False
    device = weight.device()
    if weight.memory_config().nd_shard_spec is not None:
        return True
    return _width_fits(weight, nodes=num_prefetch_nodes(device))


def mark_indices_signaled(device, indices, signal_id: int = _OP_SIGNAL_ID) -> None:
    """Record that ``indices`` was written by an op (e.g. ``ttnn.topk``) that already raised ``signal_id``."""
    session = _sessions.get(id(device))
    if session is None:
        session = _Session(device)
        _sessions[id(device)] = session
    session.ready_indices.pop(id(indices), None)
    session.signaled_indices[id(indices)] = (indices, signal_id)


def clear_indices_state(device, indices) -> None:
    """Drop pending/ready signal state for ``indices`` after its MoE decode projections finish."""
    session = _sessions.get(id(device))
    if session is None:
        return
    session.signaled_indices.pop(id(indices), None)
    session.ready_indices.pop(id(indices), None)


def _mask_ring_slots() -> int:
    raw = os.environ.get(_MASK_SLOTS_ENV, "").strip()
    if not raw:
        return _DEFAULT_MASK_RING_SLOTS
    slots = int(raw)
    if slots < 1:
        raise ValueError(f"{_MASK_SLOTS_ENV} must be >= 1, got {slots}")
    return slots


def cache_dir_suffix(device) -> str:
    """Suffix isolating receiver-contiguous prefetch weight caches from ordinary DRAM caches."""
    sparse = sparse_matmul_prefetch_enabled()
    dense = experimental_matmul_prefetch_enabled()
    if not (sparse or dense):
        return ""
    mode = ("s" if sparse else "") + ("d" if dense else "")
    nodes = num_prefetch_nodes(device)
    banks = _dram_banks(device, nodes=nodes)
    return f"_prefetch_{mode}_n{nodes}_b{banks}"


def weight_memory_config_for_load(device, shape: tuple[int, ...], dtype, *, grouped: bool):
    """MemoryConfig for loading a weight directly into receiver-contiguous DRAM layout.

    Returns ``NdShardSpec`` DRAM MemoryConfig when prefetching is enabled for this weight kind and
    the per-device ``shape`` fits the current node/ring budget (on both single-chip and multi-device
    meshes). Passing this to ``ttnn.as_tensor`` stores and reloads the sharded layout natively in
    ``TT_CACHE_PATH``, eliminating the ``_relayout()`` host round-trip in ``prepare_*``.
    """
    enabled = sparse_matmul_prefetch_enabled() if grouped else experimental_matmul_prefetch_enabled()
    if not enabled:
        return ttnn.DRAM_MEMORY_CONFIG
    nodes = num_prefetch_nodes(device)
    effective_dtype = resolve_quasar_dtype(dtype) if is_quasar() else dtype
    if not _width_fits_shape(shape, effective_dtype, nodes=nodes):
        return ttnn.DRAM_MEMORY_CONFIG
    return _weight_memory_config(device, shape, grouped=grouped, nodes=nodes)


def num_prefetch_nodes(device=None) -> int:
    """Number of compute nodes receiving prefetched weight shards.

    Controlled by ``GPT_OSS_PREFETCH_NODES`` (default ``NUM_PREFETCH_NODES`` = 2):
    an integer >= 1 (e.g. 3 for Saturn 1x3, 8/16/32 for fast QSR ttsim) or
    ``auto``/``max`` to use every compute core on ``device``.
    """
    raw = os.environ.get(_NODES_ENV, "").strip().lower()
    if not raw:
        return NUM_PREFETCH_NODES
    if raw in {"auto", "max"}:
        if device is None:
            raise ValueError(f"{_NODES_ENV}={raw!r} requires a device to resolve the compute grid")
        grid = get_compute_grid_size(device)
        return max(int(grid.x) * int(grid.y), 1)
    nodes = int(raw)
    if nodes < 1:
        raise ValueError(f"{_NODES_ENV} must be >= 1, got {nodes}")
    return nodes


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
        self.mask_rings: dict[tuple[tuple[int, ...], object], list] = {}
        self.mask_cursors: dict[tuple[tuple[int, ...], object], int] = {}
        self.signaled_indices: dict[int, tuple[object, int]] = {}
        self.ready_indices: dict[int, object] = {}

    def next_mask_slot(self, shape: tuple[int, ...], dtype):
        """Return the next persistent DRAM ROW_MAJOR mask slot for ``(shape, dtype)``.

        Slots are allocated once during eager warmup and kept allocated until ``stop()``, so their
        device addresses never change or get reused during trace capture / replay.
        """
        key = (shape, dtype)
        ring = self.mask_rings.get(key)
        if ring is None:
            num_slots = _mask_ring_slots()
            zeros = torch.zeros(shape, dtype=torch.bfloat16)
            mesh_kwargs = {"mesh_mapper": ttnn.ReplicateTensorToMesh(self.device)} if _multi_device(self.device) else {}
            ring = [
                ttnn.from_torch(
                    zeros,
                    device=self.device,
                    dtype=dtype,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    **mesh_kwargs,
                )
                for _ in range(num_slots)
            ]
            self.mask_rings[key] = ring
            self.mask_cursors[key] = 0
        idx = self.mask_cursors[key]
        self.mask_cursors[key] = (idx + 1) % len(ring)
        return ring[idx]

    def release_masks(self) -> None:
        for ring in self.mask_rings.values():
            for slot in ring:
                if slot.is_allocated():
                    slot.deallocate(True)
        self.mask_rings.clear()
        self.mask_cursors.clear()
        self.signaled_indices.clear()
        self.ready_indices.clear()


def _stage_mask_zero_sync(device, session: _Session, mask):
    """Copy a 1-row sparsity mask into a persistent DRAM slot and order the prefetcher with an op signal."""
    shape = tuple(int(d) for d in mask.shape)
    slot = session.next_mask_slot(shape, mask.dtype)
    ttnn.copy(mask, slot)
    ttnn.experimental.signal_tensor_prefetcher(device, _OP_SIGNAL_ID)
    ttnn.experimental.queue_tensor_prefetcher_wait_for_signal(device, _OP_SIGNAL_ID, capture_into_trace=True)
    return slot


def _order_indices_zero_sync(device, session: _Session, indices) -> None:
    """Order an ``INDEX_LIST`` prefetch request behind the op that wrote ``indices``, with zero host sync.

    - If ``mark_indices_signaled`` was called (e.g. ``ttnn.topk(..., prefetcher_signal_id=s)``), the first
      projection queues a single ``queue_tensor_prefetcher_wait_for_signal(s, capture_into_trace=True)``
      and marks ``indices`` ready; subsequent projections reusing the same unmodified ``indices`` buffer
      skip both signal and wait because the prefetcher FIFO executes strictly in order.
    - Otherwise (standalone caller), emits ``signal_tensor_prefetcher`` + ``wait_for_signal``.
    """
    key = id(indices)
    if session.ready_indices.get(key) is indices:
        return
    pending = session.signaled_indices.get(key)
    if pending is not None and pending[0] is indices:
        _, sig_id = session.signaled_indices.pop(key)
        ttnn.experimental.queue_tensor_prefetcher_wait_for_signal(device, sig_id, capture_into_trace=True)
        session.ready_indices[key] = indices
        return
    ttnn.experimental.signal_tensor_prefetcher(device, _OP_SIGNAL_ID)
    ttnn.experimental.queue_tensor_prefetcher_wait_for_signal(device, _OP_SIGNAL_ID, capture_into_trace=True)


def _align_mxfp4_input_a(input_a, weight, kwargs):
    """On Quasar, MXFP4 matmuls use the 2x-packed SrcB path which requires both operands in MXFP4.

    When casting ``input_a`` to MXFP4, preserve its original dtype as the output ``dtype`` unless
    the caller already specified ``dtype`` or ``optional_output_tensor`` so outputs are not
    silently quantized to FP4.
    """
    mxfp4 = getattr(ttnn, "mxfp4", None)
    if mxfp4 is not None and weight.dtype == mxfp4 and input_a.dtype != mxfp4:
        if kwargs.get("dtype") is None and kwargs.get("optional_output_tensor") is None:
            kwargs["dtype"] = input_a.dtype
        return ttnn.typecast(input_a, mxfp4), True
    return input_a, False


def sparse_matmul(input_a, input_b, **kwargs):
    """``ttnn.sparse_matmul``, or the same call over prefetcher pipes when the flag is set."""
    input_a, cast_a = _align_mxfp4_input_a(input_a, input_b, kwargs)
    try:
        if not sparse_matmul_prefetch_enabled():
            return ttnn.sparse_matmul(input_a, input_b, **kwargs)
        device = input_a.device()
        weight = _as_grouped_weight(input_b)
        if weight is None:
            return ttnn.sparse_matmul(input_a, input_b, **kwargs)
        caller_config = kwargs.pop("program_config")
        program_config = _sparse_program_config(caller_config, weight)
        _ensure_started(device)
        session = _sessions[id(device)]
        if session.pipes is None:
            _reserve_ring(device, _expert_ring_bytes(weight))
        pipes = _ensure_pipes(device, _sparse_ring_bytes(program_config, weight.dtype))
        sparsity = kwargs.pop("sparsity")
        groups = 1
        for i in range(len(input_a.shape) - 2):
            groups *= input_a.shape[i]

        if zero_sync_enabled():
            indices = kwargs.get("indices")
            if indices is not None:
                kwargs.pop("nnz", None)
                _order_indices_zero_sync(device, session, indices)
                return _sparse_matmul_in_row_chunks(
                    input_a, weight, sparsity, caller_config, program_config, pipes, device, kwargs
                )
            if groups == 1 or kwargs.get("is_input_a_sparse", False):
                staged = _stage_mask_zero_sync(device, session, sparsity)
                return _sparse_matmul_in_row_chunks(
                    input_a, weight, staged, caller_config, program_config, pipes, device, kwargs
                )
            a_shape = input_a.shape
            nnz = _split_nnz(kwargs.pop("nnz", None), groups)
            outs = []
            for g in range(groups):
                a_g = ttnn.slice(input_a, [0, g, 0, 0], [1, g + 1, a_shape[-2], a_shape[-1]])
                row = ttnn.slice(sparsity, [0, 0, g, 0], [1, 1, g + 1, sparsity.shape[-1]])
                s_g = _stage_mask_zero_sync(device, session, row)
                row.deallocate(True)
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
                a_g.deallocate(True)
            out = ttnn.concat(outs, dim=1, memory_config=kwargs.get("memory_config"))
            for o in outs:
                o.deallocate(True)
            return out

        # Legacy host-sync fallback (GPT_OSS_PREFETCH_ZERO_SYNC=0 or older runtime without op signals).
        temporaries = []
        if kwargs.get("indices") is not None:
            kwargs.pop("nnz", None)
        else:
            moved = _dram_mask(sparsity)
            if moved is not sparsity:
                temporaries.append(moved)
            sparsity = moved
        ttnn.synchronize_device(device)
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
    finally:
        if cast_a and input_a.is_allocated():
            input_a.deallocate(True)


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
    input_a, cast_a = _align_mxfp4_input_a(input_a, input_b, kwargs)
    try:
        if not experimental_matmul_prefetch_enabled():
            return ttnn.matmul(input_a, input_b, **kwargs)
        weight = prepare_dense_weight(input_b)
        if weight.memory_config().nd_shard_spec is None:
            return ttnn.matmul(input_a, input_b, **kwargs)
        return _experimental(ttnn.experimental.quasar.matmul, input_a, weight, **kwargs)
    finally:
        if cast_a and input_a.is_allocated():
            input_a.deallocate(True)


def experimental_linear(input_a, input_b, **kwargs):
    """``ttnn.linear``, or ``ttnn.experimental.quasar.linear`` with no program config over pipes."""
    input_a, cast_a = _align_mxfp4_input_a(input_a, input_b, kwargs)
    try:
        if not experimental_matmul_prefetch_enabled():
            return ttnn.linear(input_a, input_b, **kwargs)
        weight = prepare_dense_weight(input_b)
        if weight.memory_config().nd_shard_spec is None:
            return ttnn.linear(input_a, input_b, **kwargs)
        return _experimental(ttnn.experimental.quasar.linear, input_a, weight, **kwargs)
    finally:
        if cast_a and input_a.is_allocated():
            input_a.deallocate(True)


def prepare_expert_weights(weights):
    """Move gate/up/down onto the receiver-contiguous layout when sparse prefetch is on."""
    if not sparse_matmul_prefetch_enabled():
        return weights
    device = weights.gate_proj.device()
    installed_fields = []
    for field in ("gate_proj", "up_proj", "down_proj"):
        if _install(weights, field, grouped=True):
            installed_fields.append(field)
    if installed_fields:
        _ensure_started(device)
        for field in installed_fields:
            _reserve_ring(device, _expert_ring_bytes(getattr(weights, field)))
    return weights


def prepare_attention_weights(weights):
    """Move QKV and the output projection onto the receiver-contiguous layout when experimental prefetch is on."""
    if not experimental_matmul_prefetch_enabled():
        return weights
    for field in ("wqkv", "o_proj"):
        if _install(weights, field, grouped=False):
            weight = getattr(weights, field)
            _reserve_ring(weight.device(), _dense_ring_bytes(weight))
    return weights


def prepare_dense_weight(weight):
    """Receiver-contiguous layout for one dense weight, or the weight unchanged when it cannot be split."""
    if not experimental_matmul_prefetch_enabled():
        return weight
    if weight.memory_config().nd_shard_spec is not None:
        _reserve_ring(weight.device(), _dense_ring_bytes(weight))
        return weight
    cached = _prepared_dense.get(id(weight))
    if cached is not None and cached[0] is weight:
        return cached[1]
    nodes = num_prefetch_nodes(weight.device())
    if not _width_fits(weight, nodes=nodes):
        _warn_once(
            f"dense {_shape(weight)} nodes={nodes}",
            f"PREFETCH_WITH_EXPERIMENTAL_MATMUL: leaving weight {_shape(weight)} on DRAM. "
            f"N must be a multiple of {nodes * _TILE} and two K-blocks of one node's "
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
        session.release_masks()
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
    nodes = num_prefetch_nodes(device)
    n_tiles = _padded_shape(weight)[-1] // _TILE
    per_core_n = n_tiles // nodes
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


def _install(container, field: str, *, grouped: bool) -> bool:
    old = getattr(container, field)
    if old.memory_config().nd_shard_spec is not None:
        return True
    nodes = num_prefetch_nodes(old.device())
    if not _width_fits(old, nodes=nodes):
        flag = _SPARSE_FLAG if grouped else _EXPERIMENTAL_FLAG
        _warn_once(
            f"{field} {_shape(old)} nodes={nodes}",
            f"{flag}: leaving {field} {_shape(old)} on DRAM. "
            f"N must be a multiple of {nodes * _TILE} and two K-blocks of one node's "
            f"slice must fit in {_RING_BUDGET} bytes.",
        )
        return False
    new = _relayout(old, grouped=grouped)
    object.__setattr__(container, field, new)
    old.deallocate(True)
    return True


def _as_grouped_weight(weight):
    if weight.memory_config().nd_shard_spec is not None:
        return weight
    nodes = num_prefetch_nodes(weight.device())
    if not _width_fits(weight, nodes=nodes):
        _warn_once(
            f"sparse {_shape(weight)} nodes={nodes}",
            f"{_SPARSE_FLAG}: leaving weight {_shape(weight)} on DRAM. "
            f"N must be a multiple of {nodes * _TILE} and two K-blocks of one node's "
            f"slice must fit in {_RING_BUDGET} bytes.",
        )
        return None
    return _relayout(weight, grouped=True)


def _relayout(weight, *, grouped: bool):
    device = weight.device()
    padded_shape = tuple(int(d) for d in _padded_shape(weight))
    if _multi_device(device):
        shards = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(ttnn.from_device(weight))]
        stacked = torch.cat(shards, dim=0)
        relaid = ttnn.as_tensor(
            stacked,
            device=device,
            dtype=weight.dtype,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(device, dim=0),
            memory_config=_weight_memory_config(device, padded_shape, grouped=grouped),
        )
        relaid.update_tensor_topology(weight.tensor_topology())
        return relaid
    host = ttnn.to_torch(weight)
    return ttnn.as_tensor(
        host,
        device=device,
        dtype=weight.dtype,
        layout=ttnn.TILE_LAYOUT,
        memory_config=_weight_memory_config(device, padded_shape, grouped=grouped),
    )


def _weight_memory_config(device, shape, *, grouped: bool, nodes: int | None = None):
    n_nodes = num_prefetch_nodes(device) if nodes is None else nodes
    banks = _dram_banks(device, nodes=n_nodes)
    k = -(-int(shape[-2]) // _TILE) * _TILE
    n = -(-int(shape[-1]) // _TILE) * _TILE
    n_per_node = n // n_nodes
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
    """The caller's 1D config, placed on the prefetch nodes with a K block the pipe can hold."""
    nodes = num_prefetch_nodes(weight.device())
    cols, rows = _receiver_grid(weight.device(), nodes=nodes)
    n_tiles = _padded_shape(weight)[-1] // _TILE
    k_tiles = _padded_shape(weight)[-2] // _TILE
    per_core_n = n_tiles // nodes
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


def _ring_blocks_target() -> tuple[int, int]:
    """Return ``(target_blocks, expansion_cap_bytes)`` for sizing PrefetcherPipe rings."""
    raw = os.environ.get(_RING_BLOCKS_ENV, "").strip()
    if not raw:
        return _DEFAULT_RING_BLOCKS, _DEFAULT_RING_EXPANSION_CAP
    blocks = int(raw)
    if blocks < 2:
        raise ValueError(f"{_RING_BLOCKS_ENV} must be >= 2, got {blocks}")
    return blocks, min(_RING_BUDGET, _MAX_DFB_BYTES)


def _ring_bytes_for_block(block_bytes: int) -> int:
    """Size a pipe ring to an even multiple of ``block_bytes`` (>= 2 blocks) within the ring cap.

    With only 2 K-blocks, ``tensor_prefetcher_pusher`` clamps ``max_run_blocks = half_ring = 1``
    and stalls on per-block credit polling. Expanding up to 16 K-blocks (capped at 512 KiB by
    default, or ``_RING_BUDGET`` when overridden) eliminates that stall without eating into the
    2-block minimum for large BF16 blocks.
    """
    target, cap = _ring_blocks_target()
    even_blocks = max(2, (min(target, cap // block_bytes) // 2) * 2)
    return block_bytes * even_blocks


def _expert_ring_bytes(weight) -> int:
    nodes = num_prefetch_nodes(weight.device())
    n_tiles = _padded_shape(weight)[-1] // _TILE
    k_tiles = _padded_shape(weight)[-2] // _TILE
    per_core_n = n_tiles // nodes
    block = _in0_block_w(_MAX_IN0_BLOCK_W, k_tiles, per_core_n, weight.dtype)
    return max(
        _ring_bytes_for_block(_block_bytes(k_block, per_core_n, weight.dtype))
        for k_block in range(1, block + 1)
        if k_tiles % k_block == 0
    )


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
    if c_dtype is None or c_dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b) or is_mx_dtype(c_dtype):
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


def _dense_ring_bytes(weight, nodes: int | None = None) -> int:
    n_nodes = num_prefetch_nodes(weight.device()) if nodes is None else nodes
    per_core_n = (_padded_shape(weight)[-1] // _TILE) // n_nodes
    return _ring_bytes_for_block(_block_bytes(1, per_core_n, weight.dtype))


def _reserve_ring(device, ring_bytes: int) -> None:
    session = _sessions.setdefault(id(device), _Session(device))
    session.required_ring = max(session.required_ring, ring_bytes)


def _multi_device(device) -> bool:
    return hasattr(device, "get_num_devices") and device.get_num_devices() > 1


def _sparse_ring_bytes(program_config, dtype) -> int:
    return _ring_bytes_for_block(_block_bytes(program_config.in0_block_w, program_config.per_core_N, dtype))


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
    nodes = num_prefetch_nodes(device)
    receivers, (cols, rows) = _receivers(device, nodes=nodes)
    banks = _dram_banks(device, nodes=nodes)
    bank_to_receivers = [(bank, _core_ranges(cores)) for bank, cores in _bank_to_receivers(receivers, banks)]
    receiver_domain = _core_ranges(receivers)
    session.space = ttnn.experimental.create_prefetcher_pipe_space(
        device,
        sender_cores=ttnn.CoreRangeSet(set()),
        receiver_domain=receiver_domain,
        ring_size=ring_bytes,
        max_receivers_per_pipe=max(cores.num_cores() for _, cores in bank_to_receivers),
        num_dram_senders=2 * banks,
    )
    session.pipes = ttnn.experimental.create_prefetcher_pipes_for_tensor_prefetcher(
        session.space, bank_to_receivers, support_multi_receiver_shards=False
    )
    session.ring_bytes = ring_bytes
    session.receivers = receivers
    session.grid = (cols, rows)
    logger.info(
        f"gpt-oss prefetch: {nodes} compute nodes on grid {cols}x{rows}, "
        f"{banks} DRAM bank(s), ring {ring_bytes} bytes"
    )
    return session.pipes


def _bank_to_receivers(receivers: list[tuple[int, int]], banks: int) -> list[tuple[int, list[tuple[int, int]]]]:
    """Pair each DRAM bank with its strided receivers matching ROUND_ROBIN_1D slab placement."""
    if banks < 1 or len(receivers) % banks != 0:
        raise ValueError(
            f"prefetch topology requires uniform receivers per bank: {len(receivers)} receivers vs {banks} banks"
        )
    per_bank = len(receivers) // banks
    return [(bank, [receivers[bank + slab * banks] for slab in range(per_bank)]) for bank in range(banks)]


def _receivers(device, nodes: int | None = None) -> tuple[list[tuple[int, int]], tuple[int, int]]:
    cols, rows = _receiver_grid(device, nodes=nodes)
    cores = [(x, y) for y in range(rows) for x in range(cols)]
    return cores, (cols, rows)


def _receiver_grid(device, nodes: int | None = None) -> tuple[int, int]:
    n = num_prefetch_nodes(device) if nodes is None else nodes
    grid = get_compute_grid_size(device)
    max_x, max_y = int(grid.x), int(grid.y)
    for cols in range(min(n, max_x), 0, -1):
        if n % cols == 0:
            rows = n // cols
            if rows <= max_y:
                return cols, rows
    raise RuntimeError(f"prefetch uses {n} compute nodes; no rectangle fits device grid {max_x}x{max_y}")


def _dram_banks(device, nodes: int | None = None) -> int:
    n = num_prefetch_nodes(device) if nodes is None else nodes
    dram = device.dram_grid_size()
    available = max(int(dram.x), 1)
    raw = os.environ.get(_DRAM_BANKS_ENV, "").strip()
    if raw:
        banks = int(raw)
        if not (1 <= banks <= available):
            raise ValueError(f"{_DRAM_BANKS_ENV}={banks} out of range for device with {available} DRAM bank(s)")
        if n % banks != 0:
            raise ValueError(
                f"{_DRAM_BANKS_ENV}={banks} must divide {n} prefetch compute nodes "
                "for uniform receiver-contiguous pipes"
            )
        return banks
    # TensorPrefetcherManager requires every DRAM bank in the topology to serve the exact same
    # number of receivers (total_receivers % num_banks == 0). Pick the largest divisor of `n`
    # that fits the device's DRAM bank count (e.g. 2 on 2-bank 2-node, 3 on 3/8/12-bank 3-node,
    # 1 on 2-bank 3-node, and 8 on 8-bank 32 GiB ttsim with 8/16/32 nodes).
    for banks in range(min(available, n), 0, -1):
        if n % banks == 0:
            return banks
    return 1


def _core_ranges(cores: list[tuple[int, int]]):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])


def _width_fits_shape(shape, dtype, *, nodes: int) -> bool:
    n = int(shape[-1])
    if n % (nodes * _TILE) != 0:
        return False
    per_core_n = (n // _TILE) // nodes
    return _block_bytes(1, per_core_n, dtype) * 2 <= _RING_BUDGET


def _width_fits(weight, nodes: int | None = None) -> bool:
    n_nodes = num_prefetch_nodes(weight.device()) if nodes is None else nodes
    return _width_fits_shape(_padded_shape(weight), weight.dtype, nodes=n_nodes)


def _padded_shape(weight):
    return weight.padded_shape if hasattr(weight, "padded_shape") else weight.shape


def _shape(weight) -> tuple:
    return tuple(int(dim) for dim in weight.shape)


def _block_bytes(k_tiles: int, n_tiles: int, dtype) -> int:
    return k_tiles * n_tiles * _tile_bytes(dtype)


def _tile_bytes(dtype) -> int:
    """Packed 32x32 tile size in bytes, matching tt::tile_size(DataFormat) in data_format.hpp."""
    if dtype == ttnn.bfloat8_b:
        return 1088
    if dtype == ttnn.bfloat4_b:
        return 576
    if dtype == getattr(ttnn, "float32", None):
        return 4096
    if dtype in (getattr(ttnn, "mxfp4", None), getattr(ttnn, "mxint4", None)):
        return 544
    if dtype == getattr(ttnn, "mxint2", None):
        return 288
    if dtype in (
        getattr(ttnn, "mxfp8_e4m3", None),
        getattr(ttnn, "mxfp8_e5m2", None),
        getattr(ttnn, "mxint8", None),
        getattr(ttnn, "mxfp6_e3m2", None),
        getattr(ttnn, "mxfp6_e2m3", None),
    ):
        return 1056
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
