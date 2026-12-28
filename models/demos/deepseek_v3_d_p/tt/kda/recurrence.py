# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Python-owned KDA graph orchestration.

The KDA layer keeps collective and state-flow decisions here; device leaves only
perform the bespoke kernels exposed by ``ttnn.experimental.kda``.
"""

from __future__ import annotations

from dataclasses import dataclass

from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tt.kda.config import (
    KDA_CHUNK_SIZE,
    KDA_LOCAL_PREFIX_MEMORY_CONFIG,
    KDA_OUTPUT_MEMORY_CONFIG,
    KDA_PREP_OUTPUT_BF16_MASK,
    KDA_PREPARATION_L1_BYTES_PER_CORE,
    KDA_RELAY_PREPARATION_L1_BYTES_PER_CORE,
    KDARecurrenceProgramConfig,
    l1_when_it_fits,
    preparation_bytes,
)
from models.demos.deepseek_v3_d_p.tt.kda.relay_chunk_scan import OutputNorm, RawOutput, RelayChunkScan, SlabEntry


def _group_summary_memory_config(
    device: ttnn.Device, tail: bool, group_heads: int, key_dim: int, value_dim: int
) -> ttnn.MemoryConfig:
    """L1 shards of each group-head's [S, 1, K, K+V] summaries, on the core its prefix worker occupies; S = 2 with
    tail transforms."""
    slots = 2 if tail else 1
    grid = device.compute_with_storage_grid_size()
    capacity = grid.x * grid.y
    if group_heads > capacity:
        raise ValueError(f"grouped KDA needs {group_heads} summary owners, but only {capacity} are supported")
    worker_cores = ttnn.num_cores_to_corerangeset(group_heads, grid, row_wise=True)
    return ttnn.MemoryConfig(
        buffer_type=ttnn.BufferType.L1,
        nd_shard_spec=ttnn.NdShardSpec(
            shard_shape=[slots, 1, key_dim, key_dim + value_dim],
            grid=worker_cores,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )


@dataclass(frozen=True)
class _RecurrenceGeometry:
    batch: int
    local_rows: int
    heads: int
    key_dim: int
    value_dim: int
    chunk_size: int
    num_chunks: int

    @property
    def batch_heads(self) -> int:
        return self.batch * self.heads


@dataclass(frozen=True)
class _PreparedChunks:
    v_beta: ttnn.Tensor
    kd: ttnn.Tensor
    q_decay: ttnn.Tensor
    intra: ttnn.Tensor
    k_dec_t: ttnn.Tensor
    final_decay: ttnn.Tensor
    t_inv: ttnn.Tensor

    def as_kernel_args(self) -> tuple[ttnn.Tensor, ...]:
        return (
            self.v_beta,
            self.kd,
            self.q_decay,
            self.intra,
            self.k_dec_t,
            self.final_decay,
            self.t_inv,
        )


@dataclass(frozen=True)
class RecurrenceResult:
    output: ttnn.Tensor
    final_state: ttnn.Tensor


@dataclass(frozen=True)
class _RecurrenceComputeConfig:
    preparation: ttnn.DeviceComputeKernelConfig
    affine_prefix: ttnn.DeviceComputeKernelConfig
    scan: ttnn.DeviceComputeKernelConfig


def _prepare_chunk_terms(
    q: ttnn.Tensor,
    k: ttnn.Tensor,
    v: ttnn.Tensor,
    gate: ttnn.Tensor,
    beta: ttnn.Tensor,
    geometry: _RecurrenceGeometry,
    *,
    compute_config: _RecurrenceComputeConfig,
    actual_start: ttnn.Tensor,
    actual_end: ttnn.Tensor | None,
    sequence_parallel_axis: int,
    gate_scale: float,
    beta_logits_column_offset: int,
    memory_config: ttnn.MemoryConfig,
    output_l1_mask: int = 0,
    updates_per_token: int = 1,
    heads_per_group: int = 1,
) -> _PreparedChunks:
    # Chunk preparation reads each head's logit column in place from the token-major projection and activates it.
    outputs = ttnn.experimental.kda.prepare_chunk_recurrence(
        q,
        k,
        v,
        gate,
        beta,
        geometry.heads,
        memory_config=memory_config,
        compute_kernel_config=compute_config.preparation,
        output_bf16_mask=KDA_PREP_OUTPUT_BF16_MASK,
        output_l1_mask=output_l1_mask,
        updates_per_token=updates_per_token,
        heads_per_group=heads_per_group,
        actual_start=actual_start,
        actual_end=actual_end,
        sequence_parallel_axis=sequence_parallel_axis,
        gate_scale=gate_scale,
        beta_logits_column_offset=beta_logits_column_offset,
    )
    return _PreparedChunks(*outputs)


def _reshape_chunks_for_groups(
    prepared: _PreparedChunks,
    geometry: _RecurrenceGeometry,
    *,
    group_heads: int,
    summary_group_chunks: int,
) -> _PreparedChunks:
    # One group per head is the layout chunk preparation already writes; a reshape onto it would only cost a dispatch.
    if group_heads == geometry.batch_heads and summary_group_chunks == geometry.num_chunks:
        return prepared
    return _PreparedChunks(
        v_beta=ttnn.reshape(
            prepared.v_beta, (group_heads, summary_group_chunks, geometry.chunk_size, geometry.value_dim)
        ),
        kd=ttnn.reshape(prepared.kd, (group_heads, summary_group_chunks, geometry.chunk_size, geometry.key_dim)),
        q_decay=ttnn.reshape(
            prepared.q_decay, (group_heads, summary_group_chunks, geometry.chunk_size, geometry.key_dim)
        ),
        intra=ttnn.reshape(
            prepared.intra, (group_heads, summary_group_chunks, geometry.chunk_size, geometry.chunk_size)
        ),
        k_dec_t=ttnn.reshape(
            prepared.k_dec_t, (group_heads, summary_group_chunks, geometry.key_dim, geometry.chunk_size)
        ),
        final_decay=ttnn.reshape(prepared.final_decay, (group_heads, summary_group_chunks, geometry.key_dim, 1)),
        t_inv=ttnn.reshape(
            prepared.t_inv, (group_heads, summary_group_chunks, geometry.chunk_size, geometry.chunk_size)
        ),
    )


def _summarize_chunk_groups(
    grouped: _PreparedChunks,
    *,
    actual_start: ttnn.Tensor,
    actual_end: ttnn.Tensor | None,
    sequence_parallel_axis: int,
    groups_per_head: int,
    summary_tail: bool,
    summary_memory_config: ttnn.MemoryConfig,
    compute_config: _RecurrenceComputeConfig,
) -> ttnn.Tensor:
    """Summarize whole groups for the single-rank path at the BF16 prefix boundary."""
    # The scan never reads a group without a valid chunk, so those slots need no identity.
    return ttnn.experimental.kda.summarize_chunk_recurrence(
        *grouped.as_kernel_args(),
        groups_per_head=groups_per_head,
        memory_config=summary_memory_config,
        compute_kernel_config=compute_config.preparation,
        actual_start=actual_start,
        actual_end=actual_end,
        sequence_parallel_axis=sequence_parallel_axis,
        tail=summary_tail,
        init=False,
    )


def _scan_chunks(
    prepared: _PreparedChunks,
    group_entry_states: ttnn.Tensor,
    tail_entry_states: ttnn.Tensor,
    *,
    actual_start: ttnn.Tensor,
    actual_end: ttnn.Tensor | None,
    sequence_parallel_axis: int,
    compute_config: ttnn.DeviceComputeKernelConfig,
    groups_per_head: int = 1,
) -> RecurrenceResult:
    output, final_states = ttnn.experimental.kda.recurrent_chunk_scan(
        *prepared.as_kernel_args(),
        group_entry_states,
        groups_per_head=groups_per_head,
        memory_config=KDA_OUTPUT_MEMORY_CONFIG,
        compute_kernel_config=compute_config,
        actual_start=actual_start,
        actual_end=actual_end,
        tail_entry_states=tail_entry_states,
        sequence_parallel_axis=sequence_parallel_axis,
    )
    return RecurrenceResult(output=output, final_state=final_states)


def _sp_links(device: ttnn.MeshDevice, sequence_parallel_axis: int) -> int:
    """Ethernet links between neighbours on the SP axis; 0 for a system the link table does not know."""
    from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_num_links

    try:
        return get_num_links(device, sequence_parallel_axis)
    except (KeyError, ValueError):
        return 0


def _last_group_state(
    grouped_final_states: ttnn.Tensor,
    geometry: _RecurrenceGeometry,
    groups_per_head: int,
) -> ttnn.Tensor:
    all_final_states = ttnn.reshape(
        grouped_final_states,
        (geometry.batch_heads, groups_per_head, geometry.key_dim, geometry.value_dim),
    )
    last_final_state = ttnn.slice(
        all_final_states,
        (0, groups_per_head - 1, 0, 0),
        (geometry.batch_heads, groups_per_head, geometry.key_dim, geometry.value_dim),
        memory_config=KDA_OUTPUT_MEMORY_CONFIG,
    )
    return ttnn.reshape(last_final_state, (geometry.batch_heads, geometry.key_dim, geometry.value_dim))


def _ordinary_group_scan(
    grouped: _PreparedChunks,
    summaries: ttnn.Tensor,
    initial_state: ttnn.Tensor,
    *,
    actual_start: ttnn.Tensor,
    actual_end: ttnn.Tensor | None,
    sequence_parallel_axis: int,
    groups_per_head: int,
    prefix_memory_config: ttnn.MemoryConfig,
    compute_config: _RecurrenceComputeConfig,
) -> RecurrenceResult:
    """Scan groups on a single sequence rank, where no split-tail reset is needed."""
    group_entry_states = ttnn.experimental.kda.affine_exclusive_scan(
        summaries,
        initial_state,
        groups_per_head,
        memory_config=prefix_memory_config,
        compute_kernel_config=compute_config.affine_prefix,
        actual_start=actual_start,
        actual_end=actual_end,
        local_rows=grouped.v_beta.shape[1] * grouped.v_beta.shape[2] * groups_per_head,
        sequence_parallel_axis=sequence_parallel_axis,
    )
    return _scan_chunks(
        grouped,
        group_entry_states,
        initial_state,
        groups_per_head=groups_per_head,
        compute_config=compute_config.scan,
        actual_start=actual_start,
        actual_end=actual_end,
        sequence_parallel_axis=sequence_parallel_axis,
    )


def _scan_local_grouped_chunks(
    prepared: _PreparedChunks,
    initial_state: ttnn.Tensor,
    geometry: _RecurrenceGeometry,
    *,
    actual_start: ttnn.Tensor,
    actual_end: ttnn.Tensor | None,
    sequence_parallel_axis: int,
    summary_group_chunks: int,
    groups: int,
    summary_tail: bool,
    memory: ttnn.MemoryConfig,
    compute_config: _RecurrenceComputeConfig,
) -> RecurrenceResult:
    grouped = _reshape_chunks_for_groups(
        prepared, geometry, group_heads=geometry.batch_heads * groups, summary_group_chunks=summary_group_chunks
    )
    summaries = _summarize_chunk_groups(
        grouped,
        groups_per_head=groups,
        summary_tail=summary_tail,
        summary_memory_config=memory,
        compute_config=compute_config,
        actual_start=actual_start,
        actual_end=actual_end,
        sequence_parallel_axis=sequence_parallel_axis,
    )
    scan = _ordinary_group_scan(
        grouped,
        summaries,
        initial_state,
        groups_per_head=groups,
        prefix_memory_config=KDA_LOCAL_PREFIX_MEMORY_CONFIG,
        compute_config=compute_config,
        actual_start=actual_start,
        actual_end=actual_end,
        sequence_parallel_axis=sequence_parallel_axis,
    )
    output = ttnn.reshape(scan.output, (geometry.batch_heads, geometry.local_rows, geometry.value_dim))
    return RecurrenceResult(output, _last_group_state(scan.final_state, geometry, groups))


def _scan_sp_chunks(
    prepared: _PreparedChunks,
    initial_state: ttnn.Tensor | SlabEntry,
    geometry: _RecurrenceGeometry,
    *,
    sequence_parallel_axis: int,
    actual_start: ttnn.Tensor,
    actual_end: ttnn.Tensor | None,
    compute_config: _RecurrenceComputeConfig,
    affine_relay: RelayChunkScan,
    output_norm: OutputNorm | RawOutput,
) -> RecurrenceResult:
    """One group per head: the summary writes the packed transform the relay carries (the identity for a rank without a
    head) and each chunk's output terms, from which the relay forms the outputs once it has delivered the rank's entry
    state."""
    grouped = _reshape_chunks_for_groups(
        prepared, geometry, group_heads=geometry.batch_heads, summary_group_chunks=geometry.num_chunks
    )
    packed, *emitted = ttnn.experimental.kda.summarize_chunk_recurrence(
        *grouped.as_kernel_args(),
        groups_per_head=1,
        actual_start=actual_start,
        actual_end=actual_end,
        sequence_parallel_axis=sequence_parallel_axis,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        compute_kernel_config=compute_config.preparation,
        emit_outputs=True,
        emit_memory_config=affine_relay.terms_memory_config,
    )
    # The summary is the chunk terms' last reader: free their L1 before the relay.
    for tensor in grouped.as_kernel_args():
        ttnn.deallocate(tensor)
    # The relay also forms the chunk's final carry, from the final transition emitted beside the terms.
    terms, final_e, final_b = emitted
    output, final_state = affine_relay(
        packed, terms, initial_state, final_e, final_b, output_norm, actual_start, actual_end
    )
    for tensor in (terms, final_e, final_b):
        ttnn.deallocate(tensor)
    return RecurrenceResult(output, final_state)


class KDARecurrence:
    """Constructor-fixed KDA recurrence executor."""

    def __init__(
        self,
        device: ttnn.Device | ttnn.MeshDevice,
        program_config: KDARecurrenceProgramConfig,
        *,
        sequence_parallel_axis: int,
        local_rows: int,
        heads: int,
        key_dim: int,
        value_dim: int,
        batch: int = 1,
        gate_scale: float = 1.0,
        sequence_sharded: bool = True,
        preparation_l1_mask: int = 0,
        heads_per_relay_core: int = 2,
        updates_per_token: int = 1,
        heads_per_group: int = 1,
    ) -> None:
        # Keep selected outputs in interleaved L1 when all seven cannot fit together.
        if not 0 <= preparation_l1_mask < 1 << 7:
            raise ValueError("The preparation L1 mask has seven output bits")
        self.preparation_l1_mask = preparation_l1_mask
        # Opt in only for the 128-channel emitting summary with eight workers per head.
        # Preparation multiplies the gate by gate_scale before its cumulative sum.
        self._gate_scale = gate_scale
        preparation = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        affine_prefix = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=program_config.affine_prefix_math_fidelity or ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        scan = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=program_config.scan_math_fidelity,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        self._compute_config = _RecurrenceComputeConfig(
            preparation=preparation,
            affine_prefix=affine_prefix,
            scan=scan,
        )
        if local_rows <= 0 or local_rows % KDA_CHUNK_SIZE:
            raise ValueError("recurrence local_rows must be positive and divisible by the chunk size")
        if min(batch, heads, key_dim, value_dim) <= 0:
            raise ValueError("recurrence dimensions must be positive")
        if updates_per_token < 1 or heads_per_group < 1 or heads % heads_per_group:
            raise ValueError("The update count must be positive and the group size must divide the number of heads")
        self.updates_per_token = updates_per_token
        self.heads_per_group = heads_per_group
        # Bounds and state count updates. The multi-update reader consumes token rows
        # and pads V to key_dim when forming the square transitions.
        if updates_per_token > 1:
            if (
                batch != 1
                or heads > ttnn.TILE_SIZE
                or value_dim > key_dim
                or local_rows % (updates_per_token * KDA_CHUNK_SIZE)
            ):
                raise ValueError(
                    "Multi-update preparation requires one batch, one tile of heads, V <= K and whole token tiles"
                )
        elif heads_per_group != 1:
            raise ValueError("Head groups require multiple updates per token")
        tokens = local_rows // updates_per_token
        key_width = heads * key_dim
        self._input_shapes = {
            "q": ttnn.Shape([batch, tokens, key_width]),
            "k": ttnn.Shape([batch, tokens, key_width * updates_per_token]),
            "v": ttnn.Shape([batch, tokens, heads * value_dim * updates_per_token]),
            "gate": ttnn.Shape([batch, tokens, ttnn.TILE_SIZE if updates_per_token > 1 else key_width]),
        }
        if updates_per_token > 1:
            value_dim = key_dim
        self._geometry = _RecurrenceGeometry(
            batch, local_rows, heads, key_dim, value_dim, KDA_CHUNK_SIZE, local_rows // KDA_CHUNK_SIZE
        )
        self._sequence_parallel_axis = sequence_parallel_axis
        # Head-sharded callers can hold complete, chronologically ordered sequences on each chip.
        self._sequence_parallel = sequence_sharded and (
            isinstance(device, ttnn.MeshDevice) and tuple(device.shape)[sequence_parallel_axis] > 1
        )
        grouped = not self._sequence_parallel and program_config.local_scan_strategy == "grouped"
        if self._sequence_parallel and key_dim != value_dim:
            raise ValueError("sequence-parallel KDA requires K == V")
        if grouped:
            if key_dim != value_dim:
                raise ValueError("grouped KDA affine prefix currently requires K == V")
            self._summary_group_chunks = program_config.summary_group_chunks
            if self._geometry.num_chunks % self._summary_group_chunks:
                raise ValueError("summary_group_chunks must divide the constructed local chunk count")
            self._groups = self._geometry.num_chunks // self._summary_group_chunks
            self._summary_tail = False
            self._summary_memory = _group_summary_memory_config(
                device, self._summary_tail, batch * heads * self._groups, key_dim, value_dim
            )
        # With sequence parallelism the SP prefix is a relay along the SP axis: each rank forwards its successor the
        # entry state (the last rank hands the final state to the first), and the first rank multicasts the chunk's
        # final carry.
        # Each head is one group: the summary emits every chunk's output terms and the relay forms the chunk outputs
        # from the relayed entry state (the entry correction), with the terms in L1 when they fit and streamed from DRAM
        # otherwise.
        self._affine_relay = None
        if self._sequence_parallel:
            links = _sp_links(device, sequence_parallel_axis)
            if links == 0:
                raise ValueError(
                    "the SP relay needs the ethernet link count of the SP axis; this system has none listed"
                )
            self._affine_relay = RelayChunkScan.shared(
                device,
                sequence_parallel_axis=sequence_parallel_axis,
                batch_heads=batch * heads,
                key_dim=key_dim,
                value_dim=value_dim,
                num_links=links,
                local_rows=local_rows,
                max_cores=program_config.relay_max_cores,
                heads_per_relay_core=heads_per_relay_core,
                math_fidelity=program_config.affine_prefix_math_fidelity or ttnn.MathFidelity.HiFi3,
            )
        # Both scans read the chunk terms chunk by chunk; keeping them in L1 when they fit spares those DRAM reads
        # and chunk preparation's DRAM writes.
        preparation_size = preparation_bytes(batch * heads, local_rows // KDA_CHUNK_SIZE, key_dim, value_dim)
        preparation_budget = (
            KDA_PREPARATION_L1_BYTES_PER_CORE if self._affine_relay is None else KDA_RELAY_PREPARATION_L1_BYTES_PER_CORE
        )
        self._preparation_memory = l1_when_it_fits(device, preparation_size, preparation_budget)
        if self._preparation_memory.buffer_type != ttnn.BufferType.L1 and not self.preparation_l1_mask:
            grid = device.compute_with_storage_grid_size()
            logger.warning(
                f"KDA chunk terms need {preparation_size // (grid.x * grid.y) // 1024} KiB per core, over the "
                f"{preparation_budget // 1024} KiB L1 budget; keeping them in DRAM, so chunk "
                f"preparation and the scan run slower ({heads} heads, {local_rows} rows per device)."
            )
        if self._sequence_parallel:
            self._execute = self._run_sp
        elif grouped:
            self._execute = self._run_grouped
        else:
            self._execute = self._run_direct

    def _prepare(
        self,
        *,
        actual_start: ttnn.Tensor,
        actual_end: ttnn.Tensor | None,
        q: ttnn.Tensor,
        k: ttnn.Tensor,
        v: ttnn.Tensor,
        gate: ttnn.Tensor,
        beta: ttnn.Tensor,
        initial_state: ttnn.Tensor | SlabEntry,
        beta_logits_column_offset: int,
        release_inputs: bool,
        release_beta: bool,
    ) -> tuple[_PreparedChunks, ttnn.Tensor | SlabEntry, _RecurrenceGeometry]:
        geometry = self._geometry
        # Beta's logits are a column window of a wider projection.
        beta_shape = beta.shape
        if (
            beta_shape[0] != geometry.batch
            or beta_shape[1] != self._input_shapes["q"][1]
            or beta_shape[-1] < beta_logits_column_offset + geometry.heads
            or (
                self.updates_per_token > 1
                and (beta_shape[-1] != self.updates_per_token * ttnn.TILE_SIZE or beta_logits_column_offset != 0)
            )
        ):
            raise ValueError("recurrence beta shape does not match constructed geometry")
        for name, tensor in (("q", q), ("k", k), ("v", v), ("gate", gate)):
            # Head-wise gates share a single log decay across all key channels.
            if (
                self.updates_per_token == 1
                and name == "gate"
                and tensor.shape == ttnn.Shape([1, geometry.local_rows, geometry.heads])
            ):
                continue
            if tensor.shape != self._input_shapes[name]:
                raise ValueError(f"recurrence {name} shape does not match constructed geometry")

        if isinstance(initial_state, SlabEntry):
            state = initial_state
        else:
            state = ttnn.reshape(
                initial_state,
                (geometry.batch_heads, geometry.key_dim, geometry.value_dim),
            )
        prepared = _prepare_chunk_terms(
            q,
            k,
            v,
            gate,
            beta,
            geometry,
            compute_config=self._compute_config,
            actual_start=actual_start,
            actual_end=actual_end,
            sequence_parallel_axis=self._sequence_parallel_axis,
            gate_scale=self._gate_scale,
            beta_logits_column_offset=beta_logits_column_offset,
            memory_config=self._preparation_memory,
            output_l1_mask=self.preparation_l1_mask,
            updates_per_token=self.updates_per_token,
            heads_per_group=self.heads_per_group,
        )
        # Only chunk preparation reads them; freeing them here lowers L1 use during the scans.
        for tensor in ((q, k, v, gate) if release_inputs else ()) + ((beta,) if release_beta else ()):
            ttnn.deallocate(tensor)
        return prepared, state, geometry

    @staticmethod
    def _finish(scan: RecurrenceResult, geometry: _RecurrenceGeometry, slab: bool) -> RecurrenceResult:
        if slab:
            return scan
        final_state = ttnn.reshape(
            scan.final_state, (geometry.batch, geometry.heads, geometry.key_dim, geometry.value_dim)
        )
        return RecurrenceResult(scan.output, final_state)

    def __call__(
        self,
        *,
        actual_start: ttnn.Tensor,
        actual_end: ttnn.Tensor | None = None,
        q: ttnn.Tensor,
        k: ttnn.Tensor,
        v: ttnn.Tensor,
        gate: ttnn.Tensor,
        beta: ttnn.Tensor,
        initial_state: ttnn.Tensor | SlabEntry,
        beta_logits_column_offset: int,
        release_inputs: bool = False,
        release_beta: bool = False,
        output_norm: OutputNorm | RawOutput | None = None,
    ) -> RecurrenceResult:
        """Execute the constructed graph using caller-owned state and chronology.

        ``beta`` is a token-major BF16 tensor whose ``heads`` columns from ``beta_logits_column_offset`` hold beta's
        pre-sigmoid logits, such as the fused input projection; chunk preparation applies the sigmoid.
        With ``release_inputs`` the recurrence takes ownership of ``q``, ``k``, ``v`` and ``gate``, and with
        ``release_beta`` of ``beta``, and frees them once chunk preparation has read them. A :class:`SlabEntry`
        ``initial_state`` (SP > 1 only) is read and replaced in place. With sequence parallelism the relay applies
        the selected output policy (token-major OutputNorm or head-major RawOutput); otherwise the output is [B*H, T, V].
        """
        if (output_norm is not None) != self.applies_output_norm:
            raise ValueError("output_norm is required with sequence parallelism, and only then")
        # A no-op when the layer already reserved the landing buffer (reserve_affine_relay).
        self.reserve_affine_relay()
        prepared, state, geometry = self._prepare(
            q=q,
            k=k,
            v=v,
            gate=gate,
            beta=beta,
            initial_state=initial_state,
            actual_start=actual_start,
            actual_end=actual_end,
            beta_logits_column_offset=beta_logits_column_offset,
            release_inputs=release_inputs,
            release_beta=release_beta,
        )
        result = self._execute(prepared, state, actual_start, actual_end, output_norm=output_norm)
        # Release the chunk terms as soon as the scan consumed them, so every call sees the same free memory (the
        # summary already released them when the relay runs).
        for tensor in prepared.as_kernel_args():
            if tensor.is_allocated():
                ttnn.deallocate(tensor)
        return self._finish(result, geometry, isinstance(state, SlabEntry))

    def _run_direct(
        self,
        prepared: _PreparedChunks,
        state: ttnn.Tensor,
        actual_start: ttnn.Tensor,
        actual_end: ttnn.Tensor | None,
        output_norm: None,
    ) -> RecurrenceResult:
        return _scan_chunks(
            prepared,
            state,
            state,
            actual_start=actual_start,
            actual_end=actual_end,
            sequence_parallel_axis=self._sequence_parallel_axis,
            compute_config=self._compute_config.scan,
        )

    def _run_grouped(
        self,
        prepared: _PreparedChunks,
        state: ttnn.Tensor,
        actual_start: ttnn.Tensor,
        actual_end: ttnn.Tensor | None,
        output_norm: None,
    ) -> RecurrenceResult:
        return _scan_local_grouped_chunks(
            prepared,
            state,
            self._geometry,
            summary_group_chunks=self._summary_group_chunks,
            groups=self._groups,
            summary_tail=self._summary_tail,
            memory=self._summary_memory,
            compute_config=self._compute_config,
            actual_start=actual_start,
            actual_end=actual_end,
            sequence_parallel_axis=self._sequence_parallel_axis,
        )

    @property
    def applies_output_norm(self) -> bool:
        """Whether the recurrence applies the gated output norm (the SP relay does)."""
        return self._sequence_parallel

    def reserve_affine_relay(self) -> None:
        """Allocate the SP relay's L1 landing buffer for the next call (RelayChunkScan.reserve): a layer calls it
        before an SP barrier that precedes the recurrence, since the predecessor's relay may write into it while this
        rank is still ahead of its own. Without the relay, a no-op."""
        if self._affine_relay is not None:
            self._affine_relay.reserve()

    def _run_sp(
        self,
        prepared: _PreparedChunks,
        state: ttnn.Tensor | SlabEntry,
        actual_start: ttnn.Tensor,
        actual_end: ttnn.Tensor | None,
        output_norm: OutputNorm | RawOutput,
    ) -> RecurrenceResult:
        return _scan_sp_chunks(
            prepared,
            state,
            self._geometry,
            compute_config=self._compute_config,
            actual_start=actual_start,
            actual_end=actual_end,
            sequence_parallel_axis=self._sequence_parallel_axis,
            affine_relay=self._affine_relay,
            output_norm=output_norm,
        )
