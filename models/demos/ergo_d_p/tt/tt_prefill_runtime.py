# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ergo single-rank chunked-prefill runtime for the common prefill runner.

The KV cache, chunk inputs, compile warm-up and slot readback are GPT-OSS prefill's, whose cache layout Ergo
shares (one kv head per TP column, block-cyclic over the SP rows), so this subclasses its runtime and swaps in the
Ergo model, its RoPE table and its embedding. ``prefill_chunk`` writes the chunk's slot and real-token range into
persistent device scalars the forward reads, so pad rows route to no expert. One chunk size per runtime: the MoE's
router bias and dispatch buffers are built for it.

With the bounded cache the local layers hold two chunks in circular slabs. After every chunk the local layers'
decode-format rings are rebuilt from the slabs before their completions are published, so a migration always copies
rings that match the positions applied (``kv_migration``). The KV manager may load a slot's state at P (store read,
decode pull, slot copy) without telling prefill, so a chunk that starts at P > 0 rebuilds its slabs from the rings,
which hold P's window whether the slot's own last chunk or a load wrote them. The exception is a last chunk the engine
moved back below the slot's end to fit the cache: those rings hold the window at that end, so the slabs stay when the
rings still equal an export of them (nothing loaded since). Loads land on the chunk grid, so such a chunk off the grid
whose rings were loaded fails loudly instead of rebuilding from another position's window.

``online_expert_swaps`` builds the model with movable experts and runs ``OnlineExpertSwaps`` around every chunk's
forward: the plan from two chunks back is applied before it, and its route ledger is read and the next plan made
after it (``expert_placement``). The warm-up builds every move program and then drops its reads and plans, so
zero-token chunks never place experts. ``expert_replicas`` adds that many spare slots per chip to every MoE layer, so
the plans also copy hot experts into spares.
A model without MoE layers runs no ``OnlineExpertSwaps``.

``moe_chunks`` > 1 (the runner's forward_chunks) builds the model's grouped forwards and adds ``prefill_forward``, the
runner's packed-forward entry: each slot's run of chunks in the forward is split by ``group_chunks``, so chunks that
share a group of the schedule on the absolute chunk grid (pairs over chunks 0-3, then groups of up to ``moe_chunks``)
run as one grouped forward (attention per chunk, each MoE once over their rows) and every other chunk runs alone
through ``prefill_chunk``'s path. A grouped forward loads the rings before its
first chunk like a one-chunk forward, publishes each layer for all its chunks, makes one expert-move boundary and
exports the rings at its last chunk's end; inside it, a chunk reads the slab the previous chunk wrote at that layer.
``moe_chunks`` 1 keeps every call on the one-chunk path, op for op.

With the Ergo-dspark drafter (``drafter``), its circular slabs and window rings follow the same load, keep and export
rules as the local layers' (``_windows``), and its layers (past the target's) are acked once their rings are exported.
"""

import itertools
from typing import Optional

import torch
from loguru import logger

import ttnn
from models.demos.common.prefill.chunk_layout import pack_forward_tokens
from models.demos.common.prefill.prefill_chunk import PrefillChunk, validate_chunks
from models.demos.common.prefill.runners.migration import KvCacheStage, serialize_prebuilt_kv_chunk_table
from models.demos.deepseek_v3_d_p.tt.mla.rope import write_chunk_metadata
from models.demos.gpt_oss_d_p.tt.ccl import CCLManager
from models.demos.gpt_oss_d_p.tt.tt_prefill_runtime import TtPrefillRuntime
from models.demos.gpt_oss_d_p.utils.general_utils import get_default_num_links

from .checkpoint import ErgoCheckpoint
from .expert_placement import OnlineExpertSwaps
from .kv_migration import build_window_kv_chunk_table, export_window_rings, import_window_rings, rings_hold_slabs
from .model import ErgoModel, allocate_chunk_metadata, group_chunks
from .rope import build_indexed_rope
from .runners.adapters.ergo import ErgoKvCaches


class ErgoPrefillRuntime(TtPrefillRuntime):
    def __init__(
        self, *args, online_expert_swaps: bool = True, expert_replicas: int = 1, moe_chunks: int = 1, **kwargs
    ):
        self.online_expert_swaps = online_expert_swaps
        self.expert_replicas = expert_replicas
        self.moe_chunks = moe_chunks
        super().__init__(*args, **kwargs)

    def _build_model(self, state_dict: dict) -> None:
        assert not state_dict, "Ergo builds from its checkpoint and tensor cache, not a state dict"
        assert len(self.chunk_sizes) == 1, f"one chunk size per Ergo runtime, got {self.chunk_sizes}"
        c = self.config
        logger.info(
            f"Building Ergo prefill runtime: layers [{c.first_layer_idx}, {c.first_layer_idx + c.num_layers}) "
            f"max_seq_len={c.max_seq_len} chunk={self.max_chunk_size} num_users={c.num_users} mesh={c.mesh_shape}"
        )
        ccl = CCLManager(self.mesh_device, num_links=get_default_num_links(self.mesh_device), topology=c.topology)
        self.model = ErgoModel(
            self.mesh_device,
            self.hf_config,
            ErgoCheckpoint(self.hf_config.model_dir),
            ccl,
            self.max_chunk_size,
            c.weight_cache_path,
            layer_ids=range(c.first_layer_idx, c.first_layer_idx + c.num_layers),
            with_embedding=c.is_first_rank,
            with_head=c.is_last_rank,
            expert_dtype=c.expert_weight_dtype,
            movable_experts=self.online_expert_swaps,
            expert_replicas=self.expert_replicas,
            moe_chunks=self.moe_chunks,
        )
        self.expert_swaps = OnlineExpertSwaps(self.model) if self.model.expert_labels is not None else None
        self.metadata = allocate_chunk_metadata(self.mesh_device)
        self.group_metadata = [
            allocate_chunk_metadata(self.mesh_device) for _ in range(self.moe_chunks if self.moe_chunks > 1 else 0)
        ]
        self.ring_end = {}
        self.model_built = True

    def _build_indexed_rope(self) -> None:
        self.rope_indexed = {
            cs: build_indexed_rope(
                self.mesh_device,
                head_dim=self.hf_config.head_dim,
                theta=self.hf_config.rope_theta,
                max_seq_len=self.config.max_seq_len,
                chunk_size=cs,
                sp_axis=self.config.sp_axis,
            )
            for cs in self.chunk_sizes
        }

    def compile(self, kv_caches: Optional[ErgoKvCaches] = None) -> None:
        """The base warm-up, one grouped forward of each group size, every expert move program, then the ring check a
        chunk moved back below its slot's end runs."""
        super().compile(kv_caches)
        chunk = self.max_chunk_size
        for size in self.model.group_moes:
            group = [PrefillChunk(0, k * chunk, (k + 1) * chunk) for k in range(size)]
            self._prefill(group, [self.make_chunk_input([0] * chunk, chunk) for _ in group], kv_caches, True)
            ttnn.synchronize_device(self.mesh_device)
        if self.expert_swaps is not None:
            self.model.warm_expert_moves()
            self.expert_swaps.reset()
        for slabs, rings, _ in self._windows(kv_caches):
            rings_hold_slabs(
                self.mesh_device,
                slabs,
                rings,
                self.model.ccl,
                slot=0,
                end=self.ring_end[0],
                chunk_size=self.max_chunk_size,
            )

    def _embed_tokens(self, tokens: ttnn.Tensor) -> ttnn.Tensor:
        return self.model.embed(tokens)

    def prefill_chunk(
        self,
        input_tensor: ttnn.Tensor,
        kv_caches=None,
        *,
        slot_id: int,
        actual_start: int,
        actual_end: int,
        skip_lm_head: bool = True,
        get_last_token: int = -1,
        chunk_size: Optional[int] = None,
        request_id: int = -1,
        d2h_service=None,
        metadata_msg=None,
        record_dev=None,
    ) -> Optional[ttnn.Tensor]:
        """Prefill one chunk of ``slot_id`` covering real tokens ``[actual_start, actual_end)``; see the base."""
        assert d2h_service is None, "Ergo prefill acks layers through the host callback (PREFILL_LAYER_ACK_D2H=0)"
        chunk_size = chunk_size or self.config.default_chunk_size
        assert chunk_size == self.max_chunk_size, f"chunk_size {chunk_size} != the runtime's {self.max_chunk_size}"
        assert actual_start < actual_end <= actual_start + chunk_size <= self.config.max_seq_len
        kv = self._resolve_kv(kv_caches)
        assert 0 <= slot_id < kv.num_users, f"slot_id {slot_id} out of range [0, {kv.num_users})"
        outs = self._prefill([PrefillChunk(slot_id, actual_start, actual_end)], [input_tensor], kv_caches, skip_lm_head)
        return outs[0] if outs else None

    def make_forward_input(self, chunk_tokens: list, starts: list) -> ttnn.Tensor:
        """A packed forward's tokens for ``prefill_forward``: each chunk_size natural-order chunk rotated by its start,
        chip-major (``pack_forward_tokens``), as the H2D socket delivers them; first rank only."""
        assert self.config.is_first_rank, "a later rank's forward input is the previous rank's activation"
        assert len(chunk_tokens) == self.moe_chunks, f"a forward holds {self.moe_chunks} chunks"
        assert all(len(tokens) == self.max_chunk_size for tokens in chunk_tokens), "pad every chunk to chunk_size"
        sp = self.config.sp_factor
        tokens = torch.tensor(pack_forward_tokens(chunk_tokens, starts, sp), dtype=torch.int32).reshape(sp, 1, -1)
        return ttnn.from_torch(
            tokens,
            device=self.mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                self.mesh_device, mesh_shape=self.config.mesh_shape, dims=(self.config.sp_axis, None)
            ),
        )

    def prefill_forward(
        self,
        input_tensor: ttnn.Tensor,
        kv_caches,
        chunks: list[PrefillChunk],
        request_id: int = 0,
        d2h_service=None,
        record_dev=None,
        *,
        skip_lm_head: bool = True,
        get_last_token: int = -1,
        metadata_msg=None,
    ) -> Optional[ttnn.Tensor]:
        """One packed forward of ``moe_chunks`` ``chunks`` (``validate_chunks``), its input in the packed layout: each
        slot's run grouped by ``group_chunks``. Returns None on the last rank, or the logits of a one-chunk forward
        without ``skip_lm_head``; on a later-rank pipeline, the packed activation with zero rows for empty chunks."""
        assert d2h_service is None, "Ergo prefill acks layers through the host callback (PREFILL_LAYER_ACK_D2H=0)"
        chunk = self.max_chunk_size
        kv = self._resolve_kv(kv_caches)
        validate_chunks(
            chunks,
            chunk_size=chunk,
            forward_chunks=self.moe_chunks,
            num_users=kv.num_users,
            max_seq_len=self.config.max_seq_len,
        )
        real = [c for c in chunks if not c.is_empty]
        assert skip_lm_head or len(real) == 1, "a forward of several chunks is headless"
        rows = chunk // self.config.sp_factor
        if len(chunks) == 1:
            # A whole-tensor slice aliases its input.
            inputs = [input_tensor]
        else:
            inputs = []
            for k in range(len(real)):
                begin, end = [0] * len(input_tensor.shape), list(input_tensor.shape)
                begin[2], end[2] = k * rows, (k + 1) * rows
                inputs.append(ttnn.slice(input_tensor, begin, end, memory_config=ttnn.DRAM_MEMORY_CONFIG))
            ttnn.deallocate(input_tensor)
        outs, k = [], 0
        for _, run in itertools.groupby(real, key=lambda c: c.slot_id):
            for group in group_chunks([(c.actual_start, c.actual_end) for c in run], self.moe_chunks, chunk):
                outs += self._prefill(real[k : k + len(group)], inputs[k : k + len(group)], kv_caches, skip_lm_head)
                k += len(group)
        if self.config.is_last_rank:
            return outs[0] if outs else None
        outs += [ttnn.zeros_like(outs[0]) for _ in chunks[len(real) :]]
        if len(outs) == 1:
            # A one-tensor concat returns its input.
            return outs[0]
        out = ttnn.concat(outs, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for part in outs:
            part.deallocate(True)
        return out

    def _windows(self, kv_caches: ErgoKvCaches) -> list:
        """``(slabs, rings, window)`` of the target's local layers, then of the drafter's layers if built."""
        kv = self._resolve_kv(kv_caches)
        assert (self.model.drafter is None) == (kv_caches.drafter_slabs is None), "drafter caches without a drafter"
        windows = [(kv, kv_caches.rings, self.hf_config.sliding_window)] if kv.bounded_sliding else []
        if kv_caches.drafter_slabs is not None:
            windows.append((kv_caches.drafter_slabs, kv_caches.drafter_rings, self.hf_config.drafter.sliding_window))
        return windows

    def _load_window(self, windows: list, slot_id: int, actual_start: int) -> None:
        """Rebuilds slot ``slot_id``'s slabs of every window for a forward at ``actual_start`` > 0 from its rings,
        unless it is a chunk moved back below the slot's end whose slabs still match the rings."""
        ccl, end, chunk_size = self.model.ccl, self.ring_end.get(slot_id), self.max_chunk_size
        moved_back = end is not None and actual_start < end
        for slabs, rings, window in windows:
            if moved_back and rings_hold_slabs(
                self.mesh_device, slabs, rings, ccl, slot=slot_id, end=end, chunk_size=chunk_size
            ):
                assert (
                    end - slabs.sliding_capacity + window - 1 <= actual_start
                ), f"slot {slot_id} resumes at {actual_start}, slabs end at {end} ({slabs.sliding_capacity} tokens)"
            else:
                assert (
                    not moved_back or actual_start % chunk_size == 0
                ), f"slot {slot_id} resumes at {actual_start}, below its end {end}, on rings loaded elsewhere"
                import_window_rings(
                    self.mesh_device, slabs, rings, ccl, slot=slot_id, end=actual_start, chunk_size=chunk_size
                )

    def _prefill(self, chunks: list[PrefillChunk], inputs: list, kv_caches, skip_lm_head: bool) -> list[ttnn.Tensor]:
        """One forward of ``chunks``, consecutive chunks of one slot: one chunk through ``prefill_forward``, a group
        through ``prefill_forward_group``. Returns the outputs, none on a last rank with
        ``skip_lm_head``."""
        kv = self._resolve_kv(kv_caches)
        chunk_size, slot_id, first = self.max_chunk_size, chunks[0].slot_id, chunks[0]
        windows = self._windows(kv_caches)
        if windows and first.actual_start > 0:
            self._load_window(windows, slot_id, first.actual_start)
        metadatas = [self.metadata] if len(chunks) == 1 else self.group_metadata[: len(chunks)]
        for metadata, c in zip(metadatas, chunks, strict=True):
            write_chunk_metadata(
                metadata,
                (c.slot_id, c.actual_start, c.actual_end),
                hf_config=self.hf_config,
                mesh_device=self.mesh_device,
                chunk_size_global=chunk_size,
                sp_axis=self.config.sp_axis,
            )
        if len(chunks) > 1:
            self.model.write_group_padding(chunks)
        if self.config.is_first_rank:
            xs = [self._embed_tokens(t) for t in inputs]
            for t in inputs:
                ttnn.deallocate(t)
        else:
            xs = inputs

        # Local layers publish after their ring export.
        deferred = [i for i, (sliding, _, _) in enumerate(kv.layer_map) if sliding] if kv.bounded_sliding else []
        if self.model.drafter is not None:
            deferred += [self.config.num_layers + o for o in range(self.hf_config.drafter.num_hidden_layers)]
        sink = self._layer_completion_sink
        first_layer = self.config.first_layer_idx

        def publish(layers: list[int]) -> None:
            # Migration reads outside this queue: sync first.
            ttnn.synchronize_device(self.mesh_device)
            for layer in layers:
                for c in chunks:
                    sink.layers_completed(
                        first_layer + layer, first_layer + layer + 1, c.slot_id, c.actual_start, c.actual_end
                    )

        def on_layer_complete(layer_idx: int) -> None:
            if layer_idx not in deferred:
                publish([layer_idx])

        callback = on_layer_complete if sink is not None else None
        if self.expert_swaps is not None:
            self.expert_swaps.before_chunk()
        if len(chunks) == 1:
            out = self.model.prefill_forward(
                xs[0],
                self.rope_indexed[chunk_size],
                kv,
                self.metadata,
                (slot_id, first.actual_start),
                skip_lm_head=skip_lm_head or not self.config.is_last_rank,
                on_layer_complete=callback,
                drafter_slabs=kv_caches.drafter_slabs,
            )
            outs = [out]
        else:
            assert skip_lm_head or not self.config.is_last_rank, "a grouped forward is headless"
            outs = self.model.prefill_forward_group(
                xs,
                self.rope_indexed[chunk_size],
                kv,
                metadatas,
                [(c.slot_id, c.actual_start) for c in chunks],
                on_layer_complete=callback,
                drafter_slabs=kv_caches.drafter_slabs,
            )
        if self.expert_swaps is not None:
            self.expert_swaps.after_chunk(len(chunks))
        end = chunks[-1].actual_end
        for slabs, rings, _ in windows:
            export_window_rings(
                self.mesh_device, slabs, rings, self.model.ccl, slot=slot_id, end=end, chunk_size=chunk_size
            )
        if windows:
            self.ring_end[slot_id] = end
            if sink is not None:
                publish(deferred)
        if skip_lm_head and self.config.is_last_rank:
            for out in outs:
                out.deallocate(True)
            return []
        return outs

    def kv_migration_stages(
        self, kv_caches: ErgoKvCaches, first_layer_idx: Optional[int] = None, num_my_layers: Optional[int] = None
    ) -> list[KvCacheStage]:
        """One ``KvCacheStage`` anchored on the global layers' K, for the runner's stage-layout gather."""
        kv = self._resolve_kv(kv_caches)
        first_layer_idx = self.config.first_layer_idx if first_layer_idx is None else int(first_layer_idx)
        num_my_layers = self.config.num_layers if num_my_layers is None else int(num_my_layers)
        return [KvCacheStage(int(kv.k.buffer_address()), first_layer_idx, num_my_layers)]

    def build_kv_chunk_table(
        self,
        kv_caches: ErgoKvCaches,
        path: str,
        *,
        first_layer_idx: int = 0,
        num_my_layers: Optional[int] = None,
        stage_layouts: Optional[list[list[dict]]] = None,
    ) -> str:
        """Serialize the 32-config table, 48 with the drafter (``kv_migration.build_window_kv_chunk_table``), to
        ``path``; single rank only."""
        assert stage_layouts is None or all(len(layout) == 1 for layout in stage_layouts), "Ergo prefill is one rank"
        kv = self._resolve_kv(kv_caches)
        assert kv.bounded_sliding, "the Ergo migration table addresses the bounded cache and its rings"
        table = build_window_kv_chunk_table(
            self.mesh_device,
            kv,
            kv_caches.rings,
            chunk_size=self.max_chunk_size,
            drafter_rings=kv_caches.drafter_rings,
        )
        return serialize_prebuilt_kv_chunk_table(table=table, path=path)
