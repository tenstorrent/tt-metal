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
"""

from typing import Optional

from loguru import logger

import ttnn
from models.demos.common.prefill.runners.migration import KvCacheStage, serialize_prebuilt_kv_chunk_table
from models.demos.deepseek_v3_d_p.tt.mla.rope import write_chunk_metadata
from models.demos.gpt_oss_d_p.tt.ccl import CCLManager
from models.demos.gpt_oss_d_p.tt.tt_prefill_runtime import TtPrefillRuntime
from models.demos.gpt_oss_d_p.utils.general_utils import get_default_num_links

from .checkpoint import ErgoCheckpoint
from .expert_placement import OnlineExpertSwaps
from .kv_migration import build_window_kv_chunk_table, export_window_rings, import_window_rings, rings_hold_slabs
from .model import ErgoModel, allocate_chunk_metadata
from .rope import build_indexed_rope
from .runners.adapters.ergo import ErgoKvCaches


class ErgoPrefillRuntime(TtPrefillRuntime):
    def __init__(self, *args, online_expert_swaps: bool = True, expert_replicas: int = 1, **kwargs):
        self.online_expert_swaps = online_expert_swaps
        self.expert_replicas = expert_replicas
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
        )
        self.expert_swaps = OnlineExpertSwaps(self.model) if self.model.expert_labels is not None else None
        self.metadata = allocate_chunk_metadata(self.mesh_device)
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
        """The base warm-up, every expert move program, then the ring check a chunk moved back below its slot's end
        runs."""
        super().compile(kv_caches)
        if self.expert_swaps is not None:
            self.model.warm_expert_moves()
            self.expert_swaps.reset()
        kv = self._resolve_kv(kv_caches)
        if kv.bounded_sliding:
            rings_hold_slabs(
                self.mesh_device,
                kv,
                kv_caches.rings,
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
        block_table_row=None,
    ) -> Optional[ttnn.Tensor]:
        """Prefill one chunk of ``slot_id`` covering real tokens ``[actual_start, actual_end)``; see the base. With a
        paged pool, ``block_table_row`` is the engine's row for the slot (``GptOssKVCache.bind_block``)."""
        assert d2h_service is None, "Ergo prefill acks layers through the host callback (PREFILL_LAYER_ACK_D2H=0)"
        chunk_size = chunk_size or self.config.default_chunk_size
        assert chunk_size == self.max_chunk_size, f"chunk_size {chunk_size} != the runtime's {self.max_chunk_size}"
        assert actual_start < actual_end <= actual_start + chunk_size <= self.config.max_seq_len
        kv = self._resolve_kv(kv_caches)
        assert 0 <= slot_id < kv.num_users, f"slot_id {slot_id} out of range [0, {kv.num_users})"
        if kv.bounded_sliding and actual_start > 0:
            rings, ccl, end = kv_caches.rings, self.model.ccl, self.ring_end.get(slot_id)
            moved_back = end is not None and actual_start < end
            if moved_back and rings_hold_slabs(
                self.mesh_device, kv, rings, ccl, slot=slot_id, end=end, chunk_size=chunk_size
            ):
                assert (
                    end - kv.sliding_capacity + self.hf_config.sliding_window - 1 <= actual_start
                ), f"slot {slot_id} resumes at {actual_start} but its slabs end at {end} ({kv.sliding_capacity} tokens)"
            else:
                assert (
                    not moved_back or actual_start % chunk_size == 0
                ), f"slot {slot_id} resumes at {actual_start}, below its end {end}, on rings loaded elsewhere"
                import_window_rings(
                    self.mesh_device, kv, rings, ccl, slot=slot_id, end=actual_start, chunk_size=chunk_size
                )
        if kv.paged:
            kv.bind_block(slot_id, actual_start, block_table_row)
        else:
            assert block_table_row is None, "a block table row needs a paged KV pool"
        write_chunk_metadata(
            self.metadata,
            (slot_id, actual_start, actual_end),
            hf_config=self.hf_config,
            mesh_device=self.mesh_device,
            chunk_size_global=chunk_size,
            sp_axis=self.config.sp_axis,
        )
        x = self._embed_tokens(input_tensor) if self.config.is_first_rank else input_tensor
        if self.config.is_first_rank:
            ttnn.deallocate(input_tensor)

        # Local layers publish after their ring export.
        deferred = [i for i, (sliding, _, _) in enumerate(kv.layer_map) if sliding] if kv.bounded_sliding else []
        sink = self._layer_completion_sink
        first = self.config.first_layer_idx

        def publish(layers: list[int]) -> None:
            # Migration reads outside this queue: sync first.
            ttnn.synchronize_device(self.mesh_device)
            for layer in layers:
                sink.layers_completed(first + layer, first + layer + 1, slot_id, actual_start, actual_end)

        def on_layer_complete(layer_idx: int) -> None:
            if layer_idx not in deferred:
                publish([layer_idx])

        if self.expert_swaps is not None:
            self.expert_swaps.before_chunk()
        out = self.model.prefill_forward(
            x,
            self.rope_indexed[chunk_size],
            kv,
            self.metadata,
            (slot_id, actual_start),
            skip_lm_head=skip_lm_head or not self.config.is_last_rank,
            on_layer_complete=on_layer_complete if sink is not None else None,
        )
        if self.expert_swaps is not None:
            self.expert_swaps.after_chunk()
        if kv.bounded_sliding:
            export_window_rings(
                self.mesh_device,
                kv,
                kv_caches.rings,
                self.model.ccl,
                slot=slot_id,
                end=actual_end,
                chunk_size=chunk_size,
            )
            self.ring_end[slot_id] = actual_end
            if sink is not None:
                publish(deferred)
        if skip_lm_head and self.config.is_last_rank:
            out.deallocate(True)
            return None
        return out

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
        """Serialize the 32-config table (``kv_migration.build_window_kv_chunk_table``) to ``path``; single rank only."""
        assert stage_layouts is None or all(len(layout) == 1 for layout in stage_layouts), "Ergo prefill is one rank"
        kv = self._resolve_kv(kv_caches)
        assert kv.bounded_sliding, "the Ergo migration table addresses the bounded cache and its rings"
        table = build_window_kv_chunk_table(self.mesh_device, kv, kv_caches.rings, chunk_size=self.max_chunk_size)
        return serialize_prebuilt_kv_chunk_table(table=table, path=path)
