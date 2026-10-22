# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One traced prefill chunk at a time into engine-owned Gemma4 KV slots."""

import torch

import ttnn
from models.demos.common.prefill.chunk_layout import rotated_chunk_positions
from models.demos.gemma4_d_p.config import MeshConfig
from models.demos.gemma4_d_p.tt.common import create_tt_model
from models.demos.gemma4_d_p.tt.dflash_config import DEFAULT_DFLASH_MODEL


class Gemma4PrefillRuntime:
    def __init__(self, *, mesh_device, hf_model_id, tt_cache_path, config):
        self.mesh_device = mesh_device
        self.mesh_config = MeshConfig(mesh_device)
        self.hf_model_id = hf_model_id
        self.tt_cache_path = tt_cache_path
        self.config = config
        self.trace_id = None
        self.d2h_service = None
        self.layer_completion_sink = None
        self.slot_ends = [0] * config.num_users

    @property
    def resume_granularity(self):
        """Token multiple a chunk may start at: a per-rank slab (chunk / CP). A start inside a slab would give one
        rank rows from two slabs, each needing its own predecessor halo, and the sliding gather buffer holds one."""
        return self.config.chunk_size // self.config.mesh_shape[0]

    def _host_tokens(self, values):
        return ttnn.from_torch(
            torch.tensor(values, dtype=torch.int64).reshape(1, self.config.chunk_size),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, self.config.mesh_shape, dims=(1, None)),
        )

    def make_chunk_input(self, token_ids):
        return ttnn.to_device(self._host_tokens(token_ids), self.mesh_device)

    def _stage_positions(self, slot_id, actual_start):
        self.model.prefill_metadata.update(slot_idx=slot_id, kv_actual_global=actual_start)
        ttnn.copy_host_to_device_tensor(self._host_tokens(self._chunk_positions(actual_start)), self.positions)

    def _chunk_positions(self, start):
        """Each rank's rows' positions for a chunk at start: a chunk that starts mid-slab arrives rotated to its
        block-cyclic rows (chunk_layout), so its positions are too."""
        cp = self.mesh_config.cp_degree
        return [p for rows in rotated_chunk_positions(start, cp, self.config.chunk_size // cp) for p in rows]

    def _forward(self):
        embeddings = self.model.transform_and_embed_prefill_inputs_device(self.input_tokens)
        return self.model(
            hidden_states=embeddings,
            d2h_service=self.d2h_service,
            metadata_msg=self.metadata,
        )

    def compile(self, kv_cache):
        _, self.model, _, _ = create_tt_model(
            mesh_config=self.mesh_config,
            hf_model_id=self.hf_model_id,
            prefill_chunk_size=self.config.chunk_size,
            max_seq_len=self.config.max_seq_len,
            max_batch_size=1,
            ring_kv_caches=kv_cache,
            tt_cache_path=self.tt_cache_path,
            dflash_enabled=self.config.dflash_enabled,
            dflash_checkpoint_path=self.config.dflash_checkpoint_path or DEFAULT_DFLASH_MODEL,
            dflash_kv_cache=kv_cache.dflash,
        )
        self.input_tokens = self.make_chunk_input([0] * self.config.chunk_size)
        self.positions = self.make_chunk_input(range(self.config.chunk_size))
        self.metadata = ttnn.from_torch(
            torch.tensor([0, 0, self.config.chunk_size], dtype=torch.int64).reshape(1, 1, 1, 3),
            device=self.mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )
        self.model.set_prefill_rope_positions(self.positions)
        self.model._prefill_metadata_external = True
        self._stage_positions(0, 0)
        output = self._forward()
        ttnn.synchronize_device(self.mesh_device)
        output.deallocate(True)

    def set_d2h_ack_service(self, service):
        self.d2h_service = service

    def set_layer_completion_sink(self, sink):
        self.layer_completion_sink = sink

    @property
    def num_ack_layers(self):
        return self.config.num_layers + (self.model.dflash.config.num_hidden_layers if self.model.dflash else 0)

    def layer_ack_layers(self, global_count, local_count):
        draft_layers = self.num_ack_layers - self.config.num_layers
        return global_count + draft_layers, local_count + draft_layers

    def warmup_ack_count(self):
        return self.num_ack_layers if self.d2h_service is not None else 0

    def capture_trace(self, kv_cache):
        self._check_cache(kv_cache)
        if self.d2h_service is not None:
            output = self._forward()
            ttnn.synchronize_device(self.mesh_device)
            output.deallocate(True)
        self.trace_id = ttnn.begin_trace_capture(self.mesh_device, cq_id=0)
        self.output = self._forward()
        ttnn.end_trace_capture(self.mesh_device, self.trace_id, cq_id=0)
        ttnn.synchronize_device(self.mesh_device)

    def _check_cache(self, kv_cache):
        if len(kv_cache.layers) != len(self.model.layers) or any(
            layer.self_attn.ring_kv_cache is not cache for layer, cache in zip(self.model.layers, kv_cache.layers)
        ):
            raise ValueError("The traced runtime requires the caches supplied to compile")
        expected_draft = self.model.dflash.kv_cache if self.model.dflash is not None else None
        if kv_cache.dflash is not expected_draft:
            raise ValueError("The traced runtime requires the DFlash caches supplied to compile")

    def validate_chunk(self, slot_id, actual_start, actual_end):
        if not 0 <= slot_id < self.config.num_users:
            raise ValueError(f"KV slot {slot_id} is outside [0, {self.config.num_users})")
        chunk = self.config.chunk_size
        if actual_start < 0 or actual_start % self.resume_granularity:
            raise ValueError(
                f"Chunk start must be a nonnegative multiple of {self.resume_granularity} at chunk size {chunk}"
            )
        # The KV writer writes the whole padded chunk.
        if actual_start + chunk > self.config.max_seq_len:
            raise ValueError(
                f"Chunk [{actual_start}, {actual_start + chunk}) runs past the {self.config.max_seq_len}-token slot; "
                f"resume at {self.config.max_seq_len - chunk} or earlier"
            )
        if not actual_start < actual_end <= actual_start + chunk:
            raise ValueError(f"Chunk must contain 1 to {chunk} real tokens")
        # A resume may rewind into the cached prefix (a cache hit rounded down to the granularity), not skip past it.
        if actual_start > self.slot_ends[slot_id]:
            raise ValueError(f"Slot {slot_id} holds {self.slot_ends[slot_id]} tokens, got a chunk at {actual_start}")

    def prefill_chunk(
        self,
        input_tensor,
        kv_cache,
        *,
        slot_id,
        actual_start,
        actual_end,
        request_id=0,
        d2h_service=None,
        metadata_msg=None,
    ):
        self.validate_chunk(slot_id, actual_start, actual_end)
        self._check_cache(kv_cache)
        if self.trace_id is None:
            raise RuntimeError("capture_trace must run before serving chunks")
        if d2h_service is not self.d2h_service:
            raise ValueError("The D2H service must match the captured service")
        tokens = ttnn.reshape(input_tensor, (1, self.config.chunk_size // self.mesh_config.cp_degree))
        ttnn.copy(tokens, self.input_tokens)
        if metadata_msg is not None:
            ttnn.copy(metadata_msg, self.metadata)
        elif self.d2h_service is not None:
            raise ValueError("D2H acknowledgments require request metadata")
        self._stage_positions(slot_id, actual_start)
        ttnn.execute_trace(self.mesh_device, self.trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(self.mesh_device)
        # Replay can write different tokens or padding, invalidating the previous suffix.
        # Track this request's valid KV frontier, even when it shrinks; later chunks must
        # recompute that suffix before they can continue from the old frontier.
        self.slot_ends[slot_id] = actual_end
        if self.layer_completion_sink is not None:
            self.layer_completion_sink.layers_completed(
                layer_start=0,
                layer_end=self.num_ack_layers,
                slot_id=slot_id,
                pos_start=actual_start,
                pos_end=actual_end,
            )
        ttnn.deallocate(input_tensor)
        if metadata_msg is not None:
            ttnn.deallocate(metadata_msg)

    def kv_migration_stages(self, kv_cache, first_layer_idx, num_my_layers):
        from models.demos.common.prefill.runners.migration import KvCacheStage

        self._check_cache(kv_cache)
        if first_layer_idx != 0 or num_my_layers != self.config.num_layers:
            raise ValueError("Gemma4 migration requires all layers on one rank")
        stages = []
        for layer_idx, cache in enumerate(kv_cache.layers):
            tensors = (cache.kv,) if hasattr(cache, "kv") else (cache.k, cache.v)
            stages.extend(KvCacheStage(int(tensor.buffer_address()), layer_idx, 1) for tensor in tensors)
        if kv_cache.dflash is not None:
            draft = kv_cache.dflash
            stages.extend(
                KvCacheStage(int(tensor.buffer_address()), self.config.num_layers, draft.config.num_hidden_layers)
                for tensor in (draft.k, draft.v)
            )
        return stages

    def build_kv_chunk_table(self, kv_cache, path, *, first_layer_idx=0, num_my_layers=None, stage_layouts=None):
        from models.demos.gemma4_d_p.tt.runners.kv_chunk_table import build_and_serialize_kv_chunk_table

        self._check_cache(kv_cache)
        stages = self.kv_migration_stages(
            kv_cache, first_layer_idx, self.config.num_layers if num_my_layers is None else num_my_layers
        )
        if stage_layouts is not None:
            if len(stage_layouts) != len(stages):
                raise ValueError("Gemma4 migration requires one stage per cache tensor")
            for gathered, stage in zip(stage_layouts, stages):
                if len(gathered) != 1 or any(
                    gathered[0][key] != value
                    for key, value in (
                        ("rank", 0),
                        ("base_addr", stage.base_addr),
                        ("first_layer", stage.first_layer),
                        ("count", stage.count),
                    )
                ):
                    raise ValueError("Gemma4 migration stage does not match its single-rank cache")
        return build_and_serialize_kv_chunk_table(
            path=path,
            mesh_device=self.mesh_device,
            kv_caches=kv_cache,
            chunk_size=self.config.chunk_size,
        )

    def release_trace(self):
        if self.trace_id is not None:
            ttnn.release_trace(self.mesh_device, self.trace_id)
            self.trace_id = None
        self.d2h_service = None
        self.layer_completion_sink = None
