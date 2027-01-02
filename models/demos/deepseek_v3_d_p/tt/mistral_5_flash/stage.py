# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Stage-local Flash layer numbers and validation before state mutation."""

from dataclasses import dataclass, replace

from models.demos.common.prefill.prefill_chunk import EMPTY_CHUNK, validate_chunks

from .kv_layout import CHUNK, KvLayout
from .model_config import FlashConfig

# Dispatch uses the chunk start. Two-level selection uses the populated length.
SPARSE_DISPATCH_FROM = FlashConfig.TWO_LEVEL_FROM - CHUNK
DEPTH = 1048576
LAYERS_PER_STAGE = FlashConfig.NUM_LAYERS // 2


@dataclass(frozen=True)
class FlashStage:
    layout: KvLayout
    forward_chunks: int

    @classmethod
    def build(cls, config, rank, *, forward_chunks, users):
        if rank not in (0, 1) or forward_chunks not in (1, 4):
            raise ValueError("Expected rank 0 or 1 and F1/F4")
        max_users = FlashConfig.MAX_TOKEN_SLOTS - (forward_chunks == 4)
        if not 1 <= users <= max_users:
            raise ValueError(f"Flash F{forward_chunks} supports 1 to {max_users} user slots")
        if config["num_hidden_layers"] != FlashConfig.NUM_LAYERS or config["max_position_embeddings"] != DEPTH:
            raise ValueError("Unsupported Flash model")
        start = rank * LAYERS_PER_STAGE
        layers = range(start, start + LAYERS_PER_STAGE)
        layout = KvLayout(config, layers, DEPTH, users)
        if layout.dsa != [i for i in FlashConfig.DSA_LAYERS if i in layers]:
            raise ValueError("Unexpected hybrid layer allocation")
        return cls(layout, forward_chunks)

    def token_slots(self):
        return self.layout.slots + int(self.forward_chunks == 4)

    def direct_mqa(self, mesh, cfg, weights, layer, *, cache_path=None):
        import ttnn
        from models.demos.deepseek_v3_d_p.tt.mla.direct_mqa import TtDirectMQA

        return TtDirectMQA(
            mesh,
            cfg,
            weights,
            layer,
            layout=self.layout,
            token_slots=self.token_slots(),
            dispatch_from=SPARSE_DISPATCH_FROM,
            # 5,632 / TP4 = 44 local K tiles. Four groups of 11 keep QKV unchunked and avoid
            # different BF16 rounding when packed forwards leave less L1 free.
            qkv_program_config=ttnn.MatmulReduceScatterPrefillProgramConfig(k_block=11, deterministic=True),
            cache_path=cache_path,
        )

    def allocate_caches(self, mesh, *, attention_only=False):
        """Only token caches need a scratch slot for packed forwards."""
        from models.demos.deepseek_v3_d_p.tt.kda.state_adapter import KdaStates
        from models.demos.deepseek_v3_d_p.tt.runners.kv_caches import HybridKvCaches

        layout = self.layout
        if tuple(mesh.shape) != (layout.sp, layout.tp):
            raise ValueError("Expected a full Flash stage")
        caches = HybridKvCaches.allocate(
            mesh_device=mesh,
            hf_config=layout,
            cache_format=layout.cache_format,
            seq_len=layout.padded_extent,
            mesh_shape=list(mesh.shape),
            sp_axis=0,
            tp_axis=1,
            num_kvpe_cache_layers=len(layout.dsa),
            num_index_layers=len(layout.dsa),
            num_users=self.token_slots(),
            bank_aligned=True,
        )
        if not attention_only:
            caches.kda_states = KdaStates.allocate(
                mesh, layout.geo, layer_ids=tuple(layout.gdp), num_slots=layout.slots
            )
        return caches

    def for_width(self, count):
        """An F4 allocation can also run a single-chunk plan on the same slots."""
        if count == 1 and self.forward_chunks == 4:
            return replace(self, forward_chunks=1)
        if count != self.forward_chunks:
            raise ValueError("Unsupported forward width for this allocation")
        return self

    def validate_forward(self, chunks, *, prefix_lengths):
        """Return next offsets without changing the caller's ownership map.

        The caller supplies only slots owned by the submitting sessions.
        Commit these offsets after device completion, never at validation time.
        """
        validate_chunks(
            chunks,
            chunk_size=CHUNK,
            forward_chunks=self.forward_chunks,
            num_users=self.layout.slots,
            max_seq_len=self.layout.padded_extent,
        )
        updated = dict(prefix_lengths)
        for chunk in chunks:
            if chunk.is_empty:
                if chunk != EMPTY_CHUNK:
                    raise ValueError("Noncanonical inactive lane")
                continue
            if chunk.actual_end > DEPTH or updated.get(chunk.slot_id) != chunk.actual_start:
                raise ValueError("Unowned slot, invalid prefix or logical overflow")
            updated[chunk.slot_id] = chunk.actual_end
        return updated
