# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Stage-local Flash layer numbers and validation before state mutation."""

from dataclasses import dataclass, replace

from models.demos.common.prefill.prefill_chunk import EMPTY_CHUNK, validate_chunks
from models.demos.deepseek_v3_d_p.tt.kimi_k3.layer_schedule import KimiK3LayerSchedule

from .kv_layout import KvLayout
from .model_config import FlashConfig

CHUNK = 2560
DEPTH = 1048576


@dataclass(frozen=True)
class FlashStage:
    schedule: KimiK3LayerSchedule
    layout: KvLayout
    forward_chunks: int

    @classmethod
    def build(cls, config, rank, *, forward_chunks, users):
        if rank not in (0, 1) or forward_chunks not in (1, 4):
            raise ValueError("Expected rank 0 or 1 and F1/F4")
        if not 1 <= users <= FlashConfig.MAX_USERS:
            raise ValueError(f"Flash supports 1 to {FlashConfig.MAX_USERS} user slots")
        if config["num_hidden_layers"] != 52 or config["max_position_embeddings"] != DEPTH:
            raise ValueError("Unsupported Flash model")
        start = rank * 26
        layout = KvLayout(config, (4, 4), range(start, start + 26), CHUNK, DEPTH, users)

        class ScheduleConfig:
            NUM_LAYERS = 52

            @staticmethod
            def mla_layer_ids():
                return [i for i, k in enumerate(config["layer_types"]) if k == "deepseek_sparse_attention"]

        schedule = KimiK3LayerSchedule.build(ScheduleConfig, start, 26)
        if schedule.num_mla_layers != 6 or tuple(layout.gdp) != schedule.rank_kda_layer_ids():
            raise ValueError("Unexpected hybrid layer allocation")
        return cls(schedule, layout, forward_chunks)

    @property
    def combine_landing(self) -> str | None:
        # Reduce skew at the combine-to-tail boundary on the lower 4x4.
        # The upper stage and F4 allocations keep the shared block's default.
        return "shared_flat_cores" if self.forward_chunks == 1 and self.layout.layers[0] == 26 else None

    def gdp_placement(self, grid: tuple[int, int]) -> str:
        """Use twelve single-head relays for the F1 allocation on a full Blackhole grid."""
        return "single" if self.forward_chunks == 1 and grid == (12, 10) else "standard"

    def pin_two_experts(self, *, routed_bf8: bool) -> bool:
        """Use the two-expert BFP4_B schedule for one chunk on either stage."""
        return self.forward_chunks == 1 and not routed_bf8

    def balance_experts(self, conversion: str | None) -> bool:
        """Keep F4, its serial warm-up and all comparison weights in the donor's order."""
        return FlashConfig.BALANCE_F1_EXPERTS and self.forward_chunks == 1 and conversion == "projected"

    def token_slots(self):
        return self.layout.slots + int(self.forward_chunks == 4)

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

    def completion(self, local_index):
        if not 0 <= local_index < 26:
            raise IndexError(local_index)
        i = self.schedule.global_index(local_index)
        return i, (0, 1) if self.schedule.local_is_mla(local_index) else (2, 3)
