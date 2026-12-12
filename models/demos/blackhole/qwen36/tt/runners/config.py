# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The one configuration object of the PUP prefill runner (Qwen3.5-9B / the FLUX.3 Klein prompt upsampler on one
(1, 4) Blackhole column). Every value is fixed in code; the runner's params set the serving shape.

The model's own settings are the column prefill profile (``Qwen36Model.from_pretrained(prefill_profile="column")``,
``Qwen36ModelArgs.set_column_prefill_profile``): this object holds only what the runtime adds around it (slots, the
traced tail buckets, the system-turn snapshot, the per-layer-group publish, the MTP level).

The d-gen prefill runs no LM head: decode computes the last prompt token.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

#: Rows of one row-table / chunk alignment: the GDN chunk and the column profile's smallest bucket.
ROW_ALIGN = 128


@dataclass(frozen=True)
class PupPrefillConfig:
    # --- serving shape (the runner's params override num_users / max_seq_len / chunk_size) ---
    tp: int = 4
    """One (1, 4) column: KV head h and GDN heads [8h, 8h + 8) live on chip h."""
    chunk_size: int = 4096
    """One chunk per PUP request: the longest request (10 references + a 450-token instruction) is 3502 tokens."""
    max_seq_len: int = 4096
    num_users: int = 1
    """One slot: the traces publish K / V into slot 0 of the engine cache (``update_padded_kv_cache``'s slot is static)."""
    block_size: int = 64
    """The model's paged-attention block; the slot owns max_seq_len / block_size consecutive blocks."""
    mtp_levels: int = 0
    """MTP levels whose layer K / V the prefill computes and publishes (``PREFILL_MTP_LEVELS``): 0, or 1 = the one MTP
    layer as model layer 32 of the K / V configs, decode's ``kv_migration_spec(mtp_level=1)``."""

    # --- traced tail buckets + publish ---
    buckets: tuple = (
        128, 256, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1536, 1792, 2048, 2304, 2560, 2688, 2816, 3072, 3328,
        3584,
    )  # fmt: skip
    """Traced tail buckets (rows; multiples of 128). A tail runs in the smallest bucket >= its length: 128 apart up to
    1280 (1 MP tail 1088 -> 1152), then 256 (10 refs: 2656 -> 2688)."""
    publish_segments: int = 4
    """Traces per bucket = layer groups published (and reported to the engine) as each finishes."""

    # --- system-turn snapshot ---
    prefix_max: int = 1024
    """Longest system turn kept as a snapshot (rows; the snapshot's K / V buffers are this long)."""
    prefix_align: int = ROW_ALIGN
    """Snapshot boundary: the system turn floored to this (the GDN chunk)."""
    prefix_slots: int = 4
    """Snapshots kept (LRU): one per distinct system turn (PUP: t2i, i2i)."""

    def __post_init__(self):
        if self.num_users != 1:
            raise ValueError(f"num_users {self.num_users}: the PUP prefill serves one slot (PREFILL_NUM_USERS=1)")
        if self.max_seq_len % self.block_size or self.chunk_size % self.block_size:
            raise ValueError("max_seq_len and chunk_size must be whole paged-attention blocks")
        if self.chunk_size > self.max_seq_len:
            raise ValueError(f"chunk_size {self.chunk_size} > max_seq_len {self.max_seq_len}")
        if not self.buckets or any(b % ROW_ALIGN for b in self.buckets) or self.prefix_align % ROW_ALIGN:
            raise ValueError(f"buckets / prefix_align: multiples of {ROW_ALIGN}")
        if self.prefix_max % self.block_size or self.prefix_max > self.max_seq_len:
            raise ValueError("prefix_max: whole blocks, at most max_seq_len")
        if self.publish_segments < 1:
            raise ValueError("publish_segments >= 1")
        if self.mtp_levels not in (0, 1):
            raise ValueError(f"mtp_levels {self.mtp_levels}: the PUP prefill publishes MTP level 1 at most")

    @property
    def blocks_per_slot(self) -> int:
        return self.max_seq_len // self.block_size

    def with_serving(self, *, num_users=None, max_seq_len=None, chunk_size=None, mtp_levels=None) -> "PupPrefillConfig":
        """The same settings at a deployment's slot count / sequence length / MTP levels (from the runner's params)."""
        kw = {"num_users": num_users, "max_seq_len": max_seq_len, "chunk_size": chunk_size, "mtp_levels": mtp_levels}
        return replace(self, **{k: int(v) for k, v in kw.items() if v is not None})


DEFAULT_CONFIG = PupPrefillConfig()
