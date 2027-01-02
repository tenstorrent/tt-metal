# SPDX-FileCopyrightText: © 2027 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DRAM plan of GLM-5.4 on one 8x4 Blackhole Galaxy: what remains per chip for the caches after the weights.

Host-side estimates from the config. ``dense_copies`` is how many times the mesh holds the non-expert weights (8 if each of
the 8 rows has its own copy, 1 if the 32 chips share one), ``cache_copies`` the same for a user's cache. The reserve (trace
region, working buffers) is an input, not a measurement: no GLM-5.4 run on the device exists yet.
"""

from __future__ import annotations

from dataclasses import dataclass

from models.demos.glm54.reference.checkpoint_layout import parameter_counts
from models.demos.glm54.tt.config import GLM54Config

GIB = 2**30
CHIPS = 32
CHIP_DRAM_BYTES = 8 * 4_272_341_376  # 8 banks, free bytes per bank on an empty device (ttnn.get_memory_view, l2-34)
BYTES = {"bf16": 2.0, "bfp8": 1.0625, "bfp4": 0.5625}  # bfp: one shared exponent byte for 16 elements


@dataclass(frozen=True)
class MemoryPlan:
    """One choice of data formats and copies."""

    cfg: GLM54Config
    experts: str = "bfp8"
    dense: str = "bfp8"
    cache: str = "bfp8"
    dense_copies: int = 1
    cache_copies: int = 1
    reserve_gib: float = 3.0

    @property
    def weight_bytes_per_chip(self) -> float:
        experts, other = parameter_counts(self.cfg)
        return (experts * BYTES[self.experts] + other * BYTES[self.dense] * self.dense_copies) / CHIPS

    @property
    def cache_bytes_per_token(self) -> float:
        """One user, one copy: a KVPE row per layer (MTP included) and an index key per indexer layer. Cycle 1 adds only
        its window, see ``window_bytes_per_user``."""
        cfg = self.cfg
        layers = cfg.num_hidden_layers + cfg.num_nextn_predict_layers
        index_layers = sum(cfg.has_indexer(i) for i in range(layers))
        return (layers * cfg.kvpe_dim + index_layers * cfg.index_head_dim) * BYTES[self.cache]

    @property
    def window_bytes_per_user(self) -> float:
        cfg = self.cfg
        return (cfg.loop_cycles - 1) * cfg.loop_layers * cfg.loop_swa_window * cfg.kvpe_dim * BYTES[self.cache]

    @property
    def headroom_bytes_per_chip(self) -> float:
        """What the caches can use. Negative if the weights and the reserve do not fit."""
        return CHIP_DRAM_BYTES - self.reserve_gib * GIB - self.weight_bytes_per_chip

    def users(self, context: int) -> int:
        """Users with ``context`` cached tokens each, if the caches spread evenly over the chips."""
        per_user = (context * self.cache_bytes_per_token + self.window_bytes_per_user) * self.cache_copies
        return max(0, int(self.headroom_bytes_per_chip * CHIPS // per_user))

    def row(self) -> str:
        """One line of the README table."""
        fits = self.headroom_bytes_per_chip > 0
        cells = [self.experts, self.dense, str(self.dense_copies), str(self.cache_copies)]
        cells += [f"{self.weight_bytes_per_chip / GIB:.1f}", f"{self.headroom_bytes_per_chip / GIB:.1f}"]
        cells += [str(self.users(n)) if fits else "-" for n in (131072, 1048576)]
        return "| " + " | ".join(cells) + " |"


def candidates(cfg: GLM54Config) -> list[MemoryPlan]:
    """The layouts under study."""
    return [
        MemoryPlan(cfg, experts=e, dense=d, dense_copies=dc, cache_copies=cc)
        for e, d, dc, cc in (
            ("bfp8", "bf16", 8, 4),
            ("bfp8", "bfp8", 8, 4),
            ("bfp8", "bf16", 1, 4),
            ("bfp8", "bf16", 1, 1),
            ("bfp4", "bf16", 8, 4),
            ("bfp4", "bf16", 1, 1),
        )
    ]
