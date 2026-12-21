# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Where a KV position and a query row live on a GLM-5.3 8x4 prefill stage.

Sparse (DSA) MLA always dedups its KVPE cache over every chip of the stage (ttMLA.set_tp_shard_kv): each
chunk of ``chunk`` tokens is cut into ``sp * tp`` stripes of ``chunk / (sp * tp)`` rows, and the chip at SP
position ``s`` and TP position ``t`` holds stripe ``s * tp + t`` (striped_cache_to_host). The query rows the
sparse attention runs for are sharded the same way at TP > 1 (ttMLA.reshards_heads_to_seq), so a chip
attends for exactly the tokens whose KV it wrote.

Chip id here is the row-major mesh index ``s * tp + t`` with SP on mesh axis 0, the production stage
(TtPrefillRuntimeConfig sp_axis=0). It is a mesh coordinate, not a PCIe or tray number.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class StageLayout:
    sp: int = 8
    tp: int = 4
    chunk: int = 5120

    def __post_init__(self):
        assert self.chunk % (self.sp * self.tp) == 0, "a chunk must split into whole stripes"

    @property
    def num_chips(self) -> int:
        return self.sp * self.tp

    @property
    def stripe_rows(self) -> int:
        """Rows of one chunk on one chip: ttMLA's dispatch_stripe_chunk (active_seq_len_local // tp)."""
        return self.chunk // (self.sp * self.tp)

    def owner_chip(self, pos):
        """Chip holding KV position ``pos`` (int or tensor), for chunks written at multiples of ``chunk``."""
        return (pos % self.chunk) // self.stripe_rows

    def coord(self, chip: int) -> tuple[int, int]:
        return divmod(chip, self.tp)

    def query_rows(self, chip: int) -> range:
        """This chip's query rows within one chunk (natural order; the DSA indexer forbids is_balanced)."""
        return range(chip * self.stripe_rows, (chip + 1) * self.stripe_rows)

    def chip_positions(self, chip: int, end: int) -> "list[range]":
        """Every KV position below ``end`` that ``chip`` owns, as one range per chunk."""
        out, r = [], self.stripe_rows
        for c0 in range(0, end, self.chunk):
            lo = c0 + chip * r
            hi = min(lo + r, end)
            if lo < hi:
                out.append(range(lo, hi))
        return out


GLM53_8X4 = StageLayout(sp=8, tp=4, chunk=5120)


def ubb_chips(u: int, layout: StageLayout = GLM53_8X4, ubb_mesh_rows: dict | None = None) -> list[int]:
    """Chips of UBB ``u``: the 8 chips of two adjacent SP rows by default.

    The default is an assumption, not a measurement: which mesh coordinates sit on one tray depends on the
    galaxy's cabling and the mesh graph descriptor. Pass ``ubb_mesh_rows`` ({u: [sp rows]}) or call
    ``chips_from_coords`` with coordinates read from the tray map of the galaxy under test."""
    rows = (ubb_mesh_rows or {})[u] if ubb_mesh_rows else [2 * u, 2 * u + 1]
    return [s * layout.tp + t for s in rows for t in range(layout.tp)]


def chips_from_coords(coords, layout: StageLayout = GLM53_8X4) -> list[int]:
    return sorted(s * layout.tp + t for s, t in coords)
