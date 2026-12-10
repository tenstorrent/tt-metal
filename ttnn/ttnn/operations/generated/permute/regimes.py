# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Which regime a permute call runs: the regimes the op can build, the calls each can take, and the one the op
picks for a call.

The program builder (permute_program_artifacts.plan_call) picks its regime through `pick`.
"""

from __future__ import annotations

# The regimes, by name (permute_program_artifacts.py describes the program of each). Their order gives each its id,
# which the kernels are compiled with (permute_program_artifacts.REGIME_IDS).
REGIMES = (
    # Whole pages to remapped pages over the grid, reader and writer harts only (W stays last).
    "PageCopy",
    # Each output tile assembled from up to 32 input tile-rows by face-row reads, written whole.
    "TileRowGather",
    # Row-major slab stripes of 32 q-rows, as wide as the stripe rule says: tilize and 32x32 transpose on 4 NEOs,
    # then one write per DRAM bank run of output pages (bank_run_domain) or one per row segment.
    "RowTranspose",
    # Whole tile in, transposed on a NEO, whole tile out (H and W swapped).
    "TileTranspose",
    # M tiles of a slab gathered (or read whole), transposed on a NEO, scattered (or written whole).
    "TileSlabTranspose",
    # No compute kernel: each input tile of a whole-tile-read, scattered-row call is regrouped by the data-movement
    # harts' own loads and stores (in place, by the cluster whose L1 bank holds it, or after reading its valid
    # faces), one 64-B transposed row per valid column, written as two face rows.
    "TileColumnGather",
    # An L1 input with one bank a cluster: each cluster's NEOs transpose the tiles of its own bank where they lie (a
    # ring borrowed from the input, credited by the compute kernel itself, no read), and its writer harts write each
    # transposed tile whole, or its valid rows as face rows.
    "TileTransposeInPlace",
)

# The most valid input columns (the input's W, every tile's columns when W <= 32) a call that both TileColumnGather and
# TileSlabTranspose can take gives TileColumnGather: its harts regroup each valid column by loads and stores, where
# the NEO path transposes whole tiles behind a compute kernel's fixed cost and writes the same face rows. With more
# columns the harts' work per column outweighs that fixed cost.
GATHER_MAX_COLUMNS = 2


def takes(regime: str, layout_is_tile: bool, p, *, columns=None, elem_bytes=None, bank_local=False) -> bool:
    """Whether `regime` can take the call: its predicate on the layout, the canonical rank-4 permutation p, the
    input's W (`columns`), its element size, and `bank_local`: the input is interleaved in L1 with one bank a
    cluster, every bank that holds a page on a cluster of the grid, and a bank's pages and the output ring they
    need each fit one ring (permute_program_artifacts.in_place_layout)."""
    if regime == "PageCopy":
        return p[3] == 3 and (not layout_is_tile or p[2] == 2)
    if regime == "TileRowGather":
        return layout_is_tile and p[3] == 3 and p[2] != 2
    if regime == "RowTranspose":
        return not layout_is_tile and p[3] != 3
    if regime == "TileTranspose":
        return layout_is_tile and p[2] == 3 and p[3] == 2
    if regime == "TileSlabTranspose":
        return layout_is_tile and p[3] != 3 and not (p[2] == 3 and p[3] == 2)
    if regime == "TileColumnGather":
        # The M tile is the input tile (q = H) and its transposed rows are scattered; the regroup packs two 2-byte
        # values a word.
        return layout_is_tile and p[3] == 2 and p[2] != 3 and elem_bytes == 2
    if regime == "TileTransposeInPlace":
        # The M tile is the input tile (q = H: whole-tile reads), and the input's own bank is the ring.
        return layout_is_tile and p[3] == 2 and bank_local
    raise ValueError(f"permute: unknown split {regime!r}; the op has {sorted(REGIMES)}")


def select_regime(layout_is_tile: bool, p, *, columns=None, elem_bytes=None, bank_local=False) -> str:
    """The regime is a function of the layout, the canonical rank-4 permutation, where the input's pages lie
    (`bank_local`), and, where TileColumnGather and TileSlabTranspose can both take the call, of its valid columns:
    the first five predicates partition every call; TileTransposeInPlace takes every whole-tile-read call (p[3] = 2)
    whose input is bank-local, as it removes all of the call's reads; of the rest, TileColumnGather takes a call of
    TileSlabTranspose's with at most GATHER_MAX_COLUMNS valid columns."""
    if p[3] == 3:
        if not layout_is_tile or p[2] == 2:
            return "PageCopy"
        return "TileRowGather"
    if not layout_is_tile:
        return "RowTranspose"
    if takes("TileTransposeInPlace", layout_is_tile, p, bank_local=bank_local):
        return "TileTransposeInPlace"
    if p[2] == 3 and p[3] == 2:
        return "TileTranspose"
    if (
        takes("TileColumnGather", layout_is_tile, p, elem_bytes=elem_bytes)
        and columns is not None
        and columns <= GATHER_MAX_COLUMNS
    ):
        return "TileColumnGather"
    return "TileSlabTranspose"


def pick(layout_is_tile: bool, p, split: str | None = None, *, columns=None, elem_bytes=None, bank_local=False) -> str:
    """The regime of a call: `split` where a regime is named (a test building one that the op would not pick), else
    the selection. A named regime whose predicate does not hold raises ValueError: nothing falls back silently."""
    chosen = select_regime(layout_is_tile, p, columns=columns, elem_bytes=elem_bytes, bank_local=bank_local)
    wanted = split or None
    if wanted is None:
        return chosen
    if not takes(wanted, layout_is_tile, p, columns=columns, elem_bytes=elem_bytes, bank_local=bank_local):
        raise ValueError(
            f"permute: split {wanted!r} cannot take this call (layout {'TILE' if layout_is_tile else 'ROW_MAJOR'}, "
            f"permutation {list(p)}): its predicate does not hold; the call's regime is {chosen!r}"
        )
    return wanted
