# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The balanced expert placements of scripts/fit_expert_placement.py, for an adapter's moe_block_expert_chips."""

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional


@lru_cache(maxsize=None)
def _read(path: Path) -> dict[int, list[int]]:
    rows = (line.split() for line in path.read_text().splitlines() if line and not line.startswith("#"))
    return {int(layer): [int(c, 32) for c in chips] for layer, chips in rows}


def balanced_expert_chips(path: Path, layer_idx: int) -> Optional[list[int]]:
    """With TT_PREFILL_BALANCED_EXPERTS=1, the chip (SP row * TP + TP column) of each expert of a layer in the map file.
    None, the cache's own placement: without it, or for a layer the file does not list."""
    if os.environ.get("TT_PREFILL_BALANCED_EXPERTS", "0") != "1":
        return None
    return _read(path).get(layer_idx)
