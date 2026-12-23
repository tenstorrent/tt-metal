# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""File names shared by the routed expert writer and MoE block readers."""

from collections.abc import Iterator


def routed_expert_stems(prefix: str, slot: int) -> Iterator[str]:
    """Yield as_tensor cache names in flat_gather source order within one local expert."""
    for projection in ("gate", "up", "down"):
        yield f"{prefix}.local_{slot}_{projection}"


def bfp4_tile_name(stem: str) -> str:
    """Exact tensorbin name produced by as_tensor for the block's native format."""
    return f"{stem}_dtype_BFLOAT4_B_layout_TILE.tensorbin"
