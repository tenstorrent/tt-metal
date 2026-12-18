# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Independent geometry and tuned inputs for the 512-wide ring attention tests."""

import json
from functools import lru_cache
from pathlib import Path

import ttnn

GLOBAL_PACKED_DIM = 512 + 128
TILE_HEIGHT = 32
_GLOBAL_Q_CHUNKS = (96, 128)


@lru_cache(maxsize=1)
def _load_global_ring_sdpa_configs():
    """Load the tuned ring SDPA configurations from a JSON file."""
    try:
        data = json.loads(Path(__file__).with_name("ring_sdpa_configs.json").read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict) or not isinstance(data.get("configs"), dict):
        return {}

    return {int(chunk): tuple(config) for chunk, config in data["configs"].items()}


def _k_splits(units, grid):
    """3 if three bands of whole rows of the (head, Q chunk) units fit grid (cols, rows), else 1, as the op counts
    them. The op also caps sliding layers by their window; Gemma4's 1024 allows 4."""
    return 3 if 3 * -(-units // grid[0]) <= grid[1] else 1


def ring_sdpa_chunk_sizes(q_slab_tokens, sliding, num_heads=8, grid=(11, 10), *, use_tuned_configs=False):
    """(q_chunk_size, k_chunk_size, k_splits, segmented_accumulation) for the ring SDPA, from the per-rank Q slab
    (chunk / CP), the local heads and the SDPA grid (columns, rows).
    """
    num_cores = grid[0] * grid[1]
    if sliding:
        q_chunk = 128
        return q_chunk, 128, _k_splits(num_heads * -(-q_slab_tokens // q_chunk), grid), False

    if use_tuned_configs and num_heads == 8 and tuple(grid) == (11, 10):
        tuned = _load_global_ring_sdpa_configs().get(q_slab_tokens * 8)
        if tuned is not None:
            return tuned

    # Short slabs: 4 Q chunks per head are too few to fill the grid, so K is split over 3 bands. The op refuses
    # segmented accumulation with a K split, so it is on only where the split does not fit.
    if q_slab_tokens <= 512:
        q_chunk = q_slab_tokens // 4
        q_chunk = q_chunk if q_chunk > 0 and q_chunk % TILE_HEIGHT == 0 else TILE_HEIGHT
        units = num_heads * -(-q_slab_tokens // q_chunk)
        k_splits = _k_splits(units, grid)
        return q_chunk, 256, k_splits, k_splits == 1 and units <= num_cores

    # Segmented accumulation needs one Q chunk per core.
    for q_chunk in _GLOBAL_Q_CHUNKS:
        if -(-q_slab_tokens // q_chunk) * num_heads <= num_cores:
            return q_chunk, 256, 1, True

    return _GLOBAL_Q_CHUNKS[0], 256, 1, False


def prefill_chunk_geometry_error(prefill_chunk_size, cp_degree, max_seq_len, *, tp_degree):
    """Reason this chunk geometry is unusable, or None. The ring SDPA validates the rest at compile."""
    if max_seq_len <= 0 or prefill_chunk_size <= 0:
        return "sequence and chunk lengths must be positive"
    if max_seq_len % prefill_chunk_size:
        return "prefill chunks must divide max_seq_len"
    # Each chunk is split across CP, then across TP.
    # Each device keeps chunk_size / (CP * TP) token rows,
    # which must be a multiple of 32 so each shard contains whole tiles.
    if prefill_chunk_size % (cp_degree * tp_degree * ttnn.TILE_SIZE):
        return (
            f"prefill chunk {prefill_chunk_size} must be a multiple of CP x TP x {ttnn.TILE_SIZE} = "
            f"{cp_degree * tp_degree * ttnn.TILE_SIZE} for the sequence-parallel residual"
        )
    # Sliding layers step through the per-rank slab in whole K chunks. The chunked sliding SDPA accepts only a
    # 128-token K chunk (ring_joint_sdpa validation), so a slab that is not a multiple of it cannot run.
    slab = prefill_chunk_size // cp_degree
    sliding_k_chunk = ring_sdpa_chunk_sizes(slab, sliding=True)[1]
    if slab % sliding_k_chunk:
        return (
            f"prefill chunk {prefill_chunk_size} gives a {slab}-token slab per CP rank; sliding attention needs a "
            f"multiple of its {sliding_k_chunk}-token K chunk (chunk a multiple of {cp_degree * sliding_k_chunk})"
        )
    return None
