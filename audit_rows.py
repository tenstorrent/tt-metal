# SPDX-License-Identifier: Apache-2.0
"""Raw decode controls for the CI decode audit."""

Row = tuple[str, int, float, float, float]
Rows = tuple[Row | None, ...]


def snapshot(requests: dict, ids: list[str], positions: tuple[int, ...] | None) -> Rows:
    """Place only submitted requests into physical sampling slots."""
    rows = [None] * 32
    if positions is None:
        positions = range(len(ids))
    for pos, rid in zip(positions, ids, strict=True):
        if not 0 <= pos < 32 or rows[pos] is not None:
            raise ValueError(f"Invalid decode slot {pos}")
        p = requests[rid].sampling_params
        rows[pos] = (rid, p.top_k, p.top_p, p.temperature, p.min_p)
    return tuple(rows)


def draws(word: int, count: int) -> float:
    """Reconstruct the uniform in math.hpp from the pre-draw state."""
    mask = 2**32 - 1
    x = (word + count * 0x9E3779B9) & mask
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & mask
    x = ((x ^ (x >> 15)) * 0x846CA68B) & mask
    return (x ^ (x >> 16)) / 2**32
