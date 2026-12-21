# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Launch grouping and pair unpacking shared by the tile-wide counter decoders (NoC interface and router counters)."""

from typing import Dict, List, Tuple

_MASK32 = 0xFFFFFFFF


def unpack_pairs(header: int, pairs: Dict[int, int]) -> Tuple[int, int, List[int]]:
    """(low half of the header, high half of the header, flat values) from the header payload and {pair index: payload}.
    Each pair is value[2k + 1] << 32 | value[2k]; raises when a pair index is missing.
    """
    flat: List[int] = []
    for k in range(len(pairs)):
        if k not in pairs:
            raise ValueError(f"pair {k} missing from the launch")
        flat += [pairs[k] & _MASK32, pairs[k] >> 32]
    return header & _MASK32, header >> 32, flat


def group_launches(rows, marker_ids) -> Dict[tuple, Dict[int, int]]:
    """(device_id, run_host_id, core_x, core_y, risc_type, record_time) -> {marker id: payload} for the given marker ids.
    A mesh op gives every chip one run_host_id, so launches are keyed by device too.
    """
    launches: Dict[tuple, Dict[int, int]] = {}
    for row in rows:
        marker_id = int(row["marker_id"])
        if marker_id not in marker_ids:
            continue
        key = (
            row["device_id"],
            row["run_host_id"],
            row["core_x"],
            row["core_y"],
            row["risc_type"],
            int(row["record_time"]),
        )
        launches.setdefault(key, {})[marker_id] = int(row["data"])
    return launches
