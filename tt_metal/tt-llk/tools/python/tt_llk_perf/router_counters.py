# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Decoder of the metal profiler's NoC router counter markers; layout in docs/performance_counters/router_counters.md."""

from typing import Dict, List, NamedTuple

from . import headers, router_metrics, tile_launch

_MARKERS = headers.router_constants()
HEADER_MARKER_ID = _MARKERS["HEADER_MARKER_ID"]
PAIR_MARKER_ID_BASE = _MARKERS["PAIR_MARKER_ID_BASE"]
MAX_PAIRS = _MARKERS["MAX_PAIRS"]
MARKER_IDS = tuple(range(HEADER_MARKER_ID, PAIR_MARKER_ID_BASE + MAX_PAIRS))


class Launch(NamedTuple):
    option: int
    num_nocs: int
    values: List[
        int
    ]  # flat, in capture order; an odd count keeps the padding zero of the last pair


def capture_core(arch, risc_type) -> bool:
    """True for the one core per tile that captures: BRISC on Blackhole, DM0 on Quasar."""
    arch = headers.normalize_arch(arch)
    risc = str(risc_type).upper()
    if arch == "quasar":
        return risc == "QUASAR_DM0"
    return arch == "blackhole" and risc == "BRISC"


def unpack_launch(header: int, pairs: Dict[int, int]) -> Launch:
    """Rebuild one launch from the header payload and {pair index: payload}; raises when a pair is missing."""
    option, num_nocs, flat = tile_launch.unpack_pairs(header, pairs)
    return Launch(option, num_nocs, flat)


def value_labels(arch, option, include_dir=None) -> List[str]:
    """Names of the values of one NoC in capture order: the port, plus _VC<n> when the channels are kept apart."""
    selected = headers.router_option(arch, option, include_dir)
    if not selected.banks:
        raise ValueError(f"option {option:#x} selects no router bank on {arch}")
    if not selected.vcs:
        raise ValueError(f"option {option:#x} selects no virtual channel")
    if selected.per_vc:
        return [f"{b.port}_VC{vc}" for b in selected.banks for vc in selected.vcs]
    return [b.port for b in selected.banks]


def decode_launch(arch, launch: Launch, include_dir=None) -> Dict[int, Dict[str, int]]:
    """NoC index -> {value label: count over the launch}. Raises when the value count does not fit the option."""
    labels = value_labels(arch, launch.option, include_dir)
    expected = len(labels) * launch.num_nocs
    if len(launch.values) != expected + expected % 2 or any(launch.values[expected:]):
        raise ValueError(
            f"{len(launch.values)} values captured, option {launch.option:#x} on {arch} needs {expected}"
        )
    per_noc = len(labels)
    return {
        noc: {label: launch.values[noc * per_noc + i] for i, label in enumerate(labels)}
        for noc in range(launch.num_nocs)
    }


def decode_router_launch(arch, launch: Launch, include_dir=None) -> Dict[str, object]:
    """Named view of one launch: counts per NoC plus the totals and what a count is."""
    table = headers.router_counter_table(arch, include_dir)
    counts = decode_launch(arch, launch, include_dir)
    return {
        "option": launch.option,
        "count_kind": table.count_kind,
        "counts": counts,
        "metrics": {
            noc: router_metrics.compute_router_metrics(c) for noc, c in counts.items()
        },
    }


def group_launches(rows) -> Dict[tuple, Dict[int, int]]:
    """Router counter markers of the rows grouped per launch; see tile_launch.group_launches."""
    return tile_launch.group_launches(rows, MARKER_IDS)
