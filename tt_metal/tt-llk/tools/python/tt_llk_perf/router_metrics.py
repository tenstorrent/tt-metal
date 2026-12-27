# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Totals over the counts of one NoC and one launch, by label (a port name, with _VC<n> when channels are kept apart)."""

ROUTER_PREFIX = "router_"

ROUTER_METRIC_LABELS = {
    "router_out_count": "Router Output Count",
    "router_in_count": "Router Input Count",
}


def _port_of(label: str) -> str:
    return label.split("_VC", 1)[0]


def _total(counts, prefix):
    values = [v for label, v in counts.items() if _port_of(label).startswith(prefix)]
    return sum(values) if values else None


def compute_router_metrics(counts) -> dict:
    """Counts leaving and entering the router of one NoC over one launch, over the captured ports and channels."""
    return {
        "router_out_count": _total(counts, "OUT_PORT"),
        "router_in_count": _total(counts, "IN_PORT"),
    }


def router_metric_label(key: str) -> str:
    return ROUTER_METRIC_LABELS.get(key, key)
