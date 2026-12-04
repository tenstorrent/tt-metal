# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Blackhole prefetcher sender/receiver map for unit tests. Source: models/ttt_compat/tt/prefetcher.py and models/ttt_compat/tt/prefetcher/prefetcher_config.yaml."""

ARCH_CONFIG = {
    "blackhole": {
        "dram_banks": [1, 3, 2, 0, 5, 7, 6, 4],
        "legal_receiver_cores": [1, 2, 3, 8, 10],
        "bank_ordered_y_coords": {"left": [9, 1, 7, 3], "right": [0, 2, 6, 4]},
        "sender_cols": {"left": 0, "right": 7},
        "sender_rows": {
            "left": {"active": [0, 3, 7, 9], "inactive": [1, 2, 4, 5, 6, 8]},
            "right": {"active": [1, 4, 6, 9], "inactive": [0, 2, 3, 5, 7, 8]},
        },
        "receiver_cols": {"left": [1, 7], "right": [8, 11]},
    }
}


def generate_sender_receiver_mapping(num_receivers_per_sender: int = 8) -> dict:
    """Sender core -> receiver cores for the Blackhole prefetcher placement."""
    cfg = ARCH_CONFIG["blackhole"]
    left_y = cfg["bank_ordered_y_coords"]["left"]
    right_y = cfg["bank_ordered_y_coords"]["right"]
    left_sender_col = cfg["sender_cols"]["left"]
    right_sender_col = cfg["sender_cols"]["right"]
    left_senders = [(left_sender_col, r) for r in left_y]
    right_senders = [(right_sender_col, r) for r in right_y]
    mapping = {}
    for sx, sy in left_senders:
        mapping[(sx, sy)] = [(x, sy) for x in range(1, num_receivers_per_sender + 1)]
    for sx, sy in right_senders:
        cols = list(range(8, 11)) + [x for x in range(8) if x != right_sender_col]
        mapping[(sx, sy)] = [(x, sy) for x in cols[:num_receivers_per_sender]]
    return mapping
