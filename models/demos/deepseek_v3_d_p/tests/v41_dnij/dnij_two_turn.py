# SPDX-License-Identifier: Apache-2.0
"""Reproducible, tokenizer-independent two-turn token fixture (128-aligned migrated prefixes)."""

CHUNK = 5120


def two_turn():
    # Not a quality prompt. Exercise exact IDs incl. high bits, not a repeated single "prefix token".
    history = [1 + (97 * i + i // 7) % 120000 for i in range(13440)]
    assistant_reply = [58001 + i for i in range(128)]
    followup = [1 + (37 * i) % 65000 for i in range(4096)]
    return history, history + assistant_reply + followup
