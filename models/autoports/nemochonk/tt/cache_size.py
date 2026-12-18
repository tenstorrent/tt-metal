# SPDX-License-Identifier: Apache-2.0
"""Shared TP4 service and allocator sizing. The full attention cache is replicated per chip."""

from dataclasses import dataclass

BLOCK = 32
BF16_SLOTS = 576 * 1024
PREFIX_LIMIT = 5 * 1024**3
# Six local heads per layer. Convolution history is BF16 and recurrence is FP32.
SNAPSHOT_BYTES = 32 * 6 * (3 * 704 * 2 + 128 * 64 * 4)


@dataclass(frozen=True)
class CacheSize:
    requested: int
    users: int

    @property
    def slots(self):
        # The pinned TT plugin appends one complete page per scheduled request.
        return ((self.requested + BLOCK - 1) // BLOCK + self.users) * BLOCK

    @property
    def compact(self):
        return self.slots > BF16_SLOTS

    @property
    def bytes_per_token(self):
        # BFP8_B uses one 1088-byte tile per pair of KV rows.
        return 8 * ((544 if self.compact else 1024) + 128 * 2)

    @property
    def kv_bytes(self):
        return self.slots * self.bytes_per_token

    @property
    def prefix_allowed(self):
        # The budget covers the page-rounded user pool. Output guards
        # remain separate, at most 5 MiB at 16 BF16 users.
        return (self.slots - self.users * BLOCK) * self.bytes_per_token <= PREFIX_LIMIT

    def check_prefix(self, slots, chunk):
        if not 0 <= slots <= 32:
            raise ValueError("Use between 0 and 32 snapshots")
        if slots and (chunk < BLOCK or not self.prefix_allowed):
            raise ValueError("Prefix snapshots require chunks of at least 32 and a KV pool up to 5 GiB per chip")
