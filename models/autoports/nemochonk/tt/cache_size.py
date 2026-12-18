# SPDX-License-Identifier: Apache-2.0
"""Shared TP4 service and allocator sizing. The full attention cache is replicated per chip."""

from dataclasses import dataclass

BLOCK = 32
BF16_SLOTS = 576 * 1024
PREFIX_LIMIT = 5 * 1024**3
# Six local heads per layer. Convolution history is BF16 and recurrence is FP32.
SNAPSHOT_BYTES = 32 * 6 * (3 * 704 * 2 + 128 * 64 * 4)


def default_tokens(users, context):
    """Use the 5 GiB BF16 pool for concurrent requests, allowing a longer single sequence."""
    return max(context, min(users * context, PREFIX_LIMIT // 10240))


@dataclass(frozen=True)
class CacheSize:
    requested: int
    users: int
    bf16_million: bool = False

    def __post_init__(self):
        if self.bf16_million and not (self.users == 1 and 1048576 <= self.slots <= 1049600):
            raise ValueError("Million-token BF16 KV needs one user and 1048576–1049600 physical slots")

    @property
    def slots(self):
        # The pinned TT plugin appends one complete page per scheduled request.
        return ((self.requested + BLOCK - 1) // BLOCK + self.users) * BLOCK

    @property
    def compact(self):
        return self.slots > BF16_SLOTS and not self.bf16_million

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


def prefix_boundary(end, final, tail):
    """One prompt checkpoint per lane. vLLM recomputes at least one prompt token."""
    if tail and final and end >= 32768:
        end -= 1
    return end // BLOCK * BLOCK


def prefix_features(parser, *, served=False):
    if served:
        parser.add_argument(
            "--prefix-consumed",
            action="store_true",
            help="Prefer unpinned prompt snapshots already used for a restore when evicting",
        )
        parser.add_argument(
            "--prefix-retire",
            action="store_true",
            help="Allow replacing an uncontested snapshot after restore at 12–16 users",
        )
        parser.add_argument(
            "--prefix-prompt-only",
            action="store_true",
            help="Keep a full KV page private when any token on it was decoded",
        )
    parser.add_argument(
        "--prefix-tail", action="store_true", help="Retain an earlier page on aligned prompts of 32K or more"
    )
    parser.add_argument(
        "--prefix-generated", action="store_true", help="Snapshot complete generated pages from ordinary readbacks"
    )


def feature_flags(args):
    return [
        flag
        for flag in (
            "--prefix-tail",
            "--prefix-generated",
            "--prefix-prompt-only",
            "--prefix-retire",
            "--prefix-consumed",
        )
        if getattr(args, flag[2:].replace("-", "_"), False)
    ]
