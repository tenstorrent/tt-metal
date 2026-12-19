# SPDX-License-Identifier: Apache-2.0
"""Shared TP4 service and allocator sizing. The full attention cache is replicated per chip."""

from dataclasses import dataclass

BLOCK = 32
BF16_SLOTS = 576 * 1024
PREFIX_LIMIT = 5 * 1024**3
# Six local heads per layer. Convolution history is BF16 and recurrence is FP32.
SNAPSHOT_BYTES = 32 * 6 * (3 * 704 * 2 + 128 * 64 * 4)


def seeded_pool(batch, capacity, context, tokens, active):
    """Standard B1/B16 traces share the server's context and guard pages."""
    if capacity != 16 or batch not in (1, 16) or not context or not tokens:
        raise ValueError("A full worker replay requires B1 or B16, capacity 16 and both pool settings")
    arena = CacheSize(tokens, capacity)
    if active <= 0 or active > context or ((active + BLOCK - 1) // BLOCK) * batch * BLOCK > tokens:
        raise ValueError("Seeded rows and feedback must fit both the page table and physical KV")
    if arena.compact:
        raise ValueError("Standard worker pool replay requires BF16 KV")
    return arena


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


def same_trace(start, end, boundary, buckets):
    """Can one prompt trace also save its final complete page?"""
    if not (start % BLOCK == 0 and start < boundary < end and boundary == end // BLOCK * BLOCK):
        return False
    # Keep the existing split across trace boundaries. It can avoid
    # doubling the first pass to handle just a few more rows.
    return any(end - start <= n for n in buckets) and not any(boundary - start <= n < end - start for n in buckets)


def prefix_features(parser, *, served=False):
    if served:
        parser.add_argument(
            "--prefix-reserve",
            action="store_true",
            help="Reserve up to 49152 KV tokens for active decodes when admitting more conversations",
        )
        parser.add_argument(
            "--prefix-inline",
            action="store_true",
            help="Save a whole-page recurrent checkpoint before the final prompt rows",
        )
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
            "--prefix-inline",
            "--prefix-reserve",
        )
        if getattr(args, flag[2:].replace("-", "_"), False)
    ]


@dataclass(frozen=True)
class ConversationPool:
    """BF16-only B16 allocation backed by the space recovered from split routed weights."""

    requested: int
    users: int
    context: int
    token_count = 884736
    compact = False
    bytes_per_token = 10240
    prefix_allowed = True

    def __post_init__(self):
        if (self.requested, self.users, self.context) != (self.token_count, 16, 131072):
            raise ValueError(f"Conversation pool requires {self.token_count} KV tokens, B16 and a 131072-token context")

    @property
    def slots(self):
        return self.requested + BLOCK * self.users

    @property
    def kv_bytes(self):
        return self.slots * self.bytes_per_token

    def check_prefix(self, slots, chunk):
        if (slots, chunk) != (32, 4096):
            raise ValueError("Conversation pool requires 32 snapshots and 4096-token chunks")

    def check_memory(self, slots, free, largest):
        if slots != self.slots:
            raise ValueError(f"Conversation pool needs {self.slots} physical slots, got {slots}")
        # Eight banks per Blackhole. Each of eight KV buffers needs an
        # independent contiguous allocation. Account for 32 snapshot
        # slots and 1 GiB/chip for the remaining scratch and activations.
        required = self.kv_bytes + 32 * SNAPSHOT_BYTES + (1 << 30)
        if free * 8 < required or largest * 8 < self.slots * 1024:
            raise ValueError(f"Conversation pool cannot fit in {free} bytes per bank, largest range {largest}")


class LargeConversationPool(ConversationPool):
    """Same layout and memory guards, with another 3072 physical pages."""

    token_count = 983040


class ExtendedConversationPool(LargeConversationPool):
    """Same physical arena. Keep the logical tables below the 256K TP scan switch."""

    length = 240 * 1024

    def __post_init__(self):
        if (self.requested, self.users, self.context) != (self.token_count, 16, self.length):
            raise ValueError(f"Extended sessions require {self.token_count} KV tokens, B16 and {self.length} context")


def conversation_pool(requested, users, context):
    if context == ExtendedConversationPool.length:
        return ExtendedConversationPool(requested, users, context)
    layout = LargeConversationPool if requested == LargeConversationPool.token_count else ConversationPool
    return layout(requested, users, context)


def service_pool(args):
    if getattr(args, "conversation_pool", False):
        return conversation_pool(args.kv_tokens, args.users, args.context)
    return CacheSize(args.kv_tokens, args.users, bf16_million=bool(getattr(args, "bf16_million", False)))
