# SPDX-License-Identifier: Apache-2.0
"""CPU-only allocation accounting, not device traffic, model RSS or request latency."""

import gc
import json

import torch
from dnij_prefix_pairs import memory

from models.demos.common.prefill.prefix_reuse import DEFAULT_CHAIN_SEED, ChunkStore, chain_hash


def main():
    c = 5120
    store = ChunkStore(256 << 20, tip_budget_bytes=0)
    parent = DEFAULT_CHAIN_SEED
    for i in range(13):
        ids = torch.arange(i * c, (i + 1) * c, dtype=torch.int32)
        h = chain_hash(parent, ids)
        if i == 0:
            print("baseline", memory())
        parts = [
            torch.full((1, 1, c // r, width), i + 1, dtype=torch.bfloat16) for r in (2, 2, 2, 1) for width in (512, 128)
        ]
        parts += [torch.ones(192, 512, dtype=torch.bfloat16) for _ in range(20)]
        assert store.put(h, parent, i * c, (i + 1) * c, ids, parts, 1)
        parent = h
        if i in (0, 1, 12):
            during = memory()
            del parts
            gc.collect()
            print(
                json.dumps(
                    dict(
                        records=i + 1,
                        tokens=(i + 1) * c,
                        rows=store.bytes,
                        resident_arena=store.resident_bytes,
                        mapped_arena=store.arena.size_bytes,
                        token_bytes=sum(e.tokens.numel() * e.tokens.element_size() for e in store.entries.values()),
                        rss_with_source=during,
                        rss_after=memory(),
                    )
                )
            )
        else:
            del parts


if __name__ == "__main__":
    main()
