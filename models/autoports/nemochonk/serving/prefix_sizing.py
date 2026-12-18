# SPDX-License-Identifier: Apache-2.0
"""CPU snapshot pressure model using exact recorded tokens and synthetic independent lanes."""

import argparse
import json
from collections import deque
from pathlib import Path

import torch

from ..tt.cache_size import SNAPSHOT_BYTES
from ..tt.prefix.cache import PrefixCache
from .session import Tokens
from .trajectory import load_turns, overlap


class Store:
    """Verify restored lane and absolute end without materializing each 6.77 MiB state."""

    def __init__(self, users, slots):
        self.capacity = slots
        self.live = [0] * users
        self.saved = [None] * slots

    def copy(self, lane, slot, *, save):
        state = lane, self.live[lane]
        if save:
            self.saved[slot] = state
        elif self.saved[slot] != state:
            raise AssertionError((state, self.saved[slot]))


def replay(turns, users, slots, *, generated, chunk=2048, delay=2, retire=False, tail=True):
    """Synchronous turn arrivals and resident decode. Assume KV blocks are available."""
    if not 1 <= users <= 16 or not 1 <= slots <= 32 or delay < 0 or chunk < 32 or chunk % 32:
        raise ValueError("Expected 1–16 lanes, 1–32 slots, whole-page chunks and a nonnegative readback delay")
    store = Store(users, slots)
    cache = PrefixCache(store, generated=generated, tail=tail, retire=retire)
    previous = []
    ideal = 0
    for turn in turns:
        prompt, output = turn["prompt"], turn["output"]
        # Only the first token differs across simulated users. Each lane
        # keeps its identity across all turns, including old prompt tokens.
        ids = torch.tensor(prompt, dtype=torch.int32).repeat(users, 1)
        ids[:, 0] = (ids[:, 0] + torch.arange(users)) % 262144
        limit = overlap(previous, prompt)
        ideal += limit
        owners = [Tokens(row) for row in ids]
        starts = [cache.clip(owner, limit) for owner in owners]
        for lane, start in enumerate(starts):
            if start:
                store.live[lane] = start
                cache.restore(lane, ids[lane, :start])
        for lane, start in enumerate(starts):
            for offset in range(start, len(prompt), chunk):
                end = min(len(prompt), offset + chunk)
                boundary = cache.boundary(end, end == len(prompt))
                if boundary > offset:
                    store.live[lane] = boundary
                    cache.save(lane, ids[lane, :boundary])
            if generated:
                cache.begin(lane, ids[lane])
        if generated:
            pending = deque()
            for i, token in enumerate(output[:-1]):
                pos = len(prompt) + i
                for lane in range(users):
                    store.live[lane] = pos + 1
                    cell = cache.consume(lane, pos, token if not i else None, True)
                    pending.append((cell, output[i + 1]))
                while len(pending) > delay * users:
                    cell, value = pending.popleft()
                    cell[0] = value
            for cell, value in pending:
                cell[0] = value
        for lane in range(users):
            cache.release(lane)
        del owners
        previous = prompt + output[:-1]
        if len(cache.slots) + len(cache.free) != slots:
            raise AssertionError("Snapshot leak after release")
    return dict(
        users=users,
        slots=slots,
        generated=generated,
        tail=tail,
        retire=retire,
        retired=cache.retired,
        per_chip_mib=slots * SNAPSHOT_BYTES / 2**20,
        restored_per_user=cache.reused / users,
        shared_per_user=ideal,
        generated_saves=cache.generated_saved,
        skipped=cache.skipped,
        dropped=cache.deferred_dropped,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", type=Path)
    p.add_argument("--task-id")
    p.add_argument("--users", type=int, nargs="+", default=[1, 4, 8, 12, 16])
    p.add_argument("--slots", type=int, nargs="+", default=[16, 32])
    p.add_argument("--delay", type=int, default=2)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--retire", action="store_true", help="Compare pin lifetimes with prompt-only KV and default tails")
    args = p.parse_args()
    torch.set_num_threads(1)
    turns = load_turns(args.job, args.task_id, count=0)
    for n in args.users:
        for size in args.slots:
            for active in (False, True):
                row = replay(
                    turns,
                    n,
                    size,
                    generated=active and not args.retire,
                    chunk=args.chunk,
                    delay=args.delay,
                    retire=active and args.retire,
                    tail=not args.retire,
                )
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
