# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Replay complete agent turns in the pinned CPU KV allocator, without an engine."""

import argparse
import json
import os
from collections import Counter
from dataclasses import replace
from itertools import zip_longest
from pathlib import Path

from ..tt.hybrid_layout import BLOCK, GROUPS, specifications


def load_attempt(folder):
    sessions = {}
    with (folder / "replies.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            prompt, reply, usage = row["prompt_token_ids"], row["token_ids"], row["usage"]
            if not row["session_id"] or not prompt or not reply:
                raise ValueError("Need complete agent turns with session attribution")
            if len(prompt) != usage["prompt_tokens"] or len(reply) != usage["completion_tokens"]:
                raise ValueError("Token counts differ from usage")
            turns = sessions.setdefault(row["session_id"], [])
            turns.append((prompt, reply, usage["prompt_tokens_details"]["cached_tokens"]))
    return list(sessions.values())


def allocator(interval):
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec

    specs = specifications()
    keys = list(specs)
    # The plugin divides the head count by the TP degree on each rank.
    groups = [KVCacheGroupSpec(keys[i::GROUPS], replace(specs[keys[i]], num_kv_heads=2)) for i in (5, 0, 1, 2, 3, 4)]
    config = KVCacheConfig(9232, [], groups, prefix_cache_retention_interval=interval)
    return KVCacheManager(
        config,
        max_model_len=1048576,
        scheduler_block_size=BLOCK,
        hash_block_size=BLOCK,
        max_in_flight_tokens=2048,
    )


def replay(sessions, interval, terminal):
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request

    if not 1 <= len(sessions) <= 16:
        raise ValueError("Simulate between one and sixteen independent conversations")
    init_none_hash(sha256)
    hasher = get_request_block_hasher(BLOCK, sha256)
    manager = allocator(interval)
    chunk = 2048 // len(sessions) // BLOCK * BLOCK
    totals = Counter()
    peak = 0.0
    # Use a separate salt per lane. Interleave equal-sized prompt chunks,
    # then one token at a time. Advance to the next turn only once every
    # lane completes, to keep pressure on simultaneous working sets.
    for batch in zip_longest(*sessions):
        active = []
        for lane, turn in enumerate(batch):
            if turn is None:
                continue
            ids, reply, actual = turn
            request = Request(
                str(totals["requests"]),
                ids,
                SamplingParams(max_tokens=len(reply)),
                None,
                block_hasher=hasher,
                cache_salt=str(lane),
            )
            cached, hit, request.shared_prefix_boundary = manager.get_computed_blocks(request)
            totals.update(requests=1, hits=hit, fresh=len(ids) - hit, delta=hit - actual, lost=max(0, actual - hit))
            if hit:
                pages = cached.get_block_ids()
                if len(pages) != GROUPS or any(
                    len(table) != hit // BLOCK or not all(x > 0 for x in table[-8:]) for table in pages
                ):
                    raise ValueError("Missing sliding-window history at cache hit")
            active.append((request, cached, hit, reply if terminal else reply[:-1], len(ids)))
        while active:
            remaining = []
            for item in active:
                request, cached, hit, reply, n = item
                lo = request.num_computed_tokens
                if lo == 0:
                    count = min(chunk, n - hit)
                    blocks = manager.allocate_slots(
                        request, count, num_new_computed_tokens=hit, new_computed_blocks=cached
                    )
                    request.num_computed_tokens = hit + count
                elif lo < n:
                    count = min(chunk, n - lo)
                    blocks = manager.allocate_slots(request, count)
                    request.num_computed_tokens += count
                elif lo < n + len(reply):
                    request.append_output_token_ids(reply[lo - n])
                    blocks = manager.allocate_slots(request, 1)
                    request.num_computed_tokens += 1
                else:
                    manager.free(request)
                    continue
                if blocks is None:
                    raise RuntimeError("Insufficient KV pages")
                remaining.append(item)
                peak = max(peak, manager.usage)
            active = remaining
    return dict(totals, lanes=len(sessions), interval=interval, terminal=terminal, peak=peak)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path, nargs="?", help="Agent attempt. Omit for endpoint allocation checks.")
    parser.add_argument("--copies", type=int, default=1)
    args = parser.parse_args()
    os.environ.update(
        VLLM_PLUGINS="none", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", VLLM_NO_USAGE_STATS="1"
    )
    if args.attempt:
        sessions = load_attempt(args.attempt) * args.copies
        for interval in (0, BLOCK):
            for terminal in (False, True):
                print(json.dumps(replay(sessions, interval, terminal)), flush=True)
    else:
        for users in (1, 4, 16):
            n = 1048576 // users - 128
            turns = [([1] * n, [17] * 128, 0)]
            for interval in (0, BLOCK):
                print(json.dumps(replay([turns] * users, interval, True)), flush=True)


if __name__ == "__main__":
    main()
