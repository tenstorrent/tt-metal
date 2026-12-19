# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Count repeated prompt work across serialized turns of each logged agent session."""

import argparse
import json
from array import array
from collections import Counter
from pathlib import Path

PAGE = 128


class Prefix:
    """Compressed trie of evaluated sequences, partitioned at token boundaries."""

    def __init__(self, segment=b""):
        self.segment = segment
        self.children = {}

    def add(self, ids):
        data = ids.tobytes()
        size = ids.itemsize
        parent = self
        offset = 0
        while offset < len(data):
            key = data[offset : offset + size]
            child = parent.children.get(key)
            if child is None:
                parent.children[key] = Prefix(data[offset:])
                break
            if data.startswith(child.segment, offset):
                offset += len(child.segment)
                parent = child
                continue
            # The common prefix can end inside a previously stored edge.
            lo, hi = 1, min(len(data) - offset, len(child.segment)) // size
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if data.startswith(child.segment[: mid * size], offset):
                    lo = mid
                else:
                    hi = mid - 1
            cut = lo * size
            branch = Prefix(child.segment[:cut])
            parent.children[key] = branch
            child.segment = child.segment[cut:]
            branch.children[child.segment[:size]] = child
            offset += cut
            if offset < len(data):
                branch.children[data[offset : offset + size]] = Prefix(data[offset:])
            break
        return offset // size


def measure(rows):
    histories = {}
    counts = Counter()
    for r in rows:
        counts["requests"] += 1
        usage = r.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        hit = details.get("cached_tokens")
        prompt, reply = r.get("prompt_token_ids"), r.get("token_ids")
        session = r.get("session_id") or r.get("task_id")
        if not (session and prompt and reply) or hit is None:
            counts["unobserved"] += 1
            continue
        n = len(prompt)
        if n != usage["prompt_tokens"] or len(reply) != usage["completion_tokens"] or not 0 <= hit < n or hit % PAGE:
            raise ValueError(f"Invalid usage or IDs at request {counts['requests']}")
        prior, inclusive = histories.setdefault(session, (Prefix(), Prefix()))
        sequence = array("I", prompt)
        sequence.extend(reply[:-1])
        # Every sampled reply after the first uses a decode input. Do not
        # assume an additional async submission consumed the last reply ID.
        common = min(n, prior.add(sequence))
        sequence.append(reply[-1])
        possible = min(n, inclusive.add(sequence))
        if possible < common:
            raise AssertionError("Including terminal IDs decreased overlap")
        # The plugin requires at least one fresh position to get logits.
        eligible = min(n - 1, common) // PAGE * PAGE
        repeated = max(0, common - hit)
        full = max(0, eligible - hit)
        counts.update(
            observed=1,
            prompt=n,
            cached=hit,
            new=n - hit,
            shared=common,
            repeated=repeated,
            including_terminal=max(0, possible - hit),
            full_page_repeats=full,
            full_page_requests=int(full > 0),
            partial_or_final=repeated - full,
            cached_beyond_history=max(0, hit - common),
        )
    counts["sessions"] = len(histories)
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    parser.add_argument("--live", action="store_true", help="Only count complete records written so far")
    args = parser.parse_args()
    with (args.attempt / "replies.jsonl").open() as stream:
        result = measure(json.loads(s) for s in stream if not args.live or s.endswith("\n"))
    if not args.live:
        service = json.loads((args.attempt / "summary.json").read_text())["service"]
        if service["requests"] != result["requests"]:
            raise ValueError("Wrong number of logged calls")
        if not result.get("unobserved"):
            for field, key in (("prompt", "prompt_tokens"), ("cached", "cached_prompt_tokens")):
                if result[field] != service[key]:
                    raise ValueError(f"Wrong total for {field}")
            if result["new"] != service["sampling"]["prefill_tokens"]:
                raise ValueError("Worker and request prefill volumes disagree")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
