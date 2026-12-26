# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Infer which prefix pages could originate in decode under oldest-duplicate lookup.

Requires a sequential exact-ID log. There are no physical page IDs in this
log, so assume no evictions and no preemptions. This diagnoses a failure
mechanism and does not prove which physical pages the server actually used.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

if __package__:
    from .relay import read_replay
else:
    from relay import read_replay


def infer(replies, *, prompt_only=False):
    pages = {}
    turns = Counter()
    for row, prompt, output in replies:
        task = row["task"]
        turns[task] += 1
        cache = row["usage"]["prompt_tokens_details"]["cached_tokens"]
        if cache % 128 or not 0 <= cache < len(prompt):
            raise ValueError(f"Invalid aligned hit {cache} for {len(prompt)}-token request")
        sequence = prompt if prompt_only else prompt + output[:-1]
        parent = None
        decoded = []
        for end in range(128, len(sequence) + 1, 128):
            # Intern token blocks by content and exact parent. A lookup
            # cannot match earlier divergent prefixes with equal last blocks.
            key = parent, tuple(sequence[end - 128 : end])
            if key not in pages:
                if end <= cache:
                    raise ValueError(f"Missing cached prefix for task {task} turn {turns[task]} at {end}")
                pages[key] = (len(pages), task, turns[task], end > len(prompt))
            parent, source, turn, generated = pages[key]
            if generated and end <= cache:
                decoded.append({"end": end, "source_task": source, "source_turn": turn})
        yield {
            "task": task,
            "turn": turns[task],
            "length": len(prompt),
            "cached_pages": cache // 128,
            "decode_origin": decoded,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replies", type=Path)
    parser.add_argument("--prompt-only", action="store_true")
    args = parser.parse_args()
    for record in infer(read_replay(args.replies), prompt_only=args.prompt_only):
        print(json.dumps(record))
