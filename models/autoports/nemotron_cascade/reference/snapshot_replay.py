# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Estimate snapshot retention on a concurrent SWE log in request arrival order.

A model of snapshot pressure alone. The upper bound assumes no attention
evictions, no preemptions and immediate publication at prefill admission.
"""

import argparse
import json
from array import array
from collections import Counter, OrderedDict
from pathlib import Path

from ..serving.replay import messages


class History:
    def __init__(self, slots, keep_leaves):
        self.slots = slots
        self.keep_leaves = keep_leaves
        self.saved = OrderedDict()
        self.extended = set()

    def admit(self, key, number):
        match = max((prev for prev in self.saved if key.startswith(prev)), key=len, default=b"")
        prior = self.saved.get(match)
        if match:
            self.saved.move_to_end(match)
            if self.keep_leaves and key != match:
                self.extended.add(match)
        if key and key not in self.saved:
            if self.slots and len(self.saved) == self.slots:
                old = next((k for k in self.saved if k in self.extended), next(iter(self.saved)))
                del self.saved[old]
                self.extended.discard(old)
            self.saved[key] = number
        return len(match) // 4, prior


def arrivals(path):
    # Sort offsets rather than holding the entire reply log in memory.
    offsets = []
    with path.open("rb") as f:
        end = path.stat().st_size
        while f.tell() < end:
            pos = f.tell()
            line = f.readline(end - pos)
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            if row["task"] != "probe" and row["status"] == 200:
                offsets.append((row["timestamp"], pos))
        for _, pos in sorted(offsets):
            f.seek(pos)
            yield json.loads(f.readline())


def analyse(path, slots, checkpoint):
    from transformers import AutoTokenizer

    from ..serving.prompt_tokenizer import with_template_cache

    tok = with_template_cache(AutoTokenizer.from_pretrained(checkpoint, local_files_only=True))
    lru, leaves, bound = History(slots, False), History(slots, True), History(None, False)
    summary = Counter()
    for i, row in enumerate(arrivals(path)):
        usage = row["usage"]
        req = row["request"]
        tokens = tok.apply_chat_template(
            conversation=messages(req["messages"]),
            tools=req["tools"],
            tokenize=True,
            return_dict=False,
            chat_template=tok.chat_template,
            add_generation_prompt=True,
            enable_thinking=True,
            truncate_history_thinking=False,
        )
        assert len(tokens) == usage["prompt_tokens"], (i, len(tokens), usage["prompt_tokens"])
        n = (len(tokens) - 1) // 128 * 128
        key = array("i", tokens[:n]).tobytes()
        assert len(key) == 4 * n
        actual = usage["prompt_tokens_details"]["cached_tokens"]
        first, _ = lru.admit(key, i)
        kept, _ = leaves.admit(key, i)
        best, previous = bound.admit(key, i)
        if (first, kept, best) != (actual, actual, actual):
            print(
                json.dumps(
                    dict(
                        task=row["task"], i=i, previous=previous, actual=actual, lru=first, keep_leaves=kept, upper=best
                    )
                ),
                flush=True,
            )
        summary.update(
            requests=1,
            prompt=len(tokens),
            actual=actual,
            lru=first,
            keep_leaves=kept,
            upper=best,
            lru_mismatches=int(first != actual),
        )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--slots", type=int, default=128)
    args = parser.parse_args()
    checkpoint = (
        Path(__file__).resolve().parents[5]
        / "hf/hub/models--nvidia--Nemotron-Labs-Cascade-3-30B-A3B/snapshots/382ac0c782af4bf77e1648df08cbfd219b99dcf1"
    )
    analyse(args.log, args.slots, checkpoint)
