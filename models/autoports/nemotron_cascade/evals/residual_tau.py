# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Verify all exact same-speaker restorations and select CPU prompts by reply index."""

import argparse
import copy
import json
from pathlib import Path

from tau_cpu import CHECKPOINT, render
from tau_probe import History, persona
from transformers import AutoTokenizer


def select(folder, checkpoint, indices):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    eos = json.loads((checkpoint / "generation_config.json").read_text())["eos_token_id"]
    history = History()
    seen = {}
    previous = {}
    with (folder / "tau/replies.jsonl").open() as rows:
        for index, row in enumerate(map(json.loads, rows)):
            task, request = row["task"], row["request"]
            if "token_ids" in row:
                n = row["prompt_prefix_length"]
                prior = previous.get(task, [])
                assert 0 <= n <= len(prior)
                previous[task] = prior[:n] + row["prompt_suffix_ids"]
                assert len(previous[task]) == row["usage"]["prompt_tokens"]
                assert len(row["token_ids"]) == row["usage"]["completion_tokens"]
            side = persona(request)
            if task == "probe" or not side:
                continue
            answer = row["message"]
            full = copy.deepcopy(request)
            for msg in full["messages"]:
                if msg["role"] == "assistant":
                    msg.pop("reasoning", None)
                    msg.pop("reasoning_content", None)
            count = history.restore(task, full)
            assert count == row["history_restored"] and full == request, index
            history.save(task, full, answer)
            if index not in indices:
                continue
            stop = not answer.get("content") and not answer.get("tool_calls")
            kind = "empty" if stop else "normal"
            if row["finish_reason"] == "length":
                kind = "cap"
            native = render(tokenizer, request)
            target = row["usage"]["prompt_tokens"]
            length = row["usage"]["completion_tokens"]
            assert len(native) == target
            seen[index] = dict(
                task=task,
                kind=kind,
                side=side,
                index=index,
                native=native,
                restored=native,
                prompt_tokens=target,
                eos=eos,
                completion_tokens=length,
            )
            if "token_ids" in row:
                assert previous[task] == native
                seen[index]["generated_ids"] = row["token_ids"]
                seen[index]["exact_ids"] = True
            elif kind == "empty" and answer.get("reasoning"):
                # For non-streaming requests only the decoded reasoning is
                # available. Retain the complete retokenization for a second
                # diagnostic immediately before the observed terminal stop.
                ids = tokenizer.encode(answer["reasoning"], add_special_tokens=False)
                assert len(ids) == length - 1
                seen[index]["generated_ids"] = ids
            print(task, side, kind, index, target, length, "restored", count)
            if len(seen) == len(indices):
                break
    assert set(indices) == set(seen)
    return [seen[i] for i in indices]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("indices", type=int, nargs="+")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    samples = select(args.folder, args.checkpoint, args.indices)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in samples))


if __name__ == "__main__":
    main()
