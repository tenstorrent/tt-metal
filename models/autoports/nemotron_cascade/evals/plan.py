# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Estimate Pro wall times from a mini-SWE fixture and an aligned snapshot policy."""

import argparse
import copy
import json
import math
import os
from pathlib import Path

from prepare import HERE, WORK
from trials import jobs


def prompts(log, suite):
    os.environ.update(HF_HOME=str(WORK / "isolated-hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_OFFLINE="1")
    from transformers import AutoTokenizer

    snapshot = next((HERE.parents[4] / "hf/hub").glob("models--nvidia--Nemotron-Labs-Cascade-3-30B-A3B/snapshots/382*"))
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, token=False)
    with log.open(encoding="utf-8") as stream:
        turns = [row["request"] for row in map(json.loads, stream) if row["task"] == "0"]
    before, after = turns
    # Same conversion performed by vllm.renderers.chat_utils for function calls.
    for msg in after["messages"]:
        for tool in msg.get("tool_calls", []):
            function = tool["function"]
            if isinstance(function["arguments"], str):
                function["arguments"] = json.loads(function["arguments"])
    template = jobs("swe2")[0]["prompt"]

    def ids(turn, task):
        messages = copy.deepcopy(turn["messages"])
        assert template in messages[1]["content"]
        messages[1]["content"] = messages[1]["content"].replace(template, task["prompt"])
        return tokenizer.apply_chat_template(
            messages, tools=turn["tools"], add_generation_prompt=True, tokenize=True, return_dict=False
        )

    lengths = []
    for task in jobs(suite):
        a, b = ids(before, task), ids(after, task)
        saved = (len(a) - 1) // 128 * 128
        assert a[:saved] == b[:saved]
        lengths.append(len(a))
    print(suite, "first request tokens", lengths)
    return lengths


def fresh(start, total, calls):
    # Linear proxy for a growing conversation with known cumulative prompt work.
    last = 2 * total / calls - start
    lengths = [round(start + (last - start) * i / (calls - 1)) for i in range(calls)]
    if last <= start:
        raise ValueError("Prompt too large for this proxy")
    return sum(lengths) - sum((x - 1) // 128 * 128 for x in lengths[:-1])


def main(args):
    starts = prompts(args.fixture, args.suite)
    workers = min(args.users, len(starts))
    for label, total, calls, output in (("median", 1000000, 45, 13000), ("p90", 4000000, 100, 33000)):
        inputs = sum(fresh(start, total, calls) for start in starts)
        raw = total * len(starts)
        prefill = inputs / args.prefill_tps
        decode = (
            math.ceil(len(starts) / workers) * output * (1 / args.solo_tps if workers == 1 else args.bucket_ms / 1000)
        )
        print(label, "aligned input", inputs, "hit %", round(100 - inputs * 100 / raw, 3))
        print("prefill s", round(prefill), "decode s", round(decode))
        print(
            "with reuse hours",
            round((prefill + decode) / 3600, 3),
            "cold hours",
            round((raw / args.prefill_tps + decode) / 3600, 3),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path, help="replies.jsonl from validate.py --docker")
    parser.add_argument("--suite", choices=("swe2", "swe30"), default="swe30")
    parser.add_argument("--users", type=int, choices=range(1, 17), default=6)
    parser.add_argument("--prefill-tps", type=float, default=4225 / 9.19634)
    parser.add_argument("--solo-tps", type=float, default=84.81)
    parser.add_argument("--bucket-ms", type=float, default=58.328 + 2.431)
    main(parser.parse_args())
