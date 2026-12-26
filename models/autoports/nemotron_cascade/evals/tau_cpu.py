# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Reconstruct the five CPU teacher diagnostics selected from the original d6654 τ³ run."""

import argparse
import copy
import json
from pathlib import Path

from tau_probe import History, persona
from transformers import AutoTokenizer

CHECKPOINT = (
    Path(__file__).resolve().parents[5]
    / "hf/hub/models--nvidia--Nemotron-Labs-Cascade-3-30B-A3B/snapshots/382ac0c782af4bf77e1648df08cbfd219b99dcf1"
)


def render(tokenizer, request):
    history = copy.deepcopy(request["messages"])
    for message in history:
        if message["role"] != "assistant":
            continue
        if message.get("reasoning"):
            message["reasoning_content"] = message["reasoning"]
        for call in message.get("tool_calls") or []:
            function = call["function"]
            if isinstance(function["arguments"], str):
                function["arguments"] = json.loads(function["arguments"])
    options = dict(add_generation_prompt=True, enable_thinking=True, truncate_history_thinking=False)
    if request.get("tools"):
        options["tools"] = request["tools"]
    text = tokenizer.apply_chat_template(history, tokenize=False, **options)
    assert text.endswith("<|im_start|>assistant\n<think>")
    return tokenizer.encode(text, add_special_tokens=False)


def select(folder, checkpoint):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    eos = json.loads((checkpoint / "generation_config.json").read_text())["eos_token_id"]
    history = History()
    seen = {}
    with (folder / "tau/replies.jsonl").open() as rows:
        for index, row in enumerate(map(json.loads, rows)):
            task, request = row["task"], row["request"]
            side = persona(request)
            if task == "probe" or not side:
                continue
            answer = row["message"]
            full = copy.deepcopy(request)
            count = history.restore(task, full)
            history.save(task, full, answer)
            if not count:
                continue
            length = row["usage"]["completion_tokens"]
            if task == "8" and row.get("finish_reason") == "length":
                kind = "cap"
            elif length == 1 and not answer.get("content") and not answer.get("tool_calls"):
                kind = "empty"
            elif length > 1 and answer.get("content") and row.get("finish_reason") != "length":
                kind = "normal"
            else:
                continue
            if (side, kind) in seen:
                continue
            native = render(tokenizer, request)
            restored = render(tokenizer, full)
            target = row["usage"]["prompt_tokens"]
            assert len(native) == target
            result = dict(
                task=task,
                kind=kind,
                side=side,
                index=index,
                native=native,
                restored=restored,
                prompt_tokens=target,
                eos=eos,
                completion_tokens=length,
            )
            if kind == "cap":
                assert not answer.get("content") and not answer.get("tool_calls")
                ids = tokenizer.encode(answer["reasoning"], add_special_tokens=False)
                assert len(ids) == length
                result["generated_ids"] = ids
            seen[side, kind] = result
            print(task, side, kind, index, len(native), len(restored), length)
    assert len(seen) == 5
    return list(seen.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    args.out.write_text("".join(json.dumps(row) + "\n" for row in select(args.folder, args.checkpoint)))


if __name__ == "__main__":
    main()
