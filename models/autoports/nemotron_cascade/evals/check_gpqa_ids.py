# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check exact prompts and stream boundaries from local Diamond reply logs."""

import argparse
import json
from collections import Counter
from pathlib import Path

from gpqa_protocol import validate_request
from transformers import AutoTokenizer


def inspect(path, checkpoint):
    run = json.loads((path / "run.json").read_text())
    if "gpqa_protocol" not in run:
        raise ValueError("Need a stream with original IDs")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    totals = Counter()
    with (path / "replies.jsonl").open() as stream:
        for row in map(json.loads, stream):
            if row["task"] == "probe":
                continue
            validate_request(run, row)
            assert row["status"] == 200
            messages = row["request"]["messages"]
            prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
            if hasattr(prompt, "input_ids"):
                prompt = prompt.input_ids
            assert prompt == row["prompt_suffix_ids"], row["task"]
            emitted = row["token_ids"]
            assert min(emitted) >= 0 and max(emitted) < 131072
            assert row["finish_reason"] in ("length", "stop")
            stop = row["finish_reason"] == "stop"
            if stop:
                assert emitted[-1] in (2, 11), row["task"]
                totals[f"stop_{emitted[-1]}"] += 1
                body = emitted[:-1]
            else:
                assert len(emitted) == run["max_tokens"]
                body = emitted
            assert 2 not in body and 11 not in body
            raw = tokenizer.decode(body, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            answer = row["message"]
            rendered = answer["reasoning"] + ("</think>" if 13 in body else "") + answer["content"]
            assert raw == rendered, row["task"]
            totals.update(replies=1, prompt=len(prompt), generated=len(emitted), length=int(not stop))
    assert totals["replies"] == len(run["tasks"])
    return dict(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.folder, args.checkpoint), indent=2))
