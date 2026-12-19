# SPDX-License-Identifier: Apache-2.0
"""Continue the interrupted tool-reply stress case with complete chat framing on CPU."""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from corpus import tekken
from forced import greedy
from fp32 import Checkpoint, generate, snapshot_path


def complete():
    os.environ.update(VLLM_PLUGINS="", PYTHONDONTWRITEBYTECODE="1", VLLM_NO_USAGE_STATS="1")
    sys.modules["ttnn"] = None
    from vllm.tokenizers.mistral import MistralTokenizer

    enc = tekken(snapshot_path())
    tokenizer = MistralTokenizer.from_pretrained(str(snapshot_path()))
    tool = dict(
        name="read_files",
        description="Return the repository file headers.",
        parameters=dict(type="object", properties={}),
    )
    result = """
# models/demos/audio/qwen3_asr/tt/__init__.py
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# models/demos/audio/qwen3_asr/tt/audio_encoder.py
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0
"""
    call = dict(id="call00001", type="function", function=dict(name="read_files", arguments="{}"))
    messages = [
        dict(
            role="system",
            content="You help maintain numerical Python code. Explain your reasoning and check boundary cases.",
        ),
        dict(role="user", content="Read the repository files for context."),
        dict(role="assistant", content=None, tool_calls=[call]),
        dict(role="tool", name="read_files", tool_call_id=call["id"], content=result),
    ]
    ids = tokenizer.apply_chat_template(messages, tools=[dict(type="function", function=tool)], reasoning_effort="max")
    text = enc.decode(ids)
    print(len(ids), text, flush=True)
    assert "[TOOL_RESULTS]" in text and "[/TOOL_RESULTS]" in text
    return ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--reply", type=Path, help="Use a validated served reply as the teacher input")
    args = parser.parse_args()
    torch.set_num_interop_threads(1)
    prompt = complete()
    if args.output is None:
        return
    ckpt = Checkpoint(snapshot_path())
    if args.reply:
        entry = json.loads((args.reply / "reply.json").read_text())
        if entry["prompt"] != prompt or entry["cold"]["tokens"] != entry["warm"]["tokens"]:
            raise ValueError("Prompt mismatch or inconsistent greedy replay")
        ids = entry["cold"]["tokens"]
        if not ids:
            raise ValueError("Empty reply")
    else:
        ids = greedy(ckpt, prompt, args.count)
    full = torch.tensor(prompt + ids[:-1])
    start = len(prompt) - 1
    data = dict(input_ids=full, score_mask=torch.arange(len(full)) >= start, targets=torch.tensor(ids))
    generate(ckpt, data, args.output, start, layers=True)
    ref = torch.load(args.output / "logits.pt", mmap=True, weights_only=True)
    predicted = ref["logits"].argmax(-1)
    print(json.dumps(dict(count=len(ids), exact=int((predicted == data["targets"]).sum()))))


if __name__ == "__main__":
    main()
