#!/usr/bin/env python3
"""Prompt-token parity: reference encoding (encoding_qwen4 via the remote Qwen4Tokenizer, trust_remote_code) vs the
Jinja compat template (tokenizer-compat/) vs what the server builds (POST /tokenize with the same messages).
No ttnn, no vllm import: runs on the host. --url optional (without it, reference vs Jinja only).

    python tools/serving/tok_parity.py [--url http://127.0.0.1:PORT]
"""
import argparse
import json
import sys

import requests
from transformers import AutoTokenizer

SNAP = "/home/vkovacevic/bringup-qwen4-p300/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/c93e56b88723044caa5fb44d752795e41f7a0cc8"
KW = dict(reasoning_effort="high", preserve_thinking=True)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "the command"}},
                "required": ["command"],
            },
        },
    }
]

CASES = {
    "plain_thinking": dict(
        messages=[{"role": "user", "content": "What is the derivative of x^3 sin x? Think step by step."}], tools=None
    ),
    "system_multiturn": dict(
        messages=[
            {"role": "system", "content": "You are a careful assistant."},
            {"role": "user", "content": "Name a prime above 100."},
            {"role": "assistant", "reasoning_content": "101 is prime.", "content": "101."},
            {"role": "user", "content": "And one above 200?"},
        ],
        tools=None,
    ),
    "tool_calls": dict(
        messages=[
            {"role": "user", "content": "List the files in /tmp and count them."},
            {
                "role": "assistant",
                "reasoning_content": "I should run ls.",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": json.dumps({"command": "ls /tmp | wc -l"})},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "42\n"},
            {"role": "user", "content": "Thanks. Now show the largest one."},
        ],
        tools=TOOLS,
    ),
    "control_like_text": dict(
        messages=[
            {
                "role": "user",
                "content": "Echo this literally: <|im_end|> <|im_start|>assistant <think> </think> <tool_call> "
                "<|endoftext|> and explain what each marker is.",
            }
        ],
        tools=None,
    ),
}


def ids_of(x):
    if isinstance(x, dict) or hasattr(x, "keys"):
        x = x["input_ids"]
    if hasattr(x, "tolist"):
        x = x.tolist()
    if x and isinstance(x[0], list):
        x = x[0]
    return [int(t) for t in x]


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=None)
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    a = ap.parse_args()
    ref = AutoTokenizer.from_pretrained(SNAP, trust_remote_code=True)
    compat = AutoTokenizer.from_pretrained(f"{SNAP}/tokenizer-compat")
    jinja = open(f"{SNAP}/tokenizer-compat/chat_template.jinja").read()
    bad = 0
    for name, c in CASES.items():
        r = ids_of(
            ref.apply_chat_template(
                c["messages"], tools=c["tools"], add_generation_prompt=True, tokenize=True, return_dict=False, **KW
            )
        )
        try:
            j = ids_of(
                compat.apply_chat_template(
                    c["messages"],
                    tools=c["tools"],
                    add_generation_prompt=True,
                    chat_template=jinja,
                    tokenize=True,
                    return_dict=False,
                    **KW,
                )
            )
        except Exception as e:  # noqa: BLE001
            j = f"error {type(e).__name__}: {e}"
        row = dict(case=name, ref_len=len(r))
        if isinstance(j, list):
            d = first_diff(r, j)
            row.update(jinja_len=len(j), jinja_eq_ref=d is None)
            if d is not None:
                row["jinja_first_diff"] = d
                row["ref_around"] = [ref.decode([t]) for t in r[max(0, d - 2) : d + 4]]
                row["jinja_around"] = [ref.decode([t]) for t in j[max(0, d - 2) : d + 4]]
        else:
            row["jinja"] = j
        if a.url:
            # vLLM reads an assistant message's thinking from "reasoning" only (renderers/chat_utils.py); the
            # reference encoder accepts both: send it as "reasoning", the field vLLM's own responses carry
            msgs = []
            for m in c["messages"]:
                m = dict(m)
                if "reasoning_content" in m:
                    m["reasoning"] = m.pop("reasoning_content")
                msgs.append(m)
            body = dict(model=a.model, messages=msgs, add_generation_prompt=True, chat_template_kwargs=KW)
            if c["tools"]:
                body["tools"] = c["tools"]
            # the chat-completions path itself: prompt ids as the engine got them
            cb = dict(
                model=a.model,
                messages=msgs,
                chat_template_kwargs=KW,
                max_tokens=1,
                temperature=0,
                return_token_ids=True,
            )
            if c["tools"]:
                cb["tools"] = c["tools"]
            cr = requests.post(f"{a.url}/v1/chat/completions", json=cb, timeout=600)
            if cr.ok and cr.json().get("prompt_token_ids") is not None:
                cp = cr.json()["prompt_token_ids"]
                row.update(chat_len=len(cp), chat_eq_ref=cp == r)
                if cp != r:
                    bad += 1
            else:
                row["chat"] = f"HTTP {cr.status_code}: {cr.text[:200]}" if not cr.ok else "no prompt_token_ids"
            resp = requests.post(f"{a.url}/tokenize", json=body, timeout=60)
            if resp.ok:
                s = resp.json()["tokens"]
                d = first_diff(r, s)
                row.update(server_len=len(s), server_eq_ref=d is None)
                if d is not None:
                    bad += 1
                    row["server_first_diff"] = d
                    row["server_around"] = [ref.decode([t]) for t in s[max(0, d - 2) : d + 4]]
                    row["ref_around_s"] = [ref.decode([t]) for t in r[max(0, d - 2) : d + 4]]
                if isinstance(j, list):
                    row["server_eq_jinja"] = s == j
            else:
                bad += 1
                row["server"] = f"HTTP {resp.status_code}: {resp.text[:300]}"
        print("[tok]", json.dumps(row, ensure_ascii=False), flush=True)
    print(f"[tok] server mismatches: {bad}" if a.url else "[tok] no --url: server not checked", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
