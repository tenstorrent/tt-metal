# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Verify content, default thinking, and invocation of a native function tool."""

import json
from pathlib import Path

import requests

from .measure import API, SERVED


def chat(name, text, **kwargs):
    body = dict(model=SERVED, messages=[{"role": "user", "content": text}], **kwargs)
    response = requests.post(API + "/chat/completions", json=body, timeout=180)
    response.raise_for_status()
    raw = response.json()
    Path(name + ".json").write_text(json.dumps(raw, indent=2) + "\n")
    return raw["choices"][0]


def main():
    answer = chat("first", "What is 2+2? Reply with just the answer.", max_tokens=128, temperature=0)
    if not answer["message"]["reasoning"] or answer["message"]["content"].strip() != "4":
        raise AssertionError("Default reasoning or answer missing")
    tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Look up weather in a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }
    use = chat(
        "tool",
        "Please call get_weather to look up the current weather in Paris.",
        tools=[tool],
        max_tokens=256,
        seed=1904,
    )
    if use["finish_reason"] != "tool_calls":
        raise AssertionError("Expected a tool call")
    (call,) = use["message"]["tool_calls"]
    function = call["function"]
    if function["name"] != "get_weather" or json.loads(function["arguments"]) != {"city": "Paris"}:
        raise AssertionError("Wrong tool or arguments")
    print("Default thinking, final answer and tool call passed")


if __name__ == "__main__":
    main()
