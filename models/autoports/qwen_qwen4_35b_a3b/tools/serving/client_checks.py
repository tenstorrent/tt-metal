"""Served-API feature checks (no vllm/ttnn import): reasoning split, one tool call, prefix-cache reuse.

usage: python client_checks.py --url http://127.0.0.1:PORT --model NAME
Needs the server launched with --reasoning-parser, --enable-auto-tool-choice --tool-call-parser,
--enable-prompt-tokens-details, --enable-prefix-caching.
"""

import argparse
import json

import requests


def post(url, path, body):
    r = requests.post(f"{url}{path}", json=body, timeout=900)
    if r.status_code != 200:
        return {"http": r.status_code, "body": r.text[:500]}
    return r.json()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    a = ap.parse_args()

    # reasoning split
    j = post(
        a.url,
        "/v1/chat/completions",
        {
            "model": a.model,
            "max_tokens": 400,
            "temperature": 0,
            "messages": [{"role": "user", "content": "What is 17*3? Answer with the number."}],
        },
    )
    m = j.get("choices", [{}])[0].get("message", {}) if "choices" in j else j
    print(
        json.dumps(
            {
                "check": "reasoning_split",
                "reasoning": (m.get("reasoning") or m.get("reasoning_content") or "")[:160],
                "content": (m.get("content") or "")[:160],
                "finish": j.get("choices", [{}])[0].get("finish_reason") if "choices" in j else None,
            }
        )
    )

    # one tool call
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        }
    ]
    j = post(
        a.url,
        "/v1/chat/completions",
        {
            "model": a.model,
            "max_tokens": 600,
            "temperature": 0,
            "tools": tools,
            "tool_choice": "auto",
            "messages": [{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}],
        },
    )
    m = j.get("choices", [{}])[0].get("message", {}) if "choices" in j else j
    print(
        json.dumps(
            {
                "check": "tool_call",
                "tool_calls": m.get("tool_calls"),
                "content": (m.get("content") or "")[:160],
                "finish": j.get("choices", [{}])[0].get("finish_reason") if "choices" in j else None,
            }
        )
    )

    # prefix-cache reuse: same long prompt twice, second must report cached tokens
    long_prompt = ("The quick brown fox jumps over the lazy dog. " * 120) + "Summarize in five words."
    out = []
    for k in range(2):
        j = post(a.url, "/v1/completions", {"model": a.model, "prompt": long_prompt, "max_tokens": 8, "temperature": 0})
        u = j.get("usage", {})
        out.append(
            {
                "prompt_tokens": u.get("prompt_tokens"),
                "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                "text": j.get("choices", [{}])[0].get("text") if "choices" in j else j,
            }
        )
    print(json.dumps({"check": "prefix_cache_reuse", "runs": out, "same_text": out[0]["text"] == out[1]["text"]}))


if __name__ == "__main__":
    main()
