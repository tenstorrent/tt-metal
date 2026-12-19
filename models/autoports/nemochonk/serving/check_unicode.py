# SPDX-License-Identifier: Apache-2.0
"""Compare buffered and streaming Mistral tool-mode output to the sampled bytes."""

import argparse
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from ..eval.common import dump
from ..reference.corpus import tekken
from .check_server import server
from .launch import DEFAULT_PATH, NAME
from .profiles import STANDARD
from .sweep import step_counts

EXAMPLE = "x∈I∩J ⋊ C y⁶"


def query(base, stream):
    tool = dict(name="lookup", description="Look up a city.", parameters=dict(type="object", properties={}))
    body = dict(
        model=NAME,
        messages=[
            dict(
                role="user",
                content=f"Copy the line below exactly, preserving every symbol. No explanation or tools.\n{EXAMPLE}",
            )
        ],
        tools=[dict(type="function", function=tool)],
        tool_choice="auto",
        temperature=0.0,
        top_p=1.0,
        min_p=0.0,
        reasoning_effort="low",
        max_tokens=512,
        return_token_ids=True,
        stream=stream,
    )
    req = Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=180) as response:
            if not stream:
                result = json.load(response)
                dump(Path("buffered.json"), result)
                return [result["choices"][0]]
            data = [s[5:].strip() for s in response if s.startswith(b"data:")]
    except HTTPError as exc:
        raise RuntimeError(exc.read().decode(errors="replace")) from exc
    assert data[-1] == b"[DONE]"
    chunks = [json.loads(x) for x in data[:-1]]
    dump(Path("stream.json"), chunks)
    return [choice for chunk in chunks for choice in chunk["choices"]]


def check(choices, enc):
    ids = []
    answer, reasoning = "", ""
    for choice in choices:
        msg = choice.get("delta") or choice.get("message") or {}
        assert not msg.get("tool_calls")
        answer += msg.get("content") or ""
        reasoning += msg.get("reasoning") or msg.get("reasoning_content") or ""
        ids.extend(choice.get("token_ids") or [])
        assert "\ufffd" not in answer + reasoning
    assert [c["finish_reason"] for c in choices if c.get("finish_reason")] == ["stop"]
    raw = enc.decode(ids, errors="strict")
    assert EXAMPLE in answer and answer in raw and reasoning in raw
    assert any("\ufffd" in enc.decode([i]) for i in ids), "No split code point exercised"
    return ids, answer, reasoning


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    args = p.parse_args()
    flags = STANDARD.server() + ["--cache", str(args.cache.resolve())]
    path = Path("steps.jsonl")
    enc = tekken(DEFAULT_PATH)
    with server(flags, ready_timeout=600, stats=path) as base:
        buffered = query(base, False)
        stream = query(base, True)
    a, b = check(buffered, enc), check(stream, enc)
    assert len(stream) > 1 and a == b
    stats = step_counts(path)
    dump(Path("unicode-stats.json"), stats)
    assert stats["host_steps"] == 0
    print("Matched", len(a[0]), "IDs in", len(stream), "streaming chunks", repr(a[1]), flush=True)


if __name__ == "__main__":
    main()
