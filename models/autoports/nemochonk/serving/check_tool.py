# SPDX-License-Identifier: Apache-2.0
"""Serve the complete tool-reply control cold and warm, with the model's normal stop condition."""

import argparse
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import torch

from ..eval.common import dump
from .check_prefix import reset
from .check_server import server
from .launch import NAME
from .profiles import CONVERSATION
from .sweep import step_counts


def generation(base, prompt, count):
    data = dict(
        model=NAME, prompt=prompt, max_tokens=count, temperature=0.0, min_p=0.0, top_p=1.0, return_token_ids=True
    )
    req = Request(base + "/v1/completions", json.dumps(data).encode(), {"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=300) as response:
            result = json.load(response)
    except HTTPError as error:
        raise RuntimeError(error.read().decode(errors="replace")) from error
    return validate(result, prompt, count)


def validate(result, prompt, count):
    (choice,) = result["choices"]
    usage = result["usage"]
    if choice["prompt_token_ids"] != prompt or usage["prompt_tokens"] != len(prompt):
        raise AssertionError("Prompt IDs or length changed")
    tokens = choice["token_ids"]
    reason = choice["finish_reason"]
    if not 0 < len(tokens) <= count or len(tokens) != usage["completion_tokens"]:
        raise AssertionError("Incomplete generated IDs")
    if reason != "stop" and not (reason == "length" and len(tokens) == count):
        raise AssertionError(f"Unexpected finish {reason}")
    return dict(tokens=tokens, finish=reason, cached=usage["prompt_tokens_details"]["cached_tokens"], id=result["id"])


def probe(base, prompt, cpu, count, path):
    reset(base)
    cold = generation(base, prompt, count)
    warm = generation(base, prompt, count)
    n = min(len(cpu), len(cold["tokens"]))
    match = next((i for i in range(n) if cpu[i] != cold["tokens"][i]), n)
    entry = dict(prompt=prompt, cold=cold, warm=warm, cpu_common_prefix=match)
    dump(path, entry)
    if cold["cached"] or warm["cached"] != (len(prompt) - 1) // 32 * 32:
        raise AssertionError("Unexpected cache coverage")
    if cold["tokens"] != warm["tokens"] or cold["finish"] != warm["finish"]:
        raise AssertionError("Cached reply diverged")
    print("Matched", len(cold["tokens"]), cold["finish"], "CPU common prefix", match, flush=True)
    return warm["cached"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("goldens", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--count", type=int, default=1024)
    a = p.parse_args()
    data = torch.load(a.goldens / "tokens.pt", map_location="cpu", weights_only=True)
    cpu = data["targets"].tolist()
    prompt = data["input_ids"][: len(data["input_ids"]) - len(cpu) + 1].tolist()
    assert data["input_ids"][len(prompt) :].tolist() == cpu[:-1]
    assert len(prompt) > 32 and len(cpu) <= a.count <= CONVERSATION.context - len(prompt)
    flags = CONVERSATION.server() + ["--dev-mode", "--cache", str(a.cache.resolve())]
    path = Path("steps.jsonl")
    with server(flags, ready_timeout=600, stats=path) as base:
        cached = probe(base, prompt, cpu, a.count, Path("reply.json"))
    stats = step_counts(path)
    dump(Path("reply-stats.json"), stats)
    assert stats["host_steps"] == 0 and stats["restored_prompt_tokens"] == cached


if __name__ == "__main__":
    main()
