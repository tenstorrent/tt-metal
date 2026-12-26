# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Streaming client shared by the serve checks: token ids and their arrival times."""

import argparse
import json
import os
import random
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import aiohttp

MODEL = "tencent/Hy4.1-flash"
WORK = Path(__file__).resolve().parents[6] / "work"
FIRST_SPECIAL = 119000  # random prompts stay below the special tokens


@dataclass
class Reply:
    sent: float  # unix time
    ids: list = field(default_factory=list)
    times: list = field(default_factory=list)  # one arrival per token
    text: str = ""
    finish: str = None
    usage: dict = field(default_factory=dict)

    @property
    def ttft(self):
        return self.times[0] - self.sent

    @property
    def rate(self):
        """tokens/s after the first token"""
        return (len(self.times) - 1) / (self.times[-1] - self.times[0]) if len(self.times) > 1 else 0.0

    @property
    def cached(self):
        return (self.usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0


def args(description, **defaults):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--out", help="write the result as JSON here")
    return ap


def prompt(n, seed):
    rng = random.Random(seed)
    return [rng.randrange(FIRST_SPECIAL) for _ in range(n)]


def session():
    # the first event of a stream repeats the prompt's ids, one line of several MB at 1M tokens
    return aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=None), connector=aiohttp.TCPConnector(limit=0), read_bufsize=1 << 26
    )


async def complete(http, port, ids, max_tokens, **params):
    """One streamed completion of a token-id prompt."""
    body = dict(model=MODEL, prompt=ids, max_tokens=max_tokens, stream=True, return_token_ids=True, **params)
    body["stream_options"] = {"include_usage": True}
    r = Reply(time.time())
    async with http.post(f"http://127.0.0.1:{port}/v1/completions", json=body) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:500]}")
        async for line in resp.content:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            now, d = time.time(), json.loads(line[6:])
            if "error" in d:
                raise RuntimeError(f"stream error: {d['error']}")
            r.usage = d.get("usage") or r.usage
            for c in d.get("choices") or []:
                new = c.get("token_ids") or []
                r.ids += new
                r.times += [now] * len(new)
                r.text += c.get("text") or ""
                r.finish = c.get("finish_reason") or r.finish
    return r


def get(port, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=60) as f:
        return f.read().decode()


def post(port, path, body=None):
    data = json.dumps(body or {}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as f:
        text = f.read().decode()
    return json.loads(text) if text else None


def adapter_stats(port):
    """The adapter's counters (refreshed about once a second while it works)."""
    path = Path(os.environ.get("HY41_SERVE_DIR", WORK / "serve" / str(port))) / "stats.json"
    return json.loads(path.read_text()) if path.exists() else {}


def report(a, result):
    text = json.dumps(result, indent=1)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text + "\n")
