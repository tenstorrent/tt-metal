# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Streaming completions by token ids, with the arrival time of every token (used by bench.py and probe.py)."""
from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field

import aiohttp

MODEL = "meta-models/Muse-Glimmer-1.5-30B"
RECIPE = dict(temperature=1.0, top_p=0.95, top_k=64)  # the server's default: must be sampled on the device
GREEDY = dict(temperature=0.0)


@dataclass
class Reply:
    sent: float
    ids: list[int] = field(default_factory=list)
    at: list[float] = field(default_factory=list)  # arrival of each token
    finish: str | None = None
    cached: int = 0

    @property
    def ttft(self):
        return self.at[0] - self.sent

    @property
    def rate(self):
        """Tokens/s after the first token."""
        return (len(self.at) - 1) / (self.at[-1] - self.at[0]) if len(self.at) > 1 else float("nan")


def prompt(n: int, rng: random.Random) -> list[int]:
    """n ordinary token ids that no earlier prompt starts with: nothing of it is cached."""
    return [rng.randrange(1000, 100000) for _ in range(n)]


def session() -> aiohttp.ClientSession:
    return aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=None, sock_read=1800), connector=aiohttp.TCPConnector(limit=0),
        read_bufsize=2**25,  # the first chunk repeats the prompt's ids on one line
    )


async def complete(http, base, ids, max_tokens, reply=None, **params) -> Reply:
    body = dict(model=MODEL, prompt=ids, max_tokens=max_tokens, stream=True, return_token_ids=True,
                stream_options={"include_usage": True}, ignore_eos=True) | params  # fmt: skip
    r = reply or Reply(0.0)
    r.sent = time.perf_counter()
    async with http.post(f"{base}/v1/completions", json=body) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:500]}")
        async for line in resp.content:
            if not line.startswith(b"data:") or b"[DONE]" in line:
                continue
            now, event = time.perf_counter(), json.loads(line[5:])
            if "error" in event:
                raise RuntimeError(str(event["error"]))
            for c in event["choices"]:
                new = c.get("token_ids") or []
                r.ids += new
                r.at += [now] * len(new)
                r.finish = c.get("finish_reason") or r.finish
            if event.get("usage"):
                r.cached = ((event["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
    return r


async def get(http, base, path):
    async with http.get(base + path) as r:
        return r.status, await r.text()


async def metrics(http, base) -> dict[str, float]:
    """Prometheus counters and gauges, summed over labels."""
    out = {}
    for line in (await get(http, base, "/metrics"))[1].splitlines():
        if line and line[0] != "#":
            name, value = line.split("{")[0].split(" ")[0], line.rsplit(" ", 1)[1]
            out[name] = out.get(name, 0.0) + float(value)
    return out
