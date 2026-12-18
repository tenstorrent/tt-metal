# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pass-through HTTP proxy in front of the vLLM server that keeps every reply body (evals skill: the reply log).

    python reply_log_proxy.py --listen-port P --upstream http://127.0.0.1:Q --log replies.jsonl

Every request to /v1/* is forwarded unchanged; streamed replies are forwarded chunk by chunk as they arrive (no
buffering) and also assembled. One JSON line per request: time, path, request body, status, response id, the full
response body (non-streamed) or the concatenated SSE events (streamed), usage and finish reasons, and wall time.
"""

import argparse
import asyncio
import json
import time

import aiohttp
from aiohttp import web

HOP = {"connection", "keep-alive", "transfer-encoding", "content-length", "content-encoding", "host"}


def summarize(body):
    out = {}
    if isinstance(body, dict):
        out["id"] = body.get("id")
        out["usage"] = body.get("usage")
        out["finish_reasons"] = [c.get("finish_reason") for c in body.get("choices", []) or []]
    return out


def parse_sse(raw: str):
    events, usage, rid, finish = [], None, None, {}
    for line in raw.splitlines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            continue
        try:
            ev = json.loads(data)
        except json.JSONDecodeError:
            events.append(data)
            continue
        events.append(ev)
        rid = rid or ev.get("id")
        usage = ev.get("usage") or usage
        for c in ev.get("choices", []) or []:
            if c.get("finish_reason"):
                finish[c.get("index", 0)] = c["finish_reason"]
    return events, dict(id=rid, usage=usage, finish_reasons=[finish[k] for k in sorted(finish)])


class Proxy:
    def __init__(self, upstream, log_path):
        self.upstream = upstream.rstrip("/")
        self.log = open(log_path, "a", buffering=1)
        self.session = None
        self.lock = asyncio.Lock()

    async def write(self, rec):
        async with self.lock:
            self.log.write(json.dumps(rec, ensure_ascii=False) + "\n")

    async def handle(self, request: web.Request):
        if self.session is None:
            self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_read=None))
        t0 = time.time()
        body = await request.read()
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
        url = self.upstream + request.path_qs
        rec = dict(time=t0, method=request.method, path=request.path)
        try:
            rec["request"] = json.loads(body) if body else None
        except (json.JSONDecodeError, UnicodeDecodeError):
            rec["request"] = body.decode("utf-8", "replace")
        async with self.session.request(request.method, url, data=body, headers=headers) as up:
            ctype = up.headers.get("Content-Type", "")
            out_headers = {k: v for k, v in up.headers.items() if k.lower() not in HOP}
            rec["status"] = up.status
            if "text/event-stream" in ctype:
                resp = web.StreamResponse(status=up.status, headers=out_headers)
                await resp.prepare(request)
                chunks = []
                async for chunk in up.content.iter_any():
                    chunks.append(chunk)
                    await resp.write(chunk)
                await resp.write_eof()
                raw = b"".join(chunks).decode("utf-8", "replace")
                events, summ = parse_sse(raw)
                rec.update(stream=True, events=events, **summ)
            else:
                data = await up.read()
                resp = web.Response(status=up.status, body=data, headers=out_headers)
                try:
                    parsed = json.loads(data)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    parsed = data.decode("utf-8", "replace")
                rec.update(stream=False, response=parsed, **summarize(parsed))
        rec["wall_s"] = round(time.time() - t0, 3)
        if request.path.startswith("/v1/") and request.path not in ("/v1/models",):
            await self.write(rec)
        return resp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen-port", type=int, required=True)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    p = Proxy(a.upstream, a.log)
    app = web.Application(client_max_size=1 << 30)
    app.router.add_route("*", "/{tail:.*}", p.handle)
    web.run_app(app, host="127.0.0.1", port=a.listen_port, access_log=None, print=lambda *x: None)


if __name__ == "__main__":
    main()
