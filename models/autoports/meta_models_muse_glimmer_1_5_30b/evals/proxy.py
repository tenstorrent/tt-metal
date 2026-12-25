# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Reply log between an eval harness and the server.

Every eval request goes through here, so every reply survives (mini-swe-agent drops replies it cannot parse, and a
timed-out trial loses its last one) and is joined to its task by the X-Session-ID header and its response id.
It listens on 127.0.0.1 and on the docker bridge, so the server itself can stay on 127.0.0.1.

One JSON line per request: task, response id, start, seconds, sampling as sent, message counts, whether past
reasoning was sent back, status, the whole response. A client that goes away cancels the request upstream, so a
timed-out trial stops generating.
"""
import asyncio
import json
import sys
import time
from pathlib import Path

import aiohttp
from aiohttp import web

BRIDGE = "172.17.0.1"


class Proxy:
    def __init__(self, upstream: str, log: Path):
        self.upstream, self.log = upstream, log

    def write(self, row: dict) -> None:
        with self.log.open("a") as f:
            f.write(json.dumps(row) + "\n")

    async def chat(self, request: web.Request) -> web.Response:
        body = await request.json()
        messages = body.get("messages", [])
        past = [m for m in messages if m.get("role") == "assistant"]
        row = {
            "task": request.headers.get("X-Session-ID"),
            "start": time.time(),
            "request": {k: v for k, v in body.items() if k not in ("messages", "tools")},
            "messages": len(messages),
            "assistant_turns": len(past),
            "assistant_turns_with_reasoning": sum(
                bool(m.get("reasoning_content") or m.get("reasoning")) for m in past
            ),
        }
        if body.get("stream"):
            return web.json_response({"error": {"message": "the eval proxy takes no streams"}}, status=400)
        try:
            async with request.app["session"].post(f"{self.upstream}/v1/chat/completions", json=body) as r:
                raw, status = await r.read(), r.status
        except asyncio.CancelledError:
            self.write(row | {"seconds": time.time() - row["start"], "status": "client gone"})
            raise
        except aiohttp.ClientError as e:
            self.write(row | {"seconds": time.time() - row["start"], "status": f"server unreachable: {e!r}"})
            return web.json_response({"error": {"message": f"server unreachable: {e!r}"}}, status=503)
        try:
            reply = json.loads(raw)
        except ValueError:
            reply = raw.decode(errors="replace")
        row |= {"seconds": time.time() - row["start"], "status": status, "response": reply}
        row["id"] = reply.get("id") if isinstance(reply, dict) else None
        self.write(row)
        return web.Response(body=raw, status=status, content_type="application/json")

    async def other(self, request: web.Request) -> web.Response:
        async with request.app["session"].get(f"{self.upstream}{request.rel_url}") as r:
            return web.Response(body=await r.read(), status=r.status, content_type=r.content_type)


async def serve(upstream: str, log: Path, port: int, hosts=("127.0.0.1", BRIDGE)) -> web.AppRunner:
    proxy = Proxy(upstream, log)
    app = web.Application(client_max_size=1 << 30)
    app["session"] = aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=None), connector=aiohttp.TCPConnector(limit=0)
    )
    app.router.add_post("/v1/chat/completions", proxy.chat)
    app.router.add_get("/{tail:.*}", proxy.other)

    async def close(app):
        await app["session"].close()

    app.on_cleanup.append(close)
    runner = web.AppRunner(app, handler_cancellation=True)
    await runner.setup()
    for host in hosts:
        await web.TCPSite(runner, host, port).start()
    return runner


async def main() -> None:
    upstream, log, port = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
    await serve(upstream, log, port)
    print("ready", flush=True)
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
