# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Reply log between an eval harness and the server.

Every eval request goes through here, so every reply survives (mini-swe-agent drops replies it cannot parse, and a
timed-out trial loses its last one) and is joined to its task by the X-Session-ID header and its response id.
It listens on 127.0.0.1 and on the docker bridge, so the server itself can stay on 127.0.0.1.

replies.jsonl gets one line per request: task, response id, start, seconds, every sampling field as sent, how many
past assistant turns came back with their reasoning, status, the whole response. A client that goes away cancels
its request upstream, so a timed-out trial stops generating. While the server is down, requests wait for it (up to
WAIT_S); the wait is logged and scan.py reports it.
"""
import asyncio
import json
import sys
import time
from pathlib import Path

import aiohttp
from aiohttp import web

BRIDGE = "172.17.0.1"
WAIT_S = 1800


def has_reasoning(message: dict) -> bool:
    return bool(message.get("reasoning_content") or message.get("reasoning"))


class Proxy:
    def __init__(self, upstream: str, model: str, log: Path):
        self.upstream, self.model, self.log = upstream, model, log
        if log.exists():  # a crash can leave half a line, which was never a reply anyone read
            data = log.read_bytes()
            whole = data.rfind(b"\n") + 1
            if whole < len(data):
                print(f"{log}: dropping an unfinished last line of {len(data) - whole} bytes", file=sys.stderr)
                with log.open("r+b") as f:
                    f.truncate(whole)

    def write(self, row: dict) -> None:
        row["seconds"] = round(time.time() - row["start"], 3)
        with self.log.open("a") as f:
            f.write(json.dumps(row) + "\n")

    async def chat(self, request: web.Request) -> web.Response:
        body = await request.json()
        body["model"] = self.model  # harnesses need names litellm accepts; the server has its own
        past = [m for m in body["messages"] if m.get("role") == "assistant"]
        row = {
            "task": request.headers.get("X-Session-ID"),
            "start": time.time(),
            "request": {k: v for k, v in body.items() if k not in ("messages", "tools")},
            "messages": len(body["messages"]),
            "assistant_turns": len(past),
            "assistant_turns_with_reasoning": sum(map(has_reasoning, past)),
            "server_down_s": 0.0,
        }
        if body.get("stream"):
            return web.json_response({"error": {"message": "the eval proxy takes no streams"}}, status=400)
        while True:
            sent = time.time()
            try:
                async with request.app["session"].post(f"{self.upstream}/v1/chat/completions", json=body) as r:
                    raw, status = await r.read(), r.status
                break
            except asyncio.CancelledError:
                self.write(row | {"status": "client gone"})
                raise
            except aiohttp.ClientError as e:
                row["server_down_s"] += time.time() - sent + 5
                if row["server_down_s"] > WAIT_S:
                    self.write(row | {"status": f"server unreachable: {e!r}"})
                    return web.json_response({"error": {"message": f"server unreachable: {e!r}"}}, status=503)
                try:
                    await asyncio.sleep(5)
                except asyncio.CancelledError:
                    self.write(row | {"status": "client gone"})
                    raise
        try:
            reply = json.loads(raw)
        except ValueError:
            reply = raw.decode(errors="replace")
        self.write(row | {"status": status, "id": reply.get("id") if isinstance(reply, dict) else None, "response": reply})
        return web.Response(body=raw, status=status, content_type="application/json")

    async def other(self, request: web.Request) -> web.Response:
        async with request.app["session"].get(f"{self.upstream}{request.rel_url}") as r:
            return web.Response(body=await r.read(), status=r.status, content_type=r.content_type)


async def main(upstream: str, model: str, log: str, port: str) -> None:
    proxy = Proxy(upstream, model, Path(log))
    app = web.Application(client_max_size=1 << 30)
    app.router.add_post("/v1/chat/completions", proxy.chat)
    app.router.add_get("/{tail:.*}", proxy.other)

    async def session(app):
        app["session"] = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None), connector=aiohttp.TCPConnector(limit=0)
        )
        yield
        await app["session"].close()

    app.cleanup_ctx.append(session)
    runner = web.AppRunner(app, handler_cancellation=True)
    await runner.setup()
    for host in ("127.0.0.1", BRIDGE):
        await web.TCPSite(runner, host, int(port)).start()
    print("ready", flush=True)
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
