#!/usr/bin/env python3
"""Reply-log proxy: forwards /v1/* to the real server unchanged (streaming passes through chunk by chunk) and appends
every request body and the full response (SSE text for streams, with timings) to a jsonl file. Point agents at the
proxy when the server has no response log of its own (mini-SWE-agent drops capped replies).

  --host 127.0.0.1,172.17.0.1 also listens on the docker bridge so task containers (Harbor agents) can reach it.
  logproxy.py --upstream http://127.0.0.1:8000 --port 8001 --log /home/ttuser/bringup-nemochonk-claude/evaldata/runs/X/replies_proxy.jsonl
"""
import argparse, json, time
import aiohttp
from aiohttp import web


async def handle(request):
    body = await request.read()
    t0 = time.time()
    url = ARGS.upstream.rstrip("/") + request.path_qs
    headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length")}
    async with SESSION.request(request.method, url, data=body, headers=headers) as up:
        resp = web.StreamResponse(status=up.status, headers={k: v for k, v in up.headers.items()
                                                             if k.lower() in ("content-type", "cache-control")})
        await resp.prepare(request)
        chunks, ttfb = [], None
        async for c in up.content.iter_any():
            if ttfb is None:
                ttfb = time.time() - t0
            chunks.append(c); await resp.write(c)
        await resp.write_eof()
    try:
        req = json.loads(body) if body else None
    except Exception:
        req = body.decode(errors="replace")
    rec = dict(t_start=t0, ttfb_s=ttfb, elapsed_s=time.time() - t0, path=request.path, status=up.status,
               request=req, response=b"".join(chunks).decode(errors="replace"))
    with open(ARGS.log, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return resp


async def on_start(app):
    global SESSION
    SESSION = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None), auto_decompress=False)

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--upstream", required=True); p.add_argument("--port", type=int, default=8001)
    p.add_argument("--log", required=True); p.add_argument("--host", default="127.0.0.1", help="comma-separated addresses")
    ARGS = p.parse_args()
    app = web.Application(client_max_size=1 << 30); app.on_startup.append(on_start)
    app.router.add_route("*", "/{tail:.*}", handle)
    web.run_app(app, host=ARGS.host.split(","), port=ARGS.port, print=None)
