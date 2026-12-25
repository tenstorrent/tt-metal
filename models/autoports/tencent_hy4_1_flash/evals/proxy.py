# SPDX-License-Identifier: Apache-2.0
"""Recording proxy between every harness and the model server.

It is the reply log (every request and reply, also the capped ones an agent drops) and it pins the sampling:
temperature, top_p and the output cap are set on every request, and anything that would turn thinking off is
removed (and recorded). Records are appended to <log> as concatenated gzip members of one JSON line each.
"""

import argparse
import copy
import gzip
import json
import time
import uuid

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

PIN_REMOVE = ("top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty", "max_completion_tokens")


def pin(body, cfg):
    changes = {}

    def setv(key, value):
        if body.get(key) != value:
            changes[key] = {"sent": body.get(key), "used": value}
        body[key] = value

    wanted = body.get("max_completion_tokens") or body.get("max_tokens")
    for key in PIN_REMOVE:
        if key in body:
            changes[key] = {"sent": body.pop(key), "used": None}
    setv("temperature", cfg.temperature)
    setv("top_p", cfg.top_p)
    setv("max_tokens", min(wanted, cfg.max_tokens) if wanted else cfg.max_tokens)
    if body.get("reasoning_effort") not in (None, "high"):
        changes["reasoning_effort"] = {"sent": body.pop("reasoning_effort"), "used": None, "violation": True}
    kwargs = body.get("chat_template_kwargs")
    if kwargs and (kwargs.get("reasoning_effort") not in (None, "high") or kwargs.get("enable_thinking") is False):
        changes["chat_template_kwargs"] = {"sent": body.pop("chat_template_kwargs"), "used": None, "violation": True}
    return changes


def assemble(chunks):
    """Rebuild a chat completion from its SSE chunks."""
    out = {"id": None, "content": "", "reasoning": "", "tool_calls": [], "finish_reason": None, "usage": None}
    calls = {}
    for c in chunks:
        out["id"] = c.get("id") or out["id"]
        out["usage"] = c.get("usage") or out["usage"]
        for ch in c.get("choices") or []:
            if ch.get("index", 0) != 0:
                continue
            d = ch.get("delta") or {}
            out["content"] += d.get("content") or ch.get("text") or ""
            out["reasoning"] += d.get("reasoning") or d.get("reasoning_content") or ""
            for tc in d.get("tool_calls") or []:
                call = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                f = tc.get("function") or {}
                call["name"] += f.get("name") or ""
                call["arguments"] += f.get("arguments") or ""
            out["finish_reason"] = ch.get("finish_reason") or out["finish_reason"]
    out["tool_calls"] = [calls[i] for i in sorted(calls)]
    return out


def from_message(data):
    ch = (data.get("choices") or [{}])[0]
    m = ch.get("message") or {}
    return {
        "id": data.get("id"),
        "content": m.get("content") or ch.get("text") or "",
        "reasoning": m.get("reasoning") or m.get("reasoning_content") or "",
        "tool_calls": [dict(tc.get("function") or {}) for tc in m.get("tool_calls") or []],
        "finish_reason": ch.get("finish_reason"),
        "usage": data.get("usage"),
    }


def first_user(messages):
    for m in messages or []:
        if m.get("role") == "user":
            c = m.get("content")
            return c if isinstance(c, str) else json.dumps(c)
    return ""


def make_app(cfg):
    client = httpx.AsyncClient(timeout=httpx.Timeout(cfg.timeout, connect=10))
    upstream = cfg.upstream.rstrip("/").removesuffix("/v1")

    def log(record):
        with open(cfg.log, "ab") as f:
            f.write(gzip.compress((json.dumps(record) + "\n").encode()))

    async def handle(request):
        url = upstream + request.url.path
        headers = {k: v for k, v in request.headers.items() if k.lower() in ("content-type", "authorization")}
        if request.method != "POST" or not request.url.path.endswith("completions"):
            r = await client.request(request.method, url, headers=headers, content=await request.body())
            return Response(r.content, r.status_code, media_type=r.headers.get("content-type"))
        body = await request.json()
        changes = pin(body, cfg)
        rec = {
            "uid": uuid.uuid4().hex,
            "t": time.time(),
            "item": request.headers.get("x-eval-item"),
            "first_user": first_user(body.get("messages")),
            "request": copy.deepcopy(body),
            "pinned": changes,
        }
        t0 = time.monotonic()

        def finish(status, reply=None, error=None):
            rec.update(status=status, seconds=round(time.monotonic() - t0, 3), reply=reply, error=error)
            log(rec)

        try:
            r = await client.send(client.build_request("POST", url, json=body, headers=headers), stream=True)
        except httpx.HTTPError as e:
            finish(599, error=repr(e))
            return JSONResponse({"error": {"message": f"upstream unreachable: {e!r}"}}, 502)
        if not body.get("stream") or r.status_code != 200:
            try:
                raw = await r.aread()
            except httpx.HTTPError as e:
                finish(599, error=repr(e))
                return JSONResponse({"error": {"message": repr(e)}}, 502)
            finally:
                await r.aclose()
            try:
                data = json.loads(raw)
            except ValueError:
                data = None
            if r.status_code == 200 and data:
                finish(200, from_message(data))
            else:
                finish(r.status_code, error=raw.decode(errors="replace")[:4000])
            return Response(raw, r.status_code, media_type=r.headers.get("content-type"))

        async def relay():
            chunks, error, done = [], None, False
            try:
                async for line in r.aiter_lines():
                    if line.startswith("data: ") and line != "data: [DONE]":
                        if "ttft" not in rec:
                            rec["ttft"] = round(time.monotonic() - t0, 3)
                        try:
                            chunks.append(json.loads(line[6:]))
                            if chunks[-1].get("error"):
                                error = json.dumps(chunks[-1]["error"])
                        except ValueError:
                            pass
                    done = done or line == "data: [DONE]"
                    yield line + "\n"
            except httpx.HTTPError as e:
                error = repr(e)
                raise
            finally:
                await r.aclose()
                if error:
                    finish(599, assemble(chunks), error)
                elif not done:
                    finish(499, assemble(chunks), "stream ended early (client left or server stopped)")
                else:
                    finish(200, assemble(chunks))

        return StreamingResponse(relay(), 200, media_type="text/event-stream")

    return Starlette(routes=[Route("/{path:path}", handle, methods=["GET", "POST"])])


def read_log(path):
    try:
        with gzip.open(path, "rt") as f:
            for line in f:
                yield json.loads(line)
    except (FileNotFoundError, EOFError, gzip.BadGzipFile, ValueError):
        return


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--upstream", required=True)
    p.add_argument("--host", default="172.17.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, required=True)
    p.add_argument("--timeout", type=float, default=6 * 3600)
    a = p.parse_args()
    uvicorn.run(make_app(a), host=a.host, port=a.port, log_level="warning", timeout_keep_alive=600)
