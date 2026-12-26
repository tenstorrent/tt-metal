# SPDX-License-Identifier: Apache-2.0
"""Recording proxy between every harness and the model server.

It is the reply log (every request and reply, also the capped ones an agent drops) and it pins the sampling:
temperature, top_p and the output cap are set on every request, and anything that would turn thinking off is
removed (and recorded). Records are appended to <log> as concatenated gzip members of one JSON line each.

The token ids as served are logged too: the proxy asks vLLM for them (return_token_ids) and takes them out of what
goes back to the client, which sees what it would see without the proxy. In a record:
  reply["token_ids"]  ids generated (choice 0)
  "prompt_ids"        {"base": uid or null, "shared": n, "new": [...]}: the prompt is the first n ids of record
                      <base>'s prompt followed by its token_ids, then "new"; prompt_ids(log) puts them together.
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
    body["return_token_ids"] = True  # for the log only: no effect on sampling; stripped from the reply
    if body.get("reasoning_effort") not in (None, "high"):
        changes["reasoning_effort"] = {"sent": body.pop("reasoning_effort"), "used": None, "violation": True}
    kwargs = body.get("chat_template_kwargs")
    if kwargs and (kwargs.get("reasoning_effort") not in (None, "high") or kwargs.get("enable_thinking") is False):
        changes["chat_template_kwargs"] = {"sent": body.pop("chat_template_kwargs"), "used": None, "violation": True}
    return changes


def common_prefix(a, b):
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


class PromptStore:
    """Writes each prompt as what is new against the longest prefix among recently logged sequences."""

    KEEP = 64  # sequences (prompt + reply) held in memory: more than the sessions alive at once

    def __init__(self):
        self.seqs = {}  # uid -> ids, oldest first

    def add(self, uid, prompt, generated):
        base, shared = None, 0
        for other, ids in self.seqs.items():
            n = common_prefix(ids, prompt)
            if n > shared:
                base, shared = other, n
        if base and shared > 0.9 * len(self.seqs[base]):  # the same session's next turn: its predecessor is done
            del self.seqs[base]
        self.seqs[uid] = prompt + generated
        while len(self.seqs) > self.KEEP:
            del self.seqs[next(iter(self.seqs))]
        return {"base": base, "shared": shared, "new": prompt[shared:]}


def prompt_ids(path):
    """{record uid: the whole prompt's token ids} of a reply log."""
    seqs, out = {}, {}
    for r in read_log(path):
        p = r.get("prompt_ids")
        if p:
            head = seqs[p["base"]][: p["shared"]] if p["base"] else []
            out[r["uid"]] = head + p["new"]
            seqs[r["uid"]] = out[r["uid"]] + ((r.get("reply") or {}).get("token_ids") or [])
    return out


def take_ids(data, strip):
    """(prompt ids, generated ids of choice 0) of a response or chunk; with strip, null them as vLLM sends them unasked."""
    prompt, generated = data.get("prompt_token_ids"), []
    if strip and prompt is not None:
        data["prompt_token_ids"] = None
    for ch in data.get("choices") or []:
        if ch.get("index", 0) == 0:
            prompt = prompt or ch.get("prompt_token_ids")  # /v1/completions has them per choice
            generated += ch.get("token_ids") or []
        for key in ("token_ids", "prompt_token_ids"):
            if strip and ch.get(key) is not None:
                ch[key] = None
    return prompt, generated


def only_for_ids(chunk):
    """A chunk vLLM sends solely because ids were asked for: nothing in it for a client that did not."""
    choices = chunk.get("choices") or []
    return bool(choices) and all(
        "delta" in ch  # chat only: /v1/completions sends the same chunks either way
        and all(v is None or v == [] for v in ch["delta"].values())  # {"content": ""} is one vLLM sends anyway
        and ch.get("finish_reason") is None
        and ch.get("logprobs") is None
        for ch in choices
    )


def dumps(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def assemble(chunks):
    """Rebuild a chat completion from its SSE chunks."""
    out = {"id": None, "content": "", "reasoning": "", "tool_calls": [], "finish_reason": None, "usage": None, "token_ids": []}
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
            out["token_ids"] += ch.get("token_ids") or []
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
        "token_ids": ch.get("token_ids") or [],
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

    store = PromptStore()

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
        strip = not body.get("return_token_ids")
        changes = pin(body, cfg)
        rec = {
            "uid": uuid.uuid4().hex,
            "t": time.time(),
            "item": request.headers.get("x-eval-item"),
            "first_user": first_user(body.get("messages")),
            "request": copy.deepcopy(body),
            "pinned": changes,
        }
        if strip:
            del rec["request"]["return_token_ids"]
        t0 = time.monotonic()

        def finish(status, reply=None, error=None, prompt=None):
            if prompt:
                rec["prompt_ids"] = store.add(rec["uid"], prompt, (reply or {}).get("token_ids") or [])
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
                reply = from_message(data)
                prompt, _ = take_ids(data, strip)
                finish(200, reply, prompt=prompt)
                if strip:
                    raw = dumps(data).encode()
            else:
                finish(r.status_code, error=raw.decode(errors="replace")[:4000])
            return Response(raw, r.status_code, media_type=r.headers.get("content-type"))

        async def relay():
            chunks, error, done, prompt, skip_blank = [], None, False, None, False
            try:
                async for line in r.aiter_lines():
                    if skip_blank and not line:
                        skip_blank = False
                        continue
                    skip_blank = False
                    if line.startswith("data: ") and line != "data: [DONE]":
                        if "ttft" not in rec:
                            rec["ttft"] = round(time.monotonic() - t0, 3)
                        try:
                            chunk = json.loads(line[6:])
                        except ValueError:
                            chunk = None
                        if chunk is not None:
                            if chunk.get("error"):
                                error = json.dumps(chunk["error"])
                            chunks.append(copy.deepcopy({k: v for k, v in chunk.items() if k != "prompt_token_ids"}))
                            had_ids = chunk.get("prompt_token_ids") is not None or any(
                                ch.get("token_ids") is not None for ch in chunk.get("choices") or []
                            )
                            ids, _ = take_ids(chunk, strip)
                            prompt = prompt or ids
                            if strip:
                                if only_for_ids(chunk):
                                    skip_blank = True
                                    continue
                                if had_ids:
                                    line = "data: " + dumps(chunk)
                    done = done or line == "data: [DONE]"
                    yield line + "\n"
            except httpx.HTTPError as e:
                error = repr(e)
                raise
            finally:
                await r.aclose()
                if error:
                    finish(599, assemble(chunks), error, prompt)
                elif not done:
                    finish(499, assemble(chunks), "stream ended early (client left or server stopped)", prompt)
                else:
                    finish(200, assemble(chunks), prompt=prompt)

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
