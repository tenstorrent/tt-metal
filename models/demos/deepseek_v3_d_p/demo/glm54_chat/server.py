# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Serve GLM chat on an owner-only Unix socket. Forward it with SSH."""

import asyncio
import base64
import hmac
import json
import os
import socket
import time
import uuid
from collections.abc import AsyncGenerator
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send
from tokenizers import Tokenizer, decoders

MODEL = "glm-5.4-preview"
CONTEXT = 5120
MAX_OUTPUT = 256
HERE = Path(__file__).parent
STATE = Path(os.environ["GLM54_SERVER_DIR"])
SOCKET = STATE / "worker.sock"
STOP = STATE / "stop"
TOKENIZER = Tokenizer.from_file(str(Path(os.environ["GLM53_HF_MODEL"]) / "tokenizer.json"))
END = {i for i, token in TOKENIZER.get_added_tokens_decoder().items() if token.special}
BUSY = asyncio.Lock()
CREATED = int(time.time())
HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'; form-action 'none'; connect-src 'self'",
    "Referrer-Policy": "no-referrer",
}


class PrivateAccess:
    """Gate the page, its assets and every API route before reading request bodies."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        # Browsers can automatically send cached HTTP credentials. Reject cross-origin calls.
        origin = request.headers.get("origin")
        cross_origin = origin is not None and origin != "http://" + request.headers.get("host", "")
        cross_site = request.headers.get("sec-fetch-site") in ("cross-site", "same-site")
        if request.method == "POST" and (cross_origin or cross_site):
            await error(403, "Use the local chat address.")(scope, receive, send)
            return
        key = (STATE / "api-key").read_bytes().strip()
        auth = request.headers.get("authorization", "").encode()
        basic = b"Basic " + base64.b64encode(b"glm:" + key)
        if len(key) < 32 or not (hmac.compare_digest(auth, basic) or hmac.compare_digest(auth, b"Bearer " + key)):
            response = error(401, "Authentication required.")
            if scope["path"] == "/":
                response.headers["WWW-Authenticate"] = 'Basic realm="Private Galaxy"'
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


def error(status: int, message: str) -> JSONResponse:
    kind = {401: "authentication_error", 429: "rate_limit_error", 503: "server_error"}.get(
        status, "invalid_request_error"
    )
    return JSONResponse({"error": {"message": message, "type": kind}}, status, headers=HEADERS)


def ready() -> bool:
    return SOCKET.is_socket() and not STOP.exists()


async def home(request: Request) -> FileResponse:
    return FileResponse(
        HERE / {"/": "index.html", "/chat.js": "chat.js", "/chat.css": "chat.css"}[request.url.path], headers=HEADERS
    )


async def health(request: Request) -> JSONResponse:
    state = "starting" if not ready() else "busy" if BUSY.locked() else "ready"
    return JSONResponse({"status": state}, headers=HEADERS)


async def models(request: Request) -> JSONResponse:
    model = {"id": MODEL, "object": "model", "created": CREATED, "owned_by": "tenstorrent"}
    return JSONResponse({"object": "list", "data": [model]}, headers=HEADERS)


def parse(body: dict) -> tuple[list[int], int, bool, bool]:
    if not isinstance(body, dict) or body.get("model") != MODEL:
        raise ValueError(f"Use model {MODEL}.")
    allowed = {
        "model",
        "messages",
        "max_tokens",
        "max_completion_tokens",
        "stream",
        "stream_options",
        "temperature",
        "n",
        "top_p",
        "user",
    }
    if body.keys() - allowed:
        raise ValueError("Unsupported parameter. This demo accepts text chat only.")
    if any(
        type(body.get(k, v)) not in (float, int) or body.get(k, v) != v
        for k, v in (("n", 1), ("temperature", 0), ("top_p", 1))
    ):
        raise ValueError("Greedy generation requires n=1, temperature=0 and top_p=1.")
    if "max_tokens" in body and "max_completion_tokens" in body:
        raise ValueError("Choose one output limit.")
    limit = body.get("max_completion_tokens", body.get("max_tokens", 96))
    if type(limit) is not int or not 1 <= limit <= MAX_OUTPUT:
        raise ValueError(f"Choose an output limit from 1 to {MAX_OUTPUT}.")
    stream = body.get("stream", False)
    options = body.get("stream_options", {})
    if type(stream) is not bool or not isinstance(options, dict) or options.keys() - {"include_usage"}:
        raise ValueError("Check stream and stream_options.")
    usage = options.get("include_usage", False)
    if type(usage) is not bool or (options and not stream):
        raise ValueError("Use include_usage with streaming.")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages or len(messages) > 128:
        raise ValueError("Send 1 to 128 messages.")
    parts = ["[gMASK]<sop><|system|>Reasoning Effort: Max"]
    for item in messages:
        if not isinstance(item, dict) or item.keys() - {"role", "content"}:
            raise ValueError("Send only role and content in each message.")
        role, content = item.get("role"), item.get("content")
        if role not in ("system", "user", "assistant") or not isinstance(content, str) or not content.strip():
            raise ValueError("Send nonempty text with a system, user or assistant role.")
        if any(
            tag in content for tag in ("<|", "<think>", "</think>", "[gMASK]", "[MASK]", "[sMASK]", "<sop>", "<eop>")
        ):
            raise ValueError("Remove GLM control tags from the message.")
        parts.extend([f"<|{role}|>", "<think></think>" if role == "assistant" else "", content.strip()])
    if messages[-1]["role"] != "user":
        raise ValueError("End the conversation with a user message.")
    parts.append("<|assistant|><think></think>")
    prompt = "".join(parts)
    prompt.encode("utf-8")  # Reject unpaired surrogates before crossing into the native tokenizer.
    ids = TOKENIZER.encode(prompt).ids
    if len(ids) + limit > CONTEXT:
        raise ValueError(
            f"Prompt has {len(ids)} tokens. Shorten the chat or lower the output limit to fit {CONTEXT} tokens."
        )
    return ids, limit, stream, usage


def sse(record: dict) -> bytes:
    return ("data: " + json.dumps(record) + "\n\n").encode()


async def generate(
    request: Request, ids: list[int], limit: int, stream: bool, include_usage: bool
) -> AsyncGenerator[bytes | dict, None]:
    meta = dict(id="chatcmpl-" + uuid.uuid4().hex, created=int(time.time()), model=MODEL)
    prompt = len(ids)
    reason = "length"
    content = []
    decoder = decoders.DecodeStream()

    def chunk(delta, finish=None):
        choice = dict(index=0, delta=delta, finish_reason=finish)
        return sse(dict(meta, object="chat.completion.chunk", choices=[choice]))

    reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(SOCKET), 5)
    try:
        if stream:
            yield chunk({"role": "assistant", "content": ""})
        for count in range(1, limit + 1):
            if not stream and await request.is_disconnected():
                return
            writer.write((json.dumps(ids) + "\n").encode())
            await writer.drain()
            line = await asyncio.wait_for(reader.readline(), 120)
            if not line:
                raise ConnectionError("Worker stopped")
            token = int(line)
            if token in END or token >= TOKENIZER.get_vocab_size():
                reason = "stop"
                break
            ids.append(token)
            text = decoder.step(TOKENIZER, token)
            if text:
                content.append(text)
                if stream:
                    yield chunk({"content": text})
    finally:
        writer.close()
    usage = dict(prompt_tokens=prompt, completion_tokens=count, total_tokens=prompt + count)
    if stream:
        yield chunk({}, reason)
        if include_usage:
            yield sse(dict(meta, object="chat.completion.chunk", choices=[], usage=usage))
        yield b"data: [DONE]\n\n"
    else:
        choice = dict(index=0, message=dict(role="assistant", content="".join(content)), finish_reason=reason)
        yield dict(meta, object="chat.completion", choices=[choice], usage=usage)


class EventStream(StreamingResponse):
    """Keep exclusive access through the last chunk, including client cancellation."""

    async def __call__(self, scope, receive, send):
        async with BUSY:
            try:
                await super().__call__(scope, receive, send)
            finally:
                await self.body_iterator.aclose()


async def stream_events(events: AsyncGenerator) -> AsyncGenerator[bytes, None]:
    try:
        async for event in events:
            yield event
    except (OSError, asyncio.TimeoutError):
        yield sse({"error": {"message": "Model worker disconnected.", "type": "server_error"}})
        yield b"data: [DONE]\n\n"
    finally:
        await events.aclose()


async def completions(request: Request) -> Response:
    raw = bytearray()
    async for part in request.stream():
        if len(raw) + len(part) > 65536:
            return error(413, "Request exceeds 64 KiB.")
        raw.extend(part)
    try:
        args = parse(json.loads(raw))
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        return error(400, "Send valid JSON with UTF-8 text.")
    except ValueError as exc:
        return error(400, str(exc))
    if not ready():
        return error(503, "The model is warming up. Try again shortly.")
    if BUSY.locked():
        return error(429, "The Galaxy is busy. Try again shortly.")
    events = generate(request, *args)
    if args[2]:
        return EventStream(stream_events(events), media_type="text/event-stream", headers=HEADERS)
    async with BUSY:
        try:
            return JSONResponse(await anext(events), headers=HEADERS)
        except (OSError, asyncio.TimeoutError, StopAsyncIteration):
            return error(503, "The model worker is unavailable.")
        finally:
            await events.aclose()


app = Starlette(
    middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"]), Middleware(PrivateAccess)],
    routes=[
        Route("/", home),
        Route("/chat.css", home),
        Route("/chat.js", home),
        Route("/health", health),
        Route("/v1/models", models),
        Route("/v1/chat/completions", completions, methods=["POST"]),
    ],
)


async def main() -> None:
    if os.environ.get("GLM54_BIND"):
        raise ValueError("TCP binding is disabled. Use the private SSH forward.")
    info = STATE.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("Use a private server directory owned by this account with mode 0700.")
    if STOP.exists():
        raise RuntimeError("The worker has stopped.")
    path = STATE / "browser.sock"
    config = uvicorn.Config(app, access_log=False, proxy_headers=False, ws="none")
    server = uvicorn.Server(config)
    # Pass a pre-bound socket so the HTTP server never opens a network port.
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(path))
        try:
            path.chmod(0o600)
            task = asyncio.create_task(server.serve(sockets=[listener]))
            while not task.done() and not STOP.exists():
                await asyncio.sleep(1)
            server.should_exit = True
            await task
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    asyncio.run(main())
