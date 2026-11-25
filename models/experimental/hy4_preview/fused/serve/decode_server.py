# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""OpenAI-compatible HTTP front of the decode-only loop (decode_loop.py; PLAN.md 7 to 9):

    POST /v1/chat/completions   messages (the checkpoint's chat template), stream (+ stream_options.include_usage),
                                max_completion_tokens / max_tokens, stop, stop_token_ids, ignore_eos, tools (rendered
                                into the prompt only), reasoning_effort / chat_template_kwargs
    POST /v1/completions        prompt (text or token ids), stream, max_tokens, stop, stop_token_ids, ignore_eos
    GET  /v1/models  /health  /stats

    python -m models.experimental.hy4_preview.fused.serve.decode_server --port 18750 --model scripted
    ... --model host --model-arg layers=2          the torch reference on the first layers of the checkpoint (CPU)
    ... --model device                             fused/model/decode_model.py:DecodeModel.open (PLAN.md 16)
    ... --prefill-min-tokens 64 --decode-between 4  with a model that has a prefill entry (PLAN.md 18)
    ... --model some.module:factory --model-arg key=value

The model comes from a factory (``module:callable``, called with the ``--model-arg`` values on the device-owner
thread); anything with ``rows``, ``max_positions``, ``reset_row`` and ``step`` serves.

Decoding is greedy, whatever the request says: temperature, top_p and the other sampling fields are accepted and
ignored, and every response says so in the header ``X-Hy4-Sampling``. ``logprobs``, ``n`` > 1, ``echo`` and
``suffix`` are refused with a 400. A request whose prompt + max_tokens exceeds the model's ``max_positions`` is
refused with a 400 (``context_length_exceeded``); without max_tokens a request may use what is left of the row.

Reasoning output follows vLLM's ``hy_v4`` reasoning parser (vllm/reasoning/hy_v4_reasoning_parser.py, 0.31.0): the
template ends the prompt with the think-start token unless ``reasoning_effort`` is ``no_think``, so the output is
reasoning up to the think-end token and content after it. The think tokens themselves are not text. The message
carries ``reasoning`` (vLLM's field) and the same text as ``reasoning_content`` (the older name some clients read).
Tool calls are not parsed: the text of one arrives as content.

One process: the asyncio loop (HTTP, detokenising, SSE), a thread pool for the host work of a request (JSON,
template, tokenising) and the loop's device-owner thread, the only one that touches the model.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import orjson
from aiohttp import web

from models.experimental.hy4_preview.fused.serve.decode_loop import DecodeLoop, DecodeRequest, PromptTooLong
from models.experimental.hy4_preview.fused.serve.prompt import PromptEncoder

log = logging.getLogger("hy4.serve.decode_server")

MODEL_ALIASES = {
    "scripted": "models.experimental.hy4_preview.fused.serve.scripted_model:ScriptedChatModel",
    "host": "models.experimental.hy4_preview.fused.serve.host_model:HostDecodeModel",
    # the device model takes an open mesh: ``DecodeModel.open(**kwargs)`` is to open the mesh, build the model on it
    # and give it a ``close()`` that releases both (PLAN.md 16; neither exists yet)
    "device": "models.experimental.hy4_preview.fused.model.decode_model:DecodeModel.open",
}
SAMPLING_FIELDS = (
    "temperature", "top_p", "top_k", "min_p", "seed", "presence_penalty", "frequency_penalty", "repetition_penalty",
)  # fmt: skip
THINK_START, THINK_END = "<think:opensource>", "</think:opensource>"


def load_factory(spec: str, kwargs: Optional[dict] = None):
    """``module:callable`` (or an alias) -> a no-argument factory of the model."""
    spec = MODEL_ALIASES.get(spec, spec)
    module, _, name = spec.partition(":")
    assert name, f"--model {spec!r}: expected module:callable or one of {sorted(MODEL_ALIASES)}"
    kwargs = dict(kwargs or {})

    def factory():
        target = importlib.import_module(module)
        for part in name.split("."):  # "module:Class" or "module:Class.constructor"
            target = getattr(target, part)
        return target(**kwargs)

    factory.spec = spec
    return factory


class BadRequest(Exception):
    def __init__(self, message: str, code: Optional[str] = None, param: Optional[str] = None):
        super().__init__(message)
        self.code, self.param = code, param


def error_response(message: str, status: int = 400, kind: str = "invalid_request_error", code=None, param=None):
    return web.json_response({"error": {"message": message, "type": kind, "param": param, "code": code}}, status=status)


class TextStream:
    """Generated ids -> text pieces, one id at a time.

    ``thinking``: text is ("reasoning", piece) until the think-end id, ("content", piece) after it; the think ids
    give no text (vLLM's hy_v4 parser drops a delta that is a lone think token). Stop strings are looked for in the
    text as it grows (reasoning and content alike); what could still become one is held back; the text before a
    match is the last that is given out."""

    def __init__(self, tokenizer, thinking: bool, think_ids: tuple, stop: list):
        from tokenizers.decoders import DecodeStream

        self._tok, self._new = tokenizer, lambda: DecodeStream(skip_special_tokens=True)
        self._stream = self._new()
        self.kind = "reasoning" if thinking else "content"
        self.think_start, self.think_end = think_ids
        self.stop = [s for s in stop if s]
        self._held = ""
        self.stopped = False
        self.reasoning_tokens = 0

    def _scan(self, text: str, final: bool = False) -> str:
        """Text that may be given out now; the rest stays held."""
        if not self.stop:
            return text
        text = self._held + text
        cut = min((i for i in (text.find(s) for s in self.stop) if i >= 0), default=-1)
        if cut >= 0:
            self.stopped, self._held = True, ""
            return text[:cut]
        hold = 0
        if not final:
            for s in self.stop:
                for k in range(min(len(s) - 1, len(text)), 0, -1):
                    if text.endswith(s[:k]):
                        hold = max(hold, k)
                        break
        self._held = text[len(text) - hold :] if hold else ""
        return text[: len(text) - hold] if hold else text

    def push(self, token: int) -> list:
        """[(kind, piece)] for one more id (possibly empty)."""
        if self.stopped:
            return []
        out = []
        if token in (self.think_start, self.think_end):
            if token == self.think_end and self.kind == "reasoning":
                piece = self._scan("", final=True)
                if piece:
                    out.append(("reasoning", piece))
                self.kind, self._stream = "content", self._new()
            return out
        if self.kind == "reasoning":
            self.reasoning_tokens += 1
        piece = self._scan(self._stream.step(self._tok, token) or "")
        if piece:
            out.append((self.kind, piece))
        return out

    def finish(self) -> list:
        piece = "" if self.stopped else self._scan("", final=True)
        return [(self.kind, piece)] if piece else []


class DecodeServer:
    def __init__(self, factory, model_dir: str, served_name: str, out: Optional[Path] = None, host_workers: int = 4,prefix_reuse: bool = True, dump: Optional[Path] = None, prefill_min_tokens: int = 64, decode_between: int = 4):  # fmt: skip
        self.served_name, self.out, self.dump = served_name, out, dump
        self.encoder = PromptEncoder(model_dir)
        tok = self.encoder.tokenizer
        self.think_ids = (tok.token_to_id(THINK_START), tok.token_to_id(THINK_END))
        assert None not in self.think_ids, "the tokenizer has no think tokens"
        self.eos_id = self.encoder.eos_id
        assert self.eos_id == tok.token_to_id(
            self.encoder.special["eos_token"]
        ), "generation_config and tokenizer disagree on EOS"
        self.vocab = tok.get_vocab_size()
        self.log = open(out / "requests.jsonl", "a", buffering=1) if out else None
        self.loop_ = DecodeLoop(
            factory, eos_ids=[self.eos_id], prefix_reuse=prefix_reuse, on_done=self._done,
            prefill_min_tokens=prefill_min_tokens, decode_between=decode_between,
        )  # fmt: skip
        self.model_spec = getattr(factory, "spec", repr(factory))
        self.pool = ThreadPoolExecutor(host_workers, thread_name_prefix="host")
        self.aio = None
        self.t0 = time.time()
        self.n_http = 0
        self.refused = 0
        self._told_greedy = False

    def _done(self, record: dict) -> None:  # device thread
        if self.log is not None and self.aio is not None:
            self.aio.call_soon_threadsafe(self.log.write, json.dumps(record) + "\n")

    # ---- request parsing (host pool) -------------------------------------------------------------------------------
    @staticmethod
    def _common(body: dict, chat: bool) -> dict:
        if body.get("n") not in (None, 1):
            raise BadRequest("n > 1 is not supported: one completion per request", param="n")
        if chat:
            if body.get("logprobs") or body.get("top_logprobs") is not None:
                raise BadRequest("logprobs are not supported: the model returns token ids only", param="logprobs")
        else:
            if body.get("logprobs") is not None:
                raise BadRequest("logprobs are not supported: the model returns token ids only", param="logprobs")
            for field in ("echo", "suffix"):
                if body.get(field):
                    raise BadRequest(f"{field} is not supported", param=field)
            if body.get("best_of") not in (None, 1):
                raise BadRequest("best_of > 1 is not supported", param="best_of")
        max_new = body.get("max_completion_tokens") if chat else None
        if max_new is None:
            max_new = body.get("max_tokens")
        if max_new is not None and (not isinstance(max_new, int) or isinstance(max_new, bool) or max_new < 1):
            raise BadRequest(f"max_tokens must be a positive integer, got {max_new!r}", param="max_tokens")
        stop = body.get("stop")
        stop = [] if stop is None else [stop] if isinstance(stop, str) else stop
        if not isinstance(stop, list) or not all(isinstance(s, str) for s in stop):
            raise BadRequest("stop must be a string or a list of strings", param="stop")
        stop_ids = body.get("stop_token_ids") or []
        if not isinstance(stop_ids, list) or not all(isinstance(t, int) for t in stop_ids):
            raise BadRequest("stop_token_ids must be a list of integers", param="stop_token_ids")
        ignored = [f for f in SAMPLING_FIELDS if body.get(f) is not None]
        return {
            "max_new": max_new, "stop": stop, "stop_ids": stop_ids, "ignore_eos": bool(body.get("ignore_eos")),
            "stream": bool(body.get("stream")), "ignored": ignored, "token_ids": bool(body.get("return_token_ids")),
            "usage": bool((body.get("stream_options") or {}).get("include_usage")),
        }  # fmt: skip

    def _prepare_chat(self, raw: bytes):
        body = orjson.loads(raw)
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
            raise BadRequest("'messages' must be a non-empty list", param="messages")
        p = self._common(body, chat=True)
        try:
            enc = self.encoder.prepare(body)
        except Exception as e:  # the template refused the conversation (roles, reasoning_effort, ...)
            raise BadRequest(f"chat template: {type(e).__name__}: {e}", param="messages")
        effort = (body.get("chat_template_kwargs") or {}).get("reasoning_effort") or body.get("reasoning_effort")
        p["thinking"] = (effort or "high") != "no_think"  # as vLLM's parser decides it; the template's default is high
        return p, enc.ids.tolist()

    def _prepare_completion(self, raw: bytes):
        body = orjson.loads(raw)
        if not isinstance(body, dict) or "prompt" not in body:
            raise BadRequest("'prompt' is required", param="prompt")
        p = self._common(body, chat=False)
        prompt = body["prompt"]
        if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], (str, list)):
            prompt = prompt[0]
        if isinstance(prompt, str):
            ids = self.encoder.encode_whole(prompt).tolist()  # the tokenizer adds no special tokens of its own
        elif (
            isinstance(prompt, list) and prompt and all(isinstance(t, int) and not isinstance(t, bool) for t in prompt)
        ):
            if not all(0 <= t < self.vocab for t in prompt):
                raise BadRequest(f"prompt token ids must be in [0, {self.vocab})", param="prompt")
            ids = prompt
        else:
            raise BadRequest("prompt must be one string or one list of token ids", param="prompt")
        p["thinking"] = False
        return p, ids

    # ---- HTTP ------------------------------------------------------------------------------------------------------
    async def chat(self, request: web.Request) -> web.StreamResponse:
        return await self._serve(request, chat=True)

    async def completions(self, request: web.Request) -> web.StreamResponse:
        return await self._serve(request, chat=False)

    async def _serve(self, request: web.Request, chat: bool) -> web.StreamResponse:
        t_arrive = time.perf_counter()
        raw = await request.read()
        self.n_http += 1
        if self.dump is not None:
            (self.dump / f"{self.n_http:06d}.json").write_bytes(raw)
        if not self.loop_.ready.is_set():
            return error_response("the model is still loading", 503, "service_unavailable")
        if self.loop_.error:
            return error_response(f"the model is not available: {self.loop_.error}", 503, "service_unavailable")
        try:
            prepare = self._prepare_chat if chat else self._prepare_completion
            p, ids = await self.aio.run_in_executor(self.pool, prepare, raw)
            max_new = p["max_new"]
            if max_new is None:
                max_new = self.loop_.max_positions - len(ids)
                if max_new < 1:
                    raise PromptTooLong(
                        f"the prompt ({len(ids)} tokens) leaves no room in the {self.loop_.max_positions} positions a row holds"
                    )
            self.loop_.check(len(ids), max_new)
        except BadRequest as e:
            self.refused += 1
            return error_response(str(e), code=e.code, param=e.param)
        except PromptTooLong as e:
            self.refused += 1
            return error_response(str(e), code="context_length_exceeded", param="max_tokens")
        except orjson.JSONDecodeError as e:
            self.refused += 1
            return error_response(f"the body is not JSON: {e}")
        if p["ignored"] and not self._told_greedy:
            self._told_greedy = True
            log.warning("decoding is greedy: sampling fields are ignored (first seen: %s)", ", ".join(p["ignored"]))
        headers = {"X-Hy4-Sampling": "greedy" + (f"; ignored={','.join(p['ignored'])}" if p["ignored"] else "")}
        q: asyncio.Queue = asyncio.Queue()
        aio = self.aio
        meta = {
            "api": "chat" if chat else "completions", "stream": p["stream"],
            "x_request_id": request.headers.get("X-Request-ID"), "host_s": round(time.perf_counter() - t_arrive, 6),
        }  # fmt: skip
        req = DecodeRequest(
            ids, max_new, lambda tok, fin: aio.call_soon_threadsafe(q.put_nowait, (tok, fin)),
            stop_ids=p["stop_ids"], ignore_eos=p["ignore_eos"], meta=meta,
        )  # fmt: skip
        try:
            self.loop_.submit(req)
        except RuntimeError as e:
            return error_response(str(e), 503, "service_unavailable")
        text = TextStream(self.encoder.tokenizer, p["thinking"], self.think_ids, p["stop"])
        cid = f"{'chatcmpl' if chat else 'cmpl'}-{req.rid}"
        base = {"id": cid, "created": int(time.time()), "model": self.served_name}
        n_out = 0
        out_ids = []  # the generated ids that were handed out (``return_token_ids``, vLLM's field)

        def usage():
            u = {
                "prompt_tokens": req.n, "completion_tokens": n_out, "total_tokens": req.n + n_out,
                "prompt_tokens_details": {"cached_tokens": req.reused},
            }  # fmt: skip
            if chat:
                u["completion_tokens_details"] = {"reasoning_tokens": text.reasoning_tokens}
            return u

        async def pieces():
            """(pieces of one step, finish or None) until the request ends; a stop string ends it here."""
            nonlocal n_out
            while True:
                tok, fin = await q.get()
                if tok is not None:
                    n_out += 1
                    out_ids.append(tok)
                    got = text.push(tok)
                    if text.stopped:
                        self.loop_.cancel(req)
                        yield got, "stop", [tok]
                        return
                    yield got, None, [tok]
                else:
                    if fin == "stop":
                        n_out += 1  # the EOS / stop id took a pass and is counted; it is not handed out
                    yield text.finish(), fin, []
                    return

        try:
            if not p["stream"]:
                parts = {"reasoning": [], "content": []}
                finish = None
                async for got, finish, _ in pieces():
                    for kind, piece in got:
                        parts[kind].append(piece)
                if finish.startswith("error"):
                    return error_response(finish, 500, "internal_error")
                content, reasoning = "".join(parts["content"]), "".join(parts["reasoning"])
                if chat:
                    message = {"role": "assistant", "content": content}
                    if p["thinking"]:
                        # vLLM: (reasoning, content or None); a text cut inside the think block has no content
                        message.update(content=content or None, reasoning=reasoning, reasoning_content=reasoning)
                    choice = {"index": 0, "message": message, "finish_reason": finish}
                    obj = "chat.completion"
                else:
                    choice = {"index": 0, "text": content, "finish_reason": finish, "logprobs": None}
                    obj = "text_completion"
                reply = {**base, "object": obj, "choices": [choice], "usage": usage()}
                if p["token_ids"]:
                    choice["token_ids"], reply["prompt_token_ids"] = out_ids, ids
                return web.json_response(reply, headers=headers)

            obj = "chat.completion.chunk" if chat else "text_completion"

            def sse(o) -> bytes:
                return b"data: " + orjson.dumps(o) + b"\n\n"

            def chunk(delta, finish=None, token_ids=None, first=False):
                if chat:
                    choice = {"index": 0, "delta": delta, "finish_reason": finish}
                else:
                    choice = {"index": 0, "text": delta.get("content", ""), "finish_reason": finish}
                o = {**base, "object": obj, "choices": [choice]}
                if p["token_ids"]:
                    if token_ids is not None:
                        choice["token_ids"] = token_ids
                    if first:
                        o["prompt_token_ids"] = ids
                return sse(o)

            stream = pieces()
            # nothing is sent before the first step: an early error is a status
            got, finish, new_ids = await stream.__anext__()
            if finish is not None and finish.startswith("error"):
                return error_response(finish, 500, "internal_error")
            resp = web.StreamResponse(
                headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache", **headers}
            )
            await resp.prepare(request)
            if chat or p["token_ids"]:
                await resp.write(chunk({"role": "assistant", "content": ""} if chat else {}, first=True))
            while True:
                if p["token_ids"] and new_ids and not got:  # ids whose text is not out yet still go out in order
                    got = [("content" if text.kind == "content" else "reasoning", "")]
                for kind, piece in got:
                    if kind == "reasoning":
                        await resp.write(chunk({"reasoning": piece, "reasoning_content": piece}, token_ids=new_ids))
                    else:
                        await resp.write(chunk({"content": piece}, token_ids=new_ids))
                    new_ids = []
                if finish is not None:
                    break
                got, finish, new_ids = await stream.__anext__()
            if finish.startswith("error"):  # after the stream began: cut it, so the client counts an error
                if request.transport is not None:
                    request.transport.close()
                return resp
            await resp.write(chunk({}, finish))
            if p["usage"]:
                await resp.write(sse({**base, "object": obj, "choices": [], "usage": usage()}))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp
        except (asyncio.CancelledError, ConnectionResetError, ConnectionError):
            self.loop_.cancel(req)  # the client went away: the row is given back before the next pass
            raise

    async def models(self, request):
        return web.json_response(
            {"object": "list", "data": [{"id": self.served_name, "object": "model", "owned_by": "hy4-serve",
                                         "max_model_len": self.loop_.max_positions}]}
        )  # fmt: skip

    async def health(self, request):
        if not self.loop_.ready.is_set():
            return web.json_response({"status": "loading"}, status=503)
        if self.loop_.error:
            return web.json_response({"status": "error", "error": self.loop_.error}, status=503)
        return web.json_response({"status": "ok"})

    def stats(self) -> dict:
        s = self.loop_.stats()
        s.update(
            http_requests=self.n_http, http_refused=self.refused, model=self.model_spec, uptime_s=time.time() - self.t0
        )
        return s

    async def stats_json(self, request):
        return web.json_response(self.stats())

    def app(self, own_thread: bool = True) -> web.Application:
        """own_thread: the decode loop runs in a thread this application starts and stops (tests; models without a
        device). False: the caller runs ``loop_.run_here()`` in its own (main) thread and stops it (``main``)."""
        app = web.Application(client_max_size=256 << 20)
        app.router.add_post("/v1/chat/completions", self.chat)
        app.router.add_post("/v1/completions", self.completions)
        app.router.add_get("/v1/models", self.models)
        app.router.add_get("/health", self.health)
        app.router.add_get("/stats", self.stats_json)

        async def on_start(app):
            self.aio = asyncio.get_running_loop()
            if own_thread:
                self.loop_.start()

        async def on_shutdown(app):
            # Before the HTTP server waits for its connections: the device thread ends the pass it is in, ends the
            # requests (their handlers return) and closes the model. Waited for without a limit, off the event loop.
            log.info("shutting down: waiting for the device thread to finish its pass and close the model")
            await asyncio.get_running_loop().run_in_executor(None, self.loop_.stop)
            log.info("the device thread has ended (model closed: %s)", self.loop_.closed)

        async def on_cleanup(app):
            if self.out:
                (self.out / "stats_final.json").write_text(json.dumps(self.stats(), indent=1))

        app.on_startup.append(on_start)
        if own_thread:
            app.on_shutdown.append(on_shutdown)
        app.on_cleanup.append(on_cleanup)
        return app


class HttpThread:
    """The HTTP side in a thread of its own, so that the process's MAIN thread is the one that owns the model."""

    def __init__(self, app: web.Application, host: str, port: int):
        self.app, self.host, self.port = app, host, port
        self._up, self._err, self._aio, self._stop = threading.Event(), None, None, None
        self._thread = threading.Thread(target=self._run, name="http", daemon=True)

    def _run(self) -> None:
        aio = self._aio = asyncio.new_event_loop()
        asyncio.set_event_loop(aio)
        self._stop = asyncio.Event()

        async def main():
            runner = web.AppRunner(self.app, handle_signals=False, handler_cancellation=True)
            try:
                await runner.setup()
                await web.TCPSite(runner, self.host, self.port).start()
            except BaseException as e:  # the port is taken, ...: start() raises it in the main thread
                self._err = e
                self._up.set()
                await runner.cleanup()
                return
            self._up.set()
            await self._stop.wait()
            await runner.cleanup()

        try:
            aio.run_until_complete(main())
        finally:
            self._up.set()
            aio.close()

    def start(self) -> None:
        self._thread.start()
        self._up.wait()
        if self._err is not None:
            raise self._err

    def stop(self) -> None:
        """End the HTTP side (its handlers have returned: the loop ended their requests) and wait for the thread."""
        t0 = time.time()
        while self._thread.is_alive():
            try:
                self._aio.call_soon_threadsafe(self._stop.set)
            except RuntimeError:  # the event loop is closed already
                pass
            self._thread.join(30.0)
            if self._thread.is_alive():
                log.warning("waiting for the HTTP thread to end (%.0f s)", time.time() - t0)


def install_signal_handlers(server: "DecodeServer") -> threading.Event:
    """SIGTERM / SIGINT in the main thread: the first one asks the decode loop to end (it finishes the pass it is in,
    ends the requests, closes the model); later ones are logged and change nothing, so that an impatient second
    signal cannot end the process while the model is inside the device. The handler itself only starts a thread:
    it runs between two bytecodes of the main thread, which may hold the loop's or the logging's locks.
    Returns the event that is set by the first signal."""
    import signal

    stopping = threading.Event()

    def first(name):
        log.info("%s: shutting down", name)
        server.loop_.request_stop()

    def again(name):
        log.warning("%s again: already shutting down, waiting for the device thread; not exiting early", name)

    def handle(signum, frame):
        name = signal.Signals(signum).name
        target = again if stopping.is_set() else first
        stopping.set()
        threading.Thread(target=target, args=(name,), name="signal", daemon=True).start()

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, handle)
    return stopping


def parse_value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--model", required=True, help=f"module:callable, or one of {sorted(MODEL_ALIASES)}")
    ap.add_argument(
        "--model-arg", action="append", default=[], metavar="KEY=VALUE", help="keyword for the factory (JSON value)"
    )
    ap.add_argument("--model-dir", default=os.environ.get("HY4_HF_MODEL", "/mnt/data/zni/models/Hy4-preview"),
                    help="tokenizer.json, tokenizer_config.json, chat_template.jinja, generation_config.json")  # fmt: skip
    ap.add_argument("--served-name", default="tencent/Hy4-preview")
    ap.add_argument("--no-prefix-reuse", action="store_true", help="always reset a row for a new request")
    ap.add_argument("--prefill-min-tokens", type=int, default=64, metavar="N",
                    help="with a model that has a prefill entry: a request is prefilled when each prefill pass it "
                         "needs replaces at least N steps, (prompt - 1 - common prefix) / passes >= N; otherwise it "
                         "is fed by steps (default 64)")  # fmt: skip
    ap.add_argument("--decode-between", type=int, default=4, metavar="N",
                    help="decode passes between two prefill passes while any row has decode work (default 4)")  # fmt: skip
    ap.add_argument("--out", help="directory for requests.jsonl and stats_final.json")
    ap.add_argument("--dump-bodies", help="directory to write every request body to")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    kwargs = {k: parse_value(v) for k, v in (kv.split("=", 1) for kv in args.model_arg)}
    out = Path(args.out) if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    dump = Path(args.dump_bodies) if args.dump_bodies else None
    if dump:
        dump.mkdir(parents=True, exist_ok=True)
    sys.setswitchinterval(0.001)  # the device thread must not wait long for the interpreter
    factory = load_factory(args.model, kwargs)
    server = DecodeServer(
        factory, args.model_dir, args.served_name, out, prefix_reuse=not args.no_prefix_reuse, dump=dump,
        prefill_min_tokens=args.prefill_min_tokens, decode_between=args.decode_between,
    )  # fmt: skip
    log.info(
        "hy4 decode-only server on %s:%d, model %s %s, greedy decoding", args.host, args.port, factory.spec, kwargs
    )
    # The model (the device) belongs to the MAIN thread: it is built, stepped and closed here, and the process
    # exits in the thread that opened the device (DecodeLoop.run_here). The HTTP side runs in a thread of its own.
    http = HttpThread(server.app(own_thread=False), args.host, args.port)
    stopping = install_signal_handlers(server)
    http.start()
    try:
        server.loop_.run_here()
        if not stopping.is_set():  # the model failed (its factory or a pass): answer 503 until told to stop
            log.error("the decode loop ended by itself (%s); serving errors until SIGTERM", server.loop_.error)
            while not stopping.wait(1.0):
                pass
    finally:
        log.info("the device thread has ended (model closed: %s)", server.loop_.closed)
        http.stop()
        log.info("exit: device thread ended, model closed: %s", server.loop_.closed)


if __name__ == "__main__":
    main()
