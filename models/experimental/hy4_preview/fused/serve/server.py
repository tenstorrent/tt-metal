# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""OpenAI-compatible HTTP front of the serving loop (what the AgentX client, ``aiperf``, uses):

    POST /v1/chat/completions   messages, stream (+ stream_options.include_usage), max_completion_tokens /
                                max_tokens, ignore_eos, tools, reasoning_effort, chat_template_kwargs
                                reasoning_split (true / false: the thinking in the message's ``reasoning``,
                                the answer alone in ``content``; default the server's, ServeConfig.reasoning_split)
    GET  /v1/models  /health  /stats (JSON)  /metrics (Prometheus text; the client scrapes it)

    python -m models.experimental.hy4_preview.fused.serve.server --port 18741 --out <dir> \
        [--config cfg.json] [--set decode_pass_s=0.0263 --set policy=ratio ...]

One process: the asyncio loop (HTTP, detokenising, SSE), a small thread pool for the host work of a request
(JSON, template, tokenising; the tokeniser releases the GIL), and the scheduler's device-owner thread. The engine
is the emulated one (``engine.EmulatedEngine``): the text of a completion is filler, only its length and timing
mean anything.

    ... --engine board --engine-arg layers=78 --engine-arg max_positions=262144 [--engine-arg pool_frames=...]

``--engine board``: the engine on the device (``board_engine.BoardEngine.open``, PrefillDecodeModel in the workbench
+ pool form); the completions are the model's (greedy). The device belongs to the MAIN thread: the engine is built,
driven (``Scheduler.run_here``) and closed there, and the HTTP side runs in a thread of its own (the process exits
in the thread that opened the device). /health answers once the engine is built. SIGTERM: the loop finishes the
pass it is in, ends the requests in flight with an error, closes the device and the process exits; never kill -9.
The launcher of a board job is serve_engine_board.sh (the Galaxy lock for the server's whole life).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import orjson
from aiohttp import web

from models.experimental.hy4_preview.fused.serve.config import ServeConfig
from models.experimental.hy4_preview.fused.serve.engine import EmulatedEngine
from models.experimental.hy4_preview.fused.serve.prompt import PromptEncoder
from models.experimental.hy4_preview.fused.serve.scheduler import Request, Scheduler

FILLER = (
    "This text is filler from an emulated decode step and carries no meaning. The serving loop behind it is "
    "real: the request was tokenised, admitted into the store, prefilled in chunk passes and bound to a decode "
    "row, and each word arrived when its pass returned. Only the number of tokens and their timing are results. "
)


class Server:
    def __init__(
        self,
        cfg: ServeConfig,
        model_dir: str,
        served_name: str,
        out: Path | None,
        dump: Path | None = None,
        engine=None,
    ):
        """engine: None: the emulated one; else an ``engine.Engine`` that is built (the device's)."""
        self.cfg, self.served_name, self.out, self.dump = cfg, served_name, out, dump
        self.encoder = PromptEncoder(model_dir, cfg.incremental_tokenize, cfg.prompt_cache_entries, cfg.chunk)
        if engine is None:
            filler = self.encoder.encode_whole(FILLER).tolist()
            engine = EmulatedEngine(cfg, filler, eos_id=self.encoder.eos_id)
        self.engine = engine
        self.log = open(out / "requests.jsonl", "a", buffering=1) if out else None
        self.scheduler = Scheduler(cfg, self.engine, eos_id=self.encoder.eos_id, on_done=self._done)
        if out:  # (one line before every device call of a prefill pass: a hung pass is the last line)
            self.scheduler.pass_log = open(out / "prefill_passes.log", "a", buffering=1)
        self.pool = ThreadPoolExecutor(cfg.host_workers, thread_name_prefix="host")
        self.loop = None
        self.t0 = time.time()
        self.n_http = 0
        self.host_s = 0.0
        self.reasoning_split = bool(cfg.reasoning_split)  # (POST /admin/model?reasoning_split=0|1)

    # ---- host work (pool threads) ----------------------------------------------------------------------------------
    def _prepare(self, raw: bytes, t_arrive: float, t_read: float):
        t0 = time.perf_counter()
        body = orjson.loads(raw)
        t1 = time.perf_counter()
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
            raise ValueError("'messages' must be a non-empty list")
        enc = self.encoder.prepare(body)
        t2 = time.perf_counter()
        host = {
            "bytes": len(raw), "read": t_read - t_arrive, "queue": t0 - t_read, "json": t1 - t0,
            "reused_tokens": enc.reused_tokens, "encoded_chars": enc.encoded_chars, "total": t2 - t_arrive,
        }  # fmt: skip
        host.update(enc.timing)
        params = {k: v for k, v in body.items() if k != "messages"}
        return params, enc, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in host.items()}

    def _done(self, record: dict) -> None:  # device thread
        if self.log is not None:
            self.loop.call_soon_threadsafe(self.log.write, json.dumps(record) + "\n")

    # ---- HTTP ------------------------------------------------------------------------------------------------------
    async def chat(self, request: web.Request) -> web.StreamResponse:
        t_arrive = time.perf_counter()
        raw = await request.read()
        t_read = time.perf_counter()
        self.n_http += 1
        n = self.n_http
        if self.dump is not None:
            (self.dump / f"{n:06d}.json").write_bytes(raw)
        try:
            params, enc, host = await self.loop.run_in_executor(self.pool, self._prepare, raw, t_arrive, t_read)
        except Exception as e:  # malformed body, template error
            return web.json_response(
                {"error": {"message": f"{type(e).__name__}: {e}", "type": "invalid_request_error"}}, status=400
            )
        self.host_s += host["total"]
        max_new = params.get("max_completion_tokens") or params.get("max_tokens") or 1024
        room = self.scheduler.max_context - len(
            enc.ids
        )  # (a prompt that fits is served with what is left of the context)
        if 0 < room < int(max_new):
            max_new = room
        stream = bool(params.get("stream"))
        usage_wanted = bool((params.get("stream_options") or {}).get("include_usage"))
        host["x_correlation_id"] = request.headers.get("X-Correlation-ID")
        host["x_request_id"] = request.headers.get("X-Request-ID")
        q: asyncio.Queue = asyncio.Queue()
        loop = self.loop
        req = Request(
            enc.ids, int(max_new), lambda tok, fin: loop.call_soon_threadsafe(q.put_nowait, (tok, fin)),
            ignore_eos=bool(params.get("ignore_eos")), chain=enc.kchain, host=host,
        )  # fmt: skip
        self.scheduler.submit(req)
        cid = f"chatcmpl-{req.rid}"
        created = int(time.time())
        detok = self.encoder.detokenizer()
        # the thinking apart from the answer (cfg.reasoning_split, or the request's own "reasoning_split"): as
        # vLLM's hy_v4 parser decides it, a request thinks unless its reasoning_effort is no_think
        split = None
        if params.get("reasoning_split", self.reasoning_split):
            effort = (params.get("chat_template_kwargs") or {}).get("reasoning_effort") or params.get(
                "reasoning_effort"
            )
            split = self.encoder.split_detokenizer((effort or "high") != "no_think")
        base = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": self.served_name}

        def usage():
            u = {
                "prompt_tokens": req.n, "completion_tokens": req.generated, "total_tokens": req.n + req.generated,
                "prompt_tokens_details": {"cached_tokens": req.restart},
            }  # fmt: skip
            if split is not None:
                u["completion_tokens_details"] = {"reasoning_tokens": split.reasoning_tokens}
            return u

        if not stream:
            parts, thought, finish = [], [], None
            try:
                while finish is None:
                    tok, finish = await q.get()
                    if tok is None:
                        continue
                    if split is None:
                        parts.append(detok.step(tok))
                    else:
                        got = split.step(tok)
                        if got is not None:
                            (thought if got[0] == "reasoning" else parts).append(got[1])
            except asyncio.CancelledError:
                self.scheduler.cancel(req)
                raise
            if finish.startswith("error"):
                return web.json_response({"error": {"message": finish, "type": "invalid_request_error"}}, status=400)
            message = {"role": "assistant", "content": "".join(parts)}
            if split is not None:
                # vLLM: (reasoning, content or None); an answer cut inside its thinking has no content
                reasoning = "".join(thought)
                message.update(content=message["content"] or None, reasoning=reasoning, reasoning_content=reasoning)
            return web.json_response(
                {**base, "object": "chat.completion", "usage": usage(),
                 "choices": [{"index": 0, "message": message, "finish_reason": finish}]}
            )  # fmt: skip

        tok, finish = await q.get()  # the first token, or an error before anything was produced
        if tok is None and finish.startswith("error"):
            return web.json_response({"error": {"message": finish, "type": "invalid_request_error"}}, status=400)
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
        try:
            await resp.prepare(request)

            def sse(obj) -> bytes:
                return b"data: " + orjson.dumps(obj) + b"\n\n"

            await resp.write(
                sse(
                    {
                        **base,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                    }
                )
            )
            while True:
                if tok is not None and split is not None:
                    got = split.step(tok)  # (None: a think token, which is no text and no delta)
                    if got is not None:
                        delta = (
                            {"content": got[1]}
                            if got[0] == "content"
                            else {"reasoning": got[1], "reasoning_content": got[1]}
                        )
                        await resp.write(
                            sse({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
                        )
                elif tok is not None:
                    piece = detok.step(tok)
                    await resp.write(
                        sse({**base, "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]})
                    )
                elif finish.startswith("error"):  # after the stream began: cut it, so the client counts an error
                    if request.transport is not None:
                        request.transport.close()
                    return resp
                else:
                    await resp.write(sse({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}))
                    break
                tok, finish = await q.get()
            if usage_wanted:
                await resp.write(sse({**base, "choices": [], "usage": usage()}))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
        except (asyncio.CancelledError, ConnectionResetError, ConnectionError):
            self.scheduler.cancel(req)
            raise
        return resp

    async def models(self, request):
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {
                        "id": self.served_name,
                        "object": "model",
                        "owned_by": "hy4-serve",
                        "max_model_len": self.scheduler.max_context,
                    }
                ],
            }
        )

    async def health(self, request):
        if self.scheduler.fatal is not None:  # the device thread ended by itself: nothing is served any more
            return web.json_response({"status": "error", "error": self.scheduler.fatal[-400:]}, status=503)
        return web.json_response({"status": "ok"})

    def stats(self) -> dict:
        s = self.scheduler.stats()
        s.update(http_requests=self.n_http, host_s=self.host_s, encoder=dict(self.encoder.stats), time=time.time())
        s["reasoning_split"] = self.reasoning_split
        return s

    async def stats_json(self, request):
        # ?work_area=1: the engine's work-area books are read again by the device's thread between two device calls
        # (Scheduler.ask_work_area); this answer still holds the last one, with "pending": true
        if request.query.get("work_area") == "1":
            self.scheduler.ask_work_area()
        return web.json_response(self.stats())

    async def policy(self, request):
        """POST /admin/policy?name=<ratio|decode_first|...>[&k=N][&max_wait_s=S][&queue=fifo|srpt|sjf]: the loop's
        choice between a prefill pass and a decode pass from its next choice on, and the prefill queue's order."""
        q = request.query
        try:
            name = q["name"]
            k = int(q["k"]) if "k" in q else None
            wait = float(q["max_wait_s"]) if "max_wait_s" in q else None
            queue = q.get("queue")
            assert queue in (None, "fifo", "srpt", "sjf"), f"queue={queue}"
            from models.experimental.hy4_preview.fused.serve import policy as pol

            described = pol.make(name, self.scheduler.cfg.policy_k if k is None else k,
                                 self.scheduler.cfg.max_wait_s if wait is None else wait,
                                 self.scheduler.cfg.prefill_cap).describe()  # fmt: skip
        except Exception as e:
            return web.json_response({"error": f"name=<policy>[&k=N][&max_wait_s=S]: {e}"}, status=400)
        self.scheduler.set_policy(name, k, wait, queue)
        return web.json_response({"policy_asked": described, "queue": queue or self.scheduler.queue})

    async def clear_store(self, request):
        """POST /admin/clear_store: every stored conversation is forgotten once no request is being served (GET
        /stats then shows kv_conversations 0)."""
        self.scheduler.clear_store()
        return web.json_response({"asked": True})

    async def block_max(self, request):
        """POST /admin/block_max?value=N: verify blocks of up to N rows from the next decode pass on (1: none)."""
        try:
            value = int(request.query["value"])
        except (KeyError, ValueError):
            return web.json_response({"error": "value=<rows of the widest block>"}, status=400)
        self.scheduler.set_block_max(value)
        return web.json_response(
            {"block_max_asked": value, "engine_max_block": getattr(self.scheduler.engine, "max_block", 1)}
        )

    async def model_switch(self, request):
        """POST /admin/model?sync_before_read=0|1&spin_wait=0|1: switches of the decode model on the device, from
        its next pass on (an engine on the device only). POST /admin/model?reasoning_split=0|1: a chat completion's
        thinking in ``reasoning`` and its answer alone in ``content`` (ServeConfig.reasoning_split; from the next
        request on; GET /stats "reasoning_split"). POST /admin/model?prefill_grid=512: prefill passes restart
        on that grid (default 4096; 512 is equal in every bit on the device): it clears the store (as
        /admin/clear_store, once no request is being served) and the grid changes with the clear; GET /stats
        "prefill_grid" shows the grid in force. POST /admin/model?park_rows=K[&park_short=S][&park_max_s=X]: rows
        for the short answers when the pass is crowded (ServeConfig.park_rows; 0: off), from the next decode pass on;
        GET /stats "park" shows the rule in force, "parks" / "parked_now" / "parked_s" what it did."""
        out = {}
        if "park_rows" in request.query:  # (host-side: any engine; the scheduler's, from its next decode pass on)
            q = request.query
            try:
                self.scheduler.set_park(
                    int(q["park_rows"]), int(q["park_short"]) if "park_short" in q else None,
                    float(q["park_max_s"]) if "park_max_s" in q else None,
                )  # fmt: skip
            except ValueError as error:
                return web.json_response({"error": f"park_rows=K[&park_short=S][&park_max_s=X]: {error}"}, status=400)
            k, short, max_s = self.scheduler._park_next or self.scheduler.park
            out["park_asked"] = dict(rows=k, short=short, max_s=max_s)
            if set(request.query) <= {"park_rows", "park_short", "park_max_s"}:
                return web.json_response(out)
        if "reasoning_split" in request.query:  # (host-side: any engine; from the next request on)
            self.reasoning_split = request.query["reasoning_split"] not in ("0", "false", "")
            out["reasoning_split"] = self.reasoning_split
            if set(request.query) == {"reasoning_split"}:
                return web.json_response(out)
        if "prefill_grid" in request.query:  # (host-side: any engine; the others are the device model's)
            try:
                self.scheduler.set_grid(int(request.query["prefill_grid"]))
            except ValueError as error:
                return web.json_response({"error": str(error)}, status=400)
            out["prefill_grid_asked"] = int(request.query["prefill_grid"])
            out["prefill_grid"] = self.scheduler.grid  # (in force now; the asked one from the store's clear on)
            if set(request.query) == {"prefill_grid"}:
                return web.json_response(out)
        dm = getattr(getattr(self.engine, "model", None), "dm", None)
        if dm is None:
            return web.json_response({"error": "no model on a device behind this server"}, status=400)
        for name in ("sync_before_read",):
            if name in request.query:
                setattr(dm, name, request.query[name] not in ("0", "false", ""))
            out[name] = getattr(dm, name, None)
        if "probe_every" in request.query:  # (BoardEngine's probes: the pass replayed behind every Nth pass)
            self.engine.probe_every = int(request.query["probe_every"])
            self.engine.probe_replays = int(request.query.get("probe_replays", self.engine.probe_replays))
        out["probe_every"] = getattr(self.engine, "probe_every", 0)
        if "spin_wait" in request.query:  # (serve/spin_wait.py; a new estimate from its first pass on)
            from models.experimental.hy4_preview.fused.serve.spin_wait import SpinWait

            if request.query["spin_wait"] in ("0", "false", ""):
                dm.spin = None
            else:  # (spin_share, spin_margin_ms, spin_probe_every, spin_at_once_ms: SpinWait's arguments)
                q, kw = request.query, {}
                if "spin_share" in q:
                    kw["share"] = float(q["spin_share"])
                if "spin_margin_ms" in q:
                    kw["margin_s"] = float(q["spin_margin_ms"]) / 1e3
                if "spin_probe_every" in q:
                    kw["probe_every"] = int(q["spin_probe_every"])
                if "spin_at_once_ms" in q:
                    kw["at_once_s"] = float(q["spin_at_once_ms"]) / 1e3
                if "spin_track" in q:  # (the spin follows the pass: SpinWait(track=True, aim_s=))
                    kw["track"] = q["spin_track"] not in ("0", "false", "")
                if "spin_aim_ms" in q:
                    kw["aim_s"] = float(q["spin_aim_ms"]) / 1e3
                dm.spin = SpinWait(**kw)
        out["spin_wait"] = dm.spin is not None
        if dm.spin is not None:
            out["spin"] = dict(
                share=dm.spin.share,
                margin_ms=1e3 * dm.spin.margin_s,
                probe_every=dm.spin.probe_every,
                at_once_ms=1e3 * dm.spin.AT_ONCE_S,
                track=dm.spin.track,
                aim_ms=1e3 * dm.spin.aim_s,
            )
        return web.json_response(out)

    async def metrics(self, request):
        s = self.stats()
        lines = []
        for name, value, kind in [
            ("requests_done_total", s["done"], "counter"), ("generation_tokens_total", s["tokens"], "counter"),
            ("prompt_tokens_total", s["prompt_tokens"], "counter"), ("prefill_tokens_total", s["prefill_tokens"], "counter"),
            ("prefill_passes_total", s["prefill_passes"], "counter"), ("decode_passes_total", s["decode_passes"], "counter"),
            ("decode_rows_served_total", s["rows_served"], "counter"), ("requests_waiting_kv", s["waiting_kv"], "gauge"),
            ("requests_waiting_prefill", s["waiting_prefill"], "gauge"), ("requests_waiting_row", s["waiting_row"], "gauge"),
            ("decode_rows_bound", s["rows_bound"], "gauge"), ("kv_used_tokens", s["kv_used_tokens"], "gauge"),
            ("kv_conversations", s["kv_conversations"], "gauge"), ("kv_evictions_total", s["store"]["evictions"], "counter"),
        ]:  # fmt: skip
            lines += [f"# TYPE hy4_serve_{name} {kind}", f"hy4_serve_{name} {value}"]
        return web.Response(text="\n".join(lines) + "\n", content_type="text/plain")

    async def _periodic(self):
        while True:
            await asyncio.sleep(10)
            if self.out:
                with open(self.out / "stats.jsonl", "a") as f:
                    f.write(json.dumps(self.stats()) + "\n")

    def app(self, own_thread: bool = True) -> web.Application:
        """own_thread: the scheduler's loop runs in a thread this app starts and stops; False: the caller runs it
        (``scheduler.run_here()`` in the thread that owns the device)."""
        app = web.Application(client_max_size=256 << 20)
        app.router.add_post("/v1/chat/completions", self.chat)
        app.router.add_get("/v1/models", self.models)
        app.router.add_get("/health", self.health)
        app.router.add_get("/stats", self.stats_json)
        app.router.add_post("/admin/block_max", self.block_max)
        app.router.add_post("/admin/clear_store", self.clear_store)
        app.router.add_post("/admin/policy", self.policy)
        app.router.add_post("/admin/model", self.model_switch)
        app.router.add_get("/metrics", self.metrics)

        async def on_start(app):
            self.loop = asyncio.get_running_loop()
            if own_thread:
                self.scheduler.start()
            app["periodic"] = asyncio.create_task(self._periodic())

        async def on_stop(app):
            app["periodic"].cancel()
            if own_thread:
                self.scheduler.stop()
            if self.out:
                (self.out / "stats_final.json").write_text(json.dumps(self.stats(), indent=1))

        app.on_startup.append(on_start)
        app.on_cleanup.append(on_stop)
        return app


def parse_value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--model-dir", default=os.environ.get("HY4_HF_MODEL", "/path/to/Hy4-preview"))
    ap.add_argument("--served-name", default="tencent/Hy4-preview")
    ap.add_argument("--config", help="JSON file with ServeConfig fields")
    ap.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE", help="override a ServeConfig field")
    ap.add_argument("--out", help="directory for config.json, requests.jsonl, stats.jsonl, stats_final.json")
    ap.add_argument("--dump-bodies", help="directory to write every request body to")
    ap.add_argument("--engine", default="emulated", choices=["emulated", "board"])
    ap.add_argument("--engine-arg", action="append", default=[], metavar="KEY=VALUE",
                    help="--engine board: keyword of BoardEngine.open / PrefillDecodeModel (JSON value)")  # fmt: skip
    args = ap.parse_args(argv)
    overrides = dict(kv.split("=", 1) for kv in args.set)
    cfg = ServeConfig.load(args.config, **{k: parse_value(v) for k, v in overrides.items()})
    out = Path(args.out) if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(cfg.to_json())
    dump = Path(args.dump_bodies) if args.dump_bodies else None
    if dump:
        dump.mkdir(parents=True, exist_ok=True)
    sys.setswitchinterval(0.001)  # the device thread must not wait long for the interpreter
    if args.engine == "board":
        return serve_board(args, cfg, out, dump)
    server = Server(cfg, args.model_dir, args.served_name, out, dump)
    print(f"hy4-serve: {args.host}:{args.port} policy {server.scheduler.policy.describe()} queue {cfg.queue} "
          f"rows {cfg.rows} decode pass {cfg.decode_pass_s * 1e3:g} ms kv {cfg.kv_tokens / 1e6:g} M tokens", flush=True)  # fmt: skip
    web.run_app(server.app(), host=args.host, port=args.port, print=None, handle_signals=True)


def serve_board(args, cfg: ServeConfig, out, dump) -> None:
    """The engine on the device, in the main thread from its build to its close."""
    import signal
    import threading

    from models.experimental.hy4_preview.fused.serve.board_engine import BoardEngine
    from models.experimental.hy4_preview.fused.serve.decode_server import HttpThread

    say = lambda text: print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} hy4-serve: {text}", flush=True)
    stopping = threading.Event()
    holder = {}

    def handle(signum, frame):  # (it runs between two bytecodes of the main thread: only an event and a thread)
        first = not stopping.is_set()
        stopping.set()

        def act():
            say(
                f"{signal.Signals(signum).name}: {'shutting down' if first else 'already shutting down, waiting for the device'}"
            )
            if first and "server" in holder:
                holder["server"].scheduler.request_stop()

        threading.Thread(target=act, name="signal", daemon=True).start()

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, handle)
    kwargs = {k: parse_value(v) for k, v in (kv.split("=", 1) for kv in args.engine_arg)}
    say(f"building the engine on the device: {kwargs}")
    t0 = time.perf_counter()
    engine = BoardEngine.open(**kwargs)
    http = None
    try:
        server = holder["server"] = Server(cfg, args.model_dir, args.served_name, out, dump, engine=engine)
        say(
            f"engine built in {time.perf_counter() - t0:.0f} s: pool {engine.pool_frames} frames "
            f"({engine.pool_frames * 8192} positions), workbench {engine.bench_frames} frames, the longest context "
            f"{server.scheduler.max_context} positions, rows {engine.rows}; policy {server.scheduler.policy.describe()} "
            f"queue {cfg.queue}; {args.host}:{args.port}"
        )
        if not stopping.is_set():
            http = HttpThread(server.app(own_thread=False), args.host, args.port)
            http.start()
            say("ready")
            server.scheduler.run_here()
            if server.scheduler.fatal is not None and not stopping.is_set():
                say("the device loop ended by itself; serving errors until SIGTERM")
                while not stopping.wait(1.0):
                    pass
        # the work area's books at the server's end (the host's allocator books; the loop has ended, this is the
        # device's thread): into stats_final.json and the log, before the device closes
        try:
            wa = server.scheduler.work_area = engine.work_area("shutdown")
            engine.model._work_area_at_close = True  # (said here: PrefillDecodeModel.close does not say it again)
            say(
                f"work area at shutdown: {wa['stack']['buffers']} DRAM buffers allocated since the stack's capture lie "
                f"where its replay writes; decode captures: "
                f"{'not recorded' if wa['decode_captures'] is None else wa['decode_captures']['buffers']}"
            )
        except Exception as error:  # (a report: never the reason the device is not closed)
            say(f"work area at shutdown: not read ({error!r})")
        if out:
            (out / "stats_final.json").write_text(json.dumps(server.stats(), indent=1))
    finally:
        if http is not None:
            http.stop()
        say("closing the device")
        engine.close()
        say("exit: device closed")


if __name__ == "__main__":
    main()
