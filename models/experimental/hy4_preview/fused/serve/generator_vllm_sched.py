# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tencent/Hy4-preview behind ``vllm serve`` with the SERVING LOOP ITSELF deciding the device: a vLLM model class for
the Tenstorrent vLLM plugin that declares ``model_capabilities["schedules_device_steps"]``. Select it with

    TT_MODEL_CLASS_OVERRIDES="TTHYV4ForCausalLM=models.experimental.hy4_preview.fused.serve.generator_vllm_sched:HYV4ScheduledForCausalLM"

(``serve_vllm.sh`` with HY4_VLLM_CLASS=sched does).

Who owns what.
    vLLM            the HTTP side, the chat template and the tokenizer, the parsers, streaming, a request's stop
                    conditions (its limit, its stop tokens and strings, an abort) and its life cycle.
    this class      nothing of its own: it hands every request to ``scheduler.Scheduler`` (the object ``server.py``
                    runs: the store ``kv_store.manager.KvStore`` with its prefix index on the prefill grid, the
                    prefill queue, the rows, ``policy.py``'s choice between a prefill pass and a decode pass, the
                    layout of verify blocks, the park rule, the walk queued ahead) over ``board_engine.BoardEngine``,
                    and turns that loop ONE iteration per engine step (``Scheduler.turn``: at most one device pass).
    the plugin      one call an engine step: ``serve_step(arrivals, departures)`` -> the tokens every request got.

So the rules that decide which request prefills and which requests hold rows are not written a second time: the
same ``Scheduler`` and the same ``policy`` functions run under ``server.py``, under the simulator and here.

What differs from ``server.py`` and why.
    - A request's END is vLLM's. The loop still ends a request at its limit and at the model's end token (it then
      hands vLLM that token, which vLLM stops on); a stop vLLM alone knows (another stop token, a stop string, an
      abort) reaches the loop as a cancel at the next step: one pass late, as a client's cancel is in server.py.
    - What arrives while a pass runs waits in the engine's input queue until the step returns; the plugin hands
      this class a probe of that queue (``set_pending_input_probe``) and the loop does not queue a pass ahead past it
      (``Scheduler.pending``, asked where ``_incoming`` is).
    - vLLM's engine steps only while a request is live: an order from the admin port asks it for a step
      (``set_step_request``), in which the loop's turn carries the order out.
    - vLLM tokenises every prompt whole unless it is launched with ``--tokenizer-mode hy4_incremental``
      (vllm_renderer.py: the host's incremental tokenising inside vLLM's renderer; registered when vLLM imports this
      module). The store's chain is computed here, at admission, on the device's thread.

Environment (the launch's):
    HY4_VLLM_MODEL_ARGS   JSON: BoardEngine.open's arguments (PrefillDecodeModel's: layers, shared_layers,
                          check_every, draft_steps, shard_tables, prefill_grid, pool_frames ("auto"), ...; pass_clock,
                          sync_before_read, spin_wait). max_positions defaults to --max-model-len rounded up to frames.
    HY4_VLLM_SERVE        JSON: ServeConfig fields (policy, policy_k, max_wait_s, prefill_cap, queue, block_max,
                          block_rule, park_rows, park_short, park_max_s, ...). Defaults here: policy guard 256 / 7 s,
                          queue sjf (server.py's own default policy, prefill_first, is refused off the mock).
    HY4_VLLM_ADMIN_PORT   a second HTTP port in the engine's process with server.py's own handlers: GET /stats
                          (?work_area=1), /health, /metrics; POST /admin/policy, /admin/block_max, /admin/clear_store,
                          /admin/model (park_rows, prefill_grid, spin_wait, probe_every, ...). The drivers of the
                          server's checks read and set the same things there.
    HY4_VLLM_OUT          a directory: config.json, requests.jsonl (the loop's record of every request),
                          prefill_passes.log, stats.jsonl (every 10 s), stats_final.json.
    HY4_VLLM_MODEL        module:Class of the model factory (default PrefillDecodeModel; scripted_pool's stand-in
                          for proofs without a device).
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import threading
import time
from typing import NamedTuple

import numpy as np
from loguru import logger

from models.experimental.hy4_preview.fused.serve import vllm_renderer
from models.experimental.hy4_preview.fused.serve.generator_vllm import MODEL_ARGS_ENV, MODEL_ENV, mesh_fabric

# vLLM resolves the model class (and so imports this module) in its API server's process before it builds its
# renderer: the mode `--tokenizer-mode hy4_incremental` (vllm_renderer.py: the host's incremental tokenising) is
# registered here. Only where vLLM is the importer: the serving loop's own tests do not load vLLM for it.
if "vllm" in sys.modules:
    vllm_renderer.register()

DEFAULT_MODEL = "models.experimental.hy4_preview.fused.model.prefill_decode_model:PrefillDecodeModel"
SERVE_ENV, ADMIN_ENV, OUT_ENV = "HY4_VLLM_SERVE", "HY4_VLLM_ADMIN_PORT", "HY4_VLLM_OUT"
FRAME = 8192
# the serving form's choice between a prefill pass and a decode pass, unless HY4_VLLM_SERVE says another
SERVE_DEFAULTS = dict(policy="guard", policy_k=256, max_wait_s=7.0, queue="sjf", prefill_cap=8)


class _Wake(threading.Event):
    """The loop's wake event; ``on_set``: called when a thread OTHER than the one that made it sets it."""

    def __init__(self):
        super().__init__()
        self.owner, self.on_set = threading.get_ident(), None

    def set(self):
        super().set()
        on_set = self.on_set
        if on_set is not None and threading.get_ident() != self.owner:
            on_set()


class StepResult(NamedTuple):
    """What ``serve_step`` answers (the plugin's docs/MODEL_EXECUTION.md). tokens: request id -> the tokens the step
    committed for it, in order (several with verify blocks; no entry: none). cached_tokens: request id -> prompt
    tokens the store already held, once a request, when it is admitted. errors: request id -> why the loop ended it.
    idle: no device pass ran."""

    tokens: dict
    cached_tokens: dict
    errors: dict
    idle: bool


def on_mock() -> bool:
    return bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))


def mock_bench(mesh_device, layers: int, max_positions: int, level: int):
    """On the mock mesh PrefillDecodeModel builds no prefill stack and takes the workbench from its caller
    (``stores=``): two tensors of the stack's layout for one slot (serve/tests/test_board_engine.py mock_bench;
    level: 1 with the stack's MTP level, HY4_PROMPT_ENTRIES=1 on the draft form)."""
    from models.experimental.hy4_preview.fused.kv_store import device as kv_device
    from models.experimental.hy4_preview.fused.kv_store import frames as fr
    from models.experimental.hy4_preview.fused.projections import prepare as PP

    full = sum(PP.is_full(n) for n in range(layers))
    lat = fr.Kind("latent", layers + level, fr.LATENT.width, fr.LATENT.shard_bytes, fr.LATENT.row_stride)
    idx = fr.Kind("index", full + level, fr.INDEX.width, fr.INDEX.shard_bytes, 0)
    return tuple(
        kv_device.allocate(mesh_device, fr.Store(kind, 1, max_positions // FRAME).geometry, 1) for kind in (lat, idx)
    )


def eos_of(hf_config):
    """The model's end token as server.py's PromptEncoder reads it (generation_config.json); else the config's."""
    path = os.path.join(os.environ.get("HY4_HF_MODEL", ""), "generation_config.json")
    if os.path.isfile(path):
        eos = json.loads(open(path).read()).get("eos_token_id")
    else:
        eos = getattr(hf_config, "eos_token_id", None)
    return int(eos) if isinstance(eos, int) else None


class HYV4ScheduledForCausalLM:
    # Read by the plugin before the model is built (TTPlatform.check_and_update_config) and at run time.
    model_capabilities = {
        "schedules_device_steps": True,  # serve_step: the loop's own choice of every device pass
        "fabric_config": mesh_fabric(),  # (None: the plugin's hardware default)
    }

    def __init__(self, engine, cfg, eos_id=None, max_seq_len=None, out=None, admin_port=None):
        """engine: a BoardEngine (or any engine.Engine) that is built; cfg: the ServeConfig. The thread that calls
        this is the device's: every ``serve_step`` must come from it."""
        from models.experimental.hy4_preview.fused.serve.scheduler import Scheduler

        self.engine, self.cfg, self.eos_id = engine, cfg, eos_id
        self.out = out
        self._log = None
        if out is not None:
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, "config.json"), "w") as f:
                f.write(cfg.to_json())
            self._log = open(os.path.join(out, "requests.jsonl"), "a", buffering=1)
        self.sched = Scheduler(cfg, engine, eos_id=eos_id, on_done=self._done)
        self._wake = self.sched._wake = _Wake()  # (before any other thread has the scheduler: see set_step_request)
        if out is not None:  # (one line before every device call of a prefill pass: a hung pass is the last line)
            self.sched.pass_log = open(os.path.join(out, "prefill_passes.log"), "a", buffering=1)
        assert max_seq_len is None or int(max_seq_len) <= self.sched.max_context, (
            f"--max-model-len {max_seq_len}: a conversation holds {self.sched.max_context} positions"
        )
        self.model_capabilities = dict(type(self).model_capabilities)
        self._live = {}  # vLLM's request id -> the loop's Request, until it ends on either side
        self._tokens, self._errors, self._cached = {}, {}, {}
        self._new = []  # requests whose admission has not been reported (cached_tokens)
        # the steps: how many of each kind, the seconds inside serve_step beside the engine's calls, and the seconds
        # OUTSIDE it behind a step of each kind (vLLM and the plugin between two steps: what a pass waits for when
        # it is not queued ahead)
        self.steps = {"prefill": 0, "decode": 0, "idle": 0}
        self.outside_s = {"prefill": 0.0, "decode": 0.0, "idle": 0.0}
        self.inside_s = 0.0
        self.c = {"arrivals": 0, "departures": 0, "cancels": 0, "ended_by_loop": 0, "errors": 0, "prompt_tokens": 0}
        self._last = None  # (kind of the last step, when it returned)
        self._t0 = time.time()
        self._closed = False
        self.admin = None
        if admin_port:
            self.admin = Admin(self, int(admin_port))
            self.admin.start()

    # ---- construction ------------------------------------------------------------------------------------------
    @classmethod
    def initialize_vllm_model(
        cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, optimizations=None, **kwargs
    ):
        """The plugin's factory (loader.py): the engine on the mesh the PLUGIN opened and will close."""
        from models.experimental.hy4_preview.fused.serve.board_engine import BoardEngine
        from models.experimental.hy4_preview.fused.serve.config import ServeConfig

        assert tt_data_parallel == 1, f"one model on the whole mesh; tt_data_parallel={tt_data_parallel}"
        sys.setswitchinterval(0.001)  # (server.py: the device thread must not wait long for the interpreter)
        module, _, name = os.environ.get(MODEL_ENV, DEFAULT_MODEL).partition(":")
        factory = importlib.import_module(module)
        for part in name.split("."):
            factory = getattr(factory, part)
        args = json.loads(os.environ.get(MODEL_ARGS_ENV, "{}"))
        args.setdefault("max_positions", -(-int(max_seq_len) // FRAME) * FRAME)
        if on_mock() and MODEL_ENV not in os.environ:
            draft = args.get("draft_steps") is not None
            level = int(os.environ.get("HY4_PROMPT_ENTRIES", "0") == "1" and draft)
            args.setdefault("stores", mock_bench(mesh_device, int(args.get("layers", 78)), args["max_positions"], level))
            args["shared_layers"] = ()  # (the mock loads no shared expert tensors)
        serve = {**SERVE_DEFAULTS, **json.loads(os.environ.get(SERVE_ENV, "{}"))}
        cfg = ServeConfig.load(None, **serve)
        assert cfg.policy != "prefill_first" or on_mock() or MODEL_ENV in os.environ, (
            "policy prefill_first never runs on the board (a prefill-only phase without end)"
        )
        assert cfg.prefill_cap > 0, "every policy runs with the cap on consecutive prefill passes"
        t0 = time.perf_counter()
        engine = BoardEngine.on_mesh(mesh_device, factory, **args)
        model = engine.model
        logger.info(
            f"HY4_VLLM sched class: engine built in {time.perf_counter() - t0:.0f} s: pool {model.pool_frames} frames, "
            f"workbench {model.bench_frames} frames, {model.max_positions} positions a conversation, prefill grid "
            f"{engine.grid}, blocks up to {getattr(engine, 'max_block', 1)}, walk {engine.walk}; arguments "
            f"{ {k: v for k, v in args.items() if k != 'stores'} }"
        )
        self = cls(
            engine, cfg, eos_id=eos_of(hf_config), max_seq_len=max_seq_len, out=os.environ.get(OUT_ENV),
            admin_port=os.environ.get(ADMIN_ENV),
        )  # fmt: skip
        logger.info(
            f"HY4_VLLM sched class: the loop: {self.sched.policy.describe()}; queue {self.sched.queue}; blocks up to "
            f"{self.sched.block_max}, rule {cfg.block_rule}; park {self.sched.park}; the longest context "
            f"{self.sched.max_context}; requests at once {max_batch_size}; end token {self.eos_id}"
        )
        return self

    def set_pending_input_probe(self, probe) -> None:
        """The plugin's probe of the engine's input queue: the loop queues no pass ahead past what waits there."""
        self.sched.pending = probe

    def set_step_request(self, request_step) -> None:
        """The plugin's ``request_step``: vLLM's engine steps only while a request is live, and an order another
        thread gives the loop (the admin port: clear the store, a policy, the park rule, the work area's books) is
        carried out by the loop's turn, on the device's thread. Whoever wakes the loop from another thread
        (Scheduler._wake.set(): every such order does) therefore also asks the engine for a step."""
        self._wake.on_set = request_step

    # ---- the step ----------------------------------------------------------------------------------------------
    def serve_step(self, arrivals, departures) -> StepResult:
        """One engine step. arrivals: requests the loop has not seen (request_id, prompt_token_ids, max_tokens,
        eos_token_id: the token vLLM ends the request on, None: none). departures: ids of requests vLLM ended since
        the last step (some of them the loop ended itself). The loop's turn: at most ONE device pass."""
        from models.experimental.hy4_preview.fused.serve import policy as pol
        from models.experimental.hy4_preview.fused.serve.scheduler import Request

        t_in = time.perf_counter()
        if self._last is not None:
            self.outside_s[self._last[0]] += t_in - self._last[1]
        sched = self.sched
        for rid in departures:
            self.c["departures"] += 1
            req = self._live.pop(rid, None)
            if req is not None:  # (vLLM ended it and the loop has not: a stop of vLLM's own, an abort)
                self.c["cancels"] += 1
                sched.cancel(req)
        t_wall = round(time.time(), 6) if arrivals else 0.0
        for a in arrivals:
            # the loop ends a request on the model's end token only where vLLM ends it on the same token
            own_eos = self.eos_id is not None and a.eos_token_id == self.eos_id
            # (the record's host part: vLLM's id of the request and three wall-clock times: when it reached the loop,
            # when the loop was ready to submit it (its ids as an array), and, set by the emitter, when its first
            # token left the loop: what the path through vLLM costs on either side of the loop)
            host = {"vllm_id": a.request_id, "arrived": t_wall}
            ids = np.asarray(a.prompt_token_ids, dtype=np.int32)
            host["submitted"] = round(time.time(), 6)
            req = Request(ids, int(a.max_tokens), self._emitter(a.request_id, host), ignore_eos=not own_eos, host=host)
            self._live[a.request_id] = req
            self._new.append((a.request_id, req))
            self.c["arrivals"] += 1
            self.c["prompt_tokens"] += len(ids)
            sched.submit(req)
        busy0 = sum(self.engine.busy_s.values())
        try:
            what = sched.turn()
        except Exception:  # (the loop said why and ended its requests with an error: server.py's "fatal")
            logger.exception("HY4_VLLM sched class: the device loop ended by itself; serving errors until SIGTERM")
            what = pol.IDLE
        if self._new:  # (admitted: what the store held of the prompt)
            still = []
            for rid, req in self._new:
                if req.t_admit is not None:
                    self._cached[rid] = int(req.restart)
                elif req.state != "done":
                    still.append((rid, req))
            self._new = still
        tokens, self._tokens = self._tokens, {}
        cached, self._cached = self._cached, {}
        errors, self._errors = self._errors, {}
        kind = what if what in self.steps else "idle"
        self.steps[kind] += 1
        t_out = time.perf_counter()
        self.inside_s += (t_out - t_in) - (sum(self.engine.busy_s.values()) - busy0)
        self._last = (kind, t_out)
        return StepResult(tokens, cached, errors, what == pol.IDLE)

    def _emitter(self, rid, host):
        def emit(tok, finish):
            if tok is not None:
                if "first" not in host:
                    host["first"] = round(time.time(), 6)
                self._tokens.setdefault(rid, []).append(int(tok))
                return
            # the loop ended the request: at its limit (vLLM counts the same tokens and ends it there), on the end
            # token (handed on: vLLM stops on it), by vLLM's own cancel, or with an error
            if self._live.pop(rid, None) is not None:
                self.c["ended_by_loop"] += 1
            if finish == "stop":
                self._tokens.setdefault(rid, []).append(int(self.eos_id))
            elif finish.startswith("error"):
                self.c["errors"] += 1
                self._errors[rid] = finish

        return emit

    def _done(self, record: dict) -> None:
        if self._log is not None:
            self._log.write(json.dumps(record) + "\n")

    # ---- what the server's drivers read ------------------------------------------------------------------------
    def stats(self) -> dict:
        s = self.sched.stats()
        n = {k: max(1, v) for k, v in self.steps.items()}
        s["vllm"] = dict(
            self.c, steps=dict(self.steps), live=len(self._live),
            outside_s={k: round(v, 6) for k, v in self.outside_s.items()},
            # ms a step that vLLM and the plugin take between two steps, behind a step of each kind
            outside_ms_a_step={k: round(1e3 * self.outside_s[k] / n[k], 4) for k in self.steps},
            # ms a step this class and the loop take beside the engine's calls
            inside_ms_a_step=round(1e3 * self.inside_s / max(1, sum(self.steps.values())), 4),
            pending_probe=self.sched.pending is not None,
        )  # fmt: skip
        s["time"] = time.time()
        return s

    # ---- shutdown ----------------------------------------------------------------------------------------------
    def release_persistent_capture(self):
        """TTModelRunner.shutdown, while the mesh is open, on the device's thread: no pass stays queued ahead, the
        work area's books and the last stats written, the model's traces and its registry released (the mesh
        itself is the plugin's to close: the model did not open it)."""
        if self._closed:
            return
        self._closed = True
        self.sched.rest()
        try:
            if getattr(self.engine, "work_area", None) is not None and self.sched.work_area is not None:
                wa = self.sched.work_area = self.engine.work_area("shutdown")
                self.engine.model._work_area_at_close = True
                logger.info(
                    f"HY4_VLLM sched class: work area at shutdown: {wa['stack']['buffers']} DRAM buffers allocated "
                    f"since the stack's capture lie where its replay writes; decode captures: "
                    f"{'not recorded' if wa['decode_captures'] is None else wa['decode_captures']['buffers']}"
                )
        except Exception as error:  # (a report: never the reason the device is not released)
            logger.info(f"HY4_VLLM sched class: work area at shutdown: not read ({error!r})")
        final = self.stats()
        if self.out is not None:
            with open(os.path.join(self.out, "stats_final.json"), "w") as f:
                f.write(json.dumps(final, indent=1))
        logger.info(f"HY4_VLLM sched class at shutdown: {json.dumps({k: final[k] for k in ('vllm', 'engine_count', 'decode_passes', 'prefill_passes', 'tokens', 'parks') if k in final})}")
        if self.admin is not None:
            self.admin.stop()
        logger.info("HY4_VLLM sched class: releasing the model")
        self.engine.close()
        logger.info("HY4_VLLM sched class: the model is released")


class Admin:
    """server.py's own handlers for what is not a completion (GET /stats, /health, /metrics; POST /admin/policy,
    /admin/block_max, /admin/clear_store, /admin/model) on a port of the engine's process: the class's scheduler and
    engine behind ``server.Server``'s methods, nothing rewritten."""

    def __init__(self, owner: HYV4ScheduledForCausalLM, port: int, host: str = "127.0.0.1"):
        from aiohttp import web

        from models.experimental.hy4_preview.fused.serve.decode_server import HttpThread
        from models.experimental.hy4_preview.fused.serve.server import Server

        class Front(Server):
            def __init__(front):  # (no encoder, no engine of its own: the owner's)
                front.cfg, front.scheduler, front.engine = owner.cfg, owner.sched, owner.engine
                front.out = owner.out
                front.reasoning_split = False  # (vLLM's parsers decide it: --reasoning-parser)

            def stats(front) -> dict:
                return owner.stats()

        self.front = front = Front()
        self.owner = owner
        app = web.Application()
        app.router.add_get("/health", front.health)
        app.router.add_get("/stats", front.stats_json)
        app.router.add_get("/metrics", self._metrics)
        app.router.add_post("/admin/block_max", front.block_max)
        app.router.add_post("/admin/clear_store", front.clear_store)
        app.router.add_post("/admin/policy", front.policy)
        app.router.add_post("/admin/model", front.model_switch)
        app.on_startup.append(self._on_start)
        app.on_cleanup.append(self._on_stop)
        self.http = HttpThread(app, host, port)
        self.port = port

    async def _metrics(self, request):
        return await self.front.metrics(request)

    async def _on_start(self, app):
        import asyncio

        app["periodic"] = asyncio.create_task(self._periodic())

    async def _on_stop(self, app):
        app["periodic"].cancel()

    async def _periodic(self):
        import asyncio

        while True:
            await asyncio.sleep(10)
            if self.owner.out:
                with open(os.path.join(self.owner.out, "stats.jsonl"), "a") as f:
                    f.write(json.dumps(self.owner.stats()) + "\n")

    def start(self) -> None:
        self.http.start()
        logger.info(f"HY4_VLLM sched class: /stats and /admin on 127.0.0.1:{self.port}")

    def stop(self) -> None:
        self.http.stop()
