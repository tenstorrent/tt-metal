# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Math arena: ask one math question, watch four Qwen3-1.7B variants answer it side by side.

Base, SFT 40, SFT 40 + GRPO 300 and Qwen3-1.7B, all served with tt-transformers (see engine.py).

    python server.py --config configs/p150.yaml       # one Blackhole p150
    python server.py --config configs/quietbox.yaml   # Blackhole QuietBox, one process per chip
    python server.py --config configs/2x_p150_unconnected.yaml   # two unconnected p150s, one process each
    python server.py --config configs/loudbox.yaml    # Blackhole LoudBox, two copies: two questions at a time

then open http://<host>:8000.
"""

import argparse
import asyncio
import json
import functools
import math
import multiprocessing as mp
import os
import random
import threading
import uuid
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
MAX_TEMPERATURE = 2.0  # the top of the page's slider
MAX_TOP_K = 1000

# (HF dataset, split, question column, answer column). gsm-hard has only a train split.
PROBLEM_SETS = {
    "gsm8k": ("MU-NLPC/Calc-gsm8k", "test", "question", "result"),
    "gsm-hard": ("reasoning-machines/gsm-hard", "train", "input", "target"),
}


@functools.lru_cache(maxsize=None)
def _problem_set(name):
    from datasets import load_dataset

    repo, split, question, answer = PROBLEM_SETS[name]
    ds = load_dataset(repo, split=split)
    return [(row[question], str(row[answer])) for row in ds]


def load_config(args):
    """Returns (models, engines, sampling). Each engine is one process: its devices, mesh, and the models it serves.
    Engines with the same `replica` (default 0) together serve every model once, and answer one question at a time."""
    cfg = yaml.safe_load(Path(args.config).read_text())
    models_cfg = yaml.safe_load(Path(args.models).read_text())
    models, sampling = models_cfg["models"], models_cfg["sampling"]
    by_id = {m["id"]: m for m in models}
    shared = {k: v for k, v in cfg.items() if k != "engines"}
    shared.update(
        {k: getattr(args, k) for k in ("weight_cache", "calc_max_tokens", "calc_max_turns", "chat_max_tokens")}
    )
    engines, placed = [], {}
    for i, e in enumerate(cfg["engines"]):
        e = {**shared, "replica": 0, **e, "index": i}
        e["torch_threads"] = max(1, len(os.sched_getaffinity(0)) // len(cfg["engines"]))
        num_devices = e["mesh_shape"][0] * e["mesh_shape"][1]
        for mid, dev in e["placement"].items():
            if mid not in by_id:
                raise ValueError(f"{args.config}: engine {i} places unknown model {mid!r}")
            if not 0 <= dev < num_devices:
                raise ValueError(f"{args.config}: engine {i} places {mid!r} on device {dev}, outside {e['mesh_shape']}")
        e["models"] = [by_id[mid] for mid in e["placement"]]
        placed.setdefault(e["replica"], []).extend(e["placement"])
        engines.append(e)
    if sorted(placed) != list(range(len(placed))):
        raise ValueError(f"{args.config}: replicas must be 0..n-1, got {sorted(placed)}")
    for r, ids in placed.items():
        if sorted(ids) != sorted(by_id):
            raise ValueError(f"{args.config}: replica {r} must place every model exactly once, got {ids}")
    return models, engines, sampling


def create_app(models, engines, sampling):
    from fastapi import FastAPI, Query, Request
    from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

    from engine import engine_main

    states = ["starting"] * len(engines)
    listeners = {}  # job_id -> (loop, asyncio.Queue)

    def pump(out_q):
        while True:
            job_id, mid, kind, data = out_q.get()
            if kind == "status":  # mid is the engine index here
                states[mid] = data["state"]
                continue
            target = listeners.get(job_id)
            if target:
                loop, q = target
                loop.call_soon_threadsafe(q.put_nowait, (mid, kind, data))

    ctx = mp.get_context("spawn")
    chips = [e["mesh_shape"][0] * e["mesh_shape"][1] for e in engines]
    num_chips = sum(chips)
    replicas = [
        {"cancel": ctx.Event(), "engines": [], "engine_of": {}, "device_of": {}}
        for _ in range(max(e["replica"] for e in engines) + 1)
    ]
    procs = []
    for e in engines:
        r = replicas[e["replica"]]
        in_q, out_q = ctx.Queue(), ctx.Queue()  # a killed engine can break its own out_q, not the others'
        proc = ctx.Process(target=engine_main, args=(e, in_q, out_q, r["cancel"]), daemon=True)
        proc.start()
        procs.append((proc, in_q))
        threading.Thread(target=pump, args=(out_q,), daemon=True).start()
        r["engines"].append(e["index"])
        for mid, dev in e["placement"].items():
            r["engine_of"][mid] = e["index"]
            r["device_of"][mid] = sum(chips[: e["index"]]) + dev  # chip number across all engines
    model_ids = [m["id"] for m in models]

    app = FastAPI()
    free = list(range(len(replicas)))  # every model runs at batch 1: one question per replica
    waiting = []  # job ids, first come first served
    background = set()

    @app.get("/api/problem")
    def api_problem(name: str = Query("gsm8k", alias="set")):
        """A random problem from one of PROBLEM_SETS, with its answer."""
        if name not in PROBLEM_SETS:
            return JSONResponse({"error": f"unknown set {name!r}, one of {list(PROBLEM_SETS)}"}, status_code=400)
        try:
            problems = _problem_set(name)
        except Exception as exc:
            return JSONResponse({"error": f"could not load {name}: {exc}"}, status_code=500)
        index = random.randrange(len(problems))
        question, answer = problems[index]
        return JSONResponse({"set": name, "index": index, "question": question, "answer": answer})

    @app.get("/")
    def index():
        return FileResponse(HERE / "index.html")

    @app.get("/api/models")
    def api_models():
        for i, (proc, _) in enumerate(procs):
            if not proc.is_alive():
                states[i] = "stopped, see the server log"
        if all(st == "ready" for st in states):
            engine_state = "ready"
        else:
            engine_state = "; ".join(f"engine {i}: {st}" if len(states) > 1 else st for i, st in enumerate(states))
        return JSONResponse(
            {
                "engine": engine_state,
                "device": f"tt-transformers · {num_chips} Blackhole chip{'s' if num_chips > 1 else ''}"
                f"{f' · {len(engines)} processes' if len(engines) > 1 else ''}"
                f"{f' · {len(replicas)} copies' if len(replicas) > 1 else ''} · {engines[0]['precision']}",
                "models": [
                    {k: m[k] for k in ("id", "label", "tag", "repo", "mode", "pass1")}
                    | {"device": replicas[0]["device_of"][m["id"]]}
                    for m in models
                ],
                "sampling": sampling | {"max_temperature": MAX_TEMPERATURE},
            }
        )

    def request_sampling(body):
        """The sampling of one question, the same for every model. The page sends temperature (0 is greedy),
        top_k (0 is off) and top_p (1 is off); a missing or bad value takes the config's. The older `greedy`
        flag still works."""

        def number(key, cast, lo, hi):
            try:
                value = cast(body.get(key, sampling[key]))
            except (TypeError, ValueError, OverflowError):
                return sampling[key]
            return min(max(value, lo), hi) if math.isfinite(value) else sampling[key]

        out = {
            "temperature": number("temperature", float, 0.0, MAX_TEMPERATURE),
            "top_k": number("top_k", int, 0, MAX_TOP_K),
            "top_p": number("top_p", float, 0.01, 1.0),
        }
        if body.get("greedy"):
            out["temperature"] = 0.0
        return out

    @app.post("/api/solve")
    async def solve(request: Request):
        body = await request.json()
        job = {
            "job_id": uuid.uuid4().hex,
            "question": str(body.get("question", "")).strip()[:4000],
            "sampling": request_sampling(body),
            "thinking": bool(body.get("thinking", True)),
        }

        async def stream():
            q = asyncio.Queue()
            waiting.append(job["job_id"])
            position = None
            try:
                while waiting[0] != job["job_id"] or not free:
                    if waiting.index(job["job_id"]) + 1 != position:
                        position = waiting.index(job["job_id"]) + 1
                        yield f"data: {json.dumps({'kind': 'queued', 'data': {'position': position}})}\n\n"
                    await asyncio.sleep(0.25)
                replica = replicas[free.pop(0)]
            finally:
                waiting.remove(job["job_id"])
            listeners[job["job_id"]] = (asyncio.get_running_loop(), q)
            replica["cancel"].clear()
            for i in replica["engines"]:
                procs[i][1].put(job)
            remaining, stopped = set(model_ids), set()

            async def next_event():
                """The next event of this question. The models of an engine that stopped get error and done."""
                while True:
                    try:
                        return await asyncio.wait_for(q.get(), timeout=1)
                    except asyncio.TimeoutError:
                        for mid in remaining - stopped:
                            if not procs[replica["engine_of"][mid]][0].is_alive():
                                stopped.add(mid)
                                q.put_nowait((mid, "error", "the engine process stopped, see the server log"))
                                q.put_nowait((mid, "done", {"stop": "error"}))

            async def drain():  # wait for every model to finish before the next question starts
                try:
                    while remaining:
                        mid, kind, _ = await next_event()
                        if kind == "done":
                            remaining.discard(mid)
                finally:
                    listeners.pop(job["job_id"], None)
                    free.append(replicas.index(replica))

            try:
                yield f"data: {json.dumps({'kind': 'start', 'data': {'devices': replica['device_of']}})}\n\n"
                while remaining:
                    mid, kind, data = await next_event()
                    if kind == "done":
                        remaining.discard(mid)
                    yield f"data: {json.dumps({'model': mid, 'kind': kind, 'data': data})}\n\n"
            finally:
                if remaining:  # the client went away
                    replica["cancel"].set()
                task = asyncio.get_event_loop().create_task(drain())
                background.add(task)
                task.add_done_callback(background.discard)

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        )

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "configs/p150.yaml"), help="hardware config")
    ap.add_argument("--models", default=str(HERE / "configs/models.yaml"))
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument(
        "--weight-cache", default=str(Path.home() / ".cache/math_arena"), help="converted weights, one dir per model"
    )
    ap.add_argument("--calc-max-tokens", type=int, default=4096, help="generated tokens over all turns")
    ap.add_argument("--calc-max-turns", type=int, default=16)
    ap.add_argument("--chat-max-tokens", type=int, default=4096)
    args = ap.parse_args()

    import uvicorn

    uvicorn.run(create_app(*load_config(args)), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
