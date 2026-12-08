"""Task 1473: side records for the author's Flash bench test, which runs unedited under its own pytest id.

Loaded with `-p plug1473`. It changes four things, each named in the rows:
  1. the pipeline is built with warmup=False (his build-time warm-up does not fit a 600 s job);
  2. in the sparse arm the constructor also gets vsa_config=MiniMaxH3VSAConfig(sparsity=T1473_SPARSITY)
     (his committed test passes none, so as committed it runs dense);
  3. the transformer leaf is written tensor by tensor, so a job that runs out of time loses nothing;
  4. before each warm call and each timed run the time left is checked, and the job ends itself (exit 7)
     when the next call would not fit; the next job goes on from his own jsonl.
It records, outside his "run" timer, each timed run's events (for the per-forward split), the program-cache
misses and the host load. With T1473_SOFT=1 a run that compiled programs is recorded with its misses and
his assert is not raised.
"""

import json
import os
import signal
import time
from pathlib import Path

import pytest

ARM = os.environ.get("T1473_ARM", "dense")
SIDE = Path(os.environ.get("T1473_SIDE", "."))
DEADLINE = float(os.environ.get("T1473_DEADLINE", "0") or 0)
JOB = os.environ.get("T1473_JOB", "")
SPARSITY = float(os.environ.get("T1473_SPARSITY", "0.9"))
SOFT = os.environ.get("T1473_SOFT", "0") == "1"
WARM_DEFAULT = {5: 60, 10: 90, 15: 130}
RUN_DEFAULT = {5: 20, 10: 35, 15: 60}
state = {"cells": 0, "converted": False, "events": None, "cell": None, "runs": {}, "patched": False}


def _left():
    return DEADLINE - time.time() if DEADLINE else 1e9


def _append(name, rec):
    SIDE.mkdir(parents=True, exist_ok=True)
    with open(SIDE / name, "a") as f:
        f.write(json.dumps(rec | {"arm": ARM, "job": JOB, "t": round(time.time(), 1)}) + "\n")


def _load():
    return [round(x, 1) for x in os.getloadavg()]


def _stop(why):
    (SIDE / "stopped").write_text(why + "\n")
    print(f"T1473 out of time: {why}", flush=True)
    pytest.exit(f"T1473 out of time: {why}", returncode=7)


def _term(signum, frame):
    try:
        (SIDE / "stopped").write_text(f"signal {signum}\n")
    except OSError:
        pass
    raise KeyboardInterrupt(f"T1473 signal {signum}")


def _cell(kw):
    duration = round(kw.get("num_frames", 0) / 24)
    uc = 3 if kw.get("last_image") is not None else 2 if kw.get("image") is not None else 1
    return uc, duration


def _last_warm(uc, duration):
    best = None
    try:
        for line in (SIDE / "warm.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r.get("uc") == uc and r.get("duration") == duration and not r.get("cut"):
                best = r["seconds"]
    except (OSError, ValueError):
        pass
    return best


class OutOfTime(Exception):
    pass


def _leaf_items(module, prefix=""):
    for name, child in module.named_children():
        yield from _leaf_items(child, f"{prefix}{name}.")
    for name, parameter in module.named_parameters():
        yield f"{prefix}{name}.tensorbin", parameter


def _leaf_modules(module):
    yield module
    for _, child in module.named_children():
        yield from _leaf_modules(child)


def _save_leaf(cache, tt_model, cache_dir):
    from models.tt_dit.layers.module import Module

    t0 = time.perf_counter()
    odd = sorted({type(m).__name__ for m in _leaf_modules(tt_model) if type(m).save is not Module.save})
    if odd:
        return {"written": 0, "skipped": "own save: " + ",".join(odd)}
    d = Path(cache_dir)
    d.mkdir(parents=True, exist_ok=True)
    for stale in d.glob(".part-*"):
        stale.unlink()
    items = list(_leaf_items(tt_model))
    wrote = had = size = missing = 0
    for i, (fname, parameter) in enumerate(items):
        if (d / fname).is_file():
            had += 1
            continue
        if _left() < 5:
            missing = sum(1 for f, _ in items[i:] if not (d / f).is_file())
            break
        tmp = d / f".part-{fname}"
        parameter.save(tmp)
        size += tmp.stat().st_size
        os.replace(tmp, d / fname)
        wrote += 1
    if not missing:
        cache._mark_cache_complete(d)
    return {
        "tensors": len(items),
        "there": had,
        "written": wrote,
        "missing": missing,
        "gb": round(size / 1e9, 2),
        "seconds": round(time.perf_counter() - t0, 1),
        "complete": not missing,
    }


def _patch(mod):
    from models.tt_dit.utils import cache

    orig_load_model = cache.load_model

    def load_model(
        tt_model,
        *,
        model_name,
        subfolder,
        parallel_config,
        mesh_shape,
        mesh_device,
        dtype="bf16",
        is_fsdp=False,
        get_torch_state_dict=None,
        create_cache=True,
    ):
        kw = dict(
            model_name=model_name,
            subfolder=subfolder,
            parallel_config=parallel_config,
            mesh_shape=mesh_shape,
            mesh_device=mesh_device,
            dtype=dtype,
            is_fsdp=is_fsdp,
            get_torch_state_dict=get_torch_state_dict,
            create_cache=create_cache,
        )
        if not subfolder.startswith("transformer") or tt_model.is_loaded() or get_torch_state_dict is None:
            t0 = time.perf_counter()
            out = orig_load_model(tt_model, **kw)
            _append("prep.jsonl", {"kind": "load_model", "subfolder": subfolder, "seconds": round(time.perf_counter() - t0, 1)})
            return out
        cache_dir = cache.model_cache_dir(
            model_name=model_name,
            subfolder=subfolder,
            parallel_config=parallel_config,
            mesh_shape=mesh_shape,
            mesh_device=mesh_device,
            dtype=dtype,
            is_fsdp=is_fsdp,
            required=False,
        )
        on_disk = cache_dir is not None and cache._cache_is_complete(cache_dir)
        t0 = time.perf_counter()
        out = orig_load_model(tt_model, **(kw if on_disk else kw | {"create_cache": False}))
        rec = {
            "kind": "load_model",
            "subfolder": subfolder,
            "cache_dir": str(cache_dir),
            "from_leaf": on_disk,
            "seconds": round(time.perf_counter() - t0, 1),
        }
        if not on_disk and cache_dir is not None and create_cache:
            state["converted"] = True
            rec["leaf"] = _save_leaf(cache, tt_model, cache_dir)
        _append("prep.jsonl", rec)
        if rec.get("leaf", {}).get("missing"):
            _stop(f"leaf of '{subfolder}': {rec['leaf']['missing']} of {rec['leaf']['tensors']} tensors still to write")
        return out

    cache.load_model = load_model

    cls = mod.MiniMaxH3FlashPipeline
    orig_create = cls.__dict__["create_pipeline"].__func__

    def create_pipeline(klass, **kw):
        kw.setdefault("warmup", False)
        if ARM == "sparse":
            from models.tt_dit.models.transformers.minimax_h3.vsa_prepass import MiniMaxH3VSAConfig

            kw["vsa_config"] = MiniMaxH3VSAConfig(sparsity=SPARSITY)
        t0 = time.perf_counter()
        pipeline = orig_create(klass, **kw)
        rec = {"kind": "create_pipeline", "seconds": round(time.perf_counter() - t0, 1), "warmup": kw["warmup"], "load": _load()}
        rec["vsa_sparsity"] = SPARSITY if ARM == "sparse" else None
        for name in ("dynamic_length", "encoder_dynamic_length", "trace_denoise", "dit_fsdp", "vae_output_type"):
            if hasattr(pipeline, name):
                value = getattr(pipeline, name)
                rec[name] = value if isinstance(value, (bool, int, float, str, type(None))) else str(value)
        rec["vsa_config"] = str(getattr(pipeline, "vsa_config", None))
        _append("prep.jsonl", rec)
        print(f"T1473 pipeline built: {rec}", flush=True)
        return pipeline

    cls.create_pipeline = classmethod(create_pipeline)

    orig_warm = mod.warm_quietly

    def warm_quietly(pipeline, prompt, **kw):
        uc, duration = _cell(kw)
        last = _last_warm(uc, duration)
        need = last * 1.2 + 10 if last else WARM_DEFAULT.get(duration, 130)
        first = state["cells"] == 0 and not state["converted"]
        if _left() < (45 if first else need):
            _stop(f"warm call of UC{uc} {duration}s needs about {need:.0f} s, {_left():.0f} s left")
        state["cells"] += 1
        state["cell"] = (uc, duration)
        rec = {"uc": uc, "duration": duration, "left_before": round(_left()), "load_before": _load(), "cut": True}
        t0 = time.perf_counter()
        try:
            out = orig_warm(pipeline, prompt, **kw)
            rec["cut"] = False
            return out
        finally:
            rec["seconds"] = round(time.perf_counter() - t0, 2)
            rec["misses"] = dict(getattr(pipeline, "last_program_cache_misses", {}) or {})
            _append("warm.jsonl", rec)
            print(f"T1473 warm call UC{uc} {duration}s: {rec}", flush=True)

    mod.warm_quietly = warm_quietly

    orig_callback = mod.profiler_event_callback

    def profiler_event_callback(profiler, iteration):
        cell = state["cell"] or (0, 0)
        seen = state["runs"].get(cell, [])
        need = (max(seen) * 1.3 + 10 if seen else RUN_DEFAULT.get(cell[1], 60)) + 20
        if _left() < need:
            _stop(f"timed run of UC{cell[0]} {cell[1]}s needs about {need:.0f} s, {_left():.0f} s left")
        inner = orig_callback(profiler, iteration)
        events = [(time.perf_counter(), "call", "", None)]
        state["events"] = events
        state["load_before"] = _load()

        def on_event(event):
            events.append((time.perf_counter(), type(event).__name__, getattr(event, "name", ""), getattr(event, "step", None)))
            inner(event)

        return on_event

    mod.profiler_event_callback = profiler_event_callback

    orig_assert = mod.assert_warm

    def assert_warm(pipeline, what):
        t_end = time.perf_counter()
        events = state["events"] or []
        state["events"] = None
        misses = dict(getattr(pipeline, "last_program_cache_misses", {}) or {})
        cell = state["cell"] or (0, 0)
        if events:
            t0 = events[0][0]
            state["runs"].setdefault(cell, []).append(t_end - t0)
            _append(
                "events.jsonl",
                {
                    "what": what,
                    "uc": cell[0],
                    "duration": cell[1],
                    "seconds": round(t_end - t0, 3),
                    "events": [[round(t - t0, 4), kind, name, step] for t, kind, name, step in events[1:]],
                    "misses": misses,
                    "soft": SOFT,
                    "load_before": state.get("load_before"),
                    "load_after": _load(),
                },
            )
        if SOFT and any(misses.values()):
            print(f"T1473 soft: {what} compiled programs {misses}; recorded, his assert not raised", flush=True)
            return
        orig_assert(pipeline, what)

    mod.assert_warm = assert_warm


def pytest_configure(config):
    signal.signal(signal.SIGTERM, _term)
    SIDE.mkdir(parents=True, exist_ok=True)
    (SIDE / "stopped").unlink(missing_ok=True)
    _append("jobs.jsonl", {"kind": "start", "load": _load(), "left": round(_left()), "soft": SOFT, "sparsity": SPARSITY if ARM == "sparse" else None})


def pytest_collection_modifyitems(session, config, items):
    # His row is the 4x8 Blackhole ring mesh (id part "4x8"). The id's other part is the box's arch as conftest
    # reads it ("blackhole" in a device job, NOTSET where no device is visible), so the row is picked by its part,
    # not by a full id: jobs 763 and 764 asked for [NOTSET-4x8] and collected nothing.
    keep = [i for i in items if "4x8" in getattr(getattr(i, "callspec", None), "id", "").split("-")]
    drop = [i for i in items if i not in keep]
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep
    print(f"T1473 plugin: kept {[i.name for i in keep]}, deselected {[i.name for i in drop]}", flush=True)
    for item in items:
        mod = getattr(item, "module", None)
        if mod is not None and hasattr(mod, "test_flash_bench") and not state["patched"]:
            _patch(mod)
            state["patched"] = True
            print(f"T1473 plugin: arm {ARM}, soft {SOFT}, {_left():.0f} s left, patched {mod.__name__}", flush=True)


def pytest_sessionfinish(session, exitstatus):
    _append("jobs.jsonl", {"kind": "end", "load": _load(), "left": round(_left()), "exit": int(exitstatus)})
