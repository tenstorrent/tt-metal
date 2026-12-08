"""Task 1486: plug1473.py of task 1473 (same behaviour, same T1473_* names in the environment and in its lines),
plus a guarded, read-only chip telemetry sampler (telem1500.py of task 1500, loaded from this file's folder).

With T1486_TELEM=1 the sampler starts once the pipeline is built and writes <side>/telem.<job>.jsonl. Each
pipeline call the plugin wraps gets a `render_start` row (phase `render:warm-<n>` or `render:timed-<n>`, n counted
in this job) and a `render_end` row (phase `idle`), both written outside his "run" timer and outside the plugin's
own timers. The sampler is stopped before the device closes, on every way out. Any telemetry failure prints one
line `T1486_TELEM off: <why>` and the test goes on. <side>/telem.suspect is on disk only while the sampler
attaches: a job that dies there leaves it, and author1486.sh then runs the next jobs without telemetry.

Side records for the author's Flash bench test, which runs unedited under its own pytest id.

Loaded with `-p plug1486`. It changes four things, each named in the rows:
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
TELEM_ON = os.environ.get("T1486_TELEM", "0") == "1"
telem = {"s": None, "open": None, "n": {"warm": 0, "timed": 0}}


def _left():
    return DEADLINE - time.time() if DEADLINE else 1e9


def _append(name, rec):
    SIDE.mkdir(parents=True, exist_ok=True)
    with open(SIDE / name, "a") as f:
        f.write(json.dumps(rec | {"arm": ARM, "job": JOB, "t": round(time.time(), 1)}) + "\n")


def _load():
    return [round(x, 1) for x in os.getloadavg()]


def _telem_start(mesh_device):
    """Start the sampler on the chips of the open mesh device. Never raises."""
    if not TELEM_ON or telem["s"] is not None:
        return
    flag = SIDE / "telem.suspect"
    try:
        import importlib.util

        path = Path(__file__).resolve().with_name("telem1500.py")
        spec = importlib.util.spec_from_file_location("telem1500", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        ids = [int(i) for i in mesh_device.get_device_ids()]
        out = SIDE / f"telem.{JOB or 'none'}.jsonl"
        flag.write_text(f"{JOB} attach\n")
        sampler = module.start(str(out), ids)
        flag.unlink(missing_ok=True)
        if not sampler.chips:
            print(f"T1486_TELEM off: attach: {sampler.off}", flush=True)
            return
        telem["s"] = sampler
        print(f"T1486_TELEM on: {len(sampler.chips)} chips, {out}", flush=True)
    except Exception as e:  # noqa: BLE001 - the test goes on without the sampler
        try:
            flag.unlink(missing_ok=True)
        except OSError:
            pass
        print(f"T1486_TELEM off: start: {e!r}", flush=True)


def _telem_off(why):
    s, telem["s"], telem["open"] = telem["s"], None, None
    print(f"T1486_TELEM off: {why}", flush=True)
    try:
        if s is not None:
            s.stop()
    except Exception:  # noqa: BLE001
        pass


def _telem_begin(kind, uc, duration):
    s = telem["s"]
    if s is None:
        return
    try:
        telem["n"][kind] += 1
        n = telem["n"][kind]
        clip = f"uc{uc}-{duration}s-{kind}-{n}"
        telem["open"] = clip
        s.mark("render_start", phase=f"render:{kind}-{n}", clip=clip, uc=uc, duration=duration, pc0=round(time.perf_counter(), 4))
    except Exception as e:  # noqa: BLE001
        _telem_off(f"mark: {e!r}")


def _telem_end(**kw):
    s, clip = telem["s"], telem["open"]
    if s is None or clip is None:
        return
    telem["open"] = None
    try:
        s.mark("render_end", phase="idle", clip=clip, **kw)
    except Exception as e:  # noqa: BLE001
        _telem_off(f"mark: {e!r}")


def _telem_stop(where):
    """Last sweep and end of the sampler's thread, before the device closes. Safe to call twice. Never raises."""
    s, telem["s"] = telem["s"], None
    if s is None:
        return
    try:
        if telem["open"] is not None:
            s.mark("render_end", phase="idle", clip=telem["open"], cut=True)
            telem["open"] = None
        ended = s.stop()
        print(f"T1486_TELEM stopped at {where}: {'sampler ended' if ended else 'sampler still running after 20 s'}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"T1486_TELEM off: stop at {where}: {e!r}", flush=True)


def _stop(why):
    (SIDE / "stopped").write_text(why + "\n")
    print(f"T1473 out of time: {why}", flush=True)
    _telem_stop("deadline stop")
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
        _telem_start(kw.get("mesh_device"))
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
        _telem_begin("warm", uc, duration)
        t0 = time.perf_counter()
        try:
            out = orig_warm(pipeline, prompt, **kw)
            rec["cut"] = False
            return out
        finally:
            rec["seconds"] = round(time.perf_counter() - t0, 2)
            _telem_end(what=f"UC{uc} {duration}s warm", call_s=rec["seconds"], cut=rec["cut"])
            rec["misses"] = dict(getattr(pipeline, "last_program_cache_misses", {}) or {})
            _append("warm.jsonl", rec)
            print(f"T1473 warm call UC{uc} {duration}s: {rec}", flush=True)

    mod.warm_quietly = warm_quietly

    # The `render_start` row of a timed run is written where his test makes its profiler, one line above his
    # "run" timer, so the row's file write is in no timer.
    orig_profiler = getattr(mod, "BenchmarkProfiler", None)
    if TELEM_ON and orig_profiler is not None:

        def benchmark_profiler(*a, **k):
            cell = state["cell"] or (0, 0)
            _telem_begin("timed", cell[0], cell[1])
            return orig_profiler(*a, **k)

        mod.BenchmarkProfiler = benchmark_profiler

    orig_callback = mod.profiler_event_callback

    def profiler_event_callback(profiler, iteration):
        cell = state["cell"] or (0, 0)
        seen = state["runs"].get(cell, [])
        need = (max(seen) * 1.3 + 10 if seen else RUN_DEFAULT.get(cell[1], 60)) + 20
        if _left() < need:
            _stop(f"timed run of UC{cell[0]} {cell[1]}s needs about {need:.0f} s, {_left():.0f} s left")
        if telem["s"] is not None and telem["open"] is None:
            _telem_begin("timed", cell[0], cell[1])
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
        _telem_end(what=what, call_s=round(t_end - events[0][0], 3) if events else None)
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


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    # The lines after the yield run when the test body has ended in any way (passed, failed, the plugin's exit 7,
    # a TERM turned into KeyboardInterrupt), and before the fixtures close the device.
    yield
    _telem_stop("test end")


def pytest_sessionfinish(session, exitstatus):
    _telem_stop("session end")
    _append("jobs.jsonl", {"kind": "end", "load": _load(), "left": round(_left()), "exit": int(exitstatus)})
