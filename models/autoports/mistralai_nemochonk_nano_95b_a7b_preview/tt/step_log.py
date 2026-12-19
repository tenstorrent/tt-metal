"""Opt-in host timeline of the served adapter (no ttnn import; no device syncs added).

NEMOCHONK_STEP_LOG=path.jsonl: one record per adapter call the plugin makes (decode_forward, sample_deferred_decode,
read_decode_output, process_decode_output_host, prefill_forward, sample_deferred_prefill): perf_counter_ns at entry and
exit, the reload flags, active decode rows, the decode bucket, and the generator's counters (trace re-captures and
their ms, page-table / token / position uploads, program cache entries = compiles); prefill records carry each row's
start and end; the two warm-up calls are timed. Buffered, flushed every 256 records or 0.5 s and at exit.
tools/served_timeline.py reads it with served_bench.py --rows-out.

NEMOCHONK_CPROFILE=path.pstats: cProfile of the thread that calls the adapter, running while the file path + ".on"
exists (checked at each decode_forward). The job script touches it around one wave, so the timed waves run unprofiled.
"""
from __future__ import annotations

import atexit
import cProfile
import functools
import json
import os
import time

KEYS = ("reload_inputs", "reload_page_table", "reload_sampling_params", "reset_sampling_state", "read_from_device",
        "defer_device_sampling", "async_read", "is_tokens", "enable_trace")
COUNTERS = ("trace_recaptures", "trace_recapture_ms", "page_table_refreshes", "token_refreshes", "position_refreshes",
            "decode_steps")


def _rows(v):
    try:
        import torch

        t = torch.as_tensor(v).reshape(-1)
        return int((t >= 0).sum()), int(t.numel())
    except Exception:
        return None, None


class StepLog:
    def __init__(self, adapter, path, prof_path=None):
        self.a = adapter
        self.f = open(path, "a", buffering=1 << 20)
        self.buf = []
        self.prof_path = prof_path
        self.prof = None
        self.prof_n = 0
        self.last_flush = time.perf_counter_ns()
        atexit.register(self.close)

    def _counters(self):
        gen = getattr(self.a, "gen", None)
        st = getattr(gen, "stats", None) or {}
        c = {k: int(st.get(k, 0)) for k in COUNTERS}
        f = getattr(getattr(gen, "mesh", None), "num_program_cache_entries", None)
        c["programs"] = int(f()) if callable(f) else 0  # new program cache entries = compiles
        return c

    def _profile_toggle(self):
        on = os.path.exists(self.prof_path + ".on")
        if on and self.prof is None:
            self.prof = cProfile.Profile()
            self.prof.enable()
        elif not on and self.prof is not None:
            self.prof.disable()
            self.prof.dump_stats(self.prof_path)
            self.prof = None
        if self.prof is not None:
            self.prof_n += 1

    def wrap_gen_prefill(self):
        """gen.prefill(tokens, starts, ends, slots, ...): the rows as run, after prefix-cache clipping."""
        gen = getattr(self.a, "gen", None)
        fn = getattr(gen, "prefill", None)
        if not callable(fn):
            return

        @functools.wraps(fn)
        def call(tokens, starts, ends, slots, *args, **kwargs):
            t0 = time.perf_counter_ns()
            c0 = self._counters()
            try:
                return fn(tokens, starts, ends, slots, *args, **kwargs)
            finally:
                c1 = self._counters()
                rec = {"f": "gen.prefill", "t0": t0, "t1": time.perf_counter_ns(),
                       "starts": [int(x) for x in starts], "ends": [int(x) for x in ends], "slots": [int(x) for x in slots]}
                d = {k: c1[k] - c0[k] for k in c1 if c1[k] != c0.get(k)}
                if d:
                    rec["d"] = d
                self.buf.append(rec)

        gen.prefill = call

    def wrap(self, name):
        fn = getattr(self.a, name)

        @functools.wraps(fn)
        def call(*args, **kwargs):
            if name == "decode_forward" and self.prof_path:
                self._profile_toggle()
            t0 = time.perf_counter_ns()
            c0 = self._counters()
            try:
                return fn(*args, **kwargs)
            finally:
                t1 = time.perf_counter_ns()
                c1 = self._counters()
                rec = {"f": name, "t0": t0, "t1": t1}
                rec.update({k: bool(kwargs[k]) for k in KEYS if k in kwargs})
                if name == "decode_forward":
                    pos = kwargs.get("start_pos", args[1] if len(args) > 1 else None)
                    rec["active"], rec["rows"] = _rows(pos)
                    rec["bucket"] = getattr(getattr(self.a, "gen", None), "bucket", None)
                elif name == "prefill_forward":
                    lens = kwargs.get("prompt_lens", args[2] if len(args) > 2 else None)
                    st = kwargs.get("start_pos", args[1] if len(args) > 1 else None)
                    try:
                        import torch

                        n = int(args[0].shape[0]) if args and hasattr(args[0], "shape") else len(lens)
                        ends = [int(x) for x in torch.as_tensor(lens).reshape(-1)[:n]]
                        starts = [int(x) for x in torch.as_tensor(st).reshape(-1)[:n]] if st is not None else [0] * n
                        rec["prefill_rows"] = n
                        rec["prefill_tokens"] = int(sum(e - b for b, e in zip(starts, ends)))
                        rec["starts"], rec["ends"] = starts, ends  # the adapter's view, before prefix-cache clipping
                    except Exception:
                        pass
                elif name.startswith("warmup"):
                    rec["programs"] = c1["programs"]
                d = {k: c1[k] - c0[k] for k in c1 if c1[k] != c0.get(k)}
                if d:
                    rec["d"] = d
                if self.prof is not None:
                    rec["prof"] = 1
                self.buf.append(rec)
                if len(self.buf) >= 256 or t1 - self.last_flush > 500_000_000:  # the engine may die without atexit
                    self.flush()
                    self.last_flush = t1

        setattr(self.a, name, call)

    def flush(self):
        if self.buf:
            self.f.write("".join(json.dumps(r) + "\n" for r in self.buf))
            self.f.flush()
            self.buf = []

    def close(self):
        if self.prof is not None:
            self.prof.disable()
            self.prof.dump_stats(self.prof_path)
            self.prof = None
        self.flush()


def install(adapter):
    path = os.environ.get("NEMOCHONK_STEP_LOG")
    if not path:
        return None
    log = StepLog(adapter, path, os.environ.get("NEMOCHONK_CPROFILE"))
    for name in ("decode_forward", "sample_deferred_decode", "read_decode_output", "process_decode_output_host",
                 "prefill_forward", "sample_deferred_prefill", "warmup_model_prefill", "warmup_model_decode"):
        if callable(getattr(adapter, name, None)):
            log.wrap(name)
    log.wrap_gen_prefill()
    adapter._step_log = log
    return log
