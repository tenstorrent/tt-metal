"""Opt-in host timeline of the served adapter (no ttnn import; no device syncs added).

NEMOCHONK_STEP_LOG=path.jsonl: one record per adapter call the plugin makes (decode_forward, sample_deferred_decode,
read_decode_output, process_decode_output_host, prefill_forward, sample_deferred_prefill): perf_counter_ns at entry and
exit, the reload flags, active decode rows, the decode bucket, and the generator's counters (trace re-captures and
their ms, page-table / token / position uploads). Buffered, flushed every 256 records or 0.5 s and at exit.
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
        st = getattr(getattr(self.a, "gen", None), "stats", None) or {}
        return {k: int(st.get(k, 0)) for k in COUNTERS}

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
                    try:
                        rec["prefill_rows"] = len(lens)
                        rec["prefill_tokens"] = int(sum(int(x) for x in lens))
                    except Exception:
                        pass
                d = {k: c1[k] - c0[k] for k in COUNTERS if c1[k] != c0[k]}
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
                 "prefill_forward", "sample_deferred_prefill"):
        if callable(getattr(adapter, name, None)):
            log.wrap(name)
    adapter._step_log = log
    return log
