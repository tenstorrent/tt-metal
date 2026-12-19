"""Opt-in DRAM accounting of the served path (NEMOCHONK_MEM_LOG=1; tools: serving/served_mem.sh).

Logs the DRAM allocator view (per bank: allocated, free, largest free block; the mesh allocates in lockstep, every
DRAM bank of every chip alike) at the adapter's lifecycle points, and the PEAK over every ttnn op of a phase (a post-op
hook reads the view after each op: inputs and output live, so the max is the phase's high-water mark):
  weights loaded | after KV pool (model.allocate_caches) | after decode build (DecodeSteps) | after allocate_kv_cache
  (+ prefix snapshot pool) | warm-up prefill phases (buckets, continuations, each warm_p0_shapes chunk length) |
  after decode traces | first prefill_forward | first decode_forward.
Lines: "[nemochonk] mem <label>: ..." (MB = 2**20 B)."""
import os
import time

import ttnn

MB = 2**20


def view(mesh):
    v = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    return (int(v.num_banks), int(v.total_bytes_per_bank), int(v.total_bytes_allocated_per_bank),
            int(v.total_bytes_free_per_bank), int(v.largest_contiguous_bytes_free_per_bank))


def fmt(v):
    nb, tot, al, fr, lg = v
    return (f"per bank alloc {al / MB:.1f} free {fr / MB:.1f} largest free {lg / MB:.1f} of {tot / MB:.1f} MB "
            f"({nb} banks; per chip free {fr * nb / 2**30:.3f} GiB, largest interleaved {lg * nb / 2**30:.3f} GiB)")


def log(mesh, label):
    print(f"[nemochonk] mem {label}: {fmt(view(mesh))}", flush=True)


class Peak:
    """Context: max allocated / min largest free over every ttnn op inside, with the op at the max."""

    def __init__(self, mesh, label):
        self.mesh, self.label = mesh, label
        self.reset()

    def reset(self):
        self.max_al, self.min_lg, self.op, self.n, self.t = 0, None, None, 0, time.perf_counter()
        self.start_al = None  # allocated per bank at entry: max_al - start_al is what the phase needs free

    def hook(self, operation, args, kwargs, output):
        _, _, al, _, lg = view(self.mesh)
        self.n += 1
        if al > self.max_al:
            self.max_al, self.op = al, getattr(operation, "python_fully_qualified_name", None) or str(operation)
        self.min_lg = lg if self.min_lg is None else min(self.min_lg, lg)

    def line(self, label=None):
        nb, tot, al, fr, lg = view(self.mesh)
        st = al if self.start_al is None else self.start_al
        return (f"[nemochonk] mem peak {label or self.label}: {self.n} ops, max alloc per bank {self.max_al / MB:.1f} MB "
                f"(+{max(0, self.max_al - st) / MB:.1f} over the start = {max(0, self.max_al - st) * nb / 2**30:.3f} "
                f"GiB per chip; +{(self.max_al - al) / MB:.1f} over the end state; at {self.op}), min largest free "
                f"{(self.min_lg or 0) / MB:.1f} MB; end {fmt((nb, tot, al, fr, lg))} "
                f"({time.perf_counter() - self.t:.1f} s)")

    def __enter__(self):
        # post-op hooks run only on the slow Operation path: with enable_fast_runtime_mode (the default) FastOperation
        # skips them and every peak read "0 ops, max alloc 0.0" (served_mem 08:24Z). Slow mode inside the phase only.
        self.reset()
        self.start_al = view(self.mesh)[2]
        self._fast = ttnn.CONFIG.enable_fast_runtime_mode
        ttnn.CONFIG.enable_fast_runtime_mode = False
        self._cm = ttnn.register_post_operation_hook(self.hook)
        self._cm.__enter__()
        return self

    def __exit__(self, *exc):
        self._cm.__exit__(*exc)
        ttnn.CONFIG.enable_fast_runtime_mode = self._fast
        print(self.line() + (" [raised]" if exc[0] is not None else ""), flush=True)
        return False


def install(adapter):
    """Wrap the adapter's lifecycle methods (opt-in; behaviour unchanged)."""
    gen = adapter.gen
    mesh = gen.mesh
    log(mesh, "weights loaded (adapter init)")

    model_alloc = gen.model.allocate_caches

    def model_allocate_caches(*a, **k):
        out = model_alloc(*a, **k)
        log(mesh, f"after KV pool ({a[0] if a else k.get('num_kv_blocks')} blocks) + GDP state")
        return out

    gen.model.allocate_caches = model_allocate_caches

    gen_alloc = gen.allocate_caches

    def gen_allocate_caches(*a, **k):
        out = gen_alloc(*a, **k)
        log(mesh, "after decode build (DecodeSteps)")
        return out

    gen.allocate_caches = gen_allocate_caches

    def wrap(name, label, peak=False, once=False):
        orig = getattr(adapter, name)
        state = {"done": False}

        def f(*a, **k):
            if once and state["done"]:
                return orig(*a, **k)
            state["done"] = True
            if peak:
                with Peak(mesh, label):
                    return orig(*a, **k)
            out = orig(*a, **k)
            log(mesh, label)
            return out

        setattr(adapter, name, f)

    wrap("allocate_kv_cache", "after allocate_kv_cache (KV pool + decode build + prefix snapshot pool)")
    wrap("warmup_model_prefill", "warm-up prefill (whole)", peak=True)
    wrap("warmup_model_decode", "after warm-up decode (traces)")
    wrap("prefill_forward", "first prefill_forward", peak=True, once=True)
    wrap("decode_forward", "first decode_forward", peak=True, once=True)

    # per prefill_row during the prefill warm-up (each bucket / continuation shape once: the full-model peaks)
    warm = {"on": False}
    orig_row = gen.model.prefill_row

    def prefill_row(ids, start, slot, page_table_row, want_hidden=True):
        if not warm["on"]:
            return orig_row(ids, start, slot, page_table_row, want_hidden)
        with Peak(mesh, f"prefill_row start {start} T {int(ids.shape[-1]) - start}"):
            return orig_row(ids, start, slot, page_table_row, want_hidden)

    gen.model.prefill_row = prefill_row
    orig_wp = adapter.warmup_model_prefill

    def warmup_model_prefill(*a, **k):
        warm["on"] = True
        try:
            return orig_wp(*a, **k)
        finally:
            warm["on"] = False

    adapter.warmup_model_prefill = warmup_model_prefill

    # per phase of warm_prefill: the p0 shapes per chunk length (generator imports warm_p0_shapes at call time)
    from .mqa import prefill as mp

    orig_p0 = mp.warm_p0_shapes

    def warm_p0_shapes(w, mesh_, chunk_lens, max_len, max_rows_per_chip=1024, log=mp._flush_print):
        out = {}
        for T0 in chunk_lens:
            with Peak(mesh, f"warm_p0_shapes T0 {T0} (keys to {max_len})"):
                r = orig_p0(w, mesh_, [T0], max_len, max_rows_per_chip, log=log)
            for key in ("calls", "seconds"):
                out[key] = out.get(key, 0) + r.get(key, 0)
            if "skipped" in r:
                out["skipped"] = r["skipped"]
        return out

    mp.warm_p0_shapes = warm_p0_shapes
    os.environ.setdefault("NEMOCHONK_MEM_LOG_INSTALLED", "1")
