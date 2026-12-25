# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Timeline of one traced image call: python image_timeline.py [--batches 1,4]

Host lane: start and duration of every ttnn call and host step of `run_features`, on the unchanged path.
Device lane: the forward is captured once more with one trace per stage; each stage is then run alone (blocking,
minus the cost of an empty synchronize), and all of them back to back for the sum."""

import argparse
import statistics
import time

import torch

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em
from models.demos.pplx_embed_v2_context.tests.perf.chip_clock import Clock
from models.demos.pplx_embed_v2_context.tests.perf.image_set import image_set
from models.demos.pplx_embed_v2_context.tt import model as model_mod
from models.demos.pplx_embed_v2_context.tt.vision import fast


def clock_lane(dev, clock, tids, names, reps=60):
    """Time and mean clock of every trace: run `reps` times in a row, in order and in reverse order, then all of them
    with and without idle time in between."""

    def rate(fn, n):
        t0, c0 = clock()
        ts = []
        for _ in range(n):
            t = time.perf_counter()
            fn()
            ttnn.synchronize_device(dev)
            ts.append(time.perf_counter() - t)
        t1, c1 = clock()
        return statistics.median(ts) * 1e6, (c1 - c0) / (t1 - t0) / 1e6

    run = lambda ids: [ttnn.execute_trace(dev, t, cq_id=0, blocking=False) for t in ids]  # noqa: E731
    order = [i for i, n in enumerate(names) if n.startswith(("tower pass", "text"))]
    for what, seq in (("in order", order), ("reversed", order[::-1])):
        for i in seq:
            us, mhz = rate(lambda: run([tids[i]]), reps)
            print(f"  CLOCK {what}: {us:9.1f} us  {mhz:7.1f} MHz  {us * mhz / 1e3:9.1f} kcycles  {i} {names[i]}")
    for gap in (0, 0.05):
        us, mhz = rate(lambda: (time.sleep(gap), run(tids)), reps if not gap else 15)
        print(f"  CLOCK all, {gap * 1e3:.0f} ms idle before each: {us - gap * 1e6:9.1f} us  {mhz:7.1f} MHz")


def host_lane(m, feats, reps=15):
    """Median start / duration (us) per event; events of a call are matched by their order."""
    log, undo = [], []

    def wrap(obj, name, tag):
        fn = getattr(obj, name)

        def w(*a, **k):
            t = time.perf_counter()
            r = fn(*a, **k)
            log.append((tag, t, time.perf_counter()))
            return r

        undo.append((obj, name, name in getattr(obj, "__dict__", {}), fn))
        setattr(obj, name, w)

    for f in (
        "copy_host_to_device_tensor",
        "execute_trace",
        "record_event",
        "wait_for_event",
        "clone",
        "synchronize_device",
        "to_torch",
        "deallocate",
        "copy_device_to_host_tensor",
    ):
        wrap(ttnn, f, f)
    wrap(model_mod, "same_plan", "same_plan")
    hp = m.model.fast_vision.host_pixels
    pieces = hp.pieces

    def timed(*a, **kw):
        it = pieces(*a, **kw)
        while True:
            t = time.perf_counter()
            x = next(it, None)
            if x is None:
                return
            log.append(("pixels to bf16", t, time.perf_counter()))
            yield x

    hp.pieces = timed
    wrap(hp, "check", "pixel check")
    calls, totals = [], []
    sync = [u for u in undo if u[1] == "synchronize_device"][0][3]
    for i in range(reps):
        sync(m.device)
        log.clear()
        t = time.perf_counter()
        m.run_features(feats[i % len(feats)], "image")
        totals.append(time.perf_counter() - t)
        calls.append([(n, a - t, b - a) for n, a, b in log])
    del hp.pieces
    for obj, name, own, fn in undo:
        setattr(obj, name, fn) if own else delattr(obj, name)
    print(f"  total {statistics.median(totals) * 1e3:.3f} ms")
    calls = [c for c in calls if len(c) == len(calls[-1])]
    for k in range(len(calls[-1])):
        print(
            f"  HOST {statistics.median(c[k][1] for c in calls) * 1e6:9.0f} us  +{statistics.median(c[k][2] for c in calls) * 1e6:8.0f}  {calls[-1][k][0]}"
        )


def device_lane(m, feats, reps=15, fine=False, clock=None):
    model, dev = m.model, m.device
    model.release_traces()
    stages, undo = [], []

    def staged(obj, name, tag):
        fn = getattr(obj, name)

        def w(*a, **k):
            if model._before_pass is not None:
                # the model itself cuts after the token embedding
                if stages and stages[-1] != "token embedding":
                    model._before_pass()
                stages.append(tag)
            return fn(*a, **k)

        undo.append((obj, name, obj.__dict__.get(name)))
        setattr(obj, name, w)

    fv = model.fast_vision
    if fine:  # one trace per op of the tower
        for name in ("tilize_pieces", "layer_norm", "rope_attention", "mlp_ring", "gelu_lut"):
            staged(fast, name, "tower: " + name)
        for name in ("to_layout", "tilize_with_zero_padding"):
            staged(ttnn, name, "tower: " + name)
        labels = {id(w): k for k, w in fv.w.items() if isinstance(k, str)}
        for i in range(fv.cfg.depth):
            labels.update({id(w): k for k, w in fv.w[i].items()})
        old_mm = fv._mm

        def mm(x, w, *a, **k):
            if model._before_pass is not None:
                model._before_pass()
                stages.append("tower: matmul " + labels.get(id(w), "?"))
            return old_mm(x, w, *a, **k)

        fv.__dict__["_mm"] = mm
        undo.append((fv, "_mm", None))
    staged(model.text_model.embedding, "forward", "token embedding")
    if not fine:
        staged(fv, "_group", "tower pass")
    staged(fv, "merge", "merge")
    staged(model.text_model, "forward", "text layers + final norm")
    staged(model.head, "project", "head: project")
    staged(model.head, "pool", "head: pool")
    staged(model.head, "quantize", "head: quantize")
    inputs = model._prepare_full(feats, "image")
    # the cut between tower passes is already one per pass
    old, passes = fv.forward, []
    fv.__dict__["forward"] = lambda v, before_pass=None: old(v, None)
    model.forward(inputs)
    fv.__dict__.pop("forward")
    for obj, name, was in undo:
        setattr(obj, name, was) if was is not None else obj.__dict__.pop(name, None)
    tr = next(iter(model._traces.values()))
    assert len(tr.trace_ids) == len(stages), (len(tr.trace_ids), stages)

    def med(fn, n=reps):
        ts = []
        for _ in range(n):
            ttnn.synchronize_device(dev)
            t = time.perf_counter()
            fn()
            ttnn.synchronize_device(dev)
            ts.append(time.perf_counter() - t)
        return statistics.median(ts) * 1e6

    empty = med(lambda: None)
    run = lambda ids: [ttnn.execute_trace(dev, t, cq_id=0, blocking=False) for t in ids]  # noqa: E731
    run(tr.trace_ids)
    if clock is not None:
        clock_lane(dev, clock, tr.trace_ids, stages)
        model.release_traces()
        return
    total, by = 0, {}
    for i, (s, tid) in enumerate(zip(stages, tr.trace_ids)):
        for t in tr.trace_ids[:i]:  # real contents in the buffers it reads
            ttnn.execute_trace(dev, t, cq_id=0, blocking=False)
        us = med(lambda: run([tid])) - empty
        total += us
        by.setdefault(s, []).append(us)
    for s, v in by.items():
        print(
            f"  DEVICE {sum(v):9.1f} us  {s}"
            + (f"  ({len(v)}: {min(v):.1f} to {max(v):.1f}, first {v[0]:.1f}, last {v[-1]:.1f})" if len(v) > 1 else "")
        )
    c = med(lambda: ttnn.deallocate(ttnn.clone(tr.outputs[0], memory_config=ttnn.DRAM_MEMORY_CONFIG))) - empty
    print(f"  DEVICE {c:9.0f} us  clone of the output")
    print(
        f"  DEVICE sum of stages {total:.0f} us, back to back {med(lambda: run(tr.trace_ids)) - empty:.0f} us, empty sync {empty:.0f} us",
        flush=True,
    )
    model.release_traces()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batches", default="1,4")
    p.add_argument("--fine", type=int, default=0, help="1: only the device lane, one trace per op of the tower")
    p.add_argument("--clock", type=int, default=0, help="1: only the time and the mean clock of the stages")
    a = p.parse_args()
    ims = list(image_set("dev").values())
    dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
    try:
        clock = Clock(dev) if a.clock else None
        m = em.TtPplxContextualEmbedder(dev)
        for b in map(int, a.batches.split(",")):
            fs = [
                m.inputs.prepare_images(ims[i : i + b], chunks=8, min_pixels=16384, max_pixels=1800000)
                for i in range(0, len(ims), b)
            ]
            for f in fs[:2]:
                m.run_features(f, "image")
            print(f"TIMELINE B{b}", flush=True)
            if a.fine or a.clock:
                device_lane(m, fs[0], fine=bool(a.fine), clock=clock)
                continue
            host_lane(m, fs)
            print({k: tuple(v.shape) for k, v in fs[0].items() if isinstance(v, torch.Tensor)})
            device_lane(m, fs[0])
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
