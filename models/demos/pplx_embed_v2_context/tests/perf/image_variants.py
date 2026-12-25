# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Time and accuracy of the image path under several FastVisionSettings in one process.

    python image_variants.py --images <module with image_set(name)> "name:field=value,field=value" "name2:..." ...

Per variant: median ms of run_features at batch 1 and 4, and min / mean band cosine vs HF fp32 (cached references)."""

import argparse
import importlib
import importlib.util
import os
import statistics
import time

import torch

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em
from models.demos.pplx_embed_v2_context.reference.hf_e2e_reference import cached_hf
from models.demos.pplx_embed_v2_context.reference.hf_reference import load_reference_model
from models.demos.pplx_embed_v2_context.tests.perf import profile_forward as pf
from models.demos.pplx_embed_v2_context.tt import model as model_mod
from models.demos.pplx_embed_v2_context.tt.vision import fast
from models.demos.pplx_embed_v2_context.tt.vision.config import load_vision_state_dict
from models.demos.pplx_embed_v2_context.tt.weights import resolve_snapshot


def cosines(vec, ref):
    return torch.cat([torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=-1) for a, b in zip(vec, ref)])


def profile(m, feats, label, top=45):
    """Op times of one eager call: host time from the dispatch of each outermost ttnn call to the end of a device
    synchronize, minus the median cost of an empty synchronize. Grouped by stage, op and output shape."""
    model, dev = m.model, m.device
    model.release_traces()
    model.use_trace = False
    stage = ["other"]

    def staged(obj, name, tag):
        fn = getattr(obj, name)

        def w(*a, **k):
            old, stage[0] = stage[0], tag
            try:
                return fn(*a, **k)
            finally:
                stage[0] = old

        obj.__dict__[name] = w

    marks = [
        (model.fast_vision, "forward", "vision"),
        (model.fast_vision, "merge", "merge"),
        (model.text_model, "forward", "text"),
        (model.head, "project", "head"),
        (model.head, "pool", "head"),
        (model.head, "quantize", "head"),
    ]
    for x in marks:
        staged(*x)
    m.run_features(feats, "image")
    empty = []
    for _ in range(20):
        ttnn.synchronize_device(dev)
        t = time.perf_counter()
        ttnn.synchronize_device(dev)
        empty.append(time.perf_counter() - t)
    base = statistics.median(empty)
    agg, t0 = {}, [0.0]

    def pre(name, a=(), k=None):
        ttnn.synchronize_device(dev)
        t0[0] = time.perf_counter()

    def post(name, a=(), k=None, out=None):
        ttnn.synchronize_device(dev)
        dt = time.perf_counter() - t0[0] - base
        o = pf._tensors(out)
        key = (stage[0], name, "x".join(map(str, tuple(o[0].shape))) if o else "")
        r = agg.setdefault(key, [0, 0.0])
        r[0] += 1
        r[1] += dt * 1e6

    fv = model.fast_vision
    inp = model._prepare_full(feats, "image")
    for what in ("tower", "text"):

        def run(what=what):
            return fv.forward(inp.vision) if what == "tower" else [model.text_model(inp.text)]

        for x in run():
            ttnn.deallocate(x)
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        outs = run()
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        ts = []
        for _ in range(15):
            t = time.perf_counter()
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            ts.append((time.perf_counter() - t) * 1e3)
        print(f"PROFILE {label}: traced {what} min {min(ts):.3f} median {statistics.median(ts):.3f} ms", flush=True)
        ttnn.release_trace(dev, tid)
        for x in outs:
            ttnn.deallocate(x)
    inp.deallocate()
    restore = pf.patch_ttnn(pre, post)
    try:
        m.run_features(feats, "image")
    finally:
        (restore or (lambda: None))()
        for obj, name, _ in marks:
            obj.__dict__.pop(name, None)
        model.use_trace = True
    per = {}
    for (st, _, _), (n, t) in agg.items():
        r = per.setdefault(st, [0, 0.0])
        r[0] += n
        r[1] += t
    print(
        f"PROFILE {label}: sync {base * 1e6:.0f} us | "
        + ", ".join(f"{k} {v[1] / 1e3:.2f} ms / {v[0]} ops" for k, v in per.items()),
        flush=True,
    )
    for (st, name, shape), (n, t) in sorted(agg.items(), key=lambda x: -x[1][1])[:top]:
        print(f"  PK {st:<7}{name.replace('ttnn.', '')[-44:]:<45}{shape:<18} n {n:3d} us {t:8.0f} each {t / n:7.1f}")


def weights(s):
    """The settings the device weights depend on."""
    return (
        s.weight,
        s.lofi_round,
        s.qkv_fid,
        s.proj_fid,
        s.fc1_fid,
        s.fc2_fid,
        s.mlp,
        s.sdpa,
        s.merger_fid,
        s.patch_fid,
        s.patch_w,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("variants", nargs="+")
    p.add_argument("--images", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "image_set.py"))
    p.add_argument("--set", default="dev")
    p.add_argument("--batches", default="1,4")
    p.add_argument("--profile", type=int, default=0, help="1: eager op times per variant")
    p.add_argument("--reps", type=int, default=12)
    a = p.parse_args()
    spec = importlib.util.spec_from_file_location("image_module", a.images)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ims = list(mod.image_set(a.set).values())
    cache = {}
    ref = [cached_hf(lambda: cache.setdefault("m", load_reference_model()), "images", [im]) for im in ims]
    dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
    try:
        m = em.TtPplxContextualEmbedder(dev)
        state = load_vision_state_dict(resolve_snapshot())
        batches = [int(b) for b in a.batches.split(",")]
        feats = {
            b: [
                m.inputs.prepare_images(ims[i : i + b], chunks=8, min_pixels=16384, max_pixels=1800000)
                for i in range(0, len(ims), b)
            ]
            for b in batches
        }
        undo = []
        for v in a.variants:
            name, _, kv = v.partition(":")
            try:
                m.model.release_traces()
                fv = m.model.fast_vision
                env = {}
                for l, k, old in undo:
                    setattr(l, k, old)
                undo.clear()
                for x in filter(None, kv.split(",")):
                    k, val = x.split("=")
                    if k.startswith("attn."):  # option of the text attention layers (FastAttentionOptions, or "sdpa")
                        for l in m.model.text_model.layers:
                            opts = getattr(l.mixer, "opts", None)
                            if opts is None:
                                continue
                            if k == "attn.sdpa":
                                obj, name, new = (
                                    l.mixer,
                                    "sdpa_ckc",
                                    ttnn.WormholeComputeKernelConfig(
                                        math_fidelity=getattr(ttnn.MathFidelity, val),
                                        math_approx_mode=True,
                                        fp32_dest_acc_en=False,
                                        packer_l1_acc=False,
                                    ),
                                )
                            else:
                                obj, name = opts, k[5:]
                                new = type(getattr(opts, name))(int(val)) if val.isdigit() else val
                            undo.append((obj, name, getattr(obj, name)))
                            setattr(obj, name, new)
                        continue
                    if k.startswith("mod."):  # "mod.mlp.NAME=1": a module constant of tt/
                        _, mod_name, name = k.split(".")
                        obj = importlib.import_module(f"models.demos.pplx_embed_v2_context.tt.{mod_name}")
                        undo.append((obj, name, getattr(obj, name)))
                        setattr(obj, name, type(getattr(obj, name))(int(val)))
                        continue
                    env["PPLX_V_" + k.upper()] = val
                os.environ.update(env)
                model_mod.FEW_ROWS_SDPA = env.pop("PPLX_V_FEW_ROWS", "1") == "1"  # "few_rows=0": not a tower setting
                model_mod.IMAGE_HP_DOWN = env.pop("PPLX_V_HP_DOWN", "1") == "1"
                s = fast.FastVisionSettings()
                for k in list(os.environ):
                    if k.startswith("PPLX_V_"):
                        os.environ.pop(k)
                if fv.w is None or weights(fv.s) != weights(s):
                    fv.w, fv.state = None, state
                fv.s = s
                line = f"VARIANT {name:<18}"
                for b, fs in feats.items():
                    out = [m.run_features(f, "image", return_projected=True) for f in fs]
                    cf = cosines([x for o in out for x in o[1]], [r["projected"][0] for r in ref])
                    ci = cosines([x for o in out for x in o[0]], [r["int8"][0] for r in ref])
                    m.run_features(fs[0], "image")
                    ts, fw = [], []
                    for k in range(a.reps):
                        m.last_device_seconds = 0.0
                        t = time.perf_counter()
                        m.run_features(fs[k % len(fs)], "image")
                        ts.append(time.perf_counter() - t)
                        fw.append(m.last_device_seconds)
                    line += (
                        f" | B{b} {statistics.median(ts) * 1e3:8.3f} ms (fwd {statistics.median(fw) * 1e3:8.3f}) "
                        f"min {min(cf.min(), ci.min()):.5f} "
                        f"mean/call {min(x.view(len(fs), -1).mean(1).min() for x in (cf, ci)):.5f}"
                    )
                print(line, flush=True)
                if a.profile:
                    for b, fs in feats.items():
                        profile(m, fs[0], f"{name} B{b}")
            except Exception as e:  # noqa: BLE001
                m.model.release_traces()
                print(f"VARIANT {name} FAILED {type(e).__name__}: {str(e)[:900]}", flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
