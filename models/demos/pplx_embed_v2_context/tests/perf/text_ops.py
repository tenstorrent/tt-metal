# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Per-op times of the text layers of an image call, each op replayed from its own trace.

    python text_ops.py --batches 1,4 --reps 20

Every outermost ttnn call of one eager text forward runs once eagerly (compiles), then is captured --reps times in one
trace and replayed: (replay time - empty trace) / reps is the op's back-to-back device time without host dispatch.
Printed per op: kernel folder / op name, output shape and dtype, buffer types of inputs and outputs, cores used."""

import argparse
import importlib
import statistics
import time

import torch  # noqa: F401

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em
from models.demos.pplx_embed_v2_context.tests.perf import image_set
from models.demos.pplx_embed_v2_context.tests.perf import profile_forward as pf
from models.demos.pplx_embed_v2_context.tt import attention as attn_mod
from models.demos.pplx_embed_v2_context.tt import mlp as mlp_mod

SKIP = ("deallocate", "reshape", "synchronize", "allocate_tensor", "trace", "Core", "get_", "to_torch", "from_torch")


def tdesc(t):
    try:
        mc = t.memory_config()
        return (
            f"{'x'.join(map(str, tuple(t.shape)))}:{str(t.dtype).split('.')[-1].lower().replace('bfloat', 'bf')}"
            f":{'L1' if mc.buffer_type == ttnn.BufferType.L1 else 'D'}"
        )
    except Exception:  # noqa: BLE001
        return "?"


def describe(name, a, k):
    """(label, cores) of a call; the kernel files for a generic_op."""
    if "generic_op" not in name:
        return name.replace("ttnn.", ""), ""
    desc = next((x for x in a if hasattr(x, "kernels")), None) or k.get("program_descriptor")
    if desc is None:
        return "generic_op?", ""
    files, cores = [], []
    for kd in desc.kernels:
        src = str(kd.kernel_source).split("/")
        files.append("/".join(src[-2:]).replace(".cpp", ""))
        try:
            cores.append(kd.core_ranges.num_cores())
        except Exception:  # noqa: BLE001
            cores.append(-1)
    return "gen[" + ",".join(sorted(set(files))) + "]", str(max(cores)) if cores else ""


def replay(dev, fn, reps):
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(reps):
        fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    ts = []
    for _ in range(3):
        t = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        ts.append(time.perf_counter() - t)
    ttnn.release_trace(dev, tid)
    return min(ts) * 1e6


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batches", default="1,4")
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("variants", nargs="*", default=["base"], help="name:MODULE.NAME=value,... (module constants of tt/)")
    p.add_argument("--ops", type=int, default=1, help="0: only the whole forward")
    a = p.parse_args()
    ims = list(image_set.image_set("dev").values())
    dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
    try:
        m = em.TtPplxContextualEmbedder(dev)
        model = m.model
        empty = replay(dev, lambda: None, 1)
        print(f"grid {dev.compute_with_storage_grid_size()} empty trace {empty:.1f} us", flush=True)
        first, undo = {}, []
        for v, b in [(v, int(x)) for v in a.variants for x in a.batches.split(",")]:
            vname, _, kv = v.partition(":")
            for mod, k, old in undo:
                setattr(mod, k, old)
            undo.clear()
            for x in filter(None, kv.split(",")):
                k, val = x.split("=")
                mod_name, k = k.rsplit(".", 1)
                mod = importlib.import_module(f"models.demos.pplx_embed_v2_context.tt.{mod_name}")
                old = getattr(mod, k)
                undo.append((mod, k, old))
                setattr(
                    mod,
                    k,
                    set(val.split("+"))
                    if isinstance(old, set)
                    else type(old)(int(val))
                    if val.lstrip("-").isdigit()
                    else val,
                )
            feats = m.inputs.prepare_images(ims[:b], chunks=8, min_pixels=16384, max_pixels=1800000)
            model.release_traces()
            model.use_trace = False
            inp = model._prepare_full(feats, "image")

            def text():
                mlp_mod.DOWN_HP[0] = attn_mod.SDPA_HP[0] = True
                try:
                    return model.text_model(inp.text)
                finally:
                    mlp_mod.DOWN_HP[0] = attn_mod.SDPA_HP[0] = False

            try:
                for _ in range(2):
                    out = text()
                    host = ttnn.to_torch(out).double()
                    ttnn.deallocate(out)
            except Exception as e:  # noqa: BLE001
                print(f"VARIANT {vname} B{b} FAILED {str(e)[:600]}", flush=True)
                continue
            ref = first.setdefault(b, host)
            valid = inp.text.seq_lens[0]
            cos = torch.nn.functional.cosine_similarity(host[0, 0, :valid], ref[0, 0, :valid], dim=-1)
            whole = replay(dev, lambda: ttnn.deallocate(text()), 4)
            print(
                f"TEXT {vname} B{b}: whole forward traced {(whole - empty) / 4 / 1e3:.3f} ms, equal to the first "
                f"variant {torch.equal(host, ref)}, token cos min {cos.min():.6f} mean {cos.mean():.6f}",
                flush=True,
            )
            if not a.ops:
                continue
            rows, busy = [], [False]
            by_name = {}

            def pre(name, a_=(), k_=None):
                pass

            def post(name, a_=(), k_=None, out=None):
                if busy[0] or any(s in name for s in SKIP) or not pf._tensors(out):
                    return
                obj = by_name.get(name)
                if obj is None:
                    return
                busy[0] = True
                try:
                    lab, cores = describe(name, a_, k_ or {})
                    ins = [tdesc(t) for t in pf._tensors(list(a_) + list((k_ or {}).values()))][:4]
                    outs = [tdesc(t) for t in pf._tensors(out)][:3]
                    keep = "generic_op" in name or name.endswith("_")

                    def one():
                        o = obj(*a_, **(k_ or {}))
                        if not keep:
                            for t in pf._tensors(o):
                                ttnn.deallocate(t)

                    try:
                        us = (replay(dev, one, a.reps) - empty) / a.reps
                    except Exception as e:  # noqa: BLE001
                        us = float("nan")
                        lab += f" FAILED {str(e)[:80]}"
                    rows.append((lab, cores, " ".join(ins), " ".join(outs), us))
                finally:
                    busy[0] = False

            mods = {"ttnn": ttnn, "ttnn.transformer": ttnn.transformer, "ttnn.experimental": ttnn.experimental}
            for mn, mod in mods.items():
                for n in dir(mod):
                    by_name[f"{mn}.{n}"] = getattr(mod, n, None)
            restore = pf.patch_ttnn(pre, post)
            try:
                ttnn.deallocate(text())
            finally:
                (restore or (lambda: None))()
            agg = {}
            for lab, cores, i, o, us in rows:
                agg.setdefault((lab, cores, i, o), []).append(us)
            print(f"OPS {vname} B{b}: {len(rows)} ops, sum {sum(r[-1] for r in rows) / 1e3:.3f} ms", flush=True)
            for (lab, cores, i, o), us in sorted(agg.items(), key=lambda x: -sum(x[1])):
                print(
                    f"  OP {sum(us):7.0f} us n {len(us):2d} each {statistics.mean(us):6.1f} c{cores:<4}{lab} | {i} -> {o}"
                )
            inp.deallocate()
            model.use_trace = True
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
