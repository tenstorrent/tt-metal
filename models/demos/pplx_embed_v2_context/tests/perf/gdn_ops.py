# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The ops of one recurrent text layer on the real tensors of an image call, replayed from traces with variants.

    python gdn_ops.py --batches 1,4 --layer 1 rec:base: rec:noscan:rec.REC_DBG=scannop conv:nosilu:.mode=16 gnorm:v4:gnorm.GNORM_V=4

A variant is op:name:settings: MODULE.NAME=value sets a constant of tt/gdn/MODULE.py, .NAME=value an attribute of the op object,
%NAME=value an environment variable. Printed: time per call, and the error of the first output against the op's first variant."""

import argparse
import importlib
import os

import torch

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em
from models.demos.pplx_embed_v2_context.tests.perf import image_set
from models.demos.pplx_embed_v2_context.tests.perf.text_ops import replay
from models.demos.pplx_embed_v2_context.tt import attention as attn_mod
from models.demos.pplx_embed_v2_context.tt import gated_proj
from models.demos.pplx_embed_v2_context.tt import mlp as mlp_mod
from models.demos.pplx_embed_v2_context.tt import placement
from models.demos.pplx_embed_v2_context.tt.gdn.conv2 import GdnConv2
from models.demos.pplx_embed_v2_context.tt.gdn.gated_norm import GatedNorm
from models.demos.pplx_embed_v2_context.tt.gdn.gates import GdnGates
from models.demos.pplx_embed_v2_context.tt.gdn.rec import GdnRec

OPS = {"rec": GdnRec, "conv": GdnConv2, "gnorm": GatedNorm, "gates": GdnGates}
OWNER = {n: (c, "__call__") for n, c in OPS.items()} | {
    "gate2d": (gated_proj, "gate_mul_2d")
}  # the text attention's gate
FILES = {"rec": "rec", "conv": "conv2", "gnorm": "gated_norm", "gates": "gates", "cores": "cores", "gate2d": None}


def like(old, val):
    if isinstance(old, bool):
        return val in ("1", "True")
    return type(old)(val) if isinstance(old, (int, str)) else val


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batches", default="1,4")
    p.add_argument("--layer", type=int, default=1, help="which recurrent layer (0..5)")
    p.add_argument("--reps", type=int, default=20)
    p.add_argument(
        "--whole", type=int, default=0, help="1: also the whole traced text forward per variant, 2: only that"
    )
    p.add_argument("variants", nargs="+")
    a = p.parse_args()
    ims = list(image_set.image_set("dev").values())
    dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
    try:
        model = em.TtPplxContextualEmbedder(dev)
        inputs, model = model.inputs, model.model
        empty = replay(dev, lambda: None, 1)
        for b in [int(x) for x in a.batches.split(",")]:
            feats = inputs.prepare_images(ims[:b], chunks=8, min_pixels=16384, max_pixels=1800000)
            model.release_traces()
            model.use_trace = False
            inp = model._prepare_full(feats, "image")
            grabbed, count, orig, objs = {}, {}, {}, {}

            def hook(name, owner, attr):
                fn = getattr(owner, attr)
                method = attr == "__call__"
                orig[name] = fn if method else lambda self, *x, **k: fn(*x, **k)

                def wrapped(*x, **k):
                    self, x = (x[0], x[1:]) if method else (None, x)
                    objs.setdefault(name, []).append(self)
                    n = count[name] = count.get(name, -1) + 1
                    if n == a.layer:
                        own = lambda t: ttnn.clone(t) if isinstance(t, ttnn.Tensor) else t
                        grabbed[name] = (
                            self,
                            [own(t) for t in x],
                            {i: own(t) for i, t in k.items()},
                            placement._ROWS[0],
                        )
                    return orig[name](self, *x, **k)

                setattr(owner, attr, wrapped)
                return owner, attr, fn

            hooks = [hook(name, *o) for name, o in OWNER.items()]

            def text():
                mlp_mod.DOWN_HP[0] = attn_mod.SDPA_HP[0] = True
                try:
                    return model.text_model(inp.text)
                finally:
                    mlp_mod.DOWN_HP[0] = attn_mod.SDPA_HP[0] = False

            ttnn.deallocate(text())
            for h in hooks:
                setattr(*h)
            pl = grabbed["rec"]
            q = pl[1][0]
            plan = pl[0]._plan(q.padded_shape[0], q.padded_shape[1], 4)
            print(
                f"REC B{b}: heads {q.padded_shape[0]} chunks {q.padded_shape[1]} receivers per head {plan['nv']} producers "
                f"{len(plan['prod'])} slots {plan['nbuf']} items per producer {max(len(i) for i in plan['items'])}",
                flush=True,
            )
            first = {}
            for v in a.variants:
                op, name, kv = v.split(":")
                self, x, k, rows = grabbed[op]
                undo = []
                for s in filter(None, kv.split(",")):
                    key, val = s.split("=")
                    if key.startswith("%"):
                        undo.append(
                            (
                                os.environ.__setitem__ if key[1:] in os.environ else lambda n, _: os.environ.pop(n),
                                key[1:],
                                os.environ.get(key[1:]),
                            )
                        )
                        os.environ[key[1:]] = val
                    else:
                        mod, key = key.split(".")
                        for obj in (
                            objs[op]
                            if not mod
                            else [
                                gated_proj
                                if mod == "gate2d"
                                else importlib.import_module(f"models.demos.pplx_embed_v2_context.tt.gdn.{FILES[mod]}")
                            ]
                        ):
                            undo.append((lambda n, o, obj=obj: setattr(obj, n, o), key, getattr(obj, key)))
                            setattr(obj, key, like(getattr(obj, key), val))

                def one():
                    out = orig[op](self, *x, **k)
                    for t in out if isinstance(out, (tuple, list)) else [out]:
                        if t is not None and not any(t is y for y in x):
                            ttnn.deallocate(t)

                try:
                    if a.whole:
                        for _ in range(2):
                            out = text()
                            host = ttnn.to_torch(out).double()
                            ttnn.deallocate(out)
                        ms = (replay(dev, lambda: ttnn.deallocate(text()), 4) - empty) / 4e3
                        ref = first.setdefault("text", host)
                        n = inp.text.seq_lens[0]
                        cos = torch.nn.functional.cosine_similarity(host[0, 0, :n], ref[0, 0, :n], dim=-1)
                        print(
                            f"TEXT B{b} {op:6s} {name:16s} {ms:7.3f} ms  same {torch.equal(host, ref)} token cos min "
                            f"{cos.min():.6f} mean {cos.mean():.6f}",
                            flush=True,
                        )
                        if a.whole == 2:
                            continue
                    with placement.few_rows(rows, rows > 0):
                        outs = orig[op](self, *x, **k)
                        outs = outs if isinstance(outs, (tuple, list)) else [outs]
                        host = ttnn.to_torch(outs[0]).double()
                        for t in outs:
                            if t is not None and not any(t is y for y in x):
                                ttnn.deallocate(t)
                        us = (replay(dev, one, a.reps) - empty) / a.reps
                    ref = first.setdefault(op, host)
                    err = float((host - ref).norm() / ref.norm())
                    print(
                        f"GDN B{b} {op:6s} {name:16s} {us:7.1f} us  error {err:.2e} same {torch.equal(host, ref)}",
                        flush=True,
                    )
                except Exception as e:  # noqa: BLE001
                    print(f"GDN B{b} {op:6s} {name:16s} FAILED {str(e)[:300]}", flush=True)
                finally:
                    for f, n, o in reversed(undo):
                        f(n, o)
            for _, x, k, _ in grabbed.values():
                for t in list(x) + list(k.values()):
                    if isinstance(t, ttnn.Tensor):
                        ttnn.deallocate(t)
            inp.deallocate()
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
