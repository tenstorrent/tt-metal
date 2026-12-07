# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""GR weights of the x_local variant at small batches vs the weight cache, bitwise: with QMK_GR_NOFF set, B 1 / 2 load
the cached "ng16x" W_down / W_up (captured at batch 8). Captures the real add_gr_read at each batch from the
checkpoint (weight_cache capture harness, no upload) and compares every shard with the cached item's files.
  python -m models.autoports.qwen_qwen4_35b_a3b.tests.check_gr_xl_cache --layers 0 2 --B 1 2
Device job (the capture harness builds MkBuilder programs on the mesh): run through tools/devjob.sh."""

import argparse
import json
import os
import sys

os.environ.setdefault("QMK_GR_NOFF", "1")

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt import weight_cache as W  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 2])
    ap.add_argument("--B", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--cache", default=None)
    args = ap.parse_args()
    from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import MkBuilder
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.layer import GdnLayerWeights, QsaLayerWeights
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.matvec import XFeed
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

    def tiny_builder(
        mesh, rpb, batch=1, chunk_bytes=16384, tiny=True
    ):  # the decode stack's tiny tiles (x_local at RB 1 needs TR 1)
        return MkBuilder(mesh, batch=batch, rpb=rpb, chunk_bytes=chunk_bytes, tiny=True), XFeed

    W._builder = tiny_builder
    out_dir = args.cache or W.default_dir("v1")
    gm = json.load(open(os.path.join(out_dir, "manifest.json")))
    rpb, prec = gm.get("rpb", 3), W._precision(gm.get("precision", "v1"))
    ck = Checkpoint()
    mesh = open_mesh()
    bad = 0
    try:
        for L in args.layers:
            ldir = os.path.join(out_dir, f"layer_{L:02d}")
            man = json.load(open(os.path.join(ldir, "manifest.json")))["items"]
            lw = (QsaLayerWeights if W.is_qsa(L) else GdnLayerWeights).load(ck, L)
            for nm, w in (("attn", lw.gr_attn), ("mlp", lw.gr_mlp)):
                for bt in args.B:
                    v = W._vsuffix(bt)
                    ctx = W._Ctx("capture")
                    with W._patched(ctx):
                        W.capture_gr(ctx, mesh, rpb, nm, w, prec["gr"], bt)
                    for part in ("down", "up"):
                        key = f"{nm}_{part}.{v}"
                        it = man.get(key)
                        if it is None:
                            print(
                                f"L{L} B={bt} {key}: NOT IN CACHE (have {sorted(k for k in man if k.startswith(nm))})"
                            )
                            bad += 1
                            continue
                        got = [ttnn.to_torch(s) for s in ttnn.get_device_tensors(ctx.records[f"{nm}_{part}"]["host"])]
                        ref = [ttnn.to_torch(h) for h in W._load_host(ldir, it)]
                        got = got[:1] if it["rep"] else got
                        same = len(got) == len(ref) and all(
                            g.shape == r.shape and torch.equal(g.view(torch.int16) if g.dtype == torch.bfloat16 else g,
                                                               r.view(torch.int16) if r.dtype == torch.bfloat16 else r)
                            for g, r in zip(got, ref))  # fmt: skip
                        print(f"L{L} B={bt} {key}: {'bitwise equal' if same else 'DIFFERENT'} "
                              f"({len(ref)} shard(s) {tuple(ref[0].shape)} {ref[0].dtype})", flush=True)  # fmt: skip
                        bad += not same
                    del ctx
    finally:
        close_mesh(mesh)
    print("CHECK", "PASS" if bad == 0 else f"FAIL ({bad})")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
