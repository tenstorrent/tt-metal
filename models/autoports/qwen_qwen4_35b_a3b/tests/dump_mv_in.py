# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Dump the served decode stack's GDN in_proj matvec (layer --L) for a host check of DenseFromDecode's gather:
the device weight tensor per chip, tile_src / shard_tiles / kt / nt, the reader placement (rpb) and the plain
attributes of the stage. Built exactly as the generator builds it (Qwen4Generator.allocate, B=--B).
  tools/devjob.sh dump_mv 1800 python -m models.autoports.qwen_qwen4_35b_a3b.tests.dump_mv_in --out <file.pt>"""

import argparse
import json
import os

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_e2e import specs
from models.autoports.qwen_qwen4_35b_a3b.tt.generator import Qwen4Generator
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh


def plain(o):
    out = {}
    for k, v in vars(o).items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            out[k] = v
        elif (
            isinstance(v, (list, tuple)) and all(isinstance(u, (int, float, str, bool)) for u in v) and len(v) < 1 << 20
        ):
            out[k] = list(v)
        elif isinstance(v, torch.Tensor):
            out[k] = v.clone()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=0)
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--out", default="/home/ubuntu/bringup/wip/mv_in_dump.pt")
    a = ap.parse_args()
    mesh = open_mesh("torus", trace_region_size=256 << 20)
    try:
        gen = Qwen4Generator(mesh, max_batch_size=a.B, max_seq_len=8192)
        gen.allocate(specs(64), lambda e: isinstance(e[0][0], (tuple, list)))
        h = gen.ds.handles[a.L]
        d = {}
        for nm in ("mv_in", "mv_out"):
            mv = getattr(h, nm)
            wt = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(mv.wt)]
            rs = getattr(mv, "rs", None) or getattr(mv, "readers", None)
            d[nm] = dict(cls=type(mv).__name__, wt=wt, wt_dtype=str(mv.wt.dtype), wt_shape=list(mv.wt.shape),
                         attrs=plain(mv), readers=plain(rs) if rs is not None and hasattr(rs, "__dict__") else None)  # fmt: skip
        # what prefill actually gets: DenseFromDecode.fill on the generator's own Prefill (gathered + un-permuted)
        for tag in ("fresh", "after_capture"):
            if tag == "after_capture":
                gen.capture()
            w = {}
            tmp = gen.pf.dense.fill(a.L, w)
            d[f"fill_{tag}"] = {k: [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(w[k])]
                                for k in ("gdn_in", "gdn_out") if k in w}  # fmt: skip
            for t in tmp:
                ttnn.deallocate(t)
        mf = os.path.join(gen.cache_dir, f"layer_{a.L:02d}", "manifest.json")
        d["manifest_path"] = mf
        d["manifest"] = json.load(open(mf)) if os.path.exists(mf) else None
        b = getattr(h, "b", None) or getattr(h, "builder", None) or getattr(gen.ds, "b", None)
        d["builder"] = plain(b) if b is not None else None
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        torch.save(d, a.out)
        print(f"[dump_mv_in] L{a.L} -> {a.out}: " + json.dumps({k: (v["cls"], v["wt_dtype"], v["wt_shape"],
              {x: v["attrs"].get(x) for x in ("kt", "nt", "shard_tiles", "wdtype", "layout", "kgroups")})
              for k, v in d.items() if k in ("mv_in", "mv_out")}))  # fmt: skip
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
