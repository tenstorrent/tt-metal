# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The served decode stack's handles (DecodeStack from the weight cache, B=1, tiny) as prefill's dense source:
DenseFromDecode's gathered + un-permuted weights of a GDN layer vs the fp32 checkpoint (rel error per weight; a tile
placement bug gives rel ~1.4, bf8 ~8e-3) and vs the prefill cache's own copy. Env QMK_GDN_HOLDERS is honoured (compare
0 vs default 8).

  SNAPSHOT=1 tools/devjob.sh pf_dserved 900 python models/autoports/qwen_qwen4_35b_a3b/tests/test_prefill_dense_served.py
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

import ttnn  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt import prefill_weights as PW  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=0)
    a = ap.parse_args()
    from models.autoports.qwen_qwen4_35b_a3b.tt.decode import DecodeStack
    from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import DeviceState
    from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_dense import DenseFromDecode
    from models.autoports.qwen_qwen4_35b_a3b.tt.weight_cache import default_dir

    L = a.layer
    mesh = open_mesh()
    ok = True
    try:
        cache_dir = os.environ.get("QWEN4_WEIGHT_CACHE") or default_dir("v1")
        st = DeviceState(mesh, B=1, max_ctx=256, layers=[L], cache_dir=cache_dir)
        ds = DecodeStack(mesh, 1, st, cache_dir=cache_dir, layers=[L], tiny=True)
        h = ds.handles[L]
        for nm, mv in (("mv_in", h.mv_in), ("mv_out", h.mv_out), ("router", h.moe.router)):
            print(f"{nm}: {type(mv).__name__} kt {mv.kt} nt {mv.nt} wdtype {mv.wdtype} shard_tiles {mv.shard_tiles} "
                  f"layout {getattr(mv, 'layout', None)} nc {getattr(mv, 'nc', None)} kgroups {getattr(mv, 'kgroups', 1)} "
                  f"used tiles {(mv.tile_src >= 0).sum().item()}")  # fmt: skip
        src = {L: dict(mv_in=h.mv_in, mv_out=h.mv_out, router=h.moe.router)}
        dd = DenseFromDecode(mesh, src)
        w = {}
        tmp = dd.fill(L, w)
        own = PW.load(mesh, L, names=["gdn_in", "gdn_out", "router"])
        for nm in ("gdn_in", "gdn_out", "router"):
            for c, (x, y) in enumerate(zip(ttnn.get_device_tensors(w[nm]), ttnn.get_device_tensors(own[nm]))):
                x, y = ttnn.to_torch(x).float().reshape(y.shape[-2], -1), ttnn.to_torch(y).float()
                y = y.reshape(-1, y.shape[-1])
                n = min(x.shape[-1], y.shape[-1])
                rel = ((x[:, :n] - y[:, :n]).norm() / y[:, :n].norm()).item()
                print(f"  {nm} chip {c}: rel vs prefill cache copy {rel:.2e}")
                ok &= rel < 2e-2
        for t in tmp:
            ttnn.deallocate(t)
    finally:
        close_mesh(mesh)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
