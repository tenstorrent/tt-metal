# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Where does a chunk padded to bucket A differ from the same chunk padded to bucket B (e.g. 256 vs 512 rows)? Runs
both with rec (per-layer intermediates on the N valid rows) and prints, per layer, the recorded keys that differ.
rec mode takes the non-overlapped MoE route path (rec disables the device plan), so a difference only in the served
path would not show here.

  tools/devrun.sh name 900 python models/autoports/qwen_qwen4_35b_a3b/tests/test_bucket_diff.py --N 150 --a 256 --b 512
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

import ttnn  # noqa: E402,F401
from models.autoports.qwen_qwen4_35b_a3b.tt import prefill as PF  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh  # noqa: E402

GOLD = "/home/ubuntu/bringup/ref/goldens/prefill_S4096"


def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{pre}{k}."))
        elif torch.is_tensor(v):
            out[pre + str(k)] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--N", type=int, default=150)
    ap.add_argument("--a", type=int, default=256)
    ap.add_argument("--b", type=int, default=512)
    a = ap.parse_args()
    ids = torch.tensor(json.load(open(os.path.join(GOLD, "index.json")))["token_ids"])[: a.N]
    mesh = open_mesh()
    try:
        from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import DeviceState
        from models.autoports.qwen_qwen4_35b_a3b.tt.qsa_prefill import QsaPrefill

        qls = [L for L in range(a.layers) if L in PF.QSA_LAYERS]
        st = DeviceState(mesh, B=2, max_ctx=4096, layers=qls)
        qsa = QsaPrefill(mesh, st, layers=qls) if qls else None
        res = {}
        pf = PF.Prefill(mesh, layers=range(a.layers), head=True, qsa=qsa, buckets=(a.a, 4096))
        for bk in (a.a, a.b):
            pf.buckets = (bk, 4096)  # one weight copy; only the padded row count changes
            rec = {}
            c, lg = pf.run(ids, chunk=4096, rec=rec, logits=True)
            print(f"bucket {bk}: rows {pf.padded(a.N)}", flush=True)
            res[bk] = (rec, lg.float() if lg is not None else None)
            c.release()
        ra, rb = res[a.a][0], res[a.b][0]
        first = None
        for L in range(a.layers):
            fa, fb = flat(ra[L][0]), flat(rb[L][0])
            diffs = []
            for k in fa:
                if k not in fb:
                    continue
                x, y = fa[k].float(), fb[k].float()
                if x.shape != y.shape:
                    n = min(x.shape[0], y.shape[0], a.N)
                    x, y = x[:n], y[:n]
                if x.shape != y.shape:
                    diffs.append(f"{k}: shape {tuple(x.shape)} vs {tuple(y.shape)}")
                elif not torch.equal(x, y):
                    diffs.append(f"{k}: max|d| {float((x - y).abs().max()):.3e}")
            print(f"layer {L}: {len(fa)} keys, {len(diffs)} differ" + ("" if not diffs else ": " + "; ".join(diffs[:12])),
                  flush=True)  # fmt: skip
            if diffs and first is None:
                first = L
        la, lb = res[a.a][1], res[a.b][1]
        if la is not None and lb is not None:
            print(f"last-token logits max|d| {float((la - lb).abs().max()):.3e}")
        print(f"first differing layer: {first}")
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
