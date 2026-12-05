# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""C3 one-chip gate of the prefill HC read/write (``ttnn/prefill/hc.py``) on REAL layer weights and REAL residuals.

Run ONLY as  chips.sh run b6-prefill -- env PYTHONPATH=<worktree> python c3_hc.py --M 2048 [--pcc] [--decode] [--perf] [--out F.jsonl]
Real data = the b5 accuracy file (layer ``--layer`` mlp HC): R_mid = the pre-MLP residual, blk_mlp = the decode chain's HC-read output,
mlp_sum = the reduced MoE output the decode wrote back, R_out = the residual after the write; 64 steps x 32 users = 2048 tokens.
"""

import argparse
import json
import os
import subprocess
import sys

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
from models.demos.blackhole.qwen4_35b_a3b.tt.gr import GatedResidualWeights
from models.demos.blackhole.qwen4_35b_a3b.ttnn import hc_stock
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import hc as ph

ACC = "/home/ttuser/ssinghal/qwen4_program/b5/b5-model/acc/sw_base_main_28_40.pt"
ap = argparse.ArgumentParser()
ap.add_argument("--M", type=int, default=2048)
ap.add_argument("--layer", type=int, default=30)
ap.add_argument("--block", default="mlp", choices=["mlp", "attn"])
ap.add_argument("--wdtype", default="bf16", choices=["bf16", "bf8"])
ap.add_argument("--pcc", action="store_true")
ap.add_argument(
    "--decode", action="store_true", help="also run the decode HCStock (32 rows per call) on the same tokens"
)
ap.add_argument("--perf", action="store_true")
ap.add_argument("--out", default=None)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--windows", type=int, default=6)
a = ap.parse_args()

commit = subprocess.run(
    ["git", "rev-parse", "--short", "HEAD"],
    capture_output=True,
    text=True,
    cwd=os.path.dirname(os.path.abspath(__file__)),
).stdout.strip()
fo = open(a.out, "a") if a.out else None


def rec(**k):
    s = json.dumps(
        {
            "commit": commit,
            "chips": os.environ.get("TT_VISIBLE_DEVICES"),
            "M": a.M,
            "layer": a.layer,
            "argv": " ".join(sys.argv[1:]),
            **k,
        }
    )
    print(s, flush=True)
    if fo:
        fo.write(s + "\n")
        fo.flush()


ck = Qwen4Checkpoint(SNAPSHOT)
gw = GatedResidualWeights.load(ck, ck.config, f"model.language_model.layers.{a.layer}.{a.block}_hyper_connection")
hw = hc_stock.prepare_from(gw)
acc = torch.load(ACC, map_location="cpu", mmap=True, weights_only=False)
n_real = acc["R_mid"][a.layer].shape[0] * acc["R_mid"][a.layer].shape[2]
R_all = (
    acc["R_mid"][a.layer].permute(1, 0, 2, 3).reshape(4, n_real, 2048)
)  # [4, tokens, 2048] (token = step * 32 + user)
reps_ = -(-a.M // n_real)
R_host = R_all.repeat(1, reps_, 1)[:, : a.M].contiguous()
up = lambda t, shape: ttnn.from_torch(
    t.reshape(*shape).to(torch.bfloat16),
    dtype=ttnn.bfloat16,
    layout=ttnn.TILE_LAYOUT,
    device=mesh,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
)  # noqa: E731
rd = lambda t: ttnn.to_torch(t).float()  # noqa: E731

mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=256 << 20)
try:
    hc = ph.HCPrefill(mesh, hw, wdtype=a.wdtype)
    R = up(R_host, (1, 4, a.M, 2048))
    if a.pcc:
        blk, inj = hc.read(R)
        got_b, got_i = rd(blk).reshape(a.M, 2048), rd(inj).reshape(a.M, -1)[:, :4]
        mo = acc["mlp_sum"][a.layer].reshape(-1, 2048)
        mo = mo.repeat(reps_, 1)[: a.M].to(torch.bfloat16)
        ref_b, ref_i, ref_o = ph.reference(hw, R_host.float(), mo)
        out = hc.write(
            up(mo, (1, 1, a.M, 2048)), inj, R
        )  # the MoE output of the decode chain, written back with the read's injection
        got_o = rd(out).reshape(4, a.M, 2048)
        rec(
            ev="oracle",
            read_pcc=round(es.pcc(got_b, ref_b), 5),
            inj_pcc=round(es.pcc(got_i, ref_i), 5),
            write_pcc=round(es.pcc(got_o, ref_o), 5),
            read_gain=round(float((got_b * ref_b).sum() / (ref_b * ref_b).sum()), 5),
        )
        if a.block == "mlp":
            dec_b = acc["blk_mlp"][a.layer].reshape(-1, 2048).repeat(reps_, 1)[: a.M].float()
            dec_o = (
                acc["R_out"][a.layer].permute(1, 0, 2, 3).reshape(4, n_real, 2048).repeat(1, reps_, 1)[:, : a.M].float()
            )
            rec(
                ev="vs_decode_acc",
                read_pcc=round(es.pcc(got_b, dec_b), 5),
                write_pcc=round(es.pcc(got_o, dec_o), 5),
                oracle_vs_decode_read=round(es.pcc(ref_b, dec_b), 5),
                oracle_vs_decode_write=round(es.pcc(ref_o, dec_o), 5),
            )
        b2, i2 = hc.read(R)
        o2 = hc.write(up(mo, (1, 1, a.M, 2048)), i2, R)
        rec(ev="repeat", equal=bool(torch.equal(rd(o2), rd(out))))
    if a.decode:
        st = hc_stock.HCStock(mesh, hw, hc_stock.HCOpts())
        cb, ci = [], []
        n32 = min(a.M // 32, 16)
        for c in range(n32):
            R32 = up(R_host[:, c * 32 : (c + 1) * 32], (1, 4, 32, 2048))
            b32, i32 = st.read(R32)
            cb.append(rd(b32).reshape(32, 2048))
            ci.append(rd(i32).reshape(32, -1)[:, :4])
        blk, inj = hc.read(R)
        pb, pi = rd(blk).reshape(a.M, 2048)[: n32 * 32], rd(inj).reshape(a.M, -1)[: n32 * 32, :4]
        rec(
            ev="vs_HCStock",
            tokens=n32 * 32,
            read_pcc=round(es.pcc(pb, torch.cat(cb)), 5),
            inj_pcc=round(es.pcc(pi, torch.cat(ci)), 5),
        )
    if a.perf:
        blk0, inj0 = hc.read(R)
        fns = {"read": lambda: hc.read(R)[0], "write": lambda: hc.write(blk0, inj0, R)}
        for name, fn in fns.items():
            first_ms, med, mn, mx = es.time_trace(mesh, fn, reps=a.reps, windows=a.windows)
            rec(
                ev="perf",
                part=name,
                first_ms=round(first_ms, 1),
                median_us=round(med, 1),
                min_us=round(mn, 1),
                us_per_token=round(med / a.M, 3),
            )
finally:
    ttnn.close_mesh_device(mesh)
