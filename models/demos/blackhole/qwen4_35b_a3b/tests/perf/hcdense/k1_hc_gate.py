# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K1-HC gate of the fused prefill HC (``ttnn/fused/hc_prefill``) on REAL layer weights and residuals.

Run ONLY as  chips.sh run b2-hcdense -- python k1_hc_gate.py --M 2048 --stage norm|gate|write|chain|decode|perf [--out F.jsonl]
(PYTHONPATH=<worktree>, cwd = the worktree; timeout -s TERM).  Data = the b5 accuracy file as in tests/perf/prefill/c3_hc.py.
Stages: ``norm`` / ``gate`` / ``write`` = one program against its torch oracle on the dequantised device weights (the lone
smoke of each new kernel); ``chain`` = fused read + write vs the stock device chain, the torch oracle and the decode
accumulation; ``decode`` = vs the decode HCStock on 32-row slices; ``perf`` = trace-replay median / min per program and
for read / write (``--stock-perf`` adds the stock chain).  The weights dtype is ``--wdtype`` (default ``QWEN4_HC_WDTYPE`` or bf8).
"""

import argparse
import json
import os
import signal
import subprocess
import sys

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import trace_time
from models.demos.blackhole.qwen4_35b_a3b.tt.gr import GatedResidualWeights
from models.demos.blackhole.qwen4_35b_a3b.ttnn import hc_stock
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import hc_prefill as hp
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import EPS, SNAPSHOT
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import hc as ph

ACC = "/home/ttuser/ssinghal/qwen4_program/b5/b5-model/acc/sw_base_main_28_40.pt"
ap = argparse.ArgumentParser()
ap.add_argument("--M", default="2048", help="comma list")
ap.add_argument("--stage", default="chain", choices=["norm", "gate", "write", "chain", "decode", "perf"])
ap.add_argument("--layer", type=int, default=30)
ap.add_argument("--block", default="mlp", choices=["mlp", "attn"])
ap.add_argument("--wdtype", default=os.environ.get("QWEN4_HC_WDTYPE", "bf8"), choices=["bf16", "bf8"])
ap.add_argument("--stock-perf", action="store_true")
ap.add_argument("--cols-gate", type=int, default=2)
ap.add_argument("--cols-write", type=int, default=8)
ap.add_argument("--norm-cores", type=int, default=27)
ap.add_argument("--sigmoid-mode", type=int, default=2)
ap.add_argument("--out", default=None)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--secs", type=float, default=1.0)
a = ap.parse_args()
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))

commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
fo = open(a.out, "a") if a.out else None


def rec(**k):
    s = json.dumps({"commit": commit, "stage": a.stage, "wdtype": a.wdtype, "argv": " ".join(sys.argv[1:]), **k})
    print(s, flush=True)
    if fo:
        fo.write(s + "\n")
        fo.flush()


ck = Qwen4Checkpoint(SNAPSHOT)
gw = GatedResidualWeights.load(ck, ck.config, f"model.language_model.layers.{a.layer}.{a.block}_hyper_connection")
hw = hc_stock.prepare_from(gw)
acc = torch.load(ACC, map_location="cpu", mmap=True, weights_only=False)
n_real = acc["R_mid"][a.layer].shape[0] * acc["R_mid"][a.layer].shape[2]
R_all = acc["R_mid"][a.layer].permute(1, 0, 2, 3).reshape(4, n_real, 2048)  # [4, tokens, 2048]
rd = lambda t: ttnn.to_torch(t).float()  # noqa: E731
bf = lambda t: t.to(torch.bfloat16).float()  # noqa: E731

mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=512 << 20)
up = lambda t, shape: ttnn.from_torch(  # noqa: E731
    t.reshape(*shape).to(torch.bfloat16),
    dtype=ttnn.bfloat16,
    layout=ttnn.TILE_LAYOUT,
    device=mesh,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
)
try:
    hc = ph.HCPrefill(mesh, hw, wdtype=a.wdtype)
    fz = hp.HCPrefillFused(
        hc, hw, cols_gate=a.cols_gate, cols_write=a.cols_write, norm_cores=a.norm_cores, sigmoid_mode=a.sigmoid_mode
    )
    wdown = rd(hc.down).reshape(8192, 288)  # the device (dequantised) weights, flat k = branch * 2048 + hidden
    wup = rd(hc.up).reshape(4, 288, 2048).permute(1, 0, 2).reshape(288, 8192)
    gamma = hw["norm_scale"].reshape(4, 1, 2048).float()
    for M in [int(x) for x in a.M.split(",")]:
        mt = M // 32
        reps_ = -(-M // n_real)
        R_host = R_all.repeat(1, reps_, 1)[:, :M].contiguous()
        R = up(R_host, (1, 4, M, 2048))
        # torch intermediates on the device weights
        x = R_host.float()
        unit = bf(x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS))
        nws_ref = bf(unit * bf(gamma)).permute(1, 0, 2).reshape(M, 8192)  # gamma bf16 as the fused kernel
        p_ref = bf(nws_ref @ wdown)
        lr_ref = bf(torch.nn.functional.silu(p_ref))
        base = dict(M=M, mt=mt)
        if a.stage == "norm":
            nws = fz._alloc((1, 1, M, 8192), R)
            fz._norm(R, nws, mt)
            got = rd(nws).reshape(M, 8192)
            rec(ev="norm", pcc=round(es.pcc(got, nws_ref), 6), max_abs=float((got - nws_ref).abs().max()), **base)
        elif a.stage == "gate":
            nws_d = up(nws_ref, (1, 1, M, 8192))
            lr_d = up(lr_ref, (1, 1, M, 288))
            block = fz._alloc((1, 1, M, 2048), R)
            fz._gate(lr_d, nws_d, block, mt)
            got = rd(block).reshape(M, 2048)
            gate = torch.sigmoid(lr_ref[:, :256] @ wup[:256])
            ref = (gate * nws_ref).reshape(M, 4, 2048).sum(1)
            rec(ev="gate", pcc=round(es.pcc(got, ref), 6), max_abs=float((got - ref).abs().max()), **base)
        elif a.stage == "write":
            blk = bf(torch.randn(M, 2048))
            inj = 2 * torch.sigmoid(torch.randn(M, 4))
            blk_d, inj_d = up(blk, (1, 1, M, 2048)), up(inj, (1, 1, M, 4))
            out = fz.write(blk_d, inj_d, R)
            got = rd(out).reshape(4, M, 2048)
            ref = bf(R_host.float() + bf(blk.unsqueeze(0) * bf(inj).t().unsqueeze(-1)))
            rec(ev="write", pcc=round(es.pcc(got, ref), 6), max_abs=float((got - ref).abs().max()), **base)
            st = hc.write(blk_d, inj_d, R)
            rec(ev="write_vs_stock", equal=bool(torch.equal(rd(st), got)), pcc=round(es.pcc(rd(st), got), 7), **base)
        elif a.stage == "chain":
            blk_f, inj_f = fz.read(R)
            got_b, got_i = rd(blk_f).reshape(M, 2048), rd(inj_f).reshape(M, -1)[:, :4]
            blk_s, inj_s = hc.read(R)
            st_b, st_i = rd(blk_s).reshape(M, 2048), rd(inj_s).reshape(M, -1)[:, :4]
            mo = acc["mlp_sum"][a.layer].reshape(-1, 2048).repeat(reps_, 1)[:M].to(torch.bfloat16)
            ref_b, ref_i, ref_o = ph.reference(hw, R_host.float(), mo)
            mo_d = up(mo, (1, 1, M, 2048))
            out_f = fz.write(mo_d, inj_f, R)
            out_s = hc.write(mo_d, inj_s, R)
            got_o, st_o = rd(out_f).reshape(4, M, 2048), rd(out_s).reshape(4, M, 2048)
            rec(
                ev="vs_stock",
                read_pcc=round(es.pcc(got_b, st_b), 6),
                inj_pcc=round(es.pcc(got_i, st_i), 6),
                write_pcc=round(es.pcc(got_o, st_o), 6),
                **base,
            )
            rec(
                ev="vs_oracle",
                fused_read=round(es.pcc(got_b, ref_b), 6),
                stock_read=round(es.pcc(st_b, ref_b), 6),
                fused_inj=round(es.pcc(got_i, ref_i), 6),
                fused_write=round(es.pcc(got_o, ref_o), 6),
                stock_write=round(es.pcc(st_o, ref_o), 6),
                **base,
            )
            if a.block == "mlp":
                dec_b = acc["blk_mlp"][a.layer].reshape(-1, 2048).repeat(reps_, 1)[:M].float()
                dec_o = acc["R_out"][a.layer].permute(1, 0, 2, 3).reshape(4, n_real, 2048)
                dec_o = dec_o.repeat(1, reps_, 1)[:, :M].float()
                rec(
                    ev="vs_decode_acc",
                    read_pcc=round(es.pcc(got_b, dec_b), 6),
                    write_pcc=round(es.pcc(got_o, dec_o), 6),
                    stock_read_pcc=round(es.pcc(st_b, dec_b), 6),
                    stock_write_pcc=round(es.pcc(st_o, dec_o), 6),
                    **base,
                )
            b2, i2 = fz.read(R)
            o2 = fz.write(mo_d, i2, R)
            rec(ev="repeat", equal=bool(torch.equal(rd(o2), rd(out_f))), **base)
        elif a.stage == "decode":
            stk = hc_stock.HCStock(mesh, hw, hc_stock.HCOpts(wdtype=a.wdtype))
            cb, ci = [], []
            n32 = min(mt, 16)
            for c in range(n32):
                b32, i32 = stk.read(up(R_host[:, c * 32 : (c + 1) * 32], (1, 4, 32, 2048)))
                cb.append(rd(b32).reshape(32, 2048))
                ci.append(rd(i32).reshape(32, -1)[:, :4])
            blk_f, inj_f = fz.read(R)
            pb, pi = rd(blk_f).reshape(M, 2048)[: n32 * 32], rd(inj_f).reshape(M, -1)[: n32 * 32, :4]
            rec(
                ev="vs_HCStock",
                tokens=n32 * 32,
                read_pcc=round(es.pcc(pb, torch.cat(cb)), 6),
                inj_pcc=round(es.pcc(pi, torch.cat(ci)), 6),
                **base,
            )
        else:  # perf
            kw = dict(reps=a.reps, secs=a.secs, min_windows=6, replays=3)
            nws = fz._alloc((1, 1, M, 8192), R)
            blk0, inj0 = fz.read(R)
            lr0 = up(lr_ref, (1, 1, M, 288))
            nws0 = up(nws_ref, (1, 1, M, 8192))
            blk1 = fz._alloc((1, 1, M, 2048), R)
            out1 = fz._alloc((1, 4, M, 2048), R)
            cfg = hp.down_program_config(mt)
            fns = {
                "k_norm": lambda: fz._norm(R, nws, mt),
                "k_down": lambda: ttnn.matmul(
                    nws0,
                    fz.down_flat,
                    dtype=ttnn.bfloat16,
                    memory_config=hc.dram,
                    compute_kernel_config=hc.ckc_w,
                    program_config=cfg,
                ),
                "k_gate": lambda: fz._gate(lr0, nws0, blk1, mt),
                "k_write": lambda: fz._write(blk0, inj0, R, out1, mt),
                "fused_read": lambda: fz.read(R),
                "fused_write": lambda: fz.write(blk0, inj0, R),
            }
            if a.stock_perf:
                fns.update(stock_read=lambda: hc.read(R), stock_write=lambda: hc.write(blk0, inj0, R))
            for name, fn in fns.items():
                r = trace_time(mesh, fn, **kw)
                rec(ev="perf", part=name, us_per_token=round(r["median_us"] / M, 4), **r, **base)
finally:
    ttnn.close_mesh_device(mesh)
