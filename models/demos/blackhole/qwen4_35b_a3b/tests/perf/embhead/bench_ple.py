# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-EMBHEAD part C bench (ONE chip, via chips.sh): the PLE device block P0 vs the tt/ple.py oracle (fp32), real layer-1 weights,
32 lanes, host rows from PleHostLookup (real 41 GB table), conv state carried over >= 12 steps incl. EOS tokens and a lane reset.
mode=pcc: per-step PCC of delta / h' and of the state; mode=perf: prefix timing per stage + full step + device op count.
"""

import argparse
import collections
import dataclasses
import json
import os

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import make_residual, open_dev, pcc, trace_time
from models.demos.blackhole.qwen4_35b_a3b.tt.ple import Ple, PleState, PleWeights
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ple_device as pd
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG, SNAPSHOT
from models.demos.blackhole.qwen4_35b_a3b.ttnn.ple_host import PleHostLookup, PleTable

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--mode", default="pcc,perf")
ap.add_argument("--wdtype", default="bf16,bf8")
ap.add_argument("--variants", default="p0")  # p0 = shift state / interleaved DRAM; ring | ring_l1 | ring_l1_rows
ap.add_argument("--tag", default="")
ap.add_argument("--steps", type=int, default=12)
ap.add_argument("--secs", type=float, default=1.0)
a = ap.parse_args()
fo = open(a.out, "a")


def rec(**k):
    s = json.dumps(k)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


ck = Qwen4Checkpoint(SNAPSHOT)
dev = open_dev(64)
rec(ev="open", visible=os.environ.get("TT_VISIBLE_DEVICES"), args=vars(a))
w = PleWeights.load(ck, CFG)
w32 = dataclasses.replace(
    w, **{f: getattr(w, f).float() for f in ("key", "value", "norm_key", "norm_query", "norm_conv", "conv")}
)
table = PleTable.open(SNAPSHOT)
dram = ttnn.DRAM_MEMORY_CONFIG
EOS = CFG.eos_token_id


def flat(h4):  # [4,32,2048] -> [32, 8192] (stream-major flat channel)
    return h4.reshape(4, 32, 2048).permute(1, 0, 2).reshape(32, 8192)


def dev_rows(staging):
    return ttnn.from_torch(
        staging.reshape(1, 1, 32, 2048),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=dram,
    )


VAR = {
    "p0": dict(),
    "ring": dict(ring=True),
    "ring_l1": dict(ring=True, mid=ttnn.L1_MEMORY_CONFIG),
    "ring_l1_rows": dict(ring=True, mid=ttnn.L1_MEMORY_CONFIG),
    "ring_l1_lean_rows": dict(ring=True, mid=ttnn.L1_MEMORY_CONFIG, lean=True),
    "p0_l1": dict(mid=ttnn.L1_MEMORY_CONFIG),
}
combos = [(wd, v) for wd in a.wdtype.split(",") for v in a.variants.split(",")]
for wd, var in combos:
    ple = pd.PleDevice(dev, w, wdtype=wd, **VAR[var])
    rows_sh = var.endswith("rows")
    wd_tag = f"{wd}:{var}"
    ph = lambda step: (step % 9) if ple.ring else None
    if "pcc" in a.mode:
        lookup = PleHostLookup(table, lanes=32)
        for u in range(32):
            lookup.reset(u, [])
        oracle = Ple(table.embedding, w32)
        ostate = None
        rng = np.random.default_rng(5)
        pccs_d, pccs_h = [], []
        for step in range(a.steps):
            toks = rng.integers(0, CFG.vocab_size, size=32)
            toks[rng.integers(0, 32, size=3)] = EOS  # a few EOS tokens (n-gram segment rule + context)
            R4 = make_residual(300 + step)
            if step == 6:  # lane 5 / 20 get new users: zero their conv state, restart their token context
                keep = torch.ones(32)
                keep[[5, 20]] = 0
                ple.reset_lanes(keep)
                for u in (5, 20):
                    lookup.reset(u, [])
                ostate = PleState(ostate.token_context.clone(), ostate.conv.clone())
                ostate.conv[[5, 20]] = 0
                ostate.token_context[[5, 20]] = EOS
            staging = lookup.step(toks.tolist())
            if rows_sh:
                rows_t = ple.alloc_rows()
                ttnn.copy_host_to_device_tensor(ple.host_rows(staging), rows_t)
            else:
                rows_t = dev_rows(staging)
            Rt = ttnn.from_torch(
                R4.reshape(1, 4, 32, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=dram
            )
            h_new, delta = ple.step(rows_t, Rt, phase=ph(step))
            got_delta = flat(ttnn.to_torch(delta).float().reshape(4, 32, 2048))
            got_h = flat(ttnn.to_torch(h_new).float().reshape(4, 32, 2048))
            ref_delta, ostate = oracle.forward(
                flat(R4).float().reshape(32, 1, 8192), torch.tensor(toks).reshape(32, 1), ostate
            )
            ref_delta = ref_delta.reshape(32, 8192)
            pd_ = pcc(got_delta, ref_delta)
            ph_ = pcc(got_h, flat(R4).float() + ref_delta)
            pccs_d.append(pd_)
            pccs_h.append(ph_)
            # state: device [9,4,32,2048] -> [32, 8192, 9] vs oracle conv state [32, 8192, 9] (oldest first)
            if ple.ring:  # oldest first: x_{t-8} .. x_t sit in slots (t+1) mod 9 .. t mod 9
                dst = torch.stack(
                    [flat(ttnn.to_torch(ple.slots[(step + 1 + i) % 9]).float().reshape(4, 32, 2048)) for i in range(9)],
                    dim=-1,
                )
            else:
                dst = ttnn.to_torch(ple.state).float().reshape(9, 4, 32, 2048)
                dst = torch.stack([flat(dst[s_]) for s_ in range(9)], dim=-1)
            ps = pcc(dst, ostate.conv.float())
            rec(
                ev="pcc",
                wdtype=wd_tag,
                step=step,
                pcc_delta=round(pd_, 6),
                pcc_h_new=round(ph_, 7),
                pcc_state=round(ps, 6),
                maxabs_delta=float((got_delta - ref_delta).abs().max()),
            )
            for t in (rows_t, Rt, h_new, delta):
                ttnn.deallocate(t)
        rec(
            ev="pcc_summary",
            wdtype=wd_tag,
            steps=a.steps,
            pcc_delta_min=round(min(pccs_d), 6),
            pcc_h_new_min=round(min(pccs_h), 7),
        )
    if "perf" in a.mode:
        # fresh state; persistent inputs (address-stable): rows and h
        lookup = PleHostLookup(table, lanes=32)
        for u in range(32):
            lookup.reset(u, [])
        rng = np.random.default_rng(9)
        stg = lookup.step(rng.integers(0, CFG.vocab_size, size=32).tolist())
        if rows_sh:
            rows_t = ple.alloc_rows()
            ttnn.copy_host_to_device_tensor(ple.host_rows(stg), rows_t)
        else:
            rows_t = dev_rows(stg)
        Rt = ttnn.from_torch(
            make_residual(7).reshape(1, 4, 32, 2048),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=dram,
        )
        # op count (graph capture of one full step after a warm call)
        ple.step(rows_t, Rt, phase=ph(0))
        ttnn.synchronize_device(dev)
        ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
        res = ple.step(rows_t, Rt, phase=ph(0))
        cap = ttnn.graph.end_graph_capture()
        names = [n["params"].get("name", "") for n in cap if n.get("node_type") == "function_start"]
        prim = [
            x
            for x in names
            if x.startswith("ttnn::prim::") or "DeviceOperation" in x or x.startswith("tt::tt_metal::operation")
        ]
        rec(ev="op_count", wdtype=wd_tag, n_device_ops=len(prim), hist=dict(collections.Counter(prim)))
        for t in res:
            ttnn.deallocate(t)
        prev = 0.0
        for k in range(1, 13):
            t = trace_time(dev, lambda k=k: ple.step(rows_t, Rt, upto=k, phase=ph(0)), reps=3, secs=a.secs)
            rec(
                ev="prefix",
                wdtype=wd_tag,
                upto=k,
                stage=pd.STAGES[k],
                median_us=t["median_us"],
                min_us=t["min_us"],
                delta_us=round(t["median_us"] - prev, 2),
            )
            prev = t["median_us"]
        t = trace_time(dev, lambda: ple.step(rows_t, Rt, phase=ph(0)), reps=3, secs=a.secs)
        rec(ev="time", wdtype=wd_tag, piece="ple_step_full", **t)
        nbytes = 2048 * 10240 * {"bf16": 2.0, "bf8": 1.0625, "bf4": 0.5625}[wd]
        rec(
            ev="bound",
            wdtype=wd_tag,
            weight_bytes=int(nbytes),
            bound_us_455=round(nbytes / 455e3, 1),
            bound_us_511=round(nbytes / 511.5e3, 1),
        )
    ple.deallocate()
rec(ev="done")
ttnn.close_mesh_device(dev)
