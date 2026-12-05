# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B6 prefill shootout, E1 item 1: routed-expert call rate on ONE chip with real-text routing.  Run ONLY as
  chips.sh run b6-prefill -- python e1_moe.py --which unified|stock --experts 64|256 --tokens N --out FILE.jsonl
(one process per variant; first run of each variant is a lone smoke: small --tokens, `timeout -s TERM 300`).

  unified: ttnn.experimental.deepseek_prefill.unified_routed_expert_moe (stock op, per-expert bfp4 weights, one weight pass per call),
           x read through x_row_index, ROW_MAJOR bf16 output (the gpt-oss routed-prefill recipe), SiLU-GLU, 64 local experts (EP4 share of the
           busiest chip) or 256 (every expert local: the DP4-replicated case).  Times the op alone; the pack / gather / weighted-sum glue
           around it is NOT included (listed as unmeasured).
  stock:   the decode moe_compute (b2-experts StockExperts) at 128 tokens per call on the busiest chip's 64 experts: the S0 baseline.

Routing = the device router's top-8 of ONE real-text layer (b5 accuracy files, 1728 tokens); calls with more tokens resample with replacement.
Every record: command line, commit, chips, tokens, experts, active experts, padded rows, median / min us over windows."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

import ttnn

ap = argparse.ArgumentParser()
ap.add_argument("--which", required=True, choices=["unified", "stock"])
ap.add_argument("--experts", type=int, default=64, choices=[64, 256])
ap.add_argument("--tokens", type=int, default=512)
ap.add_argument("--layer", type=int, default=30)
ap.add_argument(
    "--chip-range", type=int, default=-1, help="EP4 chip whose 64 experts are local (-1 = the busiest for this draw)"
)
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--windows", type=int, default=8)
ap.add_argument("--pcc", action="store_true", help="check 3 experts against torch on the first call")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()

ACC = Path("/home/ttuser/ssinghal/qwen4_program/b5/b5-model/acc/sw_base_main_28_40.pt")
H, I, K, E = 2048, 512, 8, 256
fo = open(a.out, "a")
commit = subprocess.run(
    ["git", "rev-parse", "--short", "HEAD"],
    capture_output=True,
    text=True,
    cwd=os.path.dirname(os.path.abspath(__file__)),
).stdout.strip()
META = dict(
    which=a.which,
    commit=commit,
    chips=os.environ.get("TT_VISIBLE_DEVICES"),
    argv=" ".join(sys.argv[1:]),
    tokens=a.tokens,
    experts=a.experts,
    layer=a.layer,
)


def rec(**k):
    s = json.dumps({**META, **k})
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


def draw_routing(n, seed):
    d = torch.load(ACC, map_location="cpu", mmap=True, weights_only=False)
    pool = d["route_idx"][a.layer][8:62].reshape(-1, K).long()  # [1728, 8] real-text router output of one layer
    g = torch.Generator().manual_seed(seed)
    sel = (
        torch.randperm(pool.shape[0], generator=g)[:n]
        if n <= pool.shape[0]
        else torch.randint(0, pool.shape[0], (n,), generator=g)
    )
    return pool[sel]  # [n, 8] global expert ids


idx = draw_routing(a.tokens, a.seed)
rows_per_chip = torch.bincount(idx.reshape(-1) // 64, minlength=4)
chip = int(rows_per_chip.argmax()) if a.chip_range < 0 else a.chip_range
lo = chip * 64 if a.experts == 64 else 0
local = list(range(lo, lo + a.experts))
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
rec(ev="open", rows_per_chip=rows_per_chip.tolist(), chip_range=chip, local_lo=lo)


def window_time(fn, reps, windows):
    t0 = time.perf_counter()
    out = fn()
    ttnn.synchronize_device(mesh)
    first_ms = (time.perf_counter() - t0) * 1e3
    del out
    out = fn()
    ttnn.synchronize_device(mesh)
    del out
    wins = []
    for _ in range(windows):
        t0 = time.perf_counter()
        for _ in range(reps):
            ttnn.deallocate(fn())
        ttnn.synchronize_device(mesh)
        wins.append((time.perf_counter() - t0) / reps * 1e6)
    wins.sort()
    return first_ms, wins[len(wins) // 2], wins[0], wins[-1]


try:
    if a.which == "unified":
        from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import TtRoutedExpert

        N = a.tokens
        is_local = torch.zeros(E, dtype=torch.bool)
        is_local[lo : lo + a.experts] = True
        tokens_of = []
        for e in local:
            tokens_of.append(torch.nonzero((idx == e).any(dim=1)).flatten())
        counts = [len(t) for t in tokens_of]
        aligned = [-(-c // 32) * 32 for c in counts]
        offsets = [sum(aligned[:i]) for i in range(len(aligned))]
        spare = sum(aligned)
        rows = spare + 32
        maxc = max(aligned)
        tok_of_row = torch.zeros(rows, dtype=torch.int64)
        for i, t in enumerate(tokens_of):
            tok_of_row[offsets[i] : offsets[i] + len(t)] = t
        active = sum(1 for c in counts if c)
        pairs = sum(counts)
        rec(
            ev="routing",
            active=active,
            pairs=pairs,
            rows_padded=rows,
            max_count=max(counts),
            maxc_aligned=maxc,
            mean_active_count=pairs / max(active, 1),
        )

        def dev_u32(values, shape=None):
            t = torch.tensor(values, dtype=torch.int32)
            if shape:
                t = t.reshape(*shape)
            return ttnn.from_torch(t, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, dtype=ttnn.uint32)

        table = dev_u32(
            list(range(a.experts))
        )  # identity: counts / offsets are indexed by the table's ids (local order)
        tt_counts, tt_offsets = dev_u32(counts), dev_u32(offsets)
        g = torch.Generator().manual_seed(1)
        weights = [
            {
                "gate_proj": (torch.randn(I, H, generator=g) * 0.03).to(torch.bfloat16),  # HF [out, in]
                "up_proj": (torch.randn(I, H, generator=g) * 0.03).to(torch.bfloat16),
                "down_proj": (torch.randn(H, I, generator=g) * 0.03).to(torch.bfloat16),
            }
            for _ in range(a.experts)
        ]
        t0 = time.time()
        expert = TtRoutedExpert(
            mesh_device=mesh,
            experts_per_chip=a.experts,
            global_expert_idx_table=table,
            emb_dim=H,
            hidden_dim=I,
            max_tokens=maxc,
            torch_weights=weights,
            torch_biases=None,
            activations_dtype=ttnn.bfloat8_b,
            weights_dtype=ttnn.bfloat4_b,
            activation=ttnn.RoutedExpertActivation.Silu,
        )
        rec(ev="weights_ready", secs=round(time.time() - t0, 1))
        x_host = torch.randn(N, H).to(torch.bfloat16)
        x_rm = ttnn.from_torch(
            x_host,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        row_index = ttnn.from_torch(
            tok_of_row.to(torch.int32).reshape(1, rows), layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, dtype=ttnn.uint32
        )

        def op():
            return ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
                x_rm,
                tt_offsets,
                tt_counts,
                table,
                expert.gate_projs,
                expert.up_projs,
                expert.down_projs,
                max_dispatched_tokens_per_expert=maxc,
                activation=ttnn.RoutedExpertActivation.Silu,
                x_row_index=row_index,
                output_row_major=True,
                zero_output_row=spare,
            )

        if a.pcc:
            out = ttnn.to_torch(op()).float()[:rows]
            for i in sorted(range(len(counts)), key=lambda i: -counts[i])[:3]:
                r = slice(offsets[i], offsets[i] + counts[i])
                wx = x_host[tokens_of[i]].float()
                w = weights[i]
                ref = (torch.nn.functional.silu(wx @ w["gate_proj"].float().T) * (wx @ w["up_proj"].float().T)) @ w[
                    "down_proj"
                ].float().T
                pcc = torch.corrcoef(torch.stack([out[r].flatten(), ref.flatten()]))[0, 1].item()
                rec(ev="pcc", local_expert=i, global_expert=local[i], rows=counts[i], pcc=round(pcc, 5))
        first_ms, med, mn, mx = window_time(op, a.reps, a.windows)
        flops = 6.0 * H * I * pairs
        rec(
            ev="perf",
            first_ms=round(first_ms, 1),
            median_us=round(med, 1),
            min_us=round(mn, 1),
            max_us=round(mx, 1),
            useful_tflops=round(flops / med / 1e6, 1),
            padded_tflops=round(6.0 * H * I * rows / med / 1e6, 1),
            us_per_active_expert=round(med / max(active, 1), 2),
            weight_stream_us_at_446GBs=round(active * 1.769e6 / 446e9 * 1e6, 1),
            us_per_token=round(med / N, 3),
        )
    else:
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es

        cfg = es.load_config()
        geo = es.Geo.from_config(cfg, ep=4, chip=chip, tokens=a.tokens)
        se = es.StockExperts(mesh, geo, wdtype=ttnn.bfloat4_b, math_fidelity=ttnn.MathFidelity.LoFi)
        rec(ev="weights_ready", ring=se.ring, experts=geo.local_experts)
        scores = torch.softmax(torch.randn(a.tokens, K), dim=-1).to(torch.bfloat16)
        se.set_inputs(torch.randn(a.tokens, H).to(torch.bfloat16), idx.to(torch.int32), scores)
        se.pin_l1_routing()
        active = len(set(idx.reshape(-1).tolist()) & set(range(lo, lo + 64)))
        res = {}
        for name, fn in (("op", se.op_only), ("block", se.block)):
            first_ms, med, mn, mx = es.time_trace(mesh, fn, reps=a.reps, windows=a.windows)
            res[name] = dict(
                first_ms=round(first_ms, 1), median_us=round(med, 2), min_us=round(mn, 2), max_us=round(mx, 2)
            )
        rec(
            ev="perf",
            active=active,
            rows=es.routed_rows(idx.to(torch.int32), geo),
            **res,
            us_per_token_block=round(res["block"]["median_us"] / a.tokens, 3),
        )
finally:
    ttnn.close_mesh_device(mesh)
