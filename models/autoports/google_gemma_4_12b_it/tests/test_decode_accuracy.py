# SPDX-License-Identifier: Apache-2.0
"""Decode accuracy of Gemma4Core against the fp32 goldens: teacher-forced decode of the golden texts, one user per
text, every position decoded (or the first --prefill tokens prefilled, the rest decoded), KL / top-1 vs fp32.

  python -m models.autoports.google_gemma_4_12b_it.tests.test_decode_accuracy --texts agentic code --prefill 0
"""
import argparse
import json
import os
import time

import torch

import ttnn

from ..tt.core import Gemma4Core
from ..tt.kv_layout import standalone_layout
from ..tt.l1cfg import device_kwargs
from ..tt.prefill import contiguous_page_tables

G = "/home/ttuser/bringup-gemma4-12b-p150/work/goldens/short"
TEXTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reference", "texts")
# bounds (accuracy skill: decode per position against fp32): mean KL and top-1 on all positions
# Ports with uncompressed weights measure KL p95 0.01-0.03 and top-1 97-99% on short reasoning text (accuracy skill);
# the CPU bit-exact simulation of this port's best affordable precision gives reasoning p95 0.014, top-1 97.5%.
KL_MEAN_MAX = 0.03
KL_P95_MAX = 0.05
TOP1_MIN = 0.97


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", nargs="+", default=["agentic", "code", "reasoning", "window1536"])
    ap.add_argument("--prefill", type=int, default=0, help="tokens prefilled before decoding (0: decode everything)")
    ap.add_argument("--max-steps", type=int, default=100000)
    ap.add_argument("--out", default="/home/ttuser/bringup-gemma4-12b-p150/work/logs/decode/acc")
    ap.add_argument(
        "--goldens",
        default=G,
        help="dir of <text>/ids.pt + <text>/logits.pt (fp32_ref goldens: every position; or fp32_ref score: its positions)",
    )
    args = ap.parse_args()
    G_ = args.goldens
    ids = [torch.load(f"{G_}/{t}/ids.pt").long() for t in args.texts]
    R = len(ids)
    S = [len(x) for x in ids]
    max_len = 2048
    while max_len < max(S):
        max_len *= 2
    dev = ttnn.open_device(device_id=0, **device_kwargs(trace_region_size=64 * 1024 * 1024))
    try:
        core = Gemma4Core(dev, max_seq_len=max_len, load_prefill=args.prefill > 0)
        tables, nb = contiguous_page_tables(R, max_len, standalone_layout(num_blocks=1, max_seq_len=max_len))
        layout = standalone_layout(num_blocks=nb, max_seq_len=max_len)
        kv = core.allocate_kv_cache(layout)
        inp = core.decode_inputs(16)
        for g, grp in enumerate(layout.groups):
            t = torch.zeros(32, grp.table_width, dtype=torch.int32)
            t[:R, : tables[g].shape[1]] = tables[g][:, : grp.table_width]
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(t, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT), inp["page_tables"][g]
            )
        out = ttnn.from_torch(
            torch.zeros(1, 1, 32, 262144),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        p0 = args.prefill
        lps = [[] for _ in range(R)]
        if p0 > 0:
            toks = torch.zeros(R, p0, dtype=torch.int64)
            for r in range(R):
                toks[r] = ids[r][:p0]
            lg = ttnn.to_torch(core.prefill(toks, [0] * R, [p0] * R, tables, kv)).float()[0, 0]
            for r in range(R):
                lps[r].append(torch.log_softmax(lg[r], -1))
        steps = min(max(S) - 1, args.max_steps)  # position p predicts token p+1; the golden has S positions
        t0 = time.time()
        for p in range(p0, steps + 1):
            tok = torch.zeros(1, 1, 1, 32, dtype=torch.int32)
            pos = torch.full((32,), -1, dtype=torch.int32)
            for r in range(R):
                if p < S[r]:
                    tok[0, 0, 0, r] = int(ids[r][p])
                    pos[r] = p
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(tok, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), inp["tokens"]
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(pos, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT), inp["positions"]
            )
            core.decode_step(kv, R, out)
            lg = ttnn.to_torch(out)[0, 0, :R].float()
            for r in range(R):
                if p < S[r]:
                    lps[r].append(torch.log_softmax(lg[r], -1).half())
            if p % 100 == 0:
                print(f"step {p} {(time.time() - t0) / (p - p0 + 1) * 1e3:.1f} ms/step", flush=True)
        os.makedirs(args.out, exist_ok=True)
        ok = True
        summary = {}
        for r, t in enumerate(args.texts):
            d = torch.load(f"{G_}/{t}/logits.pt")
            n = len(lps[r])
            first = p0 - 1 if p0 > 0 else 0
            pos = torch.arange(first, first + n)
            tt = torch.stack([x.float() for x in lps[r]])
            if "logprobs_fp16" in d:  # goldens: a row per position
                rf = d["logprobs_fp16"][pos].float()
            else:  # fp32_ref score output: rows at d["positions"] only
                row = {int(q): i for i, q in enumerate(d["positions"].tolist())}
                have = torch.tensor([int(q) in row for q in pos])
                pos, tt = pos[have], tt[have]
                rf = d["logprobs"][[row[int(q)] for q in pos]].float()
            kl_all = (rf.exp() * (rf - tt)).sum(-1)
            top1_all = (tt.argmax(-1) == rf.argmax(-1)).float()
            # accuracy skill: score system/user/model-written next tokens only (not tool output, headers, bos)
            spec = json.load(open(os.path.join(TEXTS, f"{t}.json")))
            sc = {p for a, b in spec["scoreable_ranges"] for p in range(a, b)}
            m = torch.tensor([int(p) in sc for p in pos])
            kl, top1 = kl_all[m], top1_all[m]
            n = int(m.sum())
            res = dict(
                n=n,
                kl_mean=kl.mean().item(),
                kl_p95=kl.quantile(0.95).item(),
                top1=top1.mean().item(),
                kl_first_half=kl[: n // 2].mean().item(),
                kl_second_half=kl[n // 2 :].mean().item(),
            )
            summary[t] = res
            good = res["kl_mean"] <= KL_MEAN_MAX and res["kl_p95"] <= KL_P95_MAX and res["top1"] >= TOP1_MIN
            ok &= good
            print(
                f"{t}: "
                + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in res.items())
                + (" ok" if good else " OUT OF BOUNDS"),
                flush=True,
            )
            torch.save(
                {"positions": pos, "kl": kl_all, "top1": top1_all, "scoreable": m}, f"{args.out}/kl_{t}_p{p0}.pt"
            )
        json.dump(summary, open(f"{args.out}/summary_p{p0}.json", "w"), indent=1)
        print("PASS" if ok else "FAIL", flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
