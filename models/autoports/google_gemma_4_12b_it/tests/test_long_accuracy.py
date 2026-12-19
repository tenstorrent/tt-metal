# SPDX-License-Identifier: Apache-2.0
"""Long-position accuracy (accuracy_long 32768): prefill the first --prefill tokens of long32k (chunked by the prefill
engine), then teacher-forced decode positions 32768.. and KL / top-1 against the fp32 scores (goldens/long32k/scores.pt),
scoreable positions only.

  python -m models.autoports.google_gemma_4_12b_it.tests.test_long_accuracy [--steps 512]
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

HERE = os.path.dirname(os.path.abspath(__file__))
GOLD = "/home/ttuser/bringup-gemma4-12b-p150/work/goldens/long32k/scores.pt"
TEXT = os.path.join(HERE, "..", "reference", "texts", "long32k.json")
# same bounds as the short decode test (tests/test_decode_accuracy.py)
KL_MEAN_MAX = 0.03
KL_P95_MAX = 0.05
TOP1_MIN = 0.97


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefill", type=int, default=32768)
    ap.add_argument("--steps", type=int, default=512)
    ap.add_argument("--out", default="/home/ttuser/bringup-gemma4-12b-p150/work/logs/decode/acc_long")
    args = ap.parse_args()
    ids = torch.tensor(json.load(open(TEXT))["ids"], dtype=torch.int64)
    gold = torch.load(GOLD, weights_only=False)
    p0 = args.prefill
    want = [int(p) for p in gold["positions"] if p0 <= int(p) < p0 + args.steps]
    max_len = 33792
    dev = ttnn.open_device(device_id=0, **device_kwargs(trace_region_size=64 * 1024 * 1024))
    try:
        core = Gemma4Core(dev, max_seq_len=max_len, load_prefill=True)
        tables, nb = contiguous_page_tables(1, max_len, standalone_layout(num_blocks=1, max_seq_len=max_len))
        layout = standalone_layout(num_blocks=nb, max_seq_len=max_len)
        kv = core.allocate_kv_cache(layout)
        inp = core.decode_inputs(16)
        for g, grp in enumerate(layout.groups):
            t = torch.zeros(32, grp.table_width, dtype=torch.int32)
            t[:1, : tables[g].shape[1]] = tables[g][:, : grp.table_width]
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
        t0 = time.time()
        core.prefill(ids[None, :p0], [0], [p0], tables, kv)
        ttnn.synchronize_device(dev)
        print(f"prefill {p0} tokens: {time.time() - t0:.1f} s", flush=True)
        got = {}
        t0 = time.time()
        for p in range(p0, max(want) + 1):
            tok = torch.zeros(1, 1, 1, 32, dtype=torch.int32)
            pos = torch.full((32,), -1, dtype=torch.int32)
            tok[0, 0, 0, 0] = int(ids[p])
            pos[0] = p
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(tok, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), inp["tokens"]
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(pos, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT), inp["positions"]
            )
            core.decode_step(kv, 1, out)
            if p in want:
                got[p] = ttnn.to_torch(out)[0, 0, 0].float()
        print(f"decoded {len(got)} positions, {(time.time() - t0) / max(1, len(got)) * 1e3:.1f} ms/step", flush=True)
    finally:
        ttnn.close_device(dev)

    gpos = [int(p) for p in gold["positions"]]
    sc = set(int(p) for p in gold["scoreable_positions"])
    kls, agree, pos_used = [], [], []
    for p in want:
        if p not in sc:
            continue
        ref = gold["logprobs"][gpos.index(p)].double()
        ref = ref - torch.logsumexp(ref, -1)
        tt = torch.log_softmax(got[p].double(), -1)
        kls.append((ref.exp() * (ref - tt)).sum().item())
        agree.append(int(tt.argmax()) == int(ref.argmax()))
        pos_used.append(p)
    kl = torch.tensor(kls)
    res = dict(
        n=len(kls),
        kl_mean=kl.mean().item(),
        kl_p95=kl.quantile(0.95).item(),
        kl_max=kl.max().item(),
        top1=sum(agree) / len(agree),
        kv_dtype=str(Gemma4Core.KV_DTYPE),
    )
    os.makedirs(args.out, exist_ok=True)
    torch.save({"positions": torch.tensor(pos_used), "kl": kl, "top1": torch.tensor(agree)}, f"{args.out}/kl_long.pt")
    json.dump(res, open(f"{args.out}/summary.json", "w"), indent=1)
    good = res["kl_mean"] <= KL_MEAN_MAX and res["kl_p95"] <= KL_P95_MAX and res["top1"] >= TOP1_MIN
    print(
        f"long32k: n={res['n']} kl_mean={res['kl_mean']:.4f} kl_p95={res['kl_p95']:.4f} kl_max={res['kl_max']:.2f} "
        f"top1={res['top1']:.4f} {'ok' if good else 'OUT OF BOUNDS'}",
        flush=True,
    )
    print("PASS" if good else "FAIL", flush=True)


if __name__ == "__main__":
    main()
