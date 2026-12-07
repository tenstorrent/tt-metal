"""jw: GPTQ Hessians from DEVICE prefill activations (PREFILL_DUMP_ROUTING_DIR + PREFILL_DUMP_MOE_X=1 dumps).

Same convention as jw_gptq_run.py calib (DSV41CPU hessian_fn): w13 H = sum over routed (token, expert) rows of
xq^T xq, xq = FP8-fake-quantized MoE input (ffn_norm output, gamma included); w2 H per expert over
hq = fp8(rw * clamp-swiglu(w1 xq, w3 xq)), exact checkpoint weights. Writes <out>/h13.pt {"h13": {L}, "cnt": {L}} and
<out>/h2_L{L}.pt {"h2": [384, 2304, 2304]}.
usage: dev_hess.py <dump base dir (set*/ subdirs)> <out dir> <layers a-b or list>"""
import glob
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "/mnt/nvme0/jerrywang/jwq")
sys.path.insert(0, "/mnt/nvme0/jerrywang/cpuref")
import jw_quant as q  # noqa: E402
from dsv41_cpu import _fake_quant_fp8, _mm  # noqa: E402

base, out = Path(sys.argv[1]), Path(sys.argv[2])
s = sys.argv[3]
LS = list(range(int(s.split("-")[0]), int(s.split("-")[1]) + 1)) if "-" in s else [int(v) for v in s.split(",")]
out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(int(os.environ.get("JW_THREADS", "48")))
LIM = 10.0  # config.json swiglu_limit
E = 384
h13p = out / "h13.pt"
acc = torch.load(h13p) if h13p.exists() else {"h13": {}, "cnt": {}}
for L in LS:
    if (out / f"h2_L{L}.pt").exists() and L in acc["h13"]:
        print("skip", L)
        continue
    t = time.time()
    xs, ids, ws = [], [], []
    for d in sorted(glob.glob(str(base / "set*"))):
        for rf in sorted(glob.glob(f"{d}/routing_layer{L}_slot*_start*.pt")):
            xf = rf.replace("/routing_layer", "/moex_layer")
            r, xd = torch.load(rf), torch.load(xf)
            x = xd["x"]
            if x.shape[-1] == 4 * 5120:  # TP-replicated input: the 4 column copies are identical
                x = x[:, :5120]
            ids.append(r["expert_ids"].long())
            ws.append(r["expert_weights"].float())
            xs.append(x)
    x = torch.cat(xs)
    idx = torch.cat(ids)
    rw = torch.cat(ws)
    assert x.shape[0] == idx.shape[0], (x.shape, idx.shape)
    T, D = x.shape
    valid = idx < E
    xq = _fake_quant_fp8(x.to(torch.bfloat16))
    nv = valid.sum(1).float()
    xw = xq.float() * nv.sqrt().unsqueeze(1)
    h13 = (xw.T @ xw).double()
    cnt = torch.bincount(idx[valid], minlength=E + 1)[:E].long()
    del xw
    h2 = torch.zeros(E, 2304, 2304)
    flat = idx.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=E + 1).tolist()
    k = idx.shape[1]
    st = 0
    for e in range(E):
        c = counts[e]
        if c == 0:
            continue
        sel = order[st: st + c]
        st += c
        tok, top = sel // k, sel % k
        xe = xq.index_select(0, tok)
        w1 = q.expert_weight(L, e, "w1").to(torch.bfloat16)
        w3 = q.expert_weight(L, e, "w3").to(torch.bfloat16)
        gate = _mm(xe, w1).float()
        up = _mm(xe, w3).float()
        up = torch.clamp(up, min=-LIM, max=LIM)
        gate = torch.clamp(gate, max=LIM)
        hq = _fake_quant_fp8((rw[tok, top].unsqueeze(1) * F.silu(gate) * up).to(torch.bfloat16)).float()
        h2[e] = hq.T @ hq
    torch.save({"h2": h2}, out / f"h2_L{L}.pt")
    acc["h13"][L] = h13.float()
    acc["cnt"][L] = cnt
    torch.save(acc, h13p)
    print(f"L{L}: {T} tokens x {D}, {int(valid.sum())} routed rows, experts hit {int((cnt > 0).sum())}, "
          f"min/median rows per expert {int(cnt.min())}/{int(cnt.median())}, mean diag/n "
          f"{float(torch.diagonal(h13).mean() / cnt.sum()):.4f} vs mean gamma^2 {float((q.ffn_gamma(L) ** 2).mean()):.4f}, "
          f"{time.time() - t:.0f}s", flush=True)
