"""jw: next-token NLL / top-1 on the real text for long captures (no CPU control needed): positions [lo, T) sampled 1 in k."""
import json, os, sys, torch
sys.path.insert(0, "/mnt/nvme0/jerrywang/cpuref"); sys.path.insert(0, "/mnt/nvme0/jerrywang/jwq")
import model_cpu as M
from dsv41_cpu import DSV41CPU
ids = torch.load(os.environ["JW_IDS_PT"], weights_only=False)
ids = ids["eval"] if isinstance(ids, dict) and "eval" in ids else ids
ids = torch.as_tensor(ids).flatten().long()
lo, k = int(os.environ.get("LO", "4096")), int(os.environ.get("K", "6"))
model = DSV41CPU(threads=int(os.environ.get("JW_THREADS", "16")), min_mem_available_gb=30.0).model
am_prev = None
for f in sys.argv[1:]:
    d = torch.load(f, weights_only=False)
    h, pre = d["out39"], d["pre39"].float()
    T = h.shape[0]
    pos = torch.arange(lo, T - 1, k)
    with torch.no_grad(), M.set_dtype(torch.bfloat16):
        y = torch.sum(pre[pos].unsqueeze(-1) * h[pos].float(), dim=1).to(torch.bfloat16).unsqueeze(0)
        lg = model.head(model.norm(y), full_logits=True)[0].float()
    lp = torch.log_softmax(lg, dim=-1); tgt = ids[pos + 1]; am = lp.argmax(-1)
    nl = -lp.gather(1, tgt.unsqueeze(1))[:, 0]; seg = {f"seg{s0 // 4096}": round(nl[(pos >= s0) & (pos < s0 + 4096)].mean().item(), 4) for s0 in range(0, T, 4096)}
    rec = {"file": os.path.basename(f), "T": T, "n": len(pos), "nll": nl.mean().item(), **seg,
           "top1_text": (am == tgt).float().mean().item()}
    if am_prev is not None:
        rec["argmax_agree_vs_first"] = (am == am_prev).float().mean().item()
    else:
        am_prev = am
    print(json.dumps({k2: (round(v, 5) if isinstance(v, float) else v) for k2, v in rec.items()}), flush=True)
