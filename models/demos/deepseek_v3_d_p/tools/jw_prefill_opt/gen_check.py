"""jw: generation-level check of routed-expert rounding, CPU reference (DSV41CPU), teacher-forced on held-out text.

variant  exact : the checkpoint's MXFP4 expert weights (what BFP8 holds exactly)
         rtn   : plain round-to-nearest BFP4 of every expert (the decode ring's experts today)
         gptq  : the GPTQ store's codes for the layers it holds, plain RTN BFP4 for the rest
Writes the next-token log-probs (fp16) of every position to <out>.pt; compare with gen_compare.py.
usage: gen_check.py <variant> <out.pt> [store dir]   (env JW_CKPT, JW_THREADS, JW_GEN_SEQS=0,5)"""
import os
import sys
import time

import torch

sys.path.insert(0, "/mnt/nvme0/jerrywang/jwq")
sys.path.insert(0, "/mnt/nvme0/jerrywang/cpuref")
import jw_gptq as g  # noqa: E402
import jw_gptq_store as gs  # noqa: E402
import jw_quant as q  # noqa: E402
from dsv41_cpu import DSV41CPU  # noqa: E402

variant, out = sys.argv[1], sys.argv[2]
store = gs.Store(sys.argv[3]) if len(sys.argv) > 3 else None
data = torch.load("/mnt/nvme0/jerrywang/jwq/runs/data_decodetest.pt")["calib"]
idx = [int(x) for x in os.environ.get("JW_GEN_SEQS", "0,5").split(",")]
toks = torch.stack([data[i] for i in idx])  # held out: 0 scored the GPTQ errors, 1-4 fit the new GPTQ layers
B, T = toks.shape
ref = DSV41CPU(threads=int(os.environ.get("JW_THREADS", "48")), min_mem_available_gb=40.0, max_batch_size=B)
FMT = {}


def fmt(K, N, n):
    k = (K, N)
    if k not in FMT:
        FMT[k] = torch.full((1, K // 32, N // 32), q.BS_BFP4, dtype=torch.int8)
    return FMT[k]


cnt = {"rtn": 0, "gptq": 0}


def hook(layer, e, p, W):
    # W: exact MXFP4 weight, checkpoint layout [out, in]; the device packs W^T (K = in, N = out), unfolded
    if variant == "exact":
        return None
    if variant == "gptq" and store is not None and store.has(layer):
        cnt["gptq"] += 1
        return store.logical(layer, e, p).float().t().contiguous()
    cnt["rtn"] += 1
    Wl = W.t().contiguous().unsqueeze(0)
    K, N = Wl.shape[-2:]
    return g.rtn(Wl, fmt(K, N, 1))[0].t().contiguous()


lp = torch.empty(B, T, dtype=torch.float32)
keep = {}


def logits_fn(b, logits):
    l = logits.float().log_softmax(-1)
    keep[b] = l.to(torch.float16)


t = time.time()
ref.prefill(toks, expert_weight_fn=None if variant == "exact" else hook, return_logits=False, logits_fn=logits_fn)
L = torch.stack([keep[b] for b in range(B)])  # [B, T, V] fp16 log-probs
torch.save({"variant": variant, "seqs": idx, "tokens": toks, "logp": L}, out)
print(f"{variant}: {B}x{T} tokens in {time.time() - t:.0f}s; experts replaced rtn {cnt['rtn']} gptq {cnt['gptq']} -> {out}", flush=True)
