"""GPTQ for DSv4.1 routed experts onto the device BFP grid (jerrywang, local).

usage:
  jw_gptq_run.py calib <n_seqs> [batch]   Hessians from the MMLU calibration text -> /mnt/nvme0/jerrywang/jwq/hess
  jw_gptq_run.py quant <out_dir> <spec> [layers]
      spec: {"default": "bfp4"|"bfp2", "layers": {"<L>": "bfp4"|"bfp2"|{"bfp4_experts": [...], "else": "bfp2"}}}
      layers: comma list or a-b (default all 40). Writes <out_dir>/layer_L.pt (jw_gptq_store format).

Hessians: gate/up (w1, w3) share one per layer, the sum over every expert's routed inputs (the inputs are the same
normalized hidden states; per-expert ones would be ~40 GB a layer and too few tokens each). down (w2) gets one per
expert, regularised toward the layer mean. The device multiplies the gamma-folded logical weight W_dev (K, N) by the
gamma-free normalized input, so H for w1/w3 is over that input and GPTQ runs on W_dev.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "/mnt/nvme0/jerrywang/jwq")
sys.path.insert(0, "/mnt/nvme0/jerrywang/cpuref")
import jw_gptq as g  # noqa: E402
import jw_gptq_store as gs  # noqa: E402
import jw_quant as q  # noqa: E402

HESS = Path(os.environ.get("JW_HESS", "/mnt/nvme0/jerrywang/jwq/hess"))
CODE = {"bfp4": q.BS_BFP4, "bfp2": q.BS_BFP2}


def cmd_calib(n_seqs, batch="1"):
    from dsv41_cpu import DSV41CPU

    n_seqs, batch = int(n_seqs), int(batch)
    HESS.mkdir(parents=True, exist_ok=True)
    d = torch.load(os.environ.get("JW_CALIB_DATA", "/mnt/nvme0/jerrywang/jwq/runs/data.pt"))
    seqs = d["calib"][int(os.environ.get("JW_CALIB_SKIP", "0")):][:n_seqs]
    ref = DSV41CPU(threads=int(os.environ.get("JW_THREADS", "28")), min_mem_available_gb=60.0, max_batch_size=batch)
    h13 = {}
    cnt = {}
    cur = {"layer": None, "h2": None}

    def flush():
        L = cur["layer"]
        if L is None:
            return
        f = HESS / f"h2_L{L}.pt"
        h2 = cur["h2"]
        if f.exists():
            prev = torch.load(f)
            h2 += prev["h2"]
        torch.save({"h2": h2}, f)
        cur["layer"], cur["h2"] = None, None

    def hfn(layer, expert, kind, H, n):
        if kind == "w13":
            h13[layer] = h13.get(layer, 0) + H.double()
            c = cnt.setdefault(layer, torch.zeros(384, dtype=torch.long))
            c[expert] += n
        else:
            if cur["layer"] != layer:
                flush()
                cur["layer"], cur["h2"] = layer, torch.zeros(384, H.shape[0], H.shape[0])
            cur["h2"][expert] += H

    for i in range(0, len(seqs), batch):
        b = torch.stack(seqs[i:i + batch]) if batch > 1 else seqs[i]
        t = time.time()
        ref.prefill(b, hessian_fn=hfn, return_logits=False)
        flush()
        print(f"calib {i + batch}/{len(seqs)} seqs in {time.time() - t:.0f}s", flush=True)
    prev = torch.load(HESS / "h13.pt") if (HESS / "h13.pt").exists() else {"h13": {}, "cnt": {}}
    for L in h13:
        prev["h13"][L] = prev["h13"].get(L, 0) + h13[L].float()
        prev["cnt"][L] = prev["cnt"].get(L, 0) + cnt[L]
    torch.save(prev, HESS / "h13.pt")
    print("saved", HESS)


def layer_fmt(spec, L):
    m = spec.get("layers", {}).get(str(L), spec.get("default", "bfp4"))
    codes = torch.full((384,), CODE[m] if isinstance(m, str) else CODE[m.get("else", "bfp2")], dtype=torch.int8)
    if isinstance(m, dict):
        codes[list(m.get("bfp4_experts", []))] = CODE["bfp4"]
    return codes


def cmd_quant(out_dir, spec, layers=None):
    spec = json.loads(Path(spec).read_text()) if Path(spec).exists() else json.loads(spec)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "spec.json").write_text(json.dumps(spec))
    torch.set_num_threads(int(os.environ.get("JW_THREADS", "28")))
    if layers is None:
        Ls = range(40)
    elif "-" in layers:
        a, b = layers.split("-")
        Ls = range(int(a), int(b) + 1)
    else:
        Ls = [int(x) for x in layers.split(",")]
    hh = torch.load(HESS / "h13.pt")
    chunk = int(os.environ.get("JW_GPTQ_CHUNK", "96"))
    for L in Ls:
        if (out / f"layer_{L}.pt").exists():
            print("skip", L)
            continue
        t = time.time()
        gam = q.ffn_gamma(L)
        fe = layer_fmt(spec, L)  # per expert BitSculpt code
        h13 = hh["h13"][L].float()
        # jw fix: the calib Hessians are over the gamma-SCALED normalized input (DSV41CPU feeds the MoE ffn_norm(x),
        # weight included; diag(H)/n == gamma^2 to 0.1%). Unfolded layout multiplies exactly that input -> H as is.
        # Folded layout (gamma in W_dev) multiplies the gamma-free input -> D^-1 H D^-1. (Was: D H D unfolded, H folded.)
        if os.environ.get("JW_NOFOLD") == "1":
            gam = None
        else:
            gi = 1.0 / gam.float().clamp_min(1e-6)
            h13 = h13 * gi[:, None] * gi[None, :]
        h2 = torch.load(HESS / f"h2_L{L}.pt")["h2"].float()
        h2m = h2.mean(0)
        res = {}
        errs = {}
        for p in q.PROJ:
            K = 2304 if p == "w2" else 5120
            N = 5120 if p == "w2" else 2304
            Qs = []
            er_r, er_g = [], []
            for e0 in range(0, 384, chunk):
                es = range(e0, min(e0 + chunk, 384))
                W = torch.stack([q.device_logical(q.expert_weight(L, e, p), p, gam) for e in es])
                fmt = fe[list(es)].view(-1, 1, 1).expand(-1, K // 32, N // 32).contiguous()
                if p == "w2":
                    He = h2[list(es)]
                    tr = torch.diagonal(He, dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
                    trm = torch.diagonal(h2m).mean()
                    H = He + 0.05 * (tr / trm).view(-1, 1, 1) * h2m
                else:
                    H = h13
                Qg = g.gptq(W, H, fmt, damp=float(os.environ.get("JW_W2_DAMP", "0.3")) if p == "w2" else 0.01)
                if g.gptq.last_damp > (0.3 if p == "w2" else 0.01):
                    print(f"L{L} {p} experts {es.start}-{es.stop - 1}: damp {g.gptq.last_damp}", flush=True)
                Qr = g.rtn(W, fmt)
                er_r.append(g.output_error(W, Qr, H))
                er_g.append(g.output_error(W, Qg, H))
                Qs.append(gs.pack(Qg, fe[list(es)]))  # jw: pack per chunk (memory)
                del W, Qr, Qg
            res[p] = {k: torch.cat([d[k] for d in Qs]) for k in Qs[0]}
            errs[p] = (torch.cat(er_r).mean().item(), torch.cat(er_g).mean().item())
            del Qs
        torch.save(res, out / f"layer_{L}.pt")
        print(f"L{L} {time.time() - t:.0f}s rel out err rtn->gptq: " +
              " ".join(f"{p} {a:.4f}->{b:.4f}" for p, (a, b) in errs.items()), flush=True)


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    {"calib": cmd_calib, "quant": cmd_quant}[cmd](*a)
