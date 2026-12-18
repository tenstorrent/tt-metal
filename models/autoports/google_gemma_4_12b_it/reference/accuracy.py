"""Accuracy harness: TT logits vs fp32 golden logits.

  from accuracy import compare_logits, compare_hidden, load_golden
  g = load_golden("agentic")                       # dict: ids, role, logits (fp32 [S,V]), ...
  rep = compare_logits(tt_logits, g["logits"], role=g["role"], ids=g["ids"], offset=0)
  print(format_report(rep))

Row i of the logits is the next-token distribution after token i (teacher forced), so the golden id at i is ids[i+1].
`offset` = absolute position of tt_logits row 0 (e.g. decode steps at position 32768). `ref_rows` optionally gives the
absolute positions the golden rows correspond to (sparse long reference).
CLI: python accuracy.py <golden_name> <tt_logits.pt> [--model-only]
"""
import json
import sys

import torch

GOLD = "/home/ttuser/bringup-gemma4-12b-p300/goldens"
BUCKETS = [(0, 128), (128, 512), (512, 2048), (2048, 8192), (8192, 32768), (32768, 1 << 30)]


def load_golden(name, root=GOLD, keys=None):
    from safetensors import safe_open

    meta = json.load(open(f"{root}/{name}.json"))
    out = dict(meta)
    with safe_open(f"{root}/{name}.safetensors", "pt") as f:
        for k in keys or ["ids", "logits"]:
            out[k] = f.get_tensor(k)
    out["role"] = torch.tensor(meta["role"])
    return out


def kl_top1(tt, ref):
    """tt, ref: [N,V] logits. Returns KL(ref||tt) per row (nats, fp32), top1 agreement per row (bool),
    and top1 agreement allowing ties-within-bf16-resolution is NOT applied (strict argmax)."""
    lp = torch.log_softmax(ref.float(), -1)
    lq = torch.log_softmax(tt.float(), -1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    return kl, tt.argmax(-1) == ref.argmax(-1)


def _stats(kl, ok):
    if kl.numel() == 0:
        return None
    return {
        "n": int(kl.numel()),
        "kl_mean": kl.mean().item(),
        "kl_p95": torch.quantile(kl.float(), 0.95).item() if kl.numel() > 1 else kl.item(),
        "top1": ok.float().mean().item(),
    }


def compare_logits(tt, ref, role=None, offset=0, ref_rows=None, chunk=256):
    """tt: [N,V]; ref: [N,V] (aligned row by row). Positions are offset + row index, or ref_rows[row] if given.
    role: optional [S] role mask (0 prompt/user, 1 model, 2 tool output) indexed by absolute position; positions
    whose role==2 (tool output tokens being predicted... see below) are excluded from the 'scored' set.
    A row at position p predicts token p+1, so it is scored by role[p+1]; tool-output targets are excluded."""
    N = tt.shape[0]
    kls, oks = [], []
    for i in range(0, N, chunk):
        k, o = kl_top1(tt[i : i + chunk], ref[i : i + chunk])
        kls.append(k)
        oks.append(o)
    kl, ok = torch.cat(kls), torch.cat(oks)
    pos = torch.as_tensor(ref_rows) if ref_rows is not None else torch.arange(N) + offset
    rep = {"all": _stats(kl, ok), "buckets": {}}
    for lo, hi in BUCKETS:
        m = (pos >= lo) & (pos < hi)
        s = _stats(kl[m], ok[m])
        if s:
            rep["buckets"][f"{lo}-{hi if hi < 1 << 29 else 'inf'}"] = s
    if role is not None:
        nxt = pos + 1
        valid = nxt < len(role)
        r = torch.full_like(pos, -1)
        r[valid] = role[nxt[valid]]
        for nm, m in (("scored (no tool-output targets)", (r != 2) & (r >= 0)), ("model-written targets only", r == 1)):
            rep[nm] = _stats(kl[m], ok[m])
            rep[nm + " buckets"] = {}
            for lo, hi in BUCKETS:
                mm = m & (pos >= lo) & (pos < hi)
                s = _stats(kl[mm], ok[mm])
                if s:
                    rep[nm + " buckets"][f"{lo}-{hi if hi < 1 << 29 else 'inf'}"] = s
    rep["_kl_rows"] = kl
    return rep


def format_report(rep):
    f = lambda s: "n=%d KLmean=%.4f KLp95=%.4f top1=%.4f" % (s["n"], s["kl_mean"], s["kl_p95"], s["top1"])
    lines = ["all: " + f(rep["all"])]
    for k, v in rep.items():
        if k in ("all", "_kl_rows"):
            continue
        if k == "buckets" or k.endswith("buckets"):
            lines += [f"  [{k}] {b}: {f(s)}" for b, s in v.items()]
        elif v:
            lines.append(f"{k}: " + f(v))
    return "\n".join(lines)


def compare_hidden(tt, ref):
    """PCC + least-squares gain check (a uniform scale error keeps PCC ~1 but shows in gain != 1).
    Returns pcc, gain (= <tt,ref>/<ref,ref>, fit tt ~ gain*ref), rel_l2 (||tt-ref||/||ref||), rel_l2_after_gain,
    per-row min PCC, max abs error."""
    a = tt.float().reshape(-1, tt.shape[-1])
    b = ref.float().reshape(-1, ref.shape[-1])
    af, bf = a.flatten().double(), b.flatten().double()
    pcc = torch.corrcoef(torch.stack([af, bf]))[0, 1].item()
    gain = (af @ bf / (bf @ bf)).item()
    rel = ((af - bf).norm() / bf.norm()).item()
    rel_g = ((af - gain * bf).norm() / (gain * bf).norm()).item()
    ac, bc = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
    row = (ac * bc).sum(-1) / (ac.norm(dim=-1) * bc.norm(dim=-1) + 1e-30)
    return {
        "pcc": pcc,
        "gain": gain,
        "rel_l2": rel,
        "rel_l2_after_gain": rel_g,
        "row_pcc_min": row.min().item(),
        "max_abs": (a - b).abs().max().item(),
    }


if __name__ == "__main__":
    name, path = sys.argv[1], sys.argv[2]
    g = load_golden(name)
    tt = torch.load(path) if path.endswith(".pt") else None
    rep = compare_logits(tt, g["logits"][: tt.shape[0]], role=g["role"])
    print(format_report(rep))
