"""Score a TT logits file against an fp32 reference file (same layout, see make_reference.py).

  python -m models.autoports.qwen_qwen4_35b_a3b.reference.accuracy.score REF.pt TT.pt [--json out.json]

TT.pt must hold `positions` (int64 [M'], logits after token_ids[p]) and `logits` ([M', V], any float dtype) for a
subset of or all the reference positions (matched by position); `token_ids` if present must equal the reference's.
Only reference-`scored` positions count (tool-output and scaffold targets are excluded).
Prints, per position bucket and overall: n, KL(fp32 || tt) mean and p95, top-1 agreement (argmax tt == argmax fp32),
plus the same by token category and the TT top-1 hit rate against the text.
"""

import argparse
import json

import torch

BUCKETS = [0, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 1 << 30]
CAT = {0: "system", 1: "user", 2: "assistant"}


def kl_rows(ref_logits, tt_logits, chunk=64):
    out = []
    for i in range(0, len(ref_logits), chunk):
        lp = torch.log_softmax(ref_logits[i : i + chunk].double(), -1)
        lq = torch.log_softmax(tt_logits[i : i + chunk].double(), -1)
        out.append((lp.exp() * (lp - lq)).sum(-1))
    return torch.cat(out)


def summarize(kl, agree):
    if len(kl) == 0:
        return None
    return {
        "n": len(kl),
        "kl_mean": kl.mean().item(),
        "kl_p95": torch.quantile(kl.float(), 0.95).item(),
        "top1": agree.float().mean().item(),
    }


def score(ref_path, tt_path):
    ref, tt = torch.load(ref_path), torch.load(tt_path)
    if "token_ids" in tt:
        n = min(len(tt["token_ids"]), len(ref["token_ids"]))
        assert torch.equal(tt["token_ids"][:n], ref["token_ids"][:n]), "TT file is for different tokens"
    rpos = {int(p): i for i, p in enumerate(ref["positions"].tolist())}
    ri, ti = [], []
    for j, p in enumerate(tt["positions"].tolist()):
        i = rpos.get(int(p))
        if i is not None and bool(ref["scored"][i]):
            ri.append(i)
            ti.append(j)
    assert ri, "no common scored positions"
    ri, ti = torch.tensor(ri), torch.tensor(ti)
    rl, tl = ref["logits"][ri].float(), tt["logits"][ti].float()
    kl = kl_rows(rl, tl)
    agree = rl.argmax(-1) == tl.argmax(-1)
    pos = ref["positions"][ri]
    tgt = ref["target_ids"][ri]
    cats = ref["categories"][pos + 1].long()
    res = {"overall": summarize(kl, agree), "buckets": {}, "categories": {}}
    res["overall"]["tt_top1_vs_text"] = (tl.argmax(-1) == tgt).float().mean().item()
    res["overall"]["ref_top1_vs_text"] = (rl.argmax(-1) == tgt).float().mean().item()
    for a, b in zip(BUCKETS[:-1], BUCKETS[1:]):
        m = (pos >= a) & (pos < b)
        if m.any():
            res["buckets"][f"{a}-{b if b < 1 << 30 else 'inf'}"] = summarize(kl[m], agree[m])
    for c, nme in CAT.items():
        m = cats == c
        if m.any():
            res["categories"][nme] = summarize(kl[m], agree[m])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("tt")
    ap.add_argument("--json")
    a = ap.parse_args()
    res = score(a.ref, a.tt)
    f = lambda s: f"n={s['n']:>5}  KL mean={s['kl_mean']:.5f}  p95={s['kl_p95']:.5f}  top1={100 * s['top1']:.2f}%"
    print(
        "overall      ",
        f(res["overall"]),
        f"  (tt top1 vs text {100 * res['overall']['tt_top1_vs_text']:.1f}%,"
        f" fp32 {100 * res['overall']['ref_top1_vs_text']:.1f}%)",
    )
    for k, v in res["buckets"].items():
        print(f"pos {k:<12}", f(v))
    for k, v in res["categories"].items():
        print(f"cat {k:<12}", f(v))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
