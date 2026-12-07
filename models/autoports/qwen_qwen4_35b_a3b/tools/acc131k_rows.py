# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Rows of tools/acc131k.py score (CPU only, no ttnn; runs in either venv):

  python -m models.autoports.qwen_qwen4_35b_a3b.tools.acc131k_rows --tt /home/ubuntu/bringup/ref_ab/tt/<tag>

Inputs: <tt>/long131_B1.pt and <tt>/{reasoning,code,agentic}_B1.pt (device logits, scorer TT format), the fp32
reference --ref (long131.pt, make_reference long131) and A's short references (--short-ref), optionally the v1 CPU
emulation of long131 (--v1: tools/precision_study --text long131 --variants dense8_exp8_gr16).

Rows (scored positions only: user / system / model-written targets), each with n, KL(fp32 || device) mean [95 %
bootstrap, 2000 resamples], KL p95, top-1 agreement with fp32 [95 % Wilson]:
  short pooled         reasoning + code + agentic from the first assistant token (same build, same job): sets the bound
  prompt 32768-65536 / 65536-131200 / 32768-131200   sampled user-text positions, logits of a served prefill chunk end
  response >=131072    every model-written response position, teacher-forced served decode
Bounds (fixed before any device number was scored):
  long rule (skill: long positions within ~2 pt of short-context top-1 and a similar KL; A's tests/test_generator_accuracy
  rule, unchanged): KL mean <= 1.25 x short pooled KL mean and top-1 >= short pooled top-1 - 2 pt. Applies to the
  response row (model-written text, the same kind as the short pooled rows).
  v1 rule (A's per-text rule, when --v1 exists; every long131 row, same positions): KL mean <= max(1.25 x v1, v1 + 0.02)
  and top-1 >= v1 - 1.5 pt. The prompt rows (pasted source = user text) have no bound without v1: user text is not
  comparable to the short pooled (assistant) rows (A: fp32-vs-device user-text KL 0.1-1.5 at 2-32K).
Out of bounds (point estimate, as A's gate) = DEFECT; the intervals say whether n resolves it.
"""

import argparse
import json
import math
import os

import torch

from models.autoports.qwen_qwen4_35b_a3b.reference.accuracy.score import kl_rows, score

SHORT = ("reasoning", "code", "agentic")
P_LONG = 131072


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def boot_mean(x, nb=2000, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(x), (nb, len(x)), generator=g)
    m = x[idx].mean(1)
    return torch.quantile(m, 0.025).item(), torch.quantile(m, 0.975).item()


def per_position(ref, tt_path, v1=None):
    """scored positions common to ref and the device file: (positions, kl, agree, v1 kl, v1 agree)"""
    t = torch.load(tt_path, mmap=True)
    if "token_ids" in t:
        n = min(len(t["token_ids"]), len(ref["token_ids"]))
        assert torch.equal(t["token_ids"][:n], ref["token_ids"][:n]), "device file is for different tokens"
    rpos = {int(p): i for i, p in enumerate(ref["positions"].tolist())}
    vpos = {int(p): i for i, p in enumerate(v1["positions"].tolist())} if v1 is not None else {}
    ri, ti, vi = [], [], []
    for j, p in enumerate(t["positions"].tolist()):
        i = rpos.get(int(p))
        if i is None or not bool(ref["scored"][i]) or (v1 is not None and int(p) not in vpos):
            continue
        ri.append(i)
        ti.append(j)
        vi.append(vpos.get(int(p), 0))
    ri, ti = torch.tensor(ri), torch.tensor(ti)
    rl, tl = ref["logits"][ri].float(), t["logits"][ti].float()
    out = dict(pos=ref["positions"][ri], kl=kl_rows(rl, tl), agree=rl.argmax(-1) == tl.argmax(-1))
    if v1 is not None:
        vl = v1["logits"][torch.tensor(vi)].float()
        out.update(v1_kl=kl_rows(rl, vl), v1_agree=rl.argmax(-1) == vl.argmax(-1))
    return out


def stats(kl, agree):
    n = len(kl)
    k = int(agree.sum())
    lo, hi = boot_mean(kl.double())
    wl, wh = wilson(k, n)
    return dict(n=n, kl_mean=kl.mean().item(), kl_lo=lo, kl_hi=hi, kl_p95=torch.quantile(kl.float(), 0.95).item(),
                top1=k / n, t1_lo=wl, t1_hi=wh)  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tt", required=True)
    ap.add_argument("--ref", default="/home/ubuntu/bringup/ref_ab/accuracy/long131.pt")
    ap.add_argument("--short-ref", default="/home/ubuntu/bringup/ref/accuracy")
    ap.add_argument("--v1", default="/home/ubuntu/bringup/ref_ab/v1/long131_dense8_exp8_gr16.pt")
    a = ap.parse_args()
    if not os.path.exists(a.ref) or "logits" not in torch.load(a.ref, mmap=True):
        print(f"[acc131k_rows] no fp32 reference logits at {a.ref} yet: device files kept in {a.tt}, rescore later")
        return
    rows = []
    sh = []
    for c in SHORT:
        f = f"{a.tt}/{c}_B1.pt"
        if os.path.exists(f):
            d = score(f"{a.short_ref}/{c}.pt", f)["overall"]
            sh.append(d)
            rows.append(dict(name=f"short {c}", n=d["n"], kl_mean=d["kl_mean"], kl_p95=d["kl_p95"], top1=d["top1"]))
    bound_long = None
    if sh:
        n = sum(s["n"] for s in sh)
        skl = sum(s["kl_mean"] * s["n"] for s in sh) / n
        st1 = sum(s["top1"] * s["n"] for s in sh) / n
        rows.append(dict(name="short pooled", n=n, kl_mean=skl, kl_p95=float("nan"), top1=st1,
                         t1_lo=wilson(round(st1 * n), n)[0], t1_hi=wilson(round(st1 * n), n)[1]))  # fmt: skip
        bound_long = (1.25 * skl, st1 - 0.02)
    ref = torch.load(a.ref, mmap=True)
    v1 = torch.load(a.v1, mmap=True) if a.v1 and os.path.exists(a.v1) else None
    pp = per_position(ref, f"{a.tt}/long131_B1.pt", v1)
    pos = pp["pos"]
    asst = ref["categories"][pos + 1] == 2  # target is model-written (the response)
    assert bool((pos[asst] >= P_LONG).all()), "a response position below accuracy_long"
    sel = {
        "long131 prompt 32768-65536": ~asst & (pos >= 32768) & (pos < 65536),
        "long131 prompt 65536-131200": ~asst & (pos >= 65536),
        "long131 prompt 32768-131200": ~asst & (pos >= 32768),
        "long131 response >=131072": asst,
    }
    defects = []
    for name, m in sel.items():
        if not m.any():
            continue
        r = dict(name=name, **stats(pp["kl"][m], pp["agree"][m]), checks=[])
        if name.endswith("response >=131072") and bound_long:
            r["checks"].append(("long", bound_long[0], bound_long[1]))
        if v1 is not None:
            vk, vt = pp["v1_kl"][m].mean().item(), pp["v1_agree"][m].float().mean().item()
            r["v1"] = (vk, vt)
            r["checks"].append(("v1", max(1.25 * vk, vk + 0.02), vt - 0.015))
            dk = (pp["kl"][m] - pp["v1_kl"][m]).double()
            r["paired_dkl"] = (dk.mean().item(), *boot_mean(dk))
            r["discordant"] = (int((pp["agree"][m] & ~pp["v1_agree"][m]).sum()),
                               int((~pp["agree"][m] & pp["v1_agree"][m]).sum()))  # fmt: skip
        r["ok"] = all(r["kl_mean"] <= kb and r["top1"] >= tb for _, kb, tb in r["checks"])
        if r["checks"] and not r["ok"]:
            defects.append(name)
        rows.append(r)
    print("| row | n | KL mean [95 %] | KL p95 | top-1 [95 %] | bound KL / top-1 (rule) | v1 KL / top-1 | |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        kl = f"{r['kl_mean']:.4f}" + (f" [{r['kl_lo']:.4f}, {r['kl_hi']:.4f}]" if "kl_lo" in r else "")
        t1 = f"{100 * r['top1']:.2f} %" + (f" [{100 * r['t1_lo']:.1f}, {100 * r['t1_hi']:.1f}]" if "t1_lo" in r else "")
        b = "; ".join(f"{kb:.4f} / {100 * tb:.2f} % ({k})" for k, kb, tb in r.get("checks", [])) or "-"
        v = f"{r['v1'][0]:.4f} / {100 * r['v1'][1]:.2f} %" if "v1" in r else "-"
        verdict = "-" if not r.get("checks") else ("ok" if r["ok"] else "DEFECT")
        print(f"| {r['name']} | {r['n']} | {kl} | {r['kl_p95']:.4f} | {t1} | {b} | {v} | {verdict} |")
    for r in rows:
        if "paired_dkl" in r:
            d = r["paired_dkl"]
            print(f"{r['name']}: paired device - v1 KL {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}], top-1 discordant "
                  f"(device-only / v1-only correct) {r['discordant'][0]} / {r['discordant'][1]}")  # fmt: skip
    print("DEFECTS:", defects if defects else "none")
    json.dump(rows, open(f"{a.tt}/acc131k_rows.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
