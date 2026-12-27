# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Does the verify pass lose tokens that fp32 is sure of more often than the one-user program does? Host only, from stored results.

  python tests/spec_sure.py [own] [long] [read=DIR ...]
  own:   own_chem, own_quantum, own_phys, own_bio: <work>/spec/own_pass.npz (tests/test_spec.py own) and <work>/own/device_<text>.npz (tests/test_model.py)
  long:  own_swe32k: <work>/spec/long_own_swe32k_{1,2}.npz (tests/test_spec_long.py)
  read:  DIR/<name>_<P>.npz of tests/test_spec_read.py: text that the model did not write
  HY41_ONE=DIR, HY41_SPEC_OUT=DIR: in place of <work>/own (the one-user program's logits) and <work>/spec (the pass's results), for other experts' weights

The rule, fixed on 2026-12-27 before any of these counts was made. It blocks HY41_SPEC=3:
  sure:  fp32 gives its first choice more than 0.9. A program loses the token if it gives it less than 0.5.
  1. model-written text, the four own_* and run 1 of own_swe32k together: mean over all positions of KL(fp32 || pass) - KL(fp32 || one user) above +0.0005
  2. the same positions: of the sure tokens that one program loses and the other keeps, those lost by the pass are too many for a fair coin: exact
     one-sided sign test, p below 0.05
  3. read text (files of own_131k's prompt): the sign test of 2 on its own
Fewer than 5 such tokens can never reach 0.05: then the line says NO EVIDENCE, which is not a pass, and gives the rate that is excluded at 95 %.
Run 2 of own_swe32k starts from a prefill, its one-user side does not: printed, not judged. The other direction is counted too: sure tokens of a
program (over 0.9) that fp32 gives less than 0.5.
Where only KL and top-1 of the pass were kept: another first choice than fp32's means less than 0.5; the same one with a KL that 0.5 could give
(KL >= p ln 2p + (1-p) ln 2(1-p)) is counted as lost by the pass, against it."""
import os, sys, zipfile
from math import comb
from pathlib import Path

import numpy as np
import torch

WORK = Path("/home/ttuser/bringup-hy41-opus56/work")


def places():
    """-> where the one-user program's logits are and where the pass's results go; both sides have to come from the same weights"""
    one, out = os.environ.get("HY41_ONE"), os.environ.get("HY41_SPEC_OUT")
    # the results in the two standard folders are of the plain weights, which have to be asked for by name since the fitted ones are the default (tt/weights/image.py)
    assert (one and out) or os.environ.get("HY41_EXPERTS") == "plain", "HY41_EXPERTS=plain, or HY41_ONE and HY41_SPEC_OUT name the results of the other experts' weights"
    return Path(one or WORK / "own"), Path(out or WORK / "spec")


def member(path, name):
    """an array of an uncompressed .npz, mapped (as in tests/test_spec_long.py, whose imports would open the boards)"""
    with zipfile.ZipFile(path) as z:
        i = z.getinfo(name + ".npy")
        assert i.compress_type == zipfile.ZIP_STORED
    with open(path, "rb") as f:
        f.seek(i.header_offset + 26)
        a, b = np.frombuffer(f.read(4), np.uint16)
        f.seek(i.header_offset + 30 + int(a) + int(b))
        v = np.lib.format.read_magic(f)
        shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(f)
        assert not fortran
        return np.memmap(path, dtype, "r", f.tell(), shape)


def sign(a, b):
    """P(at least a of a + b) for a fair coin"""
    return sum(comb(a + b, k) for k in range(a, a + b + 1)) / 2 ** (a + b)


def above(k, n):
    """95 % upper limit of a rate, k of n seen (Clopper-Pearson, one-sided)"""
    lo, hi = k / n, 1.0
    for _ in range(60):
        q = (lo + hi) / 2
        lo, hi = (q, hi) if sum(comb(n, i) * q**i * (1 - q) ** (n - i) for i in range(k + 1)) > 0.05 else (lo, q)
    return hi


def judge(name, pos, sure, lost, one, d=None, judged=True):
    """lost, one: bool per position, lost by the pass and by the one-user program. d: difference of the KLs. -> does it block"""
    a, b, both, n = int((sure & lost & ~one).sum()), int((sure & ~lost & one).sum()), int((sure & lost & one).sum()), int(sure.sum())
    p, bad = sign(a, b), []
    word = "WRONG" if p < 0.05 else "ok" if a + b >= 5 else f"NO EVIDENCE (fewer than 5; the pass alone loses at most {above(a, n):.1e} of the sure tokens at 95 %)"
    if d is not None:
        m = np.array([x.mean() for x in np.array_split(d, max(2, len(d) // 32))])
        print(f"RES {name}: {len(d)} positions, KL pass - one user {d.mean():+.5f} (+- {1.96 * m.std(ddof=1) / len(m) ** 0.5:.5f}), at most +0.0005{': ' + ('ok' if d.mean() <= 0.0005 else 'WRONG') if judged else ', not judged'}", flush=True)
        bad.append(d.mean() > 0.0005)
    print(f"RES {name}: {n} sure tokens; lost by both {both}, by the pass alone {a}, by the one-user program alone {b}; sign test p {p:.3f}: {word if judged else 'not judged'}", flush=True)
    print(f"RES {name}: lost by the pass alone at {pos[sure & lost & ~one][:20].tolist()}, by the one-user program alone at {pos[sure & ~lost & one][:20].tolist()}", flush=True)
    return judged and (p < 0.05 or any(bad))


def probs(ref, one):
    """-> p of fp32's first choice in fp32 and in the program, the program's first choice's p in itself and in fp32, KL, same first choice"""
    out = []
    for s in range(0, len(ref), 64):
        a, b = (torch.from_numpy(np.array(x[s : s + 64], np.float32)).double().log_softmax(-1) for x in (ref, one))
        (pa, t), (pb, u) = a.max(-1), b.max(-1)
        out.append(torch.stack([pa.exp(), b.gather(1, t[:, None])[:, 0].exp(), pb.exp(), a.gather(1, u[:, None])[:, 0].exp(), (a.exp() * (a - b)).sum(-1), (t == u).double()]))
    return torch.cat(out, 1).numpy()


def from_kl(p, kl, top1):
    """lost by the pass, from KL and top-1 alone -> surely, possibly"""
    with np.errstate(divide="ignore", invalid="ignore"):
        least = p * np.log(2 * p) + np.where(p < 1, (1 - p) * np.log(2 * (1 - p)), 0)
    return top1 == 0, (top1 == 1) & (kl >= least)


def main(what):
    torch.set_num_threads(4)
    from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden

    (home, out), al, bad = places(), [], []

    def text(name, pos, kl, top1, stored=None, p=None):
        g, z = Golden(name), np.load(home / f"device_{name}.npz")
        if name == "own_swe32k":  # 8 GB: mapped
            z = {k: member(home / f"device_{name}.npz", k) for k in ("pos", "logits")}
        at, row = {int(p): i for i, p in enumerate(z["pos"])}, {int(p): i for i, p in enumerate(np.asarray(g.logit_positions()))}
        one, ref, r = z["logits"], g.logits(), []
        for s in range(0, len(pos), 512):
            q = pos[s : s + 512]
            r.append(probs(np.asarray(ref[[row[int(p)] for p in q]]), np.asarray(one[[at[int(p)] for p in q]])))
        r = np.concatenate(r, 1)
        if stored is not None:
            print(f"RES {name}: KL of the one-user program here and in the stored result differ by at most {np.abs(r[4] - stored).max():.1e}", flush=True)
        sure, one_lost = r[0] > 0.9, r[1] < 0.5
        yes, maybe = from_kl(r[0], kl, top1) if p is None else (p < 0.5, np.zeros(len(p), bool))  # p: kept by later runs
        print(f"RES {name}: {len(pos)} positions; lost by the pass for certain {int((sure & yes).sum())}, possibly {int((sure & maybe).sum())} more; the one-user program sure, fp32 below 0.5: {int(((r[2] > 0.9) & (r[3] < 0.5)).sum())}", flush=True)
        return pos, sure, yes | maybe, one_lost, kl - r[4]

    if "own" in what:
        z = np.load(out / "own_pass.npz")
        for name in ("own_chem", "own_quantum", "own_phys", "own_bio"):
            al.append(text(name, z[f"{name}_pos"], z[f"{name}_kl"], z[f"{name}_top1"].astype(float), p=z[f"{name}_p"] if f"{name}_p" in z.files else None))
            judge(name, *al[-1], judged=False)
    if "long" in what:
        for run in (1, 2):
            z = np.load(out / f"long_own_swe32k_{run}.npz")
            x = text("own_swe32k", z["pos"], z["res"][:, 0], z["res"][:, 1], z["res"][:, 2], z["p"] if "p" in z.files else None)
            judge(f"own_swe32k run {run}", *x, judged=False)
            if run == 1:
                al.append(x)
    if al:
        bad.append(judge("model-written, together", *(np.concatenate(x) for x in zip(*al))))
    for d in [w[5:] for w in what if w.startswith("read=")]:
        got = []
        for f in sorted(Path(d).glob("*.npz")):
            z = np.load(f)
            r = z["pass"], z["one"]  # [6, n] of probs: fp32 and the pass, fp32 and the one-user program
            for who, y in zip(("pass", "one-user program"), r):
                print(f"RES {f.stem}, {who}: KL {y[4].mean():.4f} median {np.median(y[4]):.4f}, top-1 {100 * y[5].mean():.2f}; sure of a token that fp32 gives less than 0.5: {int(((y[2] > 0.9) & (y[3] < 0.5)).sum())}", flush=True)
            got.append((z["pos"], r[0][0] > 0.9, r[0][1] < 0.5, r[1][1] < 0.5, r[0][4] - r[1][4]))
            judge(f.stem, *got[-1], judged=False)
        assert got, d
        x = [np.concatenate(y) for y in zip(*got)]
        judge("read text, together, KL for information", *x, judged=False)
        bad.append(judge("read text, together", *x[:4]))
    print(f"RES {'BLOCKS' if any(bad) else 'does not block'} by these rules", flush=True)
    sys.exit(any(bad))


if __name__ == "__main__":
    main(sys.argv[1:] or ["own", "long"])
