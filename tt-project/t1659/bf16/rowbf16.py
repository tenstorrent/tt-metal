#!/usr/bin/env python3
"""rowbf16.py [--self-check] [BF16_DIR] -- the bf16 row of arm lxr-fl, forward 1 (task #1659, RULE-BF16.md).

Reads forward 1 of three runs from the same noise and inputs:
  fp32   the authors' code on CPU in fp32      /home/smarton/fasth3/data/t1542/ref-lxr-fl-s44/forward00.pt
  bf16   the authors' code on CPU in bf16      BF16_DIR/forward00.pt (default below)
  device our device run                        /home/smarton/fasth3/data/t1663/lxr-fl/{x00,v00}.pt
and prints the PCC of v over the 72576 target rows: pooled over latent frames 12-42 (the rule's measure),
0-11 and 43-71, and per frame, for bf16 against fp32, device against fp32 (must give 0.7363) and device
against bf16. Then the rule's verdict and one line starting `FIRST:`. Writes rowbf16.json beside the bf16 dir.

--self-check: no bf16 file needed; only checks that device against fp32 reproduces 0.7363.
Run on the project host only as `tt-project/harness/bin/fasth3-cpu <python> tt-project/t1659/bf16/rowbf16.py`.
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "t1663"))
from cmp1663 import MID, PER, SHOW, TGT, W, align, load, pcc, pick, relrms, span, tensor  # noqa: E402

REF = "/home/smarton/fasth3/data/t1542/ref-lxr-fl-s44"
DEV = "/home/smarton/fasth3/data/t1663/lxr-fl"
BF16 = "/home/smarton/fasth3/data/t1659/bf16-lxr-fl-s44"
DEVICE_ROW = 0.7363  # CMP-1663b.txt, forward 1 v, frames 12-42, device against fp32
# RULE-BF16.md names its side pools "0-11 and 43-71" with the device at 0.9873 and 0.9985: those two numbers are
# CMP-1663b.txt's pools of frames 0-3 and 68-71 (cmp1663.SPANS). Both sets are reported here.
POOLS = (("0-11", (0, 12)), ("12-42", MID), ("43-71", (43, 72)), ("0-3", (0, 4)), ("68-71", (68, 72)))


def reference(d, what):
    f = load(d, "forward00.pt")
    if not isinstance(f, dict):
        sys.exit("rowbf16: no forward00.pt dict in %s (%s)" % (d, what))
    out = {}
    for q in ("x", "v"):
        t = pick(f, q)
        if t is None or t.shape[-1] != W or t.numel() < TGT * W:
            sys.exit("rowbf16: %s of %s does not hold %d rows of %d" % (q, what, TGT, W))
        out[q] = t.reshape(-1, W)[-TGT:]
    out["timestep"] = pick(f, "timestep")
    return out


def device(ref):
    out = {}
    for q, signed in (("x", False), ("v", True)):
        f = load(DEV, "%s00.pt" % q)
        t = pick(f, q) if isinstance(f, dict) else tensor(f)
        out[q], _, _ = align("device %s00" % q, t, ref[q], signed)
        if out[q] is None:
            sys.exit("rowbf16: no device %s00" % q)
    return out


def row(a, b):
    r = {name: pcc(span(a, s), span(b, s)) for name, s in POOLS}
    r["all"] = pcc(a, b)
    r["relrms 12-42"] = relrms(span(a, MID), span(b, MID))
    r["frames"] = {str(k): pcc(a[k * PER : (k + 1) * PER], b[k * PER : (k + 1) * PER]) for k in SHOW}
    return r


def show(name, r):
    print(
        "%-16s 12-42 %.4f | 0-11 %.4f | 43-71 %.4f | 0-3 %.4f | 68-71 %.4f | all %.4f | rel rms 12-42 %.4f"
        % (name, r["12-42"], r["0-11"], r["43-71"], r["0-3"], r["68-71"], r["all"], r["relrms 12-42"])
    )
    print("%-16s per frame %s" % ("", "  ".join("%s: %.4f" % (k, v) for k, v in r["frames"].items())))


def verdict(p):
    """RULE-BF16.md, on the PCC of bf16 against fp32 over latent frames 12-42."""
    if p != p:
        return "no row: the PCC is not a number"
    if p >= 0.95:
        return "bf16 arithmetic does not explain the gap (bf16 against fp32 is 0.95 or more)"
    if abs(p - DEVICE_ROW) <= 0.05:
        return "bf16 arithmetic explains the gap (within 0.05 of the device's 0.7363)"
    if p < DEVICE_ROW - 0.05:
        return "bf16 on CPU is worse than the device (below 0.6863)"
    return "bf16 arithmetic explains part of the gap: share %.2f = (1 - %.4f) / (1 - 0.7363)" % (
        (1 - p) / (1 - DEVICE_ROW),
        p,
    )


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    check = "--self-check" in sys.argv[1:]
    torch.set_num_threads(4)
    ref = reference(REF, "fp32")
    dev = device(ref)
    out = {"device_vs_fp32": row(dev["v"], ref["v"]), "x device_vs_fp32": pcc(dev["x"], ref["x"])}
    show("device / fp32", out["device_vs_fp32"])
    ok = abs(out["device_vs_fp32"]["12-42"] - DEVICE_ROW) < 0.0005
    print("device against fp32 over frames 12-42 %s the recorded 0.7363" % ("reproduces" if ok else "DOES NOT reproduce"))
    if check:
        sys.exit(0 if ok else 3)
    d = (args[0] if args else BF16).rstrip("/")
    if not os.path.exists(os.path.join(d, "DONE")):
        sys.exit("rowbf16: no DONE in %s: the bf16 forward has not ended" % d)
    bf = reference(d, "bf16")
    xd = float((bf["x"].double() - ref["x"].double()).abs().max())
    out["x bf16_vs_fp32"] = {"pcc": pcc(bf["x"], ref["x"]), "max_abs_diff": xd}
    out["timestep"] = {"fp32": brief(ref["timestep"]), "bf16": brief(bf["timestep"])}
    print("same input: x of bf16 against fp32 PCC %.6f, largest difference %.6f (bf16 rounding of the stream allowed); timestep fp32 %s, bf16 %s"
          % (out["x bf16_vs_fp32"]["pcc"], xd, out["timestep"]["fp32"], out["timestep"]["bf16"]))
    if out["x bf16_vs_fp32"]["pcc"] < 0.9999:
        print("NOT THE SAME INPUT: the row below is not valid")
        out["invalid"] = "x differs"
    out["bf16_vs_fp32"] = row(bf["v"], ref["v"])
    out["device_vs_bf16"] = row(dev["v"], bf["v"])
    show("bf16 / fp32", out["bf16_vs_fp32"])
    show("device / bf16", out["device_vs_bf16"])
    out["finite"] = bool(torch.isfinite(bf["v"]).all())
    out["verdict"] = verdict(out["bf16_vs_fp32"]["12-42"])
    out["ok_device_row"] = ok
    print("RULE: %s" % out["verdict"])
    print(
        "FIRST: forward 1 of arm lxr-fl, v over latent frames 12-42, PCC: device against fp32 %.4f, bf16 against fp32 %.4f, "
        "device against bf16 %.4f (frames 0-11: %.4f / %.4f / %.4f; frames 43-71: %.4f / %.4f / %.4f): %s. "
        "Not known: one seed, one case, forward 1 only; the CPU's bf16 kernels are not the device's."
        % (
            out["device_vs_fp32"]["12-42"], out["bf16_vs_fp32"]["12-42"], out["device_vs_bf16"]["12-42"],
            out["device_vs_fp32"]["0-11"], out["bf16_vs_fp32"]["0-11"], out["device_vs_bf16"]["0-11"],
            out["device_vs_fp32"]["43-71"], out["bf16_vs_fp32"]["43-71"], out["device_vs_bf16"]["43-71"],
            out["verdict"],
        )
    )
    p = os.path.join(os.path.dirname(d), "rowbf16.json")
    with open(p + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(p + ".tmp", p)
    print("wrote %s" % p)
    sys.exit(0 if ok and "invalid" not in out else 3)


def brief(t):
    if t is None:
        return "none"
    t = t.flatten()
    return "%.6f" % float(t[0]) if t.numel() else "empty"


if __name__ == "__main__":
    main()
