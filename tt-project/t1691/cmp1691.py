#!/usr/bin/env python3
"""cmp1691.py <out json> <root> <reference dir>: task 1691's velocity compare of forward 1 (CPU only, yyz2-c31u02).

A copy of tt-project/t1678/cmp1678.py with another main(): rows arm-S, arm-F, arm-P, arm-Pc against fp32 and against
arm-S; the self check is arm-S / fp32 (arm S equals the twin in bytes). The text below is task 1678's.


PCC of forward 1's video velocity (72 latent frames x 1008 rows x 96 channels) pooled over latent frames 12-42,
0-11 and 43-71 (the pools of tt-project/t1659/bf16/rowbf16.py), and the relative error per pool, for:
  twin / fp32     task 1663's device run (out/t1663/lxr-fl/v00.pt) against the authors' code on CPU in fp32
                  (in/t1663/ref/forward00.pt): must give 0.7363 / 0.9042 / 0.9386, said as `SELFCHECK ok|FAIL`
  arm-S / fp32, arm-O / fp32, arm-O / arm-S, arm-S / twin
A side that is not there gives the row "missing". Loading and row mapping are tt-project/t1663/cmp1663.py's (copied
below, unchanged): the reference's v is its last 72576 rows; a device v is aligned by offset (0 or 2016 picture rows)
and brought to the reference's sign (the device's is -1). Writes the JSON (out path `-`: no file), prints a table.
Defaults are the lane's paths; env T1691_ROOT, T1691_TWIN, T1691_REF also set them. torch on 4 threads, no ttnn.
"""
import json
import math
import os
import pickle
import sys
import types

import torch

torch.set_num_threads(4)
T = "/mnt/raid/smarton/fasth3-d30u08"
TGT, PIC, PER, NF, W = 72576, 2016, 1008, 72, 96  # target rows, picture rows, rows a latent frame, latent frames, channels
POOLS = (("12-42", (12, 43)), ("0-11", (0, 12)), ("43-71", (43, 72)))
EXPECT = {"12-42": 0.7363, "0-11": 0.9042, "43-71": 0.9386}  # twin / fp32, forward 1 (tasks 1663 and 1659)
TOL = 0.0005
NAN = float("nan")
OUT = {"flags": []}


# ---- from tt-project/t1663/cmp1663.py, unchanged ----
class _Stub:  # stands in for a pickled class this python lacks (the reference's text-state.pt holds picture objects)
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        self.__dict__["state"] = state


class _Unpickler(pickle.Unpickler):
    def find_class(self, mod, name):
        try:
            return super().find_class(mod, name)
        except (ImportError, AttributeError):
            return type(name, (_Stub,), {"__module__": mod})


_PM = types.ModuleType("pickle1663")
_PM.__dict__.update({k: getattr(pickle, k) for k in dir(pickle) if not k.startswith("__")})
_PM.Unpickler = _Unpickler


def say(s=""):
    print(s, flush=True)


def flag(s):
    if s not in OUT["flags"]:
        OUT["flags"].append(s)


def load(d, name, as_json=False):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        say("MISSING: %s" % p)
        flag("missing " + name)
        return None
    try:
        if as_json:
            with open(p) as f:
                return json.load(f)
        try:
            return torch.load(p, map_location="cpu", weights_only=False)
        except (ImportError, AttributeError):
            return torch.load(p, map_location="cpu", weights_only=False, pickle_module=_PM)
    except Exception as e:  # a cut or foreign file must not stop the other checks
        say("UNREADABLE: %s (%s: %s)" % (p, type(e).__name__, str(e)[:120]))
        flag("unreadable " + name)
        return None


def tensor(t):
    """Anything tensor-like as a float32 tensor, or None."""
    while isinstance(t, (list, tuple)) and len(t) == 1:
        t = t[0]
    if t is None:
        return None
    try:
        return torch.as_tensor(t).detach().to(torch.float32)
    except Exception:
        return None


def pick(obj, key):
    return tensor(obj.get(key)) if isinstance(obj, dict) else None


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    if a.numel() < 2 or a.numel() != b.numel():
        return NAN
    a, b = a - a.mean(), b - b.mean()
    d = a.norm() * b.norm()
    return float((a * b).sum() / d) if d > 0 else NAN


def rms(a):
    return float(a.double().pow(2).mean().sqrt()) if a.numel() else NAN


def relrms(o, r):
    d = rms(r)
    return rms(o - r) / d if d > 0 else NAN


def span(t, s):
    return t[s[0] * PER : s[1] * PER]


def fmt(v, n=4):
    return "n/a" if v is None or v != v else "%.*f" % (n, v)


def clean(o):
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o.tolist() if torch.is_tensor(o) else o


def align(name, t, ref, signed):
    """Our video tensor -> (its 72576 target rows, in the reference's sign when `signed`; its picture rows; record)."""
    if t is None or ref is None:
        say("  %s: %s" % (name, "no tensor of ours" if t is None else "no reference tensor to align against"))
        return None, None, None
    if t.dim() < 1 or t.shape[-1] != W or t.numel() < TGT * W:
        say("  %s: shape %s does not hold %d rows of %d values: skipped" % (name, tuple(t.shape), TGT, W))
        flag(name + " shape")
        return None, None, None
    a = t.reshape(-1, W)
    n = a.shape[0]
    offs = [o for o in (0, PIC) if n >= o + TGT]
    by = {o: pcc(a[o : o + TGT], ref) for o in offs}
    off = max(offs, key=lambda o: abs(by[o]) if by[o] == by[o] else -1.0)
    sign = -1 if by[off] < 0 else 1
    extra = n - off - TGT
    notfinite = int((~torch.isfinite(a)).sum())
    say(
        "  align %s: shape %s, N %d rows, offset %d (PCC by offset %s), sign %+d%s%s%s"
        % (
            name,
            tuple(t.shape),
            n,
            off,
            ", ".join("%d: %+.4f" % (o, by[o]) for o in offs),
            sign,
            " (applied)" if signed else "",
            "; %d extra rows at the end (rms %.4f)" % (extra, rms(a[off + TGT :])) if extra else "",
            "; %d values not finite" % notfinite if notfinite else "",
        )
    )
    if notfinite:
        flag(name + " has values that are not finite")
    if sign < 0 and not signed:
        flag(name + " has sign -1")
    rec = {"shape": list(t.shape), "rows": n, "offset": off, "sign": sign, "pcc_by_offset": by, "extra_rows": extra}
    return a[off : off + TGT] * (sign if signed else 1), (a[:PIC] if off == PIC else None), rec


# ---- task 1691 ----
def reference(d):
    """The fp32 reference's v of forward 1 as [72576, 96] (rowbf16.py's reference())."""
    f = load(d, "forward00.pt")
    t = pick(f, "v")
    if t is None or t.shape[-1] != W or t.numel() < TGT * W:
        say("  reference: no v of %d rows of %d in %s" % (TGT, W, d))
        return None
    return t.reshape(-1, W)[-TGT:]


def device(name, d, ref):
    """(v of forward 1 as [72576, 96] in the reference's sign, how it was mapped) of a device run, or (None, None)."""
    if not os.path.exists(os.path.join(d, "v00.pt")):
        say("  %s: no %s" % (name, os.path.join(d, "v00.pt")))
        return None, None
    f = load(d, "v00.pt")
    t = pick(f, "v") if isinstance(f, dict) else tensor(f)
    if ref is not None:
        v, _, rec = align(name + " v00", t, ref, True)  # rowbf16.py's device()
        return v, rec
    if t is None or t.shape[-1] != W or t.numel() < TGT * W:
        return None, None
    return t.reshape(-1, W)[:TGT], {"offset": 0, "sign": 1, "note": "no reference to align against: offset 0, sign kept"}


def row(a, b):
    """PCC and relative error (rms(a - b) / rms(b)) per pool, a against b; "missing" if a side is not there."""
    if a is None or b is None:
        return "missing"
    r = {name: pcc(span(a, s), span(b, s)) for name, s in POOLS}
    r["all"] = pcc(a, b)
    r["rel_err"] = {name: relrms(span(a, s), span(b, s)) for name, s in POOLS}
    r["rel_err"]["all"] = relrms(a, b)
    return r


ARMS = ("arm-S", "arm-F", "arm-P", "arm-Pc")


def main():
    args = sys.argv[1:]
    if len(args) < 3:
        say("usage: cmp1691.py <out json or -> <root with arm-*/v00.pt> <dir with the fp32 forward00.pt>")
        sys.exit(2)
    out, root, refd = args[0], args[1], args[2]
    dirs = {a: os.path.join(root, a) for a in ARMS}
    OUT.update(task=1691, what="forward 1, video velocity, PCC per pool of latent frames", pools=[p[0] for p in POOLS],
               paths=dict(dirs, fp32=refd), expected_arm_s_fp32=EXPECT, tolerance=TOL, align={})
    ref = reference(refd)
    v = {}
    for name, d in dirs.items():
        v[name], OUT["align"][name] = device(name, d, ref)
    rows = OUT["rows"] = {}
    for a in ARMS:
        rows[a + " / fp32"] = row(v[a], ref)
    for a in ARMS[1:]:
        rows[a + " / arm-S"] = row(v[a], v["arm-S"])
    say("%-14s %8s %8s %8s %8s | rel err %s" % ("forward 1, v", *[p[0] for p in POOLS], "all", " / ".join(p[0] for p in POOLS)))
    for name, r in rows.items():
        if r == "missing":
            say("%-14s missing" % name)
        else:
            say("%-14s %8s %8s %8s %8s | %s" % (name, *[fmt(r[p[0]]) for p in POOLS], fmt(r["all"]),
                                              " / ".join(fmt(r["rel_err"][p[0]]) for p in POOLS)))
    # arm S equals task 1663's twin in bytes (the job's twin.json says so), so its row must be the twin's row
    t = rows["arm-S / fp32"]
    ok = t != "missing" and all(abs(t[k] - want) < TOL for k, want in EXPECT.items())
    OUT["selfcheck"] = "ok" if ok else "FAIL"
    say("SELFCHECK %s (arm-S / fp32 must give the twin's %s within %.4f%s)" % (
        OUT["selfcheck"], " / ".join("%.4f" % EXPECT[p[0]] for p in POOLS), TOL,
        "" if t != "missing" else "; arm-S or the reference is missing"))
    if out != "-":
        with open(out + ".tmp", "w") as f:
            json.dump(clean(OUT), f, indent=1)
        os.replace(out + ".tmp", out)
        say("numbers written to %s" % out)
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
# END1691
