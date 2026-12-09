"""Task 1663: encoder output of our device arm against the reference's text-state.pt, row by row.

  enc1663.py <our dump dir> <reference dir>
"""
import pickle
import sys

import torch

torch.set_num_threads(4)


class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        self.__dict__["state"] = state


class _Unp(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except Exception:
            return _Stub


class _P:
    Unpickler = _Unp
    __name__ = "pickle"
    load = staticmethod(lambda f, **k: _Unp(f, **k).load())


def load(p):
    try:
        return torch.load(p, map_location="cpu", weights_only=False)
    except Exception:
        return torch.load(p, map_location="cpu", weights_only=False, pickle_module=_P)


def desc(v, d=0):
    if torch.is_tensor(v):
        return f"tensor {tuple(v.shape)} {v.dtype}"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {desc(x, d + 1)}" for k, x in list(v.items())[:30]) + "}"
    if isinstance(v, (list, tuple)):
        return f"{type(v).__name__}[{len(v)}]" + (" of " + desc(v[0], d + 1) if len(v) else "")
    return f"{type(v).__name__} {str(v)[:60]}"


def pcc(a, b):
    a = a.double() - a.double().mean(-1, keepdim=True)
    b = b.double() - b.double().mean(-1, keepdim=True)
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-30)


def runs(mask):
    out, s = [], None
    for i, m in enumerate(mask.tolist() + [False]):
        if m and s is None:
            s = i
        if not m and s is not None:
            out.append((s, i - 1))
            s = None
    return out


O, R = sys.argv[1], sys.argv[2]
o, r = load(O + "/text-state.pt"), load(R + "/text-state.pt")
r = r.get("values", r)
print("ours:", desc(o)[:1500])
print("ref :", desc(r)[:1500])
print("ref prompt:", r.get("prompt"))
oe = o["prompt_embeds"].float().reshape(-1, 5120)
re_ = r["prompt_embeds"].float().reshape(-1, 5120)
rt = r["text_token_tags"].reshape(-1)
print("ours rows", oe.shape[0], "ref rows", re_.shape[0])
on, rn = oe.norm(dim=-1), re_.norm(dim=-1)
print("ref tag runs (value 1):", runs(rt == 1)[:10])
print("our zero-norm runs:", runs(on == 0)[:10], " ref zero-norm runs:", runs(rn == 0)[:10])
n = re_.shape[0]
p = pcc(oe[:n], re_)
rel = (oe[:n] - re_).norm(dim=-1) / (rn + 1e-30)
print("rows with PCC < 0.98:", int((p < 0.98).sum()), "runs:", runs(p < 0.98)[:20])
print("rows with PCC < 0.90:", int((p < 0.90).sum()), "runs:", runs(p < 0.90)[:20])
for a, b in ((0, 8), (40, 48), (120, 128), (250, 258), (300, 308), (1000, 1004), (2012, 2024), (2280, 2288)):
    print(f"  rows {a}-{b - 1}: PCC", [round(float(x), 4) for x in p[a:b]], "ref norm", [round(float(x), 1) for x in rn[a:b]], "our norm", [round(float(x), 1) for x in on[a:b]])
print("our rows past the reference's length: norms", [round(float(x), 1) for x in on[n : n + 6]], "...", "nonzero rows", int((on[n:] > 0).sum()), "of", oe.shape[0] - n)
# are the reference's low-PCC rows constant rows (padding)? compare every such row with the reference's last text row
low = (p < 0.98).nonzero().flatten()
if len(low):
    lo, hi = int(low[0]), int(low[-1])
    print(f"low rows span {lo}-{hi}; the reference's rows there against the reference's row {hi}: PCC min", float(pcc(re_[lo : hi + 1], re_[hi : hi + 1]).min()))
    print(f"our rows there against our row {hi}: PCC min", float(pcc(oe[lo : hi + 1], oe[hi : hi + 1]).min()))
    print("rel rms of the difference there: median", float(rel[low].median()), "max", float(rel[low].max()))
for k in o:
    if k != "prompt_embeds" and torch.is_tensor(o[k]):
        v = o[k].reshape(-1)
        print("ours", k, tuple(o[k].shape), "sum", float(v.float().sum()), "runs of nonzero:", runs(v != 0)[:8])
for k in r:
    if k != "prompt_embeds" and torch.is_tensor(r[k]):
        v = r[k].reshape(-1)
        print("ref ", k, tuple(r[k].shape), "sum", float(v.float().sum()), "runs of nonzero:", runs(v != 0)[:8])
