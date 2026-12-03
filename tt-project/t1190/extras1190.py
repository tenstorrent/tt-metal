"""Task 1190, listed-only figures (RULE.txt, NOT PART OF THE RULE): the device's AdaLN scale, shift and gate recovered
from its own op rows, against the authors' tables.

  python -I extras1190.py --out extras.json [--blocks 0,36] | --selftest

For each block with op rows and each op, per kind of row and per feature, a least-squares line is fitted of the
device's op output on the authors' fp32 op output before the AdaLN table is applied (norm output before scale and
shift: slope = 1 + scale, intercept = shift; attention and feed-forward output before the gate: slope = gate, no
intercept). The op's figure D then splits exactly (D^2 = table^2 + rest^2, both over the rms of the authors' fp32
value):
  table  the fitted line against the authors' fp32 value: what the device's effective scale, shift or gate changes
  rest   the device's output against its own fitted line: the op itself and rounding
The same split is made for the authors' bf16 arm (its A), and the fitted tables are compared with the authors' tables
made from the device's time embedding and from the authors' own. Reads files only; runs no block."""
import argparse
import json
from pathlib import Path

import torch

R = "/home/smarton/fasth3/data/t1161"
W = "/home/smarton/fasth3/data/t1190"
ap = argparse.ArgumentParser()
ap.add_argument("--dumps", default=f"{R}/out/lx.d/lx.d-c4-s42-blk.blocks")
ap.add_argument("--keep", default=f"{W}/keep")
ap.add_argument("--rows", default=f"{R}/cpu-force/force-extras.pt", help="task 1161's file with adaln_indices and tag")
ap.add_argument("--out", default="")
ap.add_argument("--blocks", default="")
ap.add_argument("--selftest", action="store_true")
a = ap.parse_args()
torch.set_num_threads(min(4, torch.get_num_threads()))
KINDS = ("video", "audio", "text")
bf16 = torch.bfloat16


def fit(y, r, intercept):
    """Per feature (column) least squares of y on r; returns slope, intercept and the fitted values (double)."""
    y, r = y.double(), r.double()
    if intercept:
        rm, ym = r.mean(0, keepdim=True), y.mean(0, keepdim=True)
        var = ((r - rm) ** 2).sum(0)
        s = ((r - rm) * (y - ym)).sum(0) / var.clamp_min(1e-30)
        b = ym[0] - s * rm[0]
    else:
        var = (r * r).sum(0)
        s = (r * y).sum(0) / var.clamp_min(1e-30)
        b = torch.zeros_like(s)
    return s, b, r * s + b, int((var < 1e-20).sum())


def rel(x, ref):
    x, ref = x.double(), ref.double()
    return float((x - ref).norm() / ref.norm())


def split(y, y32, r, intercept):
    s, b, line, flat = fit(y, r, intercept)
    den = y32.double().norm()
    return {"table": float((line - y32.double()).norm() / den), "rest": float((y.double() - line).norm() / den),
            "whole": float((y.double() - y32.double()).norm() / den), "flat_features": flat}, s, b


def one_op(kind_rows, index, y_dev, y16, r32, tabs, intercept):
    """tabs: {'dev_temb': (mult, add), 'bf16': (mult, add), 'this_temb': (mult, add)}; each table (rows, features);
    mult is the scale (norms: the line's slope is 1 + scale) or the gate; add is the shift or None."""
    res = {}
    for i, kind in enumerate(KINDS):
        m = kind_rows == i
        if int(m.sum()) < 8:
            continue
        g = index[m].unique()
        if len(g) != 1:
            res[kind] = {"skipped": f"{len(g)} AdaLN table rows in this kind"}
            continue
        g = int(g[0])
        mult, add = (t[g].double() if t is not None else None for t in tabs["dev_temb"])
        one = 1.0 if intercept else 0.0
        y32 = r32[m].double() * (one + mult) + (add if add is not None else 0.0)
        d, s_d, b_d = split(y_dev[m], y32, r32[m], intercept)
        b, s_b, b_b = split(y16[m], y32, r32[m], intercept)
        row = {"dev": d, "bf16": b, "table_row": g, "fit_vs_dev_temb": {}, "fit_vs_this_temb": {},
               "bf16_fit_vs_dev_temb": {}}
        names = ("scale", "shift") if intercept else ("gate",)
        for name, got_d, got_b, j in zip(names, (s_d - one, b_d), (s_b - one, b_b), (0, 1)):
            row["fit_vs_dev_temb"][name] = rel(got_d, tabs["dev_temb"][j][g])
            row["fit_vs_this_temb"][name] = rel(got_d, tabs["this_temb"][j][g])
            row["bf16_fit_vs_dev_temb"][name] = rel(got_b, tabs["dev_temb"][j][g])
        res[kind] = row
    return res


def selftest():
    torch.manual_seed(0)
    n, c = 600, 64
    kind_rows = torch.arange(n) % 3
    index = kind_rows.clone()
    r = torch.randn(n, c)
    scale, shift = 0.3 * torch.randn(3, c), 0.2 * torch.randn(3, c)
    off = scale * 1.05                      # the made-up device's scale table is 5% off
    y32 = r * (1 + scale[index]) + shift[index]
    y_dev = (r * (1 + off[index]) + shift[index]).to(bf16).float()
    y16 = y32.to(bf16).float()
    tabs = {"dev_temb": (scale, shift), "this_temb": (off, shift)}
    res = one_op(kind_rows, index, y_dev, y16, r, tabs, True)
    for kind in KINDS:
        v = res[kind]
        assert abs(v["dev"]["whole"] ** 2 - v["dev"]["table"] ** 2 - v["dev"]["rest"] ** 2) < 1e-9, v
        assert 0.045 < v["fit_vs_dev_temb"]["scale"] < 0.055 and v["fit_vs_this_temb"]["scale"] < 0.003, v
        assert v["dev"]["table"] > 5 * v["dev"]["rest"] and v["bf16"]["table"] < v["bf16"]["rest"], v
    gate = 0.5 * torch.randn(3, c)
    u32 = r * gate[index]
    res = one_op(kind_rows, index, (u32 * 0.97).to(bf16).float(), u32.to(bf16).float(), r,
                 {"dev_temb": (gate, None), "this_temb": (gate * 0.97, None)}, False)
    for kind in KINDS:
        v = res[kind]
        assert 0.029 < v["fit_vs_dev_temb"]["gate"] < 0.031 and v["fit_vs_this_temb"]["gate"] < 0.002, v
        assert 0.029 < v["dev"]["table"] < 0.031 and v["bf16"]["table"] < 0.002, v
    print("EXTRAS SELFTEST OK")


if a.selftest:
    selftest()
    raise SystemExit(0)

src, keep = Path(a.dumps), Path(a.keep)


def dev(name):
    return torch.load(src / f"{name}.pt", weights_only=True)


rows = torch.load(a.rows, weights_only=True)
index, kind_rows = rows["adaln_indices"].long(), rows["tag"].long()
n = index.shape[0]
want = [int(v) for v in a.blocks.split(",") if v != ""]
ks = want or sorted(int(p.name[1:3]) for p in keep.glob("b??.ops.pt"))
report = {"dumps": str(src), "keep": str(keep), "rows": n,
          "rows_per_kind": {kind: int((kind_rows == i).sum()) for i, kind in enumerate(KINDS)}, "blocks": {}}
out = Path(a.out) if a.out else None
for k in ks:
    ops = torch.load(keep / f"b{k:02d}.ops.pt", weights_only=True)
    tab = torch.load(keep / f"tab{k:02d}.pt", weights_only=True)
    names = list(tab["names"])

    def table(arm, name):
        t = tab[arm][names.index(name)]
        return t.reshape(-1, t.shape[-1])

    x = (dev("in.all")[:n] if k == 0 else dev(f"b{k - 1:02d}")).float()
    n1_dev, h1_dev, n2_dev, o_dev = (dev(f"b{k:02d}{sfx}").float() for sfx in (".n1", ".h1", ".n2", ""))
    o32, o16 = ops["fp32"], ops["bf16"]
    x16, h16 = x.to(bf16), h1_dev.to(bf16)
    t16 = {name: table("bf16", name).index_select(0, index) for name in names}
    # the bf16 arm's op outputs, put together in bf16 as fwd1190.py's ops() does
    n1_16 = (o16["r1"] * (1.0 + t16["scale_msa"]) + t16["shift_msa"]).float()
    u1_16 = (x16 + t16["gate_msa"] * o16["at"]).float() - x
    n2_16 = (o16["r2"] * (1.0 + t16["scale_mlp"]) + t16["shift_mlp"]).float()
    u2_16 = (h16 + t16["gate_mlp"] * o16["f"]).float() - h1_dev

    def tabs(mult, add):
        return {arm: (table(arm, mult), table(arm, add) if add else None)
                for arm in ("fp32", "this_temb")}

    def named(d):
        return {"dev_temb": d["fp32"], "this_temb": d["this_temb"]}

    report["blocks"][f"{k:02d}"] = {
        "norm1": one_op(kind_rows, index, n1_dev, n1_16, o32["r1"], named(tabs("scale_msa", "shift_msa")), True),
        "attention": one_op(kind_rows, index, h1_dev - x, u1_16, o32["at"], named(tabs("gate_msa", None)), False),
        "norm2": one_op(kind_rows, index, n2_dev, n2_16, o32["r2"], named(tabs("scale_mlp", "shift_mlp")), True),
        "ff": one_op(kind_rows, index, o_dev - h1_dev, u2_16, o32["f"], named(tabs("gate_mlp", None)), False),
    }
    print(f"extras: block {k} done", flush=True)
    if out is not None:
        tmp = Path(str(out) + ".tmp")
        tmp.write_text(json.dumps(report, indent=1) + "\n")
        tmp.rename(out)
if out is None:
    print(json.dumps(report, indent=1))
