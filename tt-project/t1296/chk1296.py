#!/usr/bin/env python3
"""Task 1296: is the forward-1 compare of ref1296.py like for like? Reads only, from files already on disk.

CPU side: this task's own saves in --ref (forward00.pt, forward01.pt, noise-*.pt, text-state.pt, start.json).
Device side: job 574's stage files (--device-prefix, .npy, allow_pickle off). No model is built and no forward runs.
Run: tt-project/harness/bin/fasth3-cpu <venv-ref>/bin/python -I tt-project/t1296/chk1296.py | tail -n 60
Tensors are loaded one at a time; 2 threads. Summary numbers only; the full rows go to --out (json).
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(2)
ap = argparse.ArgumentParser()
ap.add_argument("--ref", default="/home/smarton/fasth3/data/t1296/ref/ex4-158-s44")
ap.add_argument("--device-prefix", default="/home/smarton/fasth3/data/t1292/out/pin/pin-fp-d-s44.st-")
ap.add_argument("--out", default="/home/smarton/fasth3/data/t1296/fwd1-check.json")
ap.add_argument("--grid", default="24x42")  # packed rows of one latent frame
a = ap.parse_args()
ref, R = Path(a.ref), {}
GH, GW = (int(v) for v in a.grid.split("x"))
PER = GH * GW


def dev(name):
    return torch.from_numpy(np.load(f"{a.device_prefix}{name}.npy", allow_pickle=False)).double()


def cpu(name):
    return torch.load(ref / name, weights_only=True)


def pcc(x, y):
    x, y = x.double().flatten(), y.double().flatten()
    x, y = x - x.mean(), y - y.mean()
    return float((x @ y) / (x.norm() * y.norm()).clamp_min(1e-30))


def rel(c, d):
    return float((c.double() - d.double()).norm() / c.double().norm().clamp_min(1e-30))


def mx(c, d):
    return float((c.double() - d.double()).abs().max())


def bf16(x):
    return x.float().to(torch.bfloat16).double()


def say(key, text, **row):
    R[key] = dict(text=text, **row)
    print(f"{key}: {text}", flush=True)


start = json.loads((ref / "start.json").read_text())
sv, sa = start["video_sigmas"], start["audio_sigmas"]
fv, fa = sv[0] / (sv[0] - sv[1]), sa[0] / (sa[0] - sa[1])

# ---- forward-1 inputs: start noise, layout -------------------------------------------------------------------------
f0 = cpu("forward00.pt")
x, xa = f0["x"].double().reshape(-1, f0["x"].shape[-1]), f0["xa"].double().reshape(-1, f0["xa"].shape[-1])
v0 = f0["v"].double().reshape(-1, f0["v"].shape[-1])
t0 = f0["timestep"]
d_in, d_in_a = dev("in-video"), dev("in-audio")
n = start["video_rows"]
nc = x.shape[0] - n
say("layout", f"CPU rows {tuple(x.shape)} + audio {tuple(xa.shape)}; device rows {tuple(d_in.shape)} + audio "
              f"{tuple(d_in_a.shape)}; picture rows first ({nc}), then {n} video rows = {n // PER} latent frames x {PER}",
    cpu_timestep_shape=None if t0 is None else list(t0.shape),
    cpu_timestep_unique=None if t0 is None else sorted(set(round(float(t), 6) for t in t0.flatten().tolist()))[:8])
say("noise-video", f"forward-1 video rows, CPU against device host rows: max abs diff {mx(x[nc:], d_in[nc:]):.3g}",
    max_abs=mx(x[nc:], d_in[nc:]))
say("noise-audio", f"forward-1 audio rows: max abs diff {mx(xa, d_in_a[-xa.shape[0]:]):.3g}",
    max_abs=mx(xa, d_in_a[-xa.shape[0]:]))
dev0 = dev("dev0-video")
say("state-bf16", f"the device holds the state in bf16: its copy before forward 1 against its own host rows rel L2 "
                  f"{rel(d_in[nc:], dev0):.5f}; equal to the bf16 rounding of them: {bool((bf16(d_in[nc:]) == dev0).all())}",
    rel_l2=rel(d_in[nc:], dev0))

# ---- packing of a (1, C, T, H, W) latent into rows, found on the video noise ------------------------------------------
nv = cpu("noise-video.pt").double()
C, T, H, W = nv.shape[1:]
six = nv[0].reshape(C, T, H // 2, 2, W // 2, 2)
perm = None
for order in itertools.permutations((0, 3, 5)):
    rows = six.permute(1, 2, 4, *order).reshape(T * PER, -1)
    if mx(rows[:PER], d_in[nc:nc + PER]) == 0.0 and mx(rows, d_in[nc:]) == 0.0:
        perm = order
        break
say("packing", f"(C,T,H,W) -> rows: frames, then {GH}x{GW} cells, the 96 values in order {perm} of (channel, dy, dx): "
               f"{'bit-equal to the device rows' if perm else 'NOT FOUND'}", perm=perm)
del nv, six


def pack(z):
    c, t, h, w = z.shape[1:]
    return z[0].double().reshape(c, t, h // 2, 2, w // 2, 2).permute(1, 2, 4, *perm).reshape(t * (h // 2) * (w // 2), -1)


# ---- reference-picture rows -----------------------------------------------------------------------------------------
enc, ncond = dev("enc-video"), dev("noise-condition")
aug = 0.999
say("pic-device-form", f"device picture rows against 0.999*encode + 0.001*noise: max abs diff "
                       f"{mx(d_in[:nc], aug * enc + (1 - aug) * ncond):.3g}; encode values are bf16 values: "
                       f"{bool((bf16(enc) == enc).all())}")
if perm:
    cn = torch.cat([pack(cpu("noise-condition-first.pt")), pack(cpu("noise-condition-last.pt"))])
    say("pic-noise", f"picture conditioning noise, CPU against device: max abs diff {mx(cn, ncond):.3g}, PCC "
                     f"{pcc(cn, ncond):.5f} (it enters at weight 0.001)", max_abs=mx(cn, ncond), pcc=pcc(cn, ncond))
    cenc = (x[:nc] - (1 - aug) * cn) / aug
else:
    cenc = x[:nc]
pics = {}
for i in range(nc // PER):
    c, d = cenc[i * PER:(i + 1) * PER], enc[i * PER:(i + 1) * PER]
    e = (c - d).reshape(GH, GW, -1)
    by_row, by_col = e.pow(2).mean(dim=(1, 2)).sqrt(), e.pow(2).mean(dim=(0, 2)).sqrt()
    by_ch = (c - d).reshape(PER, -1, 4).pow(2).mean(dim=(0, 2)).sqrt() / c.reshape(PER, -1, 4).pow(2).mean(dim=(0, 2)).sqrt()
    cell = e.pow(2).sum(dim=2).flatten()
    top = float(cell.sort(descending=True).values[: max(1, PER // 100)].sum() / cell.sum())
    pics[i] = dict(rel_l2=rel(c, d), pcc=pcc(c, d), max_abs=mx(c, d), mean_cpu=float(c.mean()), mean_dev=float(d.mean()),
                   std_cpu=float(c.std()), std_dev=float(d.std()),
                   grid_row_rms=[round(float(v), 4) for v in by_row], grid_col_rms=[round(float(v), 4) for v in by_col],
                   channel_rel_min=float(by_ch.min()), channel_rel_max=float(by_ch.max()),
                   channel_rel_argmax=int(by_ch.argmax()), top1pct_cells_share=top)
    p = pics[i]
    say(f"pic-{i + 1}", f"clean encode CPU (fp32) against device: rel L2 {p['rel_l2']:.4f}, PCC {p['pcc']:.5f}, max abs "
                        f"{p['max_abs']:.3f}; mean {p['mean_cpu']:.5f} / {p['mean_dev']:.5f}, std {p['std_cpu']:.4f} / "
                        f"{p['std_dev']:.4f}; error by grid row {float(by_row.min()):.3f}-{float(by_row.max()):.3f} (max at "
                        f"{int(by_row.argmax())}), by grid column {float(by_col.min()):.3f}-{float(by_col.max()):.3f} (max at "
                        f"{int(by_col.argmax())}); by channel rel {p['channel_rel_min']:.3f}-{p['channel_rel_max']:.3f} "
                        f"(worst channel {p['channel_rel_argmax']}); top 1% of cells hold {top:.1%} of the error", **p)
say("pic-all", f"picture rows entering forward 1, CPU against device: rel L2 {rel(x[:nc], d_in[:nc]):.4f}, PCC "
               f"{pcc(x[:nc], d_in[:nc]):.5f}, max abs {mx(x[:nc], d_in[:nc]):.3f}; of the clean encodes: rel L2 "
               f"{rel(cenc, enc):.4f}, PCC {pcc(cenc, enc):.5f}", rel_l2=rel(x[:nc], d_in[:nc]), pcc=pcc(x[:nc], d_in[:nc]))
del enc, ncond

# ---- text conditioning ----------------------------------------------------------------------------------------------
try:
    ts = torch.load(ref / "text-state.pt", weights_only=True)
except Exception:  # this task's own file, written by ref1296.py into its own output folder
    ts = torch.load(ref / "text-state.pt", weights_only=False)
vals = ts["values"]
pe = vals["prompt_embeds"].double()
pe = pe.reshape(-1, pe.shape[-1])
tags = vals.get("text_token_tags")
del ts, vals
dp = dev("prompt")
dp = dp.reshape(-1, dp.shape[-1])
k = pe.shape[0]
tail = int((dp[k:].abs().sum(dim=1) > 0).sum())
row_cos = torch.nn.functional.cosine_similarity(pe, dp[:k], dim=1)
row_rel = (pe - dp[:k]).norm(dim=1) / pe.norm(dim=1).clamp_min(1e-30)
worst = int(row_rel.argmax())
text = dict(cpu_rows=k, device_rows=int(dp.shape[0]), device_nonzero_rows_past=tail, rel_l2=rel(pe, dp[:k]),
            pcc=pcc(pe, dp[:k]), max_abs=mx(pe, dp[:k]), row_cos_min=float(row_cos.min()), row_cos_median=float(row_cos.median()),
            row_rel_median=float(row_rel.median()), row_rel_max=float(row_rel.max()), row_rel_argmax=worst,
            rows_rel_over_10pct=int((row_rel > 0.1).sum()), norm_cpu=float(pe.norm()), norm_dev=float(dp[:k].norm()),
            device_is_bf16=bool((bf16(dp[:k]) == dp[:k]).all()),
            rel_l2_against_bf16_of_cpu=rel(pe, bf16(pe)),
            tags=None if tags is None else {str(int(t)): int((tags.flatten() == t).sum()) for t in tags.flatten().unique()})
say("text", f"text conditioning, CPU {k} rows against the device's first {k} of {text['device_rows']} (rows past them "
            f"non-zero: {tail}): rel L2 {text['rel_l2']:.4f}, PCC {text['pcc']:.5f}, max abs {text['max_abs']:.3f}; per "
            f"row rel median {text['row_rel_median']:.4f}, max {text['row_rel_max']:.3f} at row {worst}, rows over 10%: "
            f"{text['rows_rel_over_10pct']}; row cosine min {text['row_cos_min']:.4f}; device values are bf16: "
            f"{text['device_is_bf16']} (bf16 rounding of the CPU rows alone: rel L2 {text['rel_l2_against_bf16_of_cpu']:.4f}); "
            f"tags {text['tags']}", **text)
del pe, dp

# ---- the step and the stage read ------------------------------------------------------------------------------------
f1 = cpu("forward01.pt")
x1, x1a = f1["x"].double().reshape(-1, x.shape[-1]), f1["xa"].double().reshape(-1, xa.shape[-1])
del f1
dc = x1[nc:] - x[nc:]
vv = v0[-n:]
c = float((dc * vv).sum() / (vv * vv).sum())
say("step-cpu", f"CPU state after step 1 minus state before = {c:.6f} x model output (sigma1 - sigma0 = {sv[1] - sv[0]:.6f}), "
                f"residual {float((dc - c * vv).norm() / dc.norm()):.2e}; picture rows unchanged: max abs diff "
                f"{mx(x1[:nc], x[:nc]):.3g}", factor=c)
d1 = dev("fwd1-video")
dd = d1 - dev0
fit = float((dd * dc).sum() / (dc * dc).sum())
say("step-device", f"device stage fwd1 is the bf16 state after its step (state += (sigma0 - sigma1) x output): its change "
                   f"against the CPU change: scale {fit:.4f}, PCC {pcc(dd, dc):.4f}, rel L2 {rel(dc, dd):.4f}",
    scale=fit, pcc=pcc(dd, dc), rel_l2=rel(dc, dd))

# ---- the x0 estimate of forward 1, split ----------------------------------------------------------------------------
c0 = x[nc:] + dc * fv
e_run = d_in[nc:] + (d1 - d_in[nc:]) * fv  # as ref1296.py reads it: the device's host rows as the state before
e_dev = dev0 + dd * fv  # the device's own bf16 state before
say("x0-video", f"x0 estimate of forward 1, video rows (factor {fv:.2f}): as the run reads it rel L2 {rel(c0, e_run):.4f}, "
                f"PCC {pcc(c0, e_run):.4f}; with the device's own bf16 state before: rel L2 {rel(c0, e_dev):.4f}, PCC "
                f"{pcc(c0, e_dev):.4f}; the two device readings differ by rel L2 {rel(e_dev, e_run):.4f}; a bf16 rounding of "
                f"the CPU state after the step alone gives rel L2 {rel(c0, x[nc:] + (bf16(x1[nc:]) - x[nc:]) * fv):.4f}",
    rel_l2=rel(c0, e_run), pcc=pcc(c0, e_run), rel_l2_bf16_in=rel(c0, e_dev), pcc_bf16_in=pcc(c0, e_dev))
F = n // PER
cf, ef = c0.reshape(F, PER, -1), e_dev.reshape(F, PER, -1)
fr = [dict(frame=i, rel_l2=rel(cf[i], ef[i]), pcc=pcc(cf[i], ef[i]), mean_cpu=float(cf[i].mean()), mean_dev=float(ef[i].mean()),
           std_cpu=float(cf[i].std()), std_dev=float(ef[i].std())) for i in range(F)]
R["frames"] = fr


def band(lo, hi):
    part = fr[lo:hi]
    return (f"{lo}-{hi - 1}: rel L2 {sum(p['rel_l2'] for p in part) / len(part):.3f}, PCC "
            f"{sum(p['pcc'] for p in part) / len(part):.3f}")


cut = 37  # latent frame of frame 124 (158 frames are 47 latent frames)
idx = torch.arange(9, F, dtype=torch.double)
rl = torch.tensor([p["rel_l2"] for p in fr[9:]], dtype=torch.double)
slope = float(((idx - idx.mean()) * (rl - rl.mean())).sum() / ((idx - idx.mean()) ** 2).sum())
say("x0-by-frame", f"by latent frame: {band(0, 5)}; {band(5, 9)}; {band(9, cut)}; {band(cut, F)} (past frame 124); "
                   f"slope of rel L2 over frames 9-{F - 1}: {slope:+.4f} a frame; worst frame "
                   f"{max(fr, key=lambda p: p['rel_l2'])['frame']}, best {min(fr, key=lambda p: p['rel_l2'])['frame']}",
    slope=slope)
lo_c = cf.reshape(F, GH // 6, 6, GW // 6, 6, -1).mean(dim=(2, 4))
lo_e = ef.reshape(F, GH // 6, 6, GW // 6, 6, -1).mean(dim=(2, 4))
say("x0-coarse", f"the same after averaging 6x6 cells: rel L2 {rel(lo_c, lo_e):.4f}, PCC {pcc(lo_c, lo_e):.4f}; per frame and "
                 f"channel means: PCC {pcc(cf.mean(dim=1), ef.mean(dim=1)):.4f}; level {float(c0.mean()):.4f} / "
                 f"{float(e_dev.mean()):.4f}, std {float(c0.std()):.4f} / {float(e_dev.std()):.4f}; best scale of device on "
                 f"CPU {float((e_dev * c0).sum() / (c0 * c0).sum()):.4f}",
    rel_l2=rel(lo_c, lo_e), pcc=pcc(lo_c, lo_e))
del d1, dd, dc, c0, e_run, e_dev, cf, ef, dev0

d0a, d1a = dev("dev0-audio"), dev("fwd1-audio")
na = xa.shape[0]
c0a = xa + (x1a - xa) * fa
e0a = d0a[-na:] + (d1a[-na:] - d0a[-na:]) * fa
ka = round(na * 124 / 158)
say("x0-audio", f"x0 estimate of forward 1, audio rows (factor {fa:.1f}): rel L2 {rel(c0a, e0a):.4f}, PCC {pcc(c0a, e0a):.4f}; "
                f"rows 0-{ka - 1}: rel L2 {rel(c0a[:ka], e0a[:ka]):.4f}, PCC {pcc(c0a[:ka], e0a[:ka]):.4f}; rows {ka}-{na - 1} "
                f"(past frame 124): rel L2 {rel(c0a[ka:], e0a[ka:]):.4f}, PCC {pcc(c0a[ka:], e0a[ka:]):.4f}; a bf16 rounding of "
                f"the CPU state alone: rel L2 {rel(c0a, bf16(xa) + (bf16(x1a) - bf16(xa)) * fa):.4f}",
    rel_l2=rel(c0a, e0a), pcc=pcc(c0a, e0a))

tmp = Path(a.out + ".tmp")
tmp.write_text(json.dumps(R, indent=1))
tmp.replace(a.out)
print(f"wrote {a.out}")
