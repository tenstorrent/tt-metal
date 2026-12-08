#!/usr/bin/env python3
"""stage1472.py OUT UNIT [UNIT ...]: the CPU stage runs of task #1472, rule line (c) "clip-start luma", stages V, M, D
(fp32, the authors' VAE class with its own tiling; t1124's venv-ref python -I -B from another directory, through
fasth3-cpu; task 1224's method, stage1224.py).
  dev        the device's own frames (Y of the lossless yuv, frames 0-21, 24, 120) of S and R0 kept as npz, so the yuv
             files can go
  enc        the start picture through the authors' one-frame vae.encode (posterior mean and std), beside the job's
             saved keyframe rows (the device's encode, one posterior sample)
  lat        latent 0 (and 1, 2, 6) of each arm's final latents against the encoded picture; the last latent against
             the last picture's rows
  m:ARM:c0   decode of latents 0-6 of ARM's final latents (frames 0-21; 0-16 are the clip's own, unblended)
  y:ARM:c0   the same with latent 0 swapped for the CPU-encoded picture (posterior mean)
  k:ARM:c0   the same with latent 0 swapped for the job's keyframe rows (the device's sample)
  m:ARM:c1   decode of latents 5-11 (frame 24 is its frame 7, past the 5 cross-faded frames)
  m:ARM:c6   decode of latents 30-41 (frame 120 is its frame 18, inside the cross-fade of chunks 6 and 7)
  still      the start picture as a 22-frame still through vae.encode (mean) and vae.decode
  rows       the table from what exists
ARM is S or R. Each tensor is kept as it is made, so a stopped run goes on where it was.
Stored levels: Y = 16 + 219/255 x luma. Means are over the frame less a 16 px border."""
import os
import sys
import time

import numpy as np
import torch
from diffusers import AutoencoderKLMiniMaxH3
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from PIL import Image

OUT, UNITS = sys.argv[1], sys.argv[2:]
VAE = "/home/smarton/models/minimax-h3/vae"
SRV = "/home/smarton/fasth3/data/t1472/out/srv"
PIC, PIC_LAST = SRV + "/fa-first.png", SRV + "/fa-last.png"
CLIP = {"S": SRV + "/srv-fafl-10-f4-eu-s44-c1", "R": SRV + "/srv-fafl-10-f3-eu-s44-c1"}
W, H, B, NKEY, TOK = 1344, 768, 16, 2016, 1008
DEV_FR = list(range(22)) + [24, 120]
G = 219.0 / 255.0
torch.set_num_threads(4)
torch.set_grad_enabled(False)
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
LOG = open(os.path.join(OUT, "stage1472.txt"), "a")
MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1, 1)
_model = []


def say(*a):
    line = " ".join(str(t) for t in a)
    print("[%5.0f s]" % (time.time() - T0), line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


def keep(path, **arrays):
    np.savez(path + ".tmp.npz", **arrays)
    os.replace(path + ".tmp.npz", path)


def model():
    if not _model:
        _model.append(AutoencoderKLMiniMaxH3.from_pretrained(VAE, torch_dtype=torch.float32).eval())
    return _model[0]


def luma(rgb):
    rgb = np.asarray(rgb, dtype=np.float64)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def stored(rgb):
    """float RGB on the 0-255 scale -> stored Y, clamped as an export clamps."""
    return 16.0 + G * luma(np.clip(rgb, 0, 255))


def inner(a):
    return a[..., B:-B, B:-B]


def stats():
    c = AutoencoderKLMiniMaxH3.load_config(VAE)
    return (torch.tensor(c["latents_mean"]).view(1, -1, 1, 1, 1), torch.tensor(c["latents_std"]).view(1, -1, 1, 1, 1))


def unpatch(rows, t):
    """[t*1008, 96] rows -> (1, 24, t, 48, 84), normalized units (packing.unpatchify_video_tokens, patch (1, 2, 2))."""
    r = torch.from_numpy(np.ascontiguousarray(rows)).float().reshape(1, t, 24, 42, 24, 1, 2, 2)
    return r.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(1, 24, t, 48, 84).contiguous()


def final(arm):
    """ARM's final latents, normalized units, (1, 24, 72, 48, 84): the rows the job passed to its decode, less the
    2016 keyframe rows in front."""
    rows = np.load(CLIP[arm] + ".lat.npy", mmap_mode="r")
    assert rows.shape == (NKEY + 72 * TOK, 96), rows.shape
    return unpatch(rows[NKEY:], 72)


def key(arm, which):
    rows = np.load(CLIP[arm] + ".key.npy")
    assert rows.shape == (NKEY, 96), rows.shape
    return unpatch(rows[which * TOK:(which + 1) * TOK], 1)


def pixels(sample):
    return ((sample.float() * STD + MEAN) * 255.0)[0].permute(1, 2, 3, 0).numpy()


def pic_tensor(path):
    img = np.asarray(Image.open(path).convert("RGB"))
    assert img.shape[:2] == (H, W), img.shape
    return (torch.from_numpy(img.copy()).permute(2, 0, 1)[None, :, None].float() / 255.0 - MEAN) / STD


def cmp(tag, a, b, ref_rms=None):
    a, b = a.double().flatten(1), b.double().flatten(1)  # (24, n)
    d = b - a
    ch = d.mean(1)
    say("%s: mean %+.4f, rms %.4f (rms of the reference %.3f), cosine %.4f, largest channel mean %+.3f (channel %d)" % (
        tag, d.mean(), d.pow(2).mean().sqrt(), a.pow(2).mean().sqrt(), (a * b).sum() / (a.norm() * b.norm()),
        ch[ch.abs().argmax()], int(ch.abs().argmax())))


def u_dev():
    for arm in CLIP:
        path = "%s/dev.%s.npz" % (OUT, arm)
        if os.path.exists(path):
            continue
        v = np.memmap(CLIP[arm] + ".yuv", np.uint8, "r").reshape(-1, H * 3 // 2, W)
        assert v.shape[0] == 243, v.shape
        keep(path, y=np.stack([np.asarray(v[f, :H]) for f in DEV_FR]), frames=np.array(DEV_FR))
        say("kept the device's Y of frames 0-21, 24, 120 of", arm)


def dev(arm, f):
    d = np.load("%s/dev.%s.npz" % (OUT, arm))
    return d["y"][list(d["frames"]).index(f)].astype(np.float64)


def u_enc():
    path = OUT + "/enc1.npz"
    lm, ls = stats()
    if not os.path.exists(path):
        t = time.time()
        p = DiagonalGaussianDistribution(model()._encode(pic_tensor(PIC)))
        q = DiagonalGaussianDistribution(model()._encode(pic_tensor(PIC_LAST)))
        keep(path, mean=p.mode().numpy(), std=p.std.numpy(), mean_last=q.mode().numpy(), std_last=q.std.numpy())
        say("encoded the start and the last picture, one frame each, %.0f s" % (time.time() - t))
    e = np.load(path)
    a = (torch.from_numpy(e["mean"]).float() - lm) / ls
    sd = torch.from_numpy(e["std"]).float() / ls
    say("== (enc) the start picture, one frame, through the authors' vae.encode on the CPU, fp32: latent %s, posterior "
        "std in normalized units: rms %.4f (the latent's own rms %.3f)" % (list(a.shape), sd.pow(2).mean().sqrt(),
                                                                           a.pow(2).mean().sqrt()))
    for arm in CLIP:
        cmp("(enc) the job's keyframe rows of %s, start picture (the device's encode, one sample), minus the CPU mean" % arm,
            a[0, :, 0], key(arm, 0)[0, :, 0])
    b = (torch.from_numpy(e["mean_last"]).float() - lm) / ls
    cmp("(enc) the job's keyframe rows of R, last picture, minus the CPU mean of the last picture", b[0, :, 0], key("R", 1)[0, :, 0])


def u_lat():
    lm, ls = stats()
    e = np.load(OUT + "/enc1.npz")
    a = ((torch.from_numpy(e["mean"]).float() - lm) / ls)[0, :, 0]
    b = ((torch.from_numpy(e["mean_last"]).float() - lm) / ls)[0, :, 0]
    for arm in CLIP:
        z = final(arm)
        say("== (M) %s: final latents %s, normalized units" % (arm, list(z.shape)))
        for t in (0, 1, 2, 6):
            cmp("(M) %s latent %d minus the CPU-encoded start picture" % (arm, t), a, z[0, :, t])
        cmp("(M) %s latent 0 minus the job's own keyframe rows (the device's sample)" % arm, key(arm, 0)[0, :, 0], z[0, :, 0])
        cmp("(M) %s latent 71 minus the CPU-encoded last picture" % arm, b, z[0, :, 71])
        cmp("(M) %s latent 70 minus the CPU-encoded last picture" % arm, b, z[0, :, 70])
    cmp("(M) R latent 0 minus S latent 0", final("S")[0, :, 0], final("R")[0, :, 0])


def u_dec(kind, arm, chunk):
    path = "%s/%s.%s.%s.npz" % (OUT, kind, arm, chunk)
    lo, n, pick = {"c0": (0, 7, (0, 8, 16)), "c1": (5, 7, (7,)), "c6": (30, 12, (18,))}[chunk]
    if os.path.exists(path):
        return
    lm, ls = stats()
    z = final(arm)[:, :, lo:lo + n].clone()
    if kind == "y":
        assert chunk == "c0"
        z[:, :, 0] = (torch.from_numpy(np.load(OUT + "/enc1.npz")["mean"]).float()[:, :, 0] - lm[:, :, 0]) / ls[:, :, 0]
    if kind == "k":
        assert chunk == "c0"
        z[:, :, 0] = key(arm, 0)[:, :, 0]
    t = time.time()
    px = pixels(model().decode(z * ls + lm).sample)
    ys = np.stack([inner(stored(px[i])).mean() for i in range(px.shape[0])])
    keep(path, rgb=px[list(pick)].astype(np.float32), pick=np.array(pick), first=np.array(lo // 5 * 17), ymean=ys)
    say("decoded %s %s %s: latents %d-%d -> %d frames, %.0f s" % (kind, arm, chunk, lo, lo + n - 1, px.shape[0], time.time() - t))


def u_still():
    lm, ls = stats()
    path = OUT + "/still.enc.npz"
    if not os.path.exists(path):
        t = time.time()
        p = DiagonalGaussianDistribution(model()._encode(pic_tensor(PIC).repeat(1, 1, 22, 1, 1)))
        keep(path, mean=p.mode().numpy())
        say("encoded the 22-frame still, %.0f s" % (time.time() - t))
    path2 = OUT + "/still.dec.npz"
    if not os.path.exists(path2):
        t = time.time()
        px = pixels(model().decode(torch.from_numpy(np.load(path)["mean"]).float()).sample)
        keep(path2, rgb=px[[0, 8, 16, 21]].astype(np.float32), pick=np.array((0, 8, 16, 21)),
             ymean=np.stack([inner(stored(px[i])).mean() for i in range(px.shape[0])]))
        say("decoded the still, %d frames, %.0f s" % (px.shape[0], time.time() - t))


def psnr(a, b):
    return 10 * np.log10(219.0 ** 2 / max(((a - b) ** 2).mean(), 1e-12))


def u_rows():
    pic = stored(np.asarray(Image.open(PIC).convert("RGB")))
    P = inner(pic)
    say("== rows (stored levels, frame less a 16 px border; the picture's mean %.2f)" % P.mean())
    p = OUT + "/still.dec.npz"
    if os.path.exists(p):
        d = np.load(p)
        for k, f in enumerate(d["pick"]):
            y = inner(stored(d["rgb"][k]))
            say("(V) the still through the authors' encode and decode, frame %d: %+.2f against the picture (where the "
                "picture is under 64: %+.2f, over 160: %+.2f)" % (f, (y - P).mean(), (y - P)[P < 64].mean(), (y - P)[P > 160].mean()))
    for arm in CLIP:
        if not os.path.exists("%s/dev.%s.npz" % (OUT, arm)):
            continue
        d0 = inner(dev(arm, 0))
        still = None
        y8, y24 = inner(dev(arm, 8)), inner(dev(arm, 24))
        say("(total) %s: the device's frame 0 against the picture %+.2f; frame 8 %+.2f, frame 24 %+.2f, frame 120 %+.2f "
            "(all pixels)" % (arm, (d0 - P).mean(), (y8 - P).mean(), (y24 - P).mean(), (inner(dev(arm, 120)) - P).mean()))
        got = {}
        for kind in ("m", "y", "k"):
            p = "%s/%s.%s.c0.npz" % (OUT, kind, arm)
            if os.path.exists(p):
                got[kind] = np.load(p)
        if "m" in got:
            m0 = inner(stored(got["m"]["rgb"][0]))
            say("(D) %s frame 0: the device's frame minus the authors' decode of the same latents on the CPU %+.2f "
                "(PSNR of the two %.1f dB); the authors' decode against the picture %+.2f" % (
                    arm, (d0 - m0).mean(), psnr(d0, m0), (m0 - P).mean()))
            for k, f in enumerate(got["m"]["pick"][1:], 1):
                mf, df = inner(stored(got["m"]["rgb"][k])), inner(dev(arm, int(f)))
                say("(D) %s frame %d: device minus the authors' decode %+.2f (PSNR %.1f dB)" % (arm, f, (df - mf).mean(), psnr(df, mf)))
            say("(D) %s mean Y of frames 0-16, device minus the authors' decode: %s" % (
                arm, " ".join("%+.2f" % (inner(dev(arm, f)).mean() - got["m"]["ymean"][f]) for f in range(17))))
        for kind, what in (("y", "the CPU-encoded picture (posterior mean)"), ("k", "the job's keyframe rows (the device's sample)")):
            if kind in got and "m" in got:
                y0 = inner(stored(got[kind]["rgb"][0]))
                say("(M) %s frame 0 with latent 0 = %s: %+.2f against the picture, so the model's own latent 0 adds %+.2f; "
                    "frame 8: %+.2f, frame 16: %+.2f" % (
                        arm, what, (y0 - P).mean(), (m0 - y0).mean(),
                        (inner(stored(got["m"]["rgb"][1])) - inner(stored(got[kind]["rgb"][1]))).mean(),
                        (inner(stored(got["m"]["rgb"][2])) - inner(stored(got[kind]["rgb"][2]))).mean()))
        for chunk, f in (("c1", 24), ("c6", 120)):
            p = "%s/m.%s.%s.npz" % (OUT, arm, chunk)
            if os.path.exists(p):
                mf, df = inner(stored(np.load(p)["rgb"][0])), inner(dev(arm, f))
                say("(D) %s frame %d: device minus the authors' decode %+.2f (PSNR %.1f dB)" % (arm, f, (df - mf).mean(), psnr(df, mf)))
    say("rows done")


for u in UNITS:
    if u == "dev":
        u_dev()
    elif u == "enc":
        u_enc()
    elif u == "lat":
        u_lat()
    elif u == "still":
        u_still()
    elif u == "rows":
        u_rows()
    else:
        u_dec(*u.split(":"))
say("done " + " ".join(UNITS))
