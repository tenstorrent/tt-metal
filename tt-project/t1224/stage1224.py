#!/usr/bin/env python3
"""stage1224.py: the CPU stage runs of task #1224 (fp32, the authors' VAE class; run with t1124's venv-ref
python -I -B from another directory, through fasth3-cpu).
  stage1224.py lx OUT     the authors' own LightX2V run at 1344x768 (the final latents of the CPU reference, the
                          input of their vae.decode): latent 0 against the encoded picture, and the decode of latents
                          0-6 of two tiles as they are (m) and with latent 0 swapped for the CPU-encoded picture (y):
                          the split task 1136's stage_e.py makes for a device clip, made for the authors' clip.
  stage1224.py hf OUT     the same for the authors' HyperFlow run at 1344x768, once task 1194's CPU clip exists.
  stage1224.py still OUT  the start picture as a 22-frame still through the authors' vae.encode (posterior mean) and
                          vae.decode with their own tiling, whole frame: OUT/still/%04d.png (rounded as their export
                          rounds), the mean grey level before and after, the two tile regions.
Each tensor is kept as it is made, so a stopped run goes on where it was. Stored levels: Y = 16 + 219/255 x luma."""
import os
import sys
import time

import numpy as np
import torch
from diffusers import AutoencoderKLMiniMaxH3
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from PIL import Image

MODE, OUT = sys.argv[1], sys.argv[2]
VAE = "/home/smarton/models/minimax-h3/vae"
PIC = "/home/smarton/fasth3/data/t1185/inputs/ex4-first.png"  # the picture of the authors' run and of the twins
REF = "/home/smarton/fasth3/private/hyperflow-8fwd/cpu-1344"
RUNS = {"lx": ("LightX2V 4-forward", "cpu-lightx2v-4fwd"), "hf": ("HyperFlow 8-forward", "cpu-hyperflow-8fwd")}
LAT = REF + "/latents/%s/final-latents.pt"  # (1, 24, 12, 48, 84), not normalized
PNG0 = REF + "/frames/%s/0000.png"
ENC = "/home/smarton/fasth3/data/t1224/stage-e/hf-ex4s-n39-f8-a-s44.cpu_enc.npz"  # CPU encode of PIC, one frame
# the two tiles of task 1136's stage_e.py: (name, latent row, latent column, pixel rows, pixel columns)
TILES = (("dark bottom-left", 32, 0, (592, 768), (0, 176)), ("bright top-right", 0, 68, (0, 160), (1152, 1344)))
G = 219.0 / 255.0
torch.set_num_threads(4)
torch.set_grad_enabled(False)
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
LOG = open(os.path.join(OUT, "stage1224.txt"), "a")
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


def stats():
    c = AutoencoderKLMiniMaxH3.load_config(VAE)
    return (torch.tensor(c["latents_mean"]).view(-1, 1, 1, 1), torch.tensor(c["latents_std"]).view(-1, 1, 1, 1))


def pixels(sample):
    """The decoder's output -> (T, H, W, 3) float RGB on the 0-255 scale, not clamped."""
    return ((sample.float() * STD + MEAN) * 255.0)[0].permute(1, 2, 3, 0).numpy()


def run():
    label, sub = RUNS[MODE]
    pic = luma(np.asarray(Image.open(PIC).convert("RGB")))
    png = luma(np.asarray(Image.open(PNG0 % sub).convert("RGB")))
    lat = torch.load(LAT % sub, map_location="cpu", weights_only=True).float()
    enc = torch.from_numpy(np.load(ENC)["mean"]).float()
    lm, ls = stats()
    say("== the authors' %s run on the CPU, 1344x768: final latents" % label, list(lat.shape))
    a = ((enc[0, :, 0] - lm[:, 0]) / ls[:, 0]).double()
    for t in (0, 1, 2, 6):
        b = ((lat[0, :, t] - lm[:, 0]) / ls[:, 0]).double()
        d = b - a
        ch = d.mean((1, 2))
        say("(d) latent %d of the authors' final latents minus the encoded picture's mean (normalized units): mean %+.4f, "
            "rms %.4f (rms of the picture's latent %.3f), cosine %.4f, largest channel mean %+.3f" % (
                t, d.mean(), d.pow(2).mean().sqrt(), a.pow(2).mean().sqrt(),
                (a * b).sum() / (a.norm() * b.norm()), ch[ch.abs().argmax()]))
    for name, r0, q0, (ra, rb), (ca, cb) in TILES:
        ys, xs = slice(ra - r0 * 16, rb - r0 * 16), slice(ca - q0 * 16, cb - q0 * 16)
        got = {}
        for arm, what in (("m", "the authors' own latents"), ("y", "latent 0 = the CPU-encoded picture")):
            path = "%s/%s.r%dc%d.%s.npz" % (OUT, MODE, r0, q0, arm)
            if not os.path.exists(path):
                z = lat[:, :, :7, r0:r0 + 16, q0:q0 + 16].clone()
                if arm == "y":
                    z[:, :, 0] = enc[:, :, 0, r0:r0 + 16, q0:q0 + 16]
                keep(path, rgb=pixels(model().decode(z).sample)[:17].astype(np.float32))
                say("decoded %s tile, %s" % (name, what))
            got[arm] = 16.0 + G * luma(np.clip(np.load(path)["rgb"][0][ys, xs], 0, 255))
        p = 16.0 + G * pic[ra:rb, ca:cb]
        f = 16.0 + G * png[ra:rb, ca:cb]
        say("(d) %s f0, rows %d-%d cols %d-%d, against a faithful copy of the picture (stored levels, mean over the "
            "region; picture %.1f): the authors' frame %+.2f | this tile's decode of the authors' latents %+.2f | "
            "latent 0 = the CPU-encoded picture %+.2f" % (
                name, ra, rb, ca, cb, p.mean(), (f - p).mean(), (got["m"] - p).mean(), (got["y"] - p).mean()))
    say("done " + MODE)


def still():
    img = np.asarray(Image.open(PIC).convert("RGB"))
    h, w = img.shape[:2]
    lm, ls = stats()
    path = OUT + "/still.enc.npz"
    if not os.path.exists(path):
        x = ((torch.from_numpy(img.copy()).permute(2, 0, 1)[None, :, None].float() / 255.0 - MEAN) / STD).repeat(1, 1, 22, 1, 1)
        p = DiagonalGaussianDistribution(model()._encode(x))
        keep(path, mean=p.mode().numpy(), std=p.std.numpy())
        say("encoded the 22-frame still, %dx%d" % (w, h))
    z = torch.from_numpy(np.load(path)["mean"]).float()
    one = torch.from_numpy(np.load(ENC)["mean"]).float()
    d = ((z[0, :, 0] - one[0, :, 0]) / ls[:, 0]).double()
    say("== the start picture as a 22-frame still through the authors' VAE, fp32, %dx%d: latents %s; latent 0 minus the "
        "one-frame encode (normalized units): rms %.4f" % (w, h, list(z.shape), d.pow(2).mean().sqrt()))
    path = OUT + "/still.dec.npz"
    os.makedirs(OUT + "/still", exist_ok=True)
    if not os.path.exists(path):
        px = pixels(model().decode(z).sample)
        for i in range(px.shape[0]):  # the authors' export: clamp(0, 1), then x 255 rounded (decoders.py:189-192)
            Image.fromarray(np.clip(np.rint(px[i]), 0, 255).astype(np.uint8)).save("%s/still/%04d.png" % (OUT, i))
        keep(path, rgb=px[[0, 8, 21]].astype(np.float32))
        say("decoded the still, %d frames" % px.shape[0])
    px = np.clip(np.load(path)["rgb"].astype(np.float64), 0, 255)
    pic = luma(img)
    for k, i in enumerate((0, 8, 21)):
        dl = luma(px[k]) - pic
        say("still f%d: mean grey level %.2f against the picture's %.2f (D %+.2f; where the picture is under 64 %+.2f, "
            "over 192 %+.2f); R G B minus the picture's %+.2f %+.2f %+.2f" % (
                i, luma(px[k]).mean(), pic.mean(), dl.mean(), dl[pic < 64].mean(), dl[pic > 192].mean(),
                *(px[k] - img).mean((0, 1))))
    for name, r0, q0, (ra, rb), (ca, cb) in TILES:
        say("still f0, %s region rows %d-%d cols %d-%d (stored levels; picture %.1f): %+.2f" % (
            name, ra, rb, ca, cb, 16.0 + G * pic[ra:rb, ca:cb].mean(), G * (luma(px[0]) - pic)[ra:rb, ca:cb].mean()))
    say("done still")


{"lx": run, "hf": run, "still": still}[MODE]()
