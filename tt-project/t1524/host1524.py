"""host1524.py OUT UNIT...: task 1524 step 2, the decode stage of frame 0 split on the CPU (no device, no render).
Reads only this task's saved base-H3 arms (/home/smarton/fasth3/data/t1524/<arm>/: rows.pt, anchors.pt, frames.yuv,
swap0.yuv) and the authors' released VAE (diffusers AutoencoderKLMiniMaxH3, fp32, 4 threads). Method of task 1472's
stage1472.py. Units (each resumable, one result file):
  ramp      device frames 0-12 of every arm (frames.yuv and swap0.yuv): Y against the TV-range copy of the picture
  anc       the first picture's clean rows of the fl2va path against the ref2va path's
  y:ARM     the authors' decode of ARM's latents 0-6 with latent 0 = the first picture's clean rows (the swap, on CPU)
  m:ARM     the authors' decode of ARM's own latents 0-6
  hold:ARM  the authors' decode of 7 x the first picture's clean rows of ARM (meant as a still; it is none: frames 1 on
            decode 22 to 40 levels dark, so its frame 0 is not the round trip of the picture)
  one:ARM   the authors' decode of 1 latent, the first picture's clean rows of ARM alone (the VAE's round trip of that
            path's rows, nothing after it)
  x:ARM     the authors' decode of ARM's latents 1-6 behind the OTHER path's clean rows of the picture at latent 0
            (lx-fl takes lxr-fl's rows, every other arm takes lx-fl's): path of the rows against what follows them
Numbers: mean over the frame less a 16 px border of Y_stored - (0.859 * P + 16), divided by 0.859 (full-range levels)."""
import math
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

OUT, UNITS = sys.argv[1], sys.argv[2:]
D = "/home/smarton/fasth3/data/t1524"
VAE = "/home/smarton/models/minimax-h3/vae"
PIC = "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg"
ARMS = ("lx-fl", "lx-f", "lxr-rfl", "lxr-fl", "lxr-rf", "hfr-rfl", "hfr-fl")
W, H, B, TOK, N = 1344, 768, 16, 1008, 7
G = 219.0 / 255.0
torch.set_num_threads(4)
torch.set_grad_enabled(False)
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
LOG = open(os.path.join(OUT, "host1524.txt"), "a")
MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1, 1)
_model = []


def say(*a):
    line = " ".join(str(t) for t in a)
    print("[%5.0f s]" % (time.time() - T0), line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


def luma(rgb):
    rgb = np.asarray(rgb, dtype=np.float64)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def inner(a):
    return a[..., B:-B, B:-B]


def picture():
    """The TV-range copy of the cover-cropped first picture, as read1524.py and fit1524.py."""
    img = Image.open(PIC).convert("RGB")
    s = max(W / img.width, H / img.height)
    nw, nh = max(W, math.ceil(img.width * s)), max(H, math.ceil(img.height * s))
    x, y = (nw - W) // 2, (nh - H) // 2
    return 16.0 + G * luma(img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + W, y + H)))


def device(arm, name):
    path = "%s/%s/%s" % (D, arm, name)
    if not os.path.exists(path):
        return None
    n = os.path.getsize(path) // (W * H * 3 // 2)
    return np.memmap(path, dtype=np.uint8, mode="r", shape=(n, H * 3 // 2, W))


def off(y, ref):
    return float(inner(np.asarray(y, dtype=np.float64) - ref).mean()) / G


def unpatch(rows, t):
    """[t*1008, 96] rows -> (1, 24, t, 48, 84), normalized units (packing.unpatchify_video_tokens, patch (1, 2, 2))."""
    r = rows.float().reshape(1, t, 24, 42, 24, 1, 2, 2)
    return r.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(1, 24, t, 48, 84).contiguous()


def first_rows(arm):
    a = torch.load("%s/%s/anchors.pt" % (D, arm), map_location="cpu")
    return next(b["rows"].float() for b in a["blocks"] if b["name"] == "first")


def final(arm, n):
    r = torch.load("%s/%s/rows.pt" % (D, arm), map_location="cpu")
    cond = int(r["num_condition_video_rows"])
    assert int(r["latent_height"]) == 48 and int(r["latent_width"]) == 84, (r["latent_height"], r["latent_width"])
    return unpatch(r["rows"][cond:cond + n * TOK], n)


def model():
    if not _model:
        from diffusers import AutoencoderKLMiniMaxH3

        _model.append(AutoencoderKLMiniMaxH3.from_pretrained(VAE, torch_dtype=torch.float32).eval())
    return _model[0]


def stats():
    from diffusers import AutoencoderKLMiniMaxH3

    c = AutoencoderKLMiniMaxH3.load_config(VAE)
    return (torch.tensor(c["latents_mean"]).view(1, -1, 1, 1, 1), torch.tensor(c["latents_std"]).view(1, -1, 1, 1, 1))


def u_ramp():
    ref = picture()
    for arm in ARMS:
        for name in ("frames.yuv", "swap0.yuv"):
            clip = device(arm, name)
            if clip is None:
                continue
            say("(ramp) %-7s %-10s frames 0-12 under the picture: %s" % (
                arm, name, " ".join("%+.2f" % off(clip[i, :H], ref) for i in range(13))))


def u_anc():
    a, b = first_rows("lx-fl"), first_rows("lxr-fl")
    d = b - a
    say("(anc) first picture's clean rows, ref2va path (lxr-fl) minus fl2va path (lx-fl): mean %+.5f, rms %.5f (rms of the "
        "rows %.3f), cosine %.5f" % (float(d.mean()), float(d.pow(2).mean().sqrt()), float(a.pow(2).mean().sqrt()),
                                     float((a * b).sum() / (a.norm() * b.norm()))))
    for x in ("lx-f", "lxr-rfl", "lxr-rf", "hfr-rfl", "hfr-fl"):
        base = a if x.startswith("lx-") else b
        say("(anc) %s against its path's rows: rms %.5f" % (x, float((first_rows(x) - base).pow(2).mean().sqrt())))


def u_dec(kind, arm):
    path = "%s/%s.%s.npz" % (OUT, kind, arm)
    ref = picture()
    if not os.path.exists(path):
        lm, ls = stats()
        if kind == "hold":
            z = unpatch(first_rows(arm), 1).repeat(1, 1, N, 1, 1)
        elif kind == "one":
            z = unpatch(first_rows(arm), 1)
        elif kind == "x":
            z = final(arm, N).clone()
            z[:, :, 0] = unpatch(first_rows("lxr-fl" if arm == "lx-fl" else "lx-fl"), 1)[:, :, 0]
        else:
            z = final(arm, N).clone()
            if kind == "y":
                z[:, :, 0] = unpatch(first_rows(arm), 1)[:, :, 0]
        t = time.time()
        if kind == "one":
            # decode() needs token_drop + 1 latents for its one chunk (1 latent: no chunk, torch.cat of an empty list);
            # the clip decoder itself is called on the single latent, as the keyframe encode calls _encode_clip on T=1.
            try:
                dec = model()._decode_clip(z * ls + lm)
            except Exception as e:  # noqa: BLE001  the unit is a probe: say why and go on to the next unit
                say("(one) %s: the authors' clip decoder refused 1 latent: %s: %s" % (arm, type(e).__name__, str(e)[:200]))
                return
        else:
            dec = model().decode(z * ls + lm).sample
        px = ((dec.float() * STD + MEAN) * 255.0)[0].permute(1, 2, 3, 0).numpy()
        ys = np.stack([16.0 + G * luma(np.clip(px[i], 0, 255)) for i in range(px.shape[0])])
        np.savez(path + ".tmp.npz", y0=ys[0].astype(np.float32), ymean=np.array([inner(y).mean() for y in ys]),
                 offs=np.array([off(y, ref) for y in ys]))
        os.replace(path + ".tmp.npz", path)
        say("decoded %s %s: %d latents -> %d frames, %.0f s" % (kind, arm, z.shape[2], px.shape[0], time.time() - t))
    r = np.load(path)
    what = {"y": "latent 0 = the picture's clean rows, latents 1-6 the arm's", "m": "the arm's own latents 0-6",
            "hold": "7 x the picture's clean rows (a still)", "one": "1 latent: the picture's clean rows alone",
            "x": "latent 0 = the OTHER path's clean rows of the picture, latents 1-6 the arm's"}[kind]
    say("(%s) %s, authors' decode on CPU (%s): frames 0-16 under the picture: %s" % (
        kind, arm, what, " ".join("%+.2f" % v for v in r["offs"][:17])))
    clip = device(arm, {"y": "swap0.yuv", "m": "frames.yuv"}.get(kind, "none"))
    if clip is not None:
        y0 = clip[0, :H].astype(np.float64)
        d = inner(y0 - r["y0"])
        say("(%s) %s frame 0: the device's frame %+.2f under the picture, the authors' decode of the same latents %+.2f, "
            "device minus authors' %+.2f full-range levels (PSNR of the two %.1f dB)" % (
                kind, arm, off(y0, ref), float(r["offs"][0]), float(d.mean()) / G,
                10 * math.log10(255.0 ** 2 / max(float((d ** 2).mean()), 1e-9))))


for u in UNITS:
    if u == "ramp":
        u_ramp()
    elif u == "anc":
        u_anc()
    else:
        kind, arm = u.split(":")
        assert kind in ("y", "m", "hold", "one", "x") and arm in ARMS, u
        u_dec(kind, arm)
