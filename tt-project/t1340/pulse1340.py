#!/usr/bin/env python3
"""task #1340: is the every-4th-frame pulse of the ErosMax sign-text wobble in the model's latents or made by the
VAE's decode?  Rule: /home/smarton/fasth3/private/erosmax-wobble-pulse/RULE-PULSE.txt (written first, never rewritten).

  pulse1340.py latent          frame-to-frame change of the kept latents on the sign-text cells and the other still
                               cells, per arm -> PRIV/latent-change.json
  pulse1340.py decode STAGE    authors' VAE on the CPU (float32, its own tiling and chunk join), only the tiles that
                               hold the windows.  STAGE: check | still | own-text | ramp-text | ramp-leaves | own-leaves
                               -> OUT/STAGE.yuv (lossless 1344x768 yuv420p; pixels outside the decoded tiles are not
                               a decode), read after with tt-project/t1320/wobble1320.py (WOBBLE_SCALE=y).

Run through tt-project/harness/bin/fasth3-cpu with the reference venv's python -I -B.  CPU only, read-only inputs.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

OUT = "/home/smarton/fasth3/data/t1340"
PRIV = "/home/smarton/fasth3/private/erosmax-wobble-pulse"
VAE = "/home/smarton/models/minimax-h3/vae"
T1320 = "/home/smarton/fasth3/data/t1320/out/v1t/v1t-ex4s-10-%s-s44.rows.npy"
ARMS = {"one pass 6 Euler": "f6-eu", "two passes 8+3 LCM": "f8-2p", "one pass 4 Euler": "f4-eu"}
LX_ROWS = "/home/smarton/fasth3/data/t1205/out/lxh/lxh-ex4s-n243-f4-a-s44.rows.npy"
T1254_DEC0 = "/home/smarton/fasth3/data/t1254/L/dec/00.npy"
WINDOWS = {"text": (1150, 300, 192), "leaves": (0, 270, 192)}      # x0, y0, size (wobble1320.py)
GROUPS = {"text": ((1, 2), (5, 6)), "leaves": ((1, 2), (0, 1))}     # tile rows, tile columns that hold the window
STILL_FRAME, RAMP_FROM, RAMP_TO = 21, 6, 36
PIXEL_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
PIXEL_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
MIN_FREE_GB = 80


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def unpack(path):
    """Kept rows -> latents as stored (normalized), [24, 72, 48, 84]: drop the 1008 condition rows, undo 2x2 patches."""
    rows = np.load(path, mmap_mode="r", allow_pickle=False)
    assert rows.shape == (73 * 1008, 96) and rows.dtype == np.float32, (rows.shape, rows.dtype)
    z = torch.from_numpy(np.ascontiguousarray(rows[1008:])).float()
    return z.reshape(1, 72, 24, 42, 24, 1, 2, 2).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(24, 72, 48, 84)


def denorm(z):
    cfg = json.load(open(os.path.join(VAE, "config.json")))
    mean = torch.tensor(cfg["latents_mean"]).view(1, 24, 1, 1, 1)
    std = torch.tensor(cfg["latents_std"]).view(1, 24, 1, 1, 1)
    return z[None] * std + mean


# ---------------------------------------------------------------- latents

def latent():
    text = torch.zeros(48, 84, dtype=torch.bool)
    text[19:31, 72:84] = True
    block = torch.zeros(48, 84, dtype=torch.bool)
    block[17:33, 70:84] = True
    leaves = torch.zeros(48, 84, dtype=torch.bool)
    leaves[17:29, 0:12] = True
    res = {"rule": "RULE-PULSE.txt", "units": "normalized latent units, mean over 24 channels of |z[j] - z[j-1]|", "arms": {}}
    for arm, stem in ARMS.items():
        z = unpack(T1320 % stem)
        d = (z[:, 1:] - z[:, :-1]).abs().mean(0)                    # [71, 48, 84]; d[j-1] is the step into frame j

        def cmap(mods, lo=7, hi=71):
            return d[[j - 1 for j in range(lo, hi + 1) if j % 5 in mods]].mean(0)

        c = cmap((2, 3, 4))
        c01 = cmap((0, 1))
        slow = (z[:, 8:24].mean(1) - z[:, 48:64].mean(1)).abs().mean(0)
        med = slow[text].median()
        others = (~block) & (slow <= med)
        how = "D at or below the text cells' median"
        if int(others.sum()) < 144:
            flat = slow.clone()
            flat[block] = float("inf")
            others = torch.zeros(48 * 84, dtype=torch.bool)
            others[flat.flatten().argsort()[:144]] = True
            others = others.reshape(48, 84)
            how = "the 144 lowest D outside the block"
        step_7_36 = d[RAMP_FROM:RAMP_TO][:, text].mean()
        straight = (z[:, RAMP_TO] - z[:, RAMP_FROM]).abs().mean(0)[text].mean() / (RAMP_TO - RAMP_FROM)
        row = {
            "file": T1320 % stem,
            "c_text": float(c[text].mean()), "c_others": float(c[others].mean()), "c_leaves": float(c[leaves].mean()),
            "Q": float(c[text].mean() / c[others].mean()), "Q_leaves": float(c[text].mean() / c[leaves].mean()),
            "others_cells": int(others.sum()), "others_how": how,
            "D_text_median": float(med), "D_text_mean": float(slow[text].mean()), "D_others_mean": float(slow[others].mean()),
            "chunk_starts": {"c_text": float(c01[text].mean()), "c_others": float(c01[others].mean()),
                             "c_leaves": float(c01[leaves].mean())},
            "by_j_mod_5": {str(m): {"text": float(cmap((m,))[text].mean()), "others": float(cmap((m,))[others].mean()),
                                    "leaves": float(cmap((m,))[leaves].mean())} for m in range(5)},
            "straight_line_step_text": float(straight), "mean_step_7_36_text": float(step_7_36),
            "straight_line_share": float(straight / step_7_36),
            "rms_text": float(z[:, 7:][:, :, text].pow(2).mean().sqrt()),
        }
        res["arms"][arm] = row
        log(f"{arm:20s} c text {row['c_text']:.4f} others {row['c_others']:.4f} ({row['others_cells']} cells) "
            f"leaves {row['c_leaves']:.4f}  Q {row['Q']:.2f}  Q_leaves {row['Q_leaves']:.2f}  "
            f"straight-line share {row['straight_line_share']:.3f}")
        del z, d
    os.makedirs(PRIV, exist_ok=True)
    json.dump(res, open(os.path.join(PRIV, "latent-change.json"), "w"), indent=1)


# ---------------------------------------------------------------- decodes

def wait_for_memory():
    while True:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                free = int(line.split()[1]) / 1e6
        if free >= MIN_FREE_GB:
            return
        log(f"free host memory {free:.0f} GB under {MIN_FREE_GB} GB: waiting")
        time.sleep(60)


def load_vae():
    from diffusers import AutoencoderKLMiniMaxH3

    vae = AutoencoderKLMiniMaxH3.from_pretrained(VAE, torch_dtype=torch.float32, local_files_only=True)
    vae.eval()
    log("vae loaded; tiling", vae.use_tiling, "tile", vae.tile_sample_min_height, vae.tile_sample_min_width,
        "overlap", vae.tile_sample_min_overlap_height, vae.tile_sample_min_overlap_width)
    assert vae.use_tiling
    return vae


def layout(vae, height, width):
    ys = vae._split_tiles(height, vae.tile_sample_min_height, vae.tile_sample_min_overlap_height)
    xs = vae._split_tiles(width, vae.tile_sample_min_width, vae.tile_sample_min_overlap_width)
    return ys, xs


def valid_box(pos, lens, ovs, picked):
    """Along one axis: where the stitch of the picked tiles alone equals the stitch of all tiles."""
    first, last = picked[0], picked[-1]
    lo = pos[first] + (ovs[first - 1] if first > 0 else 0)
    hi = pos[last] + lens[last] - (ovs[last] if last < len(pos) - 1 else 0)
    return lo, hi


def subset(vae, groups, stats):
    """Replace vae._decode_clip by one that decodes only the tiles of `groups` (each tile exactly as the authors'
    loop does) and stitches each group with the authors' _stitch_tiles.  Tile (i, j) of the stitch depends only on
    tiles (i, j), (i-1, j) and (i, j-1), so inside valid_box the result equals the full decode.  Elsewhere: zeros or
    not valid.  Keeps the last result: a still clip's chunks are all the same input."""
    ratio = vae.spatial_compression_ratio
    last = {}

    def sub(z):
        key = hashlib.sha256(np.ascontiguousarray(z.numpy()).tobytes()).hexdigest()
        if last.get("key") == key:
            stats["reused"] = stats.get("reused", 0) + 1
            return last["out"].clone()
        (yi, yl, yo), (xi, xl, xo) = layout(vae, z.shape[-2] * ratio, z.shape[-1] * ratio)
        canvas = None
        for name in groups:
            ys, xs = GROUPS[name]
            rows = []
            for i in ys:
                row = []
                for j in xs:
                    tile = z[..., yi[i] // ratio: yi[i] // ratio + yl[i] // ratio, xi[j] // ratio: xi[j] // ratio + xl[j] // ratio]
                    t0 = time.time()
                    row.append(vae.decoder(vae.post_quant_conv(tile)))
                    stats["tiles"] = stats.get("tiles", 0) + 1
                    stats["tile_s"] = stats.get("tile_s", 0.0) + time.time() - t0
                rows.append(row)
            part = vae._stitch_tiles(rows, [yo[i] for i in ys[:-1]], [xo[j] for j in xs[:-1]])
            if canvas is None:
                canvas = torch.zeros(*part.shape[:-2], z.shape[-2] * ratio, z.shape[-1] * ratio, dtype=part.dtype)
            canvas[..., yi[ys[0]]: yi[ys[0]] + part.shape[-2], xi[xs[0]]: xi[xs[0]] + part.shape[-1]] = part
            y_lo, y_hi = valid_box(yi, yl, yo, ys)
            x_lo, x_hi = valid_box(xi, xl, xo, xs)
            x0, y0, size = WINDOWS[name]
            assert y_lo <= y0 and y0 + size <= y_hi and x_lo <= x0 and x0 + size <= x_hi, (name, y_lo, y_hi, x_lo, x_hi)
        log(f"chunk decoded: {stats['tiles']} tiles so far, {stats['tile_s'] / stats['tiles']:.0f} s a tile")
        last["key"], last["out"] = key, canvas.clone()
        return canvas

    vae._decode_clip = sub


def to_unit(video):
    return (video.float() * PIXEL_STD + PIXEL_MEAN).clamp(0, 1)


def bt601(unit):
    """RGB 0-1 [1,3,T,H,W] -> yuv420p limited range, uint8 planes; and the unrounded Y."""
    r, g, b = unit[0, 0], unit[0, 1], unit[0, 2]
    y = 16 + 219 * (0.299 * r + 0.587 * g + 0.114 * b)
    u = 128 + 224 * (-0.168736 * r - 0.331264 * g + 0.5 * b)
    v = 128 + 224 * (0.5 * r - 0.418688 * g - 0.081312 * b)
    pool = torch.nn.functional.avg_pool2d
    planes = [y, pool(u[None], 2)[0], pool(v[None], 2)[0]]
    return [torch.round(p).clamp(0, 255).to(torch.uint8).numpy() for p in planes], y


def write_yuv(planes, path):
    y, u, v = planes
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        for t in range(y.shape[0]):
            f.write(y[t].tobytes())
            f.write(u[t].tobytes())
            f.write(v[t].tobytes())
    os.replace(tmp, path)


def stage_check(vae):
    """1. The picked-tiles stitch against the authors' full stitch, with a stand-in for the decoder (seconds).
    2. One real chunk: the text tiles of the LightX2V latents' chunk 0 against task 1254's full-frame decode."""
    res = {}
    z = denorm(unpack(LX_ROWS))[:, :, 0:7].contiguous()
    real_forward = vae.decoder.forward

    def stand_in(x):
        up = x[:, :3].repeat_interleave(4, 2).repeat_interleave(16, 3).repeat_interleave(16, 4)
        h, w = up.shape[-2:]
        return up + torch.linspace(0, 1, h).view(1, 1, 1, h, 1) + 2 * torch.linspace(0, 1, w).view(1, 1, 1, 1, w)

    vae.decoder.forward = stand_in
    full = vae._decode_clip(z)
    authors = vae._decode_clip
    subset(vae, ("text", "leaves"), {})
    part = vae._decode_clip(z)
    for name, (x0, y0, size) in WINDOWS.items():
        diff = float((full[..., y0:y0 + size, x0:x0 + size] - part[..., y0:y0 + size, x0:x0 + size]).abs().max())
        res[f"stand_in_max_diff_{name}"] = diff
        log(f"stand-in decoder: picked tiles against all tiles on the {name} window: max diff {diff:g}")
        assert diff == 0.0, diff
    vae.decoder.forward = real_forward
    vae._decode_clip = authors
    del full, part

    wait_for_memory()
    stats = {}
    subset(vae, ("text",), stats)
    part = vae._decode_clip(z)
    ref = np.load(T1254_DEC0, mmap_mode="r", allow_pickle=False)
    assert ref.shape == tuple(part.shape), (ref.shape, part.shape)
    x0, y0, size = WINDOWS["text"]
    a = torch.from_numpy(np.ascontiguousarray(ref[..., y0:y0 + size, x0:x0 + size]))
    b = part[..., y0:y0 + size, x0:x0 + size]
    res.update(real_max_diff_text=float((a - b).abs().max()), real_rms_text=float(a.pow(2).mean().sqrt()),
               real_rms_diff_text=float((a - b).pow(2).mean().sqrt()), tiles=stats["tiles"],
               s_a_tile=stats["tile_s"] / stats["tiles"], reference=T1254_DEC0)
    log("real chunk 0, text window, against task 1254's full-frame decode:", json.dumps(res))
    assert res["real_max_diff_text"] <= 1e-3 * max(res["real_rms_text"], 1e-6) * 10, res
    json.dump(res, open(os.path.join(OUT, "check.json"), "w"), indent=1)


def clip_latents(stage):
    z = unpack(T1320 % "f6-eu")
    if stage == "still":
        return z[:, STILL_FRAME:STILL_FRAME + 1].repeat(1, 72, 1, 1), 243
    z = z[:, :RAMP_TO + 1].clone()
    if stage.startswith("ramp"):
        a, b = z[:, RAMP_FROM].clone(), z[:, RAMP_TO].clone()
        for t in range(RAMP_FROM, RAMP_TO + 1):
            z[:, t] = a + (t - RAMP_FROM) / (RAMP_TO - RAMP_FROM) * (b - a)
    return z, 119


def stage_clip(vae, stage):
    out = os.path.join(OUT, stage + ".yuv")
    if os.path.exists(out):
        log(stage, "already there")
        return
    groups = ("text", "leaves") if stage == "still" else (stage.split("-")[1],)
    z, frames = clip_latents(stage)
    wait_for_memory()
    stats = {}
    subset(vae, groups, stats)
    t0 = time.time()
    video = vae.decode(denorm(z).contiguous(), return_dict=False)[0]
    log(stage, "decoded", tuple(video.shape), f"{time.time() - t0:.0f} s", json.dumps(stats))
    assert video.shape[2] >= frames, video.shape
    planes, y = bt601(to_unit(video[:, :, :frames]))
    for name in groups:
        x0, y0, size = WINDOWS[name]
        np.save(os.path.join(OUT, f"{stage}.{name}-y-float.npy"), y[:, y0:y0 + size, x0:x0 + size].numpy())
    write_yuv(planes, out)
    json.dump({"stage": stage, "groups": groups, "frames": frames, "latent_frames": z.shape[1], "seconds": time.time() - t0,
               **stats}, open(os.path.join(OUT, stage + ".json"), "w"))
    log(stage, "written", out)


def main():
    torch.set_num_threads(min(4, int(os.environ.get("OMP_NUM_THREADS", "4"))))
    torch.set_grad_enabled(False)
    if sys.argv[1] == "latent":
        return latent()
    assert sys.argv[1] == "decode", sys.argv
    stage = sys.argv[2]
    os.makedirs(OUT, exist_ok=True)
    if stage == "check" and os.path.exists(os.path.join(OUT, "check.json")):
        return log("check already there")
    vae = load_vae()
    if stage == "check":
        stage_check(vae)
    else:
        assert stage in ("still", "own-text", "ramp-text", "ramp-leaves", "own-leaves"), stage
        stage_clip(vae, stage)


if __name__ == "__main__":
    main()
