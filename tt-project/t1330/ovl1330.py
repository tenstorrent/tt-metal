#!/usr/bin/env python3
"""ovl1330.py: task #1330. The ErosMax wobble windows decoded on the CPU with the authors' VAE at chunk overlaps of
2 (today), 3 and 4 latent frames, joined as float by the authors' own join code. No device, no tree code.

  fasth3-cpu /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B ovl1330.py <stage> [...]
Stages:
  selftest        no weights: the group stitch against the whole stitch, the join's frame count and weights
  time            one tile of clip 0 at 7, 8 and 9 latent frames: seconds each, the 7-frame one against the device
  dec GROUP       GROUP's tiles (text | leaves) for the three overlaps, clip by clip; a stopped run goes on
  interim GROUP   GROUP's window rows for the three overlaps on lossless frames (no export) -> interim-GROUP.json
  frames          per overlap a full-frame clip: task 1320's device float-join frames with both regions replaced
  psnr            luma PSNR of each longer overlap to the overlap-2 decode, per window -> psnr.json
  table           the table from rows-gray.json and rows-y.json (written by wobble1320.py read)
  sheet           the text window at frames 101-104 for the three overlaps, one PNG

Why windows only: the decoder is a ViT over all latent frames of a decode (not causal), so each overlap needs its
own decode, and a whole 1344x768 decode takes 20-46 min on 4 threads (task 1254). The authors' VAE decodes
256x256 tiles on their own and blends them; a window's pixels need only the tiles that touch it. A tile takes
2.5 to 6 minutes on 4 loaded threads, so each window gets the two tiles (one above the other) that hold it, not
the neighbour column: the sign-text window's first 2 columns (x 1150, 1151) lack the left tile's blend share
(3.1% and 1.6%), the leaves window's last 16 columns (x 176-191) the right tile's (0 to 18.75%; the tile's own
pixels stand in for it, see stitch_pair). Everywhere else the pair's stitch equals the whole frame's stitch. The
same holds for every overlap, so the arms compare like for like.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
import types

import numpy as np
import torch

ROOT = "/home/smarton/fasth3/tt-metal/tt-project"
sys.path[:0] = [f"{ROOT}/t1254", f"{ROOT}/t1320"]
import vae17  # noqa: E402  (sets 4 threads, no grad, HF offline)
import wobble1320  # noqa: E402

DATA = "/home/smarton/fasth3/data/t1330"
OUT = "/home/smarton/fasth3/private/erosmax-wobble-overlap"
SRC = "/home/smarton/fasth3/data/t1320/out/v1t/v1t-ex4s-10-f6-eu-s44"
ROWS_SHA = "bf50a24dedae3d04"
WOBBLE_SHA = "55f681526ffe08e9b1f11fa52170a0e6e9a2905b5a4f37e07e0ee5b7fb7fdbd9"
W, H, FRAMES, CLIPS = 1344, 768, 243, 14
OVERLAPS = (2, 3, 4)  # latent frames; 2 is today's
GROUPS = {"text": ((1, 2), (6,)), "leaves": ((1, 2), (0,))}  # tile rows, tile column of the 4 x 7 grid
log = vae17.log


def authors():
    from diffusers import AutoencoderKLMiniMaxH3

    return AutoencoderKLMiniMaxH3


class Join:
    """The authors' own tile split, stitch and temporal join, run on saved decodes (no weights)."""

    spatial_compression_ratio, temporal_compression_ratio = 16, 4
    tokens_chunk_size, frame_pre_padding = 5, 3

    def __init__(self, overlap, clips=()):
        self.token_overlap = overlap
        self.frame_overlap = max(overlap * 4 - 3, 0)
        self.config = types.SimpleNamespace(token_drop=(-overlap) % 5, clip_length=17)
        self.clips = iter(clips)

    def _decode_clip(self, z):
        clip = next(self.clips)
        assert clip.shape[2] == 4 * z.shape[2] == 4 * (5 + self.token_overlap), (clip.shape, z.shape)
        return clip


for _name in ("_blend", "_stitch_tiles", "_split_tiles", "_decode"):
    setattr(Join, _name, getattr(authors(), _name))


class Geo:
    def __init__(self):
        j = Join(2)
        self.ys, _, self.yov = j._split_tiles(H, 256, 64)
        self.xs, _, self.xov = j._split_tiles(W, 256, 64)
        assert (self.ys, self.yov) == ([0, 160, 336, 512], [96, 80, 80]), (self.ys, self.yov)
        assert (self.xs, self.xov) == ([0, 176, 352, 528, 704, 896, 1088], [80, 80, 80, 80, 64, 64]), (self.xs, self.xov)

    def exact_x(self, group):
        """Pixel columns (x0, x1) where the group's one tile column is not blended with a neighbour column."""
        b = GROUPS[group][1][0]
        x0 = self.xs[b] + (self.xov[b - 1] if b else 0)
        x1 = self.xs[b] + 256 - self.xov[b] if b < len(self.xs) - 1 else W
        return x0, x1

    def valid(self, group):
        """Pixel box (y0, y1, x0, x1) kept per group: the rows where the pair's stitch equals the whole frame's
        stitch, the columns of exact_x widened to hold the window (inside the tile)."""
        (a0, a1), (b,) = GROUPS[group]
        y0 = self.ys[a0] + (self.yov[a0 - 1] if a0 else 0)
        y1 = self.ys[a1] + 256 - self.yov[a1] if a1 < len(self.ys) - 1 else H
        wx, wy, size = wobble1320.WINDOWS[group]
        x0, x1 = self.exact_x(group)
        x0, x1 = min(x0, wx), max(x1, wx + size)
        assert self.xs[b] <= x0 and x1 <= self.xs[b] + 256, (group, x0, x1)
        assert y0 <= wy and wy + size <= y1, (group, y0, y1)
        assert not (y0 % 2 or y1 % 2 or x0 % 2 or x1 % 2)
        return y0, y1, x0, x1


def check_vae(vae):
    got = (vae.tokens_chunk_size, vae.frame_pre_padding, vae.token_overlap, vae.frame_overlap, vae.config.token_drop,
           vae.config.clip_length, vae.spatial_compression_ratio, vae.temporal_compression_ratio, vae.use_tiling,
           vae.tile_sample_min_height, vae.tile_sample_min_width, vae.tile_sample_min_overlap_height,
           vae.tile_sample_min_overlap_width)
    assert got == (5, 3, 2, 5, 3, 17, 16, 4, True, 256, 256, 64, 64), got


def latents():
    rows = np.load(SRC + ".rows.npy", mmap_mode="r", allow_pickle=False)
    assert rows.shape == (73 * 1008, 96), rows.shape
    r = torch.from_numpy(np.ascontiguousarray(rows)).float()
    sha = hashlib.sha256(r.numpy().tobytes()).hexdigest()[:16]
    assert sha == ROWS_SHA, sha
    z = r[1008:].reshape(1, 72, 24, 42, 24, 1, 2, 2).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(1, 24, 72, 48, 84)
    cfg = json.load(open(os.path.join(vae17.VAE, "config.json")))
    mean = torch.tensor(cfg["latents_mean"]).view(1, 24, 1, 1, 1)
    std = torch.tensor(cfg["latents_std"]).view(1, 24, 1, 1, 1)
    return z * std + mean


def clip_latents(z, k, i):
    """The latent frames decode i takes at overlap k, as the authors' _decode slices them (end padded by repeats)."""
    pad = (-(z.shape[2] + (-k) % 5)) % 5
    if pad:
        z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad, 1, 1)], dim=2)
    zc = z[:, :, 5 * i : 5 * i + 5 + k]
    assert zc.shape[2] == 5 + k, (zc.shape, k, i)
    return zc


def stitch_pair(j, geo, group, col):
    """The group's two tiles (one above the other) joined as the whole frame's stitch joins them. A group whose
    missing neighbour column lies to the right (leaves) gets that neighbour's share from the tile's own pixels:
    the authors' stitch mixes the left tile unblended in height with the right one there, and this keeps that."""
    (a0, _), (b,) = GROUPS[group]
    if b == len(geo.xs) - 1:
        return j._stitch_tiles([[t] for t in col], [geo.yov[a0]], [])
    e = geo.xov[b]
    stand_in = [torch.cat([t[..., -e:], t[..., : 256 - e]], -1) for t in col]  # only its first e columns reach the box
    return j._stitch_tiles([[t, f] for t, f in zip(col, stand_in)], [geo.yov[a0]], [e])[..., :256]


def tile_path(k, i, a, b):
    return f"{DATA}/tiles/ov{k}-c{i:02d}-y{a}x{b}.npy"


def reg_path(k, group, i):
    return f"{DATA}/reg/ov{k}-{group}-c{i:02d}.npy"


def save(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


def decode_tile(vae, geo, zc, k, i, a, b):
    path = tile_path(k, i, a, b)
    if os.path.exists(path):
        return torch.from_numpy(np.load(path, allow_pickle=False))
    vae17.wait_for_memory()
    ly, lx = geo.ys[a] // 16, geo.xs[b] // 16
    t0 = time.time()
    out = vae.decoder(vae.post_quant_conv(zc[..., ly : ly + 16, lx : lx + 16])).float()
    dt = time.time() - t0
    assert out.shape == (1, 3, 4 * (5 + k), 256, 256), out.shape
    save(path, out.numpy())
    with open(f"{DATA}/tile-seconds.txt", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} ov{k} c{i:02d} y{a}x{b} {dt:.1f}\n")
    return out


def luma_y(unit):
    return 16 + 219 * (0.299 * unit[0, 0] + 0.587 * unit[0, 1] + 0.114 * unit[0, 2])


def psnr(a, b):
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    return round(float(10 * np.log10(255.0**2 / max(float((d * d).mean()), 1e-12))), 2)


def device_clip(name="hfloat"):
    return np.memmap(f"{SRC}.{name}.yuv", dtype=np.uint8, mode="r", shape=(FRAMES, H * 3 // 2, W))


def stage_time():
    vae = vae17.load_vae()
    check_vae(vae)
    geo, z = Geo(), latents()
    a, b = 1, 6  # of the text group; alone in the output at y 256-336, x 1152-1344
    res, outs = {}, {}
    for k in OVERLAPS:
        fresh = not os.path.exists(tile_path(k, 0, a, b))
        t0 = time.time()
        outs[k] = decode_tile(vae, geo, clip_latents(z, k, 0), k, 0, a, b)
        res[f"seconds_ov{k}"] = round(time.time() - t0, 1) if fresh else None
        log(f"time: overlap {k}, {5 + k} latent frames, tile out {tuple(outs[k].shape)}, {res[f'seconds_ov{k}']} s")
    dev = device_clip()
    y = luma_y(vae17.to_unit(outs[2][:, :, 3:20])).numpy()  # clip frames 0-16
    oy, ox = geo.ys[a], geo.xs[b]
    res["psnr_ov2_vs_device_float_join"] = {
        t: psnr(dev[t, 256:336, 1160:1344], np.rint(y[t, 256 - oy : 336 - oy, 1160 - ox : 1344 - ox])) for t in (0, 1, 8, 16)
    }
    for k in (3, 4):  # how much the frames of the chunk itself move when the decode sees more latent frames
        yk = luma_y(vae17.to_unit(outs[k][:, :, 3:20])).numpy()
        res[f"psnr_ov{k}_vs_ov2_frames_0_16"] = psnr(yk, y)
    log("time:", json.dumps(res))
    json.dump(res, open(f"{DATA}/time.json", "w"))
    if min(res["psnr_ov2_vs_device_float_join"].values()) < 30:
        raise SystemExit("check failed: the CPU tile does not match the device's frames")


def stage_dec(group):
    vae = vae17.load_vae()
    check_vae(vae)
    geo, z = Geo(), latents()
    (a0, a1), (b0,) = GROUPS[group]
    y0, y1, x0, x1 = geo.valid(group)
    oy, ox = geo.ys[a0], geo.xs[b0]
    for i in range(CLIPS):
        for k in OVERLAPS:
            if os.path.exists(reg_path(k, group, i)):
                continue
            zc = clip_latents(z, k, i)
            t0 = time.time()
            out = stitch_pair(vae, geo, group, [decode_tile(vae, geo, zc, k, i, a, b0) for a in (a0, a1)])
            reg = out[..., y0 - oy : y1 - oy, x0 - ox : x1 - ox]
            assert reg.shape == (1, 3, 4 * (5 + k), y1 - y0, x1 - x0), reg.shape
            save(reg_path(k, group, i), np.ascontiguousarray(reg.numpy()))
            for a in (a0, a1):
                os.remove(tile_path(k, i, a, b0))
            log(f"dec {group}: clip {i} overlap {k} region {tuple(reg.shape)} in {time.time() - t0:.0f} s")
            subprocess.run(["ttp", "progress", "report", "result", "--key", f"t1330-ov{k}-{group}-c{i:02d}",
                            f"task 1330: decode {i} of 14, overlap {k}, {group} window decoded on the CPU"],
                           check=False, capture_output=True, timeout=60)  # keeps obligation o497's clock; never stops the run
    log(f"dec {group}: done")


def joined(k, group):
    """yuv420 planes (Y [243, h, w], U, V) of the group's region at overlap k, joined as float by the authors' code."""
    regs = (torch.from_numpy(np.load(reg_path(k, group, i), allow_pickle=False)) for i in range(CLIPS))
    dec = Join(k, regs)._decode(torch.zeros(1, 1, 72, 1, 1))
    assert dec.shape[2] == FRAMES, dec.shape
    return vae17.bt601(vae17.to_unit(dec))


def stage_interim(group):
    geo = Geo()
    y0, y1, x0, x1 = geo.valid(group)
    wx, wy, size = wobble1320.WINDOWS[group]
    res, wins = {"wobble1320_sha256": WOBBLE_SHA, "group": group, "note": "lossless; grey = round((Y-16)*255/219), not ffmpeg's"}, {}
    for k in OVERLAPS:
        y = joined(k, group)[0]
        win = wins[k] = y[:, wy - y0 : wy - y0 + size, wx - x0 : wx - x0 + size]
        grey = np.clip(np.rint((win.astype(np.float32) - 16) * 255 / 219), 0, 255).astype(np.uint8)
        res[f"ov{k}"] = {"y": wobble1320.rows(win), "gray": wobble1320.rows(grey)}
        r = res[f"ov{k}"]["gray"]
        log(f"interim {group} overlap {k}: F {r['F']:.4f} rest {r['rest']:.4f} L_step {r['L_step']:.4f} A_step {r['A_step']:.4f}"
            f" | stored Y: F {res[f'ov{k}']['y']['F']:.4f} A_step {res[f'ov{k}']['y']['A_step']:.4f}")
    dev = device_clip()[:, wy : wy + size, wx : wx + size]
    res["psnr"] = {"ov2_vs_device_float_join": psnr(wins[2], dev), "ov3_vs_ov2": psnr(wins[3], wins[2]), "ov4_vs_ov2": psnr(wins[4], wins[2])}
    log(f"interim {group}: PSNR", json.dumps(res["psnr"]))
    json.dump(res, open(f"{OUT}/interim-{group}.json", "w"))
    f = {k: res[f"ov{k}"]["gray"]["F"] for k in OVERLAPS}
    need = "the rule needs a cut of 10% or more" if group == "text" else "the rule allows up to +3%"
    subprocess.run(["ttp", "note", f"t1330 interim (lossless frames, CPU decode): {group} window F at chunk overlap 2 / 3 / 4 latent frames = "
                    f"{f[2]:.3f} / {f[3]:.3f} / {f[4]:.3f} (old flicker scale); change against today's overlap "
                    f"{100 * (f[3] / f[2] - 1):+.1f}% and {100 * (f[4] / f[2] - 1):+.1f}% ({need}); the verdict follows with the export rows"],
                   check=False, capture_output=True, timeout=60)


def stage_frames():
    """Full frames for the export: the device's float-join frames of the same latents, with both groups' regions
    replaced by this overlap's CPU decode. The same background for every overlap."""
    geo, dev = Geo(), device_clip()
    for k in OVERLAPS:
        path = f"{DATA}/ov{k}.yuv"
        if os.path.exists(path):
            continue
        parts = [(geo.valid(g), joined(k, g)) for g in GROUPS]
        with open(path + ".tmp", "wb") as f:
            for t in range(FRAMES):
                fr = np.array(dev[t])
                yp, up, vp = fr[:H], fr[H : H + H // 4].reshape(H // 2, W // 2), fr[H + H // 4 :].reshape(H // 2, W // 2)
                for (y0, y1, x0, x1), (y, u, v) in parts:
                    yp[y0:y1, x0:x1] = y[t]
                    up[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2] = u[t]
                    vp[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2] = v[t]
                f.write(fr.tobytes())
        os.replace(path + ".tmp", path)
        log(f"frames: overlap {k} written, {os.path.getsize(path)} bytes")


def stage_psnr():
    clips = {k: np.memmap(f"{DATA}/ov{k}.yuv", dtype=np.uint8, mode="r", shape=(FRAMES, H * 3 // 2, W)) for k in OVERLAPS}
    dev, t = device_clip(), np.arange(FRAMES)
    sets = {"all": t >= 0, "17k,17k+1": np.isin(t % 17, (0, 1)) & (t >= 17), "17k+2..17k+12": np.isin(t % 17, range(2, 13)) & (t >= 17),
            "other": ~np.isin(t % 17, range(0, 13)) | (t < 17)}
    res = {}
    for g, (wx, wy, size) in wobble1320.WINDOWS.items():
        win = lambda c: np.asarray(c[:, wy : wy + size, wx : wx + size])  # noqa: E731
        base, res[g] = win(clips[2]), {}
        for name, other in (("ov3_vs_ov2", win(clips[3])), ("ov4_vs_ov2", win(clips[4])), ("ov2_vs_device_float_join", win(dev))):
            res[g][name] = {s: psnr(other[m], base[m]) for s, m in sets.items()}
            log(f"psnr {g} {name}: {json.dumps(res[g][name])}")
    json.dump(res, open(f"{OUT}/psnr.json", "w"))


def stage_table():
    assert hashlib.sha256(open(f"{ROOT}/t1320/wobble1320.py", "rb").read()).hexdigest() == WOBBLE_SHA
    lines = [f"measure: tt-project/t1320/wobble1320.py sha256 {WOBBLE_SHA}",
             "clip: ErosMax one pass 6, hedgehog ex4 start picture, seed 44, 10 s, 1344x768; latents sha " + ROWS_SHA,
             "ov2 = today's overlap (2 latent frames, 5 pixel frames), ov3 = 3 (9), ov4 = 4 (13); CPU, authors' VAE, float join;",
             "dev = task 1320's device decode of the same latents, float join. dF = F against ov2 under the same export."]
    for scale, label in (("gray", "old flicker scale (ffmpeg grey, 255/219 x stored Y)"), ("y", "stored Y")):
        store = json.load(open(f"{OUT}/rows-{scale}.json"))
        for g in wobble1320.WINDOWS:
            lines.append(f"== {g} window {wobble1320.WINDOWS[g]}, {label}")
            lines.append(f"{'clip':10s} {'export':9s} {'F':>7s} {'rest':>7s} {'L_step':>7s} {'A_step':>7s} {'A_step/F':>8s} {'dF':>7s}")
            for ex, suffix in (("lossless", ""), ("x264", ".x264"), ("sharpen", ".sharp")):
                for n in ("dev", "ov2", "ov3", "ov4"):
                    if n + suffix not in store:
                        continue
                    r, base = store[n + suffix][g], store["ov2" + suffix][g]
                    lines.append(f"{n:10s} {ex:9s} {r['F']:7.4f} {r['rest']:7.4f} {r['L_step']:7.4f} {r['A_step']:7.4f} "
                                 f"{r['A_step'] / r['F']:8.3f} {100 * (r['F'] / base['F'] - 1):+6.1f}%")
    if os.path.exists(f"{OUT}/psnr.json"):
        lines.append("== luma PSNR (dB, stored Y, 8 bit) in each window, by frame set")
        for g, d in json.load(open(f"{OUT}/psnr.json")).items():
            for name, row in d.items():
                lines.append(f"{g:7s} {name:26s} " + "  ".join(f"{s} {v}" for s, v in row.items()))
    open(f"{OUT}/TABLE.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def stage_sheet():
    from PIL import Image

    wx, wy, size = wobble1320.WINDOWS["text"]
    frames, tiles = (101, 102, 103, 104), []
    for k in OVERLAPS:
        clip = np.memmap(f"{DATA}/ov{k}.yuv", dtype=np.uint8, mode="r", shape=(FRAMES, H * 3 // 2, W))
        tiles.append(np.concatenate([np.asarray(clip[t, wy : wy + size, wx : wx + size]) for t in frames], axis=1))
    sheet = np.concatenate(tiles, axis=0).repeat(2, axis=0).repeat(2, axis=1)
    Image.fromarray(sheet).save(f"{OUT}/text-window-f101-104-ov2-ov3-ov4.png")
    log("sheet: rows overlap 2, 3, 4; columns frames 101-104 (chunk start at 102); stored Y, 2x")


def stage_selftest():
    """No weights: the tile pair's stitch against the whole frame's stitch on random tiles, and the join's frame
    count and fade weights on constant clips."""
    geo, j = Geo(), Join(2)
    g = torch.Generator().manual_seed(1330)
    tiles = [[torch.rand(1, 3, 1, 256, 256, generator=g) for _ in geo.xs] for _ in geo.ys]
    whole = j._stitch_tiles(tiles, geo.yov, geo.xov)
    assert whole.shape[-2:] == (H, W), whole.shape
    for group, ((a0, a1), (b0,)) in GROUPS.items():
        y0, y1, x0, x1 = geo.valid(group)
        e0, e1 = geo.exact_x(group)
        part = stitch_pair(j, geo, group, [tiles[a][b0] for a in (a0, a1)])
        reg = part[..., y0 - geo.ys[a0] : y1 - geo.ys[a0], x0 - geo.xs[b0] : x1 - geo.xs[b0]]
        diff = (reg - whole[..., y0:y1, x0:x1]).abs().amax((0, 1, 2, 3))  # per column; tiles are in 0-1
        assert float(diff[e0 - x0 : e1 - x0].max()) == 0, group
        off = [x for x in range(x0, x1) if not e0 <= x < e1]
        worst = max((float(diff[x - x0]) for x in off), default=0.0)
        wx, _, size = wobble1320.WINDOWS[group]
        n = sum(wx <= x < wx + size for x in off)
        assert worst <= 0.1875 and n <= 16, (group, worst, n)
        log(f"selftest: {group} region y {y0}-{y1} x {x0}-{x1}: equals the whole stitch at x {e0}-{e1}; {n} window columns "
            f"lack the neighbour tile's share, at most {worst:.3f} of the tiles' difference")
    for k in OVERLAPS:
        e = max(4 * k - 3, 0)
        regs = (torch.full((1, 3, 4 * (5 + k), 2, 2), float(i)) for i in range(CLIPS))
        dec = Join(k, regs)._decode(torch.zeros(1, 1, 72, 1, 1))
        v = dec[0, 0, :, 0, 0]
        assert dec.shape[2] == FRAMES and float(v[16]) == 0 and float(v[17]) == 0 and abs(float(v[18]) - 1 / e) < 1e-6, (k, dec.shape, v[16:20])
        assert float(v[17 + e]) == 1 and float(v[17 * 13 + e]) == 13 and float(v[242]) == 13, (k, v[-6:])
        log(f"selftest: overlap {k}: {dec.shape[2]} frames, fade over {e} frames, frame 17 all from the earlier decode, frame 18 weight {float(v[18]):.3f}")


def main():
    os.makedirs(DATA, exist_ok=True)
    stage, args = sys.argv[1], sys.argv[2:]
    {"selftest": stage_selftest, "time": stage_time, "dec": stage_dec, "interim": stage_interim, "frames": stage_frames, "psnr": stage_psnr,
     "table": stage_table, "sheet": stage_sheet}[stage](*args)


if __name__ == "__main__":
    main()
