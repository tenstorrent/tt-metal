"""t2080 step C, ON yyz2-d26u08, CPU fp32: the authors' VAE decode of one saved picture latent with the chunk grid
moved, to see whether the 17-frame step follows the chunk boundary or stays on the same latent frames.

From awin2075.py (the authors' `_decode` body: `_decode_clip` per chunk, `_blend` between chunks).

Time mapping (authors' code): latent frame t = 5c + r. r = 0 ("anchor") holds ONE output frame, 17c, as the last of
its 4 decoded frames (the first 3 are padding, never shown); r = 1..4 hold 4 output frames each,
17c + 1 + 4(r-1) .. + 3. A clip of 7 latent frames decodes to 28 frames.

Variants:
  s0  chunk c = latents [5c, 5c+7): the authors' decode (clip frames 3-19 = head, 23-27 = tail). Control.
  s1  chunk c = latents [5c+1, 5c+8)   s2  chunk c = latents [5c+2, 5c+9)
      Same recipe on the moved grid: the padding frames of the anchor inside the clip are left out, the clip's first 3
      frames are dropped (as the authors do), the next 17 real frames are the head, the last 5 the tail, cross-faded
      over 5 frames with the next chunk's head. Every output frame keeps its own latent frame, so it is the same video
      in time; the chunk boundary (first cross-faded frame, 100% old chunk) moves from 17k to 17k+4 (s1), 17k+8 (s2).
  u   one clip over latents [0, N): no chunk boundary, no cross-fade (N tried from the list given, largest first).

Only the tiles that cover the two regions are decoded (the authors' tile grid and stitch; other tiles are zeros), so
values are the authors' inside the regions only.

Use: python -u -I awinC2080.py <vae-latent.npy> <vae dir> <out dir> <s0|s1|s2|u> <chunks | N,N,..> <threads>
Writes: progress.jsonl, y.npz (8-bit luma crops of the regions per output frame), rows.txt, rows.json, DONE.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
REG = {"rail": (1190, 1326, 219, 261), "reel": (620, 681, 428, 462)}  # x0, x1, y0, y1
PAD = 4  # pixels kept around each region in y.npz; tiles are chosen on the region + PAD

lat_path, vae_dir, out, variant, arg, threads = (
    sys.argv[1],
    sys.argv[2],
    Path(sys.argv[3]),
    sys.argv[4],
    sys.argv[5],
    int(sys.argv[6]),
)
out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(threads)
t0 = time.time()


def log(**kw):
    kw = {"s": round(time.time() - t0, 1), **kw}
    with open(out / "progress.jsonl", "a") as f:
        f.write(json.dumps(kw) + "\n")
    print(json.dumps(kw), flush=True)


import diffusers
from diffusers.models.autoencoders import autoencoder_kl_minimax_h3 as mod

arr = np.load(lat_path)
log(
    step="start",
    variant=variant,
    shape=list(arr.shape),
    array_sha256=hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest(),
    torch=torch.__version__,
    diffusers=diffusers.__version__,
)
vae = mod.AutoencoderKLMiniMaxH3.from_pretrained(vae_dir, torch_dtype=torch.float32, local_files_only=True).eval()
cs, td, tr = vae.tokens_chunk_size, vae.config.token_drop, vae.temporal_compression_ratio
cf, pre, fo, ov = cs * tr, vae.frame_pre_padding, vae.frame_overlap, vae.token_overlap
step = cf - pre
log(
    step="loaded",
    tile=[vae.tile_sample_min_height, vae.tile_sample_min_width],
    tile_min_overlap=[vae.tile_sample_min_overlap_height, vae.tile_sample_min_overlap_width],
    use_tiling=bool(vae.use_tiling),
    clip_length=vae.config.clip_length,
    token_drop=td,
    tokens_chunk_size=cs,
    token_overlap=ov,
    frame_pre_padding=pre,
    frame_overlap=fo,
)
assert td > 0 and step == 17 and fo == 5 and pre == tr - 1, (td, cf, pre, fo, tr)
z = torch.from_numpy(arr).to(torch.float32)
T = z.shape[2]
mean = torch.tensor(MEAN).view(1, 3, 1, 1, 1)
std = torch.tensor(STD).view(1, 3, 1, 1, 1)
BOX = {n: (x0 - PAD, x1 + PAD, y0 - PAD, y1 + PAD) for n, (x0, x1, y0, y1) in REG.items()}


def real_frames(tokens):
    """(clip frame j, output frame f) of every decoded frame that is a real output frame."""
    o = []
    for p, t in enumerate(tokens):
        c, r = divmod(t, cs)
        for sub in range(tr):
            j = p * tr + sub
            if r == 0:
                if sub == tr - 1:
                    o.append((j, step * c))
            else:
                o.append((j, step * c + 1 + tr * (r - 1) + sub))
    return o


def decode_clip_sel(zc):
    """The authors' `_decode_clip`, decoding only the tiles that touch a region box; the rest are zeros."""
    if not vae.use_tiling:
        return vae._decode_clip(zc), "no tiling"
    ratio = vae.spatial_compression_ratio
    height, width = zc.shape[-2] * ratio, zc.shape[-1] * ratio
    yi, yl, yo = vae._split_tiles(height, vae.tile_sample_min_height, vae.tile_sample_min_overlap_height)
    xi, xl, xo = vae._split_tiles(width, vae.tile_sample_min_width, vae.tile_sample_min_overlap_width)
    need = []
    for a, (ip, il) in enumerate(zip(yi, yl)):
        for b, (jp, jl) in enumerate(zip(xi, xl)):
            if any(jp < x1 and jp + jl > x0 and ip < y1 and ip + il > y0 for (x0, x1, y0, y1) in BOX.values()):
                need.append((a, b))
    dec = {}
    for a, b in need:
        tile = zc[
            ...,
            yi[a] // ratio : yi[a] // ratio + yl[a] // ratio,
            xi[b] // ratio : xi[b] // ratio + xl[b] // ratio,
        ]
        dec[(a, b)] = vae.decoder(vae.post_quant_conv(tile))
    ref = next(iter(dec.values()))
    rows = [
        [
            dec[(a, b)] if (a, b) in dec else ref.new_zeros(ref.shape[0], ref.shape[1], ref.shape[2], yl[a], xl[b])
            for b in range(len(xi))
        ]
        for a in range(len(yi))
    ]
    full = vae._stitch_tiles(rows, yo, xo)
    return full, {"tiles": need, "of": [len(yi), len(xi)], "y": [list(map(int, yi)), list(map(int, yl))],
                  "x": [list(map(int, xi)), list(map(int, xl))]}


def crop(x):  # (1, 3, F, H, W) -> {region: (1, 3, F, h, w)}
    return {n: x[..., c:d, a:b].clone() for n, (a, b, c, d) in BOX.items()}


frames = None
regs = {}
with torch.inference_mode():
    if variant == "u":
        last = None
        for N in [int(v) for v in arg.split(",")]:
            N = min(N, T)
            try:
                t1 = time.time()
                clip, info = decode_clip_sel(z[:, :, 0:N])
                rf = [(j, f) for j, f in real_frames(range(N)) if j >= pre]
                assert clip.shape[2] == N * tr, (clip.shape, N)
                frames = [f for _, f in rf]
                regs = crop(clip[:, :, [j for j, _ in rf]])
                log(step="unchunked", latents=[0, N], clip_frames=int(clip.shape[2]), out_frames=[frames[0], frames[-1]],
                    info=info, seconds=round(time.time() - t1, 1))
                del clip
                break
            except Exception as e:  # too big for memory, or the decoder refuses the length: try the next span
                last = repr(e)[:300]
                log(step="unchunked-failed", latents=[0, N], error=last)
        if frames is None:
            raise SystemExit(f"no un-chunked span decoded: {last}")
    else:
        s = int(variant[1:])
        heads, tails, hf = [], [], []
        for c in range(int(arg)):
            toks = list(range(cs * c + s, cs * c + s + cs + ov))
            if toks[-1] >= T:
                log(step="stop", chunk=c, why="past the end of the latents", tokens=[toks[0], toks[-1]], T=T)
                break
            t1 = time.time()
            clip, info = decode_clip_sel(z[:, :, toks[0] : toks[-1] + 1])
            assert clip.shape[2] == len(toks) * tr, clip.shape
            rf = [(j, f) for j, f in real_frames(toks) if j >= pre]
            assert len(rf) == step + fo, len(rf)
            fl = [f for _, f in rf]
            assert fl == list(range(fl[0], fl[0] + step + fo)), fl
            assert not hf or fl[0] == hf[-1] + step, (fl[0], hf)
            if s == 0:
                assert [j for j, _ in rf] == list(range(pre, cf)) + list(range(cf + pre, cf + pre + fo)), rf
            heads.append(crop(clip[:, :, [j for j, _ in rf[:step]]]))
            tails.append(crop(clip[:, :, [j for j, _ in rf[step:]]]))
            hf.append(fl[0])
            log(step="chunk", chunk=c, latents=[toks[0], toks[-1] + 1], head_frames=[fl[0], fl[step - 1]],
                tail_frames=[fl[step], fl[-1]], head_clip_j=[j for j, _ in rf[:step]],
                tail_clip_j=[j for j, _ in rf[step:]], info=info if c == 0 else None,
                seconds=round(time.time() - t1, 1))
            del clip
        n = len(heads)
        assert n > 0
        frames = list(range(hf[0], hf[0] + step * n))
        for name in REG:
            parts = [heads[0][name]] + [vae._blend(tails[i - 1][name], heads[i][name], fo, dim=-3) for i in range(1, n)]
            regs[name] = torch.cat(parts, dim=2)

F = len(frames)
f0 = frames[0]
assert frames == list(range(f0, f0 + F)), frames
save = {"frames": np.array(frames)}
Y = {}
for name in REG:
    rgb = (regs[name] * std + mean)[0].clamp(0, 1)  # (3, F, h, w)
    assert rgb.shape[1] == F, (rgb.shape, F)
    y = torch.round(16 + 219 * (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2])).numpy()  # as cmp2075.py's to_y
    Y[name] = y[:, PAD:-PAD, PAD:-PAD].astype(np.float64)  # the region itself
    save[f"box_{name}"] = np.array(BOX[name])
    save[f"y_out_{name}"] = y.astype(np.uint8)
np.savez_compressed(out / "y.npz", **save)

SH = {"17k": 0, "17k+4": 4, "17k+8": 8}  # boundary frames of s0, s1, s2


def pair(d, t, lo, hi):
    m = (t >= lo) & (t <= hi)
    o = {"frames": [int(lo), int(hi)]}
    other = m.copy()
    for k, sh in SH.items():
        sel = m & (t % 17 == sh)
        other &= t % 17 != sh
        o[k] = round(float(d[sel].mean()), 3) if sel.any() else None
        o[k + "_each"] = {int(a): round(float(b), 2) for a, b in zip(t[sel], d[sel])}
    o["elsewhere"] = round(float(d[other].mean()), 3) if other.any() else None
    o["not_17k"] = round(float(d[m & (t % 17 != 0)].mean()), 3)  # task 2075's "elsewhere"
    return o


rows, lines = {"variant": variant, "frames": [f0, f0 + F - 1]}, []
for name in REG:
    y = Y[name]
    d = np.abs(y[:-2] - 2 * y[1:-1] + y[2:]).mean(axis=(1, 2))  # task 2075's measure, frame t = f0 + 1 + index
    mu = y.mean(axis=(1, 2))
    dm = mu[:-2] - 2 * mu[1:-1] + mu[2:]  # second difference of the region mean, signed
    t = np.arange(f0 + 1, f0 + 1 + d.size)
    full = pair(d, t, t[0], t[-1])
    common = pair(d, t, 9, 66) if t[0] <= 9 and t[-1] >= 66 else None
    top = [int(v) for v in t[np.argsort(d)[::-1][:8]]]
    rows[name] = {
        "full": full,
        "common_9_66": common,
        "top8_frames_by_d2": top,
        "d2_per_frame": {int(a): round(float(b), 3) for a, b in zip(t, d)},
        "d2_of_region_mean_per_frame": {int(a): round(float(b), 3) for a, b in zip(t, dm)},
    }
    for tag, p in (("all frames", full), ("frames 9-66", common)):
        if p:
            lines.append(
                f"{variant} {name} {tag} {p['frames'][0]}-{p['frames'][1]}: d2 at 17k {p['17k']} / at 17k+4 {p['17k+4']}"
                f" / at 17k+8 {p['17k+8']} / elsewhere {p['elsewhere']}  (task 2075 pair: at 17k {p['17k']} / not 17k"
                f" {p['not_17k']})"
            )
    lines.append(f"{variant} {name} 8 largest d2 at frames (largest first): {top}")
    lines.append(f"{variant} {name} d2 per frame: " + " ".join(f"{int(a)}:{b:.2f}" for a, b in zip(t, d)))
    lines.append(f"{variant} {name} d2 of region mean per frame: " + " ".join(f"{int(a)}:{b:+.2f}" for a, b in zip(t, dm)))
(out / "rows.json").write_text(json.dumps(rows) + "\n")
(out / "rows.txt").write_text("\n".join(lines) + "\n")
print("\n".join(l for l in lines if "per frame" not in l), flush=True)
log(step="done", frames=[f0, f0 + F - 1])
(out / "DONE").write_text("done\n")
