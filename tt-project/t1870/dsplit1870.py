"""t1870 decode split, ON yyz2-d26u08, CPU fp32: the authors' VAE decode of ONE saved terminal latent.

The latent is the device job's dump/vae-latent.npy: what entered the device's vae.decode ([1,24,T,h,w] fp32, already
de-normalized with the VAE's latents_mean/latents_std, the picture's condition rows dropped). The decoder is the
authors' AutoencoderKLMiniMaxH3 (diffusers of task 1841's venv) with the authors' fp32 weights. Same layout, chunk
borders, tiles, cross-fades and trim as the device (the device code is a port of this `_decode`): the loop below IS
the authors' `_decode` with only the chunk ORDER changed, so the chunks that hold frames 0, 8, 120, 24 come first and
those frames are written early. Each chunk goes through the authors' `_decode_clip` (256 px tiles, overlap >= 64 px,
linear cross-fade) and chunks are joined by the authors' `_blend` (5-frame linear cross-fade). Chunks are decoded
independently, so the order changes no value.

Pixels: the VAE returns ImageNet-normalized RGB; rgb = clamp(x * std + mean, 0, 1) as the tree's _decode_video_host.

Use: python -u -I dsplit1870.py <vae-latent.npy> <vae dir> <out dir> <src-flash.commit> [1 = the four frames only]
Writes in <out dir>: progress.jsonl, auth-fNNN-{vae,preclamp,rgb}.npy (fp32 [3,H,W]), FRAMES-DONE, weights.sha256,
then auth-luma.json (mean luma of every frame), auth-rgb-preclamp-f16.npy (the whole clip), meta.json, OUT.sha256, DONE.
"""
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
FRAMES = (0, 8, 120, 24)  # in the order they are wanted


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def pst():
    return time.strftime("%H:%M:%S", time.gmtime(time.time() - 8 * 3600)) + " PST"


def luma255(rgb):  # rgb [3, ...] in 0-1 -> BT.601 luma on the 0-255 scale
    return 255.0 * (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2])


def main():
    lat_path, vae_dir, out, commit_file = sys.argv[1:5]
    frames_only = len(sys.argv) > 5 and sys.argv[5] == "1"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    threads = int(os.environ.get("THREADS", "16"))
    torch.set_num_threads(threads)
    t0 = time.time()

    def log(**kw):
        kw = {"t": pst(), "s": round(time.time() - t0, 1), **kw}
        with open(out / "progress.jsonl", "a") as f:
            f.write(json.dumps(kw) + "\n")
        print(json.dumps(kw), flush=True)

    import diffusers
    from diffusers.models.autoencoders import autoencoder_kl_minimax_h3 as mod

    arr = np.load(lat_path)
    meta = {
        "latent": {
            "path": lat_path,
            "file_sha256": sha(lat_path),
            "array_bytes_sha256": hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest(),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
        },
        "torch": torch.__version__,
        "diffusers": diffusers.__version__,
        "vae_module": {"file": mod.__file__, "sha256": sha(mod.__file__)},
        "src_flash_commit": Path(commit_file).read_text().split()[0],
        "vae_dir": vae_dir,
        "threads": threads,
        "dtype": "float32",
        "pixel_mean": MEAN,
        "pixel_std": STD,
    }
    log(step="start", **meta["latent"])

    weights = {}

    def hash_weights():
        for p in sorted(Path(vae_dir).iterdir()):
            if p.is_file():
                weights[p.name] = sha(p)
        (out / "weights.sha256").write_text("".join(f"{v}  {k}\n" for k, v in weights.items()))

    hasher = threading.Thread(target=hash_weights, daemon=True)
    hasher.start()

    vae = mod.AutoencoderKLMiniMaxH3.from_pretrained(vae_dir, torch_dtype=torch.float32, local_files_only=True).eval()
    cs, td, tr = vae.tokens_chunk_size, vae.config.token_drop, vae.temporal_compression_ratio
    cf, pre, fo = cs * tr, vae.frame_pre_padding, vae.frame_overlap
    meta["geometry"] = {
        "use_tiling": bool(vae.use_tiling),
        "tile": [vae.tile_sample_min_height, vae.tile_sample_min_width],
        "tile_min_overlap": [vae.tile_sample_min_overlap_height, vae.tile_sample_min_overlap_width],
        "clip_length": vae.config.clip_length,
        "token_drop": td,
        "tokens_chunk_size": cs,
        "token_overlap": vae.token_overlap,
        "frame_pre_padding": pre,
        "frame_overlap": fo,
    }
    units = [0]

    def hook(_m, _i, _o):
        units[0] += 1
        if units[0] <= 3 or units[0] % 7 == 0:
            log(step="unit", n=units[0])

    vae.decoder.register_forward_hook(hook)
    log(step="loaded", geometry=meta["geometry"])

    z = torch.from_numpy(arr).to(torch.float32)
    num_tokens = z.shape[2] + td
    pad_tokens = (-num_tokens) % cs
    num_chunks = (num_tokens + pad_tokens) // cs - int(td > 0)
    tokens_before_pad = z.shape[2]
    if pad_tokens > 0:
        z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2)
    intra_tail = vae.config.clip_length % tr
    pad_frames = sum(
        intra_tail if intra_tail and (tokens_before_pad + k) % cs == 0 else tr for k in range(pad_tokens)
    )
    step = cf - pre  # output frames per chunk
    total = num_chunks * step + (fo if td > 0 else 0) - pad_frames
    meta["chunks"] = {"num_chunks": num_chunks, "pad_tokens": pad_tokens, "pad_frames": pad_frames,
                      "frames_per_chunk": step, "frames": total}
    heads, tails = {}, {}

    def out_chunk(i):  # the authors' `_decode` body for chunk i
        if i == 0 or td == 0:
            return heads[i]
        return vae._blend(tails[i - 1], heads[i], fo, dim=-3)

    def ready(i):
        return i in heads and (i == 0 or td == 0 or (i - 1) in tails)

    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    saved = {}

    def emit():
        for f in FRAMES:
            i = f // step
            if f in saved or f >= total or i >= num_chunks or not ready(i):
                continue
            x = out_chunk(i)[0, :, f - i * step].clone()
            pre_c = x * std + mean
            rgb = pre_c.clamp(0, 1)
            for tag, a in (("vae", x), ("preclamp", pre_c), ("rgb", rgb)):
                np.save(out / f"auth-f{f:03d}-{tag}.npy", a.numpy().astype(np.float32))
            saved[f] = {"vae_min": float(x.min()), "vae_max": float(x.max()), "vae_mean": float(x.mean()),
                        "luma_rgb": float(luma255(rgb).mean()), "luma_preclamp": float(luma255(pre_c).mean())}
            log(step="frame", frame=f, **saved[f])
        if len(saved) == len(FRAMES) and not (out / "FRAMES-DONE").exists():
            (out / "FRAMES-DONE").write_text(pst() + "\n")

    want = []
    for f in FRAMES:
        i = min(f // step, num_chunks - 1)
        for c in ((i - 1, i) if i > 0 and td > 0 else (i,)):
            if c not in want:
                want.append(c)
    order = want + ([] if frames_only else [c for c in range(num_chunks) if c not in want])
    meta["order"] = order
    log(step="order", order=order, **meta["chunks"])

    with torch.inference_mode():
        for c in order:
            t1 = time.time()
            clip = vae._decode_clip(z[:, :, c * cs : c * cs + cs + vae.token_overlap])
            for j in range(int(td > 0) + 1):
                part = clip[:, :, j * cf : j * cf + cf][:, :, pre:].clone()
                (heads if j == 0 else tails)[c] = part
            log(step="chunk", chunk=c, clip_frames=int(clip.shape[2]), seconds=round(time.time() - t1, 1))
            del clip
            emit()

        hasher.join()
        meta["weights_sha256"] = weights
        meta["frames"] = saved
        if frames_only:
            meta["whole_clip"] = "not decoded (frames only)"
        else:
            parts = [out_chunk(i) for i in range(num_chunks)] + ([tails[num_chunks - 1]] if td > 0 else [])
            dec = torch.cat(parts, dim=2)
            if pad_frames > 0:
                dec = dec[:, :, :-pad_frames]
            m5, s5 = mean.view(1, 3, 1, 1, 1), std.view(1, 3, 1, 1, 1)
            pre_c = dec * s5 + m5
            del dec, parts
            luma = [float(luma255(pre_c[0, :, f].clamp(0, 1)).mean()) for f in range(pre_c.shape[2])]
            (out / "auth-luma.json").write_text(json.dumps(
                {"what": "mean BT.601 luma (0-255 scale) of every frame, whole frame, rgb = clamp(x*std+mean, 0, 1)",
                 "frames": len(luma), "luma": luma}) + "\n")
            np.save(out / "auth-rgb-preclamp-f16.npy", pre_c.numpy().astype(np.float16))
            meta["whole_clip"] = {"file": "auth-rgb-preclamp-f16.npy", "shape": list(pre_c.shape),
                                  "what": "x*std+mean before the clamp, float16"}
    meta["seconds"] = round(time.time() - t0, 1)
    meta["ended"] = pst()
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    names = sorted(p.name for p in out.iterdir() if p.is_file() and p.name not in ("OUT.sha256", "DONE", "progress.jsonl"))
    (out / "OUT.sha256").write_text("".join(f"{sha(out / n)}  {n}\n" for n in names))
    (out / "DONE").write_text(pst() + "\n")
    log(step="done", seconds=meta["seconds"])


if __name__ == "__main__":
    main()
