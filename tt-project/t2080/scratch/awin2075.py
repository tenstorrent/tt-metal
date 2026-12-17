"""t2075, ON yyz2-d26u08, CPU fp32: the authors' VAE decode of the FIRST chunks of one saved picture latent, with the
head and tail of every chunk kept as they are before the 5-frame cross-fade, and the blended frames.

Same loop as tt-project/t1870/dsplit1870.py (the authors' `_decode` body: `_decode_clip` per chunk, `_blend` between
chunks). Chunk c decodes latents [5c, 5c+7) -> 28 frames: 0-2 dropped, 3-19 = head (output frames 17c .. 17c+16),
23-27 = tail (the old chunk's view of output frames 17(c+1) .. 17(c+1)+4).

Use: python -u -I awin2075.py <vae-latent.npy> <vae dir> <out dir> <chunks> <threads>
"""
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
REG = {"rail": (1190, 1326, 219, 261), "reel": (620, 681, 428, 462)}  # x0, x1, y0, y1
M = 24  # margin kept around each region
WIN = (14, 15, 16, 17, 18, 19, 20, 31, 32, 33, 34, 35, 36, 37, 48, 49, 50, 51, 52, 53, 54)

lat_path, vae_dir, out, nchunks, threads = (
    sys.argv[1],
    sys.argv[2],
    Path(sys.argv[3]),
    int(sys.argv[4]),
    int(sys.argv[5]),
)
out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(threads)
t0 = time.time()


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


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
    shape=list(arr.shape),
    array_sha256=hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest(),
    torch=torch.__version__,
    diffusers=diffusers.__version__,
    vae_module_sha256=sha(mod.__file__),
)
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
log(
    step="loaded",
    tile=[vae.tile_sample_min_height, vae.tile_sample_min_width],
    tile_min_overlap=[vae.tile_sample_min_overlap_height, vae.tile_sample_min_overlap_width],
    use_tiling=bool(vae.use_tiling),
    clip_length=vae.config.clip_length,
    token_drop=td,
    tokens_chunk_size=cs,
    token_overlap=vae.token_overlap,
    frame_pre_padding=pre,
    frame_overlap=fo,
)
assert td > 0 and cf - pre == 17 and fo == 5, (td, cf, pre, fo)
z = torch.from_numpy(arr).to(torch.float32)
mean = torch.tensor(MEAN).view(1, 3, 1, 1, 1)
std = torch.tensor(STD).view(1, 3, 1, 1, 1)
heads, tails = [], []
with torch.inference_mode():
    for c in range(nchunks):
        t1 = time.time()
        clip = vae._decode_clip(z[:, :, c * cs : c * cs + cs + vae.token_overlap])
        heads.append(clip[:, :, :cf][:, :, pre:].clone())
        tails.append(clip[:, :, cf : 2 * cf][:, :, pre:].clone())
        log(
            step="chunk",
            chunk=c,
            clip_frames=int(clip.shape[2]),
            head=int(heads[-1].shape[2]),
            tail=int(tails[-1].shape[2]),
            seconds=round(time.time() - t1, 1),
        )
        del clip
    outs = [heads[0]] + [vae._blend(tails[i - 1], heads[i], fo, dim=-3) for i in range(1, nchunks)]
    dec = torch.cat(outs, dim=2) * std + mean  # (1, 3, 17 * nchunks, H, W), before the clamp
    H = torch.stack([h[0] for h in heads]) * std + mean  # (chunks, 3, 17, H, W)
    T = torch.stack([t[0] for t in tails]) * std + mean  # (chunks, 3, 5, H, W)
save = {"frames": np.arange(dec.shape[2])}
for name, (x0, x1, y0, y1) in REG.items():
    a, b, c_, d = x0 - M, x1 + M, y0 - M, y1 + M
    save[f"box_{name}"] = np.array([a, b, c_, d])
    save[f"out_{name}"] = dec[0, :, :, c_:d, a:b].numpy().astype(np.float32)  # (3, F, h, w)
    save[f"head_{name}"] = H[:, :, :, c_:d, a:b].numpy().astype(np.float32)
    save[f"tail_{name}"] = T[:, :, :, c_:d, a:b].numpy().astype(np.float32)
np.savez(out / "regions.npz", **save)
luma = (0.299 * dec[0, 0] + 0.587 * dec[0, 1] + 0.114 * dec[0, 2]).clamp(0, 1)  # (F, H, W)
np.save(out / "luma-all-u8.npy", (luma * 255).round().numpy().astype(np.uint8))
win = [f for f in WIN if f < dec.shape[2]]
np.savez(
    out / "win.npz",
    frames=np.array(win),
    rgb_f16=dec[0, :, win].clamp(0, 1).numpy().astype(np.float16),
    head0_rgb_f16=(H[1:, :, 0])
    .clamp(0, 1)
    .numpy()
    .astype(np.float16),  # each later chunk's own first frame (unused by the blend)
    tail0_rgb_f16=(T[:, :, 0]).clamp(0, 1).numpy().astype(np.float16),
)  # each chunk's tail[0] = the output frame 17(c+1)
hasher.join()
sums = "".join(f"{sha(out / n)}  {n}\n" for n in ("regions.npz", "luma-all-u8.npy", "win.npz", "weights.sha256"))
(out / "OUT.sha256").write_text(sums)
log(step="done", frames=int(dec.shape[2]), weights=weights)
(out / "DONE").write_text("done\n")
