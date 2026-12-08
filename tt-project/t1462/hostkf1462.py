"""Task 1462: the start picture's keyframe latent from the released VAE on the host, as the posterior's mean and as our
seeded sample, beside the CPU card run's keyframe latents (ComfyUI, which takes the mean) and the device twin's rows.
CPU only, read only; nothing is rendered and no frame is opened.

  hostkf1462.py <vae folder (config.json + safetensors)> <the CPU run's folder> <device kf.npy> <out.json>

Our pipeline (conditioning.py): pixels ImageNet-normalized, moments = encode_clip(pixels), latent =
mean + exp(0.5 * logvar) * randn(seed 42), rounded to fp16, then (latent - latents_mean) / latents_std.
ComfyUI (comfy/ldm/minimax/vae.py encode): the mean, normalized the same way. Rows are in ComfyUI's layout (C, T, H, W).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3
from PIL import Image
from safetensors.torch import load_file

vae_dir, ref, dev_kf, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
PIXEL_MEAN, PIXEL_STD, SEED = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), 42
HEAD = (240, 328, 224, 208)


def unrows(rows, C, F, H, W):
    return rows.reshape(F, H // 2, W // 2, C, 2, 2).transpose(3, 0, 1, 4, 2, 5).reshape(C, F, H, W)


def cmp(a, b, scale):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    x, y, w, h = (v * scale / 16 for v in HEAD)
    ys, xs = slice(int(y), int(np.ceil(y + h))), slice(int(x), int(np.ceil(x + w)))
    ah, bh = a[..., ys, xs], b[..., ys, xs]
    return {
        "pcc": round(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), 6),
        "mean_abs_diff": round(float(np.abs(a - b).mean()), 5),
        "head_pcc": round(float(np.corrcoef(ah.ravel(), bh.ravel())[0, 1]), 6),
        "head_mean_abs_diff": round(float(np.abs(ah - bh).mean()), 5),
    }


config = {k: v for k, v in json.loads((vae_dir / "config.json").read_text()).items() if not k.startswith("_")}
vae = AutoencoderKLMiniMaxH3(**config).eval()
state = {}
for f in sorted(vae_dir.glob("diffusion_pytorch_model*.safetensors")):
    state.update(load_file(str(f)))
half = {k: v for k, v in state.items() if k.startswith(("encoder.", "quant_conv."))}
_, unexpected = vae.load_state_dict(half, strict=False)
assert not unexpected, sorted(unexpected)[:5]
lm = torch.tensor(config["latents_mean"]).view(1, -1, 1, 1, 1)
ls = torch.tensor(config["latents_std"]).view(1, -1, 1, 1, 1)

picture = Image.open(ref / "start-picture.png").convert("RGB")
rec = {"picture": list(picture.size), "tiling": [bool(vae.use_tiling), vae.tile_sample_min_height, vae.tile_sample_min_overlap_height]}
for tag, size, card in (("full", (1344, 768), "p2-keyframe0-latent.npy"), ("small", (896, 512), "p1-keyframe0-latent.npy")):
    img = picture if picture.size == size else picture.resize(size, Image.Resampling.LANCZOS)
    px = torch.from_numpy(np.array(img)).permute(2, 0, 1)[None, :, None].float().div(255.0)
    px = (px - torch.tensor(PIXEL_MEAN).view(1, -1, 1, 1, 1)) / torch.tensor(PIXEL_STD).view(1, -1, 1, 1, 1)
    t0 = time.perf_counter()
    with torch.no_grad():
        moments = vae._encode_clip(px).float()
    took = time.perf_counter() - t0
    mean, logvar = moments.chunk(2, dim=1)
    std = (0.5 * logvar.clamp(-30.0, 20.0)).exp()
    noise = torch.randn(mean.shape, generator=torch.Generator().manual_seed(SEED), dtype=torch.float32)
    sample = (mean + std * noise).to(torch.float16).float()
    mean_n, sample_n = ((mean - lm) / ls)[0].numpy(), ((sample - lm) / ls)[0].numpy()
    card_n = np.load(ref / card)[0].astype(np.float32)
    scale = size[0] / 1344
    r = {
        "moments": list(moments.shape),
        "host_encode_s": round(took, 1),
        "posterior_std_over_latent_std_mean": round(float((std / ls).mean()), 5),
        "host_mean_vs_card": cmp(mean_n, card_n, scale),
        "host_sample_vs_card": cmp(sample_n, card_n, scale),
        "host_sample_vs_host_mean": cmp(sample_n, mean_n, scale),
    }
    if tag == "full":
        rows = np.load(dev_kf).astype(np.float32)
        dev = unrows(rows, 24, 1, size[1] // 16, size[0] // 16)
        r["device_vs_host_sample"] = cmp(dev, sample_n, scale)
        r["device_vs_host_mean"] = cmp(dev, mean_n, scale)
        r["device_vs_card"] = cmp(dev, card_n, scale)
    rec[tag] = r
    print(tag, json.dumps(r), flush=True)
out.write_text(json.dumps(rec, indent=1) + "\n")
