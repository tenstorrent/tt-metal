#!/usr/bin/env python3
"""vae1271.py: task #1271, RULE-DIP.txt (5), share V: the H3 video VAE alone on a start picture, CPU fp32, with the
authors' own code (diffusers' AutoencoderKLMiniMaxH3 of task 1124's reference environment) and the authors' recipe
for a keyframe (modular_pipelines/minimax_h3/encoders.py:127-136: ImageNet-normalized pixels, the posterior sampled
under seed 42, rounded to float16; decoders.py:183-191 for the way back). V = luma(decode(encode(picture)) frame 0)
- luma(picture), whole frame and the head window. The authors' decoder takes no single latent frame
(autoencoder_kl_minimax_h3.py:806-808: 1 latent frame + token_drop 3 gives 0 chunks), so the keyframe's latent is
repeated to STILL latent frames (a still clip) and frame 0 of the decode is read. For the first picture also the
posterior's mode (what the sampling adds) and frame 4 of the still (does the still drift).
Run: fasth3-cpu <venv-ref>/bin/python -I vae1271.py <out.json> <picture.png>..."""
import json
import os
import sys
import time

import numpy as np
import torch
from diffusers import AutoencoderKLMiniMaxH3
from PIL import Image

VAE = "/home/smarton/models/minimax-h3/vae"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # modular_pipeline.py:269-277
W601 = np.array([0.299, 0.587, 0.114], np.float32)
HEAD = (240, 328, 224, 208)  # x, y, w, h: RULE-DIP's head window
STILL = 3  # latent frames: the least the decoder takes
# VAE1271_CROP="x,y,w,h": run the VAE on that window of each picture only (the whole frame took 33 min a picture on
# 4 threads at 14:05-14:45 PST 12-03); the rows then hold the window's mean (dY) and the head window's (dY_head).
CROP = tuple(int(v) for v in os.environ["VAE1271_CROP"].split(",")) if os.environ.get("VAE1271_CROP") else None


def luma(rgb):
    return rgb.astype(np.float32) @ W601


def main():
    out, pictures = sys.argv[1], sys.argv[2:]
    torch.set_num_threads(4)
    vae = AutoencoderKLMiniMaxH3.from_pretrained(VAE, torch_dtype=torch.float32, use_safetensors=True).eval()
    lm = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    ls = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    pm, ps = torch.tensor(MEAN).view(1, -1, 1, 1, 1), torch.tensor(STD).view(1, -1, 1, 1, 1)
    rows = {}
    x, y, w, h = HEAD
    if CROP:
        x, y = x - CROP[0], y - CROP[1]
        assert 0 <= x and 0 <= y and x + w <= CROP[2] and y + h <= CROP[3], "the head window must lie in the crop"
    for n, p in enumerate(pictures):
        t = time.time()
        rgb = np.asarray(Image.open(p).convert("RGB"), np.uint8)
        if CROP:
            rgb = np.ascontiguousarray(rgb[CROP[1]:CROP[1] + CROP[3], CROP[0]:CROP[0] + CROP[2]])
        pix = torch.from_numpy(rgb).permute(2, 0, 1)[None, :, None]  # (1, 3, 1, H, W) uint8
        row = {"size": list(rgb.shape[:2]), "crop": CROP}
        with torch.no_grad():
            posterior = vae.encode((pix.float().div(255.0) - pm) / ps, return_dict=False)[0]
            arms = [("sampled", posterior.sample(generator=torch.Generator().manual_seed(42)))]
            if n == 0:
                arms.append(("mode", posterior.mode()))
            for name, lat in arms:
                lat = ((lat.to(torch.float16).float() - lm) / ls) * ls + lm  # the round trip through the normalized form
                vid = vae.decode(lat.repeat(1, 1, STILL, 1, 1), return_dict=False)[0]
                vid = (vid.float() * ps + pm).clamp(0, 1)
                a = luma(rgb)
                row[name] = {"latent_shape": list(lat.shape), "frames_out": int(vid.shape[2])}
                for key, f in (("", 0), ("_f4", min(4, vid.shape[2] - 1))):
                    back = (vid[0, :, f].permute(1, 2, 0) * 255.0).round().numpy().astype(np.uint8)
                    d = luma(back) - a
                    row[name].update({"dY" + key: float(d.mean()), "dY_head" + key: float(d[y:y + h, x:x + w].mean()),
                                      "psnr" + key: float(10 * np.log10(255.0 ** 2 / np.mean((back.astype(np.float32) - rgb) ** 2)))})
                    if name == "sampled" and f == 0:
                        Image.fromarray(back).save(out.replace(".json", "") + "-" + p.split("/")[-1])
        row["seconds"] = round(time.time() - t, 1)
        rows[p] = row
        print(p.split("/")[-1], json.dumps(row), flush=True)
        json.dump(rows, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
