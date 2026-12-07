"""#1440 noise check: what one tree draws as start noise, and its 4-forward sigma plan, for #790's text job.

Run once per tree (PYTHONPATH names the tree); prints one JSON line. CPU only: opens no device.
"""
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

from models.tt_dit.models.transformers.minimax_h3 import convert_comfy_minimax_h3 as comfy_h3
from models.tt_dit.models.vae.minimax_h3.vae_minimax_h3 import MiniMaxH3VaeConfig
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as P

WEIGHTS = Path("/home/smarton/models/minimax-h3")
FILE = "/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors"
H, W, STEPS = 768, 1344, 5


def sha(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()[:16]


vae = MiniMaxH3VaeConfig.from_pretrained(WEIGHTS / "vae")
audio = json.loads((WEIGHTS / "audio_vae" / "config.json").read_text())
ratio = vae.spatial_compression_ratio
out = {"tree": sys.argv[1], "latent_channels": vae.latent_channels, "ratio": ratio,
       "audio_latent_channels": audio["latent_channels"], "patch_size": list(P.MINIMAX_H3_PATCH_SIZE)
       if hasattr(P, "MINIMAX_H3_PATCH_SIZE") else None, "noise": {}}
patch = getattr(P, "MINIMAX_H3_PATCH_SIZE", None) or tuple(json.loads(sys.argv[2]))
for frames in (243, 158):
    n = P.align_num_frames(frames)
    lf, la = P.video_latent_num_frames(n), P.audio_latent_num_frames(n)
    for seed in range(5):
        g = torch.Generator().manual_seed(seed)
        cond, video, aud = P.draw_request_latents(
            g, condition_latent_shapes=(), latent_channels=vae.latent_channels, num_latent_frames=lf,
            latent_height=H // ratio, latent_width=W // ratio, num_audio_latents=la,
            audio_latent_channels=audio["latent_channels"], patch_size=patch)
        out["noise"][f"f{frames}s{seed}"] = {"aligned": n, "lat_frames": lf, "audio_lat": la, "cond": cond is None,
                                             "video_shape": list(video.shape), "video": sha(video),
                                             "audio_shape": list(aud.shape), "audio": sha(aud)}
with safe_open(FILE, framework="pt") as f:
    contract = comfy_h3.pdd_contract(f.metadata())
idx = list(comfy_h3.pdd_step_indices(contract, STEPS - 1))
out["pdd_indices"] = idx
out["shifts"] = {m: float(contract.get(f"{m}_scheduler_shift", -1)) for m in ("video", "audio")}
out["sigmas"] = {}
for m in ("video", "audio"):
    nodes, w = comfy_h3.pdd_plan(contract, idx, out["shifts"][m])
    out["sigmas"][m] = [round(float(x), 7) for x in nodes]
    out["sigmas"][m + "_weights_sha"] = sha(torch.as_tensor(w) if not isinstance(w, torch.Tensor) else w)
print("NOISE1440 " + json.dumps(out))
