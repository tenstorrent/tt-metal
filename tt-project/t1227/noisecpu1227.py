"""noisecpu1227.py: CPU check (no device): does our pipeline's noise draw at seed 44 for a 448x256, 124-frame clip with two
anchored pictures equal the noise the authors' pipeline drew in the CPU reference (ref1227.py's noise-*.pt)? If it does,
a device twin at that size starts from the reference's own noise and its final latent can be set beside the reference's.
Run with run1227.sh's PYTHONPATH; a few seconds."""
import sys

import torch

from models.tt_dit.pipelines.minimax_h3 import packing
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm

ref = sys.argv[1]
theirs = {n: torch.load(f"{ref}/noise-{n}.pt").float() for n in ("condition-first", "condition-last", "video", "audio")}
print("theirs:", {n: tuple(v.shape) for n, v in theirs.items()})
frames = theirs["video"].shape[2] if theirs["video"].dim() == 5 else None
kw = dict(latent_channels=24, num_latent_frames=int(sys.argv[2]), latent_height=16, latent_width=28,
          num_audio_latents=packing.audio_latent_num_frames(124), audio_latent_channels=32, patch_size=(1, 2, 2))
try:
    ours = pm.draw_request_latents(torch.Generator().manual_seed(44), condition_latent_shapes=((1, 16, 28), (1, 16, 28)), **kw)
except Exception as e:
    print("patch_size tuple refused:", type(e).__name__, e)
    kw["patch_size"] = 2
    ours = pm.draw_request_latents(torch.Generator().manual_seed(44), condition_latent_shapes=((1, 16, 28), (1, 16, 28)), **kw)
print("ours:", [tuple(x.shape) for x in ours], "video frames of theirs:", frames)
pairs = (("condition", ours[0], torch.cat([theirs["condition-first"].flatten(), theirs["condition-last"].flatten()])),
         ("video", ours[1], theirs["video"]), ("audio", ours[2], theirs["audio"]))
for name, a, b in pairs:
    a, b = a.float().flatten(), b.float().flatten()
    same_n = a.numel() == b.numel()
    multiset = same_n and bool(torch.equal(a.sort().values, b.sort().values))
    print(f"{name}: ours {a.numel()} values, theirs {b.numel()}; same values in some order: {multiset}; "
          f"same order: {same_n and bool(torch.equal(a, b))}; first values ours {a[:3].tolist()} theirs {b[:3].tolist()}")
