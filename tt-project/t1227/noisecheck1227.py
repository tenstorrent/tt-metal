"""noisecheck1227.py: CPU check of drive_t1227.py's held noise draw (no device).
An anchors-only draw at seed 44 must give job 411's hashes, and the held draw of a clip with a plain picture ahead of
the anchors must give the same video, audio and anchor noise. Run with run1227.sh's PYTHONPATH (the tree copy and the
build's ttnn) through harness/bin/fasth3-cpu. Passed at 05:29 PST 12-03 on tree 51a4e808fa4c."""
import hashlib

import torch

from models.tt_dit.pipelines.minimax_h3 import packing
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm

SEED, JOB411 = 44, ("bb5ae374fa281492", "3a79a1344335e8ff", "8ec790e85d6999d8")  # condition, video, audio
sha = lambda x: hashlib.sha256(x.float().numpy().tobytes()).hexdigest()[:16]
kw = dict(latent_channels=24, num_latent_frames=47, latent_height=48, latent_width=84,
          num_audio_latents=packing.audio_latent_num_frames(158), audio_latent_channels=32, patch_size=(1, 2, 2))
anchors = ((1, 48, 84), (1, 48, 84))
try:
    base = pm.draw_request_latents(torch.Generator().manual_seed(SEED), condition_latent_shapes=anchors, **kw)
except Exception:
    kw["patch_size"] = 2
    base = pm.draw_request_latents(torch.Generator().manual_seed(SEED), condition_latent_shapes=anchors, **kw)
got = tuple(sha(x) for x in base)
print("anchors only:", got, "patch_size", kw["patch_size"], "rows", [tuple(x.shape) for x in base])
assert got == JOB411, (got, JOB411)
plain = (1, 40, 64)  # any plain picture's latent shape
native = pm.draw_request_latents(torch.Generator().manual_seed(SEED), condition_latent_shapes=(plain, *anchors), **kw)
extra = pm.keyframe_condition_noise([plain], kw["latent_channels"], kw["patch_size"], generator=torch.Generator().manual_seed(SEED + 1000003))
held = (torch.cat([extra, base[0]]), base[1], base[2])
assert all(a.shape == b.shape and a.dtype == b.dtype for a, b in zip(held, native))
assert sha(native[1]) != JOB411[1], "a plain picture ahead of the anchors was expected to shift the native video noise"
print("plain + anchors: native video", sha(native[1]), "held video", sha(held[1]), "held anchors", sha(held[0][extra.shape[0]:]))
assert sha(held[0][extra.shape[0]:]) == JOB411[0]
print("ok")
