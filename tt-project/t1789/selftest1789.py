# t1789: CPU check of the same-noise hook in drive1789.py (no device opened). Run on the box with the job's env and
# T1789_MODE=ref: the hooked draw with (sheet, anchors) must give the twin's video, audio and anchor noise bit for bit.
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drive1789 as d  # noqa: E402

kw = dict(latent_channels=int(os.environ.get("ST_C", "16")), num_latent_frames=8, latent_height=24, latent_width=42,
          num_audio_latents=50, audio_latent_channels=8, patch_size=(1, 2, 2))
frame = (1, 24, 42)
n = d.N_ANCHOR
d.NOW["seed"] = 42
cell = d._draw(torch.Generator().manual_seed(42), condition_latent_shapes=(frame,) * (n + 1), **kw)
facts = dict(d.NOISE)
twin = d._orig_draw(torch.Generator().manual_seed(42), condition_latent_shapes=(frame,) * n, **kw)
rows = twin[0].shape[0]
assert torch.equal(cell[1], twin[1]) and torch.equal(cell[2], twin[2]), "video or audio noise differs"
assert torch.equal(cell[0][-rows:], twin[0]), "anchor noise differs"
assert cell[0].shape[0] == rows // n * (n + 1), (cell[0].shape, twin[0].shape)
assert facts["hooked"] and facts["cond_anchor"] == d._sha(twin[0]) and facts["video"] == d._sha(twin[1])
print("SELFTEST ok", d.TAG, d.MODE, "cond", tuple(cell[0].shape), "video", tuple(cell[1].shape), "audio", tuple(cell[2].shape), facts)
