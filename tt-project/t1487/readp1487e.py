#!/usr/bin/env python3
"""readp1487e.py TREE D: the device clip with the picture gain on (label v1tp arm 2p) against the tree's own
ChromaRampTrim (TREE = the p0c worktree) run on CPU over the as-served device frames (label v1tl arm 2o), byte for byte.
CPU only, inputs read only. Run with the tree's build environment (LD_LIBRARY_PATH, TT_METAL_HOME)."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.dont_write_bytecode = True
TREE, D = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, TREE)
from models.tt_dit.pipelines.minimax_h3 import chroma_ramp  # noqa: E402

H, W, S = 768, 1344, "ex4s-10-f8-{}-s44"
pic = Image.open(D / "frames" / "ex4-first.png").convert("RGB")
if pic.size != (W, H):
    pic = pic.resize((W, H), Image.LANCZOS)
rgb = np.asarray(pic)
raw = np.fromfile(D / "out" / "v1tl" / f"v1tl-{S.format('2o')}.yuv", np.uint8).reshape(-1, H * 3 // 2, W)
dev = np.fromfile(D / "out" / "v1tp" / f"v1tp-{S.format('2p')}.yuv", np.uint8).reshape(-1, H * 3 // 2, W)
got, logs = raw.copy(), []
trim = chroma_ramp.ChromaRampTrim(H, None, logs.append, rgb)
for a, b in ((0, 17), (17, 81), (81, len(got))):
    trim(got[a:b])
g0 = chroma_ramp._picture_magnitude(rgb) / chroma_ramp._magnitude(raw[0], H)
diff = np.abs(got.astype(int) - dev.astype(int))
print(f"B4 device clip, picture gain on, against the tree's trim on CPU over the as-served frames: "
      f"{'equal' if np.array_equal(got, dev) else 'DIFFER'} (max diff {int(diff.max())}, differing bytes "
      f"{int((diff > 0).sum())}); in-tree picture gain at frame 0 {g0:.4f}; logs {logs}")  # fmt: skip
