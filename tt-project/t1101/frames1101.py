# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t1101: the 640x480 start and last frames of both scenes, from the 1024x768 frames of the 1024x768 controls.

The 1024x768 frames are task 1086's (the centre crop, columns 160-1183, of the 1344x768 frames, no resize). Each is
resized to 640x480 (the same 4:3 picture, no crop) with PIL LANCZOS, the filter the pipeline's own keyframe fitting
uses (pipelines/minimax_h3/packing.py) and task 1100's frames1100.py used. Usage: python -I frames1101.py <frames dir>
"""
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image

root = Path(sys.argv[1])
src, dst = root / "1024x768", root / "640x480"
dst.mkdir(exist_ok=True)
for name in ("c4-s42-f0", "c4-s42-f242", "ca-s6-f0", "ca-s6-f242"):
    image = Image.open(src / f"{name}.png").convert("RGB")
    assert image.size == (1024, 768), image.size
    out = dst / f"{name}.png"
    image.resize((640, 480), Image.Resampling.LANCZOS).save(out)
    print(json.dumps({"frame": name, "from": str(src / f"{name}.png"), "to": str(out), "filter": "PIL LANCZOS",
                      "sha256": hashlib.sha256(out.read_bytes()).hexdigest()[:16]}))
