#!/usr/bin/env python3
"""synth1185.py DIR PICTURE: two made-up arms (the start picture blurred, 39 frames each) to test post1185.py before
any frame of the real pair exists. Nothing here is a result."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

d = Path(sys.argv[1])
pic = Image.open(sys.argv[2]).convert("RGB")
rng = np.random.default_rng(0)
for tag, radius in (("hf", 1.2), ("lx", 0.4)):
    (d / tag / "frames").mkdir(parents=True, exist_ok=True)
    for i in range(39):
        f = pic.filter(ImageFilter.GaussianBlur(radius * (1 + i / 60)))
        a = np.asarray(f).astype(np.int16) + rng.integers(-2, 3, (pic.height, pic.width, 3))
        Image.fromarray(a.clip(0, 255).astype(np.uint8)).save(d / tag / "frames" / f"{i:04d}.png")
    (d / tag / "record.json").write_text(json.dumps(
        {"which": tag, "seed": 44, "height": 768, "width": 1344, "num_frames": 39, "frames": 39, "image": "x",
         "prompt_sha256": "p", "noise_sha256": ["a", "b"], "memory_gb": {}}))
print(pic.size)
