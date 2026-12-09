#!/usr/bin/env python3
"""fit1622.py SRC_DIR OUT_DIR: task 1622's start and last pictures at the two canvases.
The tree stretches a first keyframe that is not at canvas size (packing.prepare_keyframe_image, stretch=True), so the
pictures go in already fitted. 1536x672: the tree's own cover crop of a later keyframe (Lanczos to 1536x878, rows
103..775). 768x1344: Lanczos to 2352x1344, columns 168..936 (the hedgehog side; a centre crop cuts both animals)."""
import hashlib, json, sys
from pathlib import Path
from PIL import Image

FIT = {"1536x672": ((1536, 878), (0, 103, 1536, 775)), "768x1344": ((2352, 1344), (168, 0, 936, 1344))}
src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
rec = {}
for name in ("ex4-first", "ex4-last"):
    im = Image.open(src / f"{name}.png").convert("RGB")
    assert im.size == (1344, 768), im.size
    for size, (resized, box) in FIT.items():
        w, h = map(int, size.split("x"))
        fit = im.resize(resized, Image.LANCZOS).crop(box)
        assert fit.size == (w, h), fit.size
        p = out / f"{name}-z{size}.png"
        fit.save(p)
        rec[p.name] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "from": f"{name}.png", "resized": resized, "crop": box}
(out / "FIT.json").write_text(json.dumps(rec, indent=1) + "\n")
print(json.dumps(rec))
