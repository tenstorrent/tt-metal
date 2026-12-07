#!/usr/bin/env python3
"""task 1424: what serving's reference-picture step makes of the ex4 start picture (CPU only, no model).
usage: refpic1424.py <server copy dir> <picture> <out.png>   (python_env's python -I through fasth3-cpu)
Calls ltx_server.h3.sheet_reference(picture, 1344, 768), as ltx_server.worker does for a reference-picture job."""
import hashlib
import sys

sys.path.insert(0, sys.argv[1])
import numpy as np
from PIL import Image

from ltx_server import h3

img = Image.open(sys.argv[2])
out = h3.sheet_reference(img, 1344, 768)
print("in", img.size, "is_sheet", h3.is_sheet(img), "same_framing", h3.same_framing(img, 1344, 768), "changed", out is not img, "out", out.size)
out.convert("RGB").save(sys.argv[3])
print("rgb sha256", hashlib.sha256(np.asarray(out.convert("RGB")).tobytes()).hexdigest()[:16])
