"""One-off: the in-tree picture chroma magnitude (2x2 means, as the decode) over the rule's (ffmpeg yuv420p)."""
import sys, numpy as np
from PIL import Image

sys.path.insert(0, "tt-project/t1487")
import ramp1487 as ref
from confirm1487 import picture_frame
from models.tt_dit.pipelines.minimax_h3 import chroma_ramp

H, W = 768, 1344
for p in sys.argv[1:]:
    pic = Image.open(p).convert("RGB")
    size = pic.size
    if size != (W, H):
        pic = pic.resize((W, H), Image.LANCZOS)
    a, b = chroma_ramp._picture_magnitude(np.asarray(pic)), ref.mag(picture_frame(p, H, W), H, W)
    print(p.split("/")[-1], size, "in-tree %.3f ffmpeg %.3f ratio %.4f" % (a, b, a / b))
