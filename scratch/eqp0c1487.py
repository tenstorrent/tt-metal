"""One-off: the in-tree ChromaRampTrim with a start picture against p0c1494.py's apply, byte for byte, and its picture
gain against p0c1494's (ffmpeg lanczos yuv420p of the PNG), on a stored clip. Args: picture.png clip.yuv..."""
import ast, sys, numpy as np
from PIL import Image

sys.path.insert(0, "tt-project/t1487")
import ramp1487 as ref
from confirm1487 import picture_frame
from models.tt_dit.pipelines.minimax_h3 import chroma_ramp
from models.tt_dit.pipelines.minimax_h3.policy import CHROMA_PICTURE_REF_GAINS, CHROMA_RAMP_TRIM_GAINS

H, W = 768, 1344
src = open("scratch/p0c1494.py").read()
fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "apply")
ns = {"np": np, "H": H, "W": W, "bayer": ref.bayer}
exec(ast.get_source_segment(src, fn), ns)
pic = Image.open(sys.argv[1]).convert("RGB")
print("picture", pic.size)
if pic.size != (W, H):
    pic = pic.resize((W, H), Image.LANCZOS)
rgb = np.asarray(pic)
ffpic = picture_frame(sys.argv[1], H, W)
for path in sys.argv[2:]:
    raw = np.fromfile(path, np.uint8).reshape(-1, H * 3 // 2, W)
    _, _, m = ref.curve(raw, H, W)
    g8 = float(1 / m[-1])
    g0_ref = ref.mag(ffpic, H, W) / ref.mag(raw[0], H, W)
    g0 = chroma_ramp._picture_magnitude(rgb) / chroma_ramp._magnitude(raw[0], H)
    lo, hi = CHROMA_RAMP_TRIM_GAINS
    gk = np.ones(len(raw))
    if lo <= g8 < hi:
        gk[1:] = [1 / m[min(k, 8) - 1] for k in range(1, len(raw))]
    lo, hi = CHROMA_PICTURE_REF_GAINS
    gt = gk * (g0 if lo <= g0 < hi else 1.0)
    want = ns["apply"](raw, gt)
    got, logs = raw.copy(), []
    trim = chroma_ramp.ChromaRampTrim(H, None, logs.append, rgb)
    for a, b in ((0, 17), (17, 81), (81, len(got))):
        trim(got[a:b])
    diff = np.abs(got.astype(int) - want.astype(int))
    print(
        path.split("/")[-1],
        "frames",
        len(raw),
        "g8 %.4f g0 in-tree %.4f g0 p0c1494 %.4f" % (g8, g0, g0_ref),
        "equal",
        np.array_equal(got, want),
        "max diff",
        int(diff.max()),
        "differing bytes",
        int((diff > 0).sum()),
        "luma equal",
        np.array_equal(got[:, :H], raw[:, :H]),
        "logs",
        logs,
    )
    mags = [chroma_ramp._magnitude(got[k], H) / chroma_ramp._picture_magnitude(rgb) for k in (0, 1, 2, 4, 8, 24, 120)]
    print("  on/picture at 0,1,2,4,8,24,120:", " ".join("%.4f" % x for x in mags))
