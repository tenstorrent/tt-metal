"""Task 1549: task 1546's rows (post1546.measures, on the x264 clip of the yuv, frames 24-106) of job B's partial arms on
the ref latent, beside served and all-HiFi4: HiFi4 on the SDPA only, on to_qkv + to_out only, on ff1 + ff2 only."""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1546")
import post1546 as p1  # noqa: E402

P = Path("/home/smarton/fasth3/private/mystic-ref/decode-1549")
B = Path("/home/smarton/fasth3/data/t1549/out/B")
WALL = (480, 256, 192)
clips = {"served": P / "clips" / "t49-ref-off.mp4", "hifi4": P / "clips" / "t49-ref-default.mp4"}
for arm in ("sdpa", "attn", "ff"):
    clips[arm] = P / "clips" / f"t49-ref-{arm}.mp4"
    p1.enc(clips[arm], "yuv420p", B / f"ref-{arm}.yuv")
rows = {}
for arm, c in clips.items():
    y = p1.gray(c)
    m = p1.measures(y, 24, 107)
    x0, y0, s = WALL
    w = y[24:107, y0 : y0 + s, x0 : x0 + s]
    d = w[1:] - w[:-1]
    m["wall"] = float(abs(d - d.mean((1, 2), keepdims=True)).mean())
    rows[arm] = m
for arm, m in rows.items():
    r = {k: round(v, 4) for k, v in m.items()}
    r.update({k + "_ratio": round(m[k] / rows["served"][k], 4) for k in ("text", "leaves", "wall", "sharp")})
    r["luma_minus_served"] = round(m["luma"] - rows["served"]["luma"], 3)
    print(arm, json.dumps(r))
(P / "rows" / "partial-clip-ref.json").write_text(json.dumps(rows, indent=1))
