#!/usr/bin/env python3
"""Task 1495: the rows and the look of one finished clip of the authors' ComfyUI code (arm W or N), by the code of
task 1490's rows (look1490.read: D on the raw export and on the lossless frames; measure1431: sign-text and leaves
flicker on frames 24..last, fur detail and luma against the start picture), so the numbers sit beside C-s43 and
served-s43 of /home/smarton/fasth3/private/head-dip/t1490/job/rows1490.txt.

  rows1495.py <frames folder: 243 PNG, 1344x768> <out folder> <tag, e.g. W-s43> [<other.mp4> to play beside]

Writes <out>/<tag>.yuv (the lossless frames as yuv420p, BT.601 TV range), <out>/clips/<tag>.mp4 (the raw export: x264
veryfast crf 17, measure1324.ENC, no sound), <out>/clips/<tag>-over-diff.mp4 (|frame - the one before| x8 below the
clip), <out>/clips/<tag>-beside.mp4 (tag left, other right), <out>/look-<tag>.jpg and <out>/rows-<tag>.json.
Run on blx04: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1495/rows1495.py ...
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[2]).resolve()
os.environ["T1431_X"] = str(OUT)  # measure1431 writes its videos to <X>/clips
for d in ("t1324", "t1431", "t1490"):
    sys.path.insert(0, str(ROOT / d))
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import look1490 as lk  # noqa: E402
import measure1324 as m  # noqa: E402
import measure1431 as m31  # noqa: E402

NF = 243
LOOK = (0, 8, 12, 24, 120, 242)


def sheet(src, tag, dy):
    x0, y0, w, h = m.HEAD
    sx, sy, sw, sh = m31.WIN["sign"]
    pad = 36
    cw, ch = w + 2 * pad, h + 2 * pad
    fr = {t: Image.open(src / f"{t:04d}.png").convert("RGB") for t in sorted(set(range(9)) | set(LOOK))}
    img = Image.new("RGB", (9 * cw, ch + 16 + 16 + 2 * sh + 16 + 384), "black")
    dr = ImageDraw.Draw(img)
    for t in range(9):
        img.paste(fr[t].crop((x0 - pad, y0 - pad, x0 + w + pad, y0 + h + pad)), (t * cw, 16))
        dr.line([(t * cw, 16 + pad + 60), (t * cw + cw - 1, 16 + pad + 60)], fill=(255, 255, 0))
        dr.text((t * cw + 3, 2), f"{tag} f{t} dy={dy[t - 1] if t else 0}", fill="white")
    y = ch + 32
    for i, t in enumerate((0, 12, 24, 120)):
        img.paste(fr[t].crop((sx, sy, sx + sw, sy + sh)).resize((2 * sw, 2 * sh), Image.LANCZOS), (i * (2 * sw + 4), y))
        dr.text((i * (2 * sw + 4) + 3, y - 14), f"sign window f{t} x2", fill="white")
    y += 2 * sh + 16
    for i, t in enumerate(LOOK[:4]):
        img.paste(fr[t].resize((672, 384), Image.LANCZOS), (i * 676, y))
        dr.text((i * 676 + 3, y - 14), f"whole f{t}", fill="white")
    img.save(OUT / f"look-{tag}.jpg", quality=90)
    late = Image.new("RGB", (2 * 676, 384), "black")
    for i, t in enumerate(LOOK[4:]):
        late.paste(fr[t].resize((672, 384), Image.LANCZOS), (i * 676, 0))
        ImageDraw.Draw(late).text((i * 676 + 3, 2), f"{tag} whole f{t}", fill="white")
    late.save(OUT / f"look-{tag}-late.jpg", quality=90)


def main():
    src, tag = Path(sys.argv[1]), sys.argv[3]
    other = sys.argv[4] if len(sys.argv) > 4 else None
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    n = len([p for p in src.iterdir() if p.suffix == ".png" and p.stem.isdigit()])
    assert n == NF and Image.open(src / "0000.png").size == (m.W, m.H), (n, Image.open(src / "0000.png").size)
    yuv, mp4 = OUT / f"{tag}.yuv", OUT / "clips" / f"{tag}.mp4"
    if not yuv.exists() or yuv.stat().st_size != NF * m.W * m.H * 3 // 2:
        m31.ff("-framerate", m.FPS, "-i", src / "%04d.png", "-vf",
               f"scale=out_color_matrix=bt601:out_range=tv:flags={m.ACC}", "-pix_fmt", "yuv420p", "-f", "rawvideo", yuv)
    assert yuv.stat().st_size == NF * m.W * m.H * 3 // 2, yuv.stat().st_size
    if not mp4.exists():
        tmp = OUT / "clips" / f".{tag}.mp4"
        m31.ff("-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{m.W}x{m.H}", "-r", m.FPS, "-i", yuv, "-an", *m.ENC, tmp)
        tmp.replace(mp4)
    rows = {"tag": tag, "frames": n, "clip": str(mp4), "export": lk.read(lk.decode(mp4, "yuv420p"))}
    with open(yuv, "rb") as f:
        rows["lossless"] = lk.read(f.read(lk.N * lk.W * lk.H * 3 // 2))
    g = m31.grey(mp4)
    rows["sign_flicker"] = round(m31.flicker(g, m31.WIN["sign"]), 4)
    rows["leaves_flicker"] = round(m31.flicker(g, m31.WIN["leaves"]), 4)
    sx, sy, sw, sh = m31.WIN["sign"]
    s0 = g[0, sy:sy + sh, sx:sx + sw].astype(np.float32).ravel()
    rows["sign_pcc_to_f0"] = {str(t): round(float(np.corrcoef(s0, g[t, sy:sy + sh, sx:sx + sw].astype(np.float32).ravel())[0, 1]), 4)
                              for t in (8, 12, 24, 120, 242)}  # fmt: skip
    rows["luma_whole"] = {str(t): round(float(g[t].mean()), 2) for t in (0, 8, 24, 120, 242)}
    del g
    rows["perframe_fur"] = m31.parse_perframe(m31.tool("perframe", mp4, m31.WIN["fur"]))
    rows["bands"] = m31.parse_bands(m31.tool("bands", mp4))
    rows["over_diff"] = str(m31.over_diff(mp4, tag))
    if other:
        dst = OUT / "clips" / f"{tag}-beside.mp4"
        m31.ff("-i", mp4, "-i", other, "-filter_complex", "[0:v][1:v]hstack=inputs=2[v]", "-map", "[v]", "-an", *m.ENC, dst)
        rows["beside"] = str(dst)
    sheet(src, tag, rows["lossless"]["dy_1_12"])
    m31.save(OUT / f"rows-{tag}.json", rows)
    e, ll, pf = rows["export"], rows["lossless"], rows["perframe_fur"]
    print(f"{tag}: D export {e['D']} px, lossless {ll['D']} px (edge {e['edge']}); dy 1-8 export {e['dy_1_12'][:8]} | lossless "
          f"{ll['dy_1_12'][:8]}\n  sign flicker {rows['sign_flicker']}, leaves flicker {rows['leaves_flicker']}, sign pcc to f0 "
          f"{rows['sign_pcc_to_f0']}\n  fur detail {pf.get('detail')}, fur luma {pf.get('luma')}, whole luma {rows['luma_whole']}\n"
          f"  on record (task 1490, rows1490.txt): C-s43 D 13 | 13, dy [4, 8, 11, 13, 12, 8, 2, -6], sign flicker 5.8672, "
          f"fur detail 1.40 2.03 3.17; served-s43 D 9, sign flicker 0.3475, fur detail 1.54 2.04 2.08")


if __name__ == "__main__":
    main()
