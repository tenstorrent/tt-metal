#!/usr/bin/env python3
"""pairs1361.py (task 1361): playable same-noise pairs, PSNR/PCC rows and the sheet width. Run with python -I.

  stats <result folder> LABEL BASE.mp4 ARM.mp4
      PSNR and PCC of ARM against BASE (luma, measure1334.py's arithmetic) appended to <result>/pairs.jsonl; no videos
  video OUT.mp4 LEFT_TITLE LEFT.mp4 RIGHT_TITLE RIGHT.mp4
      left and right 640 px wide side by side, each with its title written in; under each the frame difference video
      (|frame n - frame n-1| on luma, 4 times, grey); the right clip's sound. x264 veryfast crf 17 mbtree=0.
  shrink IN.jpg MAXW
      IN.jpg scaled down in place to at most MAXW px wide
"""
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
M4 = Path(__file__).resolve().parent.parent / "t1334" / "measure1334.py"


def load_m4():
    spec = importlib.util.spec_from_file_location("measure1334", M4)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def stats(out, label, base, arm):
    import numpy as np

    dst = Path(out) / "pairs.jsonl"
    done = set()
    if dst.exists():
        done = {json.loads(line)["label"] for line in dst.read_text().splitlines() if line.strip()}
    if label in done:
        return
    m = load_m4()
    a, b = m.read_y(base), m.read_y(arm)
    n = min(len(a), len(b))
    se = 0.0
    for t in range(n):
        se += float(np.mean((a[t].astype(np.float32) - b[t].astype(np.float32)) ** 2))
    mse = se / n
    idx = list(range(0, n, 8))
    pcc = float(np.corrcoef(a[idx].reshape(-1).astype(np.float32), b[idx].reshape(-1).astype(np.float32))[0, 1])
    row = {"label": label, "base": str(base), "arm": str(arm), "frames": n,
           "psnr": m.r3(10 * np.log10(255.0 ** 2 / max(mse, 1e-9))), "pcc": round(pcc, 5)}
    with dst.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print("pair", row, flush=True)


def clean(s):
    return re.sub(r"[^A-Za-z0-9 +._=/()-]", "", s)


def video(out, lt, left, rt, right):
    tile = "scale=640:366,format=yuv420p"
    box = "fontfile=%s:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=4:x=8:y=8" % FONT
    diff = "format=gray,tblend=all_mode=difference,lutyuv=y='clip(val*4,0,255)',format=yuv420p"

    def txt(s):
        return "drawtext=%s:text='%s'" % (box, clean(s))

    fc = (
        f"[0:v]{tile},split[l0][l1];[1:v]{tile},split[r0][r1];"
        f"[l0]{txt(lt)}[lt];[r0]{txt(rt)}[rt];"
        f"[l1]{diff},{txt('frame difference x4 of ' + lt)}[ld];[r1]{diff},{txt('frame difference x4 of ' + rt)}[rd];"
        "[lt][rt]hstack=inputs=2[top];[ld][rd]hstack=inputs=2[bot];[top][bot]vstack=inputs=2[v]"
    )
    tmp = str(out) + ".tmp.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-threads", "4", "-i", left, "-i", right, "-filter_complex", fc, "-map", "[v]",
           "-map", "1:a?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
           "-x264-params", "mbtree=0", "-c:a", "copy", "-movflags", "+faststart", tmp]
    subprocess.run(cmd, check=True)
    Path(tmp).replace(out)
    print("pair video", out, Path(out).stat().st_size, flush=True)


def shrink(path, maxw):
    from PIL import Image

    im = Image.open(path)
    if im.width > maxw:
        im = im.resize((maxw, round(im.height * maxw / im.width)), Image.LANCZOS)
        im.save(path, quality=82)
    print("sheet", path, im.size, flush=True)


def main(a):
    if a and a[0] == "stats" and len(a) == 5:
        stats(*a[1:])
    elif a and a[0] == "video" and len(a) == 6:
        video(*a[1:])
    elif a and a[0] == "shrink" and len(a) == 3:
        shrink(a[1], int(a[2]))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
