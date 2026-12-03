"""dstat1216.py <out folder> [--export-missing] [--json FILE]: D of each kept chain clip of task #1216 (CPU only).

D is the chat agent's measure (chat-run/chainstat.py), copied so the rows sit in one table: the variance of the
4-neighbour Laplacian of a frame decoded by ffmpeg to grey at 672x384, as a share of the same on the first start
picture (ex4 first.jpg, PIL grey, Lanczos to 672x384). Read on the served export (<name>.served.mp4: serving's frame-0
pin, x264 veryfast crf 17, written by the driver's client_last_frame; --export-missing writes it for a clip that has
none yet, the last clip of a job) and, beside it, on the lossless frames (<name>.yuv through the same ffmpeg scale).
Frames: the last (242; RULE.txt's D_k), 240 (the frame the chat agent's chain started the next clip from) and 120.
Prints the table, the D rows and the verdict by RULE.txt; --json writes the rows.
"""
import hashlib  # noqa: F401 (used by the driver's block)
import json
import math  # noqa: F401
import os  # noqa: F401
import re
import subprocess
import sys
import time  # noqa: F401
from pathlib import Path

import numpy as np
from PIL import Image

PIC = "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg"
W, H, WIDTH, HEIGHT = 672, 384, 1344, 768
LX = [1.40, 2.02, 2.61, 3.31, 3.84, 4.52, 4.67, 5.24]  # LightX2V as served, same chain, the chat agent's read


def grey(args):
    raw = subprocess.run(["ffmpeg", "-v", "error", *args, "-vf", f"scale={W}:{H}", "-pix_fmt", "gray", "-f", "rawvideo", "-"],
                         capture_output=True, stdin=subprocess.DEVNULL, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32)


def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def verdict(d):
    """RULE.txt over the first four clips of d (d holds clips 1..n in order)."""
    if len(d) < 4:
        return None
    if d[1] > d[0] and d[2] > d[1] and d[3] > d[2] and d[3] >= 1.5 * d[0]:
        return "runs away the same way"
    if d[3] <= 0.67 * d[0]:
        return "softens instead"
    return "holds level"


def slope(d):
    return float(np.polyfit(np.arange(1, len(d) + 1), np.array(d), 1)[0]) if len(d) > 1 else 0.0


def main():
    a = sys.argv[1:]
    root = Path(a[0])
    out = a[a.index("--json") + 1] if "--json" in a else None
    lp = lap(np.asarray(Image.open(PIC).convert("L").resize((W, H), Image.LANCZOS), np.float32))
    rows = []
    for j in sorted(root.glob("*-k[1-8].json"), key=lambda p: int(p.stem[-1])):
        name, k = j.stem, int(j.stem[-1])
        if rows and k != rows[-1]["clip"] + 1:
            break
        rec = json.loads(j.read_text())
        mp4 = root / f"{name}.served.mp4"
        if not mp4.exists() and "--export-missing" in a:
            src = (Path(__file__).parent / "drive_t1216.py").read_text()
            env = dict(globals(), ROOT=root)
            exec(src[src.index("M601 = np.array"):src.index("def start_picture")], env)
            env["client_last_frame"](name, root)
        r = {"clip": k, "name": name, "seed": rec.get("seed"), "start": rec.get("origin", rec.get("start", {}))}
        y = grey(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{WIDTH}x{HEIGHT}", "-r", "24", "-i", str(root / f"{name}.yuv")])
        r["frames"] = len(y)
        r["lossless"] = {str(i): round(lap(y[i]) / lp, 3) for i in (len(y) - 1, 240, 120, 0)}
        if mp4.exists():
            s = grey(["-i", str(mp4)])
            assert len(s) == len(y), (name, len(s), len(y))
            r["served"] = {str(i): round(lap(s[i]) / lp, 3) for i in (len(s) - 1, 240, 120, 0)}
        rows.append(r)
    if not rows:
        print("no clip kept yet")
        return
    last = str(rows[0]["frames"] - 1)
    print(f"clip seed  served: last f240 f120 f0 | lossless: last f240 f120 f0   ({root})")
    for r in rows:
        s = r.get("served")
        print(f"{r['clip']:>4} {r['seed']!s:>4}  " + (" ".join(f"{s[i]:.2f}" for i in (last, "240", "120", "0")) if s else "(no served export yet)")
              + " | " + " ".join(f"{r['lossless'][i]:.2f}" for i in (last, "240", "120", "0")))
    served = [r["served"][last] for r in rows if "served" in r]
    loss = [r["lossless"][last] for r in rows]
    res = {"rows": rows, "D_served_last": served, "D_lossless_last": loss, "lightx2v_chat": LX}
    print("D served (last frame, clips 1..%d): %s" % (len(served), " ".join(f"{x:.2f}" for x in served)))
    print("D lossless (last frame, clips 1..%d): %s" % (len(loss), " ".join(f"{x:.2f}" for x in loss)))
    print("D served at frame 120: %s" % " ".join(f"{r['served']['120']:.2f}" for r in rows if "served" in r))
    print("LightX2V as served, same chain (the chat agent's read): %s" % " ".join(f"{x:.2f}" for x in LX))
    for label, d in (("served", served), ("lossless", loss)):
        v = verdict(d)
        if v:
            res[f"verdict_1_4_{label}"] = v
            res[f"slope_{label}"] = round(slope(d), 3)
            print(f"RULE over clips 1..4 on the {label} frames: '{v}' (D_4/D_1 = {d[3] / d[0]:.2f}; slope over the {len(d)} clips {slope(d):+.3f} per clip)")
        else:
            print(f"RULE on the {label} frames: needs clips 1..4, {len(d)} read so far")
    if len(served) == 8:
        up = all(served[i + 1] > served[i] for i in range(7))
        res["D8_over_D1_served"] = round(served[7] / served[0], 3)
        print(f"over clips 1..8 (served): D_8/D_1 = {served[7] / served[0]:.2f}, rises at {sum(served[i + 1] > served[i] for i in range(7))} of 7 steps"
              + (" (every step)" if up else "") + f"; LightX2V's D_8/D_1 = {LX[7] / LX[0]:.2f}")
    if out:
        Path(out + ".tmp").write_text(json.dumps(res, indent=1))
        os.replace(out + ".tmp", out)


if __name__ == "__main__":
    main()
