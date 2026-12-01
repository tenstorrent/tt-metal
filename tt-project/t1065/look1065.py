"""t1065 look stills (RULE.txt item 8), per pair, into <DEST>/look/:
  <arm clip>-full.png   control beside arm, whole frame at full size, at frames n/3 and 2n/3
  <arm clip>-diff.png   the 480x480 place where the arm differs most from the control (luma, every 6th frame), at
                        full size, control beside arm, at the two frames (24 apart or more) where it differs most
  regions.json          the frames and places chosen, with the mean luma difference there
  <arm clip>-v1.png     from the /v1 export (what the rule's look is made on): the whole frame at n/2, control beside
                        arm, and under it the rule's window at 3x on frames 100-105, control row over arm row
  jumps.json            per clip the largest frame-to-frame jump (lossless luma): the step into a frame over the
                        median of the 8 steps around it, and that frame; a jump at a chunk join shows as a spike
Run: harness/bin/fasth3-cpu $PY -I t1065/look1065.py   (skips what exists)
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from PIL import Image

import measure1065 as m

C = 480


def most_different(a, b, nf):
    """[(mean diff, frame, x, y)] of the CxC block with the largest mean luma difference, best frame first."""
    out = []
    for f in range(3, nf, 6):
        d = np.abs(a[f, : m.W * m.H].reshape(m.H, m.W).astype(np.int16) - b[f, : m.W * m.H].reshape(m.H, m.W).astype(np.int16))
        s = np.pad(d.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        blk = (s[C:, C:] - s[:-C, C:] - s[C:, :-C] + s[:-C, :-C])[::16, ::16] / (C * C)
        y, x = np.unravel_index(blk.argmax(), blk.shape)
        out.append((float(blk.max()), f, int(x) * 16, int(y) * 16))
    out.sort(reverse=True)
    picks = [out[0]]
    picks += [o for o in out[1:] if abs(o[1] - out[0][1]) >= 24][:1]
    return picks


def jump(a, nf):
    """(largest step into a frame over the median of the 8 steps around it, that frame, the median step of the clip)."""
    y = m.W * m.H
    d = np.array([np.abs(a[f, :y].astype(np.int16) - a[f - 1, :y].astype(np.int16)).mean() for f in range(1, nf)])
    r = [(d[i] / max(np.median(np.r_[d[max(0, i - 4) : i], d[i + 1 : i + 5]]), 1e-6), i + 1) for i in range(len(d))]
    top = max(r)
    return {"spike": round(float(top[0]), 2), "frame": top[1], "median_step": round(float(np.median(d)), 3)}


def v1_sheet(cs, win, label, arm, clip, ctl, n, out):
    nf = cs[n]["frames"]
    w = win[f"{m.LABELS[label]}-{clip}"]
    im = Image.new("RGB", (m.W * 2, m.H + 288 * 2))
    for j, k in enumerate((ctl, n)):
        who = "control ddds" if j == 0 else m.MODE[arm]
        im.paste(Image.fromarray(m.grab(cs[k]["page"], [nf // 2])[0]), (m.W * j, 0))
        m.label_im(im, f"{who} /v1 export frame {nf // 2}", (m.W * j + 4, 2))
        for col, f in enumerate(m.grab(cs[k]["page"], list(range(100, 106)))):
            crop = Image.fromarray(f[w[1] : w[1] + m.WIN, w[0] : w[0] + m.WIN]).resize((288, 288), Image.NEAREST)
            im.paste(crop, (288 * col, m.H + 288 * j))
        m.label_im(im, f"{who} /v1 export window {w[0]},{w[1]} frames 100-105 at 3x", (4, m.H + 288 * j + 2))
    im.save(out)


def main():
    cs, win = m.clips(), m.windows()
    dest = m.DEST / "look"
    dest.mkdir(exist_ok=True)
    regions, jumps = {}, {}
    for cell, label, arm, clip, ctl, n in m.pairs_of(cs):
        nf = cs[n]["frames"]
        picks = most_different(m.yuv(cs[ctl]), m.yuv(cs[n]), nf)
        regions[n] = [{"mean_luma_diff": round(p[0], 2), "frame": p[1], "x": p[2], "y": p[3]} for p in picks]
        out = dest / f"{n}-diff.png"
        if not out.exists():
            im = Image.new("RGB", (C * 2 * len(picks), C))
            for i, (_, f, x, y) in enumerate(picks):
                for j, k in enumerate((ctl, n)):
                    fr = m.grab(cs[k]["lossless"], [f])[0]
                    im.paste(Image.fromarray(fr[y : y + C, x : x + C]), (C * (2 * i + j), 0))
                    m.label_im(im, f"{'control ddds' if j == 0 else m.MODE[arm]} frame {f} at {x},{y}", (C * (2 * i + j) + 4, 2))
            im.save(out)
        out = dest / f"{n}-full.png"
        if not out.exists():
            idx = [nf // 3, 2 * nf // 3]
            im = Image.new("RGB", (m.W * 2, m.H * 2))
            for j, k in enumerate((ctl, n)):
                for i, fr in enumerate(m.grab(cs[k]["lossless"], idx)):
                    im.paste(Image.fromarray(fr), (m.W * j, m.H * i))
                    m.label_im(im, f"{'control ddds' if j == 0 else m.MODE[arm]} frame {idx[i]}", (m.W * j + 4, m.H * i + 2))
            im.save(out)
        out = dest / f"{n}-v1.png"
        if not out.exists():
            v1_sheet(cs, win, label, arm, clip, ctl, n, out)
        for k in (ctl, n):
            if k not in jumps:
                jumps[k] = jump(m.yuv(cs[k]), cs[k]["frames"])
        print("look", n, regions[n], jumps[n], flush=True)
    (dest / "regions.json").write_text(json.dumps(regions, indent=1) + "\n")
    (dest / "jumps.json").write_text(json.dumps(jumps, indent=1) + "\n")


if __name__ == "__main__":
    main()
