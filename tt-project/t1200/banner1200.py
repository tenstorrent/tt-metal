#!/usr/bin/env python3
"""banner1200.py OUT.json CLIP...: is the banner behind the animals still the same picture? (task #1200)

Two fixed 256 px windows on the green banner at the top left of the hedgehog scene at 1344x768 (the camera does not
move): banner-l (240,40: 'Green' / 'Home &') and banner-r (470,40: 'nfield' / 'Ganden'). For each frame f from 60 on,
the luma of the window is compared with the same window of the clip's own frame 60:
  pcc   Pearson correlation of the two windows' luma (1.0 = the same picture, near 0 = another picture)
  mad   mean |luma f - luma 60| in grey levels
Printed: pcc and mad at frames 60, 80, 100, 110, 121, 130, 140, 160, 200, 242; 'mid': the first frame from which pcc
stays under 0.5 for the rest of the clip (none: it never does); 'from'/'to': the last frame with pcc at least 0.9
before mid and the first frame with pcc under 0.3 after it (the range of the change); min pcc over frames 60..end.
Reads clips only; python -I; run through fasth3-cpu. A number here is read beside the crops, never alone."""
import json, subprocess, sys
import numpy as np

FFMPEG, FFPROBE = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"
S = 256
WINDOWS = {"banner-l": (240, 40), "banner-r": (470, 40)}
SHOW = (60, 80, 100, 110, 121, 130, 140, 160, 200, 242)


def frames(clip):
    out = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", clip],
                         capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    assert (w, h) == (1344, 768), (clip, w, h)
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", clip, "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w)


def pcc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


def one(clip):
    y = frames(clip)
    row = {"clip": clip, "frames": int(len(y)), "windows": {}}
    for name, (x0, y0) in WINDOWS.items():
        win = y[:, y0:y0 + S, x0:x0 + S].astype(np.float32)
        ref = win[60]
        p = np.array([pcc(win[f], ref) for f in range(60, len(win))])
        m = np.array([float(np.abs(win[f] - ref).mean()) for f in range(60, len(win))])
        under = p < 0.5
        mid = None
        for i in range(len(p)):
            if under[i:].all():
                mid = 60 + i
                break
        lo = hi = None
        if mid is not None:
            before = [60 + i for i in range(mid - 60) if p[i] >= 0.9]
            after = [60 + i for i in range(mid - 60, len(p)) if p[i] < 0.3]
            lo, hi = (before[-1] if before else None), (after[0] if after else None)
        row["windows"][name] = {"at": {str(f): {"pcc": round(float(p[f - 60]), 3), "mad": round(float(m[f - 60]), 2)} for f in SHOW if f < len(win)},
                                "mid": mid, "from": lo, "to": hi, "min_pcc": round(float(p.min()), 3), "min_pcc_frame": int(60 + p.argmin()),
                                "pcc_last": round(float(p[-1]), 3)}
    return row


def main():
    out, clips = sys.argv[1], sys.argv[2:]
    rows = [one(c) for c in clips]
    for r in rows:
        print(f"{r['clip'].split('/')[-1]} ({r['frames']} frames)")
        for name, w in r["windows"].items():
            print(f"  {name} {WINDOWS[name]} {S} px: pcc against its frame 60 " + " ".join(f"{f}:{v['pcc']:.2f}" for f, v in w["at"].items()))
            print(f"  {name}: mad " + " ".join(f"{f}:{v['mad']:.1f}" for f, v in w["at"].items()))
            print(f"  {name}: mid {w['mid']} from {w['from']} to {w['to']} | min pcc {w['min_pcc']} at frame {w['min_pcc_frame']} | last frame {w['pcc_last']}")
    with open(out, "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
