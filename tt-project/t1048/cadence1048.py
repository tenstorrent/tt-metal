#!/usr/bin/env python3
"""t1048: does a clip's frame-to-frame change have a cadence (a period in frames)? For each clip: the pixel-size
detail (gray minus its 3x3 mean) of every frame, its change to the next frame (RMS, gray levels) on the whole frame
and in a 128x128 window, folded by period 2, 3, 4, 6 and 8: the mean change at each phase and weakest / strongest.
A clip whose frames are all made the same way reads near 1.00 at every period.
  cadence1048.py OUT.jsonl label=clip[:x:y] ...   (run with python -I; clips are data, read through ffmpeg)"""
import json, subprocess, sys
import numpy as np


def frames(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", path],
                       capture_output=True, text=True)
    w, h = (int(x) for x in p.stdout.strip().split(",")[:2])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", path, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w)


def detail(g):
    g = g.astype(np.float32)
    p = np.pad(g, 1, mode="edge")
    box = sum(p[i:i + g.shape[0], j:j + g.shape[1]] for i in range(3) for j in range(3)) / 9.0
    return g - box


def fold(d, period):
    ph = [float(np.mean(d[k::period])) for k in range(period)]
    return {"phase": [round(x, 3) for x in ph], "weak_over_strong": round(min(ph) / max(ph), 3)}


def main():
    out, rows = sys.argv[1], []
    for spec in sys.argv[2:]:
        label, rest = spec.split("=", 1)
        parts = rest.rsplit(":", 2)
        path, win = (parts[0], (int(parts[1]), int(parts[2]))) if len(parts) == 3 and parts[1].isdigit() else (rest, None)
        f = frames(path)
        prev, dw, df, raw = None, [], [], []
        for i in range(len(f)):
            cur = detail(f[i])
            if prev is not None:
                e = (cur - prev) ** 2
                dw.append(float(np.sqrt(e.mean())))
                if win:
                    x, y = win
                    df.append(float(np.sqrt(e[y:y + 128, x:x + 128].mean())))
                raw.append(float(np.abs(f[i].astype(np.float32) - f[i - 1].astype(np.float32)).mean()))
            prev = cur
        row = {"label": label, "clip": path, "frames": int(len(f)), "window": win,
               "whole": {str(p): fold(np.array(dw), p) for p in (2, 3, 4, 6, 8)},
               "fur": {str(p): fold(np.array(df), p) for p in (2, 3, 4, 6, 8)} if win else None,
               "plain_change_whole": {str(p): fold(np.array(raw), p) for p in (2, 3, 4, 6, 8)},
               "first12_whole": [round(x, 2) for x in dw[:12]], "at100_whole": [round(x, 2) for x in dw[100:112]]}
        rows.append(row)
        print(label, "whole p3", row["whole"]["3"], "p2", row["whole"]["2"]["weak_over_strong"], "p4", row["whole"]["4"]["weak_over_strong"],
              "p8", row["whole"]["8"]["weak_over_strong"], "| fur p3", row["fur"]["3"] if win else None, "| at100", row["at100_whole"], flush=True)
        with open(out, "a") as fh:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
