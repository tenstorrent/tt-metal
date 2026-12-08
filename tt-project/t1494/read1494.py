"""t1494: colour of chosen frames against the start picture (chroma magnitude, RULE.txt 01:27 PST addendum).

usage: read1494.py LIST OUT.json   (LIST lines: label|kind|clip.mp4|picture.png)
Read only: decodes clips with ffmpeg, writes OUT.json and prints one row per clip.
"""
import json
import subprocess
import sys

import numpy as np

M = 8
FR = (0, 1, 2, 4, 8, 24, 48, 120)


def probe(mp4):
    o = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,nb_frames,pix_fmt,color_range,color_space", "-of", "json", mp4],
        capture_output=True, check=True).stdout
    return json.loads(o)["streams"][0]


def frames(mp4, w, h, n=121):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-threads", "4", "-i", mp4, "-vsync", "0", "-frames:v", str(n),
         "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h * 3 // 2, w)


def picture_frame(pic, h, w):
    vf = f"scale={w}:{h}:flags=lanczos,format=yuv420p"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", pic, "-vf", vf, "-frames:v", "1", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(h * 3 // 2, w)


def planes(f, h, w):
    q = h // 4
    return tuple(f[a:a + q].reshape(h // 2, w // 2).astype(np.float32)[M:-M, M:-M] for a in (h, h + q))


def mag(f, h, w):
    u, v = planes(f, h, w)
    return float(np.hypot(u - 128, v - 128).mean())


def uv(f, h, w):
    u, v = planes(f, h, w)
    return float(np.abs(u - 128).mean()), float(np.abs(v - 128).mean()), float(u.mean()), float(v.mean())


def luma(f, h, w):
    return float(f[:h].astype(np.float32)[16:-16, 16:-16].mean())


def row(label, kind, mp4, pic):
    s = probe(mp4)
    w, h = s["width"], s["height"]
    v = frames(mp4, w, h)
    p = picture_frame(pic, h, w)
    pm, pu = mag(p, h, w), uv(p, h, w)
    out = {"label": label, "kind": kind, "clip": mp4, "picture": pic, "size": [w, h], "frames_read": len(v),
           "pix_fmt": s.get("pix_fmt"), "range": s.get("color_range"), "space": s.get("color_space"),
           "picture_mag": pm, "colour": {}, "U": {}, "V": {}, "luma_minus_picture": {}}
    for k in FR:
        if k < len(v):
            a = uv(v[k], h, w)
            out["colour"][k] = mag(v[k], h, w) / pm
            out["U"][k], out["V"][k] = a[0] / pu[0], a[1] / pu[1]
            out["luma_minus_picture"][k] = luma(v[k], h, w) - luma(p, h, w)
    out["mean_uv_f0_minus_picture"] = [uv(v[0], h, w)[2] - pu[2], uv(v[0], h, w)[3] - pu[3]]
    return out


def main(lst, dst):
    rows = []
    for ln in open(lst):
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        label, kind, mp4, pic = ln.split("|")
        r = row(label, kind, mp4, pic)
        rows.append(r)
        c = r["colour"]
        print(f"{label:34s} {kind:6s} " + " ".join(f"{c[k]:.3f}" for k in FR if k in c)
              + f" | U {r['U'][0]:.3f} V {r['V'][0]:.3f} | luma0 {r['luma_minus_picture'][0]:+.2f}"
              + f" | {r['size'][0]}x{r['size'][1]} {r['range']} {r['space']}", flush=True)
    json.dump(rows, open(dst, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
