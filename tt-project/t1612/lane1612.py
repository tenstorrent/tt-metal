#!/usr/bin/env python3
"""Task 1612: lossless frames (.yuv, 1344x768 yuv420p) across the slow link from a lane host as lossless x264 (qp 0).

  lane1612.py pack <frames dir> <out dir> <stem>...     on the lane host: <out>/<stem>.mkv and .sha256 (of the .yuv)
  lane1612.py unpack <mkv dir> <frames dir> <stem>...   on blx04: <frames>/<stem>.yuv, only when its sha256 matches

Raw rsync of one 376 MB clip took 4 to 7 minutes (1.7 and 0.9 MB/s from yyz2-d30u08 and yyz2-c21u08). Both modes skip
what exists whole, write to a temp name first and print one line per stem; a sha256 that differs leaves no .yuv."""
import hashlib
import sys
from pathlib import Path

import av
import numpy as np

W, H = 1344, 768
FR = W * H * 3 // 2


def pack(src, out):
    tmp, h, n = out.with_suffix(".tmp.mkv"), hashlib.sha256(), 0
    with av.open(str(tmp), "w", format="matroska") as c, open(src, "rb") as f:
        s = c.add_stream("libx264", rate=24)
        s.width, s.height, s.pix_fmt = W, H, "yuv420p"
        s.options = {"qp": "0", "preset": "veryfast"}
        s.thread_count = 4
        while True:
            buf = f.read(FR)
            if len(buf) < FR:
                break
            h.update(buf)
            fr = av.VideoFrame.from_ndarray(np.frombuffer(buf, np.uint8).reshape(H * 3 // 2, W), format="yuv420p")
            fr.pts = n
            n += 1
            for p in s.encode(fr):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    out.with_suffix(".sha256").write_text("%s %d\n" % (h.hexdigest(), n))
    tmp.rename(out)
    return n, out.stat().st_size


def unpack(src, out):
    want, frames = src.with_suffix(".sha256").read_text().split()
    tmp, h, n = out.with_name("." + out.name + ".unpack"), hashlib.sha256(), 0
    with av.open(str(src)) as c, open(tmp, "wb") as f:
        c.streams.video[0].thread_type = "AUTO"
        for fr in c.decode(video=0):
            buf = fr.to_ndarray(format="yuv420p").tobytes()
            h.update(buf)
            f.write(buf)
            n += 1
    if h.hexdigest() != want or n != int(frames):
        tmp.unlink()
        return "SHA_DIFFERS frames %d of %s" % (n, frames)
    tmp.rename(out)
    return "ok frames %d" % n


def main():
    mode, a, b, stems = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:]
    b.mkdir(parents=True, exist_ok=True)
    bad = 0
    for stem in stems:
        if mode == "pack":
            src, out = a / (stem + ".yuv"), b / (stem + ".mkv")
            if not src.exists() or src.stat().st_size % FR:
                print("PACK", stem, "no whole .yuv", flush=True)
                bad += 1
            elif out.exists() and out.with_suffix(".sha256").exists():
                print("PACK", stem, "exists", out.stat().st_size, flush=True)
            else:
                print("PACK", stem, "frames %d bytes %d" % pack(src, out), flush=True)
        else:
            src, out = a / (stem + ".mkv"), b / (stem + ".yuv")
            if out.exists() and out.stat().st_size and out.stat().st_size % FR == 0:
                print("UNPACK", stem, "exists", flush=True)
            elif not (src.exists() and src.with_suffix(".sha256").exists()):
                print("UNPACK", stem, "no .mkv", flush=True)
                bad += 1
            else:
                res = unpack(src, out)
                bad += not res.startswith("ok")
                print("UNPACK", stem, res, flush=True)
    print("%s_DONE bad=%d" % (mode.upper(), bad), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
