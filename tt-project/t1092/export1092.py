# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t1092 export: every kept clip's raw frames (frames/<clip>.yuv, written by drive_t1092.py before any encode) become
  <clip>.lossless.mp4   x264 veryfast qp 0, yuv420p, no sharpen, no audio (decoded back and compared with the raw
                        frames' sha256 before the raw frames are deleted)
  <clip>.mp4            the one export: x264 veryfast crf 17, yuv420p, no sharpen, from the lossless file
under render-sweep/clips. A rerun skips what is there. Run through harness/bin/fasth3-cpu (4 threads)."""

from __future__ import annotations

import hashlib
import subprocess
import sys
import time
from pathlib import Path

OUT = Path("/home/smarton/fasth3/data/t1092/out")
DEST = Path("/home/smarton/fasth3/private/fine-noise/file-or-forwards/clips")
FF = "/usr/bin/ffmpeg"
SIZE = "1344x768"
FRAME = 1344 * 768 * 3 // 2


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def sha_decode(path: Path) -> str:
    h = hashlib.sha256()
    p = subprocess.Popen([FF, "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-threads", "4", "-"],
                         stdout=subprocess.PIPE)
    while chunk := p.stdout.read(1 << 24):
        h.update(chunk)
    assert p.wait() == 0, path
    return h.hexdigest()


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    bad = 0
    for raw in sorted(OUT.glob("*/frames/*.yuv")):
        name = raw.stem
        lossless, one = DEST / f"{name}.lossless.mp4", DEST / f"{name}.mp4"
        frames, rest = divmod(raw.stat().st_size, FRAME)
        if rest or frames < 81:
            print(f"BAD {name}: raw frames file of {raw.stat().st_size} bytes", flush=True)
            bad += 1
            continue
        if not lossless.exists():
            tmp = DEST / f"{name}.lossless.tmp.mp4"
            subprocess.run([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", SIZE, "-r", "24", "-i", str(raw),
                            "-c:v", "libx264", "-preset", "veryfast", "-qp", "0", "-pix_fmt", "yuv420p", "-threads", "4", "-an",
                            str(tmp)], check=True)
            tmp.rename(lossless)
        if sha_decode(lossless) != sha_file(raw):
            print(f"BAD {name}: the lossless file does not decode to the raw frames; raw frames kept", flush=True)
            bad += 1
            continue
        if not one.exists():
            tmp = DEST / f"{name}.tmp.mp4"
            subprocess.run([FF, "-v", "error", "-y", "-i", str(lossless), "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
                            "-pix_fmt", "yuv420p", "-threads", "4", str(tmp)], check=True)
            tmp.rename(one)
        raw.unlink()
        print(f"exported {name}: {frames} frames, lossless {lossless.stat().st_size >> 20} M, crf 17 {one.stat().st_size >> 20} M, "
              f"raw frames deleted {time.strftime('%H:%M:%S')}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
