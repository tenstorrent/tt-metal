#!/usr/bin/env python3
"""t1082: turn the raw frames of a job folder into lossless copies and free the raw.

  fasth3-cpu python3 -I export1082.py <job out folder> <exports folder>

For every record of results.jsonl whose <name>.yuv is there: x264 qp 0 (yuv420p, no sound) into
<exports>/<name>.mp4, decoded back and compared with the record's crc32 of the frames the VAE gave. Only a copy
that matches frees its raw. One line a clip in <exports>/index.jsonl; a rerun skips what it holds. The measures
read these copies, never the /v1 export beside the raw (that one is for the look and the sound).
"""
import json
import subprocess
import sys
import zlib
from pathlib import Path

FF = "/usr/bin/ffmpeg"


def crc_of(mp4, frame_bytes):
    p = subprocess.Popen([FF, "-v", "error", "-i", str(mp4), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-threads", "4", "-"],
                         stdout=subprocess.PIPE)  # fmt: skip
    crc, n = 0, 0
    while True:
        b = p.stdout.read(frame_bytes)
        if not b:
            break
        crc, n = zlib.crc32(b, crc), n + len(b)
    return f"{crc:08x}", n, p.wait()


def main(out, exports):
    out, exports = Path(out), Path(exports)
    exports.mkdir(parents=True, exist_ok=True)
    index = exports / "index.jsonl"
    have = {}
    if index.exists():
        for line in index.read_text().splitlines():
            r = json.loads(line)
            if r.get("ok"):
                have[r["name"]] = r
    recs = {}
    for line in (out / "results.jsonl").read_text().splitlines() if (out / "results.jsonl").exists() else []:
        r = json.loads(line)
        if "crc32" in r and "error" not in r:
            recs[r["name"]] = r  # the last record of a name is the kept one
    bad = 0
    for name, r in recs.items():
        raw, dst = out / f"{name}.yuv", exports / f"{name}.mp4"
        if name in have and dst.exists() and have[name]["crc32"] == r["crc32"]:
            raw.unlink(missing_ok=True)
            continue
        if not raw.exists():
            if not dst.exists():
                print(f"export1082: {name}: no raw frames and no copy", flush=True)
                bad += 1
            continue
        t, h32, w = r["raw"]["shape"]
        h = h32 * 2 // 3
        tmp = exports / f"{name}.tmp.mp4"
        enc = subprocess.run([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r",
                              str(int(r.get("fps", 24))), "-i", str(raw), "-c:v", "libx264", "-preset", "veryfast",
                              "-qp", "0", "-pix_fmt", "yuv420p", "-threads", "4", "-an", str(tmp)])  # fmt: skip
        crc, n, rc = crc_of(tmp, w * h32) if enc.returncode == 0 else ("", 0, 1)
        ok = enc.returncode == 0 and rc == 0 and crc == r["crc32"] and n == t * h32 * w
        row = {"name": name, "ok": ok, "crc32": r["crc32"], "copy_crc32": crc, "frames": t, "size": [w, h],
               "from": str(out), "bytes": tmp.stat().st_size if tmp.exists() else 0}  # fmt: skip
        if ok:
            tmp.replace(dst)
            raw.unlink()
        else:
            tmp.unlink(missing_ok=True)
            bad += 1
        with index.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"export1082: {name}: {'ok' if ok else 'MISMATCH, raw kept'} {row['bytes'] >> 20} MB", flush=True)
    left = sorted(p.name for p in out.glob("*.yuv"))
    print(f"export1082: {len(recs)} clips, {bad} bad, raw left: {len(left)}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
