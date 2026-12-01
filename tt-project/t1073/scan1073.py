#!/usr/bin/env python3
"""Task 1073/1074: pitch, luma and band-1 F / A of each row's belly windows over frames 0-80 (CPU only).

  scan1073.py WINS.json OUT.jsonl
WINS.json: {"k123": [[x, y], ...]} by row id (rows.json); control rows take task 1068's windows (windows.json).
A row whose file is lossless is first encoded to the one export (first 81 frames, x264 veryfast crf 17, yuv420p,
no sharpen) in a mktemp scratch folder; all its marks come from that file, deleted after its windows are read.
Rows fit for N are also read by /home/smarton/chat-run/bandnoise.py itself (bnF, bnA), on a lossless 81-frame
cut of the measured file, as tt-project/t1068/bn1068.py does. One line per window is appended as it is measured.
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "t1068"))
from pitch1068 import SEG, WIN, fa, fa_maps, frames, pitches  # noqa: E402

BN = "/home/smarton/chat-run/bandnoise.py"
SM = "/home/smarton/fasth3/private/fine-noise/size-matched"


def ff(*a):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *a], check=True)


def main(wfile, out):
    wins = json.load(open(wfile))
    cw = json.load(open(f"{SM}/windows.json"))
    done = {(d["id"], d["x"], d["y"]) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
    with tempfile.TemporaryDirectory(prefix="t1074-") as tmp, open(out, "a") as fo:
        for r in json.load(open(f"{HERE}/rows.json")):
            ws = cw[r["control"]] if r["control"] else wins.get(r["id"])
            ws = [w for w in ws or [] if (r["id"], w[0], w[1]) not in done]  # a window is measured once
            if r["klass"] == "gate-chili" or not ws:
                continue
            src = r["meas"]
            if r["kind"] == "enc":
                src = f"{tmp}/{r['id']}-crf17.mp4"
                ff("-i", r["meas"], "-frames:v", str(SEG), "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
                   "-pix_fmt", "yuv420p", "-threads", "4", src)
            g = frames(src)[:SEG]
            ws = [tuple(w) for w in ws]
            x0, y0 = max(min(x for x, _ in ws) - 16, 0), max(min(y for _, y in ws) - 16, 0)
            x1, y1 = max(x for x, _ in ws) + WIN + 16, max(y for _, y in ws) + WIN + 16
            sa, s2, n = fa_maps(g[:, y0:y1, x0:x1])
            bn = {}
            if r["n_ok"]:
                cut = f"{tmp}/{r['id']}-cut.mp4"
                ff("-i", src, "-frames:v", str(SEG), "-an", "-c:v", "libx264", "-qp", "0", "-preset", "ultrafast",
                   "-threads", "4", "-vsync", "passthrough", cut)
                o = subprocess.run([sys.executable, "-I", BN] + [f"{cut}@{x}:{y}:{WIN}:{WIN}" for x, y in ws], cwd=tmp,
                                   check=True, capture_output=True, text=True).stdout.strip().splitlines()
                for w, line in zip(ws, o):
                    f, a = json.loads(line)["b1"].split("=")[0].split("/")
                    bn[w] = (float(f), float(a))
                os.remove(cut)
            for x, y in ws:
                tiles = g[:, y:y + WIN, x:x + WIN]
                row = pitches(tiles)
                f, a = fa(sa, s2, n, x - x0, y - y0)
                row.update({"id": r["id"], "tag": r["tag"], "x": x, "y": y, "frames": len(g), "F": round(f, 3),
                            "A": round(a, 3), "luma": round(float(tiles.mean()), 1)})
                if (x, y) in bn:
                    row["bnF"], row["bnA"] = bn[(x, y)]
                fo.write(json.dumps(row) + "\n")
            fo.flush()
            if r["kind"] == "enc":
                os.remove(src)
            print(r["id"], len(ws), "windows", flush=True)
            del g
    print("scan done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
