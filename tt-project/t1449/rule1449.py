#!/usr/bin/env python3
"""rule1449.py: the rows of /home/smarton/fasth3/private/erosmax-colour/RULE.txt (C1-C7) for clips of task #1449.

  post SRC NAME[.TAG] ...   per clip (SRC/NAME[.TAG].yuv with SRC/NAME.json): the raw export (x264 veryfast crf 17
                            mbtree=0), the colour video over |frame - the one before| x8, 3x fur crops at frames
                            8 / 24 / 120, a colour strip of frames 0 / 4 / 8 / 24 / 120 and rows/<id>.json
  table BASE=FIX ...        the rule's lines for each pair (BASE = as served, FIX = the same request and noise with
                            the change), C3 also as the mean over the pairs, and one crop sheet per pair
  motion BASE=FIX           the motion scene's lines: near-copy frames and the hitch (largest frame step / median)
An id is NAME, or NAME-TAG for an extra decode of the same final latent (it has its base clip's seconds).
C1 and C2 are read on the export against the start picture's TV-range copy sent through the same export; the ratio
to the copy before the export is kept beside it (`direct`)."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

X = Path(os.environ.get("T1449_X") or "/home/smarton/fasth3/private/erosmax-colour/t1449")
PIC = os.environ.get("T1449_PIC") or "/home/smarton/fasth3/data/t1449/frames/ex4-first.png"
os.environ["T1431_X"], os.environ["T1431_PIC"] = str(X), PIC
ROOT = "/home/smarton/fasth3/tt-metal/tt-project"
sys.path[:0] = [str(Path(__file__).resolve().parent), ROOT + "/t1431"]
import measure1431 as q  # noqa: E402  (the export, the difference video, the dip, the flicker, the detail tool)
import sat1449 as s  # noqa: E402  (saturation and chroma against the picture's TV-range copy)

CF = (0, 2, 4, 8, 24, 48, 120)
KEPT = "/home/smarton/chat-run/bgkept.py"
W, H = q.W, q.H


def colour(clip, ref=None):
    vid, w, h = s.load(str(clip))
    inner = np.zeros((h // 2, w // 2), bool)
    inner[s.M : -s.M, s.M : -s.M] = True
    rows = {f: s.stats(*s.planes(vid[f], w, h), inner) for f in CF if f < len(vid)}
    return rows, s.stats(*s.picture_yuv(PIC, w, h), inner), len(vid)


def picture_ref():
    """the start picture's TV-range copy through the same export: 13 equal frames, frame 0 read back."""
    dst = X / "clips" / "picture-tv.mp4"
    if not dst.exists():
        q.ff(
            "-loop",
            "1",
            "-i",
            PIC,
            "-vf",
            f"scale={W}:{H}:flags=lanczos,format=yuv420p",
            "-frames:v",
            "13",
            *q.m.ENC,
            dst,
        )
    return colour(dst)[0][0]


def crops(mp4, cid):
    fx, fy, fw, fh = q.WIN["fur"]
    fur, strip = X / "stills" / f"{cid}-fur3x.png", X / "stills" / f"{cid}-colour.png"
    for dst, frames, vf in ((fur, (8, 24, 120), f"crop={fw}:{fh}:{fx}:{fy},scale={3 * fw}:{3 * fh}:flags=bicubic,tile=3x1"),
                            (strip, (0, 4, 8, 24, 120), "scale=448:256:flags=area,tile=5x1")):  # fmt: skip
        if not dst.exists():
            sel = "+".join(f"eq(n\\,{f})" for f in frames)
            q.ff("-i", mp4, "-vf", f"select='{sel}',{vf}", "-frames:v", "1", "-vsync", "0", "-f", "image2", dst)
    return [str(fur), str(strip)]


def post(src, ids):
    src = Path(src)
    for d in ("rows", "clips", "stills"):
        (X / d).mkdir(parents=True, exist_ok=True)
    ref = picture_ref()
    pic = q.grey(PIC, f"scale={W}:{H}:flags=bicubic")[0].astype(np.float32)
    x0, y0, w, h = q.m.HEAD
    for raw in ids:
        name, _, tag = raw.partition(".")
        cid = f"{name}-{tag}" if tag else name
        out = X / "rows" / f"{cid}.json"
        if out.exists():
            continue
        rec = json.loads((src / f"{name}.json").read_text())
        mp4 = q.export(src, cid, rec, src / f"{raw}.yuv")
        rows, direct, n = colour(mp4)
        g = q.grey(mp4)
        ex = [f.astype(np.float32) for f in g[:13]]
        d = {
            "id": cid,
            "name": name,
            "tag": tag,
            "frames": n,
            "src": str(src),
            "clip": str(mp4),
            "ref": ref,
            "direct": direct,
        }
        d["C1"] = {k: {str(f): round(rows[f][k] / ref[k], 4) for f in rows} for k in ("sat", "chroma")}
        d["C1_f0"] = {k: {str(f): round(rows[f][k] / rows[0][k], 4) for f in rows} for k in ("sat", "chroma")}
        d["C1_direct"] = {k: {str(f): round(rows[f][k] / direct[k], 4) for f in rows} for k in ("sat", "chroma")}
        d["C2"] = {str(f): round(rows[f]["y"] - ref["y"], 3) for f in rows}
        d["uv"] = {c: {str(f): round(rows[f][c] - ref[c], 3) for f in rows} for c in "uv"}
        d["C3"] = q.parse_perframe(q.tool("perframe", mp4, q.WIN["fur"])).get("detail", {})
        d["C4"] = {k: round(q.flicker(g, q.WIN[k]), 4) for k in ("sign", "leaves")}
        d["C5"] = {"export": q.dip(ex)["D12"], "picture": q.dip(ex, pic[y0 : y0 + h, x0 : x0 + w])["D12"]}
        p = subprocess.run([sys.executable, "-I", KEPT, str(mp4)], capture_output=True, text=True)
        kept = [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{")]
        d["C6"] = kept[0].get("kept_min") if kept else None
        d["C7"] = {"render_s": rec.get("render_s"), "sections_s": rec.get("sections_s"), "extra_decode": bool(tag),
                   "timed": bool(rec.get("arm_renders_before_in_process", 0) >= 1 and not rec.get("warmup"))}  # fmt: skip
        mad = [float(np.abs(g[t].astype(np.int16) - g[t - 1].astype(np.int16)).mean()) for t in range(1, len(g))]
        d["motion"] = {
            "hitch": round(max(mad) / max(float(np.median(mad)), 1e-6), 3),
            "mad": [round(v, 3) for v in mad],
        }
        d["over_diff"], d["stills"] = str(q.over_diff(mp4, cid)), crops(mp4, cid)
        d["export_sha256"] = hashlib.sha256(mp4.read_bytes()).hexdigest()
        q.save(out, d)
        print(f"rows {cid}: sat/pic " + " ".join(f"{d['C1']['sat'][str(f)]:.3f}" for f in rows)
              + " | chroma/pic " + " ".join(f"{d['C1']['chroma'][str(f)]:.3f}" for f in rows), flush=True)  # fmt: skip


def rows_of(cid):
    return json.loads((X / "rows" / f"{cid}.json").read_text())


def mark(ok):
    return "holds" if ok else "MISS"


def sheet(base, fix, dst):
    fx, fy, fw, fh = q.WIN["fur"]
    pic = (
        Image.open(PIC)
        .convert("RGB")
        .resize((W, H), Image.LANCZOS)
        .crop((fx, fy, fx + fw, fy + fh))
        .resize((3 * fw, 3 * fh), Image.BICUBIC)
    )
    top = Image.new("RGB", (9 * fw, 3 * fh))
    for i in range(3):
        top.paste(pic, (i * 3 * fw, 0))
    parts = [top] + [Image.open(X / "stills" / f"{c}-fur3x.png").convert("RGB") for c in (base, fix)]
    out = Image.new("RGB", (9 * fw, sum(p.height for p in parts)))
    y = 0
    for p in parts:
        out.paste(p, (0, y))
        y += p.height
    out.save(dst)


def table(pairs):
    c3 = {"b": [], "f": []}
    for pair in pairs:
        b, f = (rows_of(c) for c in pair.split("="))
        fr = [str(v) for v in CF if str(v) in f["C1"]["sat"]]
        print(f"\n{f['id']}  against as served {b['id']}   (frames {' '.join(fr)})")
        for who, d in (("as served", b), ("fix", f)):
            for k in ("sat", "chroma"):
                print(f"  {who:9s} {k:6s} / picture: " + " ".join(f"{d['C1'][k][x]:.3f}" for x in fr)
                      + "   / frame 0: " + " ".join(f"{d['C1_f0'][k][x]:.3f}" for x in fr))  # fmt: skip
        ok = all(0.99 <= f[c]["sat"][x] <= 1.01 for c in ("C1", "C1_f0") for x in fr)
        okc = all(0.99 <= f[c]["chroma"][x] <= 1.01 for c in ("C1", "C1_f0") for x in fr)
        print(f"  C1 saturation inside 0.99-1.01: {mark(ok)} (as chroma magnitude: {mark(okc)})")
        c0 = f["C1_f0"]["chroma"]  # the addendum of 12-07: the clip's own frame 0; 0.98-1.02 at frame 120
        ok0 = all((0.98 if x == "120" else 0.99) <= c0[x] <= (1.02 if x == "120" else 1.01) for x in fr if x != "0")
        print(f"  C0 chroma / the clip's own frame 0 (0.99-1.01 to frame 48, 0.98-1.02 at 120): {mark(ok0)}")
        print("  C2 luma - picture: as served " + " ".join(f"{b['C2'][x]:+.2f}" for x in fr) + " | fix "
              + " ".join(f"{f['C2'][x]:+.2f}" for x in fr) + f": {mark(all(abs(f['C2'][x]) <= abs(b['C2'][x]) for x in fr))}")  # fmt: skip
        d3 = [x for x in ("8", "24", "120") if x in f["C3"] and x in b["C3"]]
        c3["b"].append([b["C3"][x] for x in d3]), c3["f"].append([f["C3"][x] for x in d3])
        print("  C3 fur detail 8/24/120: as served " + " ".join(f"{b['C3'][x]:.3f}" for x in d3) + " | fix "
              + " ".join(f"{f['C3'][x]:.3f}" for x in d3))  # fmt: skip
        ok4 = all(f["C4"][k] <= 1.03 * b["C4"][k] for k in ("sign", "leaves"))
        print(f"  C4 flicker sign {b['C4']['sign']:.3f} -> {f['C4']['sign']:.3f}, leaves {b['C4']['leaves']:.3f} -> "
              f"{f['C4']['leaves']:.3f}: {mark(ok4)}")  # fmt: skip
        print(f"  C5 head dip frames 1-12 (px): {b['C5']['export']} -> {f['C5']['export']}: "
              f"{mark(f['C5']['export'] <= b['C5']['export'])}")  # fmt: skip
        ok6 = None not in (b["C6"], f["C6"]) and f["C6"] >= b["C6"]
        print(f"  C6 background kept (min): {b['C6']} -> {f['C6']}: {mark(ok6)}")
        tb, tf = b["C7"]["render_s"], f["C7"]["render_s"]
        note = (
            " (an extra decode of the same clip: the fix's own seconds are read on the head job)"
            if f["C7"]["extra_decode"]
            else ""
        )
        print(f"  C7 seconds a clip: {tb} -> {tf}: {mark(tf <= tb + 0.3)}{note}")
        dst = X / "stills" / f"{f['id']}-against-{b['id']}-fur3x.png"
        sheet(b["id"], f["id"], dst)
        print(f"  crops (picture | as served | fix, frames 8 / 24 / 120): {dst}")
        print(f"  videos: {b['over_diff']} | {f['over_diff']}")
    if len(pairs) > 1:
        mb, mf = np.mean(c3["b"], 0), np.mean(c3["f"], 0)
        print(f"\nC3 mean over {len(pairs)} pairs, frames 8/24/120: as served " + " ".join(f"{v:.3f}" for v in mb)
              + " | fix " + " ".join(f"{v:.3f}" for v in mf) + f": {mark(bool((mf >= mb).all()))} (the crops decide)")  # fmt: skip


def motion(pair):
    b, f = (rows_of(c) for c in pair.split("="))
    sys.path.insert(0, ROOT + "/t1431")
    import motion1431 as mo

    cb, cf = (mo.copies(d["motion"]["mad"], 0.5) for d in (b, f))
    new = sorted(set(cf) - set(cb))
    print(f"motion {f['id']} against {b['id']}: near-copy frames {cb} -> {cf} (new: {new}): {mark(not new)}; hitch "
          f"{b['motion']['hitch']} -> {f['motion']['hitch']}: {mark(f['motion']['hitch'] <= 1.61)}")  # fmt: skip


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    post(args[0], args[1:]) if cmd == "post" else table(args) if cmd == "table" else motion(args[0])
