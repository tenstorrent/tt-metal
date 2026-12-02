#!/usr/bin/env python3
"""post1112.py LABEL [LABEL...]   (host CPU; python -I through fasth3-cpu, from another directory than the clips)
For every clip a job of run1112.sh kept under the data folder's out/LABEL (its .ok marker): the export
(x264 veryfast crf 17, no sharpen: the served stream recipe; task 1110's options) from the lossless yuv420p frames,
with the clip's sound as AAC when the job kept it, to the results folder's clips/, and the strip of 5 stills at
0/25/50/75/100% (bgkept.py's frame picks) to strips/. Runs no measure: the read of a strip is written down first.
post1112.py --raw NAME=YUV [...]   the same export and strip for another task's lossless frames of this size (the ends)."""
import hashlib, json, os, subprocess, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

R = Path(os.environ.get("T1112_DATA", "/home/smarton/fasth3/data/t1112"))  # the two overrides: this script's own test
OUT = Path(os.environ.get("T1112_OUT", "/home/smarton/fasth3/private/fine-noise/repaint-layers"))
W, H, FRAMES = 1344, 768, 243
NAMES = {"attn": "attn-only", "mlp": "mlp-only", "cand": "cand-mlpfile025", "c050": "cand-mlpfile050",
         "c100": "cand-mlpfile100"}
X264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-x264-params",
        "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv", "-threads", "4"]
TW, TH = 672, 384
FR = (0.0, 0.25, 0.5, 0.75, 0.999)


def font(sz):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def probe(path):
    o = subprocess.run(["/usr/bin/ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                        "stream=nb_read_packets,width,height", "-of", "json", str(path)], capture_output=True, text=True,
                       check=True).stdout
    s = json.loads(o)["streams"][0]
    return int(s["nb_read_packets"]), int(s["width"]), int(s["height"])


def export(yuv, mp4, fps=24.0, sound=None):
    n, rem = divmod(os.path.getsize(yuv), W * H * 3 // 2)
    assert rem == 0 and n == FRAMES, f"{yuv}: {os.path.getsize(yuv)} bytes is not {FRAMES} frames of {W}x{H} yuv420p"
    cmd = ["/usr/bin/ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r",
           f"{fps:g}", "-i", str(yuv)]
    if sound:
        cmd += ["-f", "f32le", "-ar", str(sound["rate"]), "-ac", str(sound["channels"]), "-i", str(sound["file"])]
    cmd += X264 + (["-c:a", "aac", "-b:a", "192k"] if sound else ["-an"])
    tmp = mp4.with_suffix(".tmp.mp4")
    subprocess.run(["nice", "-n", "19", *cmd, str(tmp)], check=True)
    got = probe(tmp)
    assert got == (FRAMES, W, H), (str(mp4), got)
    os.replace(tmp, mp4)
    return " ".join(cmd[1:] + ["OUT.mp4"])


def strip(clip, out_dir):
    n, w, h = probe(clip)
    idx = [min(n - 1, int(n * f)) for f in FR]
    sel = "+".join(f"eq(n\\,{i})" for i in idx)
    raw = subprocess.run(["nice", "-n", "19", "/usr/bin/ffmpeg", "-v", "error", "-i", str(clip), "-vf",
                          f"select='{sel}',scale={TW}:{TH}", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                         capture_output=True, check=True).stdout
    assert len(raw) == 5 * TW * TH * 3, (str(clip), len(raw), idx)
    im = Image.new("RGB", (TW * 5 + 4 * 4, TH + 30), "black")
    d = ImageDraw.Draw(im)
    f = font(20)
    for j in range(5):
        im.paste(Image.frombytes("RGB", (TW, TH), raw[j * TW * TH * 3:(j + 1) * TW * TH * 3]), (j * (TW + 4), 30))
        d.text((j * (TW + 4) + 6, 4), f"{clip.stem}  {int(round(FR[j] * 100))}%  frame {idx[j]}/{n}"[:60], fill="white", font=f)
    p = out_dir / (clip.stem + ".jpg")
    im.save(p, quality=92)
    return p, idx


def one(stem, yuv, fps=24.0, sound=None, extra=None):
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    (OUT / "strips").mkdir(parents=True, exist_ok=True)
    mp4, info = OUT / "clips" / f"{stem}.mp4", OUT / "clips" / f"{stem}.json"
    if mp4.exists() and info.exists() and (OUT / "strips" / f"{stem}.jpg").exists():
        print(f"post1112 {stem}: already exported", flush=True)
        return
    cmd = export(yuv, mp4, fps, sound)
    p, idx = strip(mp4, OUT / "strips")
    rec = {"clip": str(mp4), "strip": str(p), "frames": FRAMES, "size": f"{W}x{H}", "fps": fps, "picks": idx,
           "export": "x264 veryfast crf 17, no sharpen, from lossless yuv420p frames", "ffmpeg": cmd,
           "sound": bool(sound), "frames_file": str(yuv), "mp4_sha256": sha256(mp4), **(extra or {})}
    info.write_text(json.dumps(rec, indent=1) + "\n")
    print("post1112 " + json.dumps({k: rec[k] for k in ("clip", "strip", "picks", "sound")}), flush=True)


def label(lab):
    o = R / "out" / lab
    rows = {}
    if (o / "renders.jsonl").exists():
        for line in (o / "renders.jsonl").read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("ok"):
                rows[r["name"]] = r
    for ok in sorted(o.glob("*-s*.ok")):
        name = ok.stem
        r = rows.get(name)
        assert r is not None, f"{name}: an .ok marker without an ok row in renders.jsonl"
        seed = name.rsplit("-s", 1)[1]
        sound = None
        if r.get("audio") and (o / f"{name}.f32").exists():
            a = r["audio"]
            if os.path.getsize(o / f"{name}.f32") == a["channels"] * a["samples"] * 4:
                sound = {"file": o / f"{name}.f32", "rate": a["rate"], "channels": a["channels"]}
        one(f"{NAMES[lab]}-ex4-i2v-10s-f8-dense-s{seed}", o / f"{name}.yuv", float(r["raw"]["fps"]), sound,
            {"label": lab, "name": name, "seed": int(seed), "job": ok.read_text().strip(), "frames_crc32": r.get("crc32"),
             "raw": r.get("raw")})


if __name__ == "__main__":
    if sys.argv[1] == "--raw":
        for a in sys.argv[2:]:
            stem, yuv = a.split("=", 1)
            one(stem, Path(yuv), extra={"note": "another task's lossless frames, exported here with this task's recipe"})
    else:
        for lab in sys.argv[1:]:
            label(lab)
