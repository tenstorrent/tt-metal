#!/usr/bin/env python3
"""post1296.py: task 1296's read. Level, highlights and colour of each CPU clip beside the device clips of task 1292,
all measured by this one tool the same way (the five frames of rows1292.py; luma = Y of the yuv420p decode of the
x264 veryfast crf 17 export; highlights = 95th percentile of luma; colour = mean chroma distance, as hi1292.py), the
CPU clips also on their lossless frames, and the latent rows after each forward. Writes TABLE-CPU.txt, table-cpu.json,
index.html and small frame pictures into the cpu folder. Words come from RULE-CPU.txt, which this never rewrites.
CPU only:  tt-project/harness/bin/fasth3-cpu tt-project/t1296/post1296.sh
"""
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np

B = Path("/home/smarton/fasth3/data/t1296")
C = Path("/home/smarton/fasth3/private/lx-ref-dark/cpu")
X = Path("/home/smarton/fasth3/data/t1292/out/cmp")
W, H = 1344, 768
SIZE = W * H * 3 // 2
PICK = {158: [0, 40, 79, 120, 157], 124: [0, 31, 62, 93, 123]}
FF = ["/usr/bin/ffmpeg", "-v", "error", "-threads", "2"]
RECORDED = {"pin": (79.8, 67.8, 170.8, 208.4, 10.2), "l44": (78.7, 67.0, 168.0, 206.6, 9.9),
            "a44": (110.2, 107.0, 193.8, 221.8, 17.2)}  # TABLE-BRACKET.txt: mean, median, 95th, 99th, colour
DEVICE = [("pin", 158, "device, set like main (job 574)"), ("l44", 158, "device as served (job 477)"),
          ("a44", 124, "device as served (job 561)")]


def frame_stats(buf):
    y = buf[: W * H].astype(np.float32)
    u = buf[W * H: W * H * 5 // 4].astype(np.float32) - 128
    v = buf[W * H * 5 // 4:].astype(np.float32) - 128
    return [float(y.mean()), float(np.percentile(y, 50)), float(np.percentile(y, 95)), float(np.percentile(y, 99)),
            float(np.sqrt(u * u + v * v).mean())]


def measure(raw_frames, n):
    """raw_frames yields one yuv420p frame at a time; the five frames in full, every frame's mean luma."""
    pick, five, means = PICK[n], [], []
    for i, buf in enumerate(raw_frames):
        means.append(float(buf[: W * H].mean()))
        if i in pick:
            five.append(frame_stats(buf))
    if len(means) != n or len(five) != 5:
        raise SystemExit(f"{len(means)} frames, {len(five)} of the five: expected {n}")
    m = np.mean(five, axis=0)
    return dict(frames=n, L=round(float(m[0]), 1), median=round(float(m[1]), 1), H=round(float(m[2]), 1),
                p99=round(float(m[3]), 1), C=round(float(m[4]), 1), L_by_frame=[round(r[0], 1) for r in five],
                H_by_frame=[round(r[2], 1) for r in five], all_frames_mean=round(float(np.mean(means)), 1),
                first8_mean=[round(x, 1) for x in means[:8]])


def from_mp4(mp4):
    p = subprocess.Popen(FF + ["-i", str(mp4), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], stdout=subprocess.PIPE)
    while True:
        raw = p.stdout.read(SIZE)
        if len(raw) < SIZE:
            break
        yield np.frombuffer(raw, np.uint8)
    p.wait()


def from_yuv(path):
    with open(path, "rb") as fh:
        while True:
            raw = fh.read(SIZE)
            if len(raw) < SIZE:
                break
            yield np.frombuffer(raw, np.uint8)


def stills(mp4, n, tag):
    (C / "frames").mkdir(exist_ok=True)
    names = []
    for i in PICK[n]:
        name = f"frames/{tag}-f{i:03d}.jpg"
        subprocess.run(FF + ["-y", "-i", str(mp4), "-vf", f"select='eq(n\\,{i})',scale=448:256", "-vsync", "0",
                             "-frames:v", "1", "-q:v", "3", str(C / name)], check=True)
        names.append(name)
    return names


def word(L, Hi, Co):
    """RULE-CPU.txt, the 158-frame CPU clip."""
    if L >= 103:
        w = "HOLDS"
        if Hi < 181 and Co < 13.5:
            w = "HOLDS BY LEVEL, FLAT (mixed)"
    else:
        w = "DIM TOO"
        w += " (as dim as the device)" if 71.8 <= L <= 87.8 else " (dim, less than the device)" if L > 87.8 else " (dimmer than the device)"
        if Hi >= 181 and Co >= 13.5:
            w = "DIM TOO BY LEVEL ONLY (mixed)"
    side = ("highlights and colour down" if Hi < 181 and Co < 13.5 else "highlights and colour kept" if Hi >= 181 and Co >= 13.5
            else f"highlights {'down' if Hi < 181 else 'kept'}, colour {'down' if Co < 13.5 else 'kept'}")
    return w, side


out = {"rule_sha256": hashlib.sha256((C / "RULE-CPU.txt").read_bytes()).hexdigest(), "rows": {}, "latent": {}, "stills": {}}
for n in (158, 124):
    d = B / "ref" / f"ex4-{n}-s44"
    for k in (1, 2, 3, 4):
        f = d / f"latent-fwd{k}.json"
        if f.exists():
            r = json.load(open(f))
            out["latent"][f"{n}-fwd{k}"] = {key: r.get(key) for key in ("word", "pcc", "rel_l2", "channel_mean_diff_ratio", "mean_cpu", "mean_device", "std_cpu", "std_device", "x_out_pcc", "how", "error")}
            if r.get("frame_pcc"):
                out["latent"][f"{n}-fwd{k}"]["frame_pcc_min_median"] = [min(r["frame_pcc"]), float(np.median(r["frame_pcc"]))]
    if (d / "record.json").exists():
        rec = json.load(open(d / "record.json"))
        out[f"record_{n}"] = {key: rec.get(key) for key in ("forwards", "frames", "minutes", "threads", "head_chunk", "noise_sha256", "video_sigmas", "stopped_after_forward")}
    if (d / "cpu.mp4").exists() and (d / "lossless.yuv").exists():
        out["rows"][f"cpu{n}"] = dict(measure(from_mp4(d / "cpu.mp4"), n), what="CPU, the authors' code, fp32", on="crf-17 export")
        out["rows"][f"cpu{n}-lossless"] = dict(measure(from_yuv(d / "lossless.yuv"), n), what="CPU, the authors' code, fp32", on="lossless frames")
        out["stills"][f"cpu{n}"] = stills(d / "cpu.mp4", n, f"cpu{n}")
for k, n, what in DEVICE:
    mp4 = X / f"{k}-crf17.mp4"
    if mp4.exists():
        out["rows"][k] = dict(measure(from_mp4(mp4), n), what=what, on="crf-17 export", recorded=RECORDED[k])
        if out["stills"].get(f"cpu{n}"):
            out["stills"][k] = stills(mp4, n, k)
r158, r124 = out["rows"].get("cpu158"), out["rows"].get("cpu124")
if r158:
    out["word"], out["side"] = word(r158["L"], r158["H"], r158["C"])
    if r124 and r124["L"] < 103:
        out["control"] = f"the 124-frame CPU clip is under 103 too ({r124['L']}): by the rule no reading about length is made"
    elif r124:
        out["control"] = f"the 124-frame CPU clip holds ({r124['L']}, line 103)"
    else:
        out["control"] = "no 124-frame CPU clip: the control was not run"
(C / "table-cpu.json").write_text(json.dumps(out, indent=1) + "\n")

stamp = time.strftime("%Y-%m-%d %H:%M PST", time.localtime())
t = [f"TABLE-CPU.txt  task 1296, written {stamp} by tt-project/t1296/post1296.py. Rule: RULE-CPU.txt, sha256 {out['rule_sha256'][:16]}.",
     "Clip: base H3 (transformer_ref) + LightX2V reference adapter v1.0 768p at strength 1, Euler, 4 forwards, shifts 12 / 3,",
     "ex4 with both pictures as plain references, 1344x768, seed 44. Pictures' own mean luma 125.05. Lines: L 103, H 181, C 13.5.",
     "L = mean luma of five frames, H = their 95th-percentile luma, C = their mean chroma distance. All rows measured by this tool.",
     "",
     f"{'clip':<44}{'frames':>7}{'L':>7}{'median':>8}{'H':>7}{'99th':>7}{'C':>6}  L of the five frames        all-frames mean"]
for key in ("cpu158", "cpu158-lossless", "pin", "l44", "cpu124", "cpu124-lossless", "a44"):
    r = out["rows"].get(key)
    if r:
        t.append(f"{(r['what'] + ', ' + r['on'])[:43]:<44}{r['frames']:>7}{r['L']:>7}{r['median']:>8}{r['H']:>7}{r['p99']:>7}{r['C']:>6}  "
                 f"{' '.join(f'{x:5.1f}' for x in r['L_by_frame'])}  {r['all_frames_mean']:>6}"
                 + (f"   (recorded by task 1292: {' / '.join(map(str, r['recorded']))})" if r.get("recorded") else ""))
t.append("")
if r158:
    t += [f"By the rule, the 158-frame CPU clip: {out['word']}; {out['side']}. Control: {out['control']}.", ""]
else:
    t += ["No decoded CPU clip: no DIM TOO / HOLDS word (the rule's latent reading below cannot give one).", ""]
t.append("Latent rows: the clean-latent estimate after each forward, CPU against the device clip of job 574 (47376 video rows x 96):")
t.append(f"{'forward':<10}{'PCC':>9}{'rel L2':>9}{'channel-mean diff':>19}{'mean cpu':>10}{'mean dev':>10}{'std cpu':>9}{'std dev':>9}  word")
for key, r in out["latent"].items():
    if r.get("error"):
        t.append(f"{key:<10} {r['error']}")
    elif r.get("pcc") is not None:
        t.append(f"{key:<10}{r['pcc']:>9.5f}{r['rel_l2']:>9.4f}{r['channel_mean_diff_ratio']:>19.4f}{r['mean_cpu']:>10.4f}{r['mean_device']:>10.4f}"
                 f"{r['std_cpu']:>9.4f}{r['std_device']:>9.4f}  {r['word']}")
if not out["latent"]:
    t.append("(none on disk)")
t += ["", "Limits: one seed (44), one case (ex4), one CPU clip per length; fp32 CPU against bf16 device weights; the CPU run calls",
      "torch's attention function on 2 heads at a time (memory only; self-check in record.json). Numbers by a script; frames read by an AI."]
(C / "TABLE-CPU.txt").write_text("\n".join(t) + "\n")

h = ["<!doctype html><meta charset='utf-8'><title>task 1296: CPU reference, LightX2V two-reference clip of ex4</title>",
     "<style>body{font:14px sans-serif;margin:20px}pre{font-size:12px}img{width:268px;margin:1px}td{padding:2px 6px}</style>",
     f"<h3>Task 1296: the authors' code on CPU beside the device, ex4 two references, 1344x768, seed 44 ({stamp})</h3>",
     "<pre>" + "\n".join(t).replace("&", "&amp;").replace("<", "&lt;") + "</pre>"]
for key in ("cpu158", "pin", "l44", "cpu124", "a44"):
    if out["stills"].get(key):
        r = out["rows"][key]
        h.append(f"<p><b>{r['what']}, {r['frames']} frames</b> (L {r['L']}, H {r['H']}, C {r['C']}); frames {PICK[r['frames']]}<br>"
                 + "".join(f"<img src='{name}'>" for name in out["stills"][key]) + "</p>")
h.append("<p>Rule: <a href='RULE-CPU.txt'>RULE-CPU.txt</a>; sizes: <a href='FEASIBILITY.txt'>FEASIBILITY.txt</a>; numbers: <a href='table-cpu.json'>table-cpu.json</a>.</p>")
(C / "index.html").write_text("\n".join(h) + "\n")
print("\n".join(t))
