"""Task 1304: writes the rows of TAIL-ENCODE.txt from enc_rows.jsonl, src_steps.json and end_ratio.jsonl.

Usage: python -I rows.py <data folder> <ref_steps.jsonl of task 1303> > TAIL-ENCODE.txt
"""
import json
import sys

import numpy as np

data, ref = sys.argv[1:3]
CLIPS = {
    "mystic025-start-ex4-s44-two-pass-8+3-lcm": "Mystic 0.25 | ex4 start picture | 44 | two-pass 8+3 LCM",
    "erosmax-start-ex4-s44-two-pass-8+3-lcm": "ErosMax | ex4 start picture | 44 | two-pass 8+3 LCM",
    "erosmax-start-ex4-s42-two-pass-8+3-lcm": "ErosMax | ex4 start picture | 42 | two-pass 8+3 LCM",
    "erosmax-start-ex4-s44-one-pass-4": "ErosMax | ex4 start picture | 44 | one pass 4 Euler (as served)",
    "erosmax-firstlast-ex4-s44-one-pass-4": "ErosMax | ex4 first+last frame (stream shape) | 44 | one pass 4 Euler",
    "lightx2v-chain-clip2-firstlast-ex4-s44-one-pass-4":
        "base H3 LightX2V | ex4 first+last frame, clip 2 of task 1203's chain | 44 | one pass 4",
}
rows = [json.loads(x) for x in open(f"{data}/enc_rows.jsonl")]
src = json.load(open(f"{data}/src_steps.json"))
f3 = lambda v: " ".join(f"{x:.3f}" for x in v)
f2 = lambda v: " ".join(f"{x:.2f}" for x in v)
under = lambda st: int((np.asarray(st[-4:]) < 0.1 * np.median(st)).sum())
under_before = lambda st: int((np.asarray(st[:-4]) < 0.1 * np.median(st)).sum())

print("A. LOSSLESS FRAMES OF THE SIX CLIPS (what the model wrote; 10 s, 1344x768, 243 frames, 24 fps)")
print("n | model | scene | seed | arm | last 4 steps | median | of the last 4 under a tenth of the median | "
      "file under /home/smarton/fasth3/data")
for n, (label, text) in enumerate(CLIPS.items(), 1):
    s = src[label]
    path = next(r["file"] for r in rows if r["label"] == label).replace("/home/smarton/fasth3/data/", "")
    print(f"{n} | {text} | {f3(s[-4:])} | {np.median(s):.3f} | {under(s)} | {path}")

print()
print("B. THE MP4s, ONE ROW A CLIP AND ARM (decoded mp4 against the lossless frames of A)")
print("n | arm | last 4 steps | median | of the last 4 under a tenth of the median | luma PSNR dB: last frame (242), "
      "frame 241, frame 120, mean of all frames | file bytes | bytes of frames 241 and 242 (share of the clip's "
      "mean P frame)")
for n, label in enumerate(CLIPS, 1):
    for r in (x for x in rows if x["label"] == label):
        p = r["last2_packets"]
        print(f"{n} | {r['arm'].replace('-', ' ')} | {f3(r['last4'])} | {r['median']:.3f} | {under(r['steps'])} | "
              f"{r['psnr_last']:.2f}, {r['psnr_last2']:.2f}, {r['psnr_120']:.2f}, {r['psnr_mean']:.2f} | {r['bytes']} | "
              f"{p[0][1]} ({p[0][2]:.2f}), {p[1][1]} ({p[1][2]:.2f})")
print("Every frame of every file is an I or a P frame (one I frame, the first). Steps under a tenth of the median")
print("before the last 4 pairs: " + "; ".join(
    f"{n} {r['arm'].replace('-', ' ')} {under_before(r['steps'])}"
    for n, label in enumerate(CLIPS, 1) for r in rows if r["label"] == label and under_before(r["steps"]))
      + f"; lossless frames of clip 6: {under_before(src[list(CLIPS)[5]])}; every other row 0.")

print()
print("C. MBTREE OFF AGAINST ON, PER CLIP")
print("n | file bytes off / on | last-frame PSNR off - on (dB) | frame-120 PSNR off - on | mean PSNR off - on | "
      "last two steps on -> off (lossless)")
for n, label in enumerate(CLIPS, 1):
    on, off = (next(r for r in rows if r["label"] == label and r["arm"] == a) for a in ("mbtree-on", "mbtree-off"))
    print(f"{n} | {off['bytes'] / on['bytes']:.2f} (+{100 * (off['bytes'] / on['bytes'] - 1):.0f}%) | "
          f"{off['psnr_last'] - on['psnr_last']:+.2f} | {off['psnr_120'] - on['psnr_120']:+.2f} | "
          f"{off['psnr_mean'] - on['psnr_mean']:+.2f} | {f3(on['last4'][-2:])} -> {f3(off['last4'][-2:])} "
          f"({f3(src[label][-2:])})")

print()
print("D. SHARE OF THE LOSSLESS STEP THE MP4 KEEPS (mp4 step / lossless step of the same frame pair)")
print("n | arm | last 4 pairs | median of the pairs before | pairs before whose lossless step is as small as the "
      "last 3 (at most 1.25 x their largest): count, median share")
for n, label in enumerate(CLIPS, 1):
    s = np.array(src[label])
    small = s[:-4] <= 1.25 * s[-3:].max()
    for r in (x for x in rows if x["label"] == label):
        share = np.array(r["steps"]) / s
        print(f"{n} | {r['arm'].replace('-', ' ')} | {f2(share[-4:])} | {np.median(share[:-4]):.2f} | {int(small.sum())}"
              + (f", {np.median(share[:-4][small]):.2f}" if small.sum() else ", none"))

print()
print("E. END SLOW-DOWN OF LOSSLESS FRAMES: mean step of the last 3 frame pairs / mean step of the 12 pairs that")
print("   end 4 pairs before the clip's end (task 1303's measure, tt-project/t1303/yuv_phase.py)")
ratios = [json.loads(x) for x in open(f"{data}/end_ratio.jsonl")]
for arm in ("one pass", "two-pass"):
    v = [r["ratio"] for r in ratios if r["part"] == "ours" and r["arm"] == arm]
    print(f"ours, device, {arm}: {len(v)} clips, median {np.median(v):.2f}, lowest {min(v):.2f}, highest {max(v):.2f}, "
          f"{sum(x < 1 for x in v)} of {len(v)} under 1")
v = [r["ratio"] for r in ratios if r["part"] == "ours"]
print(f"ours, device, both: {len(v)} clips, median {np.median(v):.2f}  (the clips of TAIL-FRAMES.txt section A, each "
      "set of frames once)")
print("clip | frames | last 4 steps | median | ratio | file")
for r in ratios:
    if r["part"] == "pair":
        print(f"{r['label']} | {r['frames']} | {f3(r['last4'])} | {r['median']:.3f} | {r['ratio']:.2f} | {r['file']}")
for line in open(ref):
    r = json.loads(line)
    st = np.array(r["steps"])
    print(f"authors' code, CPU, task 1124, {r['label']} | {r['frames']} | {f3(st[-4:])} | {np.median(st):.3f} | "
          f"{st[-3:].mean() / st[-16:-4].mean():.2f} | {r['clip']}")
