"""Task 1303: write TAIL-FRAMES.txt from the records of tail_frames.py (mp4 files), yuv_frames.py (lossless
frames), enc_check.py / enc_check2.py (encoder check) and ref_frames.py (reference clips).
Usage: python -I rows2.py <data folder> <out.txt>
"""
import json
import os
import re
import sys
from collections import Counter

PAD = {4: 0, 5: 3, 6: 1, 8: 7, 10: 0, 15: 5}  # frames the upscaler adds: (-(5n+2)) mod 8 latent frames


def load(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def f4(xs):
    return " ".join(f"{x:.3f}" for x in xs)


def flag(r):
    return "FROZEN" if r["frozen"] else "not frozen"


def yuv_meta(r):
    name = os.path.basename(r["file"])[:-4]
    task = re.search(r"/data/(t\d+)/", r["file"]).group(1)
    model = "Mystic 0.25" if name.startswith("v1tm025") else "ErosMax"
    m = re.search(r"ex(\d)(s|fl)", name)
    scene = f"ex{m.group(1)} {'start picture' if m.group(2) == 's' else 'first+last'}" if m else "5 s clip of the switch test"
    m = re.search(r"-s(\d+)", name)
    seed = m.group(1) if m else "-"
    if "f4r2-2e" in name:
        arm = "two-pass 4+2 Euler"
    elif "-2p-" in name:
        arm = "two-pass 8+3 LCM"
    elif "-2e-" in name:
        arm = "two-pass 8+3 Euler"
    elif re.search(r"f(\d)-eu", name):
        fw = re.search(r"f(\d)-eu", name).group(1)
        arm = f"one pass {fw} Euler"
    else:
        arm = "one pass"
    secs = {243: 10, 124: 5}[r["frames"]]
    return f"{secs} s {r['w']}x{r['h']}", model, scene, seed, arm, f"{task}/{name}.yuv"


def main():
    data, out = sys.argv[1:3]
    L = []
    L += [
        "TAIL-FRAMES: luma step of the last 4 frame pairs of each clip beside the clip's median step",
        "(task 1303, 2026-12-04 PST; a read of existing clips, nothing rendered)",
        "",
        "Rule, set before any clip was read: 'frozen' = a luma step between two of the last frames under a",
        "tenth of the clip's median step. Step = mean absolute difference of 8-bit luma between two frames",
        "that follow each other. A row: the 4 last steps (oldest first), the median, the verdict.",
        "",
        "Sources:",
        " A  lossless frames: the raw yuv420p files the jobs kept under /home/smarton/fasth3/data/t1236,",
        "    t1280, t1297 and t1302. These are the frames the model wrote. They exist for 10 s 1344x768",
        "    clips and two 5 s one-pass clips only (task 1253's files for the other shapes are gone).",
        " B  mp4 files under /home/smarton/fasth3/private/two-pass-shapes/clips and",
        "    /home/smarton/fasth3/private/stream-split/euler/web-8plus3/clips. They are not served exports:",
        "    the measuring scripts encoded them from the lossless frames with",
        "    libx264 -preset veryfast -crf 17 (tt-project/t1253/measure1253.py:30, t1302/measure1302.py:30).",
        " C  encoder check: two clips of A encoded again with ffmpeg libx264 under named settings, read like B.",
        " D  reference clips made with the authors' code on CPU (task 1124: base H3, 448x256, 124 frames).",
        "",
    ]
    # A
    yuv = load(os.path.join(data, "yuv_steps.jsonl"))
    L.append("A. LOSSLESS FRAMES (what the model wrote)")
    L.append("shape | model | scene | seed | arm | last 4 steps | median | lowest step / median | verdict | file under /home/smarton/fasth3/data")
    seen = {}
    for r in yuv:
        shape, model, scene, seed, arm, f = yuv_meta(r)
        key = (r["frames"], f4(r["last4"]), round(r["median"], 4))
        same = f" | same frames as {seen[key]}" if key in seen else ""
        seen.setdefault(key, f)
        L.append(f"{shape} | {model} | {scene} | {seed} | {arm} | {f4(r['last4'])} | {r['median']:.3f} | "
                 f"{min(r['last4']) / r['median']:.2f} | {flag(r)} | {f}{same}")
    nfro = sum(r["frozen"] for r in yuv)
    L.append(f"A count: {nfro} frozen of {len(yuv)} files ({len(seen)} distinct clips).")
    L.append("")
    # B
    mp4 = load(os.path.join(data, "steps.jsonl"))
    L.append("B. MP4 FILES (the measuring scripts' veryfast crf 17 encodes; not what users get)")
    L.append("shape | model | seed | arm | frames the upscaler pads (two-pass) | last 4 steps | median | verdict | "
             "pairs under the bar elsewhere in the clip | folder | file")
    cnt, tot = Counter(), Counter()
    for r in mp4:
        secs = int(r["shape"].split(" s")[0])
        pad = PAD[secs] if "two-pass" in r["arm"] else "-"
        tot[r["arm"]] += 1
        cnt[r["arm"]] += r["frozen"]
        L.append(f"{r['shape']} | {r['model']} | {r['seed']} | {r['arm']} | {pad} | {f4(r['last4'])} | "
                 f"{r['median']:.3f} | {flag(r)} | {r['under_bar_elsewhere']} | {r['src']} | {os.path.basename(r['clip'])}")
    L.append("B count, frozen of read: " + "; ".join(f"{a}: {cnt[a]} of {tot[a]}" for a in sorted(tot)) + ".")
    L.append("")
    # C
    L.append("C. ENCODER CHECK (the lossless frames of two A clips, 10 s 1344x768 two-pass 8+3 LCM seed 44, encoded again)")
    L.append("clip | x264 setting | last 4 steps | median | verdict | last two frames: type, bytes, share of the mean frame of that type")
    L.append("settings: ultrafast-crf20 = the tree's default export (models/tt_dit/utils/video.py:163-164 at origin/ltx-rt);")
    L.append("veryfast-crf23 = that export with LTX_EXPORT_PRESET=veryfast; veryfast-crf17 = the measuring scripts' encode (B);")
    L.append("the others = veryfast-crf23 with one x264 option off.")
    for r in load(os.path.join(data, "enc_steps.jsonl")):
        last2 = ", ".join(f"{t} {b} ({s:.3f})" for t, b, s in r["last2_packets"])
        L.append(f"{r['label']} | {r['setting']} | {f4(r['last4'])} | {r['median']:.3f} | {flag(r)} | {last2}")
    L.append("")
    # D
    L.append("D. REFERENCE CLIPS (authors' code, CPU; lossless PNG frames)")
    L.append("clip | frames | last 4 steps | median | verdict")
    for r in load(os.path.join(data, "ref_steps.jsonl")):
        L.append(f"{r['label']} | {r['frames']} | {f4(r['last4'])} | {r['median']:.3f} | {flag(r)}")
    L.append("HyperFlow 8 start picture ex4, the same frames as a veryfast crf 17 mp4 | 124 | 1.228 0.402 0.348 0.132 | 1.069 | not frozen")
    L.append("HyperFlow 8 start picture ex4, the authors' own mp4 export | 124 | 0.672 0.294 0.157 0.185 | 1.038 | not frozen")
    L.append("")
    lo = min(min(r["last4"]) / r["median"] for r in yuv)
    L += [
        "Read:",
        f"- A: no clip is frozen by the rule ({nfro} of {len(yuv)} files). The lowest last step is {lo:.2f} of the median",
        "  (Mystic 0.25 two-pass LCM, seeds 44 and 42; the bar is 0.10). No step is 0: no frame is repeated.",
        "  One pass and two-pass read alike.",
        "- A: the last 3 pairs still move less than the frames before them: over the distinct clips the median is",
        "  0.47 of the mean of the 12 pairs before; the same 3 pairs after a 17-frame seam inside a clip: 0.89.",
        "  The last 5 frames are the decode's last overlap part, written without a cross-fade",
        "  (models/tt_dit/models/vae/minimax_h3/temporal_minimax_h3.py:242-243, as in the authors' decode).",
        "- B: the mp4 rows flag frozen in one pass and in two-pass, and the flags do not follow the number of",
        "  frames the upscaler pads (10 s and 4 s pad none).",
        "- C: encoding the lossless frames with veryfast crf 17 gives the B numbers of the same clip to 3 decimals,",
        "  with the last two frames at 3-20 % of the bytes of a mean frame of their type. The nearly still last two",
        "  frames of B are made by that encode. With x264's macroblock-tree rate control off (mbtree=0) the last",
        "  frames keep bytes and movement; with B-frames off alone they do not. The tree's default export",
        "  (ultrafast: no mbtree) keeps them moving; the Mystic clip is still under the rule's bar there by a",
        "  small margin (0.291 against a median of 3.515) though its last frames move.",
        "- Not read: lossless frames of the two-pass 4, 5, 6, 8 and 15 s clips and of the portrait and square clips",
        "  (none kept); a file as served to a user; which export preset serving sets.",
    ]
    with open(out, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("lines", len(L), "A", len(yuv), "B", len(mp4))


if __name__ == "__main__":
    main()
