#!/usr/bin/env python3
"""Make the diff videos and 2x crop sheets the fix-evidence page lacks (FastH3 task #1428). CPU only.

Run as: tt-project/harness/bin/fasth3-cpu python3 tt-project/t1428/mkmedia.py [fault id ...]
A diff video is each frame minus the one before it, absolute per colour channel, times 8, encoded
x264 veryfast crf 17 with mbtree off. A crop sheet has one row per clip and one column per frame, each
cell the named window at 2x (nearest neighbour, so no smoothing is added). Output goes to
/home/smarton/fasth3/private/fix-evidence/made/<fault id>/ with a made.json that build.py reads.
Nothing here measures: these are for looking.
"""
import json
import os
import subprocess
import sys

OUT = "/home/smarton/fasth3/private/fix-evidence/made"
P = "/home/smarton/fasth3/private"
HEAD = (100, 330, 320, 240)  # the head window of the hedgehog ex4 picture, in 1344x768 units
SIGN = (1150, 300, 192, 192)  # sign text (RULE-WOBBLE.txt l.15)
LEAVES = (0, 270, 192, 192)

# fault id -> dict(clips=[(path, short name, label)], diff=True/False, sheets=[(name, window, frames, what)])
JOBS = {
    "erosmax-soft": dict(
        clips=[(P + "/blur-textonly/t10/clips/srv-ex4-10-tree-s44-raw.mp4", "before-tree-s44", "before: picture in the prompt"),
               (P + "/blur-textonly/t10/clips/srv-ex4-10-text-s44-raw.mp4", "after-text-s44", "after: text alone")],
        diff=True, full=(0, 120, 242), sheets=[("sign", SIGN, (120, 121, 122), "sign text"), ("leaves", LEAVES, (120, 121, 122), "leaves")]),
    "mystic-fur": dict(
        clips=[(P + "/mystic-twopass/clips/mys-ex4-10-H14-s44-raw.mp4", "before-H14-s44", "before: one pass of 4, picture in the prompt"),
               (P + "/mystic-twopass/clips/mys-ex4-10-H4x-s44-raw.mp4", "after-H4x-s44", "after: 4+3 Euler, text alone")],
        diff=True, full=(0, 120, 242), sheets=[("head", HEAD, (8, 24, 120), "head fur")]),
    "darkening": dict(
        clips=[(P + "/darkening/clips/lx-ex4s-10-f4-a-s44.mp4", "before-bf16enc-s44", "before: bfloat16 VAE encoder"),
               (P + "/darkening/clips/lxe-ex4s-10-f4-a-s44.mp4", "after-f32enc-s44", "after: float32 VAE encoder")],
        diff=True, full=(0, 120, 242), sheets=[("head", HEAD, (0, 8, 24, 120), "head window")]),
    "head-dip": dict(
        clips=[(P + "/head-dip-rate/hold-A/clips/v1t-ex4s-10-f8-2p-s44.mp4", "served-2p-s44", "as served (two passes, LCM)"),
               (P + "/head-dip-rate/hold-A/clips/v1t-ex4s-10-f8-2l-s44.mp4", "hold-2l-s44", "first_hold arm (missed its rule)")],
        diff=True, diffstills=(2, 4, 8), sheets=[("head", HEAD, (0, 2, 4, 6, 8), "head window, frames 0 to 8")]),
    # these two are already window clips (576x1152: the sign window at 3x on top, its change per frame below),
    # so no diff video is made from them and the sheet takes the whole frame as it is
    "sign-shimmer": dict(
        clips=[(P + "/erosmax-wobble-joins/clips/e6.sharp.mp4", "onepass6-s44", "one pass, 6 forwards, export with the sharpen"),
               (P + "/erosmax-wobble-joins/clips/e2p.raw.mp4", "twopass-s44", "two passes 8+3, raw export")],
        diff=False, native=True,
        sheets=[("signwin", (0, 0, 576, 1152), (120, 121, 122),
                 "the task's own window clips, whole frame at 1x: sign text at 3x on top, its change per frame below")]),
}
JOBS.update(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mkmedia-more.json"))) if os.path.exists(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "mkmedia-more.json")) else {})

FF = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-threads", "4"]
ENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-x264-params", "mbtree=0", "-pix_fmt", "yuv420p", "-an"]


def probe(path):
    o = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                                 "stream=width,height,nb_read_packets", "-of", "csv=p=0", path], text=True).strip().split(",")
    return int(o[0]), int(o[1]), int(o[2])


def run(cmd, dst):
    tmp = dst + ".tmp." + dst.rsplit(".", 1)[1]
    subprocess.check_call(cmd + [tmp])
    os.replace(tmp, dst)


def main():
    want = sys.argv[1:] or list(JOBS)
    for fid in want:
        job = JOBS[fid]
        d = os.path.join(OUT, fid)
        os.makedirs(d, exist_ok=True)
        rec = {"diffs": [], "crops": []}
        clips = [tuple(c) for c in job["clips"] if os.path.exists(c[0])]
        for c in job["clips"]:
            if not os.path.exists(c[0]):
                print("MISSING", fid, c[0], flush=True)
        if job.get("diff"):
            for path, short, label in clips:
                dst = os.path.join(d, short + "-diff.mp4")
                if not os.path.exists(dst):
                    vf = ("format=gbrp,tblend=all_mode=difference,"
                          "lutrgb=r='clip(val*8,0,255)':g='clip(val*8,0,255)':b='clip(val*8,0,255)'")
                    run(FF + ["-i", path, "-vf", vf] + ENC, dst)
                rec["diffs"].append((dst, "diff x8, " + label))
                print("diff", dst, flush=True)
        if job.get("diff") and rec["diffs"]:
            # stills of the diff videos, so the change per frame can be read without playing them
            frames = job.get("diffstills", (24, 60, 120))
            dst = os.path.join(d, "diffstills-f%s.png" % "-".join(str(f) for f in frames))
            if not os.path.exists(dst):
                ins, chains = [], []
                for k, (dp, _lab) in enumerate(rec["diffs"]):
                    ins += ["-i", dp]
                    # a diff video's frame n is clip frame n+1 minus frame n (tblend drops the first frame)
                    sel = "+".join("eq(n\\,%d)" % (f - 1) for f in frames)
                    chains.append("[%d:v]select='%s',scale=448:256,pad=iw+8:ih+8:4:4:white,tile=%dx1[r%d]" % (k, sel, len(frames), k))
                n = len(rec["diffs"])
                if n > 1:
                    chains.append("".join("[r%d]" % k for k in range(n)) + "vstack=inputs=%d[o]" % n)
                run(FF + ins + ["-filter_complex", ";".join(chains), "-map", "[o]" if n > 1 else "[r0]", "-frames:v", "1", "-update", "1"], dst)
            rec["crops"].append((dst, "stills of the diff videos (x8), whole frame at 1/3 size; columns: frames %s; rows top to bottom: %s" % (
                ", ".join(str(f) for f in frames), "; ".join(lab for _p, lab in rec["diffs"]))))
            print("diffstills", dst, flush=True)
        if job.get("full"):
            # the whole frame at 1/3 size, to see what the background does over the clip
            frames = job["full"]
            dst = os.path.join(d, "whole-f%s.png" % "-".join(str(f) for f in frames))
            if not os.path.exists(dst):
                ins, chains = [], []
                for k, (path, short, label) in enumerate(clips):
                    ins += ["-i", path]
                    sel = "+".join("eq(n\\,%d)" % f for f in frames)
                    chains.append("[%d:v]select='%s',scale=448:256,pad=iw+8:ih+8:4:4:white,tile=%dx1[r%d]" % (k, sel, len(frames), k))
                n = len(clips)
                if n > 1:
                    chains.append("".join("[r%d]" % k for k in range(n)) + "vstack=inputs=%d[o]" % n)
                run(FF + ins + ["-filter_complex", ";".join(chains), "-map", "[o]" if n > 1 else "[r0]", "-frames:v", "1", "-update", "1"], dst)
            rec["crops"].append((dst, "whole frame at 1/3 size; columns: frames %s; rows top to bottom: %s" % (
                ", ".join(str(f) for f in frames), "; ".join(c[2] for c in clips))))
            print("whole", dst, flush=True)
        for name, win, frames, what in job.get("sheets", []):
            dst = os.path.join(d, "%s-%s-f%s.png" % ("sheet" if job.get("native") else "crop2x", name, "-".join(str(f) for f in frames)))
            ins, chains, rows = [], [], []
            for i, (path, short, label) in enumerate(clips):
                w, h, n = probe(path)
                fr = [f for f in frames if f < n]
                if len(fr) != len(frames):
                    print("SHORT", fid, path, n, flush=True)
                    continue
                sx, sy = (1.0, 1.0) if job.get("native") else (w / 1344.0, h / 768.0)
                x, y, cw, ch = int(win[0] * sx), int(win[1] * sy), int(win[2] * sx), int(win[3] * sy)
                zoom = 1 if job.get("native") else 2
                sel = "+".join("eq(n\\,%d)" % f for f in fr)
                ins += ["-i", path]
                k = len(rows)
                chains.append("[%d:v]select='%s',crop=%d:%d:%d:%d,scale=%d:%d:flags=neighbor,pad=iw+8:ih+8:4:4:white,tile=%dx1[r%d]"
                              % (k, sel, cw, ch, x, y, win[2] * zoom, win[3] * zoom, len(fr), k))
                rows.append((short, label))
            if not rows:
                continue
            if len(rows) > 1:
                chains.append("".join("[r%d]" % k for k in range(len(rows))) + "vstack=inputs=%d[o]" % len(rows))
                last = "[o]"
            else:
                last = "[r0]"
            if not os.path.exists(dst):
                run(FF + ins + ["-filter_complex", ";".join(chains), "-map", last, "-frames:v", "1", "-update", "1"], dst)
            lab = "%s%s; columns: frames %s; rows top to bottom: %s" % (
                "" if job.get("native") else "2x crops, ", what, ", ".join(str(f) for f in frames), "; ".join(r[1] for r in rows))
            rec["crops"].append((dst, lab))
            print("crop", dst, flush=True)
        with open(os.path.join(d, "made.json.tmp"), "w") as fh:
            json.dump(rec, fh, indent=1)
        os.replace(os.path.join(d, "made.json.tmp"), os.path.join(d, "made.json"))
    print("MKMEDIA DONE", flush=True)


if __name__ == "__main__":
    main()
