"""Clip list of task 1068: our 4 dense Turbo hedgehog clips of job 703 and Chili's 25 ex4 clips (read only)."""
import glob
import os

OURS = "/home/smarton/fasth3/private/fine-noise/lowres-upscale/clips"
REF = "/home/smarton/chat-run/ref"
CHILI = "/home/smarton/chili-clips"
OUT = "/home/smarton/fasth3/private/fine-noise/size-matched"
SCRATCH = "/home/smarton/fasth3/data/t1068"
ARMS = "/home/smarton/fasth3/data/t1064/arms"


def clips():
    """[(tag, side, mode, attention, path)]; mode is t2v or the image-started kind."""
    out = []
    for f in ("6f", "8f"):
        for s in (42, 43):
            out.append((f"ours-{f}-s{s}", "ours", "t2v", "dense", f"{OURS}/turbo-{f}-1344x768-dense-c4-s{s}.mp4"))
    for p in sorted(glob.glob(f"{REF}/chili-*ex4-t2v-10s_*.mp4")):
        tag = os.path.basename(p)[:-4].replace("-ex4-t2v-10s_", "-s")
        out.append((tag, "chili", "t2v", "not known", p))
    for p in sorted(glob.glob(f"{CHILI}/ex4-*_42.mp4")):
        name = os.path.basename(p)[:-4]
        mode = name.split("-")[1]
        out.append(("chili-" + name.replace("ex4-", "").replace("_42", "-s42"), "chili", mode, "not known", p))
    return out


def calib():
    """Task 1064's lossless control arms (task 1062's control frames): calibration only, not in the comparison."""
    return [(f"ctl-s{s}", "calib", "t2v", "dense", f"{ARMS}/ctl-s{s}.mp4") for s in (42, 43)]


if __name__ == "__main__":
    for c in clips():
        print(*c)
