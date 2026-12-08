"""Task 1508: by-eye follow-ups as numbers and stills (outside the rule's R1-R6 measures; for R7).
1) end of clip: mean absolute frame-to-frame change (grey levels, 672x384 luma) of the last 6 steps
   (frames 236..242) against the median step of frames 25..230, per clip: a snap into the last picture reads > 1.
2) stills: frame 120 of S, L3 and ML3 at seed 44, full size, for the rabbit's ears.
Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1508/endsnap1508.py
"""
import subprocess, sys, os, json
import numpy as np

R1 = "/home/smarton/fasth3/private/eros-adapters"
R = R1 + "/round2"
R22 = "/home/smarton/fasth3/private/fast-vs-full"
W, H = 672, 384


def luma(path):
    p = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", path, "-vf", f"scale={W}:{H}", "-pix_fmt", "gray",
                        "-f", "rawvideo", "-"], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, check=True)
    a = np.frombuffer(p.stdout, np.uint8).reshape(-1, H, W).astype(np.float32)
    return a


def clip(arm, s):
    t = {"S": f"{R22}/clips/srv-ex4fl-10-f4-eu-s{s}-raw.mp4", "L": f"{R1}/clips/L-ex4fl-10-f4-eu-s{s}-raw.mp4",
         "L3": f"{R1}/clips/L3-ex4fl-10-f3-eu-s{s}-raw.mp4", "Ls3": f"{R1}/clips/Ls3-ex4fl-10-f3-eu-s{s}-raw.mp4",
         "ML": f"{R}/clips/ML-ex4fl-10-f4-eu-s{s}-raw.mp4", "ML3": f"{R}/clips/ML3-ex4fl-10-f3-eu-s{s}-raw.mp4",
         "2pL3": f"{R}/clips/2pL3-ex4fl-10-f4r3-2e-s{s}-raw.mp4", "2pLs3": f"{R}/clips/2pLs3-ex4fl-10-f4r3-2e-s{s}-raw.mp4"}
    if arm == "L4s":
        a = f"{R}/clips/L4s-ex4fl-10-f4-eu-s{s}-raw.mp4"
        return a if os.path.exists(a) else f"{R1}/clips/Ls-ex4fl-10-f4-eu-s{s}-raw.mp4"
    return t[arm]


out = open(R + "/ENDSNAP.txt", "w")
def say(x):
    print(x); out.write(x + "\n"); out.flush()

say("End of clip, outside the rule's own measures (a help for R7): mean absolute change between neighbouring frames, grey levels on")
say("672x384 luma. 'last6' = largest of the last 6 steps (frames 236..242); 'median' = median step of frames 25..230; ratio = last6 / median.")
say("A ratio well over S's on the same seed means the clip moves faster into the last picture than S does.")
say(f"{'arm':6} {'seed':4} {'frames':6} {'median':>7} {'last6':>7} {'ratio':>6}   last 6 steps")
for arm in ["S", "L", "ML", "L3", "ML3", "Ls3", "2pL3", "2pLs3", "L4s"]:
    for s in (44, 42, 43):
        p = clip(arm, s)
        if not os.path.exists(p):
            say(f"{arm:6} {s:4} missing {p}"); continue
        a = luma(p)
        d = np.abs(a[1:] - a[:-1]).mean(axis=(1, 2))
        med = float(np.median(d[25:230])); last = d[-6:]
        say(f"{arm:6} {s:4} {len(a):6} {med:7.3f} {float(last.max()):7.3f} {float(last.max()) / med:6.2f}   " + " ".join(f"{x:.2f}" for x in last))
out.close()
os.makedirs(R + "/look/stills", exist_ok=True)
for arm in ("S", "L3", "ML3"):
    o = f"{R}/look/stills/{arm}-s44-f120.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", clip(arm, 44), "-vf", "select='eq(n\\,120)'", "-frames:v", "1", o],
                   stdin=subprocess.DEVNULL, check=True)
