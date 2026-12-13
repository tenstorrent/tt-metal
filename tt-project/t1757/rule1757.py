# rule1757.py: Python copy of tt-project/t1712/ruleB1712.sh for a box without ffmpeg; changed: the encode is enc1757.py
# (PyAV, no sound track), first.py and dark.py are their PyAV copies first1757.py and darkc1757.py, the frames dir, work dir
# and the two pictures are arguments, one python process at a time with at most 4 threads (no fasth3-cpu on that box).
# The rule text has the same layout (read unchanged by t1712/tmp/lines2dp.py): <work dir>/measures/<label>.rule.txt,
# appended, one block a clip; errors in <label>.err beside it; encodes in <work dir>/enc/ (an encode that is there is kept).
# Usage: rule1757.py [--pic <start picture>] [--last <last picture>] [--lastpy <lastA1712.py>] <label> <frames dir> <work dir> <clip>...
#   frames are <frames dir>/<clip>.yuv; lastA1712.py (unchanged, cv2) is looked for beside this file, then in ../t1712/.
import argparse, fnmatch, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
T = "/mnt/raid/smarton/fasth3-c21u08"
ap = argparse.ArgumentParser()
ap.add_argument("--pic", default=T + "/in/frames/ex4-first.png")
ap.add_argument("--last", default=T + "/in/frames/ex4-last.png")
ap.add_argument("--lastpy", default=None)
ap.add_argument("label"); ap.add_argument("frames"); ap.add_argument("work"); ap.add_argument("clips", nargs="*")
a = ap.parse_args()
lastpy = a.lastpy or next((p for p in (os.path.join(HERE, "lastA1712.py"), os.path.join(HERE, "..", "t1712", "lastA1712.py"))
                           if os.path.isfile(p)), os.path.join(HERE, "lastA1712.py"))
E, M = os.path.join(a.work, "enc"), os.path.join(a.work, "measures")
os.makedirs(E, exist_ok=True); os.makedirs(M, exist_ok=True)
O, ERR = os.path.join(M, a.label + ".rule.txt"), os.path.join(M, a.label + ".err")
env = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENCV_FFMPEG_THREADS="4")
def full(p):
    return os.path.isfile(p) and os.path.getsize(p) > 0
def run(out, script, *args):
    with open(ERR, "a") as err:
        subprocess.run([sys.executable, "-I", script, *args], stdout=out, stderr=err, env=env)
for c in a.clips:
    y, mp4 = os.path.join(a.frames, c + ".yuv"), os.path.join(E, c + ".mp4")
    if not full(mp4):
        if not full(y):
            print("rule1757: no frames for %s" % c, file=sys.stderr)
            continue
        run(None, os.path.join(HERE, "enc1757.py"), E, y)
    if fnmatch.fnmatchcase(c, "*-t-s[0-9]*"):   # text clips: lines A and B do not apply
        continue
    with open(O, "a") as o:
        def head(s):
            o.write(s + "\n"); o.flush()
        head("== " + c)
        head("-- first.py"); run(o, os.path.join(HERE, "first1757.py"), a.pic, mp4)
        head("-- dark.py"); run(o, os.path.join(HERE, "darkc1757.py"), a.pic, mp4)
        if fnmatch.fnmatchcase(c, "*-e-s[0-9]*"):
            head("-- last frame against the last picture"); run(o, lastpy, a.last, mp4)
os.environ["TZ"] = "America/Los_Angeles"; time.tzset()
with open(O, "a") as o:
    o.write("RULE-END %s %s\n" % (a.label, time.strftime("%H:%M:%S PST")))
print("rule1757: " + O)
