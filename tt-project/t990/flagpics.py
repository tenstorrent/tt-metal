"""t990: one frames picture (dense above the default, 4 frames) for every pair sheet990.py found outside dense's spread.
  flagpics.py   writes <sheet>/img/look.<label>.jpg and prints one line a picture (run with nice -n 19 taskset -c 16-23)"""
import glob, json, os, subprocess, sys
import cv2
D = "/home/smarton/fasth3/data/t990"
S = "/home/smarton/fasth3/private/background-stability"
HERE = os.path.dirname(os.path.abspath(__file__))
t = json.load(open(f"{D}/table.json"))
want = [l for c in t["cells"] for l in (c.get("outside") or [])]
lines = {}
for f in glob.glob(f"{D}/pairs/*.pairs"):
    for line in open(f):
        p = line.split()
        if len(p) == 3:
            lines[p[0]] = p[1:]
for l in want:
    out = f"{S}/img/look.{l}.jpg"
    if l not in lines:
        print("no pair line:", l)
        continue
    if not os.path.exists(out):
        n = int(cv2.VideoCapture(lines[l][0]).get(cv2.CAP_PROP_FRAME_COUNT))
        fr = ",".join(str(int(round(x * (n - 1)))) for x in (0, 1 / 3, 2 / 3, 1))
        subprocess.run([sys.executable, f"{HERE}/frames.py", out, "0.25", fr, f"dense={lines[l][0]}", f"default={lines[l][1]}"], check=False, stdout=subprocess.DEVNULL)
    print(out)
