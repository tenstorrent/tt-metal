"""finish1524.py: task 1524, after the host decode (host1524.py). Text only, no decode, no device.
Reads /home/smarton/fasth3/data/t1524/host/host1524.txt, copies it to ROWS-host.txt, prints the frame-0 numbers and the
case of NOTES.md's decision rule (A: the authors' decoder itself carries the darker latents into frame 0; B: the device
decode loses it; C: the ref2va path's clean rows decode darker), and for case A writes REPLY2-sulphur.txt (the draft with
its {{HOST}} sentence) and result.caseA.json (result.draft.json with the numbers)."""
import os
import re
import shutil
import sys

HERE = os.environ.get("FINISH1524_DIR") or os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("FINISH1524_SRC") or "/home/smarton/fasth3/data/t1524/host/host1524.txt"
S_DEV = {"lxr-fl": -2.94, "lx-fl": -1.13}  # the device's swap decode at frame 0 (NOTES.md, stage table)
NUM = r"([+-]\d+\.\d+)"
lines = open(SRC).read().splitlines()
shutil.copyfile(SRC, os.path.join(HERE, "ROWS-host.txt"))


def frame0(kind, arm):
    """(device, authors', device minus authors') of the last '(kind) arm frame 0' line, or None."""
    pat = re.compile(r"^\(%s\) %s frame 0: the device's frame %s under the picture, the authors' decode of the same "
                     r"latents %s, device minus authors' %s" % (kind, re.escape(arm), NUM, NUM, NUM))
    hit = [m for m in map(pat.match, lines) if m]
    return tuple(float(v) for v in hit[-1].groups()) if hit else None


def row(kind, arm):
    """Frames 0-16 of the authors' decode, or None."""
    pat = re.compile(r"^\(%s\) %s, authors' decode on CPU .*frames 0-16 under the picture: (.*)$" % (kind, re.escape(arm)))
    hit = [m for m in map(pat.match, lines) if m]
    return [float(v) for v in hit[-1].group(1).split()] if hit else None


y, hold, yfl, m = frame0("y", "lxr-fl"), row("hold", "lxr-fl"), frame0("y", "lx-fl"), frame0("m", "lxr-fl")
print("y:lxr-fl  (device, authors', device - authors'):", y, "| authors' frames 0-8:", (row("y", "lxr-fl") or [])[:9])
print("hold:lxr-fl authors' frames 0-8:", (hold or [])[:9])
print("y:lx-fl   (device, authors', device - authors'):", yfl)
print("m:lxr-fl  (device, authors', device - authors'):", m, "(not needed for the case)")
if not (y and hold and yfl):
    print("CASE none yet: a deciding unit has no row (see the job's log for a FAILED line)")
    sys.exit(3)
ya, dev, h0, yf, devf = y[1], y[2], hold[0], yfl[1], yfl[2]
follow = ya - h0
print("split of the device's %.2f on lxr-fl: the VAE's round trip of the still %+.2f, latents 1-6 carried into frame 0 "
      "%+.2f, device decode %+.2f (sum %+.2f)" % (y[0], h0, follow, dev, h0 + follow + dev))
if abs(y[0] - S_DEV["lxr-fl"]) > 0.05 or abs(yfl[0] - S_DEV["lx-fl"]) > 0.05:
    print("WARNING: the device figures differ from the stage table's S (%s)" % S_DEV)
if abs(dev) <= 0.6 and abs(devf) <= 0.6 and h0 >= -1.6 and follow <= -1.0:
    case = "A"
elif dev <= -1.0:
    case = "B"
elif h0 <= -2.0:
    case = "C"
else:
    case = "unclear"
print("CASE", case)
if case != "A":
    print("no reply written: judge by NOTES.md's rule and write REPLY2-sulphur.txt by hand")
    sys.exit(0)
sub = {"YA": "%+.1f" % ya, "DEV": "%+.1f" % dev, "HOLD": "%+.1f" % h0, "FOLLOW": "%+.1f" % follow, "YFL": "%+.1f" % yf,
       "DEVFL": "%+.1f" % devf, "SREF": "%.1f" % y[0]}
sub = {k: v.replace("+", "") if float(v) == 0 else v for k, v in sub.items()}
host = ("The authors' own VAE on CPU shows where that comes from. On the LightX2V references clip (first + last) it "
        "decodes the same latents to {YA} at frame 0 (our device decode {SREF}, so the device's share is {DEV}); the "
        "picture's latent held as a still decodes to {HOLD}; without references the same decode gives {YFL}. So of the "
        "{SREF}: {HOLD} is the VAE's round trip of the picture, {FOLLOW} is what the decoder takes into frame 0 from the "
        "darker latents after it, {DEV} is our device decode.").format(**sub)
text = open(os.path.join(HERE, "REPLY2-sulphur.draft.txt")).read().replace("{{HOST}}", host)
assert "{{" not in text, "a placeholder is left"
open(os.path.join(HERE, "REPLY2-sulphur.txt"), "w").write(text)
print("REPLY2-sulphur.txt written: %d characters (limit 4000)%s" % (len(text), "" if len(text) < 4000 else " TOO LONG"))
draft = os.path.join(HERE, "result.draft.json")
if os.path.exists(draft):
    res = open(draft).read()
    for k, v in sub.items():
        res = res.replace("{{%s}}" % k, v)
    open(os.path.join(HERE, "result.caseA.json"), "w").write(res)
    print("result.caseA.json written (put the reply's note id in place of {{ID}}, then copy it to $TTP_RUN_DIR/result.json)")
