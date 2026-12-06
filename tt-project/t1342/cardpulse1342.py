"""Task 1342: the card-pulse table by RULE-CARDPULSE.txt, from pulse.jsonl (pulse1342.py's rows; no clip is read here).

  cardpulse1342.py PULSE.jsonl > table-cardpulse.txt
"""
import json
import sys

CLIPS = (("card", "cpu-card"), ("twin", "dev-card-alloff"), ("twin-rv", "dev-alloff-latents-ref-vae"))
BESIDE = ("dev-card-served", "dev-stream4", "dev-cardfl-alloff", "dev-cardfl-served")
EXPORTS = ("lossless", "mp4", "mp4+sharp")
NAMES = {"text": "sign text", "leaves": "leaves"}
rows = {r["label"]: r for r in map(json.loads, open(sys.argv[1]))}


def pulses(w):
    return w["R22"] >= 1.3 and w["share"] <= 0.05


def verdict(win):
    c, t, v = (rows[f"{label} lossless"][win] for _, label in CLIPS)
    if min(c["still"]) < 0.90 or min(t["still"]) < 0.90:
        return "no verdict (window not still)"
    if c["R22"] >= 1.3 and c["share"] <= 0.05 and c["R22"] >= 0.75 * t["R22"]:
        return "the model's own"
    if pulses(t) and c["R22"] < 1.3:
        return "ours, " + ("in the latents the device made" if v["R22"] >= 1.3 else "the tree's VAE decode")
    return "cannot be decided"


print("pulse at latent-frame starts by RULE-CARDPULSE.txt: first 22 frames, 3 starts (frames 5, 9, 13), 13 plain frames, seed 44")
print("margin: card R22 >= 0.75 x twin R22; a pulse counts from R22 1.3; weak = share > 0.05")
for win in NAMES:
    c, t = rows["cpu-card lossless"][win], rows["dev-card-alloff lossless"][win]
    print(f"verdict, {NAMES[win]} window, lossless frames: {verdict(win)} "
          f"(card {c['R22']:.2f}, twin {t['R22']:.2f}, margin line {0.75 * t['R22']:.2f})")
print()
print(f"{'clip':28s} {'export':10s} {'window':9s}   R22      L  plain  share  still")
for short, label in CLIPS + tuple((b, b) for b in BESIDE):
    for exp in EXPORTS:
        for win in NAMES:
            w = rows[f"{label} {exp}"][win]
            name = label if short == label else f"{short} = {label}"
            mark = " weak" if w["R22"] >= 1.3 and w["share"] > 0.05 else ""
            print(f"{name:28s} {exp:10s} {NAMES[win]:9s}  {w['R22']:5.2f}  {w['L']:5.3f}  {w['plain']:5.3f}  {w['share']:5.3f}  "
                  f"{'yes' if min(w['still']) >= 0.90 else 'NO'}{mark}")
print()
for win in NAMES:
    print(f"s[t], {NAMES[win]} window, lossless frames (* = a latent-frame start; frames 17, 18 = the next chunk's start)")
    print("frame    card   twin  twin-rv")
    s = [rows[f"{label} lossless"][win]["s"] for _, label in CLIPS]
    for t in range(1, 22):
        print(f"{t:3d}{'*' if t in (5, 9, 13) else ' '}   " + "  ".join(f"{x[t - 1]:5.2f}" for x in s))
    print()
