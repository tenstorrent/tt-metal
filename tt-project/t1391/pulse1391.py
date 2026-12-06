#!/usr/bin/env python3
"""Task 1391: the ErosMax sign-text pulse on task 1380's text-only 8+3 clips beside its tree-request clips (same noise).

The rule is /home/smarton/fasth3/private/erosmax-pulse-filter/RULE-TEXTONLY-PULSE.txt (written before any number).
  rows   ROWS.jsonl             read the six lossless clips: seeds1360.py `measure` (RULE-SEEDS / RULE-FILTER measure) on
                                both windows, pulse1342.py `rule` beside it as the cross-check, the noise fields of the json
  table  ROWS.jsonl [FIRST.txt [FIRST1380_DIR]]   the table and the rule's reading; FIRST.txt = first.py's lines on the
                                y4m wraps of the same frames, FIRST1380_DIR = task 1380's first/ folder (x264 export)
  crops  OUT.png                seed 44, sign-text window at 4x, frames 71..78, tree above text-only, and |d| x 8 beside
Read only: nothing is written beside the clips. numpy; PIL only for crops. Run with python -I through fasth3-cpu.
"""
import json
import os
import re
import sys

import numpy as np

T = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [T + "/t1360", T + "/t1342"]
import pulse1342  # noqa: E402
import seeds1360  # noqa: E402

SRC = "/home/smarton/fasth3/data/t1380/out/srv/srv-ex4-10-%s-s%d"
ARMS, SEEDS, WINDOWS = ("tree", "text"), (42, 43, 44), seeds1360.WINDOWS
W, H, NF = seeds1360.W0, seeds1360.H0, seeds1360.NF
NOISE = ("noise_sha256", "lowres_noise_sha256")
SHOW = range(71, 79)        # latent-frame starts at 73 (phase 5) and 77 (phase 9)


def rows(out):
    with open(out, "w") as f:
        for seed in SEEDS:
            for arm in ARMS:
                base = SRC % (arm, seed)
                y = seeds1360.load_y(base + ".yuv", W, H)
                assert y is not None and y.shape == (NF, H, W), (base, None if y is None else y.shape)
                meta = json.load(open(base + ".json"))
                rec = {"arm": arm, "seed": seed, "path": base + ".yuv", "bytes": os.path.getsize(base + ".yuv"),
                       "noise": {k: meta.get(k) for k in NOISE}}
                for name, (a, b, q) in WINDOWS.items():
                    m = seeds1360.measure(y, a, b, q)
                    s = seeds1360.series(np.asarray(y[:, b:b + q, a:a + q]))
                    x = pulse1342.rule(s)
                    m["x1342"] = {"Rrule": x["Rrule"], "L": x["L"], "plain": x["plain"], "starts": x["starts"]}
                    m["s71_78"] = [round(float(s[t]), 3) for t in SHOW]
                    rec[name] = m
                f.write(json.dumps(rec) + "\n")
                print(arm, seed, " ".join(f"{k} R {rec[k]['R']:.2f} P {rec[k]['P']:.3f} F {rec[k]['F']:.3f}" for k in WINDOWS), flush=True)


def word(rt, rx):
    if rx < 1.3:
        return "gone" if rt >= 1.3 else "none in either"
    if abs(rx - rt) <= 0.1:
        return "unchanged"
    return "lower" if rx < rt else "higher"


def first_lines(path):
    """first.py lines keyed by (arm, seed): static text, static leaves."""
    got = {}
    for line in open(path):
        m = re.search(r"srv-ex4-10-(tree|text)-s(\d+)\S*\s.*static text ([\d.]+) leaves ([\d.]+)", line)
        if m:
            got[m.group(1), int(m.group(2))] = (float(m.group(3)), float(m.group(4)))
    return got


def table(path, first=None, first1380=None):
    recs = {(r["arm"], r["seed"]): r for r in map(json.loads, open(path))}
    assert len(recs) == 6, sorted(recs)
    fl = first_lines(first) if first else {}
    old = {}
    if first1380:
        for arm in ARMS:
            for seed in SEEDS:
                p = f"{first1380}/srv-ex4-10-{arm}-s{seed}-raw.txt"
                if os.path.exists(p):
                    old.update(first_lines(p))
    same = {s: all(recs["tree", s]["noise"][k] and recs["tree", s]["noise"][k] == recs["text", s]["noise"][k] for k in NOISE) for s in SEEDS}
    print("same noise per seed (noise_sha256 and lowres_noise_sha256 equal, tree against text-only): "
          + ", ".join(f"s{s} {'yes' if same[s] else 'NO'}" for s in SEEDS))
    gap = max(abs(recs[k][w]["R"] - recs[k][w]["x1342"]["Rrule"]) for k in recs for w in WINDOWS)
    print(f"cross-check: largest |R(seeds1360.py) - Rrule(pulse1342.py)| over the 12 rows = {gap:.4f} (line: 0.01)")
    print()
    means, words, gone, nstill = {}, {}, [], {}
    for w, title in (("text", "sign text (1150,300,192)"), ("leaves", "leaves (0,270,192)")):
        print(f"{title}: stored Y, frames after 24; R = L / plain, pulse there from 1.3; P = L - plain (grey levels)")
        print(f"{'seed':5s} {'arm':10s} {'R':>5s} {'P':>6s} {'L':>6s} {'plain':>6s} {'F':>6s} {'detail':>6s} still(133,242)  "
              f"{'first.py static':>15s} {'(1380 x264)':>11s}  cell")
        acc = {a: [] for a in ARMS}
        nstill[w] = 0
        for seed in SEEDS:
            ok = all(recs[a, seed][w]["still"] for a in ARMS)
            nstill[w] += ok
            cw = word(recs["tree", seed][w]["R"], recs["text", seed][w]["R"])
            if not same[seed] and cw in ("unchanged", "lower", "higher"):
                cw = "not same noise: no word"
            if not ok:
                cw = "pair left out: " + " and ".join(("tree" if a == "tree" else "text-only") for a in ARMS if not recs[a, seed][w]["still"]) + " clip NOT STILL"
            else:
                gone.append(recs["text", seed][w]["R"] < 1.3)
            for arm in ARMS:
                m = recs[arm, seed][w]
                i = 0 if w == "text" else 1
                f1 = f"{fl[arm, seed][i]:.2f}" if (arm, seed) in fl else "-"
                f0 = f"{old[arm, seed][i]:.2f}" if (arm, seed) in old else "-"
                if ok:
                    acc[arm].append([m["R"], m["P"], m["L"], m["plain"], m["F"], m["detail"],
                                     fl[arm, seed][i] if (arm, seed) in fl else np.nan, old[arm, seed][i] if (arm, seed) in old else np.nan])
                print(f"{seed:<5d} {'tree' if arm == 'tree' else 'text-only':10s} {m['R']:5.2f} {m['P']:6.3f} {m['L']:6.3f} {m['plain']:6.3f} "
                      f"{m['F']:6.3f} {m['detail']:6.2f} {m['c133']:.2f} {m['c242']:.2f} {'yes' if m['still'] else 'NO ':3s}  "
                      f"{f1:>15s} {f0:>11s}  {cw if arm == 'text' else ''}")
        mm = {a: np.mean(acc[a], 0) if acc[a] else np.full(8, np.nan) for a in ARMS}
        means[w] = mm
        for arm in ARMS:
            v = mm[arm]
            print(f"{'mean':5s} {'tree' if arm == 'tree' else 'text-only':10s} {v[0]:5.2f} {v[1]:6.3f} {v[2]:6.3f} {v[3]:6.3f} {v[4]:6.3f} {v[5]:6.2f} "
                  f"{'(' + str(len(acc[arm])) + ' still pairs)':19s}  {v[6]:15.2f} {v[7]:11.2f}  the rule's mean: pairs still on both clips")
        for arm in ARMS:      # beside the rule: all three seeds whatever the still check says (drift counts as flicker here)
            v = np.mean([[recs[arm, s][w][k] for k in ("R", "P", "L", "plain", "F", "detail")] for s in SEEDS], 0)
            i = 0 if w == "text" else 1
            f1 = np.mean([fl[arm, s][i] for s in SEEDS]) if all((arm, s) in fl for s in SEEDS) else np.nan
            f0 = np.mean([old[arm, s][i] for s in SEEDS]) if all((arm, s) in old for s in SEEDS) else np.nan
            n = sum(not recs[arm, s][w]["still"] for s in SEEDS)
            print(f"{'all 3':5s} {'tree' if arm == 'tree' else 'text-only':10s} {v[0]:5.2f} {v[1]:6.3f} {v[2]:6.3f} {v[3]:6.3f} {v[4]:6.3f} {v[5]:6.2f} "
                  f"{'(' + str(n) + ' not still)':19s}  {f1:15.2f} {f0:11.2f}  beside the rule: plain mean of the 3 seeds"
                  + ("; R and P here mix drift with the pulse" if n else ""))
        for arm in ARMS:      # beside the rule: one arm alone, every seed whose own window is still (no pairing)
            own = [s for s in SEEDS if recs[arm, s][w]["still"]]
            if own:
                v = np.mean([[recs[arm, s][w][k] for k in ("R", "P", "L", "plain", "F", "detail")] for s in own], 0)
                f1 = np.mean([fl[arm, s][0 if w == "text" else 1] for s in own]) if all((arm, s) in fl for s in own) else np.nan
                print(f"{'alone':5s} {'tree' if arm == 'tree' else 'text-only':10s} {v[0]:5.2f} {v[1]:6.3f} {v[2]:6.3f} {v[3]:6.3f} {v[4]:6.3f} {v[5]:6.2f} "
                      f"{'(own still: ' + ','.join(map(str, own)) + ')':19s}  {f1:15.2f}              beside the rule: this arm's still clips, unpaired")
        if nstill[w] >= 2:
            d = mm["text"][0] - mm["tree"][0]
            words[w] = "UNCHANGED" if abs(d) <= 0.1 else ("LOWER (still present)" if d < 0 else "HIGHER")
            print(f"three-seed mean R: tree {mm['tree'][0]:.2f}, text-only {mm['text'][0]:.2f}, difference {d:+.2f} -> {words[w]}"
                  f"; mean P {mm['tree'][1]:.3f} -> {mm['text'][1]:.3f} ({100 * (mm['text'][1] / mm['tree'][1] - 1):+.0f}%)"
                  f"; mean F {mm['tree'][4]:.3f} -> {mm['text'][4]:.3f} ({100 * (mm['text'][4] / mm['tree'][4] - 1):+.0f}%)")
        else:
            words[w] = "no word (fewer than 2 still pairs)"
            print("fewer than 2 pairs still on both clips: the rule gives no three-seed word on this window")
        print()
    if gone and all(gone) and min(nstill.values()) >= 2:
        reading = "PULSE GONE"
    else:
        reading = words["text"]
    print(f"the rule's reading (RULE-TEXTONLY-PULSE.txt): {reading}; cells with text-only R under 1.3: {sum(gone)} of {len(gone)} still cells; "
          f"sign text {words['text']}, leaves {words['leaves']}")
    print()
    print("s[t] on the sign text, seed 44, frames 71..78 (latent-frame starts at 73 and 77):")
    for arm in ARMS:
        print(f"  {'tree' if arm == 'tree' else 'text-only':10s} " + " ".join(f"{v:5.2f}" for v in recs[arm, 44]["text"]["s71_78"]))
    print("mean s by phase t mod 17 (0..16), sign text, three-seed mean (latent-frame starts: 5, 9, 13; chunk join: 0, 1, 3):")
    for arm in ARMS:
        ph = np.mean([recs[arm, s]["text"]["phase"] for s in SEEDS], 0)
        print(f"  {'tree' if arm == 'tree' else 'text-only':10s} " + " ".join(f"{v:5.2f}" for v in ph))


def crops(out):
    from PIL import Image, ImageDraw
    a, b, q = WINDOWS["text"]
    k, pad, top = 4, 6, 18
    n = len(SHOW)
    cw = q * k
    img = Image.new("L", (n * (cw + pad) + pad, top + 4 * (cw + pad)), 0)
    dr = ImageDraw.Draw(img)
    for r, arm in enumerate(ARMS):
        y = seeds1360.load_y(SRC % (arm, 44) + ".yuv", W, H)
        for c, t in enumerate(SHOW):
            win = np.asarray(y[t, b:b + q, a:a + q])
            prev = np.asarray(y[t - 1, b:b + q, a:a + q]).astype(np.float32)
            d = win.astype(np.float32) - prev
            d = np.clip(np.abs(d - d.mean()) * 8, 0, 255).astype(np.uint8)
            x0 = pad + c * (cw + pad)
            for rr, im in ((r, win), (2 + r, d)):
                img.paste(Image.fromarray(im).resize((cw, cw), Image.NEAREST), (x0, top + rr * (cw + pad)))
            if r == 0:
                dr.text((x0 + 4, 3), f"frame {t}" + ("  LATENT-FRAME START" if t % 17 in seeds1360.LATENT else ""), fill=255)
    for rr, lab in enumerate(("tree request, seed 44", "text-only, seed 44", "tree: |frame t - frame t-1| x 8", "text-only: |frame t - frame t-1| x 8")):
        dr.text((pad + 4, top + rr * (cw + pad) + 4), lab, fill=255)
    img.save(out)
    print(out, img.size)


if __name__ == "__main__":
    {"rows": rows, "table": table, "crops": crops}[sys.argv[1]](*sys.argv[2:])
