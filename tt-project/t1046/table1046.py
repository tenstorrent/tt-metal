"""t1046: the numbers of the base-6s-keyframe cell, from the records of its out folder, in the layout of the cell
blocks of /home/smarton/fasth3/private/t927-stepcache/VERDICT.txt, and the rule of NOTES.md clause by clause.

  python3 -I table1046.py <out folder> [<pick.json>]   -> the block on stdout, <out folder>/pick.json (the pairs to look at)

Reads: vb/<tag>.log (fasth3-score's `VB {json}` line), m/<tag>.json (t1013/measure1013.py), bg.jsonl
(t990/bgstab.py), lpips.txt (t927/lpips927.py), firstpass.txt (t927/post927.sh), gen_<tag>.json (drive1046.py),
gate.txt (t932/gate932.py). Arms: `off` (MINIMAX_H3_STEP_CACHE=0) and `on` (0.06276). A missing record is named,
never guessed. The look at the pairs is not in here: the clause is printed as open.
"""
import json
import math
import os
import re
import statistics as st
import sys
from pathlib import Path

O = Path(sys.argv[1])
ARM = os.environ.get("T1046_ARM", "on")  # the cache arm's name in the file names
PICK = Path(sys.argv[2]) if len(sys.argv) > 2 else O / "pick.json"
SCENE = {"cam1": "pan", "cam2": "tracking"}
CAM_MIN, MASK_MIN, SHARE_MIN = 0.5, 0.05, 0.15  # the background sheet's own bounds (t990/sheet990.py)


def vb(tag):
    rows = [l for l in (O / "vb" / f"{tag}.log").read_text(errors="replace").splitlines() if l.startswith("VB ")]
    return json.loads(rows[-1][3:])


def js(path):
    return json.loads(path.read_text())


def mean_se(x):
    return st.mean(x), (st.stdev(x) / math.sqrt(len(x)) if len(x) > 1 else 0.0)


missing = []
pairs = []
for off in sorted(O.glob("*_off.mp4")):
    label = off.name[: -len("_off.mp4")]
    m = re.fullmatch(r"(\w+?)_(cam\d)_s(\d+)", label)
    if not m or not (O / f"{label}_{ARM}.mp4").exists():
        missing.append(f"{label}: no {ARM} clip")
        continue
    p = {"label": label, "cam": m.group(2), "seed": int(m.group(3))}
    try:
        a, b = vb(f"{label}_off"), vb(f"{label}_{ARM}")
        for k, d in (("img", "imaging_quality"), ("subj", "subject_consistency"), ("bg", "background_consistency")):
            p[k + "_off"], p[k + "_on"], p["d_" + k] = a[d], b[d], b[d] - a[d]
        a, b = js(O / "m" / f"{label}_off.json"), js(O / "m" / f"{label}_{ARM}.json")
        p["sharp"] = 100 * (b["sharp_mean"] / a["sharp_mean"] - 1)
        p["audio"] = {k: (a[k], b[k]) for k in ("lufs", "true_peak_db", "clipped", "audio_s")}
        p["gen"] = (js(O / f"gen_{label}_off.json"), js(O / f"gen_{label}_{ARM}.json"))
    except (FileNotFoundError, IndexError, KeyError) as e:
        missing.append(f"{label}: {type(e).__name__} {e}")
        continue
    pairs.append(p)
pairs.sort(key=lambda p: (p["cam"], p["seed"]))
by = {p["label"]: p for p in pairs}
for line in (O / "bg.jsonl").read_text().splitlines() if (O / "bg.jsonl").exists() else []:
    r = json.loads(line)
    if r["label"] in by:
        by[r["label"]]["bgrow"] = r
for line in (O / "lpips.txt").read_text().splitlines() if (O / "lpips.txt").exists() else []:
    w = line.split()
    if len(w) == 4 and w[0] == "LPIPS" and w[1] in by and w[2] == ARM:
        by[w[1]]["lpips"] = float(w[3])
flat = {}
for line in (O / "firstpass.txt").read_text().splitlines() if (O / "firstpass.txt").exists() else []:
    w = line.split()
    flat[(w[0], w[1])] = dict(x.split("=", 1) for x in w[2:])
if not pairs:
    sys.exit(f"no scored pairs in {O}: {missing}")

out = []
P = out.append
n = len(pairs)
P(f"6 s, START-FRAME (IMAGE) JOBS, CAMERA PROMPTS, {n} pairs ({O})")
P("  Per pair: imaging delta | sharpness | swim ratio (own mask)")
for cam in sorted(SCENE):
    rows = [p for p in pairs if p["cam"] == cam]
    P(f"  {cam} ({SCENE[cam]}), seeds {','.join(str(p['seed']) for p in rows)}:")
    cells = [f"{p['d_img']:+.4f} {p['sharp']:+.1f}% " + (f"{p['bgrow']['ratio_own']:.2f}" if p.get("bgrow", {}).get("ratio_own") is not None else "n/a") for p in rows]
    for i in range(0, len(cells), 5):
        P("    " + " | ".join(cells[i : i + 5]))
d = [p["d_img"] for p in pairs]
mu, se = mean_se(d)
worst = sorted(pairs, key=lambda p: p["d_img"])
P(f"  All {n}: imaging mean {mu:+.4f} (SE {se:.4f}), median {st.median(d):+.4f}, worst {min(d):+.4f}, best {max(d):+.4f}; lower on "
  f"{sum(x < 0 for x in d)}, by 0.010 or more on {sum(x <= -0.010 for x in d)}. Off's own seed-to-seed SD is {st.stdev([p['img_off'] for p in pairs]):.3f}.")
P(f"    Off mean {st.mean(p['img_off'] for p in pairs):.4f} -> on {st.mean(p['img_on'] for p in pairs):.4f}.")
gate = [l for l in (O / "gate.txt").read_text().splitlines() if l.startswith("GATE")] if (O / "gate.txt").exists() else []
P(f"    Gate (gate932.py): {gate[-1] if gate else 'no gate.txt'}")
s = [p["sharp"] for p in pairs]
P(f"    Sharpness (Laplacian variance at 672x384): mean {st.mean(s):+.1f}%, median {st.median(s):+.1f}%, worst {min(s):+.1f}%; softer on "
  f"{sum(x < 0 for x in s)} of {n}, by over 2% on {sum(x < -2 for x in s)}, by over 5% on {sum(x < -5 for x in s)}.")
scene = {}
for cam in sorted(SCENE):
    rows = [p for p in pairs if p["cam"] == cam]
    x = [p["d_img"] for p in rows]
    m1, s1 = mean_se(x)
    sh = [p["sharp"] for p in rows]
    scene[cam] = m1
    cams = [(p["bgrow"]["dense"]["cam_px"], p["bgrow"]["arm"]["cam_px"]) for p in rows if p.get("bgrow", {}).get("valid")]
    speed = f" Camera speed on against off: {100 * (st.mean(c[1] for c in cams) / st.mean(c[0] for c in cams) - 1):+.1f}%." if cams else ""
    P(f"  {SCENE[cam].capitalize()} ({len(rows)}): imaging {m1:+.4f} (SE {s1:.4f}), median {st.median(x):+.4f}, worst {min(x):+.4f}, lower on {sum(v < 0 for v in x)}, "
      f"by 0.010 or more on {sum(v <= -0.010 for v in x)}; sharpness {st.mean(sh):+.1f}%, softer on {sum(v < 0 for v in sh)}, by over 2% on {sum(v < -2 for v in sh)}.{speed}")
w3 = worst[:3]
med = min(pairs, key=lambda p: abs(p["d_img"] - st.median(d)))
soft = sorted(pairs, key=lambda p: p["sharp"])[:2]
typical = []
for cam in sorted(SCENE):  # one typical pair a prompt: nearest its prompt's median, not one of the worst three
    rows = [p for p in pairs if p["cam"] == cam and p not in w3]
    if rows:
        m1 = st.median(p["d_img"] for p in pairs if p["cam"] == cam)
        typical.append(min(rows, key=lambda p: abs(p["d_img"] - m1)))
name = lambda p: f"{p['cam']}_s{p['seed']}"  # noqa: E731
P("  Worst three: " + ", ".join(f"{name(p)} ({p['img_off']:.4f}->{p['img_on']:.4f}, {p['d_img']:+.4f}, sharpness {p['sharp']:+.1f}%)" for p in w3)
  + f". Median pair {name(med)}, best {name(worst[-1])}. Softest two by sharpness: " + ", ".join(f"{name(p)} ({p['sharp']:+.1f}%)" for p in soft)
  + ". Typical pairs (nearest each prompt's median): " + ", ".join(f"{name(p)} ({p['d_img']:+.4f})" for p in typical) + ".")

# background, by the sheet's pair and cell rule (t990/sheet990.py)
bgp = [p for p in pairs if p.get("bgrow", {}).get("valid")]
cvs = []
for cam in sorted(SCENE):
    x = [p["bgrow"]["dense"]["swim_mean"] for p in bgp if p["cam"] == cam]
    if len(x) >= 2:
        cvs.append(st.stdev(x) / st.mean(x))
flagged, counted = [], []
if bgp and cvs:
    cv = st.mean(cvs)
    for p in bgp:
        r = p["bgrow"]
        dn, ar = r["dense"], r["arm"]
        own = ar.get("own") if r.get("ratio_own") is not None else None
        ratio = r["ratio_own"] if own else r["ratio_mean"]
        lo, hi = sorted((dn["cam_px"], (own or ar)["cam_px"]))
        if not (lo >= CAM_MIN and dn["mask_frac"] >= MASK_MIN and hi <= 3 * max(lo, 1e-6)):
            continue
        sfd, sfa = dn.get("static_frac"), ar.get("static_frac")
        drop = bool(sfd and sfd >= SHARE_MIN and sfa is not None and sfa < 0.7 * sfd)
        counted.append((p, ratio))
        if ratio - 1 > 2 * cv or drop:
            flagged.append((p, ratio, sfd, sfa, drop))
    ratios = [r for _, r in counted]
    line = 1 + 2 * cv / math.sqrt(len(ratios)) if ratios else float("nan")
    by_cam = {cam: [r for p, r in counted if p["cam"] == cam] for cam in sorted(SCENE)}
    P(f"  Background (own-mask ratio, on over off; {len(counted)} of {len(bgp)} pairs count): median {st.median(ratios):.2f}, mean {st.mean(ratios):.2f}; "
      + ", ".join(f"{SCENE[c]} mean {st.mean(v):.2f}" for c, v in by_cam.items() if v)
      + f". Off's seed-to-seed SD/mean {cv:.2f}; cell line 1 + 2 SD / sqrt(n) = {line:.2f}: the mean is {'OUTSIDE' if st.mean(ratios) > line else 'inside'}."
      + (" Flagged by the pair rule (each needs a look): " + ", ".join(
          f"{name(p)} ({r:.2f}, static share {sfd:.2f}->{sfa:.2f}{', share dropped' if drop else ''})" for p, r, sfd, sfa, drop in flagged) + "." if flagged else " No pair flagged."))
else:
    line = float("nan")
    ratios = []
    P("  Background: no valid rows in bg.jsonl.")
P(f"  Subject consistency {st.mean(p['d_subj'] for p in pairs):+.4f}, background consistency {st.mean(p['d_bg'] for p in pairs):+.4f}."
  + (f" LPIPS mean {st.mean(p['lpips'] for p in pairs if 'lpips' in p):.3f}." if any("lpips" in p for p in pairs) else " LPIPS: no rows."))
psnr = [float(flat[(p["label"], ARM)]["psnr"]) for p in pairs if flat.get((p["label"], ARM), {}).get("psnr", "").replace(".", "").isdigit()]
if psnr:
    P(f"  PSNR against off (first pass): mean {st.mean(psnr):.1f} dB, lowest {min(psnr):.1f} dB.")
au = [p["audio"] for p in pairs]
dl = [a["lufs"][1] - a["lufs"][0] for a in au if None not in a["lufs"]]
fl = [k for k, v in flat.items() if float(v.get("flat", 0) or 0) > 0]
P(f"  Audio, both arms measured on their own: loudness off {min(a['lufs'][0] for a in au):.1f} to {max(a['lufs'][0] for a in au):.1f} LUFS, "
  f"on {min(a['lufs'][1] for a in au):.1f} to {max(a['lufs'][1] for a in au):.1f} LUFS (on minus off {min(dl):+.1f} to {max(dl):+.1f} LU, mean {st.mean(dl):+.1f}); "
  f"true peak at most {max(a['true_peak_db'][0] for a in au):.1f} dB off, {max(a['true_peak_db'][1] for a in au):.1f} dB on; "
  f"clipped samples: off {sum(1 for a in au if a['clipped'][0])} clips, on {sum(1 for a in au if a['clipped'][1])} clips; "
  f"flat factor above 0 on {len(fl)} clips{' (' + ', '.join('_'.join(k) for k in fl) + ')' if fl else ''}. Not listened to.")

# time: steady clips only (the first clip of a process, a mode or the cache in it builds programs)
off = [p["gen"][0] for p in pairs if not p["gen"][0].get("first")]
on = [p["gen"][1] for p in pairs if not p["gen"][1].get("first")]
if off and on:
    wo, wn = [g["wall_s"] for g in off], [g["wall_s"] for g in on]
    reused = [g.get("reused") or 0 for g in on]
    P(f"  Time: off {st.mean(wo):.2f} s ({min(wo):.2f}-{max(wo):.2f}, {len(wo)} steady clips), cache {st.mean(wn):.2f} s ({min(wn):.2f}-{max(wn):.2f}, {len(wn)} steady clips), "
      f"{st.mean(wo) / st.mean(wn):.2f}x, {min(reused)}-{max(reused)} of {len(on[0]['steps'])} steps reused. Left out as first clips: "
      f"{sum(1 for p in pairs if p['gen'][0].get('first'))} off, {sum(1 for p in pairs if p['gen'][1].get('first'))} on.")
    g = min(on, key=lambda g: abs(g["wall_s"] - st.median(wn)))
    k, c, r, steps = g["reused"], g["computed_step_s"], g["reused_step_s"], g["steps"]
    sec = g["sections"]
    rest = sum(v for q, v in sec.items() if q != "denoising")
    P(f"  Reconciled, cache ({g['tag']}): {len(steps) - k} computed x {c:.3f} s + {k} reused x {r:.3f} s = {(len(steps) - k) * c + k * r:.2f} s; steps summed {sum(steps):.2f} s; "
      f"denoise stage {sec['denoising']:.2f} s; + " + ", ".join(f"{q} {v:.2f} s" for q, v in sec.items() if q != "denoising")
      + f" = {sec['denoising'] + rest:.2f} s; clip {g['wall_s']:.2f} s. Not assigned: {g['wall_s'] - sec['denoising'] - rest:.2f} s.")
    g = min(off, key=lambda g: abs(g["wall_s"] - st.median(wo)))
    steps, sec = g["steps"], g["sections"]
    rest = sum(v for q, v in sec.items() if q != "denoising")
    P(f"  Reconciled, off ({g['tag']}): {len(steps)} x {st.median(steps):.3f} s = {len(steps) * st.median(steps):.2f} s; steps summed {sum(steps):.2f} s; denoise stage {sec['denoising']:.2f} s; + "
      + ", ".join(f"{q} {v:.2f} s" for q, v in sec.items() if q != "denoising")
      + f" = {sec['denoising'] + rest:.2f} s; clip {g['wall_s']:.2f} s. Not assigned: {g['wall_s'] - sec['denoising'] - rest:.2f} s.")
else:
    P("  Time: no steady clip in one of the arms.")

# the rule, fixed 04:41 PST 11-30 before any clip existed (NOTES.md)
gate_ok = bool(gate) and gate[-1].startswith("GATE PASS")
a_ = gate_ok
b_ = mu >= -0.005 and all(v > -0.010 for v in scene.values())
c_ = min(d) > -0.010
d_ = bool(ratios) and not st.mean(ratios) > line
P("  RULE (fixed before the clips; NOTES.md):")
P(f"    (a) gate932 PASS: {'yes' if a_ else 'NO'}")
P(f"    (b) imaging mean at or over -0.005 and neither prompt's mean at or under -0.010: {'yes' if b_ else 'NO'} (all {mu:+.4f}; "
  + ", ".join(f"{SCENE[c]} {v:+.4f}" for c, v in scene.items()) + ")")
P(f"    (c) no pair at -0.010 or lower: {'yes' if c_ else 'NO'} (worst {min(d):+.4f}; at or under -0.010: "
  + (", ".join(f"{name(p)} {p['d_img']:+.4f}" for p in worst if p["d_img"] <= -0.010) or "none") + ")")
P(f"    (d) background, cell mean inside off's seed spread: {'yes' if d_ else 'NO'}; flagged pairs to look at: {', '.join(name(f[0]) for f in flagged) or 'none'}")
P("    (e) the look at the worst three and the two softest pairs: open (not in this table)")
P(f"    NUMBERS: {'hold; the look decides' if a_ and b_ and c_ and d_ else 'DO NOT HOLD'}")
if missing:
    P("  MISSING: " + "; ".join(missing))
PICK.write_text(json.dumps({
    "worst3": [p["label"] for p in w3], "typical2": [p["label"] for p in typical], "softest2": [p["label"] for p in soft],
    "flagged": [f[0]["label"] for f in flagged], "median": med["label"], "best": worst[-1]["label"],
    "rows": {p["label"]: {"d_img": round(p["d_img"], 4), "img_off": round(p["img_off"], 4), "img_on": round(p["img_on"], 4), "sharp_pct": round(p["sharp"], 2),
                          "ratio_own": p.get("bgrow", {}).get("ratio_own"), "lpips": p.get("lpips")} for p in pairs},
    "numbers_hold": bool(a_ and b_ and c_ and d_), "clauses": {"a": a_, "b": b_, "c": c_, "d": d_},
}, indent=1))
print("\n".join(out))
