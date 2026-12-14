# t1818 reader (local, CPU, light): the rows of drive1818.py (per-frame levels and the sharpness read, written by the
# driver from the raw frames) and its look frames -> the rule's verdict per seed and arm, the table, one grid page.
# Rule: tt-project/t1818/RULE-carry.txt (commit 4df567f50f9f, before any clip).
# 'reference held' is read by the look: held.json beside this file ({"e": {"42": [true, "why"], ...}, "w": {...}}).
# Use: fasth3-cpu python read1818.py <out/carry-lx> <out/twolevel-lx/a of task 1810> <in-novel>
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

OUT, A1810, IN = (Path(p) for p in sys.argv[1:4])
SEEDS = (42, 43, 44)
ARMS = ("e", "w")
NAME = {"a": "4-step file, strength 1.0, 4 forwards (task 1810)", "e": "8-step file, 8 forwards",
        "w": "4-step file, strength 0.7, 4 forwards"}
LOOK = (0, 8, 24, 60, 120, 180, 235)
KEYS = ("cond_anchor", "sheet", "video", "audio")
M = 16
LUMA = "luma lines are read on raw clips; the serving host corrects them for users"


def rows(path):
    out = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get("kind") == "clip":
                out[int(r["seed"])] = r
    return out


def picture_level(path):
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    y = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    return float(y[M:-M, M:-M].mean(dtype=np.float64))


def main():
    pic = picture_level(IN / "first.png")
    ref = rows(A1810 / "results.jsonl")
    got = {a: rows(OUT / a / "results.jsonl") for a in ARMS}
    sharp_a = json.loads((OUT / "sharp-a.json").read_text()) if (OUT / "sharp-a.json").is_file() else {}
    held_p = Path(__file__).with_name("held.json")
    held = json.loads(held_p.read_text()) if held_p.is_file() else {}
    res = {"picture_level": round(pic, 3), "arms": {}, "a": {}}
    md = [LUMA, "", f"start picture level {pic:.1f}; arm (a) = task 1810's clips (4-step file at strength 1.0)", "",
          "| seed | arm | middle (f60-180) | middle - picture | f8 | f24 | f120 | last | level kept | reference held | "
          "sharp f24 (of a) | sharp f120 (of a) | soft | carried | noise = arm (a)'s |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in SEEDS:
        if s in ref:
            lv = np.asarray(ref[s]["level"], dtype=np.float64)
            res["a"][s] = {"middle": round(float(lv[60:181].mean()), 2), "curve": [round(float(v), 1) for v in lv[::8]],
                           "levels_at": {f: round(float(lv[f]), 2) for f in (0, 8, 24, 60, 120, 180, 235, len(lv) - 1)},
                           "sharp": sharp_a.get(str(s))}
            at = res["a"][s]["levels_at"]
            sa = sharp_a.get(str(s)) or {}
            md.append(f"| {s} | a | {res['a'][s]['middle']:.1f} | {res['a'][s]['middle'] - pic:+.1f} | {at[8] - pic:+.1f} | "
                      f"{at[24] - pic:+.1f} | {at[120] - pic:+.1f} | {at[len(lv) - 1] - pic:+.1f} | "
                      f"{'yes' if abs(res['a'][s]['middle'] - pic) <= 20 else 'no'} | (task 1810: cat in clip) | "
                      f"{(sa.get('24') or {}).get('S', float('nan')):.3f} | {(sa.get('120') or {}).get('S', float('nan')):.3f} | | | |")
        for a in ARMS:
            r = got[a].get(s)
            e = res["arms"].setdefault(a, {})
            if r is None or not r.get("level"):
                e[s] = None
                md.append(f"| {s} | {a} | missing {'(' + str(r.get('error'))[:60] + ')' if r else ''} | | | | | | | | | | | | |")
                continue
            lv = np.asarray(r["level"], dtype=np.float64)
            mid = float(lv[60:181].mean())
            same = {k: (r["noise"].get(k) == ref[s]["noise"].get(k)) for k in KEYS} if s in ref else {}
            noise_ok = bool(same) and all(same.values())
            kept = abs(mid - pic) <= 20
            sh, ratio = r.get("sharp") or {}, {}
            for f in ("24", "120"):
                sa = ((sharp_a.get(str(s)) or {}).get(f) or {}).get("S")
                ratio[f] = round(sh[f]["S"] / sa, 3) if sa and f in sh else None
            soft = any(v is not None and v < 0.80 for v in ratio.values())
            h = (held.get(a) or {}).get(str(s))
            carried = (kept and bool(h[0])) if h else None
            e[s] = {"middle": round(mid, 2), "d": round(mid - pic, 2), "level_kept": kept, "held": h, "carried": carried,
                    "soft": soft, "sharp": sh, "sharp_ratio_of_a": ratio, "noise_equal_a": same, "judged": noise_ok,
                    "levels_at": {f: round(float(lv[f]), 2) for f in (0, 8, 24, 60, 120, 180, 235, len(lv) - 1)},
                    "curve": [round(float(v), 1) for v in lv[::8]], "seq": r.get("seq"), "forwards": r.get("forwards"),
                    "frames": r.get("frames"), "grid": r.get("grid") or r.get("sigmas")}
            at = e[s]["levels_at"]
            fr = lambda f: f"{sh[f]['S']:.3f} ({ratio[f]:.2f})" if f in sh and ratio[f] is not None else "?"
            md.append(f"| {s} | {a} | {mid:.1f} | {mid - pic:+.1f} | {at[8] - pic:+.1f} | {at[24] - pic:+.1f} | {at[120] - pic:+.1f} | "
                      f"{at[len(lv) - 1] - pic:+.1f} | {'yes' if kept else 'no'} | {('yes' if h[0] else 'no') if h else 'not read yet'} | "
                      f"{fr('24')} | {fr('120')} | {'yes' if soft else 'no'} | "
                      f"{('yes' if carried else 'no') if carried is not None else '?'} | {'yes' if noise_ok else 'NO ' + str(same)} |")
    md.append("")
    for a in ARMS:
        es = [e for e in res["arms"].get(a, {}).values() if e and e["judged"]]
        k = {n: sum(1 for e in es if e[n]) for n in ("level_kept", "carried", "soft")}
        k["held"] = sum(1 for e in es if e["held"] and e["held"][0])
        res["arms"][a]["count"] = dict(k, judged=len(es))
        if len(es) == 3 and k["carried"] == 3:
            v = "carries the level" + (": a candidate fix" if k["soft"] == 0 else " but soft: not a fix")
        else:
            v = "does not carry the level" if len(es) == 3 else f"only {len(es)} of 3 clips judged"
        res["arms"][a]["verdict"] = v
        md.append(f"arm {a} ({NAME[a]}): level kept {k['level_kept']} of 3, reference held {k['held']} of 3, carried "
                  f"{k['carried']} of 3, soft {k['soft']} of 3 (judged {len(es)}): {v}")
    md += ["", "luma curve, every 8th frame (levels; " + LUMA + "):"]
    for s in SEEDS:
        if s in res["a"]:
            md.append(f"- s{s} a: " + " ".join(f"{v:.0f}" for v in res["a"][s]["curve"]))
        for a in ARMS:
            if res["arms"].get(a, {}).get(s):
                md.append(f"- s{s} {a}: " + " ".join(f"{v:.0f}" for v in res["arms"][a][s]["curve"]))
    rd = OUT / "read"
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "rows.json").write_text(json.dumps(res, indent=1))
    (rd / "rows.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    # one page: per seed a row of arm (a), arm e, arm w: the start picture and the look frames
    tw_, th = 336, 192
    src = {"a": A1810, "e": OUT / "e", "w": OUT / "w"}
    page = Image.new("RGB", (tw_ * (len(LOOK) + 1), (th + 18) * len(SEEDS) * 3 + th + 18), (24, 24, 24))
    dr = ImageDraw.Draw(page)
    page.paste(Image.open(IN / "sheet.png").convert("RGB").resize((tw_, th), Image.BILINEAR), (0, 18))
    dr.text((4, 3), "reference sheet", fill=(255, 255, 255))
    dr.text((tw_ + 8, 3), LUMA + ". columns: start picture, frames " + ", ".join(str(f) for f in LOOK), fill=(255, 255, 255))
    y0 = th + 18
    first = Image.open(IN / "first.png").convert("RGB").resize((tw_, th), Image.BILINEAR)
    for s in SEEDS:
        for a in ("a", "e", "w"):
            e = res["a"].get(s) if a == "a" else res["arms"].get(a, {}).get(s)
            lab = f"s{s} ({a}: {NAME[a][:24]}) picture {pic:.0f}" + (f", middle {e['middle']:.0f}" if e else ", missing")
            dr.text((4, y0 + 3), lab, fill=(255, 255, 255))
            page.paste(first, (0, y0 + 18))
            for i, f in enumerate(LOOK):
                p = src[a] / f"s{s}" / f"look-f{f:03d}.jpg"
                if p.is_file():
                    page.paste(Image.open(p).convert("RGB").resize((tw_, th), Image.BILINEAR), (tw_ * (i + 1), y0 + 18))
                    if e:
                        dr.text((tw_ * (i + 1) + 4, y0 + 3), f"f{f}: {e['levels_at'][f]:.0f}", fill=(255, 255, 255))
            y0 += th + 18
    page.save(rd / "carry-lx-grid.jpg", quality=88)
    print("wrote", rd / "rows.md", rd / "rows.json", rd / "carry-lx-grid.jpg")


main()
