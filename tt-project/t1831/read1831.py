"""t1831 read (from tt-project/t1818/read1818.py): level rows, sharpness against arm a, noise against arm e, the
rule's counts and the look pages for the 8-step arms of LightX2V + reference sheet + anchored start picture.

  fasth3-cpu python read1831.py <out root> <arm a dir> <task 1818 out dir> <inputs dir> <arm,arm,...>

Reads <out root>/<arm>/results.jsonl, <out root>/sharp-a.json, and held.json / look.json beside this file (the reads
of the frames: {"e6": {"42": [true, "why"], ...}}; look true = clean). Writes <out root>/read/{rows.md, rows.json,
side-<arm>-s<seed>-{1,2}.jpg (arm a | arm e | the arm, half-size frames), full-<arm>-s<seed>.jpg (the arm's frames)}.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

OUT, A, E18, IN = (Path(p) for p in sys.argv[1:5])
ARMS = tuple(sys.argv[5].split(","))
SEEDS = (42, 43, 44)
NAME = {"a": "4-step file, strength 1.0, shifts 12 / 3, 4 forwards (task 1810)",
        "e": "8-step v1.0 file, strength 1.0, shifts 12 / 3 (task 1818)",
        "e6": "8-step v1.0 file, strength 1.0, shifts 6 / 3", "s7": "8-step v1.0 file, strength 0.7, shifts 12 / 3",
        "v11": "8-step v1.1 file, strength 1.0, shifts 12 / 3",
        "ep": "8-step v1.0 file, strength 1.0, shifts 12 / 3, lightx2v-ref sparse values forced"}
SIX = (8, 24, 60, 120, 180, 235)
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


def middle(r):
    return float(np.asarray(r["level"], dtype=np.float64)[60:181].mean())


def pages(arm, s, rd):
    src = {"a": A, "e": E18 / "e", arm: OUT / arm}
    w, h = 512, 293
    for n, frames in enumerate((SIX[:3], SIX[3:]), 1):
        page = Image.new("RGB", (w * 3, h * 3), (24, 24, 24))
        for r_, f in enumerate(frames):
            for c, (name, root) in enumerate(src.items()):
                p = root / f"s{s}" / f"look-f{f:03d}.jpg"
                if p.is_file():
                    im = Image.open(p).convert("RGB").resize((w, h), Image.LANCZOS)
                    ImageDraw.Draw(im).text((6, 6), f"{name} s{s} f{f}", fill=(255, 255, 0))
                    page.paste(im, (c * w, r_ * h))
        page.save(rd / f"side-{arm}-s{s}-{n}.jpg", quality=90)
    w, h = 768, 439
    page = Image.new("RGB", (w * 2, h * 3), (24, 24, 24))
    for i, f in enumerate(SIX):
        p = OUT / arm / f"s{s}" / f"full-f{f:03d}.jpg"
        if not p.is_file():
            p = OUT / arm / f"s{s}" / f"look-f{f:03d}.jpg"
        if p.is_file():
            im = Image.open(p).convert("RGB").resize((w, h), Image.LANCZOS)
            ImageDraw.Draw(im).text((6, 6), f"{arm} s{s} f{f}", fill=(255, 255, 0))
            page.paste(im, ((i % 2) * w, (i // 2) * h))
    page.save(rd / f"full-{arm}-s{s}.jpg", quality=90)


def main():
    pic = picture_level(IN / "first.png")
    ref_a, ref_e = rows(A / "results.jsonl"), rows(E18 / "e" / "results.jsonl")
    sharp_a = json.loads((OUT / "sharp-a.json").read_text())
    here = Path(__file__).parent
    held = json.loads((here / "held.json").read_text()) if (here / "held.json").is_file() else {}
    look = json.loads((here / "look.json").read_text()) if (here / "look.json").is_file() else {}
    rd = OUT / "read"
    rd.mkdir(parents=True, exist_ok=True)
    res = {"picture_level": round(pic, 3), "arms": {}}
    md = [LUMA, "", f"start picture level {pic:.1f}; tree ltx-rt b5fe2096ada7 on build a29b7b89691c (yyz2-d30u08), the tree, "
          "build and box of arms a and e, which are on record (tasks 1810 and 1818)", "",
          "| seed | arm | middle (f60-180) | middle - picture | f8 | f24 | f120 | last | level kept | reference held | "
          "look clean | sharp f24 (of a) | sharp f120 (of a) | soft | noise = arm e's |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in SEEDS:
        for a, ref in (("a", ref_a), ("e", ref_e)):
            if s in ref:
                lv = ref[s]["level"]
                m = middle(ref[s])
                md.append(f"| {s} | {a} | {m:.1f} | {m - pic:+.1f} | {lv[8] - pic:+.1f} | {lv[24] - pic:+.1f} | "
                          f"{lv[120] - pic:+.1f} | {lv[-1] - pic:+.1f} | {'yes' if abs(m - pic) <= 20 else 'no'} | on record | "
                          f"on record | | | | |")
        for a in ARMS:
            r = rows(OUT / a / "results.jsonl").get(s)
            e = res["arms"].setdefault(a, {})
            if r is None or not r.get("level"):
                e[s] = None
                md.append(f"| {s} | {a} | missing {'(' + str(r.get('error'))[:80] + ')' if r else ''} | | | | | | | | | | | | |")
                continue
            lv = r["level"]
            m = middle(r)
            same = {k: (r["noise"].get(k) == ref_e[s]["noise"].get(k)) for k in KEYS} if s in ref_e else {}
            noise_ok = bool(same) and all(same.values())
            kept = abs(m - pic) <= 20
            sh, ratio = r.get("sharp") or {}, {}
            for f in ("24", "120"):
                sa = ((sharp_a.get(str(s)) or {}).get(f) or {}).get("S")
                ratio[f] = round(sh[f]["S"] / sa, 3) if sa and f in sh else None
            soft = any(v is not None and v < 0.80 for v in ratio.values())
            h, lk = (held.get(a) or {}).get(str(s)), (look.get(a) or {}).get(str(s))
            e[s] = {"middle": round(m, 2), "d": round(m - pic, 2), "level_kept": kept, "held": h, "look": lk, "soft": soft,
                    "sharp_ratio_of_a": ratio, "noise_equal_e": same, "judged": noise_ok,
                    "levels_at": {f: round(float(lv[f]), 2) for f in (0, *SIX, len(lv) - 1)},
                    "curve": [round(float(v), 1) for v in lv[::8]], "forwards": r.get("forwards"), "frames": r.get("frames"),
                    "grid": r.get("grid") or r.get("sigmas"), "shifts": r.get("shifts"), "strength": r.get("strength")}
            yn = lambda v: ("yes" if v[0] else "no: " + str(v[1])[:70]) if v else "not read yet"
            fr = lambda f: f"{sh[f]['S']:.3f} ({ratio[f]:.2f})" if f in sh and ratio[f] is not None else "?"
            md.append(f"| {s} | {a} | {m:.1f} | {m - pic:+.1f} | {lv[8] - pic:+.1f} | {lv[24] - pic:+.1f} | {lv[120] - pic:+.1f} | "
                      f"{lv[-1] - pic:+.1f} | {'yes' if kept else 'no'} | {yn(h)} | {yn(lk)} | {fr('24')} | {fr('120')} | "
                      f"{'yes' if soft else 'no'} | {'yes' if noise_ok else 'NO ' + str(same)} |")
            pages(a, s, rd)
    md.append("")
    for a in ARMS:
        es = {s: e for s, e in res["arms"].get(a, {}).items() if e}
        k = {"level": sum(1 for e in es.values() if e["level_kept"]), "held": sum(1 for e in es.values() if e["held"] and e["held"][0]),
             "look": sum(1 for e in es.values() if e["look"] and e["look"][0]), "soft": sum(1 for e in es.values() if e["soft"]),
             "clips": len(es), "noise_equal_e": sum(1 for e in es.values() if e["judged"])}
        passes = k["clips"] == 3 and k["level"] == 3 and k["held"] == 3 and k["look"] == 3 and k["soft"] == 0
        res["arms"][a]["count"] = dict(k, passes=passes)
        mids = " / ".join(f"{es[s]['middle']:.1f}" if s in es else "none" for s in SEEDS)
        md.append(f"ROWS lightx2v 8-step arms: {a} ({NAME[a]}): level kept {k['level']} of 3 | held {k['held']} of 3 | "
                  f"look clean {k['look']} of 3 | middles {mids} (soft {k['soft']} of 3, clips {k['clips']}, start noise "
                  f"equal to arm e's on {k['noise_equal_e']}): {'passes' if passes else 'does not pass'}")
    md += ["", "luma curve, every 8th frame (levels; " + LUMA + "):"]
    for s in SEEDS:
        for a in ARMS:
            if res["arms"].get(a, {}).get(s):
                md.append(f"- s{s} {a}: " + " ".join(f"{v:.0f}" for v in res["arms"][a][s]["curve"]))
    (rd / "rows.json").write_text(json.dumps(res, indent=1))
    (rd / "rows.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


main()
