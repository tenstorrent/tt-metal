# t1810 reader (local, CPU, light): the rows of drive1810.py (per-frame levels by the rule's measure, written by the
# driver from the raw frames) and its look frames -> the rule's verdict per seed, the table, one grid page.
# Rule: tt-project/t1810/RULE-twolevel.txt (commit 04c9cbfc7197, before any clip).
# Use: fasth3-cpu python read1810.py <out/twolevel-lx> <out/novel-lx-st of task 1789> <in-novel>
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

OUT, P1789, IN = (Path(p) for p in sys.argv[1:4])
SEEDS = (42, 43, 44)
ARMS = ("a", "b")
LOOK = (0, 8, 24, 60, 120, 180, 235)
KEYS = ("cond_anchor", "sheet", "video", "audio")
M = 16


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


def full(y):  # whole-frame raw Y of task 1789's rows -> full-range level (its border is in: a stand-in only)
    return (np.asarray(y, dtype=np.float64) - 16.0) * (255.0 / 219.0)


def main():
    pics = {"a": IN / "first.png", "b": OUT / "first-dim.png"}
    level = {a: picture_level(p) for a, p in pics.items()}
    got = {a: rows(OUT / a / "results.jsonl") for a in ARMS}
    st4, tw = rows(P1789 / "ref" / "results.jsonl"), rows(P1789 / "fl" / "results.jsonl")
    res = {"picture_level": {a: round(v, 3) for a, v in level.items()}, "seeds": {}}
    md = ["luma lines are read on raw clips; the serving host corrects them for users", "",
          f"start picture level: (a) {level['a']:.1f}, (b) {level['b']:.1f} (gain 0.685 on coded values)", "",
          "| seed | arm | picture | middle (f60-180) | middle - picture | f8 | f24 | f120 | last | noise = task 1789's |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    own = fixed = judged = 0
    for s in SEEDS:
        e = {}
        for a in ARMS:
            r = got[a].get(s)
            if r is None:
                e[a] = None
                md.append(f"| {s} | {a} | {level[a]:.1f} | missing | | | | | | |")
                continue
            lv = np.asarray(r["level"], dtype=np.float64)
            mid = float(lv[60:181].mean())
            same = {k: (r["noise"].get(k) == st4[s]["noise"].get(k)) for k in KEYS} if s in st4 else {}
            e[a] = {"middle": round(mid, 2), "d": round(mid - level[a], 2),
                    "at": {f: round(float(lv[f] - level[a]), 2) for f in (0, 8, 24, 120, len(lv) - 1)},
                    "levels_at": {f: round(float(lv[f]), 2) for f in (0, 8, 24, 60, 120, 180, 235, len(lv) - 1)},
                    "curve": [round(float(v), 1) for v in lv[::8]], "noise_equal_1789": same,
                    "noise": {k: r["noise"].get(k) for k in KEYS}, "seq": r.get("seq"), "forwards": r.get("forwards"),
                    "frames": r.get("frames")}
            at = e[a]["at"]
            md.append(f"| {s} | {a} | {level[a]:.1f} | {mid:.1f} | {mid - level[a]:+.1f} | {at[8]:+.1f} | {at[24]:+.1f} | "
                      f"{at[120]:+.1f} | {at[len(lv) - 1]:+.1f} | {'yes' if same and all(same.values()) else 'NO ' + str(same)} |")
        if e["a"] and e["b"]:
            ma, mb, da, db = e["a"]["middle"], e["b"]["middle"], e["a"]["d"], e["b"]["d"]
            if abs(ma - mb) <= 10:
                v = "own level"
                own += 1
            elif db <= -20 and abs(da - db) <= 10:
                v = "fixed distance"
                fixed += 1
            else:
                v = "neither"
            judged += 1
            e["verdict"] = v
            e["ma_minus_mb"] = round(ma - mb, 2)
            e["da_minus_db"] = round(da - db, 2)
            e["a_b_noise_equal"] = e["a"]["noise"] == e["b"]["noise"]
        else:
            e["verdict"] = "no verdict: a clip is missing"
        # task 1789's clips of this seed, by whole-frame Y (a stand-in for the rule's measure)
        if s in st4 and e["a"]:
            y_new = full(got["a"][s]["y"])
            y_old = full(st4[s]["y"])
            e["a_vs_1789"] = {"max_abs_frame_diff": round(float(np.abs(y_new - y_old).max()), 2),
                              "middle_1789_whole_frame": round(float(y_old[60:181].mean()), 2),
                              "middle_new_whole_frame": round(float(y_new[60:181].mean()), 2)}
        if s in tw:
            e["twin_middle_whole_frame"] = round(float(full(tw[s]["y"])[60:181].mean()), 2)
        res["seeds"][s] = e
    res.update(own_level=own, fixed_distance=fixed, judged=judged)
    md += ["", "| seed | Ma | Mb | Ma - Mb | Da | Db | Da - Db | verdict (rule) |", "|---|---|---|---|---|---|---|---|"]
    for s in SEEDS:
        e = res["seeds"][s]
        if e["a"] and e["b"]:
            md.append(f"| {s} | {e['a']['middle']:.1f} | {e['b']['middle']:.1f} | {e['ma_minus_mb']:+.1f} | {e['a']['d']:+.1f} | "
                      f"{e['b']['d']:+.1f} | {e['da_minus_db']:+.1f} | {e['verdict']} |")
        else:
            md.append(f"| {s} | | | | | | | {e['verdict']} |")
    md += ["", f"own level {own} of 3, fixed distance {fixed} of 3 (judged {judged})", "", "luma curve, every 8th frame (levels):"]
    for s in SEEDS:
        for a in ARMS:
            if res["seeds"][s][a]:
                md.append(f"- s{s} {a}: " + " ".join(f"{v:.0f}" for v in res["seeds"][s][a]["curve"]))
    rd = OUT / "read"
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "rows.json").write_text(json.dumps(res, indent=1))
    (rd / "rows.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    for s in SEEDS:
        e = res["seeds"][s]
        print(f"s{s}: a_vs_1789 {e.get('a_vs_1789')} twin middle {e.get('twin_middle_whole_frame')} a/b noise equal {e.get('a_b_noise_equal')}")
    # one page: per seed and arm a row of the start picture and the look frames
    tw_, th = 336, 192
    page = Image.new("RGB", (tw_ * (len(LOOK) + 1), (th + 18) * len(SEEDS) * len(ARMS) + th + 18), (24, 24, 24))
    dr = ImageDraw.Draw(page)
    page.paste(Image.open(IN / "sheet.png").convert("RGB").resize((tw_, th), Image.BILINEAR), (0, 18))
    dr.text((4, 3), "reference sheet", fill=(255, 255, 255))
    dr.text((tw_ + 8, 3), "luma lines are read on raw clips; the serving host corrects them for users. "
            "columns: start picture, frames " + ", ".join(str(f) for f in LOOK), fill=(255, 255, 255))
    y0 = th + 18
    for s in SEEDS:
        for a in ARMS:
            e = res["seeds"][s][a]
            lab = f"s{s} ({a}) picture {level[a]:.0f}" + (f", middle {e['middle']:.0f} ({e['d']:+.0f})" if e else ", missing")
            dr.text((4, y0 + 3), lab, fill=(255, 255, 255))
            page.paste(Image.open(pics[a]).convert("RGB").resize((tw_, th), Image.BILINEAR), (0, y0 + 18))
            for i, f in enumerate(LOOK):
                p = OUT / a / f"s{s}" / f"look-f{f:03d}.jpg"
                if p.is_file():
                    page.paste(Image.open(p).convert("RGB").resize((tw_, th), Image.BILINEAR), (tw_ * (i + 1), y0 + 18))
                    if e:
                        dr.text((tw_ * (i + 1) + 4, y0 + 3), f"f{f}: {e['levels_at'][f]:.0f}", fill=(255, 255, 255))
            y0 += th + 18
    page.save(rd / "twolevel-lx-grid.jpg", quality=88)
    print("wrote", rd / "rows.md", rd / "rows.json", rd / "twolevel-lx-grid.jpg")


main()
