#!/usr/bin/env python3
"""Task 1700: put the background-stability rows of arms B, C and D against stock on the sheet of task 990,
and write the same rows as text into the look folder (rows/BACKGROUND.txt).

  bgsheet1700.py            adds or replaces the marked section before "5. The measure" of the sheet
  bgsheet1700.py --remove   takes the section and its pictures out again

After task 1280's bgsheet1280.py: one marked section, the sheet written beside itself and renamed over, a copy of
the sheet kept before the first change. Rows: post/<pair>/bg/*.jsonl of the picture chain (tool of the sheet's TOOL).
"""
import html, json, os, pathlib, shutil, statistics, sys

D = pathlib.Path("/home/smarton/fasth3/data/t1700")
S = pathlib.Path("/home/smarton/fasth3/private/background-stability")
SHEET = S / "index.html"
KEEP = pathlib.Path("/home/smarton/fasth3/private/flash-cuts/t1700/bg-sheet-before-t1700.html")
LOOK = pathlib.Path("/home/smarton/fasth3/private/flash-look-1210/rows/BACKGROUND.txt")
B, E = "<!-- t1700 begin -->", "<!-- t1700 end -->"
ANCHOR = "<h2>5. The measure</h2>"
BASE, CASE, FX, SEEDS = "fl1700a-stock", "mos-n243-f6-t", "mos-n243-fx-t", (44, 42, 43)
ARMS = (
    ("B", "fl1700b-lr23", "first forward at two-thirds size"),
    ("C", "fl1700a-lofi-56", "LoFi attention multiplies on forwards 5 and 6"),
    ("D", "fl1700b-lr23-lofi-56", "both: first forward at two-thirds size and LoFi on forwards 5 and 6"),
)
LINE = 1.10  # the task's line, written before the renders (RULE.md): ratio_own at most 1.10 on each seed


def call_s(lab, s):
    return float(json.loads((D / "out" / lab / f"{lab}-{CASE}-s{s}.json").read_text())["call_s"])


def rows(lab):
    out = []
    for s in SEEDS:
        r = json.loads((D / "post" / f"{lab}-vs-{BASE}" / "bg" / f"{FX}-s{s}.jsonl").read_text().splitlines()[0])
        d, a = r["dense"], r["arm"]
        cd, ca = d["cam_px"], a["own"]["cam_px"]
        counts = min(cd, ca) >= 0.5 and max(cd, ca) <= 3 * min(cd, ca)
        out.append(
            dict(
                seed=s,
                counts=counts,
                ds=d["swim_mean"],
                as_=a["own"]["swim_mean"],
                ro=r["ratio_own"],
                rm=r["ratio_mean"],
                iou=a["mask_iou"],
                dp=d["swim_p95"],
                ap=a["own"]["swim_p95"],
                dst=d["static_frac"],
                ast=a["static_frac"],
                cd=cd,
                ca=ca,
                dsec=call_s(BASE, s),
                asec=call_s(lab, s),
            )
        )
    return out


def remove():
    s = SHEET.read_text()
    if B in s:
        s = s[: s.index(B)] + s[s.index(E) + len(E) :].lstrip("\n")
        tmp = SHEET.with_suffix(".html.t1700.tmp")
        tmp.write_text(s)
        os.replace(tmp, SHEET)
    n = 0
    for p in (S / "img").glob("fl1700*-vs-fl1700a-stock.*.jpg"):
        p.unlink()
        n += 1
    print(f"sheet: t1700 section out, {n} pictures removed; sheet now {len(s)} bytes")


def main():
    if "--remove" in sys.argv:
        return remove()
    allr = {lab: rows(lab) for _, lab, _ in ARMS}
    stock = [r["ds"] for r in allr[ARMS[0][1]]]
    spread = statistics.stdev(stock) / statistics.mean(stock)
    h = [
        B,
        "<h2 id='t1700-flash-10s-text-four-arms'>Added row: Flash 10 s text, first forward at two-thirds size (B), "
        "LoFi on forwards 5 and 6 (C) and both (D), each against stock</h2>",
        "<p>Task 1700, yyz2-c21u08 jobs k1700j11-105056 and k1700j21-110735 (2026-12-10), tree ltx-rt d9649bb06011, "
        "HyperFlow Flash 10 s 1344x768 text clips of 6 forwards, 243 frames, seeds 44, 42 and 43, same noise per pair. "
        "Stock stands on the reference side (the sheet's dense column), the arm on the default side. Reading: the mp4 "
        "export (the tool's default reading). The clip is a sideways tracking shot (camera 8 to 19 px a frame), so its "
        "static share is small and noisy (Limits, section 5). Two lines are read: the task's own, written before the "
        f"renders (ratio at most {LINE:.2f} on each seed), and the rule of this sheet (section 5: ratio - 1 at most twice "
        f"stock's seed-to-seed SD/mean, here 2 x {spread:.2f}; the arm keeps 0.7 or more of stock's static share where "
        "stock's is 0.15 or more). B and D are other clips than stock from the same noise (frame PCC 0.14 to 0.37: "
        "other shops, another framing), so their rows compare two scenes. Clip seconds are the pipeline call on "
        "yyz2-c21u08 under unequal host load, not the speed row. Rows: <code>"
        + html.escape(str(D / "post"))
        + "/&lt;pair&gt;/bg</code>, look folder: "
        "<code>/home/smarton/fasth3/private/flash-look-1210</code>.</p>",
    ]
    t = [
        "Background stability, arms B, C and D against arm A (stock), Flash 10 s text 1344x768, seeds 44, 42, 43",
        "(FastH3 task 1700; tool and sheet: /home/smarton/fasth3/private/background-stability/, section 'Added row:",
        "Flash 10 s text ...'). Tree ltx-rt d9649bb06011, yyz2-c21u08, the mp4 export read by the tool's default reading.",
        "swim = px a frame of background motion that is not the camera's, each clip in its own still-background mask;",
        "ratio = arm swim / stock swim; static share = the part of the frame the tool counts as still background;",
        "kept = arm static share / stock static share.",
        f"Lines: the task's own (written before the renders): ratio at most {LINE:.2f} on each seed. The sheet's rule: a pair",
        f"counts when both cameras move 0.5 px a frame or more and within 3x; it is outside when ratio - 1 is over twice",
        f"stock's seed-to-seed SD/mean (2 x {spread:.2f} here) or when kept is under 0.70 (stock's share 0.15 or more).",
        "The clip is a sideways tracking shot (camera 8 to 19 px a frame): the sheet says the static share is noisy on",
        "text clips with a fast camera. B and D are other clips than stock from the same noise, so their rows compare",
        "two scenes.",
        "",
    ]
    head = (
        "<table><tr><th>pair<th>job type<th>counts<th>dense swim<th>default swim<th>ratio<th>ratio in dense's mask"
        "<th>mask overlap<th>p95 dense / default<th>static share dense / default<th>camera px a frame dense / default"
        "<th>clip s dense / default</tr>"
    )
    for a, lab, what in ARMS:
        pair = f"{lab}-vs-{BASE}"
        h.append(f"<h3>{a}: {html.escape(what)}</h3>{head}")
        t.append(f"Arm {a}: {what}")
        t.append(
            f"  {'seed':5} {'counts':6} {'swim stock':10} {'swim arm':8} {'ratio':6} {'task line':9} "
            f"{'static stock / arm':18} {'kept':5} {'sheet rule':10} camera stock / arm"
        )
        miss, out = [], []
        for r in allr[lab]:
            kept = r["ast"] / r["dst"]
            task_ok = r["ro"] <= LINE
            sheet_out = r["counts"] and (r["ro"] - 1 > 2 * spread or (r["dst"] >= 0.15 and kept < 0.7))
            if not task_ok:
                miss.append(r["seed"])
            if sheet_out:
                out.append(r["seed"])
            h.append(
                f"<tr><td>{lab} s{r['seed']}<td>text<td>{'yes' if r['counts'] else 'no'}<td class=num>{r['ds']:.3f}"
                f"<td class=num>{r['as_']:.3f}<td class='num '>{r['ro']:.2f}<td class=num>{r['rm']:.2f}"
                f"<td class=num>{r['iou']:.2f}<td class=num>{r['dp']:.2f} / {r['ap']:.2f}"
                f"<td class=num>{r['dst']:.2f} / {r['ast']:.2f}<td class=num>{r['cd']:.2f} / {r['ca']:.2f}"
                f"<td class=num title='pipeline call on yyz2-c21u08, unequal host load'>{r['dsec']:.2f} / {r['asec']:.2f}</tr>"
            )
            t.append(
                f"  {r['seed']:<5} {'yes' if r['counts'] else 'no':6} {r['ds']:<10.3f} {r['as_']:<8.3f} {r['ro']:<6.3f} "
                f"{'ok' if task_ok else 'OVER':9} {r['dst']:.3f} / {r['ast']:.3f}      {kept:<5.2f} "
                f"{'outside' if sheet_out else 'inside':10} {r['cd']:.2f} / {r['ca']:.2f}"
            )
        v = (
            f"Task line (ratio at most {LINE:.2f}): "
            + ("holds on 3 of 3 seeds" if not miss else f"missed on seed {', '.join(map(str, miss))}")
            + ". Sheet rule: "
            + (
                "inside on 3 of 3 seeds"
                if not out
                else f"outside on seed {', '.join(map(str, out))} (static share kept under 0.70 or ratio over the spread)"
            )
            + "."
        )
        if a == "C" and out:
            v += (
                " On the static share: task 1686's LoFi on forward 6 alone read the same on seed 44 (0.181 against 0.104,"
                " kept 0.57). Both arms are stock's own clip but for the last forwards (luma PSNR 41 dB, frame PCC 0.999,"
                " swim and camera equal to stock's), so this is read as the mask of a fast tracking shot moving on small"
                " pixel changes; that reading is not checked, and the look at the pair of seed 44 decides it."
            )
        h.append(f"</table><p>{html.escape(v)}</p>")
        t += [f"  {v}", ""]
        for s in SEEDS:
            for kind in ("mask", "swim"):
                src = D / "post" / pair / "bgviz" / f"{FX}-s{s}.{kind}.jpg"
                shutil.copyfile(src, S / "img" / f"{pair}.{FX}-s{s}.{kind}.jpg")
            h.append(
                f"<p>seed {s}: <img src='img/{pair}.{FX}-s{s}.mask.jpg' width=420> "
                f"<img src='img/{pair}.{FX}-s{s}.swim.jpg' width=900></p>"
            )
    h.append(E)
    sec = "\n".join(h) + "\n"
    s = SHEET.read_text()
    if B in s:
        s = s[: s.index(B)] + sec.rstrip("\n") + s[s.index(E) + len(E) :]
    else:
        if s.count(ANCHOR) != 1:
            sys.exit("anchor not found once in the sheet")
        KEEP.parent.mkdir(parents=True, exist_ok=True)
        if not KEEP.exists():
            shutil.copy2(SHEET, KEEP)
        s = s.replace(ANCHOR, sec + ANCHOR)
    tmp = SHEET.with_suffix(".html.t1700.tmp")
    tmp.write_text(s)
    os.replace(tmp, SHEET)
    LOOK.with_suffix(".txt.tmp").write_text("\n".join(t))
    os.replace(LOOK.with_suffix(".txt.tmp"), LOOK)
    print(f"sheet: section of {len(sec)} bytes; sheet now {len(s)} bytes; {LOOK}")


if __name__ == "__main__":
    main()
