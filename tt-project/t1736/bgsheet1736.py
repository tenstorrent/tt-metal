#!/usr/bin/env python3
"""Task 1736: the background-stability rows of arms S and F against stock, as text in the look folder
(rows/BACKGROUND.txt). Task 1700's bgsheet1700.py with this task's names and no second scene; an arm whose rows are
not there is skipped and named.

  bgsheet1736.py            writes the text file alone: the shared sheet of task 990 and its folder are not touched
  bgsheet1736.py --sheet    also adds or replaces the marked section before "5. The measure" of the shared sheet
                            and copies its pictures into the sheet's img/
  bgsheet1736.py --remove   takes the section and its pictures out of the shared sheet again

After task 1280's bgsheet1280.py: one marked section, the sheet written beside itself and renamed over, a copy of
the sheet kept before the first change. Rows: post/<pair>/bg/*.jsonl of the picture chain (tool of the sheet's TOOL).
"""
import html, json, os, pathlib, shutil, statistics, sys

D = pathlib.Path("/home/smarton/fasth3/data/flash-sol")
S = pathlib.Path("/home/smarton/fasth3/private/background-stability")
SHEET = S / "index.html"
KEEP = pathlib.Path("/home/smarton/fasth3/private/flash-sol/keep/bg-sheet-before-t1736.html")
LOOK = pathlib.Path("/home/smarton/fasth3/private/flash-sol/rows/BACKGROUND.txt")
B, E = "<!-- t1736 begin -->", "<!-- t1736 end -->"
ANCHOR = "<h2>5. The measure</h2>"
BASE, CASE, FX, SEEDS = "fl1736-stock", "mos-n243-f6-t", "mos-n243-fx-t", (44, 42, 43)
ARMS = (
    ("S", "fl1736-sol6", "Sol-Attn on every block of all 6 forwards, tau 1.25"),
    ("F", "fl1736-lofi3456", "LoFi attention on forwards 3-6"),
    ("D", "fl1736-sol5d1", "Sol-Attn on every block of forwards 2-6, tau 1.25, the first forward dense"),
    ("L", "fl1736-sol6lofi", "Sol-Attn on every block of all 6 forwards, tau 1.25, with LoFi on forwards 3-6"),
    ("T", "fl1736-sol6t10", "Sol-Attn on every block of all 6 forwards, tau 1.0"),
)
LINE = 1.10  # the task's line, written before the renders (RULE.md): ratio_own at most 1.10 on each seed


def call_s(lab, s):
    return float(json.loads((D / "out" / lab / f"{lab}-{CASE}-s{s}.json").read_text())["call_s"])


def rows(lab):
    out = []
    for s in SEEDS:
        r = json.loads((D / "post" / f"{lab}-vs-{BASE}" / "bg" / f"{FX}-s{s}.jsonl").read_text().splitlines()[0])
        d, a = r["dense"], r["arm"]
        own = a.get("own") or {}  # empty: the arm has no static area of its own, its values are read on stock's area
        cd, ca = d["cam_px"], own.get("cam_px", a["cam_px"])
        counts = min(cd, ca) >= 0.5 and max(cd, ca) <= 3 * min(cd, ca)
        out.append(
            dict(
                seed=s,
                counts=counts,
                ds=d["swim_mean"],
                as_=own.get("swim_mean", a["swim_mean"]),
                ro=r.get("ratio_own", float("nan")),  # nan: no ratio on its own area
                rm=r["ratio_mean"],
                iou=a["mask_iou"],
                dp=d["swim_p95"],
                ap=own.get("swim_p95", a["swim_p95"]),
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
        tmp = SHEET.with_suffix(".html.t1736.tmp")
        tmp.write_text(s)
        os.replace(tmp, SHEET)
    n = 0
    for p in (S / "img").glob("fl1736*-vs-fl1736-stock.*.jpg"):
        p.unlink()
        n += 1
    print(f"sheet: t1736 section out, {n} pictures removed; sheet now {len(s)} bytes")


def main():
    if "--remove" in sys.argv:
        return remove()
    sheet = "--sheet" in sys.argv  # without it nothing outside the look folder is written
    arms, allr = [], {}
    for arm in ARMS:
        try:
            allr[arm[1]] = rows(arm[1])
            arms.append(arm)
        except FileNotFoundError as e:  # no result files for this arm: skipped and named, not an error
            print(f"SKIPPED arm {arm[0]} ({arm[1]}): no {e.filename}")
    if not arms:
        sys.exit(f"no arm has its rows under {D / 'post'}: nothing written")
    stock = [r["ds"] for r in allr[arms[0][1]]]
    cams = [x for rr in allr.values() for r in rr for x in (r["cd"], r["ca"])]
    cam = f"{min(cams):.0f} to {max(cams):.0f}"  # camera px a frame over the clips read here
    names = " and ".join(f"{what} ({a})" for a, _, what in arms)
    spread = statistics.stdev(stock) / statistics.mean(stock)
    h = [
        B,
        f"<h2 id='t1736-flash-10s-text-sol-arms'>Added row: Flash 10 s text, {html.escape(names)}, "
        "each against stock</h2>",
        "<p>Task 1736, yyz2-d35u02 (one Blackhole Galaxy), tree ltx-rt tip a03c58046a92, build 7521c0d87053, "
        "HyperFlow Flash 10 s 1344x768 text clips of 6 forwards, 243 frames, seeds 44, 42 and 43, same seed per pair. "
        "Stock stands on the reference side (the sheet's dense column), the arm on the default side. Reading: the mp4 "
        f"export (the tool's default reading). The clip is a sideways tracking shot (camera {cam} px a frame), so its "
        "static share is small and noisy (Limits, section 5). Two lines are read: the task's own, written before the "
        f"renders (ratio at most {LINE:.2f} on each seed), and the rule of this sheet (section 5: ratio - 1 at most twice "
        f"stock's seed-to-seed SD/mean, here 2 x {spread:.2f}; the arm keeps 0.7 or more of stock's static share where "
        "stock's is 0.15 or more). Clip seconds are the pipeline call on "
        "yyz2-d35u02 under unequal host load, not the speed row. Rows: <code>"
        + html.escape(str(D / "post"))
        + "/&lt;pair&gt;/bg</code>, look folder: "
        "<code>/home/smarton/fasth3/private/flash-sol</code>.</p>",
    ]
    t = [
        f"Background stability, {names}, each against arm A (stock), Flash 10 s text 1344x768, seeds 44, 42, 43",
        "(FastH3 task 1736; tool and sheet: /home/smarton/fasth3/private/background-stability/).",
        "Tree ltx-rt tip a03c58046a92, build 7521c0d87053, yyz2-d35u02 (one Blackhole Galaxy), the mp4 export read by",
        "the tool's default reading.",
        "swim = px a frame of background motion that is not the camera's, each clip in its own still-background mask;",
        "ratio = arm swim / stock swim; static share = the part of the frame the tool counts as still background;",
        "kept = arm static share / stock static share.",
        f"Lines: the task's own (written before the renders): ratio at most {LINE:.2f} on each seed. The sheet's rule: a pair",
        f"counts when both cameras move 0.5 px a frame or more and within 3x; it is outside when ratio - 1 is over twice",
        f"stock's seed-to-seed SD/mean (2 x {spread:.2f} here) or when kept is under 0.70 (stock's share 0.15 or more).",
        f"The clip is a sideways tracking shot (camera {cam} px a frame): the sheet says the static share is noisy on",
        "text clips with a fast camera.",
        "",
    ]
    head = (
        "<table><tr><th>pair<th>job type<th>counts<th>dense swim<th>default swim<th>ratio<th>ratio in dense's mask"
        "<th>mask overlap<th>p95 dense / default<th>static share dense / default<th>camera px a frame dense / default"
        "<th>clip s dense / default</tr>"
    )
    for a, lab, what in arms:
        pair = f"{lab}-vs-{BASE}"
        h.append(f"<h3>{a}: {html.escape(what)}</h3>{head}")
        t.append(f"Arm {a}: {what}")
        t.append(
            f"  {'seed':5} {'counts':6} {'swim stock':10} {'swim arm':8} {'ratio':6} {'task line':9} "
            f"{'static stock / arm':18} {'kept':5} {'sheet rule':10} camera stock / arm"
        )
        miss, out, nas = [], [], []
        for r in allr[lab]:
            kept = r["ast"] / r["dst"]
            na = r["ro"] != r["ro"]
            task_ok = r["ro"] <= LINE
            sheet_out = r["counts"] and (r["ro"] - 1 > 2 * spread or (r["dst"] >= 0.15 and kept < 0.7))
            if na:
                nas.append(r["seed"])
            elif not task_ok:
                miss.append(r["seed"])
            if sheet_out:
                out.append(r["seed"])
            h.append(
                f"<tr><td>{lab} s{r['seed']}<td>text<td>{'yes' if r['counts'] else 'no'}<td class=num>{r['ds']:.3f}"
                f"<td class=num>{r['as_']:.3f}<td class='num '>{r['ro']:.2f}<td class=num>{r['rm']:.2f}"
                f"<td class=num>{r['iou']:.2f}<td class=num>{r['dp']:.2f} / {r['ap']:.2f}"
                f"<td class=num>{r['dst']:.2f} / {r['ast']:.2f}<td class=num>{r['cd']:.2f} / {r['ca']:.2f}"
                f"<td class=num title='pipeline call on yyz2-d35u02, unequal host load'>{r['dsec']:.2f} / {r['asec']:.2f}</tr>"
            )
            t.append(
                f"  {r['seed']:<5} {'yes' if r['counts'] else 'no':6} {r['ds']:<10.3f} {r['as_']:<8.3f} {r['ro']:<6.3f} "
                f"{'n/a' if na else 'ok' if task_ok else 'OVER':9} {r['dst']:.3f} / {r['ast']:.3f}      {kept:<5.2f} "
                f"{'outside' if sheet_out else 'inside':10} {r['cd']:.2f} / {r['ca']:.2f}"
            )
        v = (
            f"Task line (ratio at most {LINE:.2f}): "
            + ("holds on 3 of 3 seeds" if not miss and not nas else f"missed on seed {', '.join(map(str, miss)) or 'none'}")
            + (f"; not measurable on seed {', '.join(map(str, nas))} (the arm has no static area of its own)" if nas else "")
            + ". Sheet rule: "
            + (
                "inside on 3 of 3 seeds"
                if not out
                else f"outside on seed {', '.join(map(str, out))} (static share kept under 0.70 or ratio over the spread)"
            )
            + "."
        )
        h.append(f"</table><p>{html.escape(v)}</p>")
        t += [f"  {v}", ""]
        for s in SEEDS:
            for kind in ("mask", "swim"):
                src = D / "post" / pair / "bgviz" / f"{FX}-s{s}.{kind}.jpg"
                if sheet:
                    shutil.copyfile(src, S / "img" / f"{pair}.{FX}-s{s}.{kind}.jpg")
            h.append(
                f"<p>seed {s}: <img src='img/{pair}.{FX}-s{s}.mask.jpg' width=420> "
                f"<img src='img/{pair}.{FX}-s{s}.swim.jpg' width=900></p>"
            )
    h.append(E)
    sec = "\n".join(h) + "\n"
    said = "sheet: not touched (no --sheet)"
    if sheet:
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
        tmp = SHEET.with_suffix(".html.t1736.tmp")
        tmp.write_text(s)
        os.replace(tmp, SHEET)
        said = f"sheet: section of {len(sec)} bytes; sheet now {len(s)} bytes"
    LOOK.parent.mkdir(parents=True, exist_ok=True)
    LOOK.with_suffix(".txt.tmp").write_text("\n".join(t))
    os.replace(LOOK.with_suffix(".txt.tmp"), LOOK)
    print(f"{said}; {LOOK}")


if __name__ == "__main__":
    main()
