#!/usr/bin/env python3
"""table1372.py (task 1372): the tables of the background arms and the closer sheet of the sign. Run with python -I.

  table A|B
      one table of the part (A = full-file Mystic arms, B = ErosMax 4-step arms): a row per arm and seed and the
      three-seed mean, with TT Console's LightX2V clips and the served arm on the same measures; then the export rows
      (raw, sharpened, as served), the first pass of the pairs, the numbers of RULE-BG part 5's lines a, c, d, e, f
      beside the served arm (b and the class are an AI look at the strips, not in this file), and the seconds.
  top OUT.jpg FRAME LABEL=CLIP...
      the top 60% of that frame of each clip at half size, three a row
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BK = Path("/home/smarton/fasth3/private/bg-kept/t1372")
D = Path("/home/smarton/fasth3/data/t1372")
B1 = Path("/home/smarton/chat-run/cb/b1")
C61 = Path("/home/smarton/fasth3/data/t1361/out/v1tm025")
SEEDS = (43, 42, 44)
REF = {42: 0.64, 43: 0.62, 44: 0.83}  # RULE-BG part 5a: the lowest reference row of each seed
ADD1 = {8: 2.09, 24: 2.15, 120: 2.01}  # RULE-MYSTIC-ADD-1: the fur lines (raw export)
V1T, LX, HF = D / "out/v1t", D / "out/v1nm025lx", D / "out/v1nm025hf"
PARTS = {
    "B": ("erosmax4", [
        ("console", "TT Console LightX2V, clips as delivered", B1, "ttc"),
        ("served", "ErosMax v1t 4+3 LCM, as served (task 1361's clips of blx04 job 040)", V1T, "v1t-ex4s-10-f4-2p"),
        ("eu", "ErosMax v1t one pass 4 Euler (reference only, task 1361's clips)", V1T, "v1t-ex4s-10-f4-eu"),
        ("euS", "erosmax4-euler-small: 4+3, Euler in the small pass, LCM refine", V1T, "v1t-ex4s-10-f4-2m"),
        ("euB", "erosmax4-euler-both: 4+3, Euler in both passes", V1T, "v1t-ex4s-10-f4-2e"),
        ("six", "erosmax4-6-small: 6+3, LCM in both passes", V1T, "v1t-ex4s-10-f6-2p"),
    ]),
    "A": ("mystic", [
        ("console", "TT Console LightX2V, clips as delivered", B1, "ttc"),
        ("served", "Mystic v1tm025 8+3 LCM, as served (task 1361's clips)", C61, "v1tm025-ex4s-10-f8-2p"),
        ("lx4", "mystic-lx4: v1nm025 + LightX2V, 4 forwards, one pass Euler", LX, "v1nm025lx-ex4s-10-f4-eu"),
        ("lx4x2", "mystic-lx4-two-pass: v1nm025 + LightX2V, 4+3, LCM in both passes", LX, "v1nm025lx-ex4s-10-f4-2p"),
        ("lx4x2m", "extra: v1nm025 + LightX2V, 4+3, Euler in the small pass, LCM refine", LX, "v1nm025lx-ex4s-10-f4-2m"),
        ("hf8", "mystic-hf8: v1nm025 + HyperFlow, 8 forwards, one pass Euler", HF, "v1nm025hf-ex4s-10-f8-eu"),
    ]),
}


def load61():
    spec = importlib.util.spec_from_file_location("table1361", HERE.parent / "t1361" / "table1361.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def fmt(x, w, d):
    return " " * (w - 1) + "-" if x is None else f"{x:{w}.{d}f}"


def cols():
    c = []  # (heading, decimals, getter)
    c.append(("kmin", 3, lambda x: x["m1"].get("kept_min")))
    for q in (25, 50, 75, 100):
        c.append((f"k{q}", 3, lambda x, q=q: x["m1"].get(f"kept_{q}")))
    for tag, folder in (("h", "pf-fur"), ("c", "pf-chest")):
        for f in (8, 24, 120):
            c.append((f"{tag}{f}", 2, lambda x, folder=folder, f=f: (x["pf"][folder].get("detail") or {}).get(f)))
    c.append(("flFur", 2, lambda x: x["pf"]["pf-fur"].get("flicker")))
    c.append(("flText", 2, lambda x: (x["first"] or {}).get("text")))
    c.append(("flAll", 2, lambda x: x["pf"]["pf-m16"].get("flicker")))
    for tag, folder in (("lu", "pf-fur"), ("wl", "pf-m16")):
        for f in (8, 24, 120):
            c.append((f"{tag}{f}", 1, lambda x, folder=folder, f=f: (x["pf"][folder].get("luma") or {}).get(f)))
    c.append(("headD", 1, lambda x: x["head"].get("D")))
    c.append(("pose12", 1, lambda x: x["head"].get("pose12")))
    c.append(("sec", 1, lambda x: (x["rec"] or {}).get("render_s")))
    return c


def table(part):
    t61 = load61()
    t = t61.load()
    sub, arms = PARTS[part]
    R = BK / sub
    t.R = R
    t61.ARMS_TSV = D / "m1/arms.tsv"
    m1 = t61.m1rows()
    rows = {r.get("name"): r for r in t.jsonl(R / "rows.jsonl")}
    rows.update({r.get("name"): r for r in t.jsonl(R / "console/rows.jsonl")})
    C = cols()
    W = 8
    print(f"TABLE of task 1372, part {part} ({'full ErosMax + Mystic 0.25 (v1nm025) with the step adapters' if part == 'A' else 'ErosMax v1t, 4-step two-pass variants'}), written {t61.now()}")
    print("clips 10 s (243 frames) 1344x768 24 fps, hedgehog ex4 start picture, the same start noise per seed in every arm of ours; our clips on the rule's raw export")
    print("(x264 veryfast crf 17 mbtree=0 from lossless frames, measure1334.py export); TT Console's clips as delivered. Tools: /home/smarton/chat-run/bgkept.py, perframe.py, first.py; measure1334.py rows.")
    print("kmin, k25..k100 = bgkept.py: share of the start frame's background still there at 25 / 50 / 75 / 100 % of the clip, and the lowest (1 = same background);")
    print("h8 h24 h120 = perframe.py detail on the head window BOX=100,330,320,240 MARGIN=16 at frames 8 / 24 / 120 (share of the start picture's fine detail);")
    print("c8 c24 c120 = the same on the chest-fur window BOX=270,520,120,90 MARGIN=16; flFur = still-pixel flicker on the head window (perframe.py, same call);")
    print("flText = first.py static window on the sign text (T1352=1); flAll = perframe.py flicker of the whole frame (MARGIN=16);")
    print("lu = perframe.py grey levels against the start picture on the head window at frames 8 / 24 / 120; wl = the same, whole frame;")
    print("headD = largest drop of the head in px over frames 1-8, pose12 = head move at frames 1-2 (measure1334.py rows); sec = the pipeline call on blx04 (a job's first clip is cold).")
    print("The class (KEPT / MOVED / REPAINTED) and the sign's readability are an AI look at the strips (sheets/), given in the answer, not here.")
    head = f"{'arm / seed':14}" + "".join(f"{h:>{W}}" for h, _, _ in C)
    cells = {}
    for tag, title, src, stem in arms:
        got = {}
        for s in SEEDS:
            n = f"{stem}-s{s}"
            path = (B1 / f"{n}.mp4") if tag == "console" else (R / "clips" / f"{n}.mp4")
            pf = {f: t.pf(f, n) or {} for f in ("pf-fur", "pf-chest", "pf-m16")}
            if not pf["pf-fur"]:
                continue
            rec = None
            if tag != "console":
                try:
                    rec = json.loads((src / f"{n}.json").read_text())
                except (OSError, ValueError):
                    pass
            got[s] = {"n": n, "rec": rec, "pf": pf, "first": t.first(n), "head": (rows.get(n) or {}).get("head") or {}, "m1": m1.get(str(path)) or {},
                      "sharp": t.pf("pf-fur-sharp", n + ".sharp") or {}, "as": t.pf("pf-fur-as", n + "-as8") or {}}
        cells[tag] = got
        if not got:
            print(f"\n[{tag}] {title}: no clip measured yet")
            continue
        print(f"\n[{tag}] {title}")
        print(head)
        for s in SEEDS:
            if s in got:
                print(f"{'  seed ' + str(s):14}" + "".join(fmt(g(got[s]), W, d) for _, d, g in C))
        print(f"{'  mean of ' + str(len(got)):14}" + "".join(fmt(mean([g(x) for x in got.values()]), W, d) for _, d, g in C))

    print("\nEXPORT ROWS: head-window detail at frames 8 / 24 / 120, mean of the seeds measured, on the raw export | the sharpened export (unsharp=5:5:0.5:5:5:0) | the as-served export (measure1345.py as8)")
    for tag, title, _, _ in arms:
        got = cells.get(tag) or {}
        if not got or tag == "console":
            continue
        out = []
        for key in ("raw", "sharp", "as"):
            out.append(" ".join(fmt(mean([((x["pf"]["pf-fur"] if key == "raw" else x[key]).get("detail") or {}).get(f) for x in got.values()]), 5, 2) for f in (8, 24, 120)))
        print(f"  {tag:8} " + " | ".join(out))

    print("\nFIRST PASS of the same-noise pairs (arm against the served arm, pairs1361.py stats; rows of pairs.jsonl)")
    for r in t.jsonl(R / "pairs.jsonl"):
        print("  " + json.dumps(r)[:300])

    sv = cells.get("served") or {}
    print("\nRULE-BG part 5, the numbers of lines a, c, d, e, f per arm beside the served arm (readings fixed in tt-project/t1372/NOTES.md before any arm was measured;")
    print("line b and the class come from the strips). c: an arm mean at or under 0.97 of the served mean at a frame is worse; d: at or over 1.03 of the served head-window flicker is worse;")
    print("f: more than 2.0 grey levels under the served arm on the head window is darker.")
    for tag, title, _, _ in arms:
        got = cells.get(tag) or {}
        if tag in ("console", "served") or not got:
            continue
        print(f"  [{tag}] {title}")
        if len(got) < 3 or len(sv) < 3:
            print(f"    only {len(got)} of 3 seeds (served {len(sv)}): not judged")
            continue
        a = []
        for s in (42, 43, 44):
            k = got[s]["m1"].get("kept_min")
            a.append(f"s{s} {fmt(k, 5, 3)} against {REF[s] - 0.05:.2f} " + ("-" if k is None else "holds" if k >= REF[s] - 0.05 else "MISS"))
        print("    a  " + "; ".join(a))
        for name, folder, key, lim in (("c  head fur", "pf-fur", "detail", None), ("   chest fur (not a rule line)", "pf-chest", "detail", None)):
            out = []
            for f in (8, 24, 120):
                x, y = mean([(c["pf"][folder].get(key) or {}).get(f) for c in got.values()]), mean([(c["pf"][folder].get(key) or {}).get(f) for c in sv.values()])
                out.append(f"f{f} {fmt(x, 4, 2)} / served {fmt(y, 4, 2)}" + ("" if None in (x, y) or not y else f" = {x / y:.2f} " + ("holds" if x / y > 0.97 else "MISS")))
            print(f"    {name}: " + "; ".join(out))
        for name, g in (("d  flicker head window", lambda c: c["pf"]["pf-fur"].get("flicker")), ("   flicker whole frame (judged too)", lambda c: c["pf"]["pf-m16"].get("flicker")),
                        ("   flicker sign text (beside)", lambda c: (c["first"] or {}).get("text"))):
            x, y = mean([g(c) for c in got.values()]), mean([g(c) for c in sv.values()])
            print(f"    {name}: {fmt(x, 4, 2)} / served {fmt(y, 4, 2)}" + ("" if None in (x, y) or not y else f" = {x / y:.2f} " + ("holds" if x / y < 1.03 else "MISS")))
        ducks = [sum(1 for c in cs.values() if (c["head"].get("D") or 0) >= 3) for cs in (got, sv)]
        print(f"    e  head duck (D >= 3 px): {ducks[0]} seeds / served {ducks[1]} " + ("holds" if ducks[0] <= ducks[1] else "MISS")
              + "; D per seed " + " ".join(f"s{s} {fmt(got[s]['head'].get('D'), 4, 1)}" for s in (42, 43, 44)))
        for name, folder in (("f  luma head window", "pf-fur"), ("   luma whole frame (judged too)", "pf-m16")):
            out = []
            for f in (8, 24, 120):
                x, y = mean([(c["pf"][folder].get("luma") or {}).get(f) for c in got.values()]), mean([(c["pf"][folder].get("luma") or {}).get(f) for c in sv.values()])
                out.append(f"f{f} {fmt(x, 5, 1)} / served {fmt(y, 5, 1)}" + ("" if None in (x, y) else f" = {x - y:+.1f} " + ("holds" if x - y >= -2.0 else "MISS")))
            print(f"    {name}: " + "; ".join(out))
        if part == "A":
            print("    RULE-MYSTIC-ADD-1 fur lines 2.09 / 2.15 / 2.01 (raw export, head window): " + " / ".join(
                fmt(mean([(c["pf"]["pf-fur"].get("detail") or {}).get(f) for c in got.values()]), 4, 2) for f in (8, 24, 120))
                + "; pose12 per seed " + " ".join(f"s{s} {fmt(got[s]['head'].get('pose12'), 4, 1)}" for s in (42, 43, 44))
                + "; seconds per clip " + " ".join(f"s{s} {fmt((got[s]['rec'] or {}).get('render_s'), 5, 1)}" for s in SEEDS) + " against the 14.10 s line")

    print()
    for src in sorted({a[2] for a in arms if a[0] != "console"}):
        names = [f"{stem}-s{s}" for tag, _, sr, stem in arms if sr == src and tag != "console" for s in SEEDS]
        t61.seconds(src, names)
        for n in names:
            try:
                rec = json.loads((src / f"{n}.json").read_text())
                st, sec, whole = rec.get("step_s") or [], rec.get("sections_s") or {}, rec.get("render_s")
                tot = sum(v for v in sec.values() if isinstance(v, (int, float))) if isinstance(sec, dict) else None
                print(f"  reconcile {n}: forwards {len(st)} sum {sum(st):.2f} s; stages sum {fmt(tot, 6, 2)} s; clip {whole} s; left over {fmt(None if tot is None or whole is None else whole - tot, 6, 2)} s")
            except (OSError, ValueError, TypeError):
                pass
    for src in (LX, HF, V1T):
        for e in sorted(src.glob("*.error")) if part == ("B" if src == V1T else "A") else []:
            print(f"REFUSED {e.name}: {e.read_text()[:400].strip()}")


def top(out, frame, rows):
    sys.path.insert(0, str(HERE.parent / "t1361"))
    from PIL import Image, ImageDraw
    from signfind import grab, nframes

    w, h, ncol = 672, 230, 3
    sheet = Image.new("RGB", (w * ncol, h * ((len(rows) + ncol - 1) // ncol)), (20, 20, 20))
    d = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows):
        label, path = row.split("=", 1)
        x, y = (i % ncol) * w, (i // ncol) * h
        try:
            k = min(nframes(path) - 1, frame)
            im = Image.fromarray(list(grab(path, [k]))[0]).resize((1344, 768), Image.BICUBIC).crop((0, 0, 1344, 460)).resize((w, h), Image.BICUBIC)
            sheet.paste(im, (x, y))
        except Exception as e:  # a clip that cannot be read is named in its panel
            d.text((x + 4, y + 30), repr(e)[:100], fill=(255, 60, 60))
        label = f"{label} f{frame}"
        d.rectangle([x, y, x + 8 + 7 * len(label), y + 13], fill=(0, 0, 0))
        d.text((x + 4, y + 1), label, fill=(255, 255, 255))
    sheet.save(out, quality=85)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 2 and a[0] == "table" and a[1] in PARTS:
        table(a[1])
    elif len(a) >= 4 and a[0] == "top":
        top(a[1], int(a[2]), a[3:])
    else:
        sys.exit(__doc__)
