#!/usr/bin/env python3
"""table1361.py (task 1361): the text tables post1361.sh writes. Run with python -I, no heavy work.

  mystic                 the RULE-MYSTIC-ADD-1 rows of task 1352's table (table1352.py, same arithmetic) for the arms
                         e (2e Euler both passes), d (2m Euler small pass, LCM refine), f (lc one pass LCM) beside C (served
                         8+3) and D (dense), read from /home/smarton/fasth3/private/bg-kept/add1; stdout
  erosmax                one line per ErosMax 4-forward clip of /home/smarton/fasth3/private/bg-kept/erosmax4; stdout
  seconds SRC NAME...    render_s and the per-step times of each NAME.json found in SRC; stdout
  dark                   frame 0 / 8 / 24 / 120 luma of the seed 44 clips (small passes alone and finals); stdout
"""
import contextlib
import importlib.util
import io
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BK = Path("/home/smarton/fasth3/private/bg-kept")
D = Path("/home/smarton/fasth3/data/t1361")
OUT52 = Path("/home/smarton/fasth3/data/t1352/out/v1tm025")
ARMS_TSV = D / "m1/arms.tsv"


def load():
    spec = importlib.util.spec_from_file_location("table1352", HERE.parent / "t1352" / "table1352.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def now():
    return subprocess.run(["date", "+%Y-%m-%d %H:%M PST"], capture_output=True, text=True, env={"TZ": "America/Los_Angeles"}).stdout.strip()


def mystic():
    t = load()
    R, SRC, P = BK / "add1", D / "out/v1tm025", t.P
    t.R, t.SRC = R, SRC
    t.ARMS = {k: t.ARMS[k] for k in ("K", "C", "dm", "e", "D")}
    t.ARMS["lc"] = (P + "-f8-lc-s%d", "f-onePassLCM  one pass, LCM, full size")
    t.NEW = ("dm", "e", "lc")
    t.KEYS = {"dm": "no request key: the small pass's sampler alone is the driver's (arm 2m)", "e": "MINIMAX_H3_SAMPLER=euler",
              "lc": "one pass at full size, LCM sampler (arm lc)"}
    t.flicker_source = lambda: None
    first_record = t.record

    def record(arm, seed, tag=""):  # an arm's clip that is only in task 1352's folder (2m at seed 44) counts too
        r = first_record(arm, seed, tag)
        if r is None and arm in t.NEW:
            try:
                return json.loads((OUT52 / (t.name(arm, seed) + tag + ".json")).read_text())
            except (OSError, ValueError):
                return None
        return r

    t.record = record
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        t.main()
    lines = buf.getvalue().splitlines()
    for i, line in enumerate(lines):
        if line.startswith("TABLE of task 1352"):
            lines[i] = (f"TABLE of task 1361 (RULE-MYSTIC-ADD-1 rows of the arms e eulerBoth, d eulerSmall and f onePassLCM beside C, the served 8+3, "
                        f"and D, one pass dense; task 1352's code and arithmetic), written {now()}")
        elif line.startswith("rules: "):
            lines[i] = ("rules: /home/smarton/fasth3/private/blur-mystic/RULE-MYSTIC-ADD-1.txt (pass line), RULE-MYSTIC.txt (second view); "
                        "task 1352's seconds line and flicker-source section are not in this table")
        elif line.startswith("   playable pairs"):
            lines[i] = "   playable pairs (served 8+3 left, arm right, frame difference rows under each): " + str(BK / "pairs")
    print("\n".join(lines))


def num(x, w=7, d=2):
    return " " * (w - 1) + "-" if x is None else f"{x:{w}.{d}f}"


def m1rows():
    rows = {}
    if ARMS_TSV.exists():
        for line in ARMS_TSV.read_text().splitlines():
            p, _, j = line.partition("\t")
            try:
                rows[p] = json.loads(j)
            except ValueError:
                pass
    return rows


def darkvals(path):
    """first.py's frame 0 / 8 / 24 / 120 mean luma (frame 0 as printed, later frames = frame 0 + the printed change)."""
    try:
        m = re.search(r"dark ([\d.]+) \|([^|]*)\|", Path(path).read_text())
    except OSError:
        return {}
    if not m:
        return {}
    f0 = float(m.group(1))
    d = {0: f0}
    for kv in m.group(2).split():
        a, _, b = kv.partition(":")
        if a.isdigit() and b:
            d[int(a)] = f0 + float(b)
    return d


def erosmax():
    t = load()
    E, SRC, P = BK / "erosmax4", D / "out/v1t", "v1t-ex4s-10"
    t.R = E
    m1 = m1rows()
    rows = {r["name"]: r for r in t.jsonl(E / "rows.jsonl")}
    print(f"TABLE of task 1361, ErosMax 4 forwards ({P}-f4-2p = 4 small + 3 full forwards, the served recipe; {P}-f4-eu = one pass, 4 Euler, the 11-28 recipe), written {now()}")
    print("clips 10 s 1344x768 24 fps, hedgehog ex4 start picture, same start noise per seed; raw export x264 veryfast crf 17 mbtree=0; tools /home/smarton/chat-run/perframe.py and first.py")
    print("fur = perframe.py detail in BOX=100,330,320,240 MARGIN=16 at frames 8 / 24 / 120 (share of the start picture's fine detail); wh = the same, whole frame MARGIN=16;")
    print("flick / still = still-pixel flicker and the still share in % (whole frame, MARGIN=16); lum = perframe.py grey levels against the start picture at frames 0 / 8 / 24 / 120;")
    print("abs = first.py mean luma of the whole frame at frames 0 / 8 / 24 / 120; text / leaves = first.py static windows (T1352=1);")
    print("headD / pose12 = head row of measure1334.py rows (D = largest drop in px over frames 1-8, pose12 = head move at frames 1-2);")
    print("k25..kmin = bgkept.py share of the start frame's background still there at 25 / 50 / 75 / 100 % of the clip and the lowest (m1/arms.tsv); render_s = pipeline call on blx04")
    cols = []  # (heading, decimals, getter)
    for tag, folder in (("fur", "pf-fur"), ("wh", "pf-m16")):
        for f in (8, 24, 120):
            cols.append((f"{tag}{f}", 2, lambda c, folder=folder, f=f: ((c["pf"][folder] or {}).get("detail") or {}).get(f)))
    cols.append(("flick", 2, lambda c: (c["pf"]["pf-m16"] or {}).get("flicker")))
    cols.append(("still", 0, lambda c: (c["pf"]["pf-m16"] or {}).get("still")))
    for f in (0, 8, 24, 120):
        cols.append((f"lum{f}", 1, lambda c, f=f: ((c["pf"]["pf-m16"] or {}).get("luma") or {}).get(f)))
    for f in (0, 8, 24, 120):
        cols.append((f"abs{f}", 1, lambda c, f=f: c["abs"].get(f)))
    cols += [("text", 2, lambda c: (c["first"] or {}).get("text")), ("leaves", 2, lambda c: (c["first"] or {}).get("leaves")),
             ("headD", 1, lambda c: c["head"].get("D")), ("pose12", 1, lambda c: c["head"].get("pose12"))]
    for x in ("kept_25", "kept_50", "kept_75", "kept_100", "kept_min"):
        cols.append(("k" + x[5:], 3, lambda c, x=x: c["m1"].get(x)))
    cols.append(("render_s", 1, lambda c: (c["rec"] or {}).get("render_s")))
    print(f"{'clip':24}" + "".join(f"{h:>9}" for h, _, _ in cols))
    for arm in ("f4-2p", "f4-eu"):
        for s in (43, 42, 44):
            n = f"{P}-{arm}-s{s}"
            try:
                rec = json.loads((SRC / f"{n}.json").read_text())
            except (OSError, ValueError):
                rec = None
            c = {"rec": rec, "pf": {f: t.pf(f, n) for f in ("pf-fur", "pf-m16")}, "first": t.first(n), "abs": darkvals(E / "first" / f"{n}.txt"),
                 "head": (rows.get(n) or {}).get("head") or {}, "m1": m1.get(str(E / "clips" / f"{n}.mp4")) or {}}
            if not (rec or c["pf"]["pf-fur"] or c["pf"]["pf-m16"]):
                continue
            short = n[len("v1t-"):]
            print(f"{short:24}" + "".join(num(g(c), 9, d) for _, d, g in cols))


def steps(rec):
    st, n1 = rec.get("step_s") or [], rec.get("lowres_forwards") or 0
    out = []
    for tag, part in (("small", st[:n1]), ("full", st[n1:])):
        if len(part) >= 2:
            out.append(f"{tag} {len(part)} forwards, first {part[0]:.3f} s, steady median {statistics.median(part[1:]):.3f} s")
        elif part:
            out.append(f"{tag} {len(part)} forward {part[0]:.3f} s")
    return "; ".join(out)


def seconds(src, names):
    print(f"SECONDS per clip on blx04 (the pipeline call, from each clip's .json in {src}), written {now()}")
    print("per-step times: step_s of the record, the small pass's forwards first; no warm-up clip is marked here, so a block's first clip may include compile time")
    for n in names:
        try:
            rec = json.loads((Path(src) / f"{n}.json").read_text())
        except (OSError, ValueError):
            continue
        sec = rec.get("sections_s")
        print(f"{n}  render_s {rec.get('render_s')}  sampler {rec.get('sampler')} (small {rec.get('sampler_small')}, refine {rec.get('sampler_refine')})")
        print(f"    step_s {[round(x, 3) for x in rec.get('step_s') or []]}")
        print(f"    {steps(rec)}")
        print(f"    sections_s {sec}")


def dark():
    R, P = BK / "add1", "v1tm025-ex4s-10"
    items = [("f8-se-s44  Euler small pass alone (896x512, resized up)", "fs-m16/SE-s44", "fs-first/SE-s44"),
             ("f8-sl-s44  LCM small pass alone (task 1352's clip, 896x512, resized up)", "fs-m16/S-s44", "fs-first/S-s44"),
             ("f8-2m-s44  final, Euler small pass + LCM refine", f"pf-m16/{P}-f8-2m-s44", f"first/{P}-f8-2m-s44"),
             ("f8-2p-s44  final, served 8+3 (C)", f"pf-m16/{P}-f8-2p-s44", f"first/{P}-f8-2p-s44"),
             ("f8-2e-s44  final, Euler in both passes", f"pf-m16/{P}-f8-2e-s44", f"first/{P}-f8-2e-s44")]
    fr = (0, 8, 24, 120)
    print(f"Brightness at seed 44 (mean luma per clip at frames 0, 8, 24, 120), written {now()}")
    print("pf = perframe.py luma row (grey levels of the clip's Y against the start picture, MARGIN=16); abs = first.py mean luma of the whole frame")
    print("(frame 0 as printed, later frames = frame 0 + the printed change). All clips read through the same export (x264 veryfast crf 17 mbtree=0).")
    print(f"{'clip':72}" + "".join(f"{'pf f' + str(f):>9}" for f in fr) + "".join(f"{'abs f' + str(f):>9}" for f in fr))
    for label, pfp, fp in items:
        pv, av = [None] * 4, [None] * 4
        p = R / (pfp + ".txt")
        if p.exists():
            m = re.search(r"^\s*luma\s*:(.*)$", p.read_text(), re.M)
            hdr = re.search(r"^\s*frame\s*:(.*)$", p.read_text(), re.M)
            if m and hdr:
                d = dict(zip([int(x) for x in hdr.group(1).split()], [float(x) for x in m.group(1).split()]))
                pv = [d.get(f) for f in fr]
        av = [darkvals(R / (fp + ".txt")).get(f) for f in fr]
        print(f"{label:72}" + "".join(num(x, 9, 1) for x in pv) + "".join(num(x, 9, 1) for x in av))


def main(a):
    if a and a[0] == "mystic":
        mystic()
    elif a and a[0] == "erosmax":
        erosmax()
    elif a and a[0] == "seconds" and len(a) >= 2:
        seconds(a[1], a[2:])
    elif a and a[0] == "dark":
        dark()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
