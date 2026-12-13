#!/usr/bin/env python3
"""table1777.py: the table writer of measure1777.sh (FastH3 task 1777). It reads what task 1712's scripts printed.

  table1777.py check <results.jsonl> <clip>...                 exit 0 when every clip has a timed row without error
  table1777.py campairs <W> <as mode> <arm mode> <seeds>       prints `<label> <as served.mp4> <arm.mp4>` for the seeds
                                                               whose two cameras move 0.5 px a frame or more (line C)
  table1777.py table <label> <src> <W> <out dir> <as mode> <arm mode> <seeds>     writes <W>/TABLE.md

<W> is measure1777.sh's work folder of one label and one kind of measured file; <seeds> is 44,42,43; a mode is a clip
name without its seed (em-ex4fl-10-f4-eu). Hold or miss of lines A, B1 and B2 is the word tt-project/t1712/lines1712.py
printed. This file applies only the bars RULE.txt leaves to the reader: B3 (2.0 grey levels), C (0.5 px a frame, 1.10,
0.7) and, for line D, the per-seed floor of the record that tt-project/t1712/lineD1712.py holds (the script is loaded
unchanged; only the folder of VBench logs it reads is swapped for this pair's).
"""
import ast
import glob
import json
import os
import re
import runpy
import subprocess
import sys
import time

P = "/home/smarton/fasth3/tt-metal/tt-project"
T12 = P + "/t1712"
M12 = "/home/smarton/fasth3/data/t1712/measures"
DIMS = ("subject_consistency", "background_consistency", "imaging_quality")
KIND = {"em-ex4fl-10-f4-eu": "emfl", "em-ex4s-10-f8r3-2p": "ems2p", "em-ex4s-10-f6-eu": "ems1p", "mys-ex4s-10-f8-eu": "mys"}
RULE12 = {"emfl": "em-b", "ems2p": "em-a", "ems1p": "em-a", "mys": "mys"}
SEEDLINE = re.compile(
    r"\s+seed (\d+)\s+A text ([\d.]+) leaves ([\d.]+) \((holds|MISSED)\) \| B1 offset f0 (\S+) f8 (\S+) f24 (\S+) f120 (\S+), "
    r"ends dark/bright (.*?) \((holds|MISSED)\) \| B2 soft f8 ([\d.]+) f24 ([\d.]+) \((holds|MISSED)\)(?: \| last frame PSNR ([\d.]+) dB)?"
)


def rows_of(path):
    """Last timed row per clip of a results.jsonl."""
    out = {}
    if os.path.exists(path):
        for l in open(path, errors="replace"):
            l = l.strip()
            if not l:
                continue
            try:
                r = json.loads(l)
            except ValueError:
                continue
            if r.get("clip") and not r.get("warm_up_clip"):
                out[r["clip"]] = r
    return out


def parse_lines(path):
    """{(mode, seed): values} from what lines1712.py (or tmp/lines2dp.py) printed."""
    out, mode = {}, None
    if not os.path.exists(path):
        return out
    for l in open(path, errors="replace"):
        if l.startswith("== "):
            mode = l[3:].strip()
            continue
        m = SEEDLINE.match(l)
        if not (m and mode):
            continue
        g = m.groups()
        out[(mode, int(g[0]))] = {
            "text": float(g[1]), "leaves": float(g[2]), "a": g[3] == "holds", "off": [float(x) for x in g[4:8]],
            "ends": [(int(n), float(d), float(b)) for n, d, b in re.findall(r"f(\d+) ([+-][\d.]+)/([+-][\d.]+)", g[8])],
            "b1": g[9] == "holds", "soft": (float(g[10]), float(g[11])), "b2": g[12] == "holds",
            "psnr": float(g[13]) if g[13] else None,
        }  # fmt: skip
    return out


def b3_of(w, clip):
    f = "%s/b3/%s.txt" % (w, clip)
    if os.path.exists(f):
        for l in open(f, errors="replace"):
            if "frame mean luma minus" in l and "{" in l:
                try:
                    return ast.literal_eval(l[l.index("{"):])
                except (ValueError, SyntaxError):
                    return None
    return None


def last_json(path):
    r = None
    if os.path.exists(path):
        for l in open(path, errors="replace"):
            if l.strip().startswith("{"):
                try:
                    r = json.loads(l)
                except ValueError:
                    pass
    return r


def bg_one(w, clip):
    return last_json("%s/bg/one-%s.jsonl" % (w, clip))


def bg_pair(w, label):
    f = "%s/bg/pairs.jsonl" % w
    r = None
    if os.path.exists(f):
        for l in open(f, errors="replace"):
            try:
                d = json.loads(l)
            except ValueError:
                continue
            if d.get("label") == label:
                r = d
    return r


def vb_of(w, tag, seed):
    f = "%s/vb/vb-%s-s%d.log" % (w, tag, seed)
    if os.path.exists(f):
        vb = [l for l in open(f, errors="replace") if l.startswith("VB ")]
        if vb:
            try:
                d = json.loads(vb[-1][3:])
            except ValueError:
                return None
            if all(k in d for k in DIMS):
                return [float(d[k]) for k in DIMS]
    return None


def line_d(w, tag, kind, vals):
    """lineD1712.py, unchanged, reading this arm's VBench rows as rows of <kind>; task 1712's HyperFlow rows stay
    beside them (its "beside HyperFlow 8" part reads those)."""
    view = "%s/vbview/%s" % (w, tag)
    os.makedirs(view, exist_ok=True)
    for f in glob.glob(view + "/vb-*.log"):
        os.remove(f)
    files = [f for f in sorted(glob.glob(M12 + "/vb-hf*.log"))]
    for s, v in vals.items():
        f = "%s/vb-%s-s%d.log" % (view, kind, s)
        d = {"tag": "t1712-%s-s%d" % (kind, s)}
        d.update(zip(DIMS, v))
        with open(f, "w") as o:
            o.write("VB " + json.dumps(d) + "\n")
        files.append(f)
    real = glob.glob

    def fake(pat, *a, **k):
        return list(files) if pat == M12 + "/vb-*.log" else real(pat, *a, **k)

    glob.glob = fake
    try:
        ns = runpy.run_path(T12 + "/lineD1712.py", run_name="lineD1712")
    finally:
        glob.glob = real
    return ns, ns["read"](kind)


def hm(ok):
    return "holds" if ok else "**MISS**"


def row(cells, n):
    cells = [str(c) for c in cells]
    return "| " + " | ".join(cells + [""] * (n - len(cells))) + " |"


def fnum(v, fmt="%.2f"):
    return "-" if v is None else fmt % v


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def cmd_check(a):
    rows, bad = rows_of(a[0]), []
    for c in a[1:]:
        r = rows.get(c)
        if r is None:
            bad.append(c + ": no timed row")
        elif r.get("error") or r.get("export_error"):
            bad.append(c + ": row has an error")
        elif not isinstance(r.get("call_s"), (int, float)):
            bad.append(c + ": no seconds")
    for b in bad:
        print("table1777 check: " + b)
    sys.exit(1 if bad else 0)


def cmd_campairs(a):
    w, as_mode, arm_mode = a[0], a[1], a[2]
    for s in [int(x) for x in a[3].split(",")]:
        ca, cb = "%s-s%d" % (as_mode, s), "%s-s%d" % (arm_mode, s)
        ra, rb = bg_one(w, ca), bg_one(w, cb)
        if ra and rb and min(ra.get("cam_px", 0), rb.get("cam_px", 0)) >= 0.5:
            print("s%d %s/enc/%s.mp4 %s/enc/%s.mp4" % (s, w, ca, w, cb))


def cmd_table(a):
    label, src, w, out, as_mode, arm_mode = a[:6]
    seeds = [int(x) for x in a[6].split(",")]
    fl = "ex4fl-" in as_mode
    res = rows_of(out + "/results.jsonl")
    lines = parse_lines(w + "/lines.txt")
    fine = parse_lines(w + "/lines2dp.txt")
    kind = KIND.get(as_mode)
    arms = (("as", "as served", as_mode), ("arm", "arm", arm_mode))

    # task 1712's own read of the as-served clips, from its rule file through its script (one encode)
    rec = {}
    f12 = "%s/%s.rule.txt" % (M12, RULE12.get(kind, "-"))
    if os.path.exists(f12):
        try:
            txt = subprocess.run([sys.executable, T12 + "/lines1712.py", f12], capture_output=True, text=True, timeout=120).stdout
            tmp = w + "/lines.t1712.txt"
            open(tmp, "w").write(txt)
            rec = {k: v for k, v in parse_lines(tmp).items() if k[0] == as_mode}
        except (OSError, subprocess.SubprocessError):
            rec = {}

    def c_text(s):
        ra, rb = bg_one(w, "%s-s%d" % (as_mode, s)), bg_one(w, "%s-s%d" % (arm_mode, s))
        if not (ra and rb):
            return None, "not read"
        cams = "camera %.3f / %.3f px a frame" % (ra.get("cam_px", 0), rb.get("cam_px", 0))
        if min(ra.get("cam_px", 0), rb.get("cam_px", 0)) < 0.5:
            return None, "still camera (%s)" % cams
        p = bg_pair(w, "s%d" % s)
        if not p or p.get("ratio_own") is None:
            return False, "unreadable (no ratio_own; %s)" % cams
        sa, sb = p["dense"].get("static_frac"), p["arm"].get("static_frac")
        ok = p["ratio_own"] <= 1.10 and (not sa or (sb or 0) >= 0.7 * sa)
        return ok, "ratio_own %.3f, static_frac %.3f against %.3f: %s" % (p["ratio_own"], sb or 0, sa or 0, hm(ok))

    head = ("| seed | clip | A text | A leaves | A: each at most 0.15 | B1 offset f0 / f8 / f24 / f120 | B1 ends, largest | "
            "B1: each at most 2.0 | B2 soft f8 / f24 | B2: each at least 0.90 | B3 last frame offset | B3: at most 2.0 | "
            "last frame PSNR | C background | lines missed (A to C) | seconds | denoise s | load1 | tree |")  # fmt: skip
    ncol = head.count("|") - 1
    t = [head, "|" + " --- |" * ncol]
    val = {}
    for s in seeds:
        for tag, name, mode in arms:
            clip = "%s-s%d" % (mode, s)
            v, v2, r = lines.get((mode, s)), fine.get((mode, s)), res.get(clip, {})
            b3, miss = b3_of(w, clip) if fl else None, []
            cok, ctxt = c_text(s)
            if v is None:
                t.append(row([s, "%s: %s" % (name, clip), "not measured"], ncol))
                continue
            o = (v2 or v)["off"]
            e = (v2 or v)["ends"]
            worst = max([abs(x) for _, d, b in e for x in (d, b)] or [0.0])
            for k, ok in (("A", v["a"]), ("B1", v["b1"]), ("B2", v["b2"])):
                if not ok:
                    miss.append(k)
            b3ok = None
            if fl:
                b3ok = b3 is not None and abs(b3.get("last", 99)) <= 2.0
                if not b3ok:
                    miss.append("B3" if b3 is not None else "B3 not read")
            if cok is False:
                miss.append("C")
            st = r.get("stages") or {}
            ld = r.get("load1", (r.get("host") or {}).get("load1"))
            val[(tag, s)] = {"text": v["text"], "leaves": v["leaves"], "b1": max(abs(x) for x in o), "ends": worst, "f8": v["soft"][0],
                             "f24": v["soft"][1], "b3": abs(b3["last"]) if b3 else None, "sec": r.get("call_s"), "miss": miss}  # fmt: skip
            t.append(row([
                s, "%s: %s" % (name, clip), "%.2f" % v["text"], "%.2f" % v["leaves"], hm(v["a"]), " / ".join("%+.2f" % x for x in o),
                "%.2f" % worst, hm(v["b1"]), "%.2f / %.2f" % v["soft"], hm(v["b2"]),
                ("%+.2f" % b3["last"]) if b3 else ("-" if not fl else "not read"), "-" if not fl else hm(b3ok), fnum(v["psnr"], "%.1f dB"),
                ctxt, ", ".join(miss) or "none", fnum(r.get("call_s"), "%.2f"), fnum(st.get("denoise_span_s"), "%.2f"), fnum(ld, "%.1f"),
                (r.get("tree") or r.get("overlay_commit") or "-")[:12]], ncol))  # fmt: skip
        v = rec.get((as_mode, s))
        if v:
            worst = max([abs(x) for _, d, b in v["ends"] for x in (d, b)] or [0.0])
            t.append(row([
                s, "as served, task 1712's own read (its one encode)", "%.2f" % v["text"], "%.2f" % v["leaves"], hm(v["a"]),
                " / ".join("%+.1f" % x for x in v["off"]), "%.1f" % worst, hm(v["b1"]), "%.2f / %.2f" % v["soft"], hm(v["b2"]), "", "",
                fnum(v["psnr"], "%.1f dB")], ncol))  # fmt: skip

    d = ["| seed | A text | A leaves | B1 largest offset size | B1 largest end | B2 f8 | B2 f24 | B3 offset size | seconds | lines the arm misses | lines as served misses |",
         "|" + " --- |" * 11]  # fmt: skip
    keys = ("text", "leaves", "b1", "ends", "f8", "f24", "b3", "sec")
    for s in seeds:
        x, y = val.get(("as", s)), val.get(("arm", s))
        if x and y:
            d.append("| %d | %s | %s | %s |" % (s, " | ".join("-" if x[k] is None or y[k] is None else "%+.2f" % (y[k] - x[k]) for k in keys),
                                                ", ".join(y["miss"]) or "none", ", ".join(x["miss"]) or "none"))  # fmt: skip
    m = []
    for tag, name, mode in arms:
        vs = [val[(tag, s)] for s in seeds if (tag, s) in val]
        if vs:
            m.append("- %s, mean of %d: A text %s leaves %s, B1 largest offset size %s, B2 f8 %s f24 %s%s, seconds %s" % (
                name, len(vs), fnum(mean(v["text"] for v in vs)), fnum(mean(v["leaves"] for v in vs)), fnum(mean(v["b1"] for v in vs)),
                fnum(mean(v["f8"] for v in vs)), fnum(mean(v["f24"] for v in vs)),
                (", B3 offset size " + fnum(mean(v["b3"] for v in vs))) if fl else "", fnum(mean(v["sec"] for v in vs))))  # fmt: skip

    # line D
    vb = {tag: {s: vb_of(w, tag, s) for s in seeds} for tag, _, _ in arms}
    scored = sum(1 for tag in vb for s in seeds if vb[tag][s])
    dl = ["## Line D (VBench subject / background / imaging; %d of %d clips scored)" % (scored, 2 * len(seeds)), ""]
    if not scored:
        dl += ["Not scored yet. `tt-project/harness/bin/fasth3-score --list %s/vbench.list`, then `tt-project/t1777/measure1777.sh --foldD %s`."
               % (os.path.dirname(w), label)]  # fmt: skip
    else:
        floor, note = None, "no record row for this job kind: values only, no line"
        blocks = []
        for tag, name, mode in arms:
            got = {s: v for s, v in vb[tag].items() if v}
            if not (kind and got):
                continue
            try:
                ns, o = line_d(w, tag, kind, got)
            except Exception as e:  # the table is still written without the fold
                blocks.append("%s: lineD1712.py could not be read (%s)" % (name, e))
                continue
            if kind in ns["MULTI"]:
                floor = [rm - sp for rm, sp in ns["MULTI"][kind][1:]]
                note = "floor = record mean minus the record's seed spread (%s), put to each seed here; RULE.txt puts it to the three-seed mean" % ns["MULTI"][kind][0]
            elif kind in ns["ONE"]:
                floor = [x * 0.99 for x in ns["ONE"][kind][1:]]
                note = "floor = 0.99 x the record's seed-44 clip (%s); RULE.txt puts it to seed 44 only" % ns["ONE"][kind][0]
            b = ["%s, read as `%s` (%s): %d of %d seeds" % (name, kind, o["name"], o["n"], len(seeds))]
            if o["mean"]:
                b.append("  mean of %d: %s" % (o["n"], ns["f3"](o["mean"])))
            if o["record"]:
                b.append("  record: %s" % o["record"])
            b += ["  " + x for x in o["parts"]] + ["  line D by lineD1712.py: %s" % o["line"]]
            blocks.append("\n".join(b))
        dl += ["| seed | clip | subject | background | imaging | against the floor |", "| --- | --- | --- | --- | --- | --- |"]
        for s in seeds:
            for tag, name, mode in arms:
                v = vb[tag][s]
                if not v:
                    dl.append("| %d | %s | not scored | | | |" % (s, name))
                    continue
                fl_txt = "no line"
                if floor:
                    low = [DIMS[i].split("_")[0] for i in range(3) if v[i] < floor[i]]
                    fl_txt = ("**under**: " + ", ".join(low)) if low else "holds"
                dl.append("| %d | %s | %.4f | %.4f | %.4f | %s |" % (s, name, v[0], v[1], v[2], fl_txt))
            x, y = vb["as"][s], vb["arm"][s]
            if x and y:
                dl.append("| %d | arm minus as served | %+.4f | %+.4f | %+.4f | |" % (s, y[0] - x[0], y[1] - x[1], y[2] - x[2]))
        dl += ["", ("Floor: %s." % " / ".join("%.4f" % x for x in floor)) if floor else "No floor.", "Note: " + note + ".",
               "The arm has no row of its own in lineD1712.py: it is read against the record of the as-served row (same model and job kind).",
               "", "```"] + blocks + ["```"]  # fmt: skip

    r0 = res.get("%s-s%d" % (as_mode, seeds[0]), {})
    if src == "frames":
        what = ("the one encode of the lossless frames (x264 veryfast crf 17), made by task 1712's ruleA1712.sh: the same kind of file "
                "as task 1712's rows")  # fmt: skip
    else:
        what = ("**the tree's own mp4 as delivered, NOT task 1712's one encode** (the lossless frames were not pulled). Both arms are "
                "read on the same kind of file, so the pair is fair; against task 1712's table only luma (B1, B3) carries over, "
                "flicker (A), sharpness (B2) and imaging quality (D) move with the encode. The rows \"task 1712's own read\" show by how much")  # fmt: skip
    cons = ""
    try:
        e = json.load(open(P + "/t1745/eq1745.json")).get(kind, {}).get("lines", {})
        cons = " Console as delivered, seeds 44 / 42 / 43: text %s, leaves %s." % (
            " ".join("%.2f" % x for x in e["flick text"]["Console delivered"]), " ".join("%.2f" % x for x in e["flick leaves"]["Console delivered"]))  # fmt: skip
    except (OSError, ValueError, KeyError, TypeError):
        pass
    doc = [
        "# Task 1777, pair %s: task 1712's lines per seed, as served against the arm" % label, "",
        "luma lines are read on raw clips; the serving host corrects them for users (its host step lifts ErosMax turbo clips that start from a picture: the serving project's note ef44cc1f011300cf, data)", "",
        "Written %s by tt-project/t1777/measure1777.sh." % time.strftime("%Y-%m-%d %H:%M PST", time.localtime()),
        "- As served: `%s`. Arm: `%s`. Seeds %s. Job %s, tree %s, build %s." % (
            as_mode, arm_mode, ", ".join(map(str, seeds)), r0.get("job", "-"), (r0.get("tree") or r0.get("overlay_commit") or "-")[:12], r0.get("build", "-")),
        "- Measured file: %s." % what,
        "- Model card: the 10Eros-Max card's own recipe is two passes of 8 small + 3 full forwards. The arms here are stream "
        "cut of it: 2 small + 2 full (`f2r2-2p`), against one pass of 4 as served (`f4-eu`). VBench rows: device backend: wide sweeps and first reads; CPU scoring: any line within 0.002 of its bar and every figure on a page against Console.",
        "- Lines: tt-project/t1712/RULE.txt, read by task 1712's scripts as they are (ruleA1712.sh with first.py, dark.py and "
        "lastA1712.py; lines1712.py; tmp/b3.py; tt-project/t990/bgstab.py; stillsA1712.py). Hold or miss of A, B1 and B2 is "
        "lines1712.py's word; B1 offsets are printed with two decimals by tmp/lines2dp.py.",
        "- Each seed is held to the bar by itself and no mean decides a line. RULE.txt reads line A on seed 44 and then on the "
        "three-seed mean and lines C and D on the three-seed mean; the means are under the table to compare with task 1712's rows only.",
        "- Line A was re-set at 03:08 PST 12-13 by task 1745 (against TT Console LightX2V at equal encode, "
        "tt-project/t1745/RULE-add-console-1213.txt); that read is task 1745's and is not made here. The fixed 0.15 is the bar below.%s" % cons,
        "- Seconds: device seconds of the call (`call_s` of results.jsonl), warm-up clips left out. Seconds are no part of a line.",
        "- Line E: still sheets in `%s/stills/`, playable pairs in the pairs folder; by eye, no figure here." % w, "",
    ] + t + ["", "## Arm minus as served, same seed", ""] + d + ["", "## Means over the seeds (to compare with task 1712's rows; not a verdict)", ""] + m + [""] + dl + [""]  # fmt: skip
    tmp = w + "/TABLE.md.tmp"
    open(tmp, "w").write("\n".join(doc))
    os.replace(tmp, w + "/TABLE.md")
    print("table1777: wrote %s/TABLE.md (%d of %d clips with lines, %d of %d scored)" % (w, len(val), 2 * len(seeds), scored, 2 * len(seeds)))


if __name__ == "__main__":
    os.environ["TZ"] = "America/Los_Angeles"
    time.tzset()
    cmds = {"check": cmd_check, "campairs": cmd_campairs, "table": cmd_table}
    if len(sys.argv) < 3 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    cmds[sys.argv[1]](sys.argv[2:])
