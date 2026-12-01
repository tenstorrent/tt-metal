#!/usr/bin/env python3
"""Task 1079: marks of the render-sweep clips by settings-marks/RULE.txt (amendments 1 and 2), with task 1073/1074's
tools pointed at this task's rows and folder (their files are imported, never edited). CPU only.

  m1079.py rows                    rows.json: the sweep clips on disk + the 4 control and 4 Chili gate clips, random ids
  m1079.py grab SCR                frames 0, 40, 80 of every row -> SCR/frames/<id>.npy
  m1079.py locate SCR              step 1 sheets: quarter-size frame 0 (looks/locate)
  m1079.py width SCR LOC.json      width sheets, first look (looks/width); width2: the second look's sheets
  m1079.py belly SCR LOC.json [IDS.json]   marking sheets (looks/belly; with IDS the second marking, looks/belly2)
  m1079.py check SCR WINS.json     check sheets at full size, 4 clips an image (looks/<WINS name>)
  m1079.py gate LOOK.json          the width gate on a look's readings
  m1079.py scan                    L, P, F / A of every kept window -> marks.jsonl (only windows the check look kept)
  m1079.py tex                     finenoise.py tex_ratio of every clip's export, and of Chili's two files -> tex.jsonl
  m1079.py table                   TABLE.txt and verdict.json from what is read so far (a row not read says so)
Look files (render-sweep/looks): locate.json {id: [x0, y0, x1, y1, bx, by]} (hedgehog box and belly point, frame px),
width-look1.json / width-look2.json {id: {"l": x, "r": x}}, wins-mark.json / wins-mark2.json {id: [[x, y], [x, y]]},
check1.json / check2.json {id: {"a": true, "b": false}}. Tiles carry only the random id.
"""
import json
import math
import os
import random
import statistics as st
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "t1073"), os.path.join(HERE, "..", "t1068")]
import scan1073 as sc  # noqa: E402
import sheets1073 as sh  # noqa: E402
import table1073 as tb  # noqa: E402
from ref1073 import refs  # noqa: E402

RS = "/home/smarton/fasth3/private/fine-noise/render-sweep"
LK = RS + "/looks"
SM = "/home/smarton/fasth3/private/fine-noise/size-matched"
T73 = os.path.join(HERE, "..", "t1073")
TOOLS = "/home/smarton/chat-run"
sh.HERE = sc.HERE = HERE
sh.OUT = RS
_pack = sh.pack
sh.pack = lambda tiles, cols, out, name: _pack(tiles, (1, 4) if name == "c" else cols, out, name)  # amendment 2: full size

ARMS = {  # arm: (input, what changes)
    "ctl": ("control", "nothing (this sweep's own control pair)"),
    "txtchat": ("text-handling", "prompt inside the Qwen chat turn (278 text tokens, not 270)"),
    "txtpad": ("text-handling", "prompt padded to 512 tokens with the pad token (pad rows reach the DiT)"),
    "shift6": ("shift", "video shift 6 (control 12; audio stays 3)"),
    "shift24": ("shift", "video shift 24 (control 12; audio stays 3)"),
    "fs2": ("frame-spacing", "video time positions x2 about the origin"),
    "fs05": ("frame-spacing", "video time positions x0.5 about the origin"),
    "nzphilox": ("start-noise", "CUDA-style Philox draw (assumption: equals torch's cuda randn)"),
    "nzaudio1st": ("start-noise", "same CPU generator, audio drawn before video"),
    "base": ("base-h3", "base H3 weights, 49 forwards, step cache off"),
}
INPUTS = ("control", "text-handling", "shift", "frame-spacing", "start-noise", "base-h3")
CHILI_TEX = {"chili-cals4-s42": TOOLS + "/ref/chili-cals4-ex4-t2v-10s_42.mp4", "chili-slo-s42": TOOLS + "/ref/chili-slo-ex4-t2v-10s_42.mp4",
             "chili-slo-s43": TOOLS + "/ref/chili-slo-ex4-t2v-10s_43.mp4"}
EXPORT = ("export: every sweep clip is one export, x264 veryfast crf 17 yuv420p, no sharpen, from the raw frames (a lossless "
          "x264 qp 0 copy beside it: <clip>.lossless.mp4). L, P, N are read on the first 81 frames of the lossless copy "
          "encoded the same way (crf 17), as task 1074 read its lossless rows. Chili's rows are Chili's own files.")


def name_of(arm, seed):
    return f"base-exact-49f-1344x768-dense-base-c4-s{seed}" if arm == "base" else f"turbo-exact-8f-1344x768-dense-{arm}-c4-s{seed}"


def build():
    rows = []
    for arm in ARMS:
        for seed in (42, 43):
            n = name_of(arm, seed)
            rows.append({"tag": n, "arm": arm, "klass": "main", "seed": seed, "look": f"{RS}/clips/{n}.mp4",
                         "meas": f"{RS}/clips/{n}.lossless.mp4", "kind": "enc", "export": "crf17", "size": "1344x768",
                         "render_size": "1344x768", "n_ok": True, "control": None, "gate": None})
    for r in sorted(json.load(open(f"{T73}/rows.json")), key=lambda r: r["tag"]):
        if r["control"] or r["klass"] == "gate-chili":  # the rule's 4 control and 4 Chili gate clips, for the width look only
            rows.append({"tag": r["tag"], "arm": None, "klass": "gate-chili", "seed": r["seed"], "look": r["look"], "meas": None,
                         "kind": "gate", "export": r["export"], "size": None, "render_size": None, "n_ok": False,
                         "control": None, "gate": r["control"] or r["tag"]})
    for r, i in zip(rows, random.Random(1079).sample(range(100, 1000), len(rows))):  # an id is fixed by the row's place
        r["id"] = f"m{i}"
    rows = sorted((r for r in rows if os.path.exists(r["look"])), key=lambda r: r["id"])
    json.dump(rows, open(f"{HERE}/rows.json", "w"), indent=0)
    print(len(rows), "rows:", sum(r["klass"] == "main" for r in rows), "sweep clips,", sum(bool(r["gate"]) for r in rows), "gate clips")


def rows():
    return json.load(open(f"{HERE}/rows.json"))


def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None


def loc_files(locf):
    """locate.json -> the box file the width sheets want and the belly points of the sweep clips only."""
    loc = json.load(open(locf))
    os.makedirs(LK, exist_ok=True)
    main = {r["id"] for r in rows() if r["klass"] == "main"}
    json.dump({k: v[:4] for k, v in loc.items()}, open(f"{LK}/boxes.json", "w"))
    json.dump({k: v[4:6] for k, v in loc.items() if k in main}, open(f"{LK}/belly-pts.json", "w"))
    return f"{LK}/boxes.json", f"{LK}/belly-pts.json"


def gate(lookf):
    look, ref = json.load(open(lookf)), json.load(open(f"{SM}/widths.json"))
    ok, got, lines = True, {"ours": [], "chili": []}, []
    for r in rows():
        if not r["gate"]:
            continue
        q = look.get(r["id"]) or {}
        v = q["r"] - q["l"] if q.get("l") is not None and q.get("r") is not None else None
        want = ref[r["gate"]]
        within = v is not None and abs(v / want - 1) <= 0.10
        ok &= within
        got["chili" if r["gate"].startswith("chili") else "ours"].append(v)
        lines.append(f"gate {r['gate']:18s} {r['id']}  read {v}  on record {want}  ratio {v / want if v else float('nan'):.2f}  {'ok' if within else 'OUT'}")
    rok = False
    if all(v is not None for g in got.values() for v in g) and len(got["ours"]) == 4 and len(got["chili"]) == 4:
        ratio = st.median(got["chili"]) / st.median(got["ours"])
        rok = abs(ratio / 1.41 - 1) <= 0.10
        lines.append(f"gate Chili's four / control's four: {ratio:.2f} (on record 1.41) {'ok' if rok else 'OUT'}")
    else:
        lines.append("gate: a gate clip has no reading")
    lines.append("GATE " + ("PASS" if ok and rok else "FAIL"))
    return ok and rok, lines


def kept_windows():
    """{id: windows the check look kept}, {id: status}; the second marking counts only where the first left none."""
    w1, c1, w2, c2 = (jl(f"{LK}/{n}.json") for n in ("wins-mark", "check1", "wins-mark2", "check2"))
    out, status = {}, {}
    for r in rows():
        k = r["id"]
        if r["klass"] != "main":
            continue
        if w1 is None or k not in w1 or c1 is None:
            status[k] = "pending: marking and check"
            continue
        kk = tb.kept(w1, c1, k)
        if not kk:
            if w2 is None or k not in w2:
                status[k] = "pending: second marking"
                continue
            if w2[k] and (c2 is None or k not in c2):
                status[k] = "pending: check of the second marking"
                continue
            kk = tb.kept(w2, c2 or {}, k)
        out[k], status[k] = kk, "ok" if kk else "no window"
    return out, status


def scan():
    wins, status = kept_windows()
    json.dump(wins, open(f"{LK}/wins-kept.json", "w"))
    print({s: sum(v == s for v in status.values()) for s in set(status.values())}, flush=True)
    sc.main(f"{LK}/wins-kept.json", f"{RS}/marks.jsonl")


def tex():
    done = {json.loads(l)["file"] for l in open(f"{RS}/tex.jsonl")} if os.path.exists(f"{RS}/tex.jsonl") else set()
    todo = [(r["tag"], r["look"]) for r in rows() if r["klass"] == "main"] + list(CHILI_TEX.items())
    scratch = os.environ["TMPDIR"]  # a mktemp folder: the tool is run from there, never from its own folder
    for tag, path in todo:
        if path in done:
            continue
        o = subprocess.run([sys.executable, "-I", f"{TOOLS}/finenoise.py", path], cwd=scratch, check=True, capture_output=True,
                           text=True).stdout.strip().splitlines()[-1]
        d = json.loads(o)
        with open(f"{RS}/tex.jsonl", "a") as f:
            f.write(json.dumps({"tag": tag, "file": path, "tex_ratio": d["tex_ratio"], "all": d}) + "\n")
        print(tag, d["tex_ratio"], flush=True)


def table():
    os.environ["TZ"] = "America/Los_Angeles"
    time.tzset()
    ref, ours, chili, widths, rows68 = refs()
    cwin = [q for q in rows68 if q["side"] == "chili" and q["mode"] == "t2v"]

    def rclip(names, excl):
        v = [x for x in (tb.eqb([q for q in rows68 if q["clip"] == c], cwin, c if excl else None) for c in names) if x]
        return st.median(x[0] for x in v), st.median(x[1] for x in v)
    ctlr, chr_ = rclip(ours, False), rclip(chili, True)
    refv = {m: ref[m] for m in ("W", "L", "P1", "P5")}
    refv["rF"], refv["rA"] = (ctlr[0], chr_[0]), (ctlr[1], chr_[1])
    near = tb.NEAR

    def cl(m, v):
        o, c = refv[m]
        return math.log(v / o) / math.log(c / o)
    marks = {}
    if os.path.exists(f"{RS}/marks.jsonl"):
        for l in open(f"{RS}/marks.jsonl"):
            d = json.loads(l)
            marks.setdefault(d["id"], {})[(d["x"], d["y"])] = d
    texr = {json.loads(l)["tag"]: json.loads(l)["tex_ratio"] for l in open(f"{RS}/tex.jsonl")} if os.path.exists(f"{RS}/tex.jsonl") else {}
    looks = [jl(f"{LK}/width-look1.json"), jl(f"{LK}/width-look2.json")]
    gates = [gate(f"{LK}/width-look{i + 1}.json") if l else None for i, l in enumerate(looks)]
    valid = next((i for i, g in enumerate(gates) if g and g[0]), None)  # the first look that passes the gate gives W
    wins, status = kept_windows()
    res = {}
    for r in rows():
        if r["klass"] != "main":
            continue
        k = r["id"]
        d = {"r": r, "status": status[k], "near": set(), "W": [l[k]["r"] - l[k]["l"] if l and l.get(k) and None not in (l[k].get("l"), l[k].get("r")) else None for l in looks]}
        ms = [marks.get(k, {}).get(tuple(w)) for w in wins.get(k, [])]
        if d["status"] == "ok" and not all(ms):
            d["status"] = "pending: scan"
        if d["status"] == "ok":
            d["n"], d["L"] = len(ms), st.median(m["luma"] for m in ms)
            for a, b in (("P1", "e1"), ("P5", "e5")):
                v = [m[b] for m in ms if m.get(b)]
                d[a] = st.median(v) if v else None
            d["F"], d["A"] = st.median(m["F"] for m in ms), st.median(m["A"] for m in ms)
            bn = [m for m in ms if "bnF" in m]
            d["bnF"], d["bnA"] = (st.median(m["bnF"] for m in bn), st.median(m["bnA"] for m in bn)) if bn else (None, None)
            q = tb.eqb(ms, cwin)
            d["rF"], d["rA"] = q if q else (None, None)
            if d["L"] <= near["L"]:
                d["near"].add("L")
            if d["P1"] and d["P5"] and d["P1"] >= near["P1"] and d["P5"] >= near["P5"]:
                d["near"].add("P")
            if q and q[0] <= near["N"] and q[1] <= near["N"]:
                d["near"].add("N")
        if valid is not None and d["W"][valid] is not None and d["W"][valid] >= near["W"]:
            d["near"].add("W")
        d["tex"] = texr.get(r["tag"])
        res[(r["arm"], r["seed"])] = d

    def p(m, v, f="%.1f"):
        return "-" if v is None else (f % v) + " (%.2f)" % cl(m, v)

    def line(d):
        r = d["r"]
        w = "/".join("-" if x is None else str(round(x)) for x in d["W"])
        if valid is not None and d["W"][valid]:
            w += " (%.2f)" % cl("W", d["W"][valid])
        head = f"    s{r['seed']}  W {w}"
        t = f"  tex_ratio {d['tex']:.3f}" if d["tex"] is not None else "  tex_ratio not read"
        if d["status"] == "no window":
            return head + "  L, P, N: no fur window (two markings; counts as not near)" + t
        if d["status"].startswith("pending"):
            return head + f"  L, P, N: not read ({d['status'][9:]} left)" + t
        bn = f"; bandnoise.py itself {d['bnF']:.2f} / {d['bnA']:.2f}" if d["bnF"] is not None else ""
        return (head + f"  L {p('L', d['L'])}  P {p('P1', d['P1'])} / {p('P5', d['P5'])}  N {p('rF', d['rF'], '%.2f')} / "
                f"{p('rA', d['rA'], '%.2f')} [raw F / A {d['F']:.2f} / {d['A']:.2f}{bn}]  near: {''.join(sorted(d['near'])) or '-'}  ({d['n']} win)" + t)

    def verdict(arm):
        ds = [res.get((arm, s)) for s in (42, 43)]
        if not all(ds):
            return "not rendered" if not any(ds) else "one seed only: at most an indication"
        if any(d["status"].startswith("pending") for d in ds) or (not any(looks)):
            return "not read"
        both = ds[0]["near"] & ds[1]["near"]
        if both >= set("WLPN"):
            return "gives Chili's marks"
        if "W" in both or len(both) >= 2:
            return f"comes near (near on both seeds: {''.join(sorted(both))})"
        return "does not" + (f" (near on both seeds: {''.join(sorted(both))}, one mark only)" if both else "")

    o = []
    o.append(f"Render sweep of the model-call inputs never varied (FastH3 task 1079), written {time.strftime('%H:%M PST %Y-%m-%d')}")
    o.append("Rule: /home/smarton/fasth3/private/fine-noise/settings-marks/RULE.txt as written, AMENDMENTS.txt 1 and 2 (method only).")
    o.append(EXPORT)
    o.append("Every sweep row: 10Eros-Max v1.0 Turbo (v1t), 8 forwards, attention dense on all 8 (DDDDDDDD), exact math (five exactness "
             "switches), text job, hedgehog slow-camera prompt (s4, case 4), 10 s, 1344x768, ltx-rt ad0eadcc6592; one input changed "
             "an arm. The base-h3 rows: base H3 weights, 49 forwards, attention dense on all 49, step cache off.")
    o.append("Every W, window and check is an AI look on stills; nobody watched the clips play.")
    o.append("")
    o.append("REFERENCE (RULE.txt: task 1068's 4 control clips, Chili's 15)   control   Chili's   near when")
    o.append(f"  W width px            {refv['W'][0]:.0f}   {refv['W'][1]:.0f}   >= {near['W']}")
    o.append(f"  L belly luma          {refv['L'][0]:.1f}   {refv['L'][1]:.1f}   <= {near['L']}")
    o.append(f"  P pitch E1 / E5 px    {refv['P1'][0]:.1f} / {refv['P5'][0]:.1f}   {refv['P1'][1]:.1f} / {refv['P5'][1]:.1f}   >= {near['P1']} and >= {near['P5']}")
    o.append(f"  N r_F / r_A           {refv['rF'][0]:.2f} / {refv['rA'][0]:.2f}   {refv['rF'][1]:.2f} / {refv['rA'][1]:.2f}   <= {near['N']} both")
    o.append("  tex_ratio (finenoise.py, whole frame, every frame; decides nothing): Chili's own files "
             + ", ".join(f"{t} " + ("not read" if texr.get(t) is None else f"{texr[t]:.3f}") for t in CHILI_TEX)
             + "; this sweep's control pair is the first row below")
    o.append("Numbers in brackets: closure, ln(clip / control) / ln(Chili's / control); 0 = the rule's control, 1 = Chili's median.")
    o.append("")
    o.append("WIDTH LOOK (blind, random ids, 4 control and 4 Chili gate clips mixed in)")
    for i, g in enumerate(gates):
        if g:
            o.append(f"  look {i + 1}: " + g[1][-1] + "; " + "; ".join(x[5:] for x in g[1][:-1]))
    if not any(gates):
        o.append("  not read yet")
    elif valid is None:
        o.append("  " + ("both looks failed the gate: W is 'no valid width' for every row (printed, decides nothing); the verdicts rest on L, P and N."
                         if all(gates) else "the first look failed the gate; the second look is not read yet."))
    else:
        o.append(f"  W is look {valid + 1}'s reading.")
    o.append("")
    verdicts = {}
    for inp in INPUTS:
        o.append(f"INPUT {inp}")
        for arm, (i, what) in ARMS.items():
            if i != inp:
                continue
            verdicts[arm] = verdict(arm)
            o.append(f"  arm {arm}: {what}  ->  {verdicts[arm]}")
            for s in (42, 43):
                d = res.get((arm, s))
                o.append(line(d) if d else f"    s{s}  not rendered")
        arms = [a for a, (i, _) in ARMS.items() if i == inp]
        vs = [verdicts[a] for a in arms]
        if inp != "control":
            if any(v.startswith(("not read", "not rendered", "one seed")) for v in vs):
                concl = "not decided yet (" + "; ".join(f"{a}: {v}" for a, v in zip(arms, vs)) + ")"
            elif any(v.startswith(("gives", "comes near")) for v in vs):
                concl = "moves the marks toward Chili's (" + "; ".join(f"{a}: {v}" for a, v in zip(arms, vs)) + ")"
            else:
                concl = "does not move the marks toward Chili's"
            verdicts["input:" + inp] = concl
            o.append(f"  CONCLUSION {inp}: {concl}")
        o.append("")
    open(f"{RS}/TABLE.txt.tmp", "w").write("\n".join(o) + "\n")
    os.replace(f"{RS}/TABLE.txt.tmp", f"{RS}/TABLE.txt")
    json.dump({"verdicts": verdicts, "gate_pass_look": None if valid is None else valid + 1,
               "rows": {f"{a}-s{s}": {k: (sorted(v) if isinstance(v, set) else v) for k, v in d.items() if k != "r"} for (a, s), d in res.items()}},
              open(f"{RS}/verdict.json", "w"), indent=1)
    print("\n".join(o))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "rows":
        build()
    elif a[0] in ("width", "width2"):
        getattr(sh, a[0])(a[1], loc_files(a[2])[0])
    elif a[0] == "belly":
        sh.belly(a[1], loc_files(a[2])[1], *a[3:])
    elif a[0] in ("grab", "locate", "check"):
        getattr(sh, a[0])(*a[1:])
    elif a[0] == "gate":
        print("\n".join(gate(a[1])[1]))
    else:
        {"scan": scan, "tex": tex, "table": table}[a[0]]()
