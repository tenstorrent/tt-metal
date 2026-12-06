#!/usr/bin/env python3
"""measure1409.py STAGE: CPU only; run as fasth3-cpu python_env/bin/python -I -B measure1409.py STAGE (post1409.sh does).
Task 1409 by RULE-H4X.txt (/home/smarton/fasth3/private/mystic-h4x/): the clips of blx04 label mys (ltx-rt 71afe9c2c8b1,
Mystic v1tm025, 10 s 1344x768). Arms: S = one pass of 4 as served (token H14), H4x = 4 small + 3 full Euler, text alone.

  export    clips/<clip>-raw.mp4 of every clip: measure1345.py's export, arm raw (x264 veryfast crf 17, mbtree=0, bframes=0)
  orbit     Part O per clip: perframe.py (through pf1405.py: flicker to 4 decimals) on DET as a fixed BOX, the whole frame
            and DET2; bgkept.py; measure1402.py's motion (M2w, M2s) and tracker (DET tracked, luma and detail)
  near      rows/nearcopy.jsonl: nearcopy1407.py on the lossless frames of every clip, and of task 1407's alley A1 and A2
            clips of seeds 7 and 8 (Part F's rows beside this task's Fe)
  pairs     pairs/orbit-s<seed>.mp4: served left, H4x right, 1280 wide, frame minus previous x8 under each colour video
  judge     rows/orbit.txt and .json: per seed rows, lines O1-O5 and O7 by numbers, noise, tracker, seconds; O4's look, O6
            and O8 are read from rows/look.json when it is there ({"O4_swim": false, "O6": true, "O8": [1, 1, 1]})
  facerows  rows/faces.txt and .json: Part F numbers per arm and seed (near copies, mean frame difference, seconds)

The orbit measures are measure1402.py's own code (as task 1405's measure1405c.py ran it): its source up to its main part is
run here with its paths and arms moved; its windows and tracker settings are checked against RULE-H4X's. A rerun skips
what is on disk.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

T = Path("/home/smarton/fasth3/tt-metal/tt-project")
D = Path("/home/smarton/fasth3/data/t1409")
O = D / "out" / "mys"
ROOT = Path("/home/smarton/fasth3/private/mystic-h4x")
MEAS = ROOT / "meas"
PY = "/home/smarton/fasth3/tt-metal/python_env/bin/python"
CHAT = "/home/smarton/chat-run"
SEEDS = (42, 43, 44)
ARMS = {"S": "H14", "H4x": "H4x"}
PF_FR = "0,1,2,3,4,5,6,8,10,12,16,24,48,120"  # perframe.py's own frame list
RULE = ((780, 240, 220, 300), (230, 60, 800, 560), (250, 130, 220, 300), 16, 0.30, (8, 24, 120))
OLD = Path("/home/smarton/fasth3/data/t1407/out/mys")  # task 1407's clips (read only)
OLD_ALLEY = [f"mys-alley-10-{a}-s{s}" for s in (7, 8) for a in ("A1", "A2")]
FACE_ROWS = [("face", a, s) for s in (6, 7, 8) for a in ("A1", "A2", "Fe")] + [("alley", a, s) for s in (7, 8) for a in ("A1", "A2", "Fe")]
WHAT = {"A1": "one pass 4 Euler (as served)", "A2": "4+3 LCM", "Fe": "4+3 Euler"}

sys.path.insert(0, str(T / "t1407"))  # sul1407.py, post1407.py (under -I this folder is not on the path)


def helpers():
    src = (T / "t1402" / "measure1402.py").read_text()
    m = {"__name__": "measure1402_helpers"}
    exec(compile(src[: src.index('\nif __name__ == "__main__":')], str(T / "t1402" / "measure1402.py"), "exec"), m)
    sc = m["SC"]["A"]
    assert (sc["DET"], sc["SUBJ"], sc["DET2"], m["M"], m["FOUND"], m["TFR"]) == RULE, "measure1402.py's windows are not RULE-H4X's"
    m.update(R=str(MEAS), D=str(D), SEEDS=SEEDS, EXPORTS=("raw",), ARMS={a: ("mys", t) for a, t in ARMS.items()},
             mp4=lambda scene, arm, seed, exp: str(ROOT / "clips" / f"{m['name'](scene, arm, seed)}-raw.mp4"))
    return m


def run(cmd, env=None):
    return subprocess.run(cmd, env=env, capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL).stdout


def put(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def recs():
    return {p.stem: json.loads(p.read_text()) for p in sorted(O.glob("mys-*.json"))}


def export():
    pic = str(D / "frames" / "ex6-first.png")  # the raw arm does not use the picture
    for y in sorted(O.glob("mys-*.yuv")):
        out = ROOT / "clips" / f"{y.stem}-raw.mp4"
        if not out.exists():
            run([PY, "-I", str(T / "t1345" / "measure1345.py"), "export", str(y), pic, str(ROOT / "clips"), "--arms", "raw"])
        print("export", out.name, out.stat().st_size, flush=True)


def orbit():
    m = helpers()
    pic = m["pic"]("A")
    sc = m["SC"]["A"]
    for n, mp4 in m["clips"]("A"):
        for win, box in (("subj", sc["DET"]), ("whole", None), ("det2", sc["DET2"])):
            p = MEAS / "pf" / "A" / win / f"{n}.txt"
            if not p.exists():
                env = dict(os.environ, FR=PF_FR, MARGIN=str(RULE[3]))
                env.pop("BOX", None)
                if box:
                    env["BOX"] = ",".join(map(str, box))
                put(p, run([PY, "-I", str(T / "t1405" / "pf1405.py"), pic, mp4], env))
        p = MEAS / "bg" / f"{n}.json"
        if not p.exists():
            put(p, run([PY, "-I", CHAT + "/bgkept.py", mp4]).strip().splitlines()[-1] + "\n")
        print("measured", n, flush=True)
    m["motion"]("A")
    m["track"]("A")


def near():
    out = ROOT / "rows" / "nearcopy.jsonl"
    done = {json.loads(l)["path"] for l in out.read_text().splitlines()} if out.exists() else set()
    todo = [str(y) for y in sorted(O.glob("mys-*.yuv")) + [OLD / f"{n}.yuv" for n in OLD_ALLEY] if str(y) not in done]
    out.parent.mkdir(parents=True, exist_ok=True)
    if todo:
        tmp = ROOT / "rows" / ".nearcopy.new.jsonl"
        tmp.unlink(missing_ok=True)
        print(run([PY, "-I", str(T / "t1407" / "nearcopy1407.py"), str(tmp)] + todo)[-600:])
        with open(out, "a") as f:
            f.write(tmp.read_text())
        tmp.unlink()
    print("near", len(done) + len(todo), "rows in", out)


def nearrows():
    from sul1407 import sul

    out = {}
    p = ROOT / "rows" / "nearcopy.jsonl"
    for l in p.read_text().splitlines() if p.exists() else []:
        r = json.loads(l)
        if "error" in r:
            continue
        d = np.asarray(r["whole"]["d"], float)
        s = sul(d)
        out[Path(r["path"]).stem] = {"a1": round(100 * s["near25"], 2), "a2": round(100 * s["near15"], 2), "ph3": s["ph3"], "bar3": s["bar3"],
                                     "meand": round(float(d.mean()), 3), "median": round(float(np.median(d)), 3)}
    return out


def pairs():
    from post1407 import pair

    for s in SEEDS:
        left, right = (ROOT / "clips" / f"mys-ex6-10-{t}-s{s}-raw.mp4" for t in ARMS.values())
        out = ROOT / "pairs" / f"orbit-s{s}.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists():
            pair(str(out), f"served: one pass 4 Euler, picture in prompt s{s}", str(left), f"H4x: 4 small + 3 full Euler, text alone s{s}", str(right))


def noise(r):
    return ((r.get("noise_sha256") or [{}])[0].get("video") or "")[:10]


def seconds(R, names, lines):
    """seconds a clip of an arm from the job's records: the mean of the timed clips, and the reconcile on the last one"""
    t = [R[n] for n in names if n in R and R[n].get("timed")]
    if not t:
        lines.append("   no timed clip")
        return None
    r = t[-1]
    st, sec = r["step_s"], r.get("sections_s") or {}
    after = r["render_s"] - r["to_denoise_s"] - sum(st)
    ms = sum(x["render_s"] for x in t) / len(t)
    lines.append(f"   mean {ms:.2f} s over {len(t)} timed clips ({' '.join('%.2f' % x['render_s'] for x in t)}); reconcile on {r['name']}: whole clip "
                 f"{r['render_s']:.2f} = to the first forward {r['to_denoise_s']:.2f} + {len(st)} forwards {sum(st):.2f} ({' '.join('%.2f' % x for x in st)})"
                 f" + after the last forward {after:.2f}; stages {json.dumps(sec)}")
    return round(ms, 3)


def judge():
    m = helpers()
    mean, tfr = m["mean"], m["TFR"]
    R, nc = recs(), nearrows()
    X = {a: m["rows"]("A", a, "raw") for a in ARMS}
    L, out, cannot, J = [], {"rows": {}, "lines": {}}, [], {}
    L.append("RULE-H4X Part O, orbit scene ex6, Mystic v1tm025, 10 s 1344x768, ltx-rt 71afe9c2c8b1. S = one pass of 4 as served"
             " (picture in prompt); H4x = 4 small + 3 full Euler, text alone. Raw export. DET 780,240,220,300 (tracked), MARGIN=16.")
    for s in SEEDS:
        ns = {a: noise(R.get(f"mys-ex6-10-{t}-s{s}", {})) for a, t in ARMS.items()}
        warn = {a: R.get(f"mys-ex6-10-{t}-s{s}", {}).get("warnings") for a, t in ARMS.items()}
        ok = ns["S"] and ns["S"] == ns["H4x"] and all(s in X[a] for a in ARMS)
        L.append(f" seed {s}: noise S {ns['S'] or 'missing'} H4x {ns['H4x'] or 'missing'} {'equal' if ok else 'NOT EQUAL OR A CLIP IS MISSING'}"
                 + "".join(f"; warnings {a}: {w}" for a, w in warn.items() if w))
        if not ok:
            cannot.append(f"seed {s}: clip missing or unequal noise")
    if cannot:
        L.append("cannot be decided: " + "; ".join(cannot))
        put(ROOT / "rows" / "orbit.txt", "\n".join(L) + "\n")
        print("\n".join(L))
        return
    hdr = (" arm  seed | whole luma 8/24/120 | tracked DET luma 8/24/120 | tracked DET detail 8/24/120 | corr 8/24/120 (shift at 120) |"
           " flicker DET/whole | kept_min | M2w M2s | DET2 luma 120 | near a1% a2% mod-3 low phase")
    L.append(hdr)
    for a, t in ARMS.items():
        for s in SEEDS:
            r, n = X[a][s], nc.get(f"mys-ex6-10-{t}-s{s}", {})
            r["a1"], r["a2"], r["ph3"] = n.get("a1"), n.get("a2"), min(n["ph3"]) if n else None
            r["wl"] = r["fixed"]["whole_luma_pf"]
            d2 = (r.get("det2") or {}).get("luma", {}).get(120)
            L.append(f" {a:4s} {s} | " + " ".join("%6.2f" % r["wl"][f] for f in tfr) + " | "
                     + " ".join("%6.2f" % r["ls"][f] if r["ls"][f] is not None else "     -" for f in tfr) + " | "
                     + " ".join("%5.2f" % r["det"][f] if r["det"][f] is not None else "    -" for f in tfr) + " | "
                     + " ".join("%.2f" % r["corr"][f] for f in tfr) + f" ({r['shift'][120][0]:+d},{r['shift'][120][1]:+d}) | "
                     + f"{r['fs']:.4f} {r['fw']:.4f} | {r['kept']:.4f} | {r['M2w']:.3f} {r['M2s']:.3f} | {d2 if d2 is not None else '-'} | "
                     + f"{r['a1']} {r['a2']} {r['ph3']}")
            if r["notfound"]:
                cannot.append(f"{a} seed {s}: DET not found at frame(s) {r['notfound']}")
            out["rows"][f"{a}:{s}"] = {k: r[k] for k in ("wl", "lw", "ls", "det", "corr", "shift", "fs", "fw", "kept", "M2w", "M2s", "a1", "a2", "ph3", "notfound")}

    def mm(a, f):
        return mean([f(X[a][s]) for s in SEEDS])

    def line(k, text, ok):
        J[k] = ok
        L.append(f" {k} {text} => {'holds' if ok else ('cannot be decided' if ok is None else 'MISS')}")

    L.append("Lines (H4x / S; means over seeds 42, 43, 44):")
    look = json.loads((ROOT / "rows" / "look.json").read_text()) if (ROOT / "rows" / "look.json").exists() else {}
    off = look.get("det_off_120")  # the AI look: the tracked DET window is off the fur at frame 120 (the rule: cannot be decided)
    cells, ok1, und1 = [], True, False
    for lab, f in (("whole frame", lambda r: r["wl"][120]), ("tracked DET", lambda r: r["ls"][120])):
        if any(f(X[a][s]) is None for a in ARMS for s in SEEDS):
            ok1 = None
            cells.append(f"{lab}: window not found")
            continue
        h, sv = mm("H4x", f), mm("S", f)
        low = [s for s in SEEDS if f(X["H4x"][s]) < f(X["S"][s]) - 2.0]
        if lab == "tracked DET" and off:
            und1 = True
            cells.append(f"{lab} {h:.2f} / {sv:.2f}, cannot be decided: {off}")
            continue
        if ok1 is not None:
            ok1 = ok1 and h >= sv - 2.0 and len(low) <= 1
        cells.append(f"{lab} {h:.2f} / {sv:.2f} (seeds lower by more than 2.0: {low or 'none'})")
    line("O1", "brightness at frame 120 against the picture, grey levels: " + "; ".join(cells), None if (ok1 and und1) else ok1)
    cells, ok2, und2 = [], True, False
    for f in tfr:
        if any(X[a][s]["det"][f] is None for a in ARMS for s in SEEDS):
            ok2 = None
            cells.append(f"f{f}: window not found")
            continue
        h, sv = mm("H4x", lambda r: r["det"][f]), mm("S", lambda r: r["det"][f])
        if f == 120 and off:
            und2 = True
            cells.append(f"f{f} {h:.3f} / {sv:.3f}, cannot be decided: the window is off the fur")
            continue
        if ok2 is not None:
            ok2 = ok2 and h >= sv - 0.3
        cells.append(f"f{f} {h:.3f} / {sv:.3f}")
    line("O2", "detail in tracked DET (share of the picture's): " + "; ".join(cells), None if (ok2 and und2) else ok2)
    fs, fw = (mm("H4x", lambda r: r["fs"]), mm("S", lambda r: r["fs"])), (mm("H4x", lambda r: r["fw"]), mm("S", lambda r: r["fw"]))
    line("O3", f"flicker: BOX=DET fixed {fs[0]:.4f} / {fs[1]:.4f} (x{fs[0] / fs[1]:.3f}); whole frame {fw[0]:.4f} / {fw[1]:.4f} (x{fw[0] / fw[1]:.3f}); bar under x1.03",
         fs[0] < 1.03 * fs[1] and fw[0] < 1.03 * fw[1])
    kp = mm("H4x", lambda r: r["kept"]), mm("S", lambda r: r["kept"])
    swim = look.get("O4_swim")
    line("O4", f"background kept_min {kp[0]:.4f} / {kp[1]:.4f} (per seed " + " ".join(f"{X['H4x'][s]['kept']:.3f}/{X['S'][s]['kept']:.3f}" for s in SEEDS)
         + f"); a cell that swims in H4x and not in S (AI look): {'not looked at yet' if swim is None else ('yes' if swim else 'none')}",
         False if kp[0] < kp[1] - 0.02 else (None if swim is None else not swim))
    mw, ms = (mm("H4x", lambda r: r["M2w"]), mm("S", lambda r: r["M2w"])), (mm("H4x", lambda r: r["M2s"]), mm("S", lambda r: r["M2s"]))
    line("O5", f"motion: M2w {mw[0]:.3f} / {mw[1]:.3f} (x{mw[0] / mw[1]:.2f}); M2s {ms[0]:.3f} / {ms[1]:.3f} (x{ms[0] / ms[1]:.2f}); bar at least x0.8",
         mw[0] >= 0.8 * mw[1] and ms[0] >= 0.8 * ms[1])
    line("O6", f"faces (AI look of the 2x crops): {look.get('O6_text', 'not looked at yet')}", look.get("O6"))
    ok7 = all(X["H4x"][s][k] is not None and X["S"][s][k] is not None and X["H4x"][s][k] - X["S"][s][k] <= 1.0 for s in SEEDS for k in ("a1", "a2"))
    line("O7", "near copies on the lossless frames, % of frames: a1 " + " ".join(f"s{s} {X['H4x'][s]['a1']}/{X['S'][s]['a1']}" for s in SEEDS)
         + "; a2 " + " ".join(f"s{s} {X['H4x'][s]['a2']}/{X['S'][s]['a2']}" for s in SEEDS)
         + "; mod-3 low phase (told) " + " ".join(f"s{s} {X['H4x'][s]['ph3']}/{X['S'][s]['ph3']}" for s in SEEDS), ok7)
    dd = look.get("O8")
    line("O8", "dynamic_degree of H4x's 3 clips " + (f"{dd} mean {sum(dd) / len(dd):.2f}" if dd else "not scored yet") + " / served 1.00 (task 1405's row: 1, 1, 1)",
         None if not dd else sum(dd) / len(dd) >= 1.00 - 0.10)
    if cannot:
        L.append(" tracker: " + "; ".join(cannot))
    miss, und = [k for k, v in J.items() if v is False], [k for k, v in J.items() if v is None]
    verdict = (("MISS: " + ", ".join(miss)) if miss else "") + ("; " if miss and und else "") + (("cannot be decided: " + ", ".join(und)) if und else "")
    verdict = verdict or "every Part O line holds"
    if miss and und1:
        verdict += "; O1's tracked-DET cell cannot be decided"
    L.append("VERDICT: " + verdict)
    L.append("Seconds a clip (the job's records; a process's first clip and each shape's first clip are not timed):")
    sec = {}
    for a, t in ARMS.items():
        L.append(f"  {a}:")
        sec[a] = seconds(R, [f"mys-ex6-10-{t}-s{s}" for s in SEEDS], L)
    if all(sec.values()):
        L.append(f"  difference H4x - S: {sec['H4x'] - sec['S']:+.2f} s a clip")
    out.update(lines=J, verdict=verdict, seconds=sec, means={"O3": [fs, fw], "O4": kp, "O5": [mw, ms]})
    put(ROOT / "rows" / "orbit.json", json.dumps(out, indent=1, default=str) + "\n")
    put(ROOT / "rows" / "orbit.txt", "\n".join(L) + "\n")
    print("\n".join(L))


def facerows():
    R, nc = recs(), nearrows()
    L = ["RULE-H4X Part F: Mystic v1tm025 text job, 10 s 1344x768, H3_SOL_DENSE_JOB=1. Near copies on the lossless frames (% of frames under 25% (a1)"
         " and 15% (a2) of the clip's median frame difference), mean frame difference (8-bit luma), seconds a clip.",
         " prompt seed arm                           | a1%   a2%  | mean diff | median | mod-3 low phase | seconds | noise | source"]
    out = {}
    for case, a, s in FACE_ROWS:
        n = f"mys-{case}-10-{a}-s{s}"
        old = n in OLD_ALLEY
        r = json.loads((OLD / f"{n}.json").read_text()) if old else R.get(n, {})
        c = nc.get(n)
        if not c or not r:
            L.append(f" {case:6s} {s} {a:3s} missing")
            continue
        L.append(f" {case:6s} {s} {a:3s} {WHAT[a]:28s} | {c['a1']:5.2f} {c['a2']:5.2f} | {c['meand']:6.3f} | {c['median']:6.3f} | {min(c['ph3']):.2f} | "
                 f"{r['render_s']:.2f}{'' if r.get('timed') else '*'} | {noise(r)} | {'task 1407 job' if old else 'this job'}"
                 + (f" | warnings {r['warnings']}" if r.get("warnings") else ""))
        out[n] = dict(c, render_s=r["render_s"], timed=r.get("timed"), noise=noise(r), old=old)
    L.append(" * not timed (first clip of the process or of a shape)")
    put(ROOT / "rows" / "faces.json", json.dumps(out, indent=1) + "\n")
    put(ROOT / "rows" / "faces.txt", "\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"export": export, "orbit": orbit, "near": near, "pairs": pairs, "judge": judge, "facerows": facerows}[sys.argv[1]]()
