#!/usr/bin/env python3
"""measure1405c.py [stage] [seed ...]: CPU only. Task 1405 part C, the orbit scene (case ex6, woman and yak, the prompt asks
for a slow camera orbit) of blx04 job 276 (label c3, tree head f0920c13c067): Mystic v1tm025, one pass of 4 Euler forwards,
10 s 1344x768, the picture in the prompt (arm m4one, MINIMAX_H3_PROMPT_KEYFRAMES=1) against text alone (arm m4zero, key 0),
seeds 42/43/44, same noise per seed. Lines (a)-(e) of RULE-MYSTIC4.txt (ORBIT WINDOWS, ORBIT MEASURES, ORBIT LINES, the
Tracker paragraph) on the raw export (spot1405.py's: x264 veryfast crf 17, mbtree=0), written under .../blur-textonly/mystic4/.

  measure [seed ...]  per clip: measure1402.py's motion (M2w, M2s) and tracker; perframe.py (through pf1405.py: its own frame
                      list, flicker to 4 decimals) on DET as a fixed BOX, the whole frame and DET2; bgkept.py
  pairs               pairs/mystic-ex6-10s-s<seed>.mp4 (pairs1361.py video: picture in prompt left, text alone right)
  strips              look/mystic-{ex6,ex4}-10s-s<seed>-q-strip.jpg: frames 60/121/181/242, picture row over text row
  review [seed ...]   the face frames at 2/3 size with a grid and the cascade's boxes (cache folder): to place EYE by eye
  faces [seed ...]    look/faces/: 2x crops of a 224x224 window on the woman's face at 120/150/152/154/180, faces.json and
                      a contact sheet per seed; the window from EYE (placed by eye) or else an OpenCV Haar cascade (redone
                      on each run, since EYE may change)
  section             sections/mystic-ex6-10s.txt and .json: header, rows, lines (a)-(e) by numbers, seconds, faces
  (no stage: measure, pairs, strips, faces, section)

The measures are measure1402.py's own code: its source up to its main part is run here with its paths and arms moved (R: the
cache folder, D: data/t1405, ARMS: picture/text, EXPORTS: raw, mp4, clips) and RULE-MYSTIC4's windows set on scene A; motion,
track, find, rows, judge, near, mean, f2 and print_arm are used as they are. judge's line (a) seed count and its tracker case
are replaced by RULE-MYSTIC4's Tracker paragraph (a seed not found in either arm counts against text alone; 2 or 3 seeds of
an arm not found at a frame of line (a) or (b): that line fails). Caches in measure1402.py's layout under
data/t1405/out/c3/meas/orbit (motion-A.json, track-A.json, pf/A/<window>/<clip>.txt, bg/<clip>.json).

Run as: fasth3-cpu python -I measure1405c.py <stage>. A rerun skips what is on disk.
"""
import contextlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

T = Path("/home/smarton/fasth3/tt-metal/tt-project")
OUT = Path("/home/smarton/fasth3/data/t1405/out/c3")
MEAS = OUT / "meas" / "orbit"
ROOT = Path("/home/smarton/fasth3/private/blur-textonly/mystic4")
PY = "/home/smarton/fasth3/tt-metal/python_env/bin/python"
CHAT = "/home/smarton/chat-run"
SEEDS = (42, 43, 44)
TOK = {"picture": "m4one", "text": "m4zero"}
TITLE = {"picture": "picture in prompt", "text": "text alone"}
STEM = "mystic-ex6-10s"
PF_FR = "0,1,2,3,4,5,6,8,10,12,16,24,48,120"  # perframe.py's own frame list
QFR = (60, 121, 181, 242)
FACE_FR = (120, 150, 152, 154, 180)
RECON = 43  # the reconcile clip, as on the hedgehog (s42 of each arm carries the orbit prompt's first encode)
# RULE-MYSTIC4's ORBIT WINDOWS (x,y,w,h at 1344x768), MARGIN, found threshold, frames of lines (a) and (b)
RULE = {"DET": (780, 240, 220, 300), "SUBJ": (230, 60, 800, 560), "DET2": (250, 130, 220, 300), "M": 16, "FOUND": 0.30,
        "TFR": (8, 24, 120)}
# Face centres (x, y at 1344x768) placed by eye on the review frames (looked at with the Read tool) where the cascade's
# largest box was not her face (torso, saddle ring, fur, wall) or it found none; a string here would be "not visible: why"
EYE = {(42, "picture", 120): (495, 235), (42, "text", 120): (372, 222), (42, "text", 150): (402, 225),
       (42, "text", 152): (408, 222), (42, "text", 154): (408, 222),
       (43, "picture", 120): (530, 237), (43, "picture", 152): (435, 222), (43, "picture", 154): (447, 215),
       (43, "text", 150): (447, 218), (43, "text", 152): (443, 218), (43, "text", 154): (440, 218), (43, "text", 180): (432, 228),
       (44, "picture", 120): (458, 218), (44, "picture", 180): (381, 195),
       (44, "text", 120): (461, 222), (44, "text", 154): (500, 210), (44, "text", 180): (458, 228)}

_src = (T / "t1402" / "measure1402.py").read_text()
M2 = {"__name__": "measure1402_helpers"}
exec(compile(_src[: _src.index('\nif __name__ == "__main__":')], str(T / "t1402" / "measure1402.py"), "exec"), M2)
SC = M2["SC"]["A"]
SAME = (SC["DET"], SC["SUBJ"], SC["DET2"], M2["M"], M2["FOUND"], M2["TFR"]) == tuple(RULE[k] for k in ("DET", "SUBJ", "DET2", "M", "FOUND", "TFR"))
SC.update(DET=RULE["DET"], SUBJ=RULE["SUBJ"], DET2=RULE["DET2"])
M2.update(R=str(MEAS), D="/home/smarton/fasth3/data/t1405", SEEDS=SEEDS, EXPORTS=("raw",), M=RULE["M"], FOUND=RULE["FOUND"],
          TFR=RULE["TFR"], ARMS={a: ("c3", t) for a, t in TOK.items()},
          LABEL={"picture": "(a) picture in prompt, MINIMAX_H3_PROMPT_KEYFRAMES=1 (what serving sends)",
                 "text": "(b) text alone, MINIMAX_H3_PROMPT_KEYFRAMES=0"},
          mp4=lambda scene, arm, seed, exp: str(OUT / "spot" / f"{M2['name'](scene, arm, seed)}.mp4"))
SEL = [(a, s) for a in TOK for s in SEEDS]  # the clips motion() and track() walk


def clips(scene):
    for arm, s in SEL:
        yield f"{M2['name'](scene, arm, s)}-raw", M2["mp4"](scene, arm, s, "raw")


M2["clips"] = clips
mean, f2, near = M2["mean"], M2["f2"], M2["near"]


def clip(case, arm, seed):
    return OUT / "spot" / f"c3-{case}-10-{TOK[arm]}-s{seed}.mp4"


def put(path, data):
    """write through a temporary file: text, or an image by its suffix"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")
    if isinstance(data, str):
        tmp.write_text(data)
    else:
        assert cv2.imwrite(str(tmp), data, [cv2.IMWRITE_JPEG_QUALITY, 90] if path.suffix == ".jpg" else []), path
    tmp.replace(path)


def run(cmd, env=None):
    return subprocess.run(cmd, env=env, capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL).stdout


# ---------------------------------------------------------------- measures
def measure(seeds):
    SEL[:] = [(a, s) for a in TOK for s in seeds]
    pic = M2["pic"]("A")
    MEAS.mkdir(parents=True, exist_ok=True)
    for n, mp4 in clips("A"):
        assert os.path.exists(mp4), mp4
        for win, box in (("subj", SC["DET"]), ("whole", None), ("det2", SC["DET2"])):
            p = MEAS / "pf" / "A" / win / f"{n}.txt"
            if not p.exists():
                env = dict(os.environ, FR=PF_FR, MARGIN=str(RULE["M"]))
                env.pop("BOX", None)
                if box:
                    env["BOX"] = ",".join(map(str, box))
                put(p, run([PY, "-I", str(T / "t1405" / "pf1405.py"), pic, mp4], env))
        p = MEAS / "bg" / f"{n}.json"
        if not p.exists():
            put(p, run([PY, "-I", CHAT + "/bgkept.py", mp4]).strip().splitlines()[-1] + "\n")
        print("measured", n, flush=True)
    M2["motion"]("A")
    M2["track"]("A")


# ---------------------------------------------------------------- pairs, strips, faces
def pairs():
    for s in SEEDS:
        out = ROOT / "pairs" / f"{STEM}-s{s}.mp4"
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            run([PY, "-I", str(T / "t1361/pairs1361.py"), "video", str(out), TITLE["picture"], str(clip("ex6", "picture", s)),
                 TITLE["text"], str(clip("ex6", "text", s))])
        print("pair", out, flush=True)


def grab(mp4, frames):
    """the frames, read in order (no seek)"""
    cap, got, k = cv2.VideoCapture(str(mp4)), {}, 0
    while len(got) < len(frames):
        ok, img = cap.read()
        if not ok:
            break
        if k in frames:
            got[k] = img
        k += 1
    cap.release()
    assert len(got) == len(frames), (mp4, sorted(got))
    return got


def tile(img, w, text):
    """img scaled to w px wide under a black band with its label"""
    z = cv2.resize(img, (w, img.shape[0] * w // img.shape[1]), interpolation=cv2.INTER_AREA if w < img.shape[1] else cv2.INTER_CUBIC)
    band = np.zeros((28, w, 3), np.uint8)
    cv2.putText(band, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([band, z])


def strips():
    for case in ("ex6", "ex4"):
        for s in SEEDS:
            out = ROOT / "look" / f"mystic-{case}-10s-s{s}-q-strip.jpg"
            if not out.exists():
                rows = []
                for arm in TOK:
                    fr = grab(clip(case, arm, s), QFR)
                    rows.append(np.hstack([tile(fr[f], 448, f"{TITLE[arm]} s{s} f{f}") for f in QFR]))
                put(out, np.vstack(rows))
            print("strip", out, flush=True)


CASC = [(n, cv2.CascadeClassifier(cv2.data.haarcascades + f"haarcascade_{n}.xml")) for n in ("frontalface_default", "profileface")]


def cascade(img):
    """face boxes (x, y, w, h, cascade) of the frontal and the profile cascade (profile also on the mirrored frame)"""
    g = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    out = []
    for name, c in CASC:
        for flip in (False, True) if name == "profileface" else (False,):
            for x, y, w, h in c.detectMultiScale(g[:, ::-1] if flip else g, 1.1, 5, minSize=(40, 40)):
                out.append((int(g.shape[1] - x - w if flip else x), int(y), int(w), int(h), name + (" mirrored" if flip else "")))
    return sorted(out, key=lambda b: -b[2] * b[3])


def review(seeds):
    for s in seeds:
        for arm in TOK:
            fr = grab(clip("ex6", arm, s), FACE_FR)
            for f in FACE_FR:
                img = fr[f].copy()
                for x in range(0, 1344, 100):
                    cv2.line(img, (x, 0), (x, 767), (0, 255, 255), 1)
                    cv2.putText(img, str(x), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                for y in range(0, 768, 100):
                    cv2.line(img, (0, y), (1343, y), (0, 255, 255), 1)
                    cv2.putText(img, str(y), (2, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                for x, y, w, h, name in cascade(fr[f]):
                    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(img, name, (x, y + h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                put(MEAS / "faces-review" / f"s{s}-{arm}-f{f}.jpg", cv2.resize(img, (896, 512), interpolation=cv2.INTER_AREA))
        print("review", s, flush=True)


def faces(seeds):
    path = ROOT / "look" / "faces" / "faces.json"
    d = json.loads(path.read_text()) if path.exists() else {}
    for s in seeds:
        rows = []
        for arm in TOK:
            fr, cells = grab(clip("ex6", arm, s), FACE_FR), []
            for f in FACE_FR:
                key, e = f"s{s}-{arm}-f{f}", EYE.get((s, arm, f))
                if isinstance(e, str):
                    d[key] = {"seed": s, "arm": arm, "frame": f, "not_visible": e}
                else:
                    if e is not None:
                        (cx, cy), by = e, "eye"
                    else:
                        b = cascade(fr[f])
                        if not b:
                            d[key] = {"seed": s, "arm": arm, "frame": f, "not_visible": None, "no_window": "cascade found no face"}
                            cells.append(tile(np.full((448, 448, 3), 96, np.uint8), 448, f"{TITLE[arm]} f{f}: NO WINDOW"))
                            continue
                        x, y, w, h, name = b[0]
                        (cx, cy), by = (x + w // 2, y + h // 2), f"cascade {name}"
                    x, y = min(max(cx - 112, 0), 1344 - 224), min(max(cy - 112, 0), 768 - 224)
                    png = ROOT / "look" / "faces" / f"{STEM}-s{s}-{arm}-f{f}.png"
                    crop = cv2.resize(fr[f][y:y + 224, x:x + 224], (448, 448), interpolation=cv2.INTER_CUBIC)
                    put(png, crop)
                    d[key] = {"seed": s, "arm": arm, "frame": f, "x": x, "y": y, "w": 224, "h": 224, "by": by, "png": str(png)}
                if d[key].get("not_visible"):
                    cells.append(tile(np.full((448, 448, 3), 96, np.uint8), 448, f"{TITLE[arm]} f{f}: not visible"))
                else:
                    cells.append(tile(cv2.imread(d[key]["png"]), 448, f"{TITLE[arm]} f{f} x{d[key]['x']} y{d[key]['y']}"))
            rows.append(np.hstack(cells))
        put(ROOT / "look" / "faces" / f"{STEM}-s{s}-faces.jpg", np.vstack(rows))
        print("faces", s, json.dumps({k: v.get("by", v.get("not_visible")) for k, v in d.items() if v["seed"] == s}), flush=True)
    put(path, json.dumps(d, indent=1))


# ---------------------------------------------------------------- section
NAMES = {"a": "brightness", "b": "detail", "c": "flicker", "d": "kept", "e": "motion"}
WORDS = {
    "a": "whole-frame and subject-window luma against the picture at frames 8, 24, 120 (6 cells): text alone's within 2.0 grey "
         "levels of the picture-in-prompt arm's, or nearer the picture, on the 3-seed mean AND on at least 2 of 3 seeds, in every cell",
    "b": "subject detail (tracked DET, share of the picture's) at 8, 24, 120: text alone's 3-seed mean not lower than the "
         "picture-in-prompt arm's by more than 0.3 at any frame",
    "c": "perframe.py flicker, subject window (DET as a fixed BOX) and whole frame: text alone's 3-seed mean not higher than the "
         "picture-in-prompt arm's by 3% of it or more, in either",
    "d": "bgkept.py kept_min: text alone's 3-seed mean not lower than the picture-in-prompt arm's (under 0.005 counts as equal)",
    "e": "M2w and M2s: text alone's 3-seed mean not lower than the picture-in-prompt arm's by more than 20% of it, in either",
}


def judge4(S, C):
    """measure1402.py's judge (served = picture in prompt, recipe = text alone) with RULE-MYSTIC4's Tracker paragraph"""
    J = M2["judge"]("A", S, C)
    if J["verdict"] == "INCOMPLETE":
        return J
    L, tfr = J["lines"], RULE["TFR"]
    # line (a): a seed not found in either arm counts against text alone (judge counted a seed lost by served for the recipe)
    for c, f in zip(L["a"]["cells"][len(tfr):], tfr):
        c["seeds_ok"] = sum(1 for s in SEEDS if S[s]["ls"][f] is not None and C[s]["ls"][f] is not None and near(C[s]["ls"][f], S[s]["ls"][f]))
        c["pass"] = bool(c["mean_ok"] and c["seeds_ok"] >= 2)
    # 2 or 3 seeds of an arm not found at a frame of line (a) or (b): the line cannot be read and counts as failed
    lost = {f: {arm: [s for s in SEEDS if f in X[s]["notfound"]] for arm, X in (("picture", S), ("text", C))} for f in tfr}
    unread = [f for f in tfr if any(len(v) >= 2 for v in lost[f].values())]
    for k in "ab":
        L[k]["pass"] = all(c["pass"] for c in L[k]["cells"]) and not unread
    fail = [k for k in "abcde" if not L[k]["pass"]]
    m2w = L["e"]["cells"][0]
    return {"verdict": "read", "fail": fail, "lines": L, "lost": lost, "unread": unread,
            "not_decided_1": bool({"c", "d"} & set(fail)) and m2w["recipe"] > 1.2 * m2w["served"]}


def cell_text(c, per=""):
    p, t = c["served"], c["recipe"]
    extra = f"  mean {'ok' if c['mean_ok'] else 'NOT ok'}, seeds ok {c['seeds_ok']} of 3{per}" if "seeds_ok" in c else ""
    if c.get("pct") is not None:
        extra = f"  text {c['pct']:+.1f}% of the picture arm's"
    return (f"      {c['cell']:<24} picture {f2(p, 3, 8)}  text {f2(t, 3, 8)}  difference "
            f"{f2(None if p is None or t is None else t - p, 3, 8)}  {'pass' if c['pass'] else 'FAIL'}{extra}")


def section():
    recs = {(a, s): M2["rec"]("A", a, s) for a in TOK for s in SEEDS}
    X = {a: M2["rows"]("A", a, "raw") for a in TOK}
    load = next(d for d in map(json.loads, open(OUT / "setup.jsonl")) if d.get("kind") == "load")
    lines = [f"Mystic ({Path(load['transformer_file']).stem}), orbit ex6 (woman and yak, the prompt asks for a slow camera orbit), "
             f"10 s ({recs['text', 42]['frames']} frames), 1344x768, seeds {'/'.join(map(str, SEEDS))}; blx04 job {load['job']} "
             f"(label {load['label']}), tree head {load['commit'][:12]}; raw export x264 veryfast crf 17 mbtree=0, both arms alike",
             f"  rule: {ROOT}/RULE-MYSTIC4.txt, ORBIT WINDOWS / MEASURES / LINES (a)-(e) and the Tracker paragraph; measures by "
             "measure1402.py's code (motion, track, rows, judge, print_arm) and chat-run perframe.py (through pf1405.py, flicker to "
             "4 decimals) and bgkept.py; script tt-project/t1405/measure1405c.py",
             f"  start picture {M2['pic']('A')}; windows (x,y,w,h), MARGIN={RULE['M']}: DET {','.join(map(str, RULE['DET']))} "
             f"(tracked, under {RULE['FOUND']:.2f} = not found), SUBJ {','.join(map(str, RULE['SUBJ']))}, DET2 {','.join(map(str, RULE['DET2']))}; "
             f"measure1402.py's scene-A windows {'equal' if SAME else 'DIFFER FROM'} the rule's"]
    ok, why = True, []
    for s in SEEDS:
        rp, rt = recs["picture", s], recs["text", s]
        same = rp["noise_sha256"] == rt["noise_sha256"] and rp.get("lowres_noise_sha256") == rt.get("lowres_noise_sha256")
        shape = [(r["prompt"][0]["ran"], r["prompt"][0]["pictures_in_prompt"]) for r in (rp, rt)]
        rest = [(r["weights"], r["sampler"], r["ran_forwards"], r.get("lowres_forwards") or 0, r["size"], r["frames"]) for r in (rp, rt)]
        if not same:
            ok = False
            why.append(f"seed {s}: noise differs")
        if shape[0][0] != "fl2va" or shape[0][1] < 1 or shape[1] != ("t2va", 0) or rest[0] != rest[1]:
            ok = False
            why.append(f"seed {s}: the arms ran {shape} / {rest}")
        lines.append(f"  seed {s}: noise {'EQUAL' if same else 'DIFFERS'} (video {rt['noise_sha256'][0]['video'][:12]}); weights {rt['weights'][:16]}; "
                     f"pictures arm ran {shape[0][0]} with {shape[0][1]} picture(s), text arm ran {shape[1][0]} with {shape[1][1]}; "
                     f"one pass of {rt['ran_forwards']} forwards ({rt.get('lowres_forwards') or 0} small), sampler {rt['sampler']}; "
                     f"warnings {rt['warnings'] or rp['warnings'] or 'none'}; crc32 pictures {rp['crc32']} text {rt['crc32']}")
    lines.append("  ROWS (measure1402.py's print_arm; per seed and the seeds' mean; luma in grey levels against the picture, detail as a share of the picture's)")
    for a in TOK:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            M2["print_arm"]("A", a, X[a], "raw")
        lines += ["  " + ln for ln in buf.getvalue().rstrip("\n").split("\n")]
    J = judge4(X["picture"], X["text"])
    if J["verdict"] == "INCOMPLETE":
        ok = False
        why.append(f"seeds with both arms measured: {J['seeds']}")
    else:
        lines.append("  LINES, text alone against the picture in the prompt, 3-seed means (RULE-MYSTIC4 ORBIT LINES):")
        for k in "abcde":
            L = J["lines"][k]
            lines.append(f"  ({k}) {NAMES[k]}: {WORDS[k]}: {'holds' if L['pass'] else 'FAILS'}")
            for i, c in enumerate(L["cells"]):
                per = ""
                if k == "a":
                    key, f = ("lw", "ls")[i // 3], RULE["TFR"][i % 3]
                    per = " (" + ", ".join(
                        f"s{s} " + ("not found" if X["picture"][s][key][f] is None or X["text"][s][key][f] is None
                                    else "ok" if near(X["text"][s][key][f], X["picture"][s][key][f]) else "no") for s in SEEDS) + ")"
                lines.append(cell_text(c, per))
            if k in "ab" and J["unread"]:
                lines.append(f"      the tracker lost 2 or 3 seeds of an arm at frame(s) {J['unread']}: this line cannot be read and counts as failed")
        notfound = [f"{a} s{s} f{f} ({X[a][s]['corr'][f]:.2f})" for a in TOK for s in SEEDS for f in RULE["TFR"] if f in X[a][s]["notfound"]]
        lines.append("  tracker: " + ("found (correlation 0.30 or more) in every clip at frames 8, 24 and 120" if not notfound
                                      else "NOT FOUND at " + "; ".join(notfound) + " (Tracker paragraph applied)"))
        edge = [f"{a} s{s} f{f} ({X[a][s]['shift'][f][0]},{X[a][s]['shift'][f][1]})" for a in TOK for s in SEEDS for f in RULE["TFR"]
                if abs(X[a][s]["shift"][f][1]) == 48]
        if edge:
            lines.append("  told, decides nothing: the best match lies on the edge of the tracker's dy search (48 px) at " + "; ".join(edge)
                         + "; the rule reads found by correlation alone, so these cells count")
        fl2 = {key: [mean(round(X[a][s][key], 2) for s in SEEDS) for a in TOK] for key in ("fs", "fw")}
        c2 = all(t < p * 1.03 for p, t in fl2.values())
        lines.append(f"  reported, decides nothing: line (c) on perframe.py's own 2-decimal flicker reads {'holds' if c2 else 'FAILS'} "
                     f"({'the same' if c2 == J['lines']['c']['pass'] else 'NOT THE SAME'} as on 4 decimals)")
        m2w = J["lines"]["e"]["cells"][0]
        lines.append(f"  RULE-SCENE2's NOT DECIDED case 1 (line (c) or (d) failing while text alone's M2w is more than 20% above the "
                     f"picture arm's): {'APPLIES (under RULE-MYSTIC4 still a miss)' if J['not_decided_1'] else 'does not apply'} "
                     f"(M2w text {m2w['recipe']:.3f} against picture {m2w['served']:.3f}, {m2w['pct']:+.1f}%)")
    host = []
    for a in TOK:
        timed = [recs[a, s]["render_s"] for s in SEEDS if recs[a, s].get("timed")]
        r = recs[a, RECON]
        st, sec = r["step_s"], r["sections_s"]
        tot = sum(sec.values())
        lines.append(f"  seconds a clip, {a}: " + (f"{mean(timed):.2f} (mean of {len(timed)} timed clip(s))" if timed else "no timed clip")
                     + f"; reconcile on ex6-10-{TOK[a]}-s{RECON}{'' if r.get('timed') else ' (untimed)'}: {len(st)} full forwards {sum(st):.2f}"
                     f" + rest of the denoising section (set-up) {sec['denoising'] - sum(st):.2f} + prompt {sec['encoder']:.2f}"
                     f" + picture encode {sec['vae_encode']:.2f} + audio {sec['audio']:.2f} + decode {sec['vae']:.2f} = {tot:.2f};"
                     f" whole clip {r['render_s']:.2f}; residue {r['render_s'] - tot:+.2f} (between the stages)")
        host += [f"{a} s{s} {recs[a, s]['host']['load1']:.1f}/{recs[a, s]['host']['MemAvailable']}" for s in SEEDS if recs[a, s].get("timed")]
    p42, t42 = (recs[a, 42]["sections_s"]["encoder"] for a in TOK)
    lines.append(f"  told: s42 is each arm's first orbit clip in the process; its prompt section is {p42:.2f} s (picture) and {t42:.2f} s "
                 f"(text) against {recs['picture', 43]['sections_s']['encoder']:.2f} / {recs['text', 43]['sections_s']['encoder']:.2f} s at s43; "
                 "mean of s43 and s44: " + " / ".join(f"{a} {mean(recs[a, s]['render_s'] for s in (43, 44)):.2f}" for a in TOK))
    lines.append("  host of the timed clips (load1 / MemAvailable as in the record): " + ", ".join(host))
    fj = ROOT / "look" / "faces" / "faces.json"
    fd = json.loads(fj.read_text()) if fj.exists() else {}
    lines.append(f"  faces for line (g) (read by another reader, not here): 2x crops of a 224x224 window at 1344x768 under {ROOT}/look/faces/, "
                 "window x,y and how it was placed (eye: by eye on the frame; cascade: OpenCV Haar):")
    for s in SEEDS:
        for a in TOK:
            cells = [fd.get(f"s{s}-{a}-f{f}") for f in FACE_FR]
            lines.append(f"    s{s} {a}: " + "; ".join(
                f"f{f} " + ("missing" if e is None else f"not visible ({e['not_visible']})" if e.get("not_visible")
                            else e.get("no_window", "") if "x" not in e else f"{e['x']},{e['y']} {e['by'].split()[0]}")
                for f, e in zip(FACE_FR, cells)))
        lines.append(f"    contact sheet s{s}: {ROOT}/look/faces/{STEM}-s{s}-faces.jpg")
    for s in SEEDS:
        lines.append(f"  pair s{s}: {ROOT}/pairs/{STEM}-s{s}.mp4 (picture in prompt left, text alone right); look: "
                     f"{ROOT}/look/{STEM}-s{s}-q-strip.jpg")
    fails = [] if J["verdict"] == "INCOMPLETE" else J["fail"]
    if not ok:
        numbers = "CANNOT BE DECIDED: " + "; ".join(why)
    else:
        numbers = ("MISSES by numbers: " + ", ".join(f"({k}) {NAMES[k]}" for k in fails)) if fails else "every line (a)-(e) holds by numbers"
    lines.append("  NUMBERS: " + numbers + " (lines (f) dynamic_degree and (g) faces are added later by others)")
    put(ROOT / "sections" / f"{STEM}.txt", "\n".join(lines) + "\n")
    put(ROOT / "sections" / f"{STEM}.json", json.dumps({"numbers": numbers, "fails": fails, "decided": ok, "windows_equal_rule": SAME,
                                                       "judge": J, "rows": X, "faces": fd}, indent=1, default=str))
    print("\n".join(lines), flush=True)


def main():
    stage, seeds = (sys.argv[1] if len(sys.argv) > 1 else "all"), [int(v) for v in sys.argv[2:]] or list(SEEDS)
    if stage in ("measure", "all"):
        measure(seeds)
    if stage in ("pairs", "all"):
        pairs()
    if stage in ("strips", "all"):
        strips()
    if stage == "review":
        review(seeds)
    if stage in ("faces", "all"):
        faces(seeds)
    if stage in ("section", "all"):
        section()


if __name__ == "__main__":
    main()
