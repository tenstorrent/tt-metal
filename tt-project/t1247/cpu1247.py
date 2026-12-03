#!/usr/bin/env python3
"""cpu1247.py: task #1247's CPU step (RULE.txt section b). No device, no model, no clip rendered. The kept fed-back
frames of task #1226's ex6 chains (B as served clips 1-7, C the pick clips 2-7) and of task #1205's ex4 pick chain are
read, with labels.txt (labels by look, committed before this ran) as the truth:
  - the four chooser forms c1-32, c1-16, c2-32, c2-16: own and other score of every frame, the margin, T;
  - for each form that separates, the driver copy's own choose_scene run online with T on each chain: G1-G4;
  - beside it, per frame: the move of a full match to its scene's reference (drive_t1247.match_tone), the pick's move
    (full match to the first picture) and a2 (shares under 24 and over 232 after the tone step).
With --guard: a test of the driver's reset_when_far against task #1244's record (tt-project/t1244/cpu1244.json, b2) on
the same frames. That is a check of this task's driver code before a device job, not a CPU arm run again.
usage: fasth3-cpu python cpu1247.py <out.json> [--guard]   (prints the table; ttnn and the tree's modules are stubbed)"""
import json, os, sys, types
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
T26 = Path("/home/smarton/fasth3/data/t1226")  # read only
E6 = T26 / "out" / "lxhc"
E4 = Path("/home/smarton/fasth3/data/t1205/out/lxhc")  # read only
os.environ.update(T1247_ROOT="/home/smarton/fasth3/data/t1247/tmp/cpu-not-made", T1247_DEADLINE="0", T1247_LABEL="lxhc",
                  T1247_FRAME=str(T26 / "frames" / "ex4-first.png"), T1247_END=str(T26 / "frames" / "ex4-last.png"))
for name in ("ttnn", "models", "models.tt_dit", "models.tt_dit.pipelines", "models.tt_dit.pipelines.minimax_h3",
             "models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3", "models.tt_dit.pipelines.minimax_h3.policy",
             "models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo", "models.tt_dit.tests", "models.tt_dit.tests.models",
             "models.tt_dit.tests.models.minimax_h3", "models.tt_dit.tests.models.minimax_h3.common",
             "models.tt_dit.tests.models.minimax_h3.common_av"):
    sys.modules[name] = types.ModuleType(name)
sys.modules["models.tt_dit.pipelines.minimax_h3"].pipeline_minimax_h3 = sys.modules["models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3"]
sys.modules["models.tt_dit.pipelines.minimax_h3"].policy = sys.modules["models.tt_dit.pipelines.minimax_h3.policy"]
sys.modules["models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo"].MiniMaxH3TurboPipeline = object
sys.modules["models.tt_dit.tests.models.minimax_h3.common"].GALAXY_MESHES = [((4, 8), {})]
sys.modules["models.tt_dit.tests.models.minimax_h3.common_av"].weights_dir = lambda *a, **k: None
sys.path.insert(0, str(HERE))
import drive_t1247 as d

CAP = d.ARMS["mrlev085"]["reset_far"]
assert tuple(CAP) == (5.0, 0.9, 1.1) and d.ARMS["mrlev085"]["level"] == 0.85 and d.ARMS["mslev085"]["level"] == 0.85
FORMS = ("c1-32", "c1-16", "c2-32", "c2-16")  # RULE.txt b: this order, nothing else
MARGIN = 0.10


def tone(a8):  # tt-project/t1220/tone1220.py's formulas (PIL L and HSV on the full frame)
    im = Image.fromarray(a8)
    y = np.asarray(im.convert("L"), np.float32)
    return {"luma": float(y.mean()), "spread": float(y.std()), "sat": float(np.asarray(im.convert("HSV"), np.float32)[..., 1].mean()),
            "dark": 100 * float((y < 24).mean()), "bright": 100 * float((y > 232).mean())}


def load(p):
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"))


def labels():
    got = {}
    for line in open(HERE / "labels.txt"):
        if line.startswith("#") or not line.strip():
            continue
        case, chain, clip, label, name = line.split("|")[0].split()
        got[name if chain == "-" else (case, name)] = label
    return got


LAB = labels()
CHAINS = {  # name: (case, first picture, the fed-back frames in order: frame i ends clip i+1 and starts clip i+2)
    "ex6 B (as served)": ("ex6", [E6 / f"lxhc-ex6_a-k{k}.client.png" for k in range(1, 8)]),
    "ex6 C (the pick)": ("ex6", [E6 / "lxhc-ex6_a-k1.client.png"] + [E6 / f"lxhc-ex6_mlev085-k{k}.client.png" for k in range(2, 8)]),
    "ex4 (the pick)": ("ex4", [E4 / "lxhc-a-k1.client.png"] + [E4 / f"lxhc-mlev085-k{k}.client.png" for k in range(2, 8)]),
}
KEPT4 = [E4 / f"lxhc-mlev085-k{k}.start.png" for k in range(2, 9)]


def truth(case, frames):
    """By the labels: per fed-back frame (index i from 1; 0 is the first picture) its label, whether it opens a scene,
    and the index of its scene's reference."""
    first = d.first_of(case)
    lab = [LAB[Path(first).name]] + [LAB[(case, p.name)] for p in frames]
    assert "mixed" not in lab, "a mixed frame: RULE.txt b keeps it out of the margin; not written for"
    ref, out = {lab[0]: 0}, []
    for i in range(1, len(lab)):
        opened = lab[i] not in ref
        if opened:
            ref[lab[i]] = i
        out.append({"label": lab[i], "opened": opened, "ref": ref[lab[i]]})
    return lab, out


def scores(form, pics, lab, tr):
    """own and other of RULE.txt b for one chain, with the labels as the truth (the scenes and their latest members
    are the true ones)."""
    kind, w = form.split("-")
    t = [d.thumb(p, int(w)) for p in pics]
    scenes, rows = {lab[0]: {"ref": 0, "latest": 0}}, []
    for i in range(1, len(pics)):
        sc = {}
        for name, s in scenes.items():
            v = float(t[i] @ t[s["ref"]])
            sc[name] = max(v, float(t[i] @ t[s["latest"]])) if kind == "c2" else v
        own = sc.get(lab[i])
        other = max((v for name, v in sc.items() if name != lab[i]), default=None)
        rows.append({"own": own, "other": other, "scores": sc})
        if lab[i] in scenes:
            scenes[lab[i]]["latest"] = i
        else:
            scenes[lab[i]] = {"ref": i, "latest": i}
    return rows


def move(rec):
    return {"offset": rec["luma_offset"], "luma_gain": rec["luma_gain"], "colour_gain": rec["colour_gain"],
            "x_cap": [round(abs(rec["luma_offset"]) / CAP[0], 2), round(abs(rec["luma_gain"] - 1) / (CAP[2] - 1), 2),
                      round(abs(rec["colour_gain"] - 1) / (CAP[2] - 1), 2)]}


def fmt_move(m):
    return f"off {m['offset']:+6.2f} k {m['luma_gain']:.3f} g {m['colour_gain']:.3f} (x cap {m['x_cap'][0]:.2f} {m['x_cap'][1]:.2f} {m['x_cap'][2]:.2f})"


out = {"cap": list(CAP), "margin_needed": MARGIN, "chains": {}, "forms": {}}
data = {}
for cname, (case, frames) in CHAINS.items():
    first = d.first_of(case)
    pics = [load(first)] + [load(p) for p in frames]
    lab, tr = truth(case, frames)
    data[cname] = (case, first, frames, pics, lab, tr)

# 1. the four forms: own, other, margin, T (B's clip 1 frame is also C's: counted once)
seen_frames = set()
uniq = {}  # cname -> list of bool: count this frame in the margin
for cname, (case, first, frames, pics, lab, tr) in data.items():
    uniq[cname] = []
    for p in frames:
        uniq[cname].append(str(p) not in seen_frames)
        seen_frames.add(str(p))
assert sum(sum(v) for v in uniq.values()) == 20, uniq
print("CHOOSER FORMS (RULE.txt b; labels.txt is the truth; own = score for the frame's own scene when it exists, other = highest")
print("score for any other scene that exists; '-' = none exists)")
go_form = None
for form in FORMS:
    f = {"chains": {}}
    owns, others = [], []
    print(f"\n form {form}")
    for cname, (case, first, frames, pics, lab, tr) in data.items():
        rows = scores(form, pics, lab, tr)
        f["chains"][cname] = rows
        for i, (p, r) in enumerate(zip(frames, rows)):
            if uniq[cname][i]:
                if r["own"] is not None:
                    owns.append((r["own"], f"{cname} clip {i + 1}"))
                if r["other"] is not None:
                    others.append((r["other"], f"{cname} clip {i + 1}"))
            show = lambda v: "   -  " if v is None else f"{v:6.3f}"
            print(f"   {cname:18s} clip {i + 1} {lab[i + 1]:9s} {'opens' if tr[i]['opened'] else 'joins'}  own {show(r['own'])}  other {show(r['other'])}"
                  f"   scores {' '.join(f'{k}={v:.3f}' for k, v in r['scores'].items())}{'' if uniq[cname][i] else '   (same frame as B clip 1)'}")
    lo, hi = min(owns), max(others)
    f.update(lowest_own=lo[0], lowest_own_at=lo[1], highest_other=hi[0], highest_other_at=hi[1], margin=lo[0] - hi[0],
             separates=bool(lo[0] - hi[0] >= MARGIN), T=round((lo[0] + hi[0]) / 2, 4), n_own=len(owns), n_other=len(others))
    print(f"   lowest own {lo[0]:.3f} ({lo[1]}; {len(owns)} frames have one)   highest other {hi[0]:.3f} ({hi[1]}; {len(others)} frames have one)   "
          f"margin {f['margin']:+.3f}   {'SEPARATES, T = %.4f' % f['T'] if f['separates'] else 'does not separate (needs +0.10)'}")
    # 2. the driver's chooser online, for a form that separates
    if f["separates"]:
        g = {"G1": True, "G2": True, "G3_scene": True, "G4": False, "online": {}}
        for cname, (case, first, frames, pics, lab, tr) in data.items():
            got = d.choose_scene(pics, form, f["T"])
            g["online"][cname] = got
            for i, (a, b) in enumerate(zip(got, tr)):
                ok = a["opened"] == b["opened"] and a["ref"] == b["ref"]
                same = lab[a["ref"]] == lab[i + 1]
                if not ok:
                    g["G1"] = False
                if not a["opened"] and not same:
                    g["G2"] = False
                if case == "ex4" and (a["scene"] != 1 or a["opened"]):
                    g["G3_scene"] = False
                if case == "ex6" and not a["opened"] and a["ref"] != 0:
                    g["G4"] = True
                print(f"   online T {f['T']:.4f}: {cname:18s} clip {i + 1} -> scene {a['scene']} {'opens' if a['opened'] else 'joins, reference = ' + ('first picture' if a['ref'] == 0 else 'clip %d frame' % a['ref'])}"
                      f"  [{'as labelled' if ok else 'NOT as labelled: ' + lab[i + 1] + (' opens' if b['opened'] else ' joins ref %d' % b['ref'])}]")
        f["online"] = g
    out["forms"][form] = f

# 3. per frame: the move of a full match to its scene's reference, the pick's move, a2; ex4: the fed picture against the kept one
print("\nMOVES (not part of GO; RULE.txt a: reported, each also as a multiple of the cap 5 levels / 0.9 .. 1.1)")
g3_pics = True
for cname, (case, first, frames, pics, lab, tr) in data.items():
    t_first = tone(pics[0])
    print(f"\n {cname}: first picture luma {t_first['luma']:.1f} spread {t_first['spread']:.1f} sat {t_first['sat']:.1f} under24 {t_first['dark']:.1f}% over232 {t_first['bright']:.1f}%")
    rows = []
    for i, p in enumerate(frames):
        x, b = pics[i + 1], tr[i]
        t0 = tone(x)
        _, rec_pick = d.match_tone(x, first)
        row = {"frame": p.name, "ends_clip": i + 1, "label": lab[i + 1], "opens": b["opened"], "as_fed_back": t0, "pick_move": move(rec_pick)}
        head = (f"   clip {i + 1} {lab[i + 1]:9s} as fed back luma {t0['luma']:6.1f} spread {t0['spread']:5.1f} sat {t0['sat']:6.1f} under24 {t0['dark']:4.1f}% "
                f"over232 {t0['bright']:4.1f}%")
        if b["opened"]:
            after = x
            print(f"{head}\n        per scene: opens the scene, no tone match                         | pick: {fmt_move(row['pick_move'])}")
        else:
            ref = first if b["ref"] == 0 else str(frames[b["ref"] - 1])
            after, rec = d.match_tone(x, ref)
            ta, tref = tone(after), tone(load(ref))
            row["scene_ref"], row["scene_move"], row["after_tone"] = Path(ref).name, move(rec), ta
            near = lambda key: min(abs(ta[key] - tref[key]), abs(ta[key] - t0[key]))
            row["a2"] = {"dark": [round(ta["dark"], 2), round(tref["dark"], 2), round(t0["dark"], 2)],
                         "bright": [round(ta["bright"], 2), round(tref["bright"], 2), round(t0["bright"], 2)],
                         "ok": bool(near("dark") <= 3 and near("bright") <= 3)}
            print(f"{head}\n        per scene (to {('first picture' if b['ref'] == 0 else Path(ref).name[5:-11]):16s}): {fmt_move(row['scene_move'])} | pick: {fmt_move(row['pick_move'])}\n"
                  f"        a2 after/reference/own: under24 {ta['dark']:.1f}/{tref['dark']:.1f}/{t0['dark']:.1f}%  over232 {ta['bright']:.1f}/{tref['bright']:.1f}/{t0['bright']:.1f}%"
                  f"  {'ok' if row['a2']['ok'] else 'MISS'}")
        if case == "ex4":  # G3: the picture arm P would feed (by the labels: the full match to the first picture, then the level) against the pick's kept one
            fed = d.level_detail(after, 0.85, first=first)[0]
            want = load(KEPT4[i])
            tf, tw = tone(fed), tone(want)
            q = {"identical": bool(np.array_equal(fed, want)), "d_luma": tf["luma"] - tw["luma"], "spread": tf["spread"] / tw["spread"], "sat": tf["sat"] / tw["sat"]}
            q["ok"] = bool(abs(q["d_luma"]) <= 1 and abs(q["spread"] - 1) <= 0.01 and abs(q["sat"] - 1) <= 0.01)
            row["g3"] = q
            g3_pics = g3_pics and q["ok"]
            print(f"        G3 against {KEPT4[i].name}: identical {q['identical']}, luma {q['d_luma']:+.2f}, spread x{q['spread']:.3f}, sat x{q['sat']:.3f}  {'ok' if q['ok'] else 'MISS'}")
        rows.append(row)
    out["chains"][cname] = {"case": case, "first": t_first, "rows": rows}

# 4. GO
print("\nGO CHECK (RULE.txt b)")
for form in FORMS:
    f = out["forms"][form]
    if not f["separates"]:
        print(f" {form}: does not separate (margin {f['margin']:+.3f}; lowest own {f['lowest_own']:.3f} at {f['lowest_own_at']}, highest other {f['highest_other']:.3f} at {f['highest_other_at']})")
        continue
    g = f["online"]
    g["G3"] = bool(g["G3_scene"] and g3_pics)
    f["go"] = bool(g["G1"] and g["G2"] and g["G3"] and g["G4"])
    print(f" {form}: separates (margin {f['margin']:+.3f}, T {f['T']:.4f}) | G1 {g['G1']} | G2 {g['G2']} | G3 {g['G3']} (all ex4 frames scene 1: {g['G3_scene']}; "
          f"fed picture = the pick's kept one: {g3_pics}) | G4 {g['G4']} | {'GO' if f['go'] else 'no go'}")
first_sep = next((form for form in FORMS if out["forms"][form]["separates"]), None)
go = bool(first_sep and out["forms"][first_sep]["go"])
out.update(first_form_that_separates=first_sep, go=go, arm="mslev085" if go else "mrlev085")
a2_miss = [(c, r["ends_clip"]) for c, v in out["chains"].items() for r in v["rows"] if "a2" in r and not r["a2"]["ok"]]
out["a2_missed"] = a2_miss
print(f" a2 (reported, does not decide alone): missed on {len(a2_miss)} joined frames {a2_miss if a2_miss else ''}")
print(f"RESULT: {'GO: arm P (mslev085) with form %s, T %.4f' % (first_sep, out['forms'][first_sep]['T']) if go else 'NO GO: arm G (mrlev085, reset when far) is the one chain'}")
print("Limit: T is fitted to these 20 frames; no stream is held out.")
if go:
    json.dump({"form": first_sep, "T": out["forms"][first_sep]["T"], "margin": round(out["forms"][first_sep]["margin"], 4),
               "from": "tt-project/t1247/cpu1247.py on the 20 kept frames (RULE.txt b)"}, open(HERE / "chooser.json", "w"), indent=1)

if "--guard" in sys.argv:  # the driver's guard step against task 1244's record of (b2) on the same frames
    rec44 = json.load(open(HERE.parent / "t1244" / "cpu1244.json"))
    print("\nDRIVER CODE CHECK (reset_when_far of drive_t1247.py against tt-project/t1244/cpu1244.json, b2; not a new CPU arm)")
    allok, out["guard_code_check"] = True, {}
    for cname, key in (("ex6 B (as served)", "ex6_B"), ("ex6 C (the pick)", "ex6_C"), ("ex4 (the pick)", "ex4")):
        case, first, frames, pics, lab, tr = data[cname]
        ref, flags, same = first, [], True
        for i, p in enumerate(frames):
            pic, rec, ref = d.reset_when_far(pics[i + 1], ref, p, CAP)
            old = rec44[key]["rows"][i]["cand"]["b2"]["match"]
            flags.append(rec["reset"])
            same = same and rec["reset"] == old["reset"] and (rec["reset"] or all(rec[k] == old[k] for k in ("luma_gain", "luma_offset", "colour_gain")))
        allok = allok and same
        out["guard_code_check"][cname] = {"resets": flags, "same_as_task_1244": bool(same)}
        print(f" {cname:18s} resets {''.join('R' if x else 'm' for x in flags)} ({sum(flags)} of {len(flags)}): {'same as task 1244 record' if same else 'DIFFERS from task 1244 record'}")
    out["guard_code_ok"] = bool(allok)

args = [a for a in sys.argv[1:] if not a.startswith("--")]
if args:
    json.dump(out, open(args[0], "w"), indent=1)
sys.exit(0)
