#!/usr/bin/env python3
"""t1048: the mechanical part of the slow-camera switch table (from t1045's post1045.py). CPU only; run it as
`tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I post1048.py <stage>`.
  numbers  copy our clips into the result folder (clips/), the chat agent's reference clips of the same cases and
           seeds into refs/ (read in place, nothing written beside them); measure every clip with the chat agent's
           shimmer.py and shimser.py (imported from its folder, nothing written there): shimmer.jsonl (one line a
           clip), shimser.jsonl (the series); times.json; then `page`. Prints a `ROWS: ...` line (the chain's note).
  bgpairs  bg-pairs.txt for tt-project/t990/bgstab.py: every arm's clip against the dense base arm's clip.
  page     judge.json, SWITCH.txt and index.html from shimmer.jsonl, times.json, bg/rows.jsonl and, when it exists,
           conclusion.txt (the worker's reading, written after the table).
The rule is RULES.txt (written before any clip); this file only applies it. A stage skips what is on disk.
"""
import html, importlib.util, json, os, re, shutil, statistics, subprocess, sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"  # four clips at a time below, one thread each
import numpy as np

sys.dont_write_bytecode = True  # the tools are imported from the chat agent's folder: nothing is written there
HERE = Path(__file__).resolve().parent
if (HERE / "shim" / "ffmpeg").exists():  # every ffmpeg started below (the tools' too) decodes with one thread
    os.environ["PATH"] = f"{HERE / 'shim'}:{os.environ['PATH']}"
SHA = "044720054576"
DATA = Path(os.environ.get("T1048_DATA", "/home/smarton/fasth3/data/t1048"))
DEST = Path(os.environ.get("T1048_DEST", "/home/smarton/fasth3/private/dense-parity-v1t/slow-camera-switches"))
TOOLS = Path("/home/smarton/chat-run")
BORDER = (0, 4, 8, 12, 16)
TARGET_S = 3.7
FILES = {"turbo": "10Eros-Max v1.0 Turbo", "mystic": "Mystic 0.25"}
CLIPS = [("4", 42), ("1", 42), ("4", 43), ("1", 43)]
ARMS = [f"{s}-{m}-{a}" for a in ("sol", "dense") for m in ("served", "exact") for s in ("euler", "lcm")]
BASE, DENSE_BASE = "euler-served-sol", "euler-served-dense"
SPEC_CELL = {"euler-served-sol": "euler-served", "euler-exact-sol": "euler-exact", "lcm-served-sol": "lcm-served", "lcm-exact-sol": "lcm-exact"}
# attention of the reference rows (message id 1905): mystic8e and mysticw are Sol clips (box f302q ran a tree without
# 9cf21b09f31, which ignored the dense request: sulphur's note 0a09bd55a413a236, 07:45 PST 11-30); never a dense Mystic row
REFS = {"chili": "Chili", "turbo8e": "chat agent's Turbo 8 Euler (served; reads as dense)", "mystic8e": "chat agent's Mystic 8 Euler (served; Sol clips)",
        "h3": "full H3 (as served; attention not recorded)"}
CHAT_8E = {"turbo": "turbo8e", "mystic": "mystic8e"}
# message id 1875: serving has two exports; arms are compared at one export only, and the table says which
EXPORT = "export: /v1 path, x264 ultrafast crf 20, no sharpen"
# the chat agent's web-app renders (veryfast crf 17 with a luma unsharp 1.0) beside its /v1 renders: scoring only,
# one extra row a pair, never part of the switch verdict
WEB = {"mysticw": ("mystic8e", "Mystic, 8 forwards, Sol", "Mystic, 8 forwards, Sol", "same model, forwards, seeds and attention (Sol): differs in export and sharpen"),
       "turbow": ("turbo8e", "Turbo, its default 6 forwards, Sol", "Turbo, 8 forwards, reads as dense",
                  "differs in export and sharpen AND in forwards (6 against 8) AND in attention (Sol against dense): this row does not tell them apart")}
CHILI_JOBS = TOOLS / "ref" / "chili-jobs"
MEAS = [("shimmer", "median", 4), ("shimmer_p90", "worst tenth", 4), ("spike_height", "spike height", 4), ("between", "between spikes", 4), ("detail", "detail", 2)]
RULED = ("shimmer_p90", "spike_height")
FLAGS = {"dense": [True] * 8, "sol": [True] * 3 + [False] * 5}


def arm_label(arm):
    s, m, a = arm.split("-")
    return f"{'Euler' if s == 'euler' else 'LCM'}, {m} math, {'Sol (tree default)' if a == 'sol' else 'dense'}"


def switches(arm, base=BASE):
    return [n for n, x, y in zip(("sampler", "math", "attention"), arm.split("-"), base.split("-")) if x != y]


def switch_name(arm, base=BASE):
    s, m, a = arm.split("-")
    on = switches(arm, base)
    words = {"sampler": "LCM" if s == "lcm" else "Euler", "math": f"{m} math", "attention": "dense attention (Sol off)" if a == "dense" else "Sol attention"}
    return " + ".join(words[x] for x in on) if on else "the base arm"


def label_of(file, arm):
    _, m, a = arm.split("-")
    return f"{file}-served" if m == "served" else f"{file}-exact" if a == "dense" else f"{file}-exactsol"


def clip_name(file, arm, case, seed):
    return f"{file}-{arm}-c{case}-s{seed}"


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def records():
    """name -> the job record of every kept clip whose mp4 is on disk (the last record wins)."""
    out = {}
    for file in FILES:
        for part in ("served", "exact", "exactsol"):
            d = DATA / "out" / f"{SHA}-{file}-{part}"
            for r in rows(d / "results.jsonl"):
                if "error" not in r and not r.get("warm_up") and (d / f"{r['name']}.mp4").exists():
                    out[r["name"]] = {**r, "path": str(d / f"{r['name']}.mp4")}
    return out


def tool(name):
    argv, sys.argv = sys.argv, [str(TOOLS / name)]  # its command-line loop sees no clip
    spec = importlib.util.spec_from_file_location(f"t1048_{name[:-3]}", TOOLS / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.argv = argv
    return mod


def spike(sh):
    """RULES.txt: the border pairs are i mod 17 in BORDER; a short series is not put on the cycle."""
    if len(sh) < 242:
        return {"n": len(sh), "spike_height": None, "between": None, "spike_p90": None}
    b = [x for i, x in enumerate(sh) if i % 17 in BORDER]
    o = [x for i, x in enumerate(sh) if i % 17 not in BORDER]
    return {"n": len(sh), "spike_height": round(float(np.median(b)), 4), "between": round(float(np.median(o)), 4),
            "spike_p90": round(float(np.percentile(b, 90)), 4), "series_median": round(float(np.median(sh)), 4),
            "series_p90": round(float(np.percentile(sh, 90)), 4)}


def encode(path):
    """What the file says about its own encode: the stream fields and x264's settings line when it is in the stream."""
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=codec_name,profile,pix_fmt,width,height,r_frame_rate,nb_frames,bit_rate", "-of", "json", str(path)],
                       capture_output=True, text=True)
    s = (json.loads(p.stdout or "{}").get("streams") or [{}])[0]
    m = re.search(rb"x264 - core (\d+)[^\x00]*?options: ([^\x00]*)", Path(path).read_bytes())
    out = {k: s.get(k) for k in ("codec_name", "profile", "pix_fmt", "width", "height", "r_frame_rate", "nb_frames", "bit_rate")}
    out["x264"] = None
    if m:
        opts = dict(kv.split("=", 1) for kv in m.group(2).decode("ascii", "replace").split() if "=" in kv)
        out["x264"] = {k: opts.get(k) for k in ("rc", "crf", "me", "subme", "ref", "bframes", "cabac", "deblock", "mbtree", "aq") if k in opts}
    return out


def timing(r):
    """Parts of one request's render seconds; they add up to render_s (reconcile). Dense and sparse forwards apart:
    a steady forward of a kind = the median of its steps (the first step of the clip left out: it carries set-up)."""
    steps, sec = r["step_s"], r["sections_s"]
    flags = (r.get("dense_steps") or [True] * len(steps))[-len(steps):]
    dense = [s for i, (s, f) in enumerate(zip(steps, flags)) if f and i > 0]
    sparse = [s for i, (s, f) in enumerate(zip(steps, flags)) if not f and i > 0]
    d = statistics.median(dense) if dense else steps[0]
    sp = statistics.median(sparse) if sparse else None
    n_d, n_s = sum(flags), len(flags) - sum(flags)
    forwards = d * n_d + (sp or 0.0) * n_s
    t = dict(render_s=r["render_s"], export_s=r.get("export_s"), forwards=len(steps), dense_forwards=n_d, sparse_forwards=n_s,
             dense_forward_s=round(d, 3), sparse_forward_s=None if sp is None else round(sp, 3), forwards_s=round(forwards, 3),
             setup_s=round(steps[0] - d, 3), step_jitter_s=round(sum(steps) - forwards - (steps[0] - d), 3),
             denoise_other_s=round(sec.get("denoising", 0.0) - sum(steps), 3), encoder_s=sec.get("encoder", 0.0),
             audio_s=sec.get("audio", 0.0), vae_s=sec.get("vae", 0.0),
             other_sections_s=round(sum(v for k, v in sec.items() if k not in ("denoising", "encoder", "audio", "vae")), 3),
             residue_s=round(r["render_s"] - sum(sec.values()), 3), step_s=steps, sections_s=sec, host=r.get("host"), job=r.get("job"))
    parts = (t["forwards_s"] + t["setup_s"] + t["step_jitter_s"] + t["denoise_other_s"] + t["encoder_s"] + t["audio_s"]
             + t["vae_s"] + t["other_sections_s"] + t["residue_s"])
    t["reconcile_gap_s"] = round(r["render_s"] - parts, 3)
    return t


def med(xs, nd=3):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), nd) if xs else None


def times(res):
    """times.json: every clip's parts, and per arm the medians over its clips (render = request to frames)."""
    out = {"target_s": TARGET_S, "how": "render_s = encoder + denoising (set-up + forwards + jitter + other) + audio + vae + other sections + residue; "
           "whole clip = render_s + export_s; medians over the arm's clips", "arms": {}, "clips": {n: timing(r) for n, r in res.items()}}
    for file in FILES:
        for arm in ARMS:
            ts = [out["clips"][n] for n in (clip_name(file, arm, c, s) for c, s in CLIPS) if n in out["clips"]]
            if not ts:
                continue
            a = {k: med([t[k] for t in ts]) for k in ("render_s", "export_s", "dense_forward_s", "sparse_forward_s", "forwards_s", "setup_s", "step_jitter_s",
                                                    "denoise_other_s", "encoder_s", "audio_s", "vae_s", "other_sections_s", "residue_s", "reconcile_gap_s")}
            a["clips"] = len(ts)
            a["clip_s"] = med([t["render_s"] + (t["export_s"] or 0.0) for t in ts])
            a["gap_to_target_s"] = round(a["clip_s"] - TARGET_S, 3)
            out["arms"][f"{file}-{arm}"] = a
    for file in FILES:
        b = out["arms"].get(f"{file}-{BASE}")
        for arm in ARMS:
            a = out["arms"].get(f"{file}-{arm}")
            if a and b:
                a["added_s"] = round(a["clip_s"] - b["clip_s"], 3)
    return out


def now():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%H:%M PST")


def fmt(x, nd=4):
    return "-" if x is None else f"{x:.{nd}f}"


def clip_list(res):
    mine = [(n, Path(r["path"]), "t1048") for n, r in sorted(res.items())]
    refs = [(f"{tag}-c{c}-s{s}", TOOLS / "ref" / f"{tag}-slo-ex{c}-t2v-10s_{s}.mp4", "reference") for tag in [*REFS, *WEB] for c, s in CLIPS]
    return refs + mine  # the reference clips first: they are the yardstick


def numbers():
    (DEST / "clips").mkdir(parents=True, exist_ok=True)
    (DEST / "refs").mkdir(parents=True, exist_ok=True)
    res = records()
    todo_copy = [(Path(r["path"]), DEST / "clips" / f"{n}.mp4") for n, r in res.items()]
    todo_copy += [(p, DEST / "refs" / p.name) for _, p, g in clip_list(res) if g == "reference" and p.exists()]
    for src, dst in todo_copy:
        if not dst.exists():
            shutil.copy2(src, dst.with_suffix(".part"))
            dst.with_suffix(".part").rename(dst)
    (DEST / "times.json").write_text(json.dumps(times(res), indent=1) + "\n")
    have = {r["name"]: r for r in rows(DEST / "shimmer.jsonl")}
    todo = [c for c in clip_list(res) if c[0] not in have and c[1].exists()]
    missing = [str(c[1]) for c in clip_list(res) if not c[1].exists()]
    if missing:
        print("missing reference clips:", missing, flush=True)
    if todo:
        m1, m2 = tool("shimmer.py"), tool("shimser.py")
        from concurrent.futures import ThreadPoolExecutor

        def one(c):
            name, path, group = c
            a, b = m1.measure(str(path)), m2.measure(str(path))
            rec = {"name": name, "clip": str(path), "group": group, **{k: a[k] for k in ("frames", "shimmer", "shimmer_p90", "noise_rms", "detail")},
                   **spike(b["sh"]), "encode": encode(path), "measured": now()}
            return rec, {"name": name, "sh": b["sh"], "ns": b.get("ns")}

        with ThreadPoolExecutor(4) as pool:
            for rec, series in pool.map(one, todo):
                with (DEST / "shimser.jsonl").open("a") as f:
                    f.write(json.dumps(series) + "\n")
                with (DEST / "shimmer.jsonl").open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                have[rec["name"]] = rec
                print("measured", rec["name"], rec["shimmer"], rec["shimmer_p90"], rec["spike_height"], rec["detail"], now(), flush=True)
    j = page()
    only = sys.argv[2:3]  # the chain's note carries the rows of the file its job rendered
    print("ROWS: " + " || ".join(rows_line(j, f) for f in FILES if j["files"][f]["clips"] and (not only or f in only)), flush=True)


def bgpairs():
    res = records()
    lines = []
    for file in FILES:
        for arm in ARMS:
            for c, s in CLIPS:
                d, a = clip_name(file, DENSE_BASE, c, s), clip_name(file, arm, c, s)
                if arm != DENSE_BASE and d in res and a in res:
                    lines.append(f"{a} {DEST / 'clips' / (d + '.mp4')} {DEST / 'clips' / (a + '.mp4')}")
    (DEST / "bg").mkdir(parents=True, exist_ok=True)
    (DEST / "bg-pairs.txt").write_text("\n".join(lines) + "\n")
    print(f"bg-pairs.txt: {len(lines)} pairs", flush=True)


# ---- the rule (RULES.txt) ----

def side(have, names):
    """Per-clip records of one row (an arm or a reference), keyed like CLIPS; a missing clip is absent."""
    return {k: have[n] for k, n in zip(CLIPS, names) if n in have}


def mean_of(recs, key, keys=None):
    xs = [r[key] for k, r in recs.items() if (keys is None or k in keys) and r.get(key) is not None]
    return float(np.mean(xs)) if xs else None


def floor(recs, key):
    """N: the mean over the two cases of |seed 42 - seed 43| of the base arm; None until its 4 clips are measured."""
    d = []
    for case in ("4", "1"):
        a, b = recs.get((case, 42), {}).get(key), recs.get((case, 43), {}).get(key)
        if a is None or b is None:
            return None
        d.append(abs(a - b))
    return float(np.mean(d))


def compare(arm, base, chili, N, key):
    common = [k for k in CLIPS if arm.get(k, {}).get(key) is not None and base.get(k, {}).get(key) is not None]
    if not common:
        return None
    a, b = mean_of(arm, key, common), mean_of(base, key, common)
    lower = sum(arm[k][key] < base[k][key] for k in common)
    higher = sum(arm[k][key] > base[k][key] for k in common)
    out = {"arm": a, "base": b, "diff": a - b, "pct": 100 * (a - b) / b if b else None, "lower": lower, "higher": higher, "n": len(common), "N": N}
    if len(common) < 4 or N is None:
        out["verdict"] = f"first look ({len(common)} of 4 clips)"
    elif b - a > N and lower >= 3:
        out["verdict"] = "closes the gap"
    elif a - b > N and higher >= 3:
        out["verdict"] = "worse"
    else:
        out["verdict"] = "no change (inside the seed spread)"
    c = mean_of(chili, key, common)
    out["chili"] = c
    if c is not None:
        out["gap"] = b - c
        out["gap_closed_pct"] = None if b - c <= 0 else 100 * (b - a) / (b - c)
        out["left"] = a - c
    return out


def judge(have, tm, bg):
    j = {"made": now(), "export": EXPORT, "export_check": export_check(have), "web_export": web_rows(have), "files": {}}
    cj = chili_jobs()
    for file in FILES:
        chili = side(have, [f"chili-c{c}-s{s}" for c, s in CLIPS])
        arms = {arm: side(have, [clip_name(file, arm, c, s) for c, s in CLIPS]) for arm in ARMS}
        base, dbase = arms[BASE], arms[DENSE_BASE]
        N = {"sol": {k: floor(base, k) for k, _, _ in MEAS}, "dense": {k: floor(dbase, k) for k, _, _ in MEAS}}
        f = {"label": FILES[file], "clips": sum(len(v) for v in arms.values()), "floor": N, "arms": {},
             "chili": {"n": len(chili), **{k: mean_of(chili, k) for k, _, _ in MEAS}}, "refs": {}}
        for tag in ("h3", CHAT_8E[file]):
            r = side(have, [f"{tag}-c{c}-s{s}" for c, s in CLIPS])
            f["refs"][tag] = {"n": len(r), **{k: mean_of(r, k) for k, _, _ in MEAS}}
        for arm, recs in arms.items():
            a = {"label": arm_label(arm), "n": len(recs), "spec_cell": SPEC_CELL.get(arm), **{k: mean_of(recs, k) for k, _, _ in MEAS},
                 "not_measured": [clip_name(file, arm, *k) for k, r in recs.items() if r.get("spike_height") is None],
                 "missing": [clip_name(file, arm, *k) for k in CLIPS if k not in recs], "times": tm["arms"].get(f"{file}-{arm}")}
            for name, b, n in (("vs_base", base, N["sol"]), ("vs_dense", dbase, N["dense"])):
                if arm == (BASE if name == "vs_base" else DENSE_BASE) or not recs:
                    continue
                c = {k: compare(recs, b, chili, n[k], k) for k in RULED}
                det = compare(recs, b, chili, n["detail"], "detail")
                c["softer"] = bool(det and det["base"] and det["arm"] < 0.95 * det["base"])
                c["detail_pct"] = det and det["pct"]
                a[name] = c
            if recs and len(chili) == 4 and len(recs) == 4 and all(N["sol"][k] is not None for k in RULED):
                a["at_chili"] = all(a[k] is not None and a[k] - f["chili"][k] <= N["sol"][k] for k in RULED)
            rs = [bg[n] for n in (clip_name(file, arm, c, s) for c, s in CLIPS) if n in bg]
            if rs:
                def outside(r):
                    if not r.get("valid") or r.get("ratio_own") is None:
                        return None
                    return r["ratio_own"] - 1 > 0.5 or r["arm"]["static_frac"] < 0.7 * r["dense"]["static_frac"]
                o = [outside(r) for r in rs]
                a["bg"] = {"n": len(rs), "ratio_own": [r.get("ratio_own") for r in rs], "outside": sum(x is True for x in o), "not_valid": sum(x is None for x in o),
                           "static_frac": [[r["dense"]["static_frac"], r["arm"]["static_frac"]] for r in rs if r.get("valid")],
                           "ratio_own_median": med([r.get("ratio_own") for r in rs])}
            f["arms"][arm] = a
        # line 1: among the arms that close the gap on the worst tenth against the base arm and are not softer, the
        # lowest worst tenth; another such arm with fewer switches within N of it is named instead
        cand = [arm for arm, a in f["arms"].items() if a.get("vs_base") and a["vs_base"]["shimmer_p90"]
                and a["vs_base"]["shimmer_p90"]["verdict"] == "closes the gap" and not a["vs_base"]["softer"]]
        named = None
        if cand:
            best = min(cand, key=lambda x: f["arms"][x]["shimmer_p90"])
            near = [x for x in cand if f["arms"][x]["shimmer_p90"] - f["arms"][best]["shimmer_p90"] <= N["sol"]["shimmer_p90"]]
            named = min(near, key=lambda x: (len(switches(x)), f["arms"][x]["shimmer_p90"]))
        f["complete"] = all(a["n"] == 4 for a in f["arms"].values()) and len(chili) == 4
        f["line1"] = {"named": named, "candidates": cand, "softer": [arm for arm, a in f["arms"].items() if a.get("vs_base") and a["vs_base"]["softer"]]}
        # cross-check: the chat agent's 8-forward Euler clips beside our Euler served rows, clip by clip
        theirs = side(have, [f"{CHAT_8E[file]}-c{c}-s{s}" for c, s in CLIPS])
        x = []
        for k in CLIPS:
            if k in theirs:
                row = {"clip": f"c{k[0]}-s{k[1]}"}
                for key in RULED:
                    t = theirs[k].get(key)
                    row[key] = {"theirs": t}
                    for nm, ours in (("dense", dbase), ("sol", base)):
                        o = ours.get(k, {}).get(key)
                        row[key][nm] = o
                        row[key][f"{nm}_pct"] = None if o is None or not t else 100 * (o - t) / t
                row["over_15"] = [key for key in RULED if row[key]["dense_pct"] is not None and abs(row[key]["dense_pct"]) > 15]
                x.append(row)
        f["cross_check"] = x
        f["chili_jobs"] = cj
        j["files"][file] = f
    return j


def enc_sig(r):
    """One line of what a clip's own x264 settings line says (the preset's name is not stored; its settings are)."""
    x = (r.get("encode") or {}).get("x264")
    if not x:
        return "no x264 settings line in the stream"
    return " ".join(f"{k}={x[k]}" for k in ("rc", "crf", "me", "subme", "ref", "cabac", "bframes", "mbtree") if k in x)


def is_v1_export(r):
    """x264 ultrafast at crf 20 as the file records it (ultrafast: me=dia subme=0 cabac=0 bframes=0 mbtree=0)."""
    x = (r.get("encode") or {}).get("x264") or {}
    return x.get("crf") == "20.0" and x.get("me") == "dia" and x.get("subme") == "0" and x.get("cabac") == "0"


def export_check(have):
    """The export every measured clip carries, read from the file: ours and the /v1 references must be ultrafast crf 20."""
    mine = [r for r in have.values() if r.get("group") == "t1048"]
    out = {"ours": {"clips": len(mine), "settings": sorted({enc_sig(r) for r in mine}), "not_v1": sorted(r["name"] for r in mine if not is_v1_export(r))}}
    for tag in [*REFS, *WEB]:
        rs = [have[n] for n in (f"{tag}-c{c}-s{s}" for c, s in CLIPS) if n in have]
        out[tag] = {"clips": len(rs), "settings": sorted({enc_sig(r) for r in rs}), "v1": bool(rs) and all(is_v1_export(r) for r in rs)}
    return out


def web_rows(have):
    """Extra rows of message id 1875, scoring only: the chat agent's web-export clip beside its /v1 clip of the same
    case and seed. Two exports are compared here and nowhere else; no verdict uses these rows."""
    out = {}
    for tag, (v1, wl, vl, what) in WEB.items():
        w = side(have, [f"{tag}-c{c}-s{s}" for c, s in CLIPS])
        e = side(have, [f"{v1}-c{c}-s{s}" for c, s in CLIPS])
        common = [k for k in CLIPS if k in w and k in e]
        row = {"web": tag, "v1": v1, "web_label": wl, "v1_label": vl, "what": what, "n": len(common),
               "missing": [f"{t}-slo-ex{c}-t2v-10s_{s}.mp4" for t, d in ((tag, w), (v1, e)) for c, s in CLIPS if (c, s) not in d], "clips": []}
        for key, _, _ in MEAS:
            ok = [k for k in common if w[k].get(key) is not None and e[k].get(key) is not None]
            a, b = mean_of(w, key, ok), mean_of(e, key, ok)
            row[key] = {"web": a, "v1": b, "pct": None if a is None or not b else 100 * (a - b) / b, "n": len(ok),
                        "lower": sum(w[k][key] < e[k][key] for k in ok)}
        for k in common:
            row["clips"].append({"clip": f"c{k[0]}-s{k[1]}", **{key: [w[k].get(key), e[k].get(key)] for key, _, _ in MEAS}})
        out[tag] = row
    return out


def chili_jobs():
    """Chili's own job records of its four clips (read only): calls, steps, resolution, pipe_s; a missing record is named."""
    out = {"records": {}, "missing": []}
    for c, s in CLIPS:
        n = f"chili-slo-ex{c}-t2v-10s_{s}"
        p = CHILI_JOBS / f"{n}.job.json"
        if not p.exists():
            out["missing"].append(n)
            continue
        d = json.loads(p.read_text())
        m, cfg = d.get("metrics") or {}, d.get("config") or {}
        out["records"][n] = {"chili_nfe": m.get("chili_nfe"), "steps": m.get("steps"), "pipe_s": m.get("pipe_s"), "e2e_s": m.get("e2e_s"),
                             "resolution": cfg.get("resolution"), "duration": cfg.get("duration"), "seed": cfg.get("seed")}
    out["pipe_s_median"] = med([r["pipe_s"] for r in out["records"].values()])
    return out


def web_text(j):
    L = ["== Web export against /v1 export (scoring only; NOT part of the switch verdict) ==",
         "The chat agent's clips of our served models, the same cases and seeds, scored here with the same tools in the same run.",
         "Attention: mystic8e and mysticw are Sol clips (box f302q ran a tree without 9cf21b09f31, which ignored the dense request: sulphur, 07:45 PST 11-30); "
         "turbow is Turbo at its default 6 forwards, which runs Sol; turbo8e reads as dense (it matches our dense arm clip by clip).",
         "web = the web app's export (x264 veryfast crf 17 with a luma unsharp 1.0); /v1 = x264 ultrafast crf 20, no sharpen (the export of every arm above).",
         "This is the only place where two exports stand side by side; no arm row and no line-1 verdict uses it.",
         f"{'row':58} {'clips':>5} {'median':>7} {'worst10':>8} {'spike':>7} {'between':>8} {'detail':>7}"]
    for tag, r in j["web_export"].items():
        if not r["n"]:
            gone = [m for m in r["missing"] if not (TOOLS / "ref" / m).exists()]
            L.append(f"- {tag} against {r['v1']}: " + (f"SKIPPED, the clips do not line up (not on disk: {', '.join(gone)})" if gone else "not measured yet (the clips are on disk, names and seeds line up)"))
            continue
        for side_, lab in (("web", f"{tag} (web export; {r['web_label']})"), ("v1", f"{r['v1']} (/v1 export; {r['v1_label']})")):
            L.append(f"{lab[:58]:58} {r['n']:>5} " + " ".join(f"{fmt(r[k][side_], nd):>{w}}" for (k, _, nd), w in zip(MEAS, (7, 8, 7, 8, 7))))

        def d(k):
            x = r[k]
            return "-" if x["pct"] is None else f"{x['pct']:+.1f}% ({x['lower']} of {x['n']} clips lower)"
        L.append(f"  web against /v1: worst tenth {d('shimmer_p90')}, spike height {d('spike_height')}, median {d('shimmer')}, between spikes {d('between')}, detail {d('detail')}")
        L.append(f"  what differs: {r['what']}" + (f"; clips missing: {', '.join(r['missing'])}" if r["missing"] else ""))
    return L


def web_line(j):
    """The web rows as one line (for the note of webnote1048.sh)."""
    out = []
    for tag, r in j["web_export"].items():
        if not r["n"]:
            out.append(f"{tag} against {r['v1']}: not measured")
            continue

        def d(k, nd):
            x = r[k]
            return f"{fmt(x['web'], nd)} against {fmt(x['v1'], nd)}" + ("" if x["pct"] is None else f" ({x['pct']:+.1f}%, {x['lower']} of {x['n']} clips lower)")
        out.append(f"{tag} (web export; {r['web_label']}) against {r['v1']} (/v1 export; {r['v1_label']}), {r['n']} clips, same cases and seeds: "
                   + "; ".join(f"{title} {d(k, nd)}" for k, title, nd in MEAS) + f"; {r['what']}"
                   + (f"; clips missing: {', '.join(r['missing'])}" if r["missing"] else ""))
    return " || ".join(out)


def web():
    print("WEB: " + web_line(json.loads((DEST / "judge.json").read_text())), flush=True)


def paths_check(res):
    """What the job records say about the path every clip ran (the served defaults are read from them, not assumed)."""
    out = {"clips": len(res), "bad": []}
    sig, noise = set(), {}
    for n, r in res.items():
        attn = n.split("-")[3]
        if (r.get("dense_steps") or [])[-8:] != FLAGS[attn]:
            out["bad"].append(f"{n}: dense flags {r.get('dense_steps')}")
        if r.get("sampler_ran") != r.get("sampler"):
            out["bad"].append(f"{n}: sampler {r.get('sampler_ran')}")
        if any("low-res" in x for x in r.get("log", [])):
            out["bad"].append(f"{n}: a low-res line")
        sig.add(json.dumps(r.get("video_sigmas")))
        noise.setdefault((r["case"], r["seed"]), set()).add(json.dumps(r.get("noise_sha256"), sort_keys=True))
    out["video_sigmas"] = [json.loads(s) for s in sig]
    out["noise_same_for_all_arms_of_a_clip"] = all(len(v) == 1 for v in noise.values())
    out["noise"] = {f"c{c}-s{s}": sorted(v) for (c, s), v in noise.items()}
    setups = {}
    for file in FILES:
        for part in ("served", "exact", "exactsol"):
            rs = rows(DATA / "out" / f"{SHA}-{file}-{part}" / "setup.jsonl")
            if rs:
                s = rs[-1]
                setups[f"{file}-{part}"] = {k: s.get(k) for k in ("requested_sol", "sol_preset", "lowres_default_requests", "step_cache_env", "video_shift", "audio_shift", "load_s", "math", "sampler_table")}
                setups[f"{file}-{part}"]["math_switches"] = {k: v for k, v in s.get("switches", {}).items() if "FIDELITY" in k or "AGMM" in k}
    out["setups"] = setups
    return out


def rows_line(j, file):
    f = j["files"][file]
    c = f["chili"]
    first = "" if f["complete"] else "FIRST LOOK (not all clips yet) "
    s = f"{first}{f['label']} [{EXPORT}; Chili's clips keep Chili's own encode], mean worst tenth / spike height (clips): Chili {fmt(c['shimmer_p90'])}/{fmt(c['spike_height'])} ({c['n']})"
    for arm, a in f["arms"].items():
        if a["n"]:
            v = a.get("vs_base")
            w = f", {v['shimmer_p90']['verdict']}" if v and v["shimmer_p90"] and a["n"] == 4 else ""
            t = a.get("times") or {}
            s += f"; {a['label']} {fmt(a['shimmer_p90'])}/{fmt(a['spike_height'])} ({a['n']}{w}; {fmt(t.get('clip_s'), 1)} s)"
    if f["complete"]:
        s += f"; by the rule: {line1_text(file, f)}"
    return s


def line1_text(file, f):
    named = f["line1"]["named"]
    short = "Turbo" if file == "turbo" else "Mystic"
    b, c = f["arms"][BASE], f["chili"]
    if not f["complete"]:
        return f"{short} not judged yet (clips missing)"
    if named is None:
        gap = b["shimmer_p90"] - c["shimmer_p90"]
        why = "the base arm is already at or below Chili" if gap <= 0 else "no arm closes the gap by the rule"
        return (f"{short} none ({why}: base arm {fmt(b['shimmer_p90'])}, Chili {fmt(c['shimmer_p90'])} worst tenth; "
                f"spike height {fmt(b['spike_height'])} against {fmt(c['spike_height'])})")
    a = f["arms"][named]
    p, sp = a["vs_base"]["shimmer_p90"], a["vs_base"]["spike_height"]
    t = a.get("times") or {}

    def closed(x):
        return "no gap on it" if x is None or x.get("gap_closed_pct") is None else f"{x['gap_closed_pct']:.0f}% of the gap closed"
    return (f"{short} {switch_name(named)} (worst tenth {fmt(b['shimmer_p90'])} -> {fmt(a['shimmer_p90'])}, Chili {fmt(c['shimmer_p90'])}, {closed(p)}; "
            f"spike height {fmt(b['spike_height'])} -> {fmt(a['spike_height'])}, Chili {fmt(c['spike_height'])}, {closed(sp)}, {sp['verdict'] if sp else 'not measured'}; "
            f"{t.get('added_s', 0):+.1f} s a clip)")


def vs_text(v, key):
    x = v and v.get(key)
    if not x:
        return "-"
    g = "" if x.get("gap_closed_pct") is None else f", {x['gap_closed_pct']:.0f}% of gap"
    return f"{x['verdict']} ({x['pct']:+.1f}%, {x['lower']} of {x['n']} lower{g})"


def table_text(file, f):
    c = f["chili"]
    L = [f"== {f['label']} == {EXPORT}"]
    L.append("(every arm and the chat agent's 8-forward and full H3 rows carry this export; Chili's clips keep Chili's own encode: x264 faster, zerolatency, crf 17)")
    N = f["floor"]
    L.append("noise floor N (|seed 42 - seed 43|, mean over the two cases): base arm worst tenth " + fmt(N["sol"]["shimmer_p90"]) + ", spike height " + fmt(N["sol"]["spike_height"])
             + "; dense base arm worst tenth " + fmt(N["dense"]["shimmer_p90"]) + ", spike height " + fmt(N["dense"]["spike_height"]))
    head = f"{'arm':54} {'clips':>5} {'median':>7} {'worst10':>8} {'spike':>7} {'between':>8} {'detail':>7} {'clip s':>7} {'to 3.7':>7}"
    L.append(head)
    cj = f.get("chili_jobs") or {}
    pipe = cj.get("pipe_s_median")
    L.append(f"{'Chili (reference, its own export encode)':54} {c['n']:>5} {fmt(c['shimmer']):>7} {fmt(c['shimmer_p90']):>8} {fmt(c['spike_height']):>7} {fmt(c['between']):>8} {fmt(c['detail'], 2):>7} {(fmt(pipe, 1) if pipe else '20.4') + '*':>7} {'':>7}")
    for tag, r in f["refs"].items():
        L.append(f"{REFS[tag][:54]:54} {r['n']:>5} {fmt(r['shimmer']):>7} {fmt(r['shimmer_p90']):>8} {fmt(r['spike_height']):>7} {fmt(r['between']):>8} {fmt(r['detail'], 2):>7}")
    for arm, a in f["arms"].items():
        t = a.get("times") or {}
        mark = " [base]" if arm == BASE else " [dense base]" if arm == DENSE_BASE else ""
        L.append(f"{(a['label'] + mark)[:54]:54} {a['n']:>5} {fmt(a['shimmer']):>7} {fmt(a['shimmer_p90']):>8} {fmt(a['spike_height']):>7} {fmt(a['between']):>8} {fmt(a['detail'], 2):>7} "
                 f"{fmt(t.get('clip_s'), 1):>7} {('+' + fmt(t.get('gap_to_target_s'), 1)) if t else '-':>7}")
    if cj.get("records"):
        r0 = next(iter(cj["records"].values()))
        L.append(f"(* Chili's pipe_s, median of its own job records of these clips ({len(cj['records'])} of 4 on disk in chat-run/ref/chili-jobs"
                 + (f"; no record for {', '.join(cj['missing'])}" if cj["missing"] else "") + f"): chili_nfe {r0['chili_nfe']}, steps {r0['steps']}, "
                 f"resolution {r0['resolution']}, one pass; clip s = request to frames plus export, median over the arm's clips)")
    else:
        L.append("(* Chili's pipe_s for 10 s 1344x768, from SINGLE.txt; clip s = request to frames plus export, median over the arm's clips)")
    L.append("")
    L.append("Each arm against the base arm (Euler, served math, Sol) and against the dense base arm (Euler, served math, dense):")
    for arm, a in f["arms"].items():
        if not a["n"]:
            L.append(f"- {a['label']}: NOT RUN ({'spec cell ' + file + '-' + a['spec_cell'] if a['spec_cell'] else 'dense row'})")
            continue
        bits = []
        for name, title in (("vs_base", "against base"), ("vs_dense", "against dense base")):
            v = a.get(name)
            if v:
                soft = "; lower, but softer" if v["softer"] and any(v[k] and v[k]["diff"] < 0 for k in RULED) else ""
                bits.append(f"{title}: worst tenth {vs_text(v, 'shimmer_p90')}, spike height {vs_text(v, 'spike_height')}, detail {v['detail_pct']:+.1f}%{soft}" if v["detail_pct"] is not None else f"{title}: -")
        t = a.get("times") or {}
        extra = []
        if "at_chili" in a:
            extra.append("at Chili's level" if a["at_chili"] else f"above Chili by {fmt(a['shimmer_p90'] - c['shimmer_p90'])} worst tenth, {fmt((a['spike_height'] or 0) - (c['spike_height'] or 0))} spike height")
        if t.get("added_s") is not None and arm != BASE:
            extra.append(f"{t['added_s']:+.1f} s a clip against the base arm")
        if a.get("bg"):
            b = a["bg"]
            nv = f", {b['not_valid']} not a valid pair (camera under 0.5 px a frame or over 3x apart)" if b["not_valid"] else ""
            extra.append(f"background: ratio_own median {b['ratio_own_median']}, {b['outside']} of {b['n']} clips outside{nv}" + (" -> OUTSIDE, cannot be proposed for a default" if b["outside"] else ""))
        if a["not_measured"]:
            extra.append("spike height not measured: " + ", ".join(a["not_measured"]))
        if a["missing"]:
            extra.append("first look, clips missing: " + ", ".join(a["missing"]))
        cell = f" [spec cell {file}-{a['spec_cell']}]" if a["spec_cell"] else ""
        L.append(f"- {a['label']}{cell}: " + "; ".join(bits + extra))
    L.append("")
    L.append(f"Cross-check, the chat agent's {CHAT_8E[file]}-slo clips (through /v1: the same export as ours) beside our Euler served clips (worst tenth; spike height), clip by clip:")
    for r in f["cross_check"]:
        p, s = r["shimmer_p90"], r["spike_height"]

        def pc(x):
            return "-" if x is None else f"{x:+.0f}%"
        L.append(f"- {r['clip']}: its clip {fmt(p['theirs'])}; {fmt(s['theirs'])} | ours dense {fmt(p['dense'])} ({pc(p['dense_pct'])}); {fmt(s['dense'])} ({pc(s['dense_pct'])}) | "
                 f"ours Sol {fmt(p['sol'])} ({pc(p['sol_pct'])}); {fmt(s['sol'])} ({pc(s['sol_pct'])})" + (f"  OVER 15% on {', '.join(r['over_15'])}" if r["over_15"] else ""))
    if not f["cross_check"]:
        L.append("- not measured yet")
    return L


def page():
    res = records()
    have = {r["name"]: r for r in rows(DEST / "shimmer.jsonl")}
    tm = times(res)
    bg = {r["label"]: r for r in rows(DEST / "bg" / "rows.jsonl")}
    j = judge(have, tm, bg)
    j["paths"] = paths_check(res)
    (DEST / "judge.json").write_text(json.dumps(j, indent=1) + "\n")
    complete = all(f["complete"] for f in j["files"].values())
    line1 = ("switch that brings 8 forwards closest to Chili on the worst tenth: " + "; ".join(line1_text(k, f) for k, f in j["files"].items())
             + f" | {EXPORT} (all arms at this one export; Chili's clips keep Chili's own encode)")
    if not complete:
        line1 = "FIRST LOOK, not all clips measured yet. " + line1
    text = [line1, "", f"t1048 slow-camera switch table, made {now()} 2026-11-30 by the rule in RULES.txt (written before any clip; sha256 in NOTES).",
            "10 s text clips with sound, 1344x768, 8 forwards, shift 12/3, cases 4 and 1 on the slow-camera wording s4, seeds 42 and 43 (4 clips an arm),",
            "blx04, tt-metal origin/ltx-rt 044720054576, the pipeline's own export. Every number is a mean over the row's clips; per clip: shimmer.jsonl.",
            EXPORT + ": the tree's default export (no LTX_EXPORT switch set in the jobs, no filter), which is what serving's /v1 path writes.",
            "Serving's web app writes another export (veryfast crf 17 with a luma unsharp 1.0 on Turbo and Mystic): no arm here carries it; see the last section.", ""]
    concl = DEST / "conclusion.txt"
    if concl.exists():
        text += concl.read_text().rstrip().splitlines() + [""]
    p = j["paths"]
    text += ["Path every clip ran (from the job records):",
             f"- {p['clips']} clips; per-step dense flags, sampler line and no low-res line checked on each: " + ("all as planned" if not p["bad"] else "NOT AS PLANNED: " + "; ".join(p["bad"][:6])),
             f"- same starting noise for all arms of a clip: {'yes' if p['noise_same_for_all_arms_of_a_clip'] else 'NO'}; one sigma schedule for all clips: {'yes' if len(p['video_sigmas']) == 1 else 'NO'}"
             + (f" ({p['video_sigmas'][0]})" if len(p["video_sigmas"]) == 1 else ""),
             ]
    for k, s in p["setups"].items():
        text.append(f"- load {k}: Sol request {s['requested_sol']} (preset {s['sol_preset']}), low-res default cells {s['lowres_default_requests'] or 'none'} (none at 8 forwards), "
                    f"step cache switch {s['step_cache_env'] or 'unset (off)'}, shift {s['video_shift']}/{s['audio_shift']}, math switches {s['math_switches'] or 'none'}")
    e = j["export_check"]
    text.append(f"- export read from each file's own x264 settings line: ours, {e['ours']['clips']} clips measured: {' | '.join(e['ours']['settings']) or '-'}: "
                + ("none measured yet" if not e["ours"]["clips"] else "all ultrafast crf 20" if not e["ours"]["not_v1"] else "NOT ultrafast crf 20: " + ", ".join(e["ours"]["not_v1"][:6])))
    for tag in [*REFS, *WEB]:
        if e[tag]["clips"]:
            text.append(f"  {tag} ({e[tag]['clips']} clips): {' | '.join(e[tag]['settings'])}" + (" (= ultrafast crf 20)" if e[tag]["v1"] else " (another export than ours)"))
    text.append("")
    for file, f in j["files"].items():
        text += table_text(file, f) + [""]
    text += web_text(j) + [""]
    (DEST / "SWITCH.txt").write_text("\n".join(text) + "\n")

    esc = html.escape
    h = ["<!doctype html><meta charset='utf-8'><title>t1048 slow-camera switch table</title>",
         "<style>body{font:15px/1.45 sans-serif;margin:24px;max-width:1900px}video{max-width:100%}td,th{border:1px solid #bbb;padding:3px 7px;text-align:right}"
         "td:first-child{text-align:left}table{border-collapse:collapse;margin:10px 0}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}"
         ".ref{background:#eef}.base{background:#ffe}pre{white-space:pre-wrap;background:#f6f6f6;padding:10px}</style>",
         f"<h1>Slow-camera switch table: 8 forwards against Chili</h1><p><b>{esc(line1)}</b></p>",
         f"<p>Made {now()} 2026-11-30. 10 s text clips, 1344x768, 8 forwards, cases 4 and 1 on the slow-camera wording, seeds 42 and 43. "
         "Rule: <a href='RULES.txt'>RULES.txt</a> (written before any clip). Text table: <a href='SWITCH.txt'>SWITCH.txt</a>; per clip: <a href='shimmer.jsonl'>shimmer.jsonl</a>; "
         f"times: <a href='times.json'>times.json</a>. <b>{esc(EXPORT)}</b> for every arm and for the chat agent's 8-forward and full H3 clips; "
         "Chili's clips keep Chili's own encode (x264 faster, zerolatency, crf 17; stated, not corrected). The web app's export is compared in the last section only.</p>"]
    if concl.exists():
        h.append("<pre>" + esc(concl.read_text().rstrip()) + "</pre>")
    for file, f in j["files"].items():
        h.append(f"<h2>{esc(f['label'])}</h2><table><caption>{esc(EXPORT)}</caption><tr><th>arm ({esc(EXPORT)})</th><th>clips</th>" + "".join(f"<th>{t}</th>" for _, t, _ in MEAS)
                 + "<th>clip s</th><th>to 3.7 s</th><th>worst tenth against base</th><th>spike height against base</th><th>worst tenth against dense base</th><th>spike height against dense base</th><th>background</th></tr>")
        c = f["chili"]
        pipe = (f.get("chili_jobs") or {}).get("pipe_s_median")
        h.append(f"<tr class='ref'><td>Chili (reference, its own export encode)</td><td>{c['n']}</td>" + "".join(f"<td>{fmt(c[k], nd)}</td>" for k, _, nd in MEAS)
                 + f"<td>{fmt(pipe, 1) if pipe else '20.4'}</td>" + "<td></td>" * 6 + "</tr>")
        for tag, r in f["refs"].items():
            h.append(f"<tr class='ref'><td>{esc(REFS[tag])}</td><td>{r['n']}</td>" + "".join(f"<td>{fmt(r[k], nd)}</td>" for k, _, nd in MEAS) + "<td></td>" * 7 + "</tr>")
        for arm, a in f["arms"].items():
            t = a.get("times") or {}
            b = a.get("bg")
            cls = " class='base'" if arm in (BASE, DENSE_BASE) else ""
            nm = a["label"] + (" [base]" if arm == BASE else " [dense base]" if arm == DENSE_BASE else "") + (f" (spec cell {file}-{a['spec_cell']})" if a["spec_cell"] else "")
            h.append(f"<tr{cls}><td>{esc(nm)}</td><td>{a['n']}</td>" + "".join(f"<td>{fmt(a[k], nd)}</td>" for k, _, nd in MEAS)
                     + f"<td>{fmt(t.get('clip_s'), 1)}</td><td>{'+' + fmt(t.get('gap_to_target_s'), 1) if t else '-'}</td>"
                     + "".join(f"<td>{esc(vs_text(a.get(n), k))}</td>" for n in ("vs_base", "vs_dense") for k in RULED)
                     + f"<td>{'-' if not b else esc(str(b['ratio_own_median']) + ', ' + str(b['outside']) + ' of ' + str(b['n']) + ' outside' + (', ' + str(b['not_valid']) + ' not valid' if b['not_valid'] else ''))}</td></tr>")
        h.append("</table><pre>" + esc("\n".join(table_text(file, f))) + "</pre>")
        for case, seed in CLIPS:
            h.append(f"<h3>{esc(f['label'])}: case {case}, seed {seed}</h3><div class='grid'>")

            def cell(src, label, name):
                r = have.get(name)
                nums = f"worst tenth {fmt(r['shimmer_p90'])}, spike height {fmt(r['spike_height'])}, median {fmt(r['shimmer'])}" if r else "not measured"
                return f"<div><video controls loop muted preload='none' width='100%' src='{src}'></video><br><b>{esc(label)}</b><br>{nums}</div>"
            ch = f"chili-slo-ex{case}-t2v-10s_{seed}.mp4"
            if (DEST / "refs" / ch).exists():
                h.append(cell(f"refs/{ch}", "Chili (reference)", f"chili-c{case}-s{seed}"))
            for arm in ARMS:
                n = clip_name(file, arm, case, seed)
                if (DEST / "clips" / f"{n}.mp4").exists():
                    h.append(cell(f"clips/{n}.mp4", arm_label(arm), n))
            for tag in (CHAT_8E[file], "h3"):
                nm = f"{tag}-slo-ex{case}-t2v-10s_{seed}.mp4"
                if (DEST / "refs" / nm).exists():
                    h.append(cell(f"refs/{nm}", REFS[tag], f"{tag}-c{case}-s{seed}"))
            h.append("</div>")
    h.append("<h2>Web export against /v1 export (scoring only; not part of the switch verdict)</h2><pre>" + esc("\n".join(web_text(j)[1:])) + "</pre>")
    for tag, r in j["web_export"].items():
        for case, seed in CLIPS:
            a, b = f"{tag}-slo-ex{case}-t2v-10s_{seed}.mp4", f"{r['v1']}-slo-ex{case}-t2v-10s_{seed}.mp4"
            if (DEST / "refs" / a).exists() and (DEST / "refs" / b).exists():
                h.append(f"<h3>{esc(tag)} against {esc(r['v1'])}: case {case}, seed {seed}</h3><div class='grid'>")
                for nm, lab, key in ((a, f"web export ({r['web_label']})", f"{tag}-c{case}-s{seed}"), (b, f"/v1 export ({r['v1_label']})", f"{r['v1']}-c{case}-s{seed}")):
                    x = have.get(key)
                    nums = f"worst tenth {fmt(x['shimmer_p90'])}, spike height {fmt(x['spike_height'])}, median {fmt(x['shimmer'])}" if x else "not measured"
                    h.append(f"<div><video controls loop muted preload='none' width='100%' src='refs/{nm}'></video><br><b>{esc(lab)}</b><br>{nums}</div>")
                h.append("</div>")
    (DEST / "index.html").write_text("\n".join(h) + "\n")
    print(line1, flush=True)
    return j


if __name__ == "__main__":
    {"numbers": numbers, "bgpairs": bgpairs, "page": page, "web": web}[sys.argv[1]]()
