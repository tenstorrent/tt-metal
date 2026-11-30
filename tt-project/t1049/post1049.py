#!/usr/bin/env python3
"""t1049: the mechanical part of the Mystic strength table (from t1048's post1048.py). CPU only; run it as
`tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I post1049.py <stage>`.
  numbers [row]  copy our clips into the result folder (clips/), the chat agent's reference clips of the same cases
                 and seeds into refs/ and the sister task #1048's own clips into t1048/ (all read in place, nothing
                 written beside them); measure every clip with the chat agent's shimmer.py and shimser.py (imported
                 from its folder, nothing written there): shimmer.jsonl (one line a clip), shimser.jsonl (the
                 series); times.json; then `page`. Prints a `ROWS: ...` line (the chain's note) for [row].
  stills         the sheets the AI look reads (RULES.txt 6b), under this task's own data folder.
  page           judge.json, TABLE.txt and index.html from shimmer.jsonl, times.json and, when they exist,
                 MYSTIC.txt and look.json (the worker's reading and the AI look, written after the table).
The rule is RULES.txt (written before any clip); this file only applies it. A stage skips what is on disk.
"""
import fcntl, html, importlib.util, json, os, re, shutil, statistics, subprocess, sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"  # four clips at a time below, one thread each
import numpy as np

sys.dont_write_bytecode = True  # the tools are imported from the chat agent's folder: nothing is written there
HERE = Path(__file__).resolve().parent
if (HERE / "shim" / "ffmpeg").exists():  # every ffmpeg started below (the tools' too) decodes with one thread
    os.environ["PATH"] = f"{HERE / 'shim'}:{os.environ['PATH']}"
SHA = "044720054576"
DATA = Path(os.environ.get("T1049_DATA", "/home/smarton/fasth3/data/t1049"))
DATA48 = Path("/home/smarton/fasth3/data/t1048")
DEST = Path(os.environ.get("T1049_DEST", "/home/smarton/fasth3/private/dense-parity-v1t/mystic-build"))
TOOLS = Path("/home/smarton/chat-run")
BORDER = (0, 4, 8, 12, 16)
TARGET_S = 3.7
CLIPS = [("4", 42), ("1", 42), ("4", 43), ("1", 43)]
CASES = ("4", "1")
# message id 1875: serving has two exports; rows are compared at one export only, and every table says which
EXPORT = "export: /v1 path, x264 ultrafast crf 20, no sharpen"
SIZE = "1344x768, 10 s text, 243 frames, 8 forwards, Euler, served math"
MINE = {"s025": (0.25, "Mystic 0.25 (the served file), dense"), "s020": (0.20, "Mystic 0.20 (test fuse), dense"),
        "s015": (0.15, "Mystic 0.15 (test fuse), dense")}
REFS = {"chili": "Chili (chat agent's clips; Chili's own export, by the files' x264 line crf 17, High profile, deblocking on: "
                 "not the /v1 encode, a reference line only)", "turbo8e": "our Turbo, 8 forwards, Euler (chat agent's /v1 clips, box f302q) = T",
        "mystic8e": "our Mystic 0.25, 8 forwards, Euler (chat agent's /v1 clips, box f302q)"}
# the sister task #1048's own renders on blx04 with this tree and export: (its out folder, its clip prefix, label)
X48 = {"t1048-turbo-sol": ("turbo-served", "turbo-euler-served-sol", "Turbo, Sol attention (as served, by the code), task #1048 on blx04"),
       "t1048-turbo-dense": ("turbo-served", "turbo-euler-served-dense", "Turbo, dense attention, task #1048 on blx04"),
       "t1048-mystic-dense": ("mystic-served", "mystic-euler-served-dense", "Mystic 0.25, dense attention, task #1048 on blx04")}
ORDER = ["chili", "turbo8e", "mystic8e", "t1048-turbo-sol", "t1048-turbo-dense", "t1048-mystic-dense", "s025", "s020", "s015"]
BASE, RULE_T = "s025", "turbo8e"
READINGS = [("turbo8e", "the rule: T = the chat agent's Turbo 8 Euler clips"),
            ("t1048-turbo-sol", "second reading: T = task #1048's Turbo with Sol attention (Turbo as served, by the code)"),
            ("t1048-turbo-dense", "second reading: T = task #1048's Turbo with dense attention (the attention of our rows)")]
MEAS = [("shimmer", "median", 4), ("shimmer_p90", "worst tenth", 4), ("spike_height", "spike height", 4), ("between", "between spikes", 4), ("detail", "detail", 2)]
RULED = ("shimmer_p90", "spike_height")
WORD = dict((k, w) for k, w, _ in MEAS)
STILL_FRAMES, RUN_FRAMES = (0, 60, 121, 181, 242), tuple(range(100, 108))


def label(row):
    return MINE[row][1] if row in MINE else REFS.get(row) or X48[row][2]


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def records():
    """name -> the job record of every kept clip of ours whose mp4 is on disk (the last record wins)."""
    out = {}
    for row in MINE:
        d = DATA / "out" / f"{SHA}-{row}"
        for r in rows(d / "results.jsonl"):
            if "error" not in r and not r.get("warm_up") and (d / f"{r['name']}.mp4").exists():
                out[r["name"]] = {**r, "row": row, "path": str(d / f"{r['name']}.mp4")}
    return out


def records48():
    out = {}
    for row, (part, prefix, _) in X48.items():
        d = DATA48 / "out" / f"{SHA}-{part}"
        for r in rows(d / "results.jsonl"):
            if "error" not in r and not r.get("warm_up") and r["name"].startswith(prefix + "-c") and (d / f"{r['name']}.mp4").exists():
                out[r["name"]] = {**r, "row": row, "path": str(d / f"{r['name']}.mp4")}
    return out


def clip_list(res, res48):
    """(name, path, row, case, seed, group, folder in the result folder); the reference clips first: the yardstick."""
    out = [(f"{tag}-c{c}-s{s}", TOOLS / "ref" / f"{tag}-slo-ex{c}-t2v-10s_{s}.mp4", tag, c, s, "reference", "refs") for tag in REFS for c, s in CLIPS]
    out += [(n, Path(r["path"]), r["row"], str(r["case"]), int(r["seed"]), "t1048", "t1048") for n, r in sorted(res48.items())]
    out += [(n, Path(r["path"]), r["row"], str(r["case"]), int(r["seed"]), "t1049", "clips") for n, r in sorted(res.items())]
    return out


def tool(name):
    argv, sys.argv = sys.argv, [str(TOOLS / name)]  # its command-line loop sees no clip
    spec = importlib.util.spec_from_file_location(f"t1049_{name[:-3]}", TOOLS / name)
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
    """Parts of one request's render seconds; they add up to render_s (reconcile). A steady forward = the median of
    the clip's steps with the first left out: the first carries the stage's set-up."""
    steps, sec = r["step_s"], r["sections_s"]
    d = statistics.median(steps[1:]) if len(steps) > 1 else steps[0]
    forwards = d * len(steps)
    t = dict(render_s=r["render_s"], export_s=r.get("export_s"), forwards=len(steps), forward_s=round(d, 3), forwards_s=round(forwards, 3),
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
    """times.json: every clip's parts, and per row the medians over its clips (render = request to frames)."""
    out = {"target_s": TARGET_S, "export": EXPORT,
           "how": "render_s = encoder + denoising (set-up + forwards + jitter + other) + audio + vae + other sections + residue; "
                  "whole clip = render_s + export_s; medians over the row's clips; the strengths run the same forwards, so speed is "
                  "reported only, not judged (RULES.txt 7)", "rows": {}, "clips": {n: {"row": r["row"], **timing(r)} for n, r in res.items()}}
    for row in MINE:
        ts = [t for t in out["clips"].values() if t["row"] == row]
        if not ts:
            continue
        a = {k: med([t[k] for t in ts]) for k in ("render_s", "export_s", "forward_s", "forwards_s", "setup_s", "step_jitter_s", "denoise_other_s",
                                                  "encoder_s", "audio_s", "vae_s", "other_sections_s", "residue_s", "reconcile_gap_s")}
        a["clips"] = len(ts)
        a["clip_s"] = med([t["render_s"] + (t["export_s"] or 0.0) for t in ts])
        a["gap_to_target_s"] = round(a["clip_s"] - TARGET_S, 3)
        out["rows"][row] = a
    return out


def now():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%H:%M PST")


def fmt(x, nd=4):
    return "-" if x is None else f"{x:.{nd}f}"


def numbers():
    for d in ("clips", "refs", "t1048"):
        (DEST / d).mkdir(parents=True, exist_ok=True)
    lock = open(DEST / ".numbers.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)  # one scorer at a time appends to shimmer.jsonl
    res, res48 = records(), records48()
    clips = clip_list(res, res48)
    for name, path, row, c, s, group, folder in clips:
        dst = DEST / folder / (path.name if group == "reference" else f"{name}.mp4")
        if path.exists() and not dst.exists():
            shutil.copy2(path, dst.with_suffix(".part"))
            dst.with_suffix(".part").rename(dst)
    (DEST / "times.json").write_text(json.dumps(times(res), indent=1) + "\n")
    have = {r["name"]: r for r in rows(DEST / "shimmer.jsonl")}
    todo = [c for c in clips if c[0] not in have and c[1].exists()]
    missing = [str(c[1]) for c in clips if c[5] == "reference" and not c[1].exists()]
    if missing:
        print("missing reference clips:", missing, flush=True)
    if todo:
        m1, m2 = tool("shimmer.py"), tool("shimser.py")
        from concurrent.futures import ThreadPoolExecutor

        def one(c):
            name, path, row, case, seed, group, folder = c
            a, b = m1.measure(str(path)), m2.measure(str(path))
            rec = {"name": name, "row": row, "case": case, "seed": seed, "clip": str(path), "group": group,
                   **{k: a[k] for k in ("frames", "shimmer", "shimmer_p90", "noise_rms", "detail")},
                   **spike(b["sh"]), "encode": encode(path), "measured": now()}
            return rec, {"name": name, "sh": b["sh"], "ns": b.get("ns")}

        with ThreadPoolExecutor(4) as pool:
            for rec, series in pool.map(one, todo):
                with (DEST / "shimser.jsonl").open("a") as f:
                    f.write(json.dumps(series) + "\n")
                with (DEST / "shimmer.jsonl").open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print("measured", rec["name"], rec["shimmer"], rec["shimmer_p90"], rec["spike_height"], rec["detail"], now(), flush=True)
    j = page()
    only = [r for r in sys.argv[2:3] if r in MINE] or [r for r in MINE if j["rows"][r]["clips"]]
    print("ROWS: " + " || ".join(rows_line(j, r) for r in only if j["rows"][r]["clips"]), flush=True)


# ---- the rule (RULES.txt) ----

def side(have, row):
    """Per-clip records of one row keyed (case, seed); a clip not measured is absent."""
    return {(r["case"], r["seed"]): r for r in have.values() if r["row"] == row and (r["case"], r["seed"]) in CLIPS}


def mean_of(recs, key):
    xs = [recs[k][key] for k in CLIPS if k in recs and recs[k].get(key) is not None]
    return float(np.mean(xs)) if len(xs) == len(CLIPS) else None  # a row's value is the mean over its 4 clips


def spread(recs, key):
    """Seed spread: the mean over the two cases of |seed 42 - seed 43|; None until the row's 4 clips are measured."""
    try:
        return float(np.mean([abs(recs[(c, 42)][key] - recs[(c, 43)][key]) for c in CASES]))
    except (KeyError, TypeError):
        return None


def outcome(M, T, S, N):
    """RULES.txt 3 for one measure: M = s025, T = Turbo, S = the strength, N = the largest seed spread of the three."""
    if None in (M, T, S, N):
        return None
    o = {"extra_over_turbo": M - T > N, "M_minus_T": round(M - T, 5), "M_minus_S": round(M - S, 5), "S_minus_T": round(S - T, 5), "N": round(N, 5)}
    if M - S > N:
        o["says"] = "removes the extra" if S <= T else "reduces, not to Turbo" + (" (within the seed spread of Turbo)" if S - T <= N else "")
    elif S - M > N:
        o["says"] = "worse"
    else:
        o["says"] = "no change"
    if not o["extra_over_turbo"]:
        o["note"] = "no extra over Turbo on this measure in this run"
    return o


def equality(res):
    """RULES.txt 1: the starting noise, the sigma list, 8 forwards, the dense flags and the sampler, per clip, across rows."""
    out = {"rows": {}, "checked": ["noise_sha256", "video_sigmas", "audio_sigmas", "forwards", "dense_steps", "sampler_ran"]}
    base = {(str(r["case"]), int(r["seed"])): r for r in res.values() if r["row"] == BASE}
    for row in MINE:
        mine = {(str(r["case"]), int(r["seed"])): r for r in res.values() if r["row"] == row}
        bad = []
        for k in CLIPS:
            a, b = mine.get(k), base.get(k)
            if a is None:
                bad.append(f"c{k[0]}-s{k[1]}: no clip")
                continue
            if a.get("forwards") != 8 or a.get("sampler_ran") != "euler" or (a.get("dense_steps") or [])[-8:] != [True] * 8:
                bad.append(f"c{k[0]}-s{k[1]}: forwards {a.get('forwards')}, sampler {a.get('sampler_ran')}, dense flags {a.get('dense_steps')}")
            if b is None:
                bad.append(f"c{k[0]}-s{k[1]}: no {BASE} clip to compare with")
                continue
            for f in ("noise_sha256", "video_sigmas", "audio_sigmas"):
                if a.get(f) is None or a.get(f) != b.get(f):
                    bad.append(f"c{k[0]}-s{k[1]}: {f} differs from {BASE}'s")
        out["rows"][row] = {"clips": len(mine), "equal": not bad and len(mine) == len(CLIPS), "bad": bad,
                            "weights": sorted({r.get("weights") for r in mine.values()} - {None}), "jobs": sorted({str(r.get("job")) for r in mine.values()})}
    return out


def judge():
    have = {r["name"]: r for r in rows(DEST / "shimmer.jsonl")}
    res = records()
    tm = json.loads((DEST / "times.json").read_text()) if (DEST / "times.json").exists() else {"rows": {}}
    eq = equality(res)
    j = {"export": EXPORT, "size": SIZE, "made": now(), "rule": str(DEST / "RULES.txt"), "rows": {}, "equality": eq, "strengths": {}, "times": tm.get("rows", {})}
    sides = {row: side(have, row) for row in ORDER}
    for row in ORDER:
        recs = sides[row]
        j["rows"][row] = {"label": label(row), "clips": len(recs), **{k: mean_of(recs, k) for k, _, _ in MEAS},
                          "spread": {k: spread(recs, k) for k in RULED},
                          "per_clip": {f"c{c}-s{s}": {k: recs[(c, s)].get(k) for k, _, _ in MEAS} for c, s in CLIPS if (c, s) in recs},
                          "encodes": sorted({json.dumps(r.get("encode", {}).get("x264"), sort_keys=True) for r in recs.values()}),
                          "sizes": sorted({f"{r.get('encode', {}).get('width')}x{r.get('encode', {}).get('height')}" for r in recs.values()}),
                          "frames": sorted({r.get("frames") for r in recs.values()})}
    R = j["rows"]
    # RULES.txt 4, first: does our render of the served file reproduce the chat agent's Mystic clips?
    a, b = R["s025"]["shimmer_p90"], R["mystic8e"]["shimmer_p90"]
    j["cross_check"] = None if None in (a, b) else {"s025": round(a, 5), "mystic8e": round(b, 5), "ratio": round(a / b, 3),
                                                    "says": "reproduces it" if abs(a - b) <= 0.15 * b else "does not reproduce it (beyond 15% on worst tenth)"}
    for S in ("s020", "s015"):
        st = {"strength": MINE[S][0], "judged": bool(eq["rows"][S]["equal"] and eq["rows"][BASE]["equal"] and R[S]["clips"] == 4 and R[BASE]["clips"] == 4),
              "readings": {}}
        for T, what in READINGS:
            rd = {"what": what, "measures": {}}
            for k in RULED:
                sp = [R[x]["spread"][k] for x in (T, BASE, S)]
                N = None if None in sp else max(sp)
                rd["measures"][k] = outcome(R[BASE][k], R[T][k], R[S][k], N)
                C = R["chili"][k]
                if rd["measures"][k] is not None and C is not None:
                    rd["measures"][k]["at_chilis_level"] = bool(R[S][k] <= C + N)
            ms = [rd["measures"][k] for k in RULED]
            rd["complete"] = None not in ms
            rd["removes"] = bool(rd["complete"] and all(m["says"] == "removes the extra" for m in ms))
            rd["no_extra_on_both"] = bool(rd["complete"] and not any(m["extra_over_turbo"] for m in ms))
            st["readings"][T] = rd
        d0, d1 = R[BASE]["detail"], R[S]["detail"]
        st["detail"] = None if None in (d0, d1) else {"s025": round(d0, 3), S: round(d1, 3), "change_pct": round(100 * (d1 - d0) / d0, 2),
                                                      "says": "softer" if d1 < 0.95 * d0 else "not softer"}
        j["strengths"][S] = st
    # MYSTIC.txt line 2 by the rule alone (the worker's parenthesis and the lost look are added by hand)
    yes = [S for S in ("s020", "s015") if j["strengths"][S]["judged"] and j["strengths"][S]["readings"][RULE_T]["removes"]]
    done = [S for S in ("s020", "s015") if j["strengths"][S]["judged"] and j["strengths"][S]["readings"][RULE_T]["complete"]]
    if yes:
        j["line2_by_rule"] = f"yes at {MINE[yes[0]][0]:.2f}"
    elif len(done) == 2:
        j["line2_by_rule"] = "no (no extra over Turbo in this run)" if all(j["strengths"][S]["readings"][RULE_T]["no_extra_on_both"] for S in done) else "no"
    else:
        j["line2_by_rule"] = f"not judged yet ({len(done)} of 2 strengths complete)"
    return j


def rows_line(j, row):
    R = j["rows"]
    r = R[row]
    out = f"{row} ({label(row)}; {r['clips']} of 4 clips): " + ", ".join(f"{w} {fmt(r[k], nd)}" for k, w, nd in MEAS)
    t = j["times"].get(row)
    if t:
        out += f"; render {t['render_s']} s a clip (a forward {t['forward_s']} s)"
    for ref in ("turbo8e", "chili", "mystic8e"):
        out += f" | {ref}: " + ", ".join(f"{WORD[k]} {fmt(R[ref][k])}" for k in RULED)
    st = j["strengths"].get(row)
    if st:
        rd = st["readings"][RULE_T]["measures"]
        out += " | by the rule against s025 and Turbo: " + ", ".join(f"{WORD[k]} {rd[k]['says'] if rd[k] else 'not judged yet'}" for k in RULED)
        out += "" if st["judged"] else " (equality check not passed or rows incomplete: not judged)"
        if st["detail"]:
            out += f"; detail {st['detail']['change_pct']:+.1f}% ({st['detail']['says']})"
    elif row == BASE and j["cross_check"]:
        out += f" | against the chat agent's Mystic clips on worst tenth: x{j['cross_check']['ratio']}, {j['cross_check']['says']}"
    return out


def table(j):
    R = j["rows"]
    head = f"{'row':<19}{'clips':>6}" + "".join(f"{w:>16}" for _, w, _ in MEAS) + f"{'spread w.t.':>13}{'spread sp.':>12}{'render s':>10}"
    lines = ["Mystic LoRA strength against Turbo and Chili, slow-camera cases 4 and 1 (wording s4), seeds 42 and 43",
             f"{SIZE}; a row = the mean over its 4 clips", EXPORT, "", head]
    for row in ORDER:
        r = R[row]
        if not r["clips"]:
            continue
        t = j["times"].get(row, {})
        lines.append(f"{row:<19}{r['clips']:>6}" + "".join(f"{fmt(r[k], nd):>16}" for k, _, nd in MEAS)
                     + f"{fmt(r['spread']['shimmer_p90']):>13}{fmt(r['spread']['spike_height']):>12}{fmt(t.get('render_s'), 2):>10}")
    lines += ["", "rows: " + "; ".join(f"{row} = {label(row)}" for row in ORDER if R[row]["clips"]), ""]
    eq = j["equality"]["rows"]
    lines.append("equality check (starting noise, sigma list, 8 forwards, dense flags, sampler): "
                 + "; ".join(f"{row} {'equal' if e['equal'] else 'NOT equal: ' + ', '.join(e['bad'][:3])}" for row, e in eq.items()))
    if j["cross_check"]:
        c = j["cross_check"]
        lines.append(f"cross-check: s025 worst tenth {c['s025']:.4f} against the chat agent's mystic8e {c['mystic8e']:.4f} (x{c['ratio']}): {c['says']}")
    for S, st in j["strengths"].items():
        lines += ["", f"strength {st['strength']:.2f} ({S}){'' if st['judged'] else ': not judged (equality check not passed or rows incomplete)'}"]
        for T, rd in st["readings"].items():
            if not rd["complete"]:
                lines.append(f"  {rd['what']}: not read yet (a row of the three, s025, {S} or this Turbo, has not all 4 clips measured)")
                continue
            lines.append(f"  {rd['what']}")
            for k in RULED:
                m = rd["measures"][k]
                lines.append(f"    {WORD[k]:<13} M-T {m['M_minus_T']:+.4f}  M-S {m['M_minus_S']:+.4f}  S-T {m['S_minus_T']:+.4f}  N {m['N']:.4f}: {m['says']}"
                             + (f"; {m['note']}" if m.get("note") else "") + ("; at Chili's level" if m.get("at_chilis_level") else "; above Chili's level"))
            lines.append(f"    removes the extra over Turbo (both measures): {'yes' if rd['removes'] else 'no'}")
        if st["detail"]:
            d = st["detail"]
            lines.append(f"  detail {d[S]:.2f} against {d['s025']:.2f} at 0.25 ({d['change_pct']:+.1f}%): {d['says']}")
    lines += ["", f"MYSTIC.txt line 2 by the rule alone: {j['line2_by_rule']}", f"rule: {j['rule']}", f"made {j['made']}"]
    return "\n".join(lines) + "\n"


# ---- the page ----

def video(src, cap):
    return (f'<figure><video src="{html.escape(src)}" controls loop muted playsinline preload="metadata" width="640"></video>'
            f"<figcaption>{html.escape(cap)}</figcaption></figure>")


def page():
    j = judge()
    (DEST / "judge.json").write_text(json.dumps(j, indent=1) + "\n")
    txt = table(j)
    (DEST / "TABLE.txt").write_text(txt)
    have = {r["name"]: r for r in rows(DEST / "shimmer.jsonl")}
    mystic = (DEST / "MYSTIC.txt").read_text() if (DEST / "MYSTIC.txt").exists() else "(not written yet: the rows are first looks)"
    look = json.loads((DEST / "look.json").read_text()) if (DEST / "look.json").exists() else {}
    h = ["<!doctype html><meta charset='utf-8'><title>Mystic LoRA strength: 0.25 against 0.20 and 0.15</title>",
         "<style>body{font:14px sans-serif;margin:20px;max-width:1340px}pre{background:#f4f4f4;padding:10px;overflow:auto}"
         "figure{display:inline-block;margin:4px}figcaption{font-size:12px;max-width:640px}.pair{border-top:1px solid #ccc;padding:10px 0}"
         ".ai{background:#fff8e0;padding:6px}</style>",
         "<h1>Mystic LoRA strength: 0.25 (served) against 0.20 and 0.15</h1>",
         f"<p><b>{html.escape(EXPORT)}</b>; {html.escape(SIZE)}. FastH3 task #1049. Left is always the served 0.25 file, right the lower "
         "strength; same prompt, seed and starting noise. The strengths 0.20 and 0.15 are test files: nothing served has changed.</p>",
         f"<h2>Answer</h2><pre>{html.escape(mystic)}</pre>",
         f"<h2>Table ({html.escape(EXPORT)})</h2><pre>{html.escape(txt)}</pre>",
         "<p>Files: <a href='BUILD.md'>BUILD.md</a> (how the served file is built, Chili's records beside ours), <a href='RULES.txt'>RULES.txt</a> "
         "(written before any clip), <a href='shimmer.jsonl'>shimmer.jsonl</a>, <a href='times.json'>times.json</a>, <a href='judge.json'>judge.json</a>.</p>"]
    if (DEST / "CROSS.txt").exists():
        h.append("<h2>Cross-check: the chat agent's clips beside blx04's renders (<a href='CROSS.txt'>CROSS.txt</a>; reading in BUILD.md section 5)</h2>"
                 f"<pre>{html.escape((DEST / 'CROSS.txt').read_text())}</pre>")
    if look.get("summary"):
        h.append(f"<h2>What a lower strength costs (an AI look: a model's reading of stills, not a person's eye)</h2><p class='ai'>{html.escape(look['summary'])}</p>")
    for S in ("s020", "s015"):
        h.append(f"<h2>0.25 (left) against {MINE[S][0]:.2f} (right); {html.escape(EXPORT)}</h2>")
        for c, s in CLIPS:
            a, b = f"{BASE}-c{c}-s{s}", f"{S}-c{c}-s{s}"
            if not ((DEST / "clips" / f"{a}.mp4").exists() and (DEST / "clips" / f"{b}.mp4").exists()):
                h.append(f"<div class='pair'>case {c}, seed {s}: not rendered yet</div>")
                continue

            def cap(n, who):
                r = have.get(n, {})
                return f"{who}: worst tenth {fmt(r.get('shimmer_p90'))}, spike height {fmt(r.get('spike_height'))}, median {fmt(r.get('shimmer'))}, detail {fmt(r.get('detail'), 2)}"

            h.append(f"<div class='pair'><b>case {c}, seed {s}</b> <button onclick=\"for(const v of this.parentNode.querySelectorAll('video'))"
                     "{v.currentTime=0;v.play()}\">play both from the start</button><br>"
                     + video(f"clips/{a}.mp4", cap(a, "0.25")) + video(f"clips/{b}.mp4", cap(b, f"{MINE[S][0]:.2f}")))
            refs = [(f"refs/{tag}-slo-ex{c}-t2v-10s_{s}.mp4", f"{tag}-c{c}-s{s}", name) for tag, name in (("turbo8e", "Turbo (anchor)"), ("chili", "Chili"))]
            h.append("<br>" + " | ".join(f"<a href='{html.escape(p)}'>{html.escape(cap(n, who))}</a>" for p, n, who in refs if (DEST / p).exists()))
            lk = (look.get("pairs") or {}).get(f"{S}-c{c}-s{s}")
            if lk:
                h.append(f"<p class='ai'>AI look: {html.escape(lk)}</p>")
            h.append("</div>")
    (DEST / "index.html.part").write_text("\n".join(h) + "\n")
    (DEST / "index.html.part").rename(DEST / "index.html")
    print(txt, flush=True)
    return j


# ---- the sheets for the AI look (RULES.txt 6b) ----

def frames_of(path, want):
    import av
    out = {}
    with av.open(str(path)) as c:
        st = c.streams.video[0]
        st.thread_count = 1
        for i, f in enumerate(c.decode(st)):
            if i in want:
                out[i] = f.to_image()
            if i >= max(want):
                break
    return out


def stills():
    from PIL import Image, ImageDraw
    out = DATA / "tmp" / "stills"
    out.mkdir(parents=True, exist_ok=True)
    want = set(STILL_FRAMES) | set(RUN_FRAMES)
    cache = {}

    def get(path):
        if path not in cache:
            cache[path] = frames_of(path, want) if path.exists() else {}
        return cache[path]

    def sheet(rowsets, idx, cell, name):
        W, H = cell
        img = Image.new("RGB", (W * len(idx), (H + 18) * len(rowsets)), "white")
        d = ImageDraw.Draw(img)
        for y, (who, fr) in enumerate(rowsets):
            for x, i in enumerate(idx):
                if i in fr:
                    img.paste(fr[i].resize((W, H), Image.LANCZOS), (x * W, y * (H + 18) + 18))
                d.text((x * W + 4, y * (H + 18) + 3), f"{who}  frame {i}", fill="black")
        img.save(out / name, quality=92)
        print("wrote", out / name, flush=True)

    for S in ("s020", "s015"):
        for c, s in CLIPS:
            a, b = DEST / "clips" / f"{BASE}-c{c}-s{s}.mp4", DEST / "clips" / f"{S}-c{c}-s{s}.mp4"
            t = TOOLS / "ref" / f"turbo8e-slo-ex{c}-t2v-10s_{s}.mp4"
            if not (a.exists() and b.exists()):
                print("no pair yet:", S, c, s, flush=True)
                continue
            trio = [("0.25", get(a)), (f"{MINE[S][0]:.2f}", get(b)), ("Turbo anchor", get(t))]
            tag = f"{S}-c{c}-s{s}"
            if not (out / f"{tag}-stills.jpg").exists():
                sheet(trio, STILL_FRAMES, (448, 256), f"{tag}-stills.jpg")
            if not (out / f"{tag}-mid.jpg").exists():
                sheet(trio, (121,), (1344, 768), f"{tag}-mid.jpg")
            if not (out / f"{tag}-run.jpg").exists():
                sheet(trio[:2], RUN_FRAMES, (336, 192), f"{tag}-run.jpg")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "numbers":
        numbers()
    elif stage == "page":
        page()
    elif stage == "stills":
        stills()
    else:
        sys.exit(__doc__)
