#!/usr/bin/env python3
"""t1048, Turbo 6 forwards: Sol against dense on the slow-camera set (order B of 08:00 PST 11-30, message id 1905).

Stages (each resumes; run as `fasth3-cpu python -I t6_1048.py <stage>`):
  score  the 8 clips' shimmer rows on the /v1 export, the rule's lines, device seconds -> t6.json, TURBO6.txt;
         prints the `ROWS: ` line of the chain's note
  pairs  one side-by-side per case and seed from the kept raw frames (dense left, Sol right), bg-pairs.txt,
         vbench.list, index.html
  web    the same frames encoded the web app's way, scored and judged as rows of their own
  page   table and index again (background rows and VBench lines are read when they exist)
What counts is TURBO6-RULE.txt (committed before the job was submitted); this script only applies it.
The helpers and the measuring tools are post1048.py's, so the numbers come from the same code as the 8-forward table."""
import hashlib, html, importlib.util, json, os, re, shutil, statistics, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("post1048", HERE / "post1048.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)

O = Path(os.environ.get("T1048_T6_OUT", P.DATA / "out" / f"{P.SHA}-turbo6-served"))
DEST = Path(os.environ.get("T1048_T6_DEST", P.DEST / "turbo6-sol"))
FRAMES = Path(os.environ.get("T1048_T6_FRAMES", O / "frames"))
PREFIX = os.environ.get("T1048_T6_PREFIX", "turbo6-euler-served")  # a dry run on other clips sets these
FORWARDS = int(os.environ.get("T1048_T6_FORWARDS", "6"))
FFMPEG = "/usr/bin/ffmpeg"  # not the one-thread shim: the encodes below name their own thread count
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
W, H, FPS, NFRAMES = 1344, 768, 24, 243
RAW = ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", str(FPS)]
TAGS = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv"  # serving's h3.X264_ARGS
WEB_VF = "unsharp=5:5:1.0:5:5:0"  # serving's h3.SHARPEN_VF (luma only)
WEB_THREADS = 4  # our CPU rule on blx04; serving's own web clips say threads=24
ARMS = ("sol", "dense")
SPARSE = FORWARDS - 3
ATT = {"sol": f"Sol (3 dense forwards, then {SPARSE} sparse)", "dense": f"dense (all {FORWARDS} forwards dense)"}
FLAGS = {"sol": [True] * 3 + [False] * SPARSE, "dense": [True] * FORWARDS}
SPREAD = {"shimmer_p90": 0.0065, "spike_height": 0.0074}  # the order's seed spread; TURBO6-RULE.txt
CLIPS = P.CLIPS
DIMS = "subject_consistency,background_consistency,imaging_quality"
RULE_COMMIT = "deaa6f6d5b5"
EXPORTS = {
    "v1": "export: /v1 path, x264 ultrafast crf 20, no sharpen (the pipeline's own export of each clip, with sound)",
    "web": "export: the web app's way, from the same decoded frames (x264 veryfast crf 17 with the luma unsharp 1.0: serving's "
           f"h3.x264_args with h3.SHARPEN_VF = {WEB_VF}; no sound; {WEB_THREADS} encoder threads here, serving's own files say 24)",
}
# tt-project/t879/GAP.md, kernel cuts: ms a sparse step, estimated unless said; here x this job's sparse forwards
CUTS = [("A: main's #66705 on ltx-rt (queued, #871)", 72, "measured a call"), ("A2: row-max cut (queued, #871)", 9, "measured a call"),
        ("plan cache inside the op (#901, running)", 76, "ceiling"), ("10% kept (#900, quality open)", 126, "measured a call"),
        ("pooled term off at 10% kept (#900, a quality arm)", 42, "measured a call")]


def name(arm, c, s):
    return f"{PREFIX}-{arm}-c{c}-s{s}"


def cs(c, s):
    return f"c{c}-s{s}"


def load(p, default):
    return json.loads(p.read_text()) if p.exists() else default


def save(p, text):
    t = p.with_name(p.name + ".part")
    t.write_text(text)
    t.rename(p)


def run(cmd):
    p = subprocess.run([str(x) for x in cmd], capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f"failed ({p.returncode}): {' '.join(str(x) for x in cmd)[:400]}\n{p.stderr[-1500:]}")


def records():
    want = {name(a, c, s) for a in ARMS for c, s in CLIPS}
    out = {}
    for r in P.rows(O / "results.jsonl"):
        if r.get("name") in want and "error" not in r and not r.get("warm_up") and (O / f"{r['name']}.mp4").exists():
            out[r["name"]] = r
    return out


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()[:16]


def checks(res, deep):
    """Rule line 9: the recorded faults. deep: the kept frames' size and sha256 against the job's record too."""
    bad = []
    for c, s in CLIPS:
        pair = {a: res.get(name(a, c, s)) for a in ARMS}
        for a, r in pair.items():
            n = name(a, c, s)
            if r is None:
                bad.append(f"{n}: no record or no clip")
                continue
            if r.get("dense_steps") != FLAGS[a]:
                bad.append(f"{n}: dense flags {r.get('dense_steps')}")
            if r.get("forwards") != FORWARDS or r.get("sampler_ran") != "euler":
                bad.append(f"{n}: forwards {r.get('forwards')}, sampler {r.get('sampler_ran')}")
            if deep and "frames_sha256" in r:
                f = FRAMES / f"{n}.yuv"
                if not f.exists() or f.stat().st_size != NFRAMES * W * H * 3 // 2:
                    bad.append(f"{n}: frames file missing or short")
                elif sha16(f) != r["frames_sha256"]:
                    bad.append(f"{n}: frames sha256 differs from the job's record")
        if all(pair.values()):
            if pair["sol"]["noise_sha256"] != pair["dense"]["noise_sha256"]:
                bad.append(f"{cs(c, s)}: the two arms' noise differs")
            if pair["sol"]["video_sigmas"] != pair["dense"]["video_sigmas"]:
                bad.append(f"{cs(c, s)}: the two arms' step schedule differs")
    return bad


def measure(todo):
    """todo: (row name, clip path, export). The same two tools as the 8-forward table, four clips at a time."""
    have = {r["name"]: r for r in P.rows(DEST / "shimmer.jsonl")}
    todo = [t for t in todo if t[0] not in have and Path(t[1]).exists()]
    if todo:
        m1, m2 = P.tool("shimmer.py"), P.tool("shimser.py")
        from concurrent.futures import ThreadPoolExecutor

        def one(t):
            n, path, export = t
            a, b = m1.measure(str(path)), m2.measure(str(path))
            rec = {"name": n, "clip": str(path), "export": export, **{k: a[k] for k in ("frames", "shimmer", "shimmer_p90", "noise_rms", "detail")},
                   **P.spike(b["sh"]), "encode": P.encode(path), "measured": P.now()}
            return rec, {"name": n, "sh": b["sh"], "ns": b.get("ns")}

        with ThreadPoolExecutor(4) as pool:
            for rec, series in pool.map(one, todo):
                with (DEST / "shimser.jsonl").open("a") as f:
                    f.write(json.dumps(series) + "\n")
                with (DEST / "shimmer.jsonl").open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                have[rec["name"]] = rec
                print("measured", rec["name"], rec["shimmer"], rec["shimmer_p90"], rec["spike_height"], rec["detail"], P.now(), flush=True)
    return have


def vals(have, export):
    suffix = "" if export == "v1" else ".web"
    return {a: {cs(c, s): have[name(a, c, s) + suffix] for c, s in CLIPS if name(a, c, s) + suffix in have} for a in ARMS}


def judge(v):
    """TURBO6-RULE.txt lines 1-6 and 9 on one export's rows."""
    pairs = [k for k in v["sol"] if k in v["dense"]]
    out = {"clips": {a: len(v[a]) for a in ARMS}, "pairs": pairs, "mean": {}, "diff": {}}
    if not pairs:
        return out
    for key, _, nd in P.MEAS:
        out["mean"][key] = {a: round(statistics.mean(v[a][k][key] for k in pairs), nd + 1) for a in ARMS}
    for key, spread in SPREAD.items():
        d = statistics.mean(v["sol"][k][key] for k in pairs) - statistics.mean(v["dense"][k][key] for k in pairs)
        hi = sum(v["sol"][k][key] > v["dense"][k][key] for k in pairs)
        lo = sum(v["sol"][k][key] < v["dense"][k][key] for k in pairs)
        own = [abs(v["dense"][cs(c, 42)][key] - v["dense"][cs(c, 43)][key]) for c in ("4", "1") if cs(c, 42) in v["dense"] and cs(c, 43) in v["dense"]]
        out["diff"][key] = {"diff": round(d, 4), "spread": spread, "multiple": round(d / spread, 2), "sol_higher": hi, "sol_lower": lo, "pairs": len(pairs),
                            "own_seed_spread": round(statistics.mean(own), 4) if own else None,
                            "adds": d > spread and hi >= 3, "lowers": d < -spread and lo >= 3}
    det = out["mean"]["detail"]
    out["softer"] = "sol" if det["sol"] < 0.95 * det["dense"] else "dense" if det["dense"] < 0.95 * det["sol"] else None
    p, s = out["diff"]["shimmer_p90"], out["diff"]["spike_height"]
    if p["adds"]:
        line, n = f"Sol adds shimmer at {FORWARDS} forwards", 1
        if out["softer"] == "dense":
            line += " (dense is lower, but softer)"
    elif s["adds"]:
        line, n = "Sol adds spikes, not worst-tenth shimmer", 2
    elif p["lowers"]:
        line, n = f"Sol lowers shimmer at {FORWARDS} forwards" + (": lower, but softer" if out["softer"] == "sol" else ""), 3
    elif s["lowers"]:
        line, n = "Sol lowers spikes, not worst-tenth shimmer" + (": lower, but softer" if out["softer"] == "sol" else ""), 3
    else:
        line, n = "no difference outside the seed spread", 4
        if len(pairs) == 4 and 4 in (p["sol_higher"], p["sol_lower"]):
            line += f" (same direction in 4 of 4, inside the seed spread: Sol {'higher' if p['sol_higher'] == 4 else 'lower'})"
    out["first_look"] = min(out["clips"].values()) < 4
    if out["first_look"]:
        line = f"FIRST LOOK ({sum(out['clips'].values())} of 8 clips): " + line
    out["line"], out["rule_line"] = line, n
    return out


def decode_parts(log):
    dev = join = None
    for line in log or []:
        if m := re.match(r"\s+device \(dispatch\)\s+([\d.]+) s", line):
            dev = float(m.group(1))
        if m := re.match(r"\s+blend\s+([\d.]+) s", line):
            join = float(m.group(1))
    return dev, join


PARTS = ("forwards_s", "setup_s", "first_sparse_extra_s", "step_jitter_rest_s", "denoise_other_s", "encoder_s", "audio_s", "vae_s",
         "other_sections_s", "residue_s")


def seconds(res):
    """Rule line 8. Medians are the reported figures; the reconcile line uses the means, which add up."""
    out = {"target_s": P.TARGET_S, "arms": {}, "clips": {}}
    for a in ARMS:
        ts = []
        for c, s in CLIPS:
            r = res.get(name(a, c, s))
            if not r:
                continue
            t = P.timing(r)
            flags, steps = FLAGS[a], t["step_s"]
            i0 = flags.index(False) if False in flags else None
            t["first_sparse_extra_s"] = round(steps[i0] - t["sparse_forward_s"], 3) if i0 is not None else 0.0
            t["step_jitter_rest_s"] = round(t["step_jitter_s"] - t["first_sparse_extra_s"], 3)
            t["decode_device_s"], t["decode_join_s"] = decode_parts(r.get("log"))
            t["clip_s"] = round(t["render_s"] + (t["export_s"] or 0.0), 3)
            t["frames_write_s"] = r.get("frames_s")
            out["clips"][name(a, c, s)] = t
            ts.append(t)
        if not ts:
            continue
        keys = ("render_s", "export_s", "clip_s", "dense_forward_s", "sparse_forward_s", *PARTS, "decode_device_s", "decode_join_s", "reconcile_gap_s")
        arm = {"clips": len(ts), "median": {k: P.med([t[k] for t in ts]) for k in keys}, "mean": {}}
        for k in keys:
            xs = [t[k] for t in ts if t[k] is not None]
            arm["mean"][k] = round(statistics.mean(xs), 3) if xs else None
        arm["render_each_s"] = [t["render_s"] for t in ts]
        arm["host_load1"] = [(t["host"] or {}).get("load1") for t in ts]
        arm["host_mem_free_gb"] = [(t["host"] or {}).get("mem_free_gb") for t in ts]
        arm["gap_to_target_s"] = round(arm["median"]["clip_s"] - P.TARGET_S, 3)
        out["arms"][a] = arm
    if len(out["arms"]) == 2:
        out["dense_costs_s"] = round(out["arms"]["dense"]["median"]["render_s"] - out["arms"]["sol"]["median"]["render_s"], 3)
    return out


def background():
    out = {}
    for r in P.rows(DEST / "bg-rows.jsonl"):
        if not r.get("valid", True) or r.get("ratio_own") is None:
            out[r["label"]] = {"valid": False}
            continue
        keep = r["arm"]["static_frac"] / r["dense"]["static_frac"] if r["dense"]["static_frac"] else None
        out[r["label"]] = {"valid": True, "ratio_own": round(r["ratio_own"], 3), "static_kept": None if keep is None else round(keep, 3),
                           "outside": bool(r["ratio_own"] - 1 > 0.5 or r["arm"]["static_frac"] < 0.7 * r["dense"]["static_frac"])}
    return out


def vbench():
    out = {}
    for p in sorted((DEST / "vb").glob("*.log")) if (DEST / "vb").exists() else []:
        for line in p.read_text(errors="replace").splitlines():
            if line.startswith("VB "):
                out[p.stem] = json.loads(line[3:])
    return out


def x264_opts(path):
    m = re.search(rb"x264 - core (\d+)[^\x00]*?options: ([^\x00]*)", Path(path).read_bytes())
    if not m:
        return None
    return {"core": m.group(1).decode(), **dict(kv.split("=", 1) for kv in m.group(2).decode("ascii", "replace").split() if "=" in kv)}


def web_check(have):
    """The web-way rows beside serving's own web clips of the same cell (the chat agent's turbow clips, scored earlier
    in this task), and the two files' x264 settings lines compared."""
    ref = {r["name"]: r for r in P.rows(P.DEST / "shimmer.jsonl") if r["name"].startswith("turbow-")}
    out = {"clips": {}, "settings": None, "threads": load(DEST / "web-threads.json", None)}
    for c, s in CLIPS:
        mine, theirs = have.get(name("sol", c, s) + ".web"), ref.get(f"turbow-{cs(c, s)}")
        if mine and theirs:
            out["clips"][cs(c, s)] = {k: {"ours": mine[k], "turbow": theirs[k]} for k in ("shimmer", "shimmer_p90", "spike_height", "detail")}
    if out["clips"]:
        for k in ("shimmer", "shimmer_p90", "spike_height", "detail"):
            out.setdefault("mean", {})[k] = {w: round(statistics.mean(v[k][w] for v in out["clips"].values()), 4) for w in ("ours", "turbow")}
    c, s = CLIPS[0]
    a, b = DEST / "web" / f"{name('sol', c, s)}.web.mp4", P.TOOLS / "ref" / f"turbow-slo-ex{c}-t2v-10s_{s}.mp4"
    if a.exists() and b.exists():
        oa, ob = x264_opts(a), x264_opts(b)
        if oa and ob:
            out["settings"] = {"differ": {k: [oa.get(k), ob.get(k)] for k in sorted(set(oa) | set(ob)) if oa.get(k) != ob.get(k)}, "same": sum(oa.get(k) == ob.get(k) for k in oa)}
    return out


def build(res, deep=False):
    old = load(DEST / "t6.json", {})
    have = {r["name"]: r for r in P.rows(DEST / "shimmer.jsonl")}
    j = {"written": P.now(), "cell": f"10Eros-Max v1.0 Turbo, {FORWARDS} forwards, 10 s text, 1344x768, Euler, served math, tree {P.SHA}",
         "out": str(O), "rule": {"file": "RULE.txt", "sha256": hashlib.sha256((HERE / "TURBO6-RULE.txt").read_bytes()).hexdigest(), "commit": RULE_COMMIT},
         "faults": checks(res, deep) if deep else old.get("faults", checks(res, False)), "frames_checked": deep or old.get("frames_checked", False),
         "sol_schedule": sorted({r.get("sol_schedule") for n, r in res.items() if "-sol-" in n}), "jobs": sorted({str(r.get("job")) for r in res.values()}),
         "exports": {}, "seconds": seconds(res), "background": background(), "vbench": {}, "cells": {}}
    for export in EXPORTS:
        v = vals(have, export)
        if any(v.values()):
            j["exports"][export] = {"label": EXPORTS[export], "rows": {a: {k: {m: r[m] for m, _, _ in P.MEAS} for k, r in v[a].items()} for a in ARMS}, **judge(v)}
    if "web" in j["exports"]:
        j["web_check"] = web_check(have)
    vb = vbench()
    for a in ARMS:
        got = [vb[name(a, c, s)] for c, s in CLIPS if name(a, c, s) in vb]
        if got:
            j["vbench"][a] = {"clips": len(got), **{d: round(statistics.mean(g[d] for g in got), 4) for d in DIMS.split(",") if all(d in g for g in got)}}
    for a in ARMS:
        e, t = j["exports"].get("v1", {}), j["seconds"]["arms"].get(a)
        cell = {"attention": ATT[a], "export": "/v1 path", "clips": e.get("clips", {}).get(a, 0)}
        for m, _, _ in P.MEAS:
            if e.get("mean"):
                cell[m] = e["mean"][m][a]
        if t:
            cell.update(render_s=t["median"]["render_s"], clip_s=t["median"]["clip_s"], dense_forward_s=t["median"]["dense_forward_s"],
                        sparse_forward_s=t["median"]["sparse_forward_s"], gap_to_target_s=t["gap_to_target_s"])
        if "web" in j["exports"] and j["exports"]["web"].get("mean"):
            cell["web_export"] = {m: j["exports"]["web"]["mean"][m][a] for m, _, _ in P.MEAS}
        if a in j["vbench"]:
            cell["vbench"] = j["vbench"][a]
        j["cells"][f"t6-{a}"] = cell
    save(DEST / "t6.json", json.dumps(j, indent=1) + "\n")
    text = table_text(j)
    save(DEST / "TURBO6.txt", text)
    index(j, text)
    return j


def f4(x):
    return P.fmt(x, 4)


def export_text(j, export):
    e = j["exports"][export]
    L = [EXPORTS[export], f"{'row':<14}{'attention':<42}{'median':>8}{'worst tenth':>13}{'spike height':>14}{'between':>9}{'detail':>8}  clips"]
    if not e.get("mean"):
        return L + ["(no complete pair yet)"]
    for a in ARMS:
        m = e["mean"]
        L.append(f"{'mean ' + a:<14}{ATT[a]:<42}{f4(m['shimmer'][a]):>8}{f4(m['shimmer_p90'][a]):>13}{f4(m['spike_height'][a]):>14}{f4(m['between'][a]):>9}"
                 f"{P.fmt(m['detail'][a], 2):>8}  {e['clips'][a]}")
    for c, s in CLIPS:
        for a in ARMS:
            r = e["rows"][a].get(cs(c, s))
            if r:
                L.append(f"{cs(c, s) + ' ' + a:<14}{ATT[a]:<42}{f4(r['shimmer']):>8}{f4(r['shimmer_p90']):>13}{f4(r['spike_height']):>14}{f4(r['between']):>9}"
                         f"{P.fmt(r['detail'], 2):>8}")
    L.append(f"By the rule: {e['line']}.")
    for key, label in (("shimmer_p90", "worst tenth"), ("spike_height", "spike height")):
        d = e["diff"][key]
        L.append(f"  {label}: Sol - dense = {d['diff']:+.4f} = {d['multiple']:+.2f} x the seed spread {d['spread']}; Sol higher in {d['sol_higher']} of {d['pairs']} pairs, "
                 f"lower in {d['sol_lower']}; this pair's own seed spread (dense arm) {f4(d['own_seed_spread'])}")
    m = e["mean"]["detail"]
    L.append(f"  detail: Sol {P.fmt(m['sol'], 2)}, dense {P.fmt(m['dense'], 2)} ({(m['sol'] / m['dense'] - 1) * 100:+.1f}%): "
             + ("neither arm is softer by the 5% line" if not e["softer"] else f"the {'Sol' if e['softer'] == 'sol' else 'dense'} arm is softer"))
    return L


def seconds_text(j):
    t = j["seconds"]
    L = ["Device seconds (blx04 job " + ", ".join(j["jobs"]) + "; request to frames = render; medians over each arm's timed clips, the warm-up clip left out)"]
    for a in ARMS:
        x = t["arms"].get(a)
        if not x:
            continue
        m = x["median"]
        fw = f"dense forward {m['dense_forward_s']:.3f} s" + (f", sparse forward {m['sparse_forward_s']:.3f} s" if m["sparse_forward_s"] is not None else "")
        L.append(f"  {ATT[a]}: render {m['render_s']:.2f} s (each: {', '.join(f'{v:.2f}' for v in x['render_each_s'])}); {fw}; export {m['export_s']:.2f} s; "
                 f"clip with export {m['clip_s']:.2f} s; decode {m['vae_s']:.2f} s (device {P.fmt(m['decode_device_s'], 2)}, joining {P.fmt(m['decode_join_s'], 2)}); "
                 f"host load {x['host_load1']}, free memory GB {x['host_mem_free_gb']}")
    if "dense_costs_s" in t:
        s, d = t["arms"]["sol"]["median"], t["arms"]["dense"]["median"]
        L.append(f"  Dense costs {t['dense_costs_s']:+.2f} s a clip (render median {d['render_s']:.2f} s against Sol's {s['render_s']:.2f} s).")
    for a in ARMS:
        x = t["arms"].get(a)
        if not x:
            continue
        m = x["mean"]
        n_d, n_s = sum(FLAGS[a]), len(FLAGS[a]) - sum(FLAGS[a])
        fw = f"{n_d} dense forwards x {m['dense_forward_s']:.3f} s" + (f" + {n_s} sparse x {m['sparse_forward_s']:.3f} s" if n_s else "")
        parts = sum(m[k] for k in PARTS)
        L.append(f"reconcile: {a}: {fw} = {m['forwards_s']:.2f} s + set-up before the first forward {m['setup_s']:.2f}"
                 + (f" + the first sparse forward's extra {m['first_sparse_extra_s']:.2f}" if n_s else "")
                 + f" + other step-to-step spread {m['step_jitter_rest_s']:.2f} + denoise outside the forwards {m['denoise_other_s']:.2f} + text encoder {m['encoder_s']:.2f}"
                 f" + sound {m['audio_s']:.2f} + decode {m['vae_s']:.2f} + other sections {m['other_sections_s']:.2f} + render outside the timed sections {m['residue_s']:.2f}"
                 f" = {parts:.2f} s against the render's {m['render_s']:.2f} s (means over the clips; residue {m['render_s'] - parts:+.3f} s); + export {m['export_s']:.2f}"
                 f" = whole clip {m['clip_s']:.2f} s")
    if len(t["arms"]) == 2:
        s, d = t["arms"]["sol"], t["arms"]["dense"]
        cuts = [(n, ms * SPARSE / 1000.0, how) for n, ms, how in CUTS]
        total = sum(c[1] for c in cuts)
        sp, de = s["median"]["sparse_forward_s"], s["median"]["dense_forward_s"]
        L.append(f"gap: clip time against the target {P.TARGET_S} s: Sol {s['median']['clip_s']:.2f} s (gap {s['gap_to_target_s']:+.2f} s), dense {d['median']['clip_s']:.2f} s "
                 f"(gap {d['gap_to_target_s']:+.2f} s). Open cuts on the Sol clip, seconds a clip (the gap table's ms a sparse step x this job's {SPARSE} sparse forwards; "
                 "estimated, none measured on this job): " + "; ".join(f"{n} {v:.2f} ({how})" for n, v, how in cuts)
                 + f"; together at most {total:.2f} s. Outside the kernel: 4 forwards instead of {FORWARDS} is 2 sparse forwards less = {2 * sp:.2f} s (measured forward time; "
                 f"the look at 4 forwards is its own question); a dense forward made sparse saves {de - sp:.2f} s each (quality not shown); low-res first steps are measured only "
                 f"at 4 forwards (#832: 7.50 -> 6.13 s). Gap left on the Sol clip after the kernel cuts: about {s['gap_to_target_s'] - total:.2f} s; most of it is the "
                 f"3 dense forwards ({3 * de:.2f} s) and the decode.")
    return L


def table_text(j):
    L = [f"Turbo {FORWARDS} forwards, Sol against dense, on the slow-camera set (t1048; the chat agent's order of 08:00 PST 11-30). Written {j['written']} 2026-11-30.",
         f"Cell: {j['cell']}. Wording s4 of /home/smarton/chat-run/ref/orbit-slow.json, cases 4 and 1, seeds 42 and 43; the two clips of a pair start from the same noise.",
         f"What counts was written before the job was submitted: RULE.txt (sha256 {j['rule']['sha256'][:16]}, commit {j['rule']['commit']}). A look for a proposal: "
         "no default changes, nothing lands, nothing is asked of serving.",
         f"Arm Sol = attention as serving runs this job: {'; '.join(str(x) for x in j['sol_schedule'])}.",
         "What the tree does at 6 forwards (10 s text job): with serving's switches (H3_SOL_ATTN=1, H3_SOL_TAU=1.13, H3_SOL_DENSE_STEPS=3) the first 3 forwards are dense and "
         "the last 3 sparse, at every clip length; with nothing set the preset's default for this model gives the same schedule (tau 1.13, 3 dense steps, on up to 243 frames), "
         "so this job renders the same either way. MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160 only sizes the device's step tables: no change to the picture.",
         "Arm dense = the same load with H3_SOL_DENSE_JOB=1 on the request: all 6 forwards dense. The per-step dense flags of every clip are in the job's records.",
         "Faults (rule line 9): " + ("none: every pair has equal noise and step schedule, the dense flags are as stated"
                                     + (", the kept frames match the job's sha256" if j["frames_checked"] else "") if not j["faults"] else "; ".join(j["faults"])), ""]
    for export in EXPORTS:
        if export in j["exports"]:
            if export == "web":
                L += ["Second rows, a different export: never compared with the rows above, judged on their own by the same lines."]
            L += export_text(j, export) + [""]
    w = j.get("web_check")
    if w:
        if w.get("mean"):
            m = w["mean"]
            L.append("Cross-check of the web-way Sol row against serving's own web clips of this cell (the chat agent's turbow clips: Turbo 6 forwards, Sol, the web app's "
                     f"export): worst tenth ours {f4(m['shimmer_p90']['ours'])} / theirs {f4(m['shimmer_p90']['turbow'])}; spike height {f4(m['spike_height']['ours'])} / "
                     f"{f4(m['spike_height']['turbow'])}; median {f4(m['shimmer']['ours'])} / {f4(m['shimmer']['turbow'])}; detail {P.fmt(m['detail']['ours'], 2)} / "
                     f"{P.fmt(m['detail']['turbow'], 2)}. Per clip (worst tenth ours / theirs): "
                     + ", ".join(f"{k} {f4(v['shimmer_p90']['ours'])} / {f4(v['shimmer_p90']['turbow'])}" for k, v in w["clips"].items()) + ".")
        if w.get("settings"):
            d = w["settings"]["differ"]
            L.append(f"x264 settings line of our web-way file against serving's: {w['settings']['same']} settings equal; different: "
                     + (", ".join(f"{k} {a} here / {b} there" for k, (a, b) in d.items()) if d else "none") + ".")
        if w.get("threads"):
            t = w["threads"]
            L.append(f"Thread count and the measures: {t['clip']} encoded with 1 thread against {WEB_THREADS}: worst tenth {f4(t['one']['shimmer_p90'])} / "
                     f"{f4(t['four']['shimmer_p90'])}, spike height {f4(t['one']['spike_height'])} / {f4(t['four']['spike_height'])}, median {f4(t['one']['shimmer'])} / "
                     f"{f4(t['four']['shimmer'])}. Bit-for-bit equality with serving's 24-thread file is not claimed.")
        L.append("")
    L += seconds_text(j) + [""]
    bg = j["background"]
    if bg:
        got = [(cs(c, s), bg.get(name("sol", c, s))) for c, s in CLIPS]
        ok = [b for _, b in got if b and b["valid"]]
        L.append("background (tt-project/t990/bgstab.py, the Sol clip against the dense clip of the same case and seed; outside = ratio_own - 1 over 0.5 or under 0.7 of "
                 "the dense clip's static share): " + ", ".join(f"{k} ratio_own {b['ratio_own']:.3f}, static share kept {P.fmt(b['static_kept'], 2)}"
                                                                f"{' OUTSIDE' if b['outside'] else ''}" if b and b["valid"] else f"{k} no valid row" for k, b in got)
                 + f". {sum(b['outside'] for b in ok)} of {len(ok)} outside.")
    else:
        L.append("background: rows follow.")
    if j["vbench"]:
        L.append("VBench (harness/bin/fasth3-score; 4-clip means, /v1 export): " + "; ".join(
            f"{ATT[a]}: " + ", ".join(f"{d} {v[d]}" for d in DIMS.split(",") if d in v) + f" ({v['clips']} clips)" for a, v in j["vbench"].items()))
    else:
        L.append("VBench: rows follow.")
    return "\n".join(L) + "\n"


def rows_line(j):
    e, t = j["exports"].get("v1"), j["seconds"]
    if not e or not e.get("mean"):
        return f"no complete pair scored yet ({len(j['faults'])} faults: {'; '.join(j['faults'])[:300]})"
    m = e["mean"]
    out = "[" + EXPORTS["v1"].split(" (")[0] + "] " + "; ".join(
        f"{ATT[a]}: median {f4(m['shimmer'][a])}, worst tenth {f4(m['shimmer_p90'][a])}, spike height {f4(m['spike_height'][a])}, detail {P.fmt(m['detail'][a], 2)}"
        for a in ARMS)
    out += ". Worst tenth per clip, Sol / dense: " + ", ".join(
        f"{k} {f4(e['rows']['sol'][k]['shimmer_p90'])} / {f4(e['rows']['dense'][k]['shimmer_p90'])}" for k in e["pairs"])
    p, s = e["diff"]["shimmer_p90"], e["diff"]["spike_height"]
    out += (f". By the rule: {e['line']} (worst tenth Sol - dense {p['diff']:+.4f} = {p['multiple']:+.2f} x the seed spread 0.0065, Sol higher in {p['sol_higher']} of "
            f"{p['pairs']} pairs; spike height {s['diff']:+.4f} = {s['multiple']:+.2f} x 0.0074, higher in {s['sol_higher']} of {s['pairs']})")
    if len(t["arms"]) == 2:
        a, d = t["arms"]["sol"]["median"], t["arms"]["dense"]["median"]
        out += (f". Device seconds, render median: Sol {a['render_s']:.2f} s (dense forward {a['dense_forward_s']:.2f} s, sparse forward {a['sparse_forward_s']:.2f} s), "
                f"dense {d['render_s']:.2f} s (forward {d['dense_forward_s']:.2f} s): dense costs {t['dense_costs_s']:+.2f} s a clip. With export: Sol {a['clip_s']:.2f} s, "
                f"dense {d['clip_s']:.2f} s (target {P.TARGET_S} s)")
    if j["faults"]:
        out += ". FAULTS: " + "; ".join(j["faults"])[:400]
    return out + "."


def index(j, text):
    def video(rel, label):
        return (f'<figure><video controls preload="none" width="640" src="{html.escape(rel)}"></video>'
                f'<figcaption>{html.escape(label)} (<a href="{html.escape(rel)}">{html.escape(rel)}</a>)</figcaption></figure>')

    B = [f"<!doctype html><meta charset='utf-8'><title>Turbo {FORWARDS} forwards: Sol against dense</title>",
         "<style>body{font-family:sans-serif;max-width:1400px;margin:1em auto}pre{white-space:pre-wrap;background:#f4f4f4;padding:1em}"
         "figure{display:inline-block;margin:.5em}video{background:#000}</style>",
         f"<h1>Turbo {FORWARDS} forwards: Sol against dense, slow-camera set</h1>",
         f"<p>Written {html.escape(j['written'])} 2026-11-30. Table: <a href='TURBO6.txt'>TURBO6.txt</a>; rule, written before the job: <a href='RULE.txt'>RULE.txt</a>; "
         "numbers: <a href='t6.json'>t6.json</a>.</p>",
         "<h2>Side by side: dense left, Sol right</h2><p>Both sides come from the frames the job decoded (kept raw), scaled to 640 px each; no sound.</p>"]
    for c, s in CLIPS:
        rel = f"pairs/turbo{FORWARDS}-{cs(c, s)}-dense-left-sol-right.mp4"
        if (DEST / rel).exists():
            B.append(video(rel, f"case {c}, seed {s}: dense | Sol"))
    B.append("<h2>Each clip on its own (/v1 export: x264 ultrafast crf 20, no sharpen; with sound)</h2>")
    for c, s in CLIPS:
        for a in ("dense", "sol"):
            rel = f"clips/{name(a, c, s)}.mp4"
            if (DEST / rel).exists():
                B.append(video(rel, f"case {c}, seed {s}: {ATT[a]}"))
    if (DEST / "web").exists() and any((DEST / "web").glob("*.web.mp4")):
        B.append("<h2>The same frames encoded the web app's way (x264 veryfast crf 17, luma unsharp 1.0; no sound)</h2>")
        for c, s in CLIPS:
            for a in ("dense", "sol"):
                rel = f"web/{name(a, c, s)}.web.mp4"
                if (DEST / rel).exists():
                    B.append(video(rel, f"case {c}, seed {s}: {ATT[a]}, web export"))
    B.append(f"<h2>Table</h2><pre>{html.escape(text)}</pre>")
    save(DEST / "index.html", "\n".join(B) + "\n")


def score():
    (DEST / "clips").mkdir(parents=True, exist_ok=True)
    res = records()
    for n in res:
        dst = DEST / "clips" / f"{n}.mp4"
        if not dst.exists():
            shutil.copy2(O / f"{n}.mp4", dst.with_suffix(".part"))
            dst.with_suffix(".part").rename(dst)
    measure([(n, DEST / "clips" / f"{n}.mp4", "v1") for n in sorted(res)])
    j = build(res, deep=True)
    print("ROWS: " + rows_line(j), flush=True)


def pairs():
    res = records()
    (DEST / "pairs").mkdir(parents=True, exist_ok=True)
    (DEST / "vb").mkdir(exist_ok=True)

    def lab(t):
        return f"drawtext=fontfile={FONT}:text='{t}':x=10:y=8:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=6"

    bg, vb = [], []
    for c, s in CLIPS:
        d, so = FRAMES / f"{name('dense', c, s)}.yuv", FRAMES / f"{name('sol', c, s)}.yuv"
        out = DEST / "pairs" / f"turbo{FORWARDS}-{cs(c, s)}-dense-left-sol-right.mp4"
        if d.exists() and so.exists() and not out.exists():
            graph = (f"[0:v]scale=640:-2,{lab(f'DENSE  {FORWARDS} dense forwards  case {c} seed {s}')}[l];"
                     f"[1:v]scale=640:-2,{lab(f'SOL  3 dense + {SPARSE} sparse forwards  case {c} seed {s}')}[r];[l][r]hstack=inputs=2[v]")
            tmp = out.with_name(out.stem + ".part.mp4")
            run([FFMPEG, "-y", "-loglevel", "error", *RAW, "-i", d, *RAW, "-i", so, "-filter_complex", graph, "-map", "[v]", "-c:v", "libx264", "-preset", "veryfast",
                 "-crf", "18", "-pix_fmt", "yuv420p", "-x264-params", TAGS, "-threads", "4", "-filter_complex_threads", "2", "-an", "-movflags", "+faststart", tmp])
            tmp.rename(out)
            print("pair", out.name, f"{out.stat().st_size / 1e6:.1f} MB", P.now(), flush=True)
        elif not out.exists():
            print("pair", cs(c, s), "skipped: frames missing", flush=True)
        a, b = DEST / "clips" / f"{name('dense', c, s)}.mp4", DEST / "clips" / f"{name('sol', c, s)}.mp4"
        if a.exists() and b.exists():
            bg.append(f"{name('sol', c, s)} {a} {b}")
        vb += [f"{p} {p.stem} {DIMS} {DEST / 'vb' / (p.stem + '.log')}" for p in (a, b) if p.exists()]
    save(DEST / "bg-pairs.txt", "\n".join(bg) + ("\n" if bg else ""))
    save(DEST / "vbench.list", "\n".join(vb) + ("\n" if vb else ""))
    build(res)


def web_encode(src, out, threads):
    tmp = out.with_name(out.stem + ".part.mp4")
    run([FFMPEG, "-y", "-loglevel", "error", *RAW, "-i", src, "-vf", WEB_VF, "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
         "-x264-params", TAGS, "-threads", str(threads), "-an", tmp])
    tmp.rename(out)


def web():
    res = records()
    (DEST / "web").mkdir(parents=True, exist_ok=True)
    todo = []
    for n in sorted(res):
        src, out = FRAMES / f"{n}.yuv", DEST / "web" / f"{n}.web.mp4"
        if src.exists() and not out.exists():
            web_encode(src, out, WEB_THREADS)
            print("web encode", out.name, f"{out.stat().st_size / 1e6:.1f} MB", P.now(), flush=True)
        if out.exists():
            todo.append((f"{n}.web", out, "web"))
    c, s = CLIPS[0]
    n = name("sol", c, s)
    one = DEST / "web" / "thread-check" / f"{n}.web.1thread.mp4"
    if (FRAMES / f"{n}.yuv").exists() and not one.exists():
        one.parent.mkdir(exist_ok=True)
        web_encode(FRAMES / f"{n}.yuv", one, 1)
    if one.exists():
        todo.append((f"{n}.web.1thread", one, "web-1thread"))
    have = measure(todo)
    if f"{n}.web.1thread" in have and f"{n}.web" in have:
        keys = ("shimmer", "shimmer_p90", "spike_height", "detail")
        save(DEST / "web-threads.json", json.dumps({"clip": f"{cs(c, s)} Sol", "one": {k: have[f"{n}.web.1thread"][k] for k in keys},
                                                    "four": {k: have[f"{n}.web"][k] for k in keys}}) + "\n")
    j = build(res)
    e = j["exports"].get("web")
    if e and e.get("mean"):
        print("WEB: " + " | ".join(export_text(j, "web")[-4:]), flush=True)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    {"score": score, "pairs": pairs, "web": web, "page": lambda: build(records())}[stage]()
