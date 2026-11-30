#!/usr/bin/env python3
"""t1039: RULES.txt applied to the clips post1039.py copied into /home/smarton/fasth3/private/lcm-sampler/. CPU only;
run every stage as `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python judge1039.py
<stage> <model: v1t|mystic> <forwards>`:
  stills  frame 120 of the case-1 clips with the logo box drawn (one sheet), and a look sheet per pair (C1)
  logo    /home/smarton/chat-run/cropboil.py on case 1: seed 42 both arms in one sheet, then seeds 43 and 44, with the
          fixed box; a clip named in logo/boxes.json with a box of its own gets that box too (rule B)
  vblist  the list file for `fasth3-score --list` (prints its path); the scoring itself is not started here (C2)
  audio   the audio numbers of both arms, raw and after sulphur's served export, and the spoken words heard (C3)
  bg      the background tool on LCM against Euler, same seeds (C4); `bg <model> <forwards> sol`: LCM Sol against LCM dense
  rule    the rule as written, on what is there: verdict_<model>-<forwards>f.json and .txt, and a `TABLE: ...` line
  page    index.html (no arguments)
audio and bg take at most T1039_MAX new clips or pairs a call and print MORE when some are left (the chain's own CPU
step waits behind a call of this task).
Nothing here changes a number after the fact: boxes.json only says where the door logo is in a clip (the AI's check
on the stills), as RULES.txt B asks.
"""

import hashlib, importlib.util, json, math, os, re, statistics, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = Path("/home/smarton/fasth3/tt-metal/tt-project")
DEST = Path(
    os.environ.get("T1039_DEST", "/home/smarton/fasth3/private/lcm-sampler")
)  # the overrides: a dry run on old clips
POST = Path(os.environ.get("T1039_POST", "/home/smarton/fasth3/data/t1039/post"))
CROPBOIL = "/home/smarton/chat-run/cropboil.py"
SULPHUR = "/home/smarton/sulphur/ltx-server"
BOX = [920, 430, 240, 190]
ARMS = ("euler", "lcm")
NAME = re.compile(r"^(v1t|mystic)-(euler|lcm|lcm-sol|default)-(\d+)f_ex(\d+)_s(\d+)$")
QUICK, SLOW = "subject_consistency,background_consistency,dynamic_degree,imaging_quality", "motion_smoothness"
VB_DIMS = (*QUICK.split(","), SLOW)
EROS_LEVEL_DB = -15.0  # sulphur's h3.AUDIO_LEVEL_DB for the 10Eros-Max V1 files
FLAGS = ("CLIPS", "NON-FINITE", "NEAR SILENT")


def ff(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-threads", "2", *map(str, args)], check=True)


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def load(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def clips(model, fw, arm):
    out = {}
    for p in sorted(DEST.glob(f"{model}-{arm}-{fw}f_ex*_s*.mp4")):
        m = NAME.match(p.stem)
        if m and m.group(2) == arm:
            out[m.group(4), int(m.group(5))] = p
    return out


def mean(xs):
    xs = list(xs)
    return statistics.mean(xs) if xs else None


def seed_spread(by_key):
    """Mean over cases of the mean absolute difference between seeds of one case; None with one seed a case."""
    per = []
    for case in sorted({c for c, _ in by_key}):
        v = [x for (c, _), x in sorted(by_key.items()) if c == case]
        if len(v) > 1:
            per.append(mean(abs(p - q) for i, p in enumerate(v) for q in v[i + 1 :]))
    return mean(per)


# ---------------------------------------------------------------- stills and look sheets
def stills(model, fw):
    (DEST / "logo").mkdir(parents=True, exist_ok=True)
    (DEST / "look").mkdir(parents=True, exist_ok=True)
    boxes = load(DEST / "logo" / "boxes.json", {})
    tiles = []
    for seed in (42, 43, 44):
        for arm in ARMS:
            c = clips(model, fw, arm).get(("1", seed))
            if not c:
                continue
            b = boxes.get(c.stem)
            x, y, w, h = b if isinstance(b, list) else BOX
            out = DEST / "logo" / f"still_{c.stem}.jpg"
            text = f"drawtext=text='{model} {fw}f {arm} s{seed}':x=10:y=8:fontsize=36:fontcolor=white:box=1:boxcolor=black@0.65"
            ff(
                "-i",
                c,
                "-vf",
                rf"select=eq(n\,120),drawbox=x={x}:y={y}:w={w}:h={h}:color=yellow:t=3," + text,
                "-frames:v",
                "1",
                "-q:v",
                "2",
                out,
            )
            tiles.append(out)
    if len(tiles) > 1:
        args = [x for t in tiles for x in ("-i", t)]
        chain = "".join(f"[{i}:v]scale=672:384[v{i}];" for i in range(len(tiles)))
        lay = "|".join(f"{672 * (i // 2)}_{384 * (i % 2)}" for i in range(len(tiles)))
        sheet = DEST / "logo" / f"stills_{model}-{fw}f_ex1.jpg"
        ff(
            *args,
            "-filter_complex",
            chain + "".join(f"[v{i}]" for i in range(len(tiles))) + f"xstack=inputs={len(tiles)}:layout={lay}",
            "-frames:v",
            "1",
            "-q:v",
            "3",
            sheet,
        )
        print("sheet", sheet)
    eu, lc = clips(model, fw, "euler"), clips(model, fw, "lcm")
    for case, seed in sorted(set(eu) & set(lc)):
        sheet = DEST / "look" / f"{model}-{fw}f_ex{case}_s{seed}.jpg"
        if sheet.exists():
            continue
        chain = ""
        for i, arm in enumerate(ARMS):
            text = f"drawtext=text='{arm} case {case} s{seed} {fw}f, frames 40 120 200':x=8:y=6:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.65"
            chain += rf"[{i}:v]select=eq(n\,40)+eq(n\,120)+eq(n\,200),scale=672:384,tile=3x1,{text}[v{i}];"
        ff(
            "-i",
            eu[case, seed],
            "-i",
            lc[case, seed],
            "-filter_complex",
            chain + "[v0][v1]vstack=inputs=2",
            "-frames:v",
            "1",
            "-q:v",
            "3",
            sheet,
        )
        print("look", sheet)


# ---------------------------------------------------------------- rule B: the door logo
def cropboil(out, box, items):
    r = subprocess.run(
        [sys.executable, CROPBOIL, str(out), *map(str, box), *[f"{l}={p}" for l, p in items]],
        capture_output=True,
        text=True,
        check=True,
    )
    res = {}
    for line in r.stdout.splitlines():
        m = re.match(r"^(\S+)\s+flicker\s+(-?[\d.]+)\s+drift\s+(-?[\d.]+)", line)
        if m:
            res[m.group(1)] = {"flicker": float(m.group(2)), "drift": float(m.group(3))}
    return res


def logo(model, fw):
    d = DEST / "logo"
    d.mkdir(parents=True, exist_ok=True)
    boxes = load(d / "boxes.json", {})
    res = {}
    for seeds in ([42], [43, 44]):
        items = [(f"{arm}_s{s}", c) for s in seeds for arm in ARMS if (c := clips(model, fw, arm).get(("1", s)))]
        if not items:
            continue
        got = cropboil(d / f"crop_{model}-{fw}f_ex1_s{'-'.join(map(str, seeds))}.jpg", BOX, items)
        for label, c in items:
            res[c.stem] = {"fixed": dict(got[label], box=BOX)}
    for stem, r in res.items():
        b = boxes.get(stem)
        r["checked"] = b is not None  # the AI looked at the still of this clip
        if b == "none":
            r["no_logo"] = True
        elif isinstance(b, list) and b != BOX:
            r["moved"] = dict(cropboil(d / f"crop_moved_{stem}.jpg", b, [(stem, DEST / f"{stem}.mp4")])[stem], box=b)
    known = load(d / "logo.json", {})
    known.update(res)
    (d / "logo.json").write_text(json.dumps(known, indent=1) + "\n")
    for stem, r in sorted(res.items()):
        print(stem, json.dumps(r))


def flicker(rec):
    if rec is None or rec.get("no_logo"):
        return None
    return rec.get("moved", rec["fixed"])["flicker"]


def logo_rule(model, fw):
    known = load(DEST / "logo" / "logo.json", {})
    seeds = (42, 43, 44)
    stem = lambda a, s, n=fw: f"{model}-{a}-{n}f_ex1_s{s}"  # noqa: E731
    f = lambda a, s, n=fw: flicker(known.get(stem(a, s, n)))  # noqa: E731
    seen = lambda a, s, n=fw: stem(a, s, n) in known  # noqa: E731
    eu8 = [x for s in seeds if (x := f("euler", s, 8)) is not None]
    eu8_all = all(seen("euler", s, 8) for s in seeds)
    out = {
        "euler": {s: f("euler", s) for s in seeds},
        "lcm": {s: f("lcm", s) for s in seeds},
        "L": statistics.stdev(eu8) if eu8_all and len(eu8) > 1 else None,
        "L_from": f"Euler 8 forwards, case 1, seeds 42-44 ({len(eu8)} with a logo number)",
        "checked": all(known[stem(a, s)].get("checked") for a in ARMS for s in seeds if seen(a, s)),
        "drift": {a: {s: (known.get(stem(a, s)) or {}).get("fixed", {}).get("drift") for s in seeds} for a in ARMS},
        "fixed_box": {
            a: {s: (known.get(stem(a, s)) or {}).get("fixed", {}).get("flicker") for s in seeds} for a in ARMS
        },
    }
    e42, l42, L = out["euler"][42], out["lcm"][42], out["L"]
    if eu8_all and len(eu8) < 2:
        out.update(better=False, why="fewer than two Euler seeds show a door logo: B cannot be judged, a miss")
    elif (seen("lcm", 42) and l42 is None) or (seen("euler", 42) and e42 is None):
        out.update(better=False, why="a seed-42 clip shows no door logo: B cannot be judged, a miss")
    elif e42 is None or l42 is None or L is None:
        out.update(better=None, why="open: needs Euler and LCM at seed 42 and Euler's seeds 42-44 at 8 forwards")
    elif all(seen(a, s) for a in ARMS for s in seeds):
        me, ml = mean(v for v in out["euler"].values() if v is not None), mean(
            v for v in out["lcm"].values() if v is not None
        )
        out.update(better=bool(l42 < e42 - L and ml < me), mean_euler=me, mean_lcm=ml, kind="three seeds")
    elif not any(seen(a, s) for a in ARMS for s in (43, 44)):
        out.update(better=bool(e42 - l42 > L), kind="one seed: gain over L")
    else:
        out.update(better=None, why="open: seeds 43, 44 not complete")
    return out


# ---------------------------------------------------------------- rule A: floor25
def floor_rule(model, fw):
    fl = {r["clip"]: r["floor25"] for r in rows(DEST / "floor.jsonl")}
    arm = lambda a, n=fw: {k: fl[c.stem] for k, c in clips(model, n, a).items() if c.stem in fl}  # noqa: E731
    eu, lc, eu8 = arm("euler"), arm("lcm"), arm("euler", 8)
    keys = sorted(set(eu) & set(lc))
    cases = sorted({c for c, _ in keys})
    var = [
        statistics.variance(v)
        for case in ("1", "2", "3", "4")
        if len(v := [x for (c, s), x in eu8.items() if c == case and s in (42, 43, 44)]) == 3
    ]
    S = math.sqrt(mean(var)) / math.sqrt(3) if len(var) == 4 else None
    out = {
        "pairs": {f"ex{c}_s{s}": [eu[c, s], lc[c, s]] for c, s in keys},
        "n": len(keys),
        "lower": sum(lc[k] < eu[k] for k in keys),
        "mean_euler": mean(eu[k] for k in keys),
        "mean_lcm": mean(lc[k] for k in keys),
        "S": S,
        "S_from": f"Euler 8 forwards of the {model} file, {len(var)} of 4 cases with seeds 42-44",
        "per_case": {
            c: [mean(eu[k] for k in keys if k[0] == c), mean(lc[k] for k in keys if k[0] == c)] for c in cases
        },
    }
    seeds = {c: sorted(s for cc, s in keys if cc == c) for c in cases}
    if S is None or len(cases) < 4:
        out.update(better=None, why="not complete: needs cases 1-4 and Euler's seeds 42-44 at 8 forwards")
    elif all(v == [42, 43, 44] for v in seeds.values()):
        gain = out["mean_euler"] - out["mean_lcm"]
        a3_none_above = all(l <= e + S for e, l in out["per_case"].values())
        a3_below = sum(l < e - S for e, l in out["per_case"].values())
        out.update(
            kind="12 pairs",
            A1=out["lower"] >= 10,
            A2=gain > S,
            A3=a3_none_above and a3_below >= 3,
            gain=gain,
            cases_below=a3_below,
        )
        out["better"] = bool(out["A1"] and out["A2"] and out["A3"])
    elif all(len(v) == 1 for v in seeds.values()):
        gain = out["mean_euler"] - out["mean_lcm"]
        out.update(kind="one seed: all 4 pairs lower and mean gain over S*sqrt(3)", gain=gain, need=S * math.sqrt(3))
        out["better"] = bool(out["lower"] == 4 and gain > S * math.sqrt(3))
    else:
        out.update(better=None, why=f"seeds not complete: {seeds}")
    return out


# ---------------------------------------------------------------- C2: VBench
# Update 04:35 PST 11-30: no default changes, so C2 decides nothing and the scoring is not run (partial scores are ignored).
VBENCH_NOT_RUN = "not run (no default changes)"


def vblist(model, fw):
    d = POST / "vb"
    d.mkdir(parents=True, exist_ok=True)
    lines = []
    for dims, kind in ((QUICK, "quick"), (SLOW, "slow")):
        for arm in ARMS:
            for _, c in sorted(clips(model, fw, arm).items()):
                lines.append(f"{c} {c.stem}.{kind} {dims} {d / (c.stem + '.' + kind + '.log')}")
    f = d / f"{model}-{fw}f.list"
    f.write_text("\n".join(lines) + "\n")
    print(f)


def vb_rule(model, fw):
    got = {a: {} for a in ARMS}
    eu, lc = clips(model, fw, "euler"), clips(model, fw, "lcm")
    keys = sorted(set(eu) & set(lc))
    for arm, cs in (("euler", eu), ("lcm", lc)):
        for k in keys:
            rec = {}
            for kind in ("quick", "slow"):
                log = POST / "vb" / f"{cs[k].stem}.{kind}.log"
                for line in log.read_text().splitlines() if log.exists() else []:
                    if line.startswith("VB "):
                        rec.update({x: float(v) for x, v in json.loads(line[3:]).items() if x in VB_DIMS})
            got[arm][k] = rec
    out = {"n": len(keys), "dims": {}, "missing": sum(len(VB_DIMS) - len(r) for a in ARMS for r in got[a].values())}
    for dim in VB_DIMS:
        both = [k for k in keys if dim in got["euler"][k] and dim in got["lcm"][k]]
        if both:
            e, l = mean(got["euler"][k][dim] for k in both), mean(got["lcm"][k][dim] for k in both)
            out["dims"][dim] = {"euler": e, "lcm": l, "diff": l - e, "n": len(both)}
    done = out["missing"] == 0 and len(keys) > 0
    out["worse"] = [d for d, v in out["dims"].items() if v["diff"] < -0.005]
    out["ok"] = (not out["worse"]) if done else (False if out["worse"] else None)
    return out


# ---------------------------------------------------------------- C3: audio
def served_module(R):
    git = lambda *a: subprocess.run(
        ["git", "-C", SULPHUR, *a], capture_output=True, text=True, check=True
    ).stdout  # noqa: E731
    src = git("show", "HEAD:ltx_server/audio_limit.py")
    copy = R / "sulphur_export" / "audio_limit.py"
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_text(src)
    spec = importlib.util.spec_from_file_location("sulphur_audio_limit", copy)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, dict(
        head=git("rev-parse", "--short=12", "HEAD").strip(), sha256=hashlib.sha256(src.encode()).hexdigest()
    )


def audio(model, fw):
    import numpy as np

    sys.path.insert(0, str(P / "t863"))
    from audio863 import RATE, measure_wave

    R = POST / "audio"
    (R / "mp4").mkdir(parents=True, exist_ok=True)
    (R / "tmp").mkdir(parents=True, exist_ok=True)
    mod, source = served_module(R)
    src = {r["clip"]: r["src"] for r in rows(DEST / "floor.jsonl")}
    cases = json.loads((HERE / "cases.json").read_text())
    f = R / f"{model}-{fw}f.json"
    got = load(f, {}).get("clips", {})
    FF = ["ffmpeg", "-y", "-loglevel", "error", "-threads", "1"]
    scalars = ("lufs", "lra", "peak", "sample_peak", "rms", "clipped", "range_db", "crest_db", "events", "flatness")

    def slim(m):
        out = {k: m[k] for k in scalars}
        out.update(floor=m["pct"]["10"], silent=float((np.array(m["env"]) < -60.0).mean()))
        return out

    def flags(m, raw_clipped):
        return (["CLIPS"] if m["peak"] > -0.1 or raw_clipped > 1e-4 else []) + (
            ["NEAR SILENT"] if m["lufs"] < -40.0 or m["silent"] > 0.5 else []
        )

    try:
        from speech863 import Asr, score, script, wave16k

        asr = Asr()
    except Exception as e:  # the transcriber is not there: speech is then not judged, said so
        asr, why = None, f"{type(e).__name__}: {e}"
    left = int(os.environ.get("T1039_MAX", "1000"))
    for arm in ARMS:
        for (case, seed), c in sorted(clips(model, fw, arm).items()):
            if c.stem in got or c.stem not in src:
                continue
            if left == 0:
                print("MORE")
                return
            left -= 1
            stem = src[c.stem][:-4]
            rates = {r.get("sampling_rate") for r in rows(Path(stem).parent / "results.jsonl")} - {None}
            if rates != {RATE}:
                raise SystemExit(f"{c.stem}: sampling rates {rates}, the measures assume {RATE}")
            x = np.load(stem + ".audio.npy").astype(np.float32)
            x = x.reshape(-1, x.shape[-1])[:2]
            bad = int((~np.isfinite(x)).sum())
            raw = slim(measure_wave(x.astype(np.float64), stem + ".mp4", stem))
            a = mod.lift(x, RATE, EROS_LEVEL_DB)
            b = mod.limit(a, RATE)
            pcm = np.ascontiguousarray((np.clip(b, -1.0, 1.0).T * 32767.0).astype("<i2")).tobytes()
            m4a, mp4 = R / "tmp" / f"{c.stem}.m4a", R / "mp4" / f"{c.stem}.mp4"
            subprocess.run(
                FF
                + [
                    "-f",
                    "s16le",
                    "-ar",
                    str(RATE),
                    "-ac",
                    str(x.shape[0]),
                    "-i",
                    "pipe:0",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-ac",
                    "2",
                    str(m4a),
                ],
                input=pcm,
                check=True,
            )
            subprocess.run(
                FF
                + [
                    "-i",
                    stem + ".mp4",
                    "-i",
                    str(m4a),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(mp4),
                ],
                check=True,
            )
            m4a.unlink()
            pcm2 = subprocess.run(
                FF + ["-i", str(mp4), "-vn", "-f", "f32le", "-ac", "2", "-ar", str(RATE), "pipe:1"],
                capture_output=True,
                check=True,
            ).stdout
            y = np.frombuffer(pcm2, dtype="<f4").reshape(-1, 2).T.astype(np.float64)
            ex = slim(measure_wave(y, str(mp4), str(mp4)[:-4]))
            fl = (
                flags(ex, raw["clipped"])
                + [f"raw {x}" for x in flags(raw, raw["clipped"]) if x != "CLIPS"]
                + (["NON-FINITE"] if bad else [])
            )
            rec = dict(arm=arm, case=case, seed=seed, raw=raw, export=ex, flags=fl)
            if asr is None:
                rec["speech"] = {"error": why}
            else:
                text, _ = asr(wave16k(mp4))
                rec["speech"] = dict(text=text, **score(text, script(cases[case]["video_prompt"])))
            got[c.stem] = rec
            f.write_text(
                json.dumps(dict(cell=f"{model}-{fw}f", target=EROS_LEVEL_DB, source=source, clips=got), indent=1)
            )
            sp = rec["speech"]
            print(
                c.stem,
                f"exported {ex['lufs']:.1f} LUFS, LRA {ex['lra']:.1f}, crest {ex['crest_db']:.1f} dB, flags {fl},",
                f"words {sp.get('hits')}/{sp.get('script_words')}",
                flush=True,
            )


def audio_rule(model, fw):
    def arm(a, n):
        d = load(POST / "audio" / f"{model}-{n}f.json", {}).get("clips", {})
        return {(r["case"], r["seed"]): r for r in d.values() if r["arm"] == a}

    eu, lc, eu8 = arm("euler", fw), arm("lcm", fw), arm("euler", 8)
    keys = sorted(set(eu) & set(lc))
    if not keys:
        return {"n": 0, "ok": None}
    said = lambda r: (
        r["speech"]["hits"] / r["speech"]["script_words"] if r["speech"].get("script_words") else None
    )  # noqa: E731
    spread = {k: seed_spread({key: r["export"][k] for key, r in eu8.items()}) for k in ("lra", "crest_db")}
    speech = all(said(r) is not None for r in (*eu.values(), *lc.values(), *eu8.values()))
    spread["speech"] = seed_spread({key: said(r) for key, r in eu8.items()}) if speech else None
    names = lambda r: {f for f in FLAGS if any(f in x for x in r["flags"])}  # noqa: E731
    new = {
        f"ex{c}_s{s}": sorted(names(lc[c, s]) - names(eu[c, s])) for c, s in keys if names(lc[c, s]) - names(eu[c, s])
    }
    m = lambda d, k: mean(d[key]["export"][k] for key in keys)  # noqa: E731
    out = {
        "n": len(keys),
        "spread": spread,
        "new_flags": new,
        "flags_euler": {f"ex{c}_s{s}": eu[c, s]["flags"] for c, s in keys if eu[c, s]["flags"]},
        "lufs": [m(eu, "lufs"), m(lc, "lufs")],
        "lra": [m(eu, "lra"), m(lc, "lra")],
        "crest_db": [m(eu, "crest_db"), m(lc, "crest_db")],
        "speech": [mean(said(eu[k]) for k in keys), mean(said(lc[k]) for k in keys)] if speech else None,
    }
    worse = []
    if new:
        worse.append("a new flag")
    if abs(out["lufs"][1] - out["lufs"][0]) > 1.0:
        worse.append("mean loudness over 1 LU from Euler's")
    for k, label in (("lra", "loudness range"), ("crest_db", "crest factor")):
        if spread[k] is not None and out[k][1] < out[k][0] - spread[k]:
            worse.append(f"{label} under Euler's by more than its seed spread")
    if speech and spread["speech"] is not None and out["speech"][1] < out["speech"][0] - spread["speech"]:
        worse.append("fewer spoken words recognised")
    out.update(worse=worse, ok=not worse if spread["lra"] is not None else None)
    return out


# ---------------------------------------------------------------- C4: background tool
def bg(model, fw, kind="sampler"):
    a, b = ("euler", "lcm") if kind == "sampler" else ("lcm", "lcm-sol")
    d = POST / "bg"
    d.mkdir(parents=True, exist_ok=True)
    cell = f"{model}-{fw}f-{kind}"
    A, B = clips(model, fw, a), clips(model, fw, b)
    have = {r["label"] for r in rows(d / f"{cell}.jsonl")}
    todo = [k for k in sorted(set(A) & set(B)) if f"ex{k[0]}_s{k[1]}" not in have]
    now = todo[: int(os.environ.get("T1039_MAX", "1000"))]
    (d / f"{cell}.pairs").write_text("".join(f"ex{c}_s{s} {A[c, s]} {B[c, s]}\n" for c, s in now))
    if not now:
        print(json.dumps(bg_rule(model, fw, kind)))
        return
    subprocess.run(
        [
            sys.executable,
            str(P / "t990" / "bgstab.py"),
            "--pairs",
            str(d / f"{cell}.pairs"),
            "--out",
            str(d / f"{cell}.jsonl"),
            "--viz",
            str(d / f"viz-{cell}"),
            "--cell",
            cell,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    print("MORE" if len(todo) > len(now) else json.dumps(bg_rule(model, fw, kind)))


def bg_rule(model, fw, kind="sampler"):
    """The tool's own rule (its TOOL file): a pair counts when both cameras move 0.5 px a frame or more and within 3x
    of each other; outside = ratio_own - 1 over twice the base arm's seed-to-seed SD/mean, or the arm keeps under 0.7
    of the base's static_frac (base 0.15 or more)."""
    rs = [r for r in rows(POST / "bg" / f"{model}-{fw}f-{kind}.jsonl") if r.get("valid") and "ratio_own" in r]
    all_rows = rows(POST / "bg" / f"{model}-{fw}f-{kind}.jsonl")
    if not all_rows:
        return {"n": 0, "outside": None}
    counts = lambda r: min(r["dense"]["cam_px"], r["arm"]["own"]["cam_px"]) >= 0.5 and max(
        r["dense"]["cam_px"], r["arm"]["own"]["cam_px"]
    ) <= 3 * min(
        r["dense"]["cam_px"], r["arm"]["own"]["cam_px"]
    )  # noqa: E731
    base8 = [r for r in rows(POST / "bg" / f"{model}-8f-{kind}.jsonl") if r.get("valid")]
    cv = []
    for case in ("1", "2", "3", "4"):
        v = [r["dense"]["swim_mean"] for r in base8 if r["label"].startswith(f"ex{case}_")]
        if len(v) > 1 and mean(v) > 0:
            cv.append(statistics.stdev(v) / mean(v))
    thr = 2 * mean(cv) if cv else 0.3
    cnt = [r for r in rs if counts(r)]
    out = {
        "n": len(all_rows),
        "valid": len(rs),
        "counting": len(cnt),
        "threshold": thr,
        "threshold_from": (
            "twice the base arm's seed-to-seed SD/mean of swim_mean, mean over cases"
            if cv
            else "0.3 (no seed spread here)"
        ),
        "ratio_own_all": mean(r["ratio_own"] for r in rs),
        "ratio_own_max": max((r["ratio_own"] for r in rs), default=None),
        "swim_base": mean(r["dense"]["swim_mean"] for r in rs),
        "swim_arm_own": mean(r["arm"]["own"]["swim_mean"] for r in rs),
        "cam_base": mean(r["dense"]["cam_px"] for r in rs),
        "static_ratio": mean(
            r["arm"]["static_frac"] / r["dense"]["static_frac"] for r in rs if r["dense"]["static_frac"] >= 0.15
        ),
        "pairs": {
            r["label"]: [r["dense"]["swim_mean"], r["arm"]["own"]["swim_mean"], r["ratio_own"], r["dense"]["cam_px"]]
            for r in rs
        },
    }
    if cnt:
        ro = mean(r["ratio_own"] for r in cnt)
        st = mean(r["arm"]["static_frac"] / r["dense"]["static_frac"] for r in cnt if r["dense"]["static_frac"] >= 0.15)
        out.update(ratio_own_counting=ro, outside=bool(ro - 1 > thr or (st is not None and st < 0.7)))
    else:
        out.update(
            outside=False,
            note="no pair counts by the tool's rule (still camera: under 0.5 px a frame); the ratios are given for all pairs",
        )
        out["would_be_outside_on_all_pairs"] = bool(
            rs and (out["ratio_own_all"] - 1 > thr or (out["static_ratio"] is not None and out["static_ratio"] < 0.7))
        )
    return out


# ---------------------------------------------------------------- times
def times_rule(model, fw):
    t = load(DEST / "times.json", {})
    out = {}
    for arm in ARMS:
        rs = [t[c.stem] for c in clips(model, fw, arm).values() if c.stem in t and t[c.stem].get("step_s")]
        if not rs:
            continue
        steady = statistics.median(statistics.median(r["step_s"][1:]) for r in rs)
        after = mean(r["render_s"] - r["to_denoise_s"] - sum(r["step_s"]) for r in rs)
        sec = {
            k: mean(r["sections_s"].get(k, 0.0) for r in rs) for k in sorted({k for r in rs for k in r["sections_s"]})
        }
        out[arm] = {
            "n": len(rs),
            "render_s": mean(r["render_s"] for r in rs),
            "before_denoise_s": mean(r["to_denoise_s"] for r in rs),
            "forward_s": steady,
            "forwards_s": steady * fw,
            "setup_s": mean(r["step_s"][0] for r in rs) - steady,
            "step_jitter_s": mean(sum(r["step_s"][1:]) for r in rs) - steady * (fw - 1),
            "after_denoise_s": after,
            "sections_s": sec,
            "export_s": mean(r.get("export_s") or 0.0 for r in rs),
        }
        o = out[arm]
        o["sum_s"] = o["before_denoise_s"] + o["forwards_s"] + o["setup_s"] + o["step_jitter_s"] + o["after_denoise_s"]
    return out


# ---------------------------------------------------------------- the verdict
def rule(model, fw):
    fw = int(fw)
    A, B, V, AU, BG, T = (
        floor_rule(model, fw),
        logo_rule(model, fw),
        vb_rule(model, fw),
        audio_rule(model, fw),
        bg_rule(model, fw),
        times_rule(model, fw),
    )
    yn = lambda v: {True: "yes", False: "no", None: "open"}[v]  # noqa: E731
    f3 = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    both = None if A["better"] is None or B["better"] is None else bool(A["better"] and B["better"])
    if A["better"] is False or B["better"] is False:
        both = False
    L = [
        f"{model} file, {fw} forwards, text, 10 s 1344x768, dense, same noise per pair; lower is better for floor25 and flicker."
    ]
    L.append(
        f"A floor25: Euler mean {f3(A['mean_euler'])}, LCM {f3(A['mean_lcm'])} over {A['n']} pairs; LCM lower in {A['lower']} of {A['n']}; "
        f"S {f3(A['S'])} ({A['S_from']}); per case Euler/LCM: "
        + ", ".join(f"case {c} {f3(e)}/{f3(l)}" for c, (e, l) in A["per_case"].items())
        + (
            f"; A1 {yn(A['A1'])}, A2 {yn(A['A2'])} (gain {f3(A['gain'])}), A3 {yn(A['A3'])} ({A['cases_below']} of 4 cases below by over S)"
            if A.get("kind") == "12 pairs"
            else ""
        )
        + (f"; one seed: gain {f3(A['gain'])} against the needed {f3(A['need'])}" if "need" in A else "")
        + f". floor25 better: {yn(A['better'])}"
        + (f" ({A['why']})" if A.get("why") else "")
    )
    L.append(
        "B door logo flicker (case 1): Euler "
        + ", ".join(f"s{s} {f3(v)}" for s, v in B["euler"].items() if v is not None)
        + "; LCM "
        + ", ".join(f"s{s} {f3(v)}" for s, v in B["lcm"].items() if v is not None)
        + f"; L {f3(B['L'])}. Logo better: {yn(B['better'])}"
        + (f" ({B['why']})" if B.get("why") else "")
        + (
            "; box checked on a still of each clip by the AI"
            if B["checked"]
            else "; BOX NOT YET CHECKED on the stills: these are the fixed box's numbers"
        )
    )
    L.append(f"Better on both: {yn(both)}.")
    if VBENCH_NOT_RUN:
        L.append("C2 VBench: " + VBENCH_NOT_RUN)
    elif V["dims"]:
        L.append(
            f"C2 VBench ({V['n']} pairs, {V['missing']} scores missing): "
            + ", ".join(f"{d} {v['euler']:.4f}/{v['lcm']:.4f} ({v['diff']:+.4f})" for d, v in V["dims"].items())
            + f". Not worse than -0.005: {yn(V['ok'])}"
        )
    else:
        L.append("C2 VBench: open (no scores yet)")
    if AU["n"]:
        L.append(
            f"C3 audio after the served export ({AU['n']} pairs), Euler/LCM: loudness {AU['lufs'][0]:.1f}/{AU['lufs'][1]:.1f} LUFS, range {AU['lra'][0]:.1f}/{AU['lra'][1]:.1f} LU, "
            f"crest {AU['crest_db'][0]:.1f}/{AU['crest_db'][1]:.1f} dB"
            + (
                f", spoken words heard {AU['speech'][0]:.2f}/{AU['speech'][1]:.2f}"
                if AU["speech"]
                else ", speech not transcribed"
            )
            + f"; new flags {AU['new_flags'] or 'none'}. Audio not worse: {yn(AU['ok'])}"
            + (f" ({'; '.join(AU['worse'])})" if AU["worse"] else "")
        )
    else:
        L.append("C3 audio: open")
    if BG["n"]:
        L.append(
            f"C4 background tool, LCM against Euler ({BG['valid']} of {BG['n']} pairs valid, {BG['counting']} count by its rule): swim Euler {f3(BG['swim_base'])}, LCM {f3(BG['swim_arm_own'])} px a frame, "
            f"ratio {f3(BG['ratio_own_all'])} (worst pair {f3(BG['ratio_own_max'])}), camera {f3(BG['cam_base'])} px a frame, line 1 + {f3(BG['threshold'])}. Outside: {yn(BG['outside'])}"
            + (f" ({BG['note']})" if BG.get("note") else "")
        )
    else:
        L.append("C4 background tool: open")
    if "euler" in T and "lcm" in T:
        e, l = T["euler"], T["lcm"]
        L.append(
            f"Render seconds a clip: Euler {e['render_s']:.2f}, LCM {l['render_s']:.2f} (+{l['render_s'] - e['render_s']:.2f}); a forward {e['forward_s']:.3f} against {l['forward_s']:.3f} s; "
            f"set-up {e['setup_s']:.2f}/{l['setup_s']:.2f} s. LCM's parts: before the first forward {l['before_denoise_s']:.2f} + {fw} forwards {l['forwards_s']:.2f} + set-up {l['setup_s']:.2f} + step jitter {l['step_jitter_s']:.2f} "
            f"+ after the last forward {l['after_denoise_s']:.2f} = {l['sum_s']:.2f} of {l['render_s']:.2f} s (residue {l['render_s'] - l['sum_s']:.2f}); the file export is {l['export_s']:.2f} s on top."
        )
    stops = {
        "C2": None if VBENCH_NOT_RUN else V["ok"],
        "C3": AU["ok"],
        "C4": None if BG["outside"] is None else not BG["outside"],
    }
    res = dict(
        cell=f"{model}-{fw}f",
        better_on_both=both,
        floor=A,
        logo=B,
        vbench=V,
        audio=AU,
        background=BG,
        times=T,
        stops_pass=stops,
        text=L,
    )
    (DEST / f"verdict_{model}-{fw}f.json").write_text(json.dumps(res, indent=1) + "\n")
    (DEST / f"verdict_{model}-{fw}f.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print("TABLE: " + " | ".join(L[1:4] + L[-1:]))


# ---------------------------------------------------------------- the page
def page():
    import html

    fl = {r["clip"]: r for r in rows(DEST / "floor.jsonl")}
    t = load(DEST / "times.json", {})
    out = [
        "<!doctype html><meta charset=utf-8><title>LCM against Euler, 10Eros-Max v1 Turbo and Mystic 0.25</title>",
        "<style>body{font:14px sans-serif;margin:16px;max-width:1500px}video{width:49%}pre{white-space:pre-wrap;background:#f4f4f4;padding:8px}img{max-width:100%}</style>",
        "<h1>LCM against Euler (task 1039)</h1>",
    ]
    for name in ("LCM.txt", "RULES.txt"):
        if (DEST / name).exists():
            out.append(f"<h2>{name}</h2><pre>{html.escape((DEST / name).read_text())}</pre>")
    for model in ("v1t", "mystic"):
        for fw in (8, 6):
            eu, lc = clips(model, fw, "euler"), clips(model, fw, "lcm")
            keys = sorted(set(eu) & set(lc), key=lambda k: (k[1], k[0]))
            if not keys:
                continue
            out.append(f"<h2>{model} file, {fw} forwards</h2>")
            v = DEST / f"verdict_{model}-{fw}f.txt"
            if v.exists():
                out.append(f"<pre>{html.escape(v.read_text())}</pre>")
            for img in (
                sorted((DEST / "logo").glob(f"crop_{model}-{fw}f_*.jpg"))
                + sorted((DEST / "logo").glob(f"crop_moved_{model}-*-{fw}f_*.jpg"))
                + sorted((DEST / "logo").glob(f"stills_{model}-{fw}f_*.jpg"))
            ):
                out.append(f"<p>{img.name}<br><img src='logo/{img.name}' loading=lazy></p>")
            for case, seed in keys:
                e, l = eu[case, seed].stem, lc[case, seed].stem
                cap = lambda s, n: (
                    f"{n}: floor25 {fl[s]['floor25']:.3f}, {t.get(s, {}).get('render_s', '-')} s" if s in fl else n
                )  # noqa: E731
                out.append(
                    f"<h3>case {case}, seed {seed}</h3><p>left {cap(e, 'Euler')} | right {cap(l, 'LCM')}</p>"
                    f"<video controls preload=none src='{e}.mp4'></video> <video controls preload=none src='{l}.mp4'></video>"
                )
                sol = DEST / f"{model}-lcm-sol-{fw}f_ex{case}_s{seed}.mp4"
                if sol.exists():
                    out.append(
                        f"<p>{cap(sol.stem, 'LCM with Sol')}</p><video controls preload=none src='{sol.name}'></video>"
                    )
    (DEST / "index.html").write_text("\n".join(out) + "\n")
    print(DEST / "index.html")


if __name__ == "__main__":
    stage, args = sys.argv[1], sys.argv[2:]
    if len(args) > 1:
        args[1] = int(args[1])
    {"stills": stills, "logo": logo, "vblist": vblist, "audio": audio, "bg": bg, "rule": rule, "page": page}[stage](
        *args
    )
