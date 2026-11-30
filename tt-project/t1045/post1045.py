#!/usr/bin/env python3
"""t1045: the mechanical part of the same-resolution refine result (from t1037's post1037.py). CPU only; run it as
`tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python post1045.py <stage>`.
  numbers  copy the clips (with sound) into the result folder; measure every clip of ours and the chat agent's
           reference clips of the same cases (read in place) with the chat agent's shimmer.py and shimser.py (read in
           place, nothing written beside them): shimmer.jsonl; the reference clips' encode (ffprobe and the x264
           settings line in the stream); the sound of our clips; times.json; bg-pairs.txt for bgstab.py.
           Prints a `ROWS: ...` line (the chain's note).
  pairs    one side-by-side mp4 per cell (control left, arm right, the centre 640x768 of each at 1:1, labelled).
  stills   the look sheets of RULES.txt: per case the two border pairs with the highest sh in the 8-forward Euler
           control's series; frames i and i+1 of control and arm, centre 672x384 at 1:1, and |difference| x8.
  page     index.html and, last, REFINE.txt from shimmer.jsonl, times.json, bg/rows.jsonl and looks.json (the AI's
           look at the sheets, written by the worker).
A stage skips what is on disk, so a rerun resumes.
"""
import html, importlib.util, json, os, re, shutil, statistics, subprocess, sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True  # the tools are imported from the chat agent's folder: nothing is written there
HERE = Path(__file__).resolve().parent
if (HERE / "shim" / "ffmpeg").exists():  # every ffmpeg started below (the tools' too) decodes with one thread
    os.environ["PATH"] = f"{HERE / 'shim'}:{os.environ['PATH']}"
SHA = "4dd5215c522c"
DATA = Path("/home/smarton/fasth3/data/t1045")
OUT = DATA / "out" / SHA
DEST = Path("/home/smarton/fasth3/private/dense-parity-v1t/refine-same-res")
TOOLS = Path("/home/smarton/chat-run")
CASES = json.loads((HERE / "cases.json").read_text())
BORDER = (0, 4, 8, 12, 16)
TARGET_S = 3.7
ARMS = [(n, s) for n in (8, 6) for s in ("euler", "lcm")]
REFS = ("chili", "h3", "turbo8e", "mystic8e", "turbo4")
REF_LABEL = {"chili": "Chili", "h3": "full H3", "turbo8e": "Turbo 8 (served)", "mystic8e": "Mystic 8", "turbo4": "Turbo 4"}
PRIOR_ALLEY = {"euler": 0.143, "lcm": 0.133}  # #1036, alley seed 6, 8 forwards
CHAT_C4_T8 = {"shimmer": 0.016, "shimmer_p90": 0.040}


def ff(*args, **kw):
    return subprocess.run(["nice", "-n", "15", "ffmpeg", "-v", "error", "-y", *args], check=True, **kw)


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def records():
    return {r["name"]: r for r in rows(OUT / "results.jsonl") if "error" not in r and not r.get("warm_up")}


def cells():
    """cell name -> (case, forwards, sampler, control clip name, arm clip name)."""
    return {f"{c}-{n}p3-{s}": (c, n, s, f"{c}-{n}f-{s}", f"{c}-{n}p3-{s}") for c in CASES for n, s in ARMS}


def tool(name):
    argv, sys.argv = sys.argv, [str(TOOLS / name)]  # its command-line loop sees no clip
    spec = importlib.util.spec_from_file_location(f"t1045_{name[:-3]}", TOOLS / name)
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
    blob = Path(path).read_bytes()
    m = re.search(rb"x264 - core (\d+)[^\x00]*?options: ([^\x00]*)", blob)
    out = {k: s.get(k) for k in ("codec_name", "profile", "pix_fmt", "width", "height", "r_frame_rate", "nb_frames", "bit_rate")}
    if m:
        opts = dict(kv.split("=", 1) for kv in m.group(2).decode("ascii", "replace").split() if "=" in kv)
        out["x264_core"] = int(m.group(1))
        out["x264"] = {k: opts.get(k) for k in ("rc", "crf", "me", "subme", "ref", "bframes", "cabac", "rc_lookahead", "trellis", "deblock", "threads", "sliced_threads", "mbtree", "aq") if k in opts}
    else:
        out["x264"] = None
    return out


def sound(path):
    """Integrated loudness and true peak (ffmpeg ebur128), the share of 16-bit samples at full scale."""
    p = subprocess.run(["nice", "-n", "15", "ffmpeg", "-v", "info", "-nostats", "-i", str(path), "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True)
    tail = p.stderr[p.stderr.rfind("Summary:"):]
    i = re.search(r"I:\s+(-?[\d.]+) LUFS", tail)
    lra = re.search(r"LRA:\s+(-?[\d.]+) LU", tail)
    pk = re.search(r"Peak:\s+(-?[\d.]+|-?inf) dBFS", tail)
    raw = subprocess.run(["nice", "-n", "15", "ffmpeg", "-v", "error", "-i", str(path), "-vn", "-f", "s16le", "-acodec", "pcm_s16le", "-"],
                         capture_output=True).stdout
    x = np.frombuffer(raw, dtype=np.int16)
    return {"lufs": float(i.group(1)) if i else None, "lra": float(lra.group(1)) if lra else None,
            "true_peak_dbfs": (float(pk.group(1)) if pk and "inf" not in pk.group(1) else None),
            "full_scale_share": round(float((np.abs(x.astype(np.int32)) >= 32767).mean()), 6) if x.size else None,
            "samples": int(x.size)}


def timing(r):
    """Parts of one request's render seconds; they add up to render_s (reconcile)."""
    steps, sec = r["step_s"], r["sections_s"]
    steady = statistics.median(steps[1:])
    wrote = next((x for x in r.get("log", []) if "adaLN tables" in x), "")
    vae = [x for x in r.get("log", []) if "VAE decode profile" in x or "device (dispatch)" in x or "blend  " in x]
    t = dict(render_s=r["render_s"], forwards=len(steps), steady_forward_s=round(steady, 3),
             forwards_s=round(steady * len(steps), 3), setup_s=round(steps[0] - steady, 3),
             step_jitter_s=round(sum(steps) - steps[0] - steady * (len(steps) - 1), 3),
             denoise_other_s=round(sec.get("denoising", 0.0) - sum(steps), 3), encoder_s=sec.get("encoder", 0.0),
             audio_s=sec.get("audio", 0.0), vae_s=sec.get("vae", 0.0),
             other_sections_s=round(sum(v for k, v in sec.items() if k not in ("denoising", "encoder", "audio", "vae")), 3),
             residue_s=round(r["render_s"] - sum(sec.values()), 3), renoise_s=r.get("renoise_s"),
             export_s=r.get("export_s"), table_write="wrote" in wrote, adaln=wrote, vae_log=vae[:6], sections_s=sec,
             video_sigmas=r.get("video_sigmas"), audio_sigmas=r.get("audio_sigmas"), host=r.get("host"), job=r.get("job"))
    parts = (t["forwards_s"] + t["setup_s"] + t["step_jitter_s"] + t["denoise_other_s"] + t["encoder_s"] + t["audio_s"]
             + t["vae_s"] + t["other_sections_s"] + t["residue_s"])
    t["reconcile_gap_s"] = round(r["render_s"] - parts, 3)
    return t


def times(res):
    """times.json: every clip's parts, and per cell the arm's render seconds as one request (first pass, re-noise,
    refine forwards, one decode, export), built from the control's and the refine's measured parts."""
    out = {"target_s": TARGET_S, "clips": {n: timing(r) for n, r in res.items()}, "cells": {}}
    for cell, (case, n, s, ctl, arm) in cells().items():
        if ctl not in res or arm not in res:
            continue
        c, a = out["clips"][ctl], out["clips"][arm]
        refine = a["sections_s"].get("denoising", 0.0)
        one = round(c["render_s"] + (a["renoise_s"] or 0.0) + refine, 3)
        out["cells"][cell] = {
            "control_render_s": c["render_s"], "control_export_s": c["export_s"],
            "first_pass_denoise_s": c["sections_s"].get("denoising"), "renoise_s": a["renoise_s"],
            "refine_denoise_s": round(refine, 3), "refine_setup_s": a["setup_s"], "refine_steady_forward_s": a["steady_forward_s"],
            "encoder_s": c["encoder_s"], "audio_decode_s": c["audio_s"], "vae_decode_s": a["vae_s"], "export_s": a["export_s"],
            "arm_render_s": one, "added_s": round(one - c["render_s"], 3),
            "as_run_two_requests_s": round(c["render_s"] + a["render_s"], 3),
            "gap_to_target_control_s": round(c["render_s"] - TARGET_S, 3), "gap_to_target_arm_s": round(one - TARGET_S, 3),
            "how": "arm_render_s = the control's whole request + the re-noise + the refine request's denoise section "
                   "(its set-up and 3 forwards): one text encode, one audio decode, one VAE decode; export beside it",
        }
    return out


def clip_list():
    mine = [(p.stem, p, "t1045", next((c for c in CASES if p.stem.startswith(c + "-")), None)) for p in sorted(DEST.glob("*.mp4"))]
    refs = [(f"{tag}-{case}", Path(path), "reference", case) for case, c in CASES.items() for tag, path in c.get("refs", {}).items()]
    return mine + refs


def order(todo):
    """Our clips a group (case, forwards) at a time: control Euler, arm Euler, control LCM, arm LCM; c4 with 8 forwards
    first (the controls check needs it). The reference clips come first: they are the yardstick."""
    rank = {}
    for ci, case in enumerate(("c4", "c1", "alley")):
        for ni, n in enumerate((8, 6)):
            for si, s in enumerate(("euler", "lcm")):
                rank[f"{case}-{n}f-{s}"] = (1, ci, ni, si, 0)
                rank[f"{case}-{n}p3-{s}"] = (1, ci, ni, si, 1)
    return sorted(todo, key=lambda c: (0,) if c[2] == "reference" else rank.get(c[0], (2, c[0])))


def now():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%H:%M PST")


def note(text):
    """A `ttp note` from the chain (the worker may be away); a failure only goes to the log."""
    try:
        r = subprocess.run([str(HERE.parent / "harness" / "bin" / "ttp"), "note", text], capture_output=True, text=True, timeout=120)
        print("note sent" if r.returncode == 0 else f"note failed rc={r.returncode}: {r.stderr[-200:]}", "|", text, flush=True)
    except Exception as e:  # noqa: BLE001
        print("note failed:", e, "|", text, flush=True)


def sg(x):
    return "-" if x is None else f"{x:+.1f}%"


def cell_line(cell, d):
    c, a, tm = d["control"], d["arm"], d.get("times") or {}
    s = (f"{cell}: control -> arm: median {fmt(c['shimmer'])} -> {fmt(a['shimmer'])} ({sg(d['median_pct'])}), worst tenth {fmt(c['shimmer_p90'])} -> "
         f"{fmt(a['shimmer_p90'])} ({sg(d['p90_pct'])}), spike height {fmt(c['spike_height'], 4)} -> {fmt(a['spike_height'], 4)} ({sg(d['spike_pct'])}), "
         f"between spikes {fmt(c['between'], 4)} -> {fmt(a['between'], 4)}, detail {fmt(c['detail'], 2)} -> {fmt(a['detail'], 2)} ({sg(d['detail_pct'])}), "
         f"render {fmt(tm.get('control_render_s'), 2)} -> {fmt(tm.get('arm_render_s'), 2)} s; by the rule: {d['verdict']}")
    if d.get("chili"):
        s += f"; Chili, same case: {fmt(d['chili']['shimmer'])} / {fmt(d['chili']['shimmer_p90'])} / {fmt(d['chili']['spike_height'], 4)}"
        if d.get("reaches_chili"):
            s += " (arm at or below Chili on worst tenth and spike height)"
    return s


def controls_check(have):
    """The two checks of RULES.txt on the 8-forward controls, as text lines, for what is measured so far."""
    L = []
    c, r = have.get("c4-8f-euler"), have.get("turbo8e-c4")
    if c and r:
        p = pct(c["shimmer_p90"], r["shimmer_p90"])
        L.append(f"controls check: c4 seed 42, 8 forwards Euler, dense: worst tenth {fmt(c['shimmer_p90'])} against the served clip's {fmt(r['shimmer_p90'])} "
                 f"({p:+.1f}%; median {fmt(c['shimmer'])} against {fmt(r['shimmer'])}; spike height {fmt(c['spike_height'], 4)} against {fmt(r['spike_height'], 4)}): "
                 + ("within 15%" if abs(p) <= 15 else "OVER 15%: the second job with serving's switches is due"))
    for s in ("euler", "lcm"):
        c = have.get(f"alley-8f-{s}")
        if c:
            p = pct(c["shimmer"], PRIOR_ALLEY[s])
            L.append(f"controls check: alley seed 6, 8 forwards {s}: median {fmt(c['shimmer'])} against #1036's {PRIOR_ALLEY[s]:.3f} ({p:+.1f}%): "
                     + ("within 5%" if abs(p) <= 5 else "OUTSIDE 5%"))
    return L


def numbers():
    DEST.mkdir(parents=True, exist_ok=True)
    res = records()
    for name in res:
        src = OUT / f"{name}.mp4"
        if src.exists() and not (DEST / src.name).exists():
            shutil.copy2(src, DEST / (src.name + ".part"))
            (DEST / (src.name + ".part")).rename(DEST / src.name)
    (DEST / "times.json").write_text(json.dumps(times(res), indent=1) + "\n")
    have = {r["name"]: r for r in rows(DEST / "shimmer.jsonl")}
    todo = order([c for c in clip_list() if c[0] not in have and c[1].exists()])
    sent_file = DATA / "notes-sent.json"
    sent = set(json.loads(sent_file.read_text())) if sent_file.exists() else set()

    def tell(left):
        """A result note per finished group (case, forwards): its cells, once, when none of its clips is still to come."""
        j, _ = judge()
        ready = [c for c, d in j.items() if d.get("done") and c not in sent]
        for case in CASES:
            for n in (8, 6):
                group = [c for c in ready if c.startswith(f"{case}-{n}p3-")]
                if not group or any(x.startswith(f"{case}-{n}") for x in left):
                    continue
                lines = [cell_line(c, j[c]) for c in group]
                if n == 8:
                    lines += [x for x in controls_check(have) if (" c4 " in x) == (case == "c4") and (case != "c1")]
                note(f"result: t1045 same-resolution refine, {now()}: " + " || ".join(lines))
                sent.update(group)
                sent_file.write_text(json.dumps(sorted(sent)) + "\n")

    if todo:
        m1, m2 = tool("shimmer.py"), tool("shimser.py")
        from concurrent.futures import ThreadPoolExecutor

        def one(c):
            name, path, group, case = c
            a, b = m1.measure(str(path)), m2.measure(str(path))
            rec = {"name": name, "clip": str(path), "group": group, "case": case, **{k: a[k] for k in ("frames", "shimmer", "shimmer_p90", "noise_rms", "detail")},
                   **spike(b["sh"]), "encode": encode(path), "sh": b["sh"]}
            if group == "t1045":
                rec["sound"] = sound(path)
            return rec
        left = [c[0] for c in todo]
        with ThreadPoolExecutor(4) as pool:
            for rec in pool.map(one, todo):
                with (DEST / "shimmer.jsonl").open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                have[rec["name"]] = rec
                left.remove(rec["name"])
                print("measured", rec["name"], rec["shimmer"], rec["shimmer_p90"], rec["spike_height"], rec["detail"], now(), flush=True)
                if rec["group"] == "t1045":
                    tell(left)
                    if not any(x.startswith("c4-8") for x in left):
                        (DATA / "first.done").write_text(now() + "\n")
    tell([])
    if any(c.startswith("c4-8") for c in have):
        (DATA / "first.done").write_text(now() + "\n")
    lines = [f"{cell} {DEST / (ctl + '.mp4')} {DEST / (arm + '.mp4')}" for cell, (_, _, _, ctl, arm) in cells().items()
             if (DEST / f"{ctl}.mp4").exists() and (DEST / f"{arm}.mp4").exists()]
    (DEST / "bg-pairs.txt").write_text("\n".join(lines) + "\n")
    done = [c for c, v in cells().items() if v[3] in have and v[4] in have]
    print(f"ROWS: {len(have)} clips measured ({len(done)} of 12 cells with control and arm); " + "; ".join(
        f"{c} spike {have[v[3]]['spike_height']}->{have[v[4]]['spike_height']} p90 {have[v[3]]['shimmer_p90']}->{have[v[4]]['shimmer_p90']}"
        for c, v in cells().items() if c in done), flush=True)
    return len(done)


def rest():
    """After the numbers, in the chain's same call (one process at a time for the task): the look sheets, the
    side-by-side pairs, the background tool, the judged table and a first page. Each step skips what is on disk."""
    for name, fn in (("stills", stills), ("pairs", pairs)):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            print(f"{name} failed: {e!r}", flush=True)
        if name == "stills":
            (DATA / "numbers.done").write_text(now() + "\n")
    try:
        (DEST / "bg").mkdir(exist_ok=True)
        r = subprocess.run(["nice", "-n", "15", sys.executable, str(HERE.parent / "t990" / "bgstab.py"), "--pairs", str(DEST / "bg-pairs.txt"),
                            "--out", str(DEST / "bg" / "rows.jsonl")], capture_output=True, text=True)
        print("bgstab rc", r.returncode, r.stdout[-1500:], r.stderr[-1500:], flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"bgstab failed: {e!r}", flush=True)
    try:
        j, have = judge()
        (DEST / "judge.json").write_text(json.dumps(j, indent=1) + "\n")
        print("\n".join(table_text(j, have)), flush=True)
        page()
    except Exception as e:  # noqa: BLE001
        print(f"first page failed: {e!r}", flush=True)
    (DATA / "post.done").write_text(now() + "\n")


def pairs():
    (DEST / "pairs").mkdir(exist_ok=True)
    for cell, (case, n, s, ctl, arm) in cells().items():
        a, b, out = DEST / f"{ctl}.mp4", DEST / f"{arm}.mp4", DEST / "pairs" / f"{cell}_control-left_arm-right.mp4"
        if out.exists() or not (a.exists() and b.exists()):
            continue
        def text(t):
            return f"drawtext=text='{t}':x=10:y=8:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=6"
        fc = (f"[0:v]crop=640:768:352:0,{text(f'{case} control {n} forwards {s}')}[l];"
              f"[1:v]crop=640:768:352:0,{text(f'{case} arm {n}+3 {s}')}[r];[l][r]hstack=inputs=2[v]")
        ff("-i", str(a), "-threads", "1", "-i", str(b), "-filter_complex_threads", "1", "-filter_complex", fc, "-map", "[v]", "-map", "1:a?",
           "-c:v", "libx264", "-preset", "veryfast", "-threads", "2", "-crf", "14", "-pix_fmt", "yuv420p", "-c:a", "copy", str(out.with_suffix(".part.mp4")))
        out.with_suffix(".part.mp4").rename(out)
        print("pair", out, flush=True)


def grab(path, i):
    """Frames i and i+1, the centre 672x384 at 1:1, as uint8 RGB."""
    raw = subprocess.run(["nice", "-n", "15", "ffmpeg", "-v", "error", "-i", str(path), "-vf", rf"select=between(n\,{i}\,{i + 1}),crop=672:384:336:192",
                          "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(2, 384, 672, 3)


def stills():
    from PIL import Image, ImageDraw
    have = {r["name"]: r for r in rows(DEST / "shimmer.jsonl")}
    (DEST / "stills").mkdir(exist_ok=True)
    picks = {}
    for case in CASES:
        base = have.get(f"{case}-8f-euler")
        if not base or len(base["sh"]) < 242:
            continue
        border = sorted((i for i in range(len(base["sh"])) if i % 17 in BORDER), key=lambda i: -base["sh"][i])[:2]
        picks[case] = []
        for i in border:
            entry = {"pair": [i, i + 1], "sh_8f_euler_control": base["sh"][i], "cells": {}}
            for cell, (c, n, s, ctl, arm) in cells().items():
                if c != case or ctl not in have or arm not in have:
                    continue
                fa, fb = grab(DEST / f"{ctl}.mp4", i), grab(DEST / f"{arm}.mp4", i)
                tiles = []
                for f in (fa, fb):
                    d = np.clip(np.abs(f[0].astype(np.int16) - f[1].astype(np.int16)) * 8, 0, 255).astype(np.uint8)
                    tiles.append(np.concatenate([f[0], f[1], d], axis=1))
                sheet = Image.fromarray(np.concatenate(tiles, axis=0))
                draw = ImageDraw.Draw(sheet)
                for row, who in enumerate((f"control {n} forwards {s}", f"arm {n}+3 {s}")):
                    for col, what in enumerate((f"frame {i}", f"frame {i + 1}", "|difference| x8")):
                        draw.rectangle([col * 672 + 4, row * 384 + 4, col * 672 + 330, row * 384 + 20], fill=(0, 0, 0))
                        draw.text((col * 672 + 8, row * 384 + 6), f"{case} {who}: {what}", fill=(255, 255, 255))
                name = f"{cell}_pair{i}-{i + 1}.png"
                sheet.save(DEST / "stills" / name)
                entry["cells"][cell] = {"sheet": f"stills/{name}", "sh_control": have[ctl]["sh"][i] if len(have[ctl]["sh"]) > i else None,
                                        "sh_arm": have[arm]["sh"][i] if len(have[arm]["sh"]) > i else None,
                                        "mean_abs_diff_control": round(float(np.abs(fa[0].astype(np.int16) - fa[1].astype(np.int16)).mean()), 3),
                                        "mean_abs_diff_arm": round(float(np.abs(fb[0].astype(np.int16) - fb[1].astype(np.int16)).mean()), 3)}
                print("sheet", DEST / "stills" / name, flush=True)
            picks[case].append(entry)
    (DEST / "stills.json").write_text(json.dumps(picks, indent=1) + "\n")


def pct(a, b):
    return None if a is None or b in (None, 0) else round(100.0 * (a - b) / b, 1)


def judge():
    """Each cell by RULES.txt. Returns (cells dict, line-1 verdict parts)."""
    have = {r["name"]: r for r in rows(DEST / "shimmer.jsonl")}
    bg = {r.get("label") or r.get("seed") or r.get("name"): r for r in rows(DEST / "bg" / "rows.jsonl")}
    t = json.loads((DEST / "times.json").read_text()) if (DEST / "times.json").exists() else {"cells": {}, "clips": {}}
    out = {}
    for cell, (case, n, s, ctl, arm) in cells().items():
        c, a = have.get(ctl), have.get(arm)
        if not c or not a:
            out[cell] = {"done": False}
            continue
        d = {"done": True, "case": case, "forwards": n, "sampler": s, "control": {k: c[k] for k in ("shimmer", "shimmer_p90", "spike_height", "between", "spike_p90", "detail", "noise_rms", "series_p90")},
             "arm": {k: a[k] for k in ("shimmer", "shimmer_p90", "spike_height", "between", "spike_p90", "detail", "noise_rms", "series_p90")}}
        d["spike_pct"], d["p90_pct"], d["detail_pct"] = pct(a["spike_height"], c["spike_height"]), pct(a["shimmer_p90"], c["shimmer_p90"]), pct(a["detail"], c["detail"])
        d["median_pct"], d["between_pct"] = pct(a["shimmer"], c["shimmer"]), pct(a["between"], c["between"])
        d["series_p90_pct"] = pct(a.get("series_p90"), c.get("series_p90"))
        if d["spike_pct"] is None:
            d["verdict"] = "not measured"
        else:
            lower = d["spike_pct"] < -10.0 and d["p90_pct"] < -10.0
            d["verdict"] = ("pass" if d["detail_pct"] >= -5.0 else "lower, but blurred: miss") if lower else "miss"
        chili = have.get(f"chili-{case}")
        if chili:
            d["chili"] = {k: chili[k] for k in ("shimmer", "shimmer_p90", "spike_height", "between", "detail")}
            for key, lab in (("spike_height", "spike"), ("shimmer_p90", "p90")):
                gap = c[key] - chili[key] if c[key] is not None and chili[key] is not None else None
                d[f"gap_closed_{lab}"] = None if gap is None or gap <= 0 else round((c[key] - a[key]) / gap, 2)
                d[f"no_gap_{lab}"] = gap is not None and gap <= 0
            d["reaches_chili"] = bool(a["spike_height"] is not None and a["spike_height"] <= chili["spike_height"] and a["shimmer_p90"] <= chili["shimmer_p90"])
        b = bg.get(cell)
        if b and b.get("valid"):
            ro, sf_a, sf_c = b.get("ratio_own"), b["arm"].get("static_frac"), b["dense"].get("static_frac")
            d["bg"] = {"ratio_own": ro, "ratio_mean": b.get("ratio_mean"), "static_frac_control": sf_c, "static_frac_arm": sf_a,
                       "swim_mean_control": b["dense"].get("swim_mean"), "swim_mean_arm": b["arm"].get("swim_mean"),
                       "cam_px_control": b["dense"].get("cam_px"), "cam_px_arm": b["arm"].get("cam_px"), "mask_iou": b["arm"].get("mask_iou")}
            d["bg"]["outside"] = bool((ro is not None and ro - 1 > 0.5) or (sf_a is not None and sf_c and sf_a < 0.7 * sf_c))
        elif b:
            d["bg"] = {"not_measured": b.get("why", "the tool found no valid static background")}
        if c.get("sound") and a.get("sound"):
            d["sound"] = {"control": c["sound"], "arm": a["sound"],
                          "differs": bool(c["sound"]["lufs"] is not None and a["sound"]["lufs"] is not None and abs(c["sound"]["lufs"] - a["sound"]["lufs"]) > 0.5)}
        d["times"] = t["cells"].get(cell)
        out[cell] = d
    return out, have


def fmt(x, nd=3):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def table_text(j, have):
    """The table of REFINE.txt and of the chat reply: per cell its control, the arm and the changes; then the references."""
    L = ["cell | clip | median | worst tenth | spike height | between spikes | detail | render s",
         "--- | --- | --- | --- | --- | --- | --- | ---"]
    for cell, d in j.items():
        if not d.get("done"):
            L.append(f"{cell} | not rendered | - | - | - | - | - | -")
            continue
        tm = d.get("times") or {}
        c, a = d["control"], d["arm"]
        L.append(f"{cell} | control | {fmt(c['shimmer'])} | {fmt(c['shimmer_p90'])} | {fmt(c['spike_height'], 4)} | {fmt(c['between'], 4)} | {fmt(c['detail'], 2)} | {fmt(tm.get('control_render_s'), 2)}")
        L.append(f"{cell} | arm | {fmt(a['shimmer'])} | {fmt(a['shimmer_p90'])} | {fmt(a['spike_height'], 4)} | {fmt(a['between'], 4)} | {fmt(a['detail'], 2)} | {fmt(tm.get('arm_render_s'), 2)}")
        added = "-" if tm.get("added_s") is None else f"+{tm['added_s']:.2f} s"
        L.append(f"{cell} | change, verdict | {sg(d['median_pct'])} | {sg(d['p90_pct'])} | {sg(d['spike_pct'])} | {sg(d['between_pct'])} | {sg(d['detail_pct'])} | {added}: {d['verdict']}")
    for case in CASES:
        for tag in REFS:
            r = have.get(f"{tag}-{case}")
            if r:
                L.append(f"{case} reference | {REF_LABEL[tag]} | {fmt(r['shimmer'])} | {fmt(r['shimmer_p90'])} | {fmt(r['spike_height'], 4)} | {fmt(r['between'], 4)} | {fmt(r['detail'], 2)} | -")
    return L


ARM_LABEL = {(8, "euler"): "8+3 Euler", (8, "lcm"): "8+3 LCM", (6, "euler"): "6+3 Euler", (6, "lcm"): "6+3 LCM"}
WORKFLOW = [
    "KSamplerSelect (node 18): lcm, used by both passes",
    "BasicScheduler 'Scheduler First Pass' (node 24): simple, 8 steps, denoise 1",
    "BasicScheduler 'Scheduler Second Pass' (node 102): linear_quadratic, 3 steps, denoise 0.3 = video sigmas 0.813, 0.618, 0.347, 0",
    "MiniMaxH3SigmaShift (node 38): video shift 12, audio shift 3 (audio sigmas of the second pass 0.521, 0.288, 0.117, 0)",
    "RandomNoise (node 31 in the subgraph 'Starting-image two-pass generation'): one node, seed 'randomize', wired to the noise input of both SamplerCustomAdvanced nodes (21 first pass, 16 second pass); the second pass adds that noise at its first sigma (ComfyUI CONST.noise_scaling: sigma x noise + (1 - sigma) x latent)",
    "SamplerCustomAdvanced (node 21, first pass) denoised_output -> LTXVSeparateAVLatent (node 35) -> video to MinimaxH3LatentUpscalerNode2D (node 26: minimax_h3_latent_upscaler_2d_conv_v1_fp16, target dimensions, sharpness 1, chunked 32) -> LTXVConcatAVLatent (node 10) with the first pass's audio latent -> SamplerCustomAdvanced (node 16, second pass): video and sound are re-noised and denoised together",
    "VAEDecodeAudio (node 14) decodes the first pass's audio latent: the second pass's sound is dropped",
    "BlockSparseAttention (node 100): vsa, 10; ModelAttentionBackend (node 37): comfy kitchen attention",
    "After decode: RTXVideoSuperResolution (node 39) x1.3 ULTRA; LokkenVideoPostProcessing (node 135): 24 fps, CRF 18, grain 0.005, preset slow",
]


def k(x):
    return "-" if x is None else f"{x * 1000:.1f}"


def page():
    esc = html.escape
    j, have = judge()
    (DEST / "judge.json").write_text(json.dumps(j, indent=1) + "\n")
    looks = json.loads((HERE / "looks.json").read_text()) if (HERE / "looks.json").exists() else {}
    t = json.loads((DEST / "times.json").read_text())
    res = records()
    picks = json.loads((DEST / "stills.json").read_text()) if (DEST / "stills.json").exists() else {}
    (DEST / "refs").mkdir(exist_ok=True)
    for case, c in CASES.items():
        for tag, path in c.get("refs", {}).items():
            if Path(path).exists() and not (DEST / "refs" / Path(path).name).exists():
                shutil.copy2(path, DEST / "refs" / Path(path).name)

    # line 1, by RULES.txt
    arm_cells = {a: [j[f"{c}-{a[0]}p3-{a[1]}"] for c in CASES] for a in ARMS}
    n_pass = sum(1 for d in j.values() if d.get("verdict") == "pass")
    n_done = sum(1 for d in j.values() if d.get("done"))
    if any(all(d.get("verdict") == "pass" for d in ds) for ds in arm_cells.values()):
        word = "yes"
    elif all(any(d.get("done") and d.get("verdict") != "pass" for d in ds) for ds in arm_cells.values()):
        word = "no"
    else:
        word = "not decided: cells are missing"

    def rng(vals, unit="%"):
        vals = [v for v in vals if v is not None]
        if not vals:
            return "-"
        lo, hi = min(vals), max(vals)
        return f"{lo:+.0f}{unit}" if round(lo) == round(hi) else f"{lo:+.0f}{unit} to {hi:+.0f}{unit}"
    per_arm = "; ".join(f"{ARM_LABEL[a]} spike height {rng([d.get('spike_pct') for d in ds])}, worst tenth {rng([d.get('p90_pct') for d in ds])}, detail {rng([d.get('detail_pct') for d in ds])}"
                        for a, ds in arm_cells.items())
    chili = []
    for case in CASES:
        ch = have.get(f"chili-{case}")
        ds = [j[f"{case}-{n}p3-{s}"] for n, s in ARMS if j[f"{case}-{n}p3-{s}"].get("done")]
        if ch and ds:
            cs, as_ = [d["control"]["spike_height"] for d in ds], [d["arm"]["spike_height"] for d in ds]
            cp, ap = [d["control"]["shimmer_p90"] for d in ds], [d["arm"]["shimmer_p90"] for d in ds]
            chili.append(f"{case} spike height x1000: Chili {k(ch['spike_height'])}, controls {k(min(cs))}-{k(max(cs))}, arms {k(min(as_))}-{k(max(as_))}; worst tenth: Chili {ch['shimmer_p90']:.3f}, controls {min(cp):.3f}-{max(cp):.3f}, arms {min(ap):.3f}-{max(ap):.3f}")
    secs = []
    for n in (8, 6):
        cs = [t["cells"][c] for c, v in cells().items() if v[1] == n and c in t["cells"]]
        if cs:
            secs.append(f"{n} forwards {statistics.median(x['control_render_s'] for x in cs):.1f} s -> {n}+3 {statistics.median(x['arm_render_s'] for x in cs):.1f} s")
    line1 = (f"same-resolution refine lowers the spike height: {word} ({n_pass} of {n_done} cells pass the rule; change against its own control, the three cases: {per_arm}; "
             f"against Chili: {'; '.join(chili) or 'not measured'}; render seconds, median of the cells: {', '.join(secs) or 'not measured'})")
    if looks.get("line1_note"):
        line1 = line1[:-1] + "; " + looks["line1_note"] + ")"
    text = [line1]

    # one line per cell
    for cell, d in j.items():
        if not d.get("done"):
            text.append(f"{cell} | not rendered: {looks.get('missing', {}).get(cell, 'see what was not done')}")
            continue
        c, a, tm = d["control"], d["arm"], d.get("times") or {}
        s = (f"{cell} | {d['verdict']} | spike height x1000 {k(c['spike_height'])} -> {k(a['spike_height'])} ({fmt(d['spike_pct'], 1)}%)"
             f" | worst tenth {c['shimmer_p90']:.3f} -> {a['shimmer_p90']:.3f} ({fmt(d['p90_pct'], 1)}%) | median {c['shimmer']:.3f} -> {a['shimmer']:.3f}"
             f" | between spikes x1000 {k(c['between'])} -> {k(a['between'])} | detail {c['detail']:.2f} -> {a['detail']:.2f} ({fmt(d['detail_pct'], 1)}%)")
        if "chili" in d:
            ch = d["chili"]
            def gap(lab):
                return "no gap: the control is already at or below Chili" if d[f"no_gap_{lab}"] else f"gap closed {fmt(d[f'gap_closed_{lab}'], 2)}"
            s += (f" | Chili: spike height x1000 {k(ch['spike_height'])} ({gap('spike')}), worst tenth {ch['shimmer_p90']:.3f} ({gap('p90')}); reaches Chili's level: {'yes' if d['reaches_chili'] else 'no'}")
        else:
            s += " | no Chili clip of this case: judged against its control only"
        if tm:
            s += (f" | render {tm['control_render_s']:.2f} s -> {tm['arm_render_s']:.2f} s (+{tm['added_s']:.2f} s: re-noise {fmt(tm['renoise_s'], 3)}, refine set-up {tm['refine_setup_s']:.2f}, 3 forwards x {tm['refine_steady_forward_s']:.2f};"
                  f" first pass denoise {fmt(tm['first_pass_denoise_s'], 2)}, text encode {fmt(tm['encoder_s'], 2)}, audio decode {fmt(tm['audio_decode_s'], 2)}, decode {fmt(tm['vae_decode_s'], 2)}; export {fmt(tm['export_s'], 2)} s beside it)")
        b = d.get("bg")
        if b and "ratio_own" in b:
            s += f" | background (bgstab.py): ratio_own {fmt(b['ratio_own'], 2)}, static share {fmt(b['static_frac_control'], 2)} -> {fmt(b['static_frac_arm'], 2)}: {'OUTSIDE the limit' if b['outside'] else 'inside'}"
        else:
            s += f" | background: not measured ({(b or {}).get('not_measured', 'tool not run')})"
        so = d.get("sound")
        if so:
            sc, sa = so["control"], so["arm"]
            kept = (res.get(f"{cell}") or {}).get("audio_kept") or {}
            s += (f" | sound: {fmt(sc['lufs'], 1)} -> {fmt(sa['lufs'], 1)} LUFS, true peak {fmt(sc['true_peak_dbfs'], 1)} -> {fmt(sa['true_peak_dbfs'], 1)} dBFS, samples at full scale {100 * (sc['full_scale_share'] or 0):.4f}% -> {100 * (sa['full_scale_share'] or 0):.4f}%"
                  f"{' (DIFFERS by over 0.5 LU)' if so['differs'] else ''}; the arm carries the first pass's sound (largest difference of the decoded waves {fmt(kept.get('max_abs_diff_vs_first_pass'), 6)})")
        s += f" | AI look at stills: {looks.get('looks', {}).get(cell, 'not looked at')}"
        text.append(s)

    # the rest of the record
    text += ["", "Table (median, worst tenth: shimmer.py; spike height, between spikes: shimser.py series, border pairs i mod 17 in 0, 4, 8, 12, 16; every clip 1344x768, 243 frames):"]
    text += table_text(j, have)
    text += ["", "Controls check (RULES.txt):"]
    for s in ("euler", "lcm"):
        r = have.get(f"alley-8f-{s}")
        if r:
            p = pct(r["shimmer"], PRIOR_ALLEY[s])
            text.append(f"alley seed 6, 8 forwards {s}: median {r['shimmer']:.3f} against #1036's {PRIOR_ALLEY[s]:.3f} ({p:+.1f}%): {'within 5%' if abs(p) <= 5 else 'OUTSIDE 5%: ' + looks.get('alley_reason', 'reason not found')}")
    r, ref = have.get("c4-8f-euler"), have.get("turbo8e-c4")
    if r and ref:
        p = pct(r["shimmer_p90"], ref["shimmer_p90"])
        text.append(f"case 4 seed 42, 8 forwards Euler: worst tenth {r['shimmer_p90']:.3f}, median {r['shimmer']:.3f}, spike height x1000 {k(r['spike_height'])} against the served clip turbo8e-slo-ex4 (my reading {ref['shimmer_p90']:.3f} / {ref['shimmer']:.3f} / {k(ref['spike_height'])}; the chat agent's 0.040 / 0.016): {p:+.1f}% on the worst tenth: "
                    + ("within 15%, no second job" if abs(p) <= 15 else "OVER 15%: " + looks.get("crosscheck", "the second job with serving's switches is reported below")))
    for name in ("c4-8f-euler-srv", "c4-8p3-euler-srv"):
        r = have.get(name)
        if r:
            text.append(f"{name} (serving's switches H3_SOL_ATTN=1, H3_SOL_TAU=1.13, H3_SOL_DENSE_STEPS=3, MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160): median {r['shimmer']:.3f}, worst tenth {r['shimmer_p90']:.3f}, spike height x1000 {k(r['spike_height'])}, between {k(r['between'])}, detail {r['detail']:.2f}")
    text += ["", "How the arms ran:",
             "Tree: ltx-rt snapshot 4dd5215c522ca005507889234727e1adc3a0d9cb (the served math), with this task's drive script beside it; model /home/sulphur/models/v1/v1t.safetensors; text to video, 243 frames, 1344x768 in both passes, dense attention (H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0), video shift 12, audio shift 3, the pipeline's own export preset.",
             "Control = the first pass decoded: 8 or 6 forwards on the simple list (8: 1, 0.988, 0.973, 0.952, 0.923, 0.878, 0.8, 0.632, 0). Arm = that finished first-pass latent (video and sound rows), re-noised with fresh noise x = (1 - s) x latent + s x noise at s = 0.813 (video) and 0.521 (sound), then 3 forwards at 1344x768 on video sigmas 0.813, 0.618, 0.347, 0 (sound 0.521, 0.288, 0.117, 0); no upscaler. The arm's sound is the first pass's; the refine pass's sound is dropped, as the workflow does.",
             "Euler arm: Euler steps in both passes. LCM arm: LCM steps in both passes (x = denoised, then fresh noise at the next sigma; the last step ends at sigma 0), a host-side switch in this task's drive script as in #1030/#1037, not a landed sampler.",
             "Seeds: first pass c4 42, c1 42, alley 6. Refine noise seed (the same for the Euler and the LCM arm of a case): c4 1042, c1 1042, alley 1006. LCM step noise: seed + 1 of the pass (43, 43, 7 in the first pass; 1043, 1043, 1007 in the refine pass).",
             "The card workflow wires ONE RandomNoise node into both passes; its second pass runs at another size, so its noise is new there. At the same size the same seed would give back the first pass's own start noise, so the refine pass here draws from a different seed, as the order says (fresh noise).",
             "", "The card refine pass, node names and values (H3_Turbo_2Pass_ErosMax_v1_simple_v4b.json, sha256 45f82f55...7c5d, read 2026-11-30):"]
    text += ["- " + w for w in WORKFLOW]
    text += ["", "Model card (huggingface.co/TenStrip/10Eros-Max, v1.0) beside what ran:",
             "card: 'Samples LCM/simple, 8-12 steps with 10% VSA sparsity or 13% SLA sparsity on all blocks with start at 0.2. Using an upscale pass like in the workflows is still optimal ... First pass MP resolution around 0.4-0.6 will produce better quality.' Shift 12 video / 3 audio.",
             "ran: simple, 8 and 6 forwards, shift 12 / 3 (as the card); LCM and Euler (card: LCM); dense attention (card: 10% VSA); first pass at 1344x768 = 1.03 MP (card: 0.4-0.6 MP) and no upscale pass (card: upscale pass) - both by the order: this arm asks what the refine steps do WITHOUT the size change; no RTX x1.3 pixel upscale, no grain, the pipeline's export preset (workflow: CRF 18, grain 0.005).",
             "", "Reference clips (the chat agent's, read in place; my readings with the same two tools are in the table). Encode as each file says:"]
    for case in CASES:
        for tag in REFS:
            r = have.get(f"{tag}-{case}")
            if r:
                e = r["encode"]
                x = e.get("x264") or {}
                text.append(f"{Path(r['clip']).name}: {e['codec_name']} {e['profile']} {e['pix_fmt']} {e['width']}x{e['height']} {e['r_frame_rate']} fps, {e['nb_frames']} frames, {int(e['bit_rate'] or 0) // 1000} kbit/s; "
                            + (f"x264 core {e['x264_core']}: " + ", ".join(f"{a}={b}" for a, b in x.items()) if x else "no x264 settings line in the stream"))
    mine = [r for r in have.values() if r["group"] == "t1045"]
    if mine:
        e = mine[0]["encode"]
        x = e.get("x264") or {}
        rates = [int(r["encode"]["bit_rate"] or 0) // 1000 for r in mine]
        text.append(f"this task's clips: {e['codec_name']} {e['profile']} {e['pix_fmt']} {e['width']}x{e['height']} {e['r_frame_rate']} fps; {min(rates)}-{max(rates)} kbit/s; "
                    + (f"x264 core {e['x264_core']}: " + ", ".join(f"{a}={b}" for a, b in x.items()) if x else "no x264 settings line in the stream"))
    if looks.get("encode_note"):
        text.append(looks["encode_note"])
    text += ["", "Render seconds, part by part (reconcile: set-up + forwards x steady forward + step jitter + rest of the denoise section + text encode + audio decode + VAE decode + other sections + residue = the request's render seconds; export is beside it):"]
    for name, c in t["clips"].items():
        text.append(f"{name}: render {c['render_s']:.2f} = set-up {c['setup_s']:.2f} + {c['forwards']} x {c['steady_forward_s']:.3f} ({c['forwards_s']:.2f}) + jitter {c['step_jitter_s']:.2f} + denoise rest {c['denoise_other_s']:.2f} + text encode {c['encoder_s']:.2f} + audio decode {c['audio_s']:.2f} + VAE decode {c['vae_s']:.2f} + other {c['other_sections_s']:.2f} + residue {c['residue_s']:.2f} (unexplained {c['reconcile_gap_s']:.3f}); export {fmt(c['export_s'], 2)}; "
                    f"AdaLN table written before the first forward: {'yes' if c['table_write'] else 'no'}; host load {(c.get('host') or {}).get('load1')}, memory available {(c.get('host') or {}).get('mem_avail_gb')} GB")
    text += ["An arm's render seconds = its control's whole request + the re-noise + the refine request's denoise section (set-up and 3 forwards): one text encode, one audio decode and one VAE decode, as one request would run. The refine pass ran as a second request from the saved first-pass latent, so the sum is built from measured parts, not timed as one request.",
             "The two warm-up clips of each job (untimed, their decodes dropped) ran before the first timed clip."]
    if looks.get("timing_note"):
        text.append(looks["timing_note"])
    cr = [x["control_render_s"] for x in t["cells"].values()]
    ar = [x["arm_render_s"] for x in t["cells"].values()]
    if cr:
        text += ["", f"Gap to the 3.7 s target for the 10 s clip: these are dense-attention look arms, not serving settings. Controls {min(cr):.1f}-{max(cr):.1f} s (gap {min(cr) - TARGET_S:.1f}-{max(cr) - TARGET_S:.1f} s); arms {min(ar):.1f}-{max(ar):.1f} s (gap {min(ar) - TARGET_S:.1f}-{max(ar) - TARGET_S:.1f} s). The refine pass adds 3 full-size forwards and their set-up; this task opens no cut."]
    text += ["", "The AI look: stills only, by an AI, not a person watching the clips. Per case the two border frame pairs with the highest series value in the 8-forward Euler control, picked by number: "
             + "; ".join(f"{case} pairs " + ", ".join(f"{p['pair'][0]}-{p['pair'][1]}" for p in ps) for case, ps in picks.items()) + ". Sheets: stills/."]
    if looks.get("look_note"):
        text.append(looks["look_note"])
    text += ["", "Not done:"] + ["- " + x for x in looks.get("not_done", ["(this is the mechanical first version of the page: the AI look and the notes are still to come)"])]

    # the page
    h = ["<!doctype html><meta charset='utf-8'><title>t1045: same-resolution refine pass</title>",
         "<style>body{font:15px/1.45 sans-serif;margin:24px;max-width:1750px}img,video{max-width:100%}td,th{border:1px solid #bbb;padding:3px 7px;vertical-align:top;text-align:right}td:first-child,td:nth-child(2){text-align:left}table{border-collapse:collapse;margin:8px 0}.pair{display:flex;gap:10px}.pair div{flex:1}</style>",
         "<h1>10Eros-Max v1.0 Turbo: a 3-step refine pass at the same 1344x768 (task 1045)</h1>", f"<p><b>{esc(line1)}</b></p>",
         "<p>Each clip plays on its own; the control (the first pass decoded) is left, the arm (first pass + 3 refine forwards) right. The side-by-side file shows the centre 640x768 of each at 1:1 in one video. Numbers come from the clips themselves, not from the side-by-side files.</p>"]
    for case in CASES:
        c = CASES[case]
        h.append(f"<h2>{esc(case)}: seed {c['seed']}</h2><p>{esc(c['video_prompt'])}</p>")
        h.append("<table><tr><th>clip</th><th>what</th><th>median</th><th>worst tenth</th><th>spike height x1000</th><th>between x1000</th><th>detail</th><th>render s</th><th>verdict</th></tr>")
        for n, s in ARMS:
            d = j[f"{case}-{n}p3-{s}"]
            if not d.get("done"):
                h.append(f"<tr><td>{case}-{n}p3-{s}</td><td>not rendered</td>" + "<td></td>" * 7 + "</tr>")
                continue
            tm = d.get("times") or {}
            for who, r, sec, v in (("control", d["control"], tm.get("control_render_s"), ""), ("arm", d["arm"], tm.get("arm_render_s"), d["verdict"])):
                nm = f"{case}-{n}f-{s}" if who == "control" else f"{case}-{n}p3-{s}"
                h.append(f"<tr><td>{nm}</td><td>{who}: {n}{' forwards' if who == 'control' else '+3'} {s}</td><td>{r['shimmer']:.3f}</td><td>{r['shimmer_p90']:.3f}</td><td>{k(r['spike_height'])}</td><td>{k(r['between'])}</td><td>{r['detail']:.2f}</td><td>{fmt(sec, 2)}</td><td>{esc(v)}</td></tr>")
        for tag in REFS:
            r = have.get(f"{tag}-{case}")
            if r:
                h.append(f"<tr><td>{esc(Path(r['clip']).name)}</td><td>reference: {REF_LABEL[tag]}</td><td>{r['shimmer']:.3f}</td><td>{r['shimmer_p90']:.3f}</td><td>{k(r['spike_height'])}</td><td>{k(r['between'])}</td><td>{r['detail']:.2f}</td><td></td><td></td></tr>")
        h.append("</table>")
        for n, s in ARMS:
            cell = f"{case}-{n}p3-{s}"
            d = j[cell]
            if not d.get("done"):
                continue
            h.append(f"<h3>{cell}: {esc(d['verdict'])}</h3><div class='pair'><div><video controls preload='none' width='100%' src='{case}-{n}f-{s}.mp4'></video><br>control: {n} forwards {s}</div>"
                     f"<div><video controls preload='none' width='100%' src='{cell}.mp4'></video><br>arm: {n}+3 {s}</div></div>")
            pair = f"pairs/{cell}_control-left_arm-right.mp4"
            if (DEST / pair).exists():
                h.append(f"<details><summary>side by side in one video (control left, arm right)</summary><video controls preload='none' width='1280' src='{pair}'></video></details>")
            h.append(f"<p>AI look at stills: {esc(looks.get('looks', {}).get(cell, 'not looked at'))}</p>")
            sheets = [p["cells"][cell]["sheet"] for p in picks.get(case, []) if cell in p["cells"]]
            if sheets:
                h.append("<details><summary>stills at the two spike frame pairs (top: control, bottom: arm; frame i, frame i+1, |difference| x8)</summary>" + "".join(f"<img src='{x}'>" for x in sheets) + "</details>")
        refs = [(tag, Path(p).name) for tag, p in c.get("refs", {}).items() if (DEST / "refs" / Path(p).name).exists()]
        if refs:
            h.append("<details><summary>reference clips of this case</summary>" + "".join(f"<p>{REF_LABEL.get(tag, tag)}<br><video controls preload='none' width='900' src='refs/{nm}'></video></p>" for tag, nm in refs) + "</details>")
    h.append("<h2>REFINE.txt</h2><pre style='white-space:pre-wrap'>" + esc("\n".join(text)) + "</pre>")
    h.append("<h2>RULES.txt (written before any clip was opened)</h2><pre style='white-space:pre-wrap'>" + esc((DEST / "RULES.txt").read_text()) + "</pre>")
    (DEST / "index.html").write_text("\n".join(h) + "\n")
    (DEST / "REFINE.txt.part").write_text("\n".join(text) + "\n")
    (DEST / "REFINE.txt.part").rename(DEST / "REFINE.txt")
    print(line1)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "page":
        page()
        sys.exit(0)
    if stage == "numbers":
        if numbers() or "--rest" in sys.argv:
            rest()
    elif stage == "refs":  # the reference clips alone (before our clips exist)
        numbers()
    elif stage == "pairs":
        pairs()
    elif stage == "stills":
        stills()
    elif stage == "judge":
        j, have = judge()
        (DEST / "judge.json").write_text(json.dumps(j, indent=1) + "\n")
        print("\n".join(table_text(j, have)))
    else:
        sys.exit("stage: numbers | pairs | stills | judge | page")
