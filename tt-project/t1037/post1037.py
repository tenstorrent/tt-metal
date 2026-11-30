#!/usr/bin/env python3
"""t1037: the mechanical part of the real two-pass result (from t1036's post1036.py). CPU only; run it as
`tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python post1037.py <stage>`.
  numbers  copy the clips (with sound) into card-workflow/real/, make seed 6's small pass at 1344x768 (the raw
           decoded frames resized with lanczos, then the pipeline's own export once), measure every 1344x768 clip
           with this folder's copy of the relayer's shimmer.py (shimmer.jsonl), frame 152 of each clip, times.json.
           Prints a `ROWS: ...` line (the chain's note). Then the crops.
  crops    the 2x crop of the seed's region (boxes.json, rules in RULES.txt) for each clip, and look sheets: the
           region of the two-pass clip beside the single pass and full H3 of the same seed where those exist
  page     index.html and, last, REAL.txt from shimmer.jsonl, times.json and looks.json (the yes/no of the AI's
           look at the crops, written by the worker)
A stage skips what is on disk, so a rerun resumes.
"""
import html, importlib.util, json, shutil, statistics, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHA = "4dd5215c522c"
DATA = Path("/home/smarton/fasth3/data/t1037")
OUT = DATA / "out" / SHA
TREE = DATA / f"tree-{SHA}"
CARD = Path("/home/smarton/fasth3/private/dense-parity-v1t/card-workflow")
DEST = CARD / "real"
SINGLE = Path("/home/smarton/fasth3/private/dense-parity-v1t/single-pass")
REF = "/home/smarton/chat-run/ref/h3-cam-ex1-t2v-10s_{seed}.mp4"  # the chat agent's full H3 renders, read only
SEEDS = {"s6": 6, "s15": 15, "s7": 7}
W, H, SW, SH = 1344, 768, 896, 512
TARGET_S = 3.7
PRESET = "pipeline export (libx264 ultrafast, crf 20, yuv420p)"
SMALL = "s6-small-pass_1344x768"


def ff(*args, **kw):
    return subprocess.run(["nice", "-n", "15", "ffmpeg", "-v", "error", "-y", *args], check=True, **kw)


def probe(path, stream, entries):
    return subprocess.run(["ffprobe", "-v", "error", "-select_streams", stream, "-show_entries", f"stream={entries}",
                           "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout.strip()


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def records():
    """name -> the last record without an error (s6-small, s6-full, s6-small-clip, ...)."""
    return {r["name"]: r for r in rows(OUT / "results.jsonl") if "error" not in r and not r.get("warm_up")}


def timing(r):
    """Parts of one pass's render seconds; they add up to render_s (reconcile)."""
    steps, sec = r["step_s"], r["sections_s"]
    steady = statistics.median(steps[1:])
    wrote = next((x for x in r.get("log", []) if "adaLN tables" in x), "")
    t = dict(render_s=r["render_s"], forwards=len(steps), steady_forward_s=round(steady, 3),
             forwards_s=round(steady * len(steps), 3), setup_s=round(steps[0] - steady, 3),
             step_jitter_s=round(sum(steps) - steps[0] - steady * (len(steps) - 1), 3),
             denoise_other_s=round(sec.get("denoising", 0.0) - sum(steps), 3), encoder_s=sec.get("encoder", 0.0),
             audio_s=sec.get("audio", 0.0), vae_s=sec.get("vae", 0.0), residue_s=round(r["render_s"] - sum(sec.values()), 3),
             export_s=r.get("export_s"), table_write="wrote" in wrote, adaln=wrote, sections_s=sec,
             video_sigmas=r.get("video_sigmas"), audio_sigmas=r.get("audio_sigmas"), size=r.get("size"),
             host=r.get("host"), job=r.get("job"))
    parts = t["forwards_s"] + t["setup_s"] + t["step_jitter_s"] + t["denoise_other_s"] + t["encoder_s"] + t["audio_s"] + t["vae_s"] + t["residue_s"]
    t["reconcile_gap_s"] = round(r["render_s"] - parts, 3)
    return t


def single_rows(case):
    """The single-pass sweep's rows of this seed (task 1036): served math, shift 12, 8 and 12 forwards."""
    out = {}
    for r in rows(SINGLE / "shimmer.jsonl"):
        if r.get("case") == case and r.get("math") == "served" and r.get("shift") == 12 and r.get("forwards") in (8, 12):
            out[f"{r['forwards']}f {r['sampler']}"] = dict(clip=r["clip"], shimmer=r["shimmer"], shimmer_p90=r.get("shimmer_p90"),
                                                           noise_rms=r.get("noise_rms"), detail=r.get("detail"), render_s=r.get("render_s"))
    return out


def clip_times(res, key):
    """One seed's two-pass render seconds by part. The full-size job encodes the prompt and decodes the sound a second
    time only because it is a second process: the workflow reuses the prompt embeddings and decodes the first pass's
    sound once, so those two are named and left out (counted once)."""
    small, full = res.get(f"{key}-small"), res.get(f"{key}-full")
    up = next((r for r in reversed(rows(OUT / "upscale.jsonl")) if r.get("key") == key and r.get("ok")), None)
    t = {"small": timing(small) if small else None, "full": timing(full) if full else None,
         "upscale": {k: up.get(k) for k in ("upscale_s", "load_s", "wall_s", "threads", "chunk_frames", "scale", "tier", "rms_vs_trilinear", "in_std", "out_std")} if up else None}
    if not (small and full):
        return t
    s, f = t["small"], t["full"]
    p = dict(small_pass_s=round(s["render_s"] - s["audio_s"] - s["vae_s"], 3),
             full_pass_s=round(f["render_s"] - f["encoder_s"] - f["audio_s"] - f["vae_s"], 3),
             sound_decode_s=s["audio_s"], video_decode_s=f["vae_s"], export_s=f["export_s"],
             host_upscale_s=up.get("upscale_s") if up else None,
             counted_once_s={"full_job_prompt_encode": f["encoder_s"], "full_job_sound_decode": f["audio_s"], "small_job_video_decode": s["vae_s"]})
    p["decode_s"] = round(p["sound_decode_s"] + p["video_decode_s"], 3)
    p["device_s"] = round(p["small_pass_s"] + p["full_pass_s"] + p["decode_s"], 3)
    p["with_host_upscale_s"] = round(p["device_s"] + p["host_upscale_s"], 1) if p["host_upscale_s"] is not None else None
    p["reconcile_gap_s"] = round(s["render_s"] + f["render_s"] - p["device_s"] - sum(p["counted_once_s"].values()), 3)
    p["setup_in_it_s"] = round(s["setup_s"] + f["setup_s"], 3)
    p["gap_to_target_s"] = round(p["device_s"] - TARGET_S, 3)
    sr = single_rows(key)
    p["single_pass"] = sr
    p["device_upscale_budget_s"] = {k: round(v["render_s"] - p["device_s"], 3) for k, v in sr.items() if v.get("render_s")}
    t["parts"] = p
    return t


def small_pass_clips(res):
    """Seed 6's finished small pass: the job's own 896x512 clip, the same frames at 1344x768 in one encode (the raw
    decoded frames resized, then the pipeline's export function from the job's tree), and the job's mp4 resized and
    encoded again with ffmpeg (two encode generations: named as not like for like)."""
    src, raw = OUT / "s6-small.mp4", OUT / "s6-small.yuv.npy"
    made = []
    if not src.exists():
        return made
    own = DEST / f"s6-small-pass_{SW}x{SH}.mp4"
    if not own.exists():
        shutil.copy2(src, DEST / (own.name + ".part"))
        (DEST / (own.name + ".part")).rename(own)
    one = DEST / f"{SMALL}.mp4"
    if raw.exists() and not one.exists():
        import numpy as np, torch
        frames = np.load(raw)
        assert frames.dtype == np.uint8 and frames.shape[1:] == (SH * 3 // 2, SW), (frames.dtype, frames.shape)
        big = ff("-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{SW}x{SH}", "-i", "pipe:0", "-vf", f"scale={W}:{H}:flags=lanczos",
                 "-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1", input=frames.tobytes(), stdout=subprocess.PIPE).stdout
        big = np.frombuffer(big, np.uint8).reshape(frames.shape[0], H * 3 // 2, W)
        spec = importlib.util.spec_from_file_location("t1037_tree_video", TREE / "models/tt_dit/utils/video.py")
        video = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = video
        spec.loader.exec_module(video)
        rec = res.get("s6-small", {})
        wave = torch.from_numpy(np.load(OUT / "s6-small.audio.npy"))
        part = DEST / f"{SMALL}.part.mp4"
        video.export_video_audio_yuv(big, str(part), fps=rec.get("fps", 24.0), audio=video.Audio(waveform=wave, sampling_rate=int(rec.get("sampling_rate", 44100))))
        part.rename(one)
    if one.exists():
        made.append((one, "s6-small-pass", f"896x512 small pass, raw frames resized to {W}x{H} (lanczos), then {PRESET} once", True))
    (DEST / "extra").mkdir(exist_ok=True)
    two = DEST / "extra" / f"{SMALL}_from-mp4.mp4"
    if not two.exists():
        part = two.with_suffix(".part.mp4")
        ff("-i", str(src), "-vf", f"scale={W}:{H}:flags=lanczos", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p",
           "-c:a", "copy", str(part))
        part.rename(two)
    made.append((two, "s6-small-pass (mp4 re-encoded)", "the job's 896x512 mp4 resized and encoded again: two encode generations, not like for like", False))
    return made


def measure_all(paths):
    argv, sys.argv = sys.argv, [str(HERE / "shimmer.py")]  # its command-line loop sees no clip
    spec = importlib.util.spec_from_file_location("shimmer1037", HERE / "shimmer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.argv = argv
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(lambda p: mod.measure(str(p)), paths))


def numbers():
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "stills").mkdir(exist_ok=True)
    res = records()
    clips = []  # (path, row name, what, like for like)
    for key in SEEDS:
        src, dst = OUT / f"{key}-real.mp4", DEST / f"{key}-real.mp4"
        if src.exists() and f"{key}-full" in res:
            if not dst.exists():
                shutil.copy2(src, DEST / (dst.name + ".part"))
                (DEST / (dst.name + ".part")).rename(dst)
            clips.append((dst, f"{key}-real", f"real two-pass: 8 LCM forwards at {SW}x{SH}, learned latent upscale on host, 3 LCM forwards at {W}x{H}; {PRESET}", True))
    try:
        clips += small_pass_clips(res)
    except Exception as e:  # the two-pass rows stand without it
        print(f"small-pass clip failed: {e!r}", flush=True)
    done = {r["clip"] for r in rows(DEST / "shimmer.jsonl")}
    for path, name, _, _ in clips:
        still = DEST / "stills" / f"{path.stem}_frame152.jpg"
        if not still.exists():
            ff("-i", str(path), "-vf", r"select=eq(n\,152)", "-frames:v", "1", "-q:v", "3", str(still))
    todo = [c for c in clips if c[0].name not in done]
    new = []
    for (path, name, what, like), m in zip(todo, measure_all([c[0] for c in todo]) if todo else []):
        key = name.split("-")[0]
        m.update(clip=path.name, row=name, case=key, seed=SEEDS[key], what=what, like_for_like=like,
                 size=probe(path, "v:0", "width,height").replace(",", "x"), video_codec=probe(path, "v:0", "codec_name"),
                 audio_codec=probe(path, "a", "codec_name"), frames_in_file=probe(path, "v:0", "nb_frames"))
        for part in ("small", "full"):
            r = res.get(f"{key}-{part}", {})
            m[f"{part}_sigmas"] = r.get("video_sigmas")
            m[f"{part}_audio_sigmas"] = r.get("audio_sigmas")
            m[f"{part}_job"] = r.get("job")
        with (DEST / "shimmer.jsonl").open("a") as h:
            h.write(json.dumps(m) + "\n")
        print(json.dumps(m), flush=True)
    times = {key: clip_times(res, key) for key in SEEDS}
    if "s6-small-clip" in res:
        times["s6-small-clip"] = {k: res["s6-small-clip"].get(k) for k in ("decode_s", "total_s", "shape", "size", "job")}
    tmp = DEST / "times.json.part"
    tmp.write_text(json.dumps(times, indent=1) + "\n")
    tmp.rename(DEST / "times.json")
    shim = {r["row"]: r for r in rows(DEST / "shimmer.jsonl")}
    for key in SEEDS:
        m, p = shim.get(f"{key}-real"), (times[key] or {}).get("parts")
        if not m or not p:
            new.append(f"{key}: no clip")
            continue
        single = "; ".join(f"single {k} {v['shimmer']}" for k, v in sorted(p["single_pass"].items())) or "single pass of this seed not rendered yet"
        new.append(f"{key} two-pass shimmer {m['shimmer']} ({single}), device {p['device_s']:.1f} s + host upscale {p['host_upscale_s']} s")
    if "s6-small-pass" in shim:
        new.append(f"s6 small pass at {W}x{H}: shimmer {shim['s6-small-pass']['shimmer']}")
    print(f"ROWS: {'; '.join(new)}", flush=True)
    try:
        crops()
    except Exception as e:  # the rows above stand without them
        print(f"crops failed: {e!r}", flush=True)


def others(case):
    """Clips of the same seed to show beside the two-pass in the look sheets (context, not judged here)."""
    out = []
    if case == "s6" and (DEST / f"{SMALL}.mp4").exists():
        out.append((DEST / f"{SMALL}.mp4", "small pass resized"))
    for stem, label in ((f"{case}_8f_sh12_served_lcm", "single 8f LCM"), (f"{case}_8f_sh12_served_euler", "single 8f Euler"),
                        (f"{case}_12f_sh12_served_euler", "single 12f Euler")):
        if (SINGLE / f"{stem}.mp4").exists():
            out.append((SINGLE / f"{stem}.mp4", label))
    if case == "s6" and (CARD / "s6-c8p3.mp4").exists():
        out.append((CARD / "s6-c8p3.mp4", "trilinear 8+3"))
    ref = Path(REF.format(seed=SEEDS[case]))
    if ref.exists():
        out.append((ref, "full H3"))
    return out


def crops():
    boxes = json.loads((HERE / "boxes.json").read_text())
    (DEST / "crops").mkdir(parents=True, exist_ok=True)
    sheets = DEST / "crops" / "sheets"
    sheets.mkdir(exist_ok=True)
    for case, b in boxes.items():
        a, z = b["frames"]
        main = DEST / f"{case}-real.mp4"
        if not main.exists():
            continue
        box = b.get("box_at", {}).get(main.stem, b["box"])
        group = [(main, "real two-pass")] + others(case)
        wide, close = [], {}
        for k, (clip, label) in enumerate(group):
            mine = clip.parent == DEST
            bx = b.get("box_at", {}).get(clip.stem, b["box"]) if mine else b["box"]
            sel = rf"select=between(n\,{a}\,{z}),crop={bx}"
            if mine:
                crop = DEST / "crops" / f"{clip.stem}_{b['tag']}_f{a}-{z}_2x.jpg"
                ff("-i", str(clip), "-vf", sel + ",scale=iw*2:ih*2:flags=lanczos,tile=6x1", "-frames:v", "1", "-q:v", "2", str(crop))
            text = f",drawtext=text='{case} {label}':x=10:y=8:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=6"
            s1 = sheets / f".wide_{k}.jpg"
            ff("-i", str(clip), "-vf", sel + ",tile=6x1,scale=1560:-2:flags=lanczos" + text, "-frames:v", "1", "-q:v", "2", str(s1))
            wide.append(s1)
            for n, zoom in enumerate(b.get("zoom_at", {}).get(clip.stem, b["zoom"]) if mine else b["zoom"]):
                s2 = sheets / f".close{n + 1}_{k}.jpg"
                ff("-i", str(clip), "-vf", rf"select=between(n\,{a}\,{z}),crop={zoom},scale=260:260:flags=lanczos,tile=6x1" + text,
                   "-frames:v", "1", "-q:v", "2", str(s2))
                close.setdefault(f"close{n + 1}", []).append(s2)
        for kind, strips in (("wide", wide), *close.items()):
            for k in range(0, len(strips), 4):
                part = strips[k:k + 4]
                args = [x for s in part for x in ("-i", str(s))]
                sheet = sheets / f"{kind}_{case}_{k // 4 + 1}.jpg"
                ff(*args, "-filter_complex", f"vstack=inputs={len(part)}" if len(part) > 1 else "copy", "-q:v", "2", str(sheet))
                print("sheet", sheet, " | ".join(label for _, label in group[k:k + 4]), flush=True)
            for s in strips:
                s.unlink()
        x, y, w, h = (int(v) // 2 for v in (box.split(":")[2], box.split(":")[3], box.split(":")[0], box.split(":")[1]))
        for clip, label in group[:2] if case == "s6" else group[:1]:  # frame 152 at half size with the box drawn
            if clip.parent != DEST:
                continue
            sheet = sheets / f"frame152_{clip.stem}.jpg"
            ff("-i", str(DEST / "stills" / f"{clip.stem}_frame152.jpg"), "-vf", f"scale=672:384,drawbox=x={x}:y={y}:w={w}:h={h}:color=yellow:t=2",
               "-frames:v", "1", "-q:v", "3", str(sheet))
            print("sheet", sheet, flush=True)
        (DEST / "crops" / f"box_{case}.txt").write_text(
            f"{b['what']}: crop w:h:x:y = {box}, frames {a}-{z}, shown at 2x; the closer cuts of the look sheets: {', '.join(b['zoom'])}\n")


def sig(xs):
    return ", ".join(f"{x:.3f}".rstrip("0").rstrip(".") for x in xs) if xs else "not recorded"


def page():
    v = json.loads((HERE / "looks.json").read_text())
    boxes = json.loads((HERE / "boxes.json").read_text())
    shim = {r["row"]: r for r in rows(DEST / "shimmer.jsonl")}
    times = json.loads((DEST / "times.json").read_text())
    ref = {r["case"]: r for r in rows(SINGLE / "fullh3_reference.jsonl")}
    card = {r.get("arm"): r for r in rows(CARD / "shimmer.jsonl") if r.get("case") == "s6"}
    lines, cells = [], []
    for key, seed in SEEDS.items():
        m, t = shim.get(f"{key}-real"), times.get(key) or {}
        p = t.get("parts")
        if not m or not p:
            lines.append(f"seed {seed} | not rendered: {v.get('not_run', {}).get(key, 'no clip on disk')}")
            continue
        s, f, b = t["small"], t["full"], boxes[key]
        single = "; ".join(f"single pass {k} {x['shimmer']} at {x['render_s']:.1f} s" for k, x in sorted(p["single_pass"].items())) \
            or "single pass of this seed: not rendered by the sweep task yet"
        extra = f"; trilinear 8+3 (Euler) {card['c8p3']['shimmer']} at 12.0 s" if key == "s6" and "c8p3" in card else ""
        full_h3 = f"; full H3 as served {ref[key]['shimmer']}" if key in ref else ""
        budget = "; ".join(f"{x:+.1f} s against the single pass {k}" for k, x in sorted(p["device_upscale_budget_s"].items())) or "no single pass of this seed to set it against"
        lines.append(
            f"seed {seed} | small pass {SW}x{SH} ({SW * SH / 1e6:.3f} MP), 8 LCM forwards, video sigmas {sig(s['video_sigmas'])}; learned latent upscale x1.5 a side on the host; "
            f"fresh noise at sigma {f['video_sigmas'][0] if f['video_sigmas'] else 0.813}; full pass {W}x{H}, 3 LCM forwards, video sigmas {sig(f['video_sigmas'])}; the first pass's sound kept"
            f" | shimmer {m['shimmer']} (p90 {m['shimmer_p90']}, noise rms {m['noise_rms']}, detail {m['detail']}); {single}{extra}{full_h3}"
            f" | {b['what']} holds: {v['looks'].get(f'{key}-real', 'not looked at')}"
            f" | render: small pass {p['small_pass_s']:.2f} s + host upscale {p['host_upscale_s']} s (CPU, 4 threads, fp32) + full-size pass {p['full_pass_s']:.2f} s"
            f" + decode {p['decode_s']:.2f} s (video {p['video_decode_s']:.2f}, sound {p['sound_decode_s']:.2f}) = {p['device_s']:.2f} s on the device plus the host upscale; export adds {p['export_s']} s."
            f" Reconcile: the two jobs' render clocks {s['render_s']:.2f} + {f['render_s']:.2f} s = these parts + {sum(p['counted_once_s'].values()):.2f} s the second process repeats"
            f" (prompt encode, sound decode), gap {p['reconcile_gap_s']:.3f} s; steady forward {s['steady_forward_s']} s small, {f['steady_forward_s']} s full; set-up in it {p['setup_in_it_s']:.2f} s."
            f" Upscale budget on the device for a tie (estimate): {budget}. Gap to the 3.7 s target with a free upscale: {p['gap_to_target_s']:+.1f} s.")
        cells.append((key, seed, m, p))
    sp = shim.get("s6-small-pass")
    if sp:
        two = shim.get("s6-small-pass (mp4 re-encoded)")
        lines.append(f"s6-small-pass | seed 6's finished small pass (8 LCM forwards at {SW}x{SH}) decoded at its own size, the raw frames resized to {W}x{H} (lanczos) and exported once in the pipeline preset"
                     f" | shimmer {sp['shimmer']} (p90 {sp['shimmer_p90']}, noise rms {sp['noise_rms']}, detail {sp['detail']})"
                     + (f"; the job's own mp4 resized and encoded again: {two['shimmer']} (two encode generations, not like for like)" if two else "")
                     + f" | face holds (same box and rule, on the resized clip): {v['looks'].get('s6-small-pass', 'not looked at')}"
                     f" | decode {times.get('s6-small-clip', {}).get('decode_s')} s on the device")
    else:
        lines.append(f"s6-small-pass | {v.get('small_pass_missing', 'not made')}")
    text = [f"real two-pass beats the single pass: {v['line1']}", *lines, "", *v.get("summary", []), "", "What still differs from the workflow:", *v.get("differs", []),
            "", *v.get("notes", [])]
    esc = html.escape
    h = ["<!doctype html><meta charset=utf-8><title>Real two-pass, 10Eros-Max v1.0 Turbo (task 1037)</title>",
         "<style>body{font:15px/1.45 sans-serif;margin:24px;max-width:1700px}img,video{max-width:100%}td,th{border:1px solid #bbb;padding:4px 8px;vertical-align:top}table{border-collapse:collapse}</style>",
         f"<h1>Real two-pass beats the single pass: {esc(v['line1'])}</h1>", "<p>The yes/no on a face or region is an AI's look at 2x crops of frames 150-155, not a person's.</p>"]
    h += [f"<p>{esc(x)}</p>" for x in v.get("summary", [])]
    h.append("<table><tr><th>row</th><th>shimmer</th><th>p90</th><th>noise rms</th><th>detail</th><th>region holds</th><th>device s</th><th>host upscale s</th></tr>")
    for key, seed, m, p in cells:
        h.append(f"<tr><td>seed {seed} real two-pass</td><td>{m['shimmer']}</td><td>{m['shimmer_p90']}</td><td>{m['noise_rms']}</td><td>{m['detail']}</td>"
                 f"<td>{esc(v['looks'].get(f'{key}-real', ''))}</td><td>{p['device_s']}</td><td>{p['host_upscale_s']}</td></tr>")
        for k, x in sorted(p["single_pass"].items()):
            h.append(f"<tr><td>seed {seed} single pass {k}</td><td>{x['shimmer']}</td><td>{x['shimmer_p90']}</td><td>{x['noise_rms']}</td><td>{x['detail']}</td><td></td><td>{x['render_s']}</td><td></td></tr>")
        if key in ref:
            h.append(f"<tr><td>seed {seed} full H3 as served</td><td>{ref[key]['shimmer']}</td><td>{ref[key]['shimmer_p90']}</td><td>{ref[key]['noise_rms']}</td><td>{ref[key]['detail']}</td><td></td><td></td><td></td></tr>")
    if sp:
        h.append(f"<tr><td>seed 6 small pass, resized to {W}x{H}</td><td>{sp['shimmer']}</td><td>{sp['shimmer_p90']}</td><td>{sp['noise_rms']}</td><td>{sp['detail']}</td><td>{esc(v['looks'].get('s6-small-pass', ''))}</td><td></td><td></td></tr>")
    h.append("</table>")
    for key, seed, m, p in cells:
        b = boxes[key]
        h.append(f"<h2>Seed {seed}</h2><video controls width=900 src='{key}-real.mp4'></video>")
        if key == "s6" and sp:
            h.append(f"<video controls width=600 src='{SMALL}.mp4'></video><p>Right: the finished small pass, resized to {W}x{H}.</p>")
        h.append(f"<p>{esc(b['what'])}, frames {b['frames'][0]}-{b['frames'][1]}, 2x:</p>")
        for c in sorted((DEST / "crops").glob(f"{key}-*_2x.jpg")) + sorted((DEST / "crops").glob(f"{key}_*_2x.jpg")):
            h.append(f"<p>{esc(c.name)}<br><img src='crops/{c.name}'></p>")
        for c in sorted((DEST / "crops" / "sheets").glob(f"wide_{key}_*.jpg")):
            h.append(f"<p>The same region beside the other clips of this seed (context):<br><img src='crops/sheets/{c.name}'></p>")
    h.append("<h2>REAL.txt</h2><pre style='white-space:pre-wrap'>" + esc("\n".join(text)) + "</pre>")
    (DEST / "index.html").write_text("\n".join(h) + "\n")
    shutil.copy2(HERE / "RULES.txt", DEST / "RULES.txt")
    (DEST / "REAL.txt.part").write_text("\n".join(text) + "\n")
    (DEST / "REAL.txt.part").rename(DEST / "REAL.txt")
    print("\n".join(text[:1 + len(lines)]))


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    {"numbers": numbers, "crops": crops, "page": page}[stage]()
