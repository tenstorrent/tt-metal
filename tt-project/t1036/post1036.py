#!/usr/bin/env python3
"""t1036: the mechanical part of the single-pass table (from t1030's post_shift.py). CPU only; run it as
`tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python post1036.py <stage>`.
  numbers [served|exact]  copy the label's clips (with sound) into single-pass/ as
                          <seed>_<forwards>f_sh<shift>_<math>_<euler|lcm>.mp4, measure each with this folder's copy of
                          the relayer's shimmer.py (shimmer.jsonl), frame 152 of each clip, times.json. Prints a
                          `ROWS: ...` line of the clips new in this call (the chain's note after each job).
  crops                   the 2x crop of the seed's region (boxes.json) for each clip, and look sheets for the AI's
                          look: the region at 1x and a closer cut (4 clips a sheet)
  page                    index.html and, last, SINGLE.txt from shimmer.jsonl, times.json and looks.json (the rules and
                          the yes/no of the AI's look at the crops, written by the worker)
A stage skips what is on disk, so a rerun resumes. The two seed-6 served Euler 8-forward clips are task 1030's job 544
clips (same tree, binaries, prompt, noise, settings and export preset): copied, not rendered again.
"""
import ast, json, shutil, statistics, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path("/home/smarton/fasth3/data/t1036/out")
OLD = Path("/home/smarton/fasth3/data/t1030/out/4dd5215c522c-shift")
DEST = Path("/home/smarton/fasth3/private/dense-parity-v1t/single-pass")
SHA = "4dd5215c522c"
SCHEDULES = [(8, 12), (8, 6), (12, 12), (12, 6)]
SEEDS = {"s6": 6, "s15": 15, "s7": 7}
REUSED = {"served_s6_f8_sh12_eu": "shift_s6_f8_sh12", "served_s6_f8_sh6_eu": "shift_s6_f8_sh6"}
SMP = {"eu": "euler", "lcm": "lcm"}
SMP_TEXT = {"eu": "Euler", "lcm": "LCM"}


def cells(labels=("served", "exact")):
    for math in labels:
        for f, sh in SCHEDULES:
            for smp in ("eu", "lcm"):
                for case in SEEDS:
                    name = f"{math}_{case}_f{f}_sh{sh}_{smp}"
                    src = OLD / f"{REUSED[name]}.mp4" if name in REUSED else OUT / f"{SHA}-{math}" / f"{name}.mp4"
                    yield dict(name=name, case=case, seed=SEEDS[case], forwards=f, shift=sh, math=math, smp=smp, src=src,
                               stem=f"{case}_{f}f_sh{sh}_{math}_{SMP[smp]}", reused=REUSED.get(name))


def ff(*args):
    subprocess.run(["nice", "-n", "15", "ffmpeg", "-v", "error", "-y", *args], check=True)


def probe(path, stream, entries):
    return subprocess.run(["ffprobe", "-v", "error", "-select_streams", stream, "-show_entries", f"stream={entries}",
                           "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout.strip()


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def records():
    """name -> the render record of the clip on disk (the last one without an error)."""
    res = {}
    for math in ("served", "exact"):
        for r in rows(OUT / f"{SHA}-{math}" / "results.jsonl"):
            if "error" not in r and not r.get("warm_up"):
                res[r["name"]] = r
    old = {r["name"]: r for r in rows(OLD / "results.jsonl") if "error" not in r}
    for name, was in REUSED.items():
        if was in old:
            res[name] = dict(old[was], reused_from=f"task 1030 job {old[was].get('job')} {was}.mp4")
    return res


def timing(r):
    """Parts of one clip's render seconds; they add up to render_s (reconcile)."""
    steps, sec = r["step_s"], r["sections_s"]
    steady = statistics.median(steps[1:])
    log = r.get("log", [])
    wrote = next((x for x in log if "adaLN tables" in x), "")
    miss = next((x.split("program cache misses:", 1)[1].strip() for x in log if "program cache misses:" in x), None)
    compiled = None
    if miss:
        try:
            compiled = sum(ast.literal_eval(miss).values())
        except (ValueError, SyntaxError):
            compiled = None
    t = dict(render_s=r["render_s"], forwards=r["forwards"], steady_forward_s=round(steady, 3),
             forwards_s=round(steady * len(steps), 3), setup_s=round(steps[0] - steady, 3),
             step_jitter_s=round(sum(steps) - steps[0] - steady * (len(steps) - 1), 3),
             denoise_other_s=round(sec.get("denoising", 0.0) - sum(steps), 3), encoder_s=sec.get("encoder"),
             audio_s=sec.get("audio"), vae_s=sec.get("vae"), residue_s=round(r["render_s"] - sum(sec.values()), 3),
             export_s=r.get("export_s"), table_write="wrote" in wrote, adaln=wrote, program_cache_misses=compiled,
             decode_lines=[x.strip() for x in log if "VAE decode profile" in x or "device (dispatch)" in x or "blend  " in x],
             host=r.get("host"), job=r.get("job"))
    t["steady_render_s"] = round(r["render_s"] - (t["setup_s"] if t["table_write"] else 0.0), 3)
    parts = t["forwards_s"] + t["setup_s"] + t["step_jitter_s"] + t["denoise_other_s"] + t["encoder_s"] + t["audio_s"] + t["vae_s"] + t["residue_s"]
    t["reconcile_gap_s"] = round(r["render_s"] - parts, 3)
    return t


def measure_all(todo):
    argv, sys.argv = sys.argv, [str(HERE / "shimmer.py")]  # its command-line loop sees no clip
    import importlib.util
    spec = importlib.util.spec_from_file_location("shimmer1036", HERE / "shimmer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.argv = argv
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(lambda c: mod.measure(str(DEST / f"{c['stem']}.mp4")), todo))


def numbers(labels):
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "stills").mkdir(exist_ok=True)
    res = records()
    done = {r["clip"] for r in rows(DEST / "shimmer.jsonl")}
    todo = []
    for c in cells(labels):
        dst = DEST / f"{c['stem']}.mp4"
        if not c["src"].exists() or c["name"] not in res:
            continue
        if not dst.exists():
            shutil.copy2(c["src"], DEST / (dst.name + ".part"))
            (DEST / (dst.name + ".part")).rename(dst)
        still = DEST / "stills" / f"{dst.stem}_frame152.jpg"
        if not still.exists():
            ff("-i", str(dst), "-vf", r"select=eq(n\,152)", "-frames:v", "1", "-q:v", "3", str(still))
        if dst.name not in done:
            todo.append(c)
    new = []
    for c, m in zip(todo, measure_all(todo) if todo else []):
        r = res[c["name"]]
        dst = DEST / f"{c['stem']}.mp4"
        m.update(case=c["case"], seed=c["seed"], forwards=c["forwards"], shift=c["shift"], math=c["math"],
                 sampler=SMP_TEXT[c["smp"]], size=probe(dst, "v:0", "width,height").replace(",", "x"),
                 video_codec=probe(dst, "v:0", "codec_name"), audio_codec=probe(dst, "a", "codec_name"),
                 render_s=r["render_s"], video_sigmas=r.get("video_sigmas"), audio_sigmas=r.get("audio_sigmas"),
                 noise_sha256=r.get("noise_sha256"), job=r.get("job"), reused_from=r.get("reused_from"))
        with (DEST / "shimmer.jsonl").open("a") as h:
            h.write(json.dumps(m) + "\n")
        print(json.dumps(m), flush=True)
        new.append(f"s{c['seed']}/{c['forwards']}f/sh{c['shift']}/{SMP_TEXT[c['smp']]} shimmer {m['shimmer']} render {r['render_s']:.1f} s"
                   + (" (1030's clip)" if c["reused"] else ""))
    times = {c["stem"]: timing(res[c["name"]]) for c in cells() if c["name"] in res and (DEST / f"{c['stem']}.mp4").exists()}
    tmp = DEST / "times.json.part"
    tmp.write_text(json.dumps(times, indent=1) + "\n")
    tmp.rename(DEST / "times.json")
    have = sum(1 for c in cells(labels) if (DEST / f"{c['stem']}.mp4").exists())
    print(f"ROWS: {'; '.join(new) if new else 'no new clip'} ({have} of {sum(1 for _ in cells(labels))} {'/'.join(labels)} clips so far)", flush=True)
    try:  # the crops and look sheets of these clips too, between jobs (no CPU work beside a timed clip later)
        crops(labels)
    except Exception as e:  # the rows above stand without them
        print(f"crops failed: {e!r}", flush=True)


def crops(labels=("served", "exact")):
    boxes = json.loads((HERE / "boxes.json").read_text())
    (DEST / "crops").mkdir(parents=True, exist_ok=True)
    sheets = DEST / "crops" / "sheets"
    sheets.mkdir(exist_ok=True)
    for case, b in boxes.items():
        a, z = b["frames"]
        for math in labels:
            group = [c for c in cells((math,)) if c["case"] == case and (DEST / f"{c['stem']}.mp4").exists()]
            sig, mark = json.dumps([[c["stem"] for c in group], b], sort_keys=True), sheets / f".sig_{case}_{math}"
            if mark.exists() and mark.read_text() == sig:
                continue  # these sheets are of the same clips and boxes
            wide, close = [], {}
            for c in group:
                dst = DEST / f"{c['stem']}.mp4"
                sel = rf"select=between(n\,{a}\,{z}),crop={b['box']}"
                crop = DEST / "crops" / f"{c['stem']}_{b['tag']}_f{a}-{z}_2x.jpg"
                if not crop.exists():
                    ff("-i", str(dst), "-vf", sel + ",scale=iw*2:ih*2:flags=lanczos,tile=6x1", "-frames:v", "1", "-q:v", "2", str(crop))
                label = f"{case} {c['forwards']}f sh{c['shift']} {math} {SMP_TEXT[c['smp']]}"
                text = f",drawtext=text='{label}':x=10:y=8:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=6"
                s1 = sheets / f".wide_{c['stem']}.jpg"
                ff("-i", str(dst), "-vf", sel + ",tile=6x1,scale=1560:-2:flags=lanczos" + text, "-frames:v", "1", "-q:v", "2", str(s1))
                wide.append(s1)
                for k, zoom in enumerate(b.get("zoom_at", {}).get(c["stem"], b["zoom"])):
                    s2 = sheets / f".close{k + 1}_{c['stem']}.jpg"
                    ff("-i", str(dst), "-vf", rf"select=between(n\,{a}\,{z}),crop={zoom},scale=260:260:flags=lanczos,tile=6x1" + text,
                       "-frames:v", "1", "-q:v", "2", str(s2))
                    close.setdefault(f"close{k + 1}", []).append(s2)
            for kind, strips in (("wide", wide), *close.items()):
                for k in range(0, len(strips), 4):
                    part = strips[k:k + 4]
                    args = [x for s in part for x in ("-i", str(s))]
                    sheet = sheets / f"{kind}_{case}_{math}_{k // 4 + 1}.jpg"
                    ff(*args, "-filter_complex", f"vstack=inputs={len(part)}" if len(part) > 1 else "copy", "-q:v", "2", str(sheet))
                    print("sheet", sheet, " | ".join(s.stem.split("_", 1)[1] for s in part), flush=True)
                for s in strips:
                    s.unlink()
            # frame 152 of each clip, four a sheet at half size: is the region where the box is?
            for k in range(0, len(group), 4):
                part = group[k:k + 4]
                args = [x for c in part for x in ("-i", str(DEST / "stills" / f"{c['stem']}_frame152.jpg"))]
                x, y, w, h = (int(v) // 2 for v in (b["box"].split(":")[2], b["box"].split(":")[3], b["box"].split(":")[0], b["box"].split(":")[1]))
                lay = "|".join(("0_0", "672_0", "0_384", "672_384")[:len(part)])
                chain = "".join(f"[{i}:v]scale=672:384,drawbox=x={x}:y={y}:w={w}:h={h}:color=yellow:t=2,drawtext=text='{c['forwards']}f sh{c['shift']} {math} {SMP_TEXT[c['smp']]}'"
                                f":x=8:y=6:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=5[v{i}];" for i, c in enumerate(part))
                sheet = sheets / f"frame152_{case}_{math}_{k // 4 + 1}.jpg"
                ff(*args, "-filter_complex", chain + "".join(f"[v{i}]" for i in range(len(part))) + f"xstack=inputs={len(part)}:layout={lay}" if len(part) > 1
                   else chain.rstrip(";").rsplit("[v0]", 1)[0], "-frames:v", "1", "-q:v", "3", str(sheet))
                print("sheet", sheet, flush=True)
            mark.write_text(sig)
        (DEST / "crops" / f"box_{case}.txt").write_text(
            f"{b['what']}: crop w:h:x:y = {b['box']}, frames {a}-{z}, shown at 2x; the closer cuts of the look sheets: {', '.join(b['zoom'])}\n")


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def page():
    v = json.loads((HERE / "looks.json").read_text())
    boxes = json.loads((HERE / "boxes.json").read_text())
    shim = {r["clip"]: r for r in rows(DEST / "shimmer.jsonl")}
    times = json.loads((DEST / "times.json").read_text())
    table, html, by = [], [], {}
    for c in cells():
        s, t = shim.get(c["stem"] + ".mp4", {}), times.get(c["stem"], {})
        look = v["looks"].get(c["stem"], "not judged")
        key = (c["forwards"], c["shift"], c["math"], c["smp"])
        by.setdefault(key, []).append(dict(c, shimmer=s.get("shimmer"), cost=t.get("steady_render_s"), look=look))
        sig = ", ".join(f"{x:g}" for x in (s.get("video_sigmas") or []))
        what = "face holds" if c["case"] == "s6" else "region holds"
        table.append(f"seed {c['seed']}, {c['forwards']} forwards, shift {c['shift']}, {c['math']} math, {SMP_TEXT[c['smp']]} | "
                     f"shimmer {s.get('shimmer')} (p90 {s.get('shimmer_p90')}, noise rms {s.get('noise_rms')}, detail {s.get('detail')}) | "
                     f"{what}: {look} | render {t.get('steady_render_s')} s"
                     + (f" (clip as timed {t.get('render_s')} s, {t.get('setup_s')} s of it the schedule's table write)" if t.get("table_write") else "")
                     + f" | sigmas {sig}" + (f" | reused: {s['reused_from']}" if s.get("reused_from") else ""))
    for case, b in boxes.items():
        a, z = b["frames"]
        for f in (8, 12):
            group = [c for c in cells() if c["case"] == case and c["forwards"] == f]
            tds = []
            for c in group:
                s, t = shim.get(c["stem"] + ".mp4", {}), times.get(c["stem"], {})
                crop = f"crops/{c['stem']}_{b['tag']}_f{a}-{z}_2x.jpg"
                have = (DEST / f"{c['stem']}.mp4").exists()
                tds.append(f"<div class='c'><b>shift {c['shift']}, {c['math']} math, {SMP_TEXT[c['smp']]}</b><br>shimmer {s.get('shimmer')} "
                           f"(worst tenth {s.get('shimmer_p90')})<br>{'face' if case == 's6' else 'region'} holds: "
                           f"{v['looks'].get(c['stem'], 'not judged')}<br>render {t.get('steady_render_s')} s<br>"
                           + (f"<video src='{c['stem']}.mp4' controls loop preload='none' width='420' poster='stills/{c['stem']}_frame152.jpg'></video>"
                              if have else "not rendered")
                           + f"<br><a href='{crop}'><img src='{crop}' width='420' loading='lazy'></a></div>")
            html.append(f"<h2>seed {SEEDS[case]} ({b['what']}), {f} forwards</h2><p><button onclick='all_(this,1)'>play all eight side by side</button> "
                        f"<button onclick='all_(this,0)'>pause all</button> Each clip also plays alone with its own controls.</p>"
                        f"<div class='g'>{''.join(tds)}</div>")
    best = v["line1"]
    ref = {r["case"]: r for r in rows(DEST / "fullh3_reference.jsonl")}
    switch = []
    for i, (name, lo, hi) in enumerate((("forwards 8 to 12", 8, 12), ("video shift 12 to 6", 12, 6), ("served math to exact math", "served", "exact"),
                                        ("Euler to LCM", "eu", "lcm"))):
        ds, dc = [], []
        for key, cs in by.items():
            if key[i] != lo:
                continue
            other = by.get(tuple(hi if j == i else k for j, k in enumerate(key)), [])
            for x in cs:
                y = next((o for o in other if o["case"] == x["case"]), None)
                if y and x["shimmer"] is not None and y["shimmer"] is not None:
                    ds.append(y["shimmer"] - x["shimmer"])
                if y and x["cost"] is not None and y["cost"] is not None:
                    dc.append(y["cost"] - x["cost"])
        if ds:
            switch.append(f"{name}: shimmer {mean(ds):+.3f} on average over {len(ds)} pairs of clips (from {min(ds):+.3f} to {max(ds):+.3f}); "
                          f"render {mean(dc):+.2f} s on average")
    means = []
    for (f, sh, math, smp), cs in by.items():
        m, cost = mean([x["shimmer"] for x in cs]), mean([x["cost"] for x in cs])
        if m is not None:
            over = [x["shimmer"] / ref[x["case"]]["shimmer"] for x in cs if x["shimmer"] is not None and x["case"] in ref]
            means.append(f"{f} forwards, shift {sh}, {math} math, {SMP_TEXT[smp]}: mean shimmer {m:.3f} over {sum(x['shimmer'] is not None for x in cs)} seeds"
                         + (f" ({mean(over):.1f}x full H3's on the same seeds)" if over else "")
                         + f", render {cost:.1f} s, holds: " + ", ".join(f"seed {x['seed']} {x['look']}" for x in cs))
    if ref:
        means.insert(0, "full H3 as served, same prompts and seeds, same size and export preset (the chat agent's clips, measured here with the same "
                     "shimmer.py): " + ", ".join(f"seed {r['seed']} {r['shimmer']}" for r in ref.values())
                     + f"; mean {mean([r['shimmer'] for r in ref.values()]):.3f}")
    rules = [f"Seed {SEEDS[k]} rule ({boxes[k]['what']}; crop {boxes[k]['box']}, frames {boxes[k]['frames'][0]}-{boxes[k]['frames'][1]}): {v['rules'][k]}" for k in boxes]
    head = (f"<h1>10Eros-Max v1.0 Turbo, dense, 10 s, 1344x768: the single-pass sweep</h1><p><b>{best}</b></p><p>{v['summary']}</p>"
            + "".join(f"<p>{r}</p>" for r in rules)
            + "<p>The yes/no is an AI's look at 2x crops, not a person's; the rules were written before any crop of a new clip was opened. "
            "Shimmer: the relayer's shimmer.py (copy in the task folder) on the 1344x768 clip in the pipeline's export preset.</p>")
    js = ("<script>function all_(b,on){const g=b.parentNode.nextElementSibling;g.querySelectorAll('video').forEach(v=>{if(on){v.currentTime=0;v.muted=true;v.play()}"
          "else v.pause()})}</script>")
    (DEST / "index.html").write_text("<!doctype html><meta charset='utf-8'><title>single-pass sweep</title><style>body{font:14px sans-serif}"
                                     ".g{display:grid;grid-template-columns:repeat(4,430px);gap:10px}.c{border-top:1px solid #ccc;padding:4px}</style>"
                                     + head + "".join(html) + js + "\n")
    # The first served means went to the chat at 00:38 PST 11-30 as a first look (coordinator's update): line 2 says so
    # if the table differs from them; if not, a note says they stand.
    first = {(8, 12, "served", "eu"): 0.169, (8, 6, "served", "eu"): 0.150, (8, 12, "served", "lcm"): 0.136, (8, 6, "served", "lcm"): 0.129,
             (12, 12, "served", "eu"): 0.143, (12, 6, "served", "eu"): 0.146, (12, 12, "served", "lcm"): 0.116}
    moved = []
    for key, was in first.items():
        m = mean([x["shimmer"] for x in by.get(key, [])])
        if m is None or len([x for x in by[key] if x["shimmer"] is not None]) < 3 or abs(round(m, 3) - was) > 0.0005:
            moved.append(f"{key[0]} forwards, shift {key[1]}, {SMP_TEXT[key[3]]} {'not complete' if m is None else f'{m:.3f}'} (posted {was:.3f})")
    line2 = ["differs from the first look posted in chat at 00:38 PST 11-30 (served math, mean of three seeds): " + "; ".join(moved)] if moved else []
    same = [] if moved else ["- The first look posted in chat at 00:38 PST 11-30 stands: the seven served means in this table equal the posted ones "
                             "(8 forwards: Euler 0.169 at shift 12, 0.150 at shift 6, LCM 0.136 and 0.129; 12 forwards: Euler 0.143 and 0.146, "
                             "LCM 0.116 at shift 12; full H3 0.078). 12 forwards, shift 6, LCM was not in it."]
    text = [best, *line2, *table, "", "Mean of the three seeds for each setting:", *means, "", "Each switch, over the other cells:", *switch, "",
            "Summary: " + v["summary"], "", *rules, "The yes/no is an AI's look at 2x crops, not a person's; the rules were written before any crop of a new clip was opened.",
            "", *v["notes"], *same, "", "Card: " + v["card"]]
    (DEST / "SINGLE.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "numbers":
        numbers(tuple(sys.argv[2:]) or ("served", "exact"))
    else:
        {"crops": crops, "page": page}[stage]()
