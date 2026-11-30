#!/usr/bin/env python3
"""t1030 steps 2 and 3, the mechanical part. CPU only; run each stage as
`tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python post_exact.py <stage>`.
  clips               every clip of labels exact and served into ladder/ as <label>_<case>_<forwards>f[_arm].mp4 (x264 crf 20
                      like the served export, with sound), its shimmer number (shimmer.jsonl) and stills of frames 60, 152, 200
  exact               exact/: arm D's clip and the exact clip, the side by side, the 2x face crop of frames 140-160 (mp4 and
                      sheets), PSNR per frame (D against exact; served settings against exact, both from lossless files)
  sheets [ex4=W:H:X:Y]  ladder/: per case one sheet of the same frames for every cell and one of the face crops 150-155
  page                ladder/index.html, LADDER.txt and EXACT.txt from ladder_verdict.json and exact_verdict.json
  exacttxt            EXACT.txt alone from exact_verdict.json
A stage skips what is on disk, so a rerun resumes. Sources are never changed.
"""
import json, re, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path("/home/smarton/fasth3/data/t1030/out")
TOP = Path("/home/smarton/fasth3/private/dense-parity-v1t")
LAD, EX = TOP / "ladder", TOP / "exact"
ARM_D = Path("/home/smarton/fasth3/data/t1020/out/1bdbeebd963c-ab/dense_s6.mp4")
CASES = {"s6": "alley prompt, seed 6", "ex4": "old case 4, seed 42"}
BOX = {"s6": "320:280:650:315"}
FRAMES = (60, 152, 200)
TXT = "fontsize=26:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=6"


def ff(*args):
    subprocess.run(["nice", "-n", "15", "ffmpeg", "-v", "error", "-y", "-threads", "4", *args], check=True)


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def sources():
    """(label, case, forwards, arm, lossless source, delivered copy) for each clip on disk, ladder order"""
    out = []
    for label in ("served", "exact"):
        for src in sorted((OUT / f"4dd5215c522c-{label}").glob(f"{label}_*.mp4")):
            m = re.fullmatch(rf"{label}_(s6|ex4)_f(\d+)(?:_(\w+))?", src.stem)
            if m:
                case, f, arm = m.group(1), int(m.group(2)), m.group(3) or ""
                out.append((label, case, f, arm, src, LAD / f"{label}_{case}_{f}f{'_' + arm if arm else ''}.mp4"))
    return sorted(out, key=lambda r: (r[1], r[0] != "served", r[3] != "", r[2]))


def deliver(src, dst):
    if not dst.exists():
        part = dst.with_suffix(".part.mp4")
        ff("-i", str(src), "-c:v", "libx264", "-crf", "20", "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "aac",
           "-b:a", "192k", "-movflags", "+faststart", str(part))
        part.rename(dst)


def clips():
    (LAD / "stills").mkdir(parents=True, exist_ok=True)
    done = {r["clip"] for r in rows(LAD / "shimmer.jsonl")}
    for label, case, f, arm, src, dst in sources():
        deliver(src, dst)
        for n in FRAMES:
            still = LAD / "stills" / f"{dst.stem}_frame{n}.jpg"
            if not still.exists():
                ff("-i", str(src), "-vf", rf"select=eq(n\,{n})", "-frames:v", "1", "-q:v", "3", str(still))
        if dst.name not in done:
            p = subprocess.run([sys.executable, str(HERE / "shimmer.py"), str(dst)], capture_output=True, text=True, check=True)
            rec = json.loads(p.stdout.strip().splitlines()[-1])
            rec.update(label=label, case=case, forwards=f, arm=arm)
            with (LAD / "shimmer.jsonl").open("a") as h:
                h.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)


def psnr(a, b, stats):
    ff("-i", str(a), "-i", str(b), "-lavfi", f"[0:v]format=yuv420p[a];[1:v]format=yuv420p[b];[a][b]psnr=stats_file={stats}",
       "-f", "null", "-")
    v = [float(m.group(1)) for m in re.finditer(r"psnr_avg:([\d.]+|inf)", Path(stats).read_text())]
    fin = [x for x in v if x != float("inf")] or [float("inf")]
    return dict(frames=len(v), mean_db=round(sum(fin) / len(fin), 2), min_db=round(min(fin), 2), max_db=round(max(v), 2),
                frames_140_160_mean_db=round(sum(v[140:161]) / max(1, len(v[140:161])), 2), file=Path(stats).name)


def exact():
    EX.mkdir(parents=True, exist_ok=True)
    e_src, s_src = OUT / "4dd5215c522c-exact/exact_s6_f4.mp4", OUT / "4dd5215c522c-served/served_s6_f4.mp4"
    d, e = EX / "D_seed6.mp4", EX / "exact_seed6.mp4"
    if not d.exists():
        shutil.copy2(ARM_D, d)
    deliver(e_src, e)
    ff("-i", str(ARM_D), "-i", str(e_src), "-filter_complex",
       f"[0:v]scale=640:-2,drawtext=text='D as rendered':x=10:y=8:{TXT}[a];[1:v]scale=640:-2,drawtext=text='exact settings':"
       f"x=10:y=8:{TXT}[b];[a][b]hstack", "-map", "1:a?", "-c:v", "libx264", "-crf", "24", "-preset", "medium", "-pix_fmt",
       "yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(EX / "side_by_side_D_left_exact_right.mp4"))
    crop = rf"select=between(n\,140\,160),crop={BOX['s6']},scale=iw*2:ih*2:flags=lanczos"
    ff("-i", str(ARM_D), "-i", str(e_src), "-filter_complex",
       f"[0:v]{crop},drawtext=text='D':x=10:y=8:{TXT},setpts=N/4/TB[a];[1:v]{crop},drawtext=text='exact':x=10:y=8:{TXT},"
       "setpts=N/4/TB[b];[a][b]hstack", "-an", "-r", "4", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p",
       str(EX / "face_f140-160_2x_D_left_exact_right_4fps.mp4"))
    for tag, src in (("D", ARM_D), ("exact", e_src), ("served_settings_lossless", s_src)):
        if src.exists():
            ff("-i", str(src), "-vf", rf"select=between(n\,140\,160)*not(mod(n\,4)),crop={BOX['s6']},scale=iw*2:ih*2:flags=lanczos,"
               "tile=6x1", "-frames:v", "1", "-q:v", "2", str(EX / f"face_f140-160_every4th_2x_{tag}.jpg"))
    out = {"D_vs_exact": psnr(ARM_D, e_src, EX / "psnr_per_frame_D_vs_exact.txt")}
    if s_src.exists():
        out["served_settings_vs_exact"] = psnr(s_src, e_src, EX / "psnr_per_frame_served_settings_vs_exact.txt")
        out["D_vs_served_settings_rerender"] = psnr(ARM_D, s_src, EX / "psnr_per_frame_D_vs_rerender.txt")
    (EX / "psnr.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def sheets(argv):
    box = dict(BOX, **dict(a.split("=", 1) for a in argv))
    for case in CASES:
        cells = [r for r in sources() if r[1] == case]
        tmp = []
        for kind in ("frames", "face"):
            if kind == "face" and case not in box:
                print(f"no box for {case}: give {case}=W:H:X:Y", flush=True)
                continue
            strips = []
            for label, _, f, arm, src, dst in cells:
                name = f"{label} {f}f {arm}".strip()
                vf = (rf"select=between(n\,150\,155),crop={box[case]},tile=6x1" if kind == "face" else
                      "select=" + "+".join(rf"eq(n\,{n})" for n in FRAMES) + ",scale=640:-2,tile=3x1")
                strip = LAD / f".strip_{kind}_{dst.stem}.jpg"
                ff("-i", str(src), "-vf", vf + f",drawtext=text='{name}':x=10:y=8:{TXT}", "-frames:v", "1", "-q:v", "2", str(strip))
                strips.append(strip)
                if kind == "face":
                    ff("-i", str(src), "-vf", rf"select=between(n\,150\,155),crop={box[case]},scale=iw*2:ih*2:flags=lanczos,tile=6x1",
                       "-frames:v", "1", "-q:v", "2", str(LAD / "stills" / f"{dst.stem}_face_f150-155_2x.jpg"))
            for k in range(0, len(strips), 4):
                part = strips[k:k + 4]
                sheet = LAD / f"look_{case}_{kind}_{k // 4 + 1}.jpg"
                ff(*[x for s in part for x in ("-i", str(s))], "-filter_complex",
                   f"vstack=inputs={len(part)}" if len(part) > 1 else "copy", "-q:v", "2", str(sheet))
                print("sheet", sheet, flush=True)
            tmp += strips
        for s in tmp:
            s.unlink()


def page():
    v = json.loads((HERE / "ladder_verdict.json").read_text())
    shim = {r["clip"]: r for r in rows(LAD / "shimmer.jsonl")}
    enc = {r["what"]: r for r in rows(LAD / "shimmer_by_encode.jsonl")}  # post_enc.sh, post_enc2.sh
    res = {}
    for label in ("served", "exact"):
        res.update({r["name"]: r for r in rows(OUT / f"4dd5215c522c-{label}/results.jsonl") if "render_s" in r and "error" not in r})
    table, html = [], []
    for label, case, f, arm, src, dst in sources():
        r, s = res.get(src.stem, {}), shim.get(dst.name, {})
        face = v["faces"].get(dst.stem, "not judged")
        sig = ", ".join(f"{x:g}" for x in r.get("video_sigmas") or [])
        what = f"{CASES[case]}, {f} forwards, {label} settings, {r.get('sampler', 'euler (device)') if arm else 'euler (device)'}"
        u = enc.get(f"{src.stem} ultrafast crf 20", {}).get("shimmer", "not measured")
        u, sc = (f"{x:.3f}" if isinstance(x, float) else x for x in (u, s.get("shimmer")))
        table.append(f"{what}: shimmer {u} in the pipeline's export preset, {sc} in the page's copy | face holds: {face} | "
                     f"render seconds {r.get('render_s')} | sigmas {sig}")
        html.append(f"<tr><td><b>{what}</b><br>sigmas {sig}<br>shimmer {u} in the pipeline's export preset (x264 ultrafast crf 20: "
                    f"compares with the shift table), {sc} in this page's copy (worst tenth {s.get('shimmer_p90')})<br>"
                    f"face holds: {face}<br>render {r.get('render_s')} s</td><td><video src='{dst.name}' controls preload='none' "
                    f"width='480' poster='stills/{dst.stem}_frame152.jpg'></video></td><td><a href='stills/{dst.stem}_face_f150-155_2x.jpg'>"
                    f"<img src='stills/{dst.stem}_face_f150-155_2x.jpg' width='900' loading='lazy'></a></td></tr>")
    looks = "".join(f"<p><a href='{p.name}'><img src='{p.name}' width='1400' loading='lazy'></a></p>" for p in sorted(LAD.glob("look_*.jpg")))
    (LAD / "index.html").write_text("<!doctype html><meta charset='utf-8'><title>step ladder</title><style>body{font:14px sans-serif}"
                                    "td{vertical-align:top;padding:6px;border-top:1px solid #ccc}</style><h1>10Eros-Max v1.0 Turbo, "
                                    f"dense, 10 s: the step ladder</h1><p>{v['summary']}</p><p>Face rule (written before any crop was "
                                    f"opened): {v['rule']}</p><p>The yes/no is an AI's look at the crops of frames 150-155, not a "
                                    "person's. Clips here are x264 medium crf 20 copies of lossless renders. The encoder smooths part of "
                                    "the frame-to-frame noise away, so each row gives two shimmer numbers: of the same render in the "
                                    "pipeline's export preset (the one to set beside the shift table and full H3's 0.062) and of this "
                                    "page's copy.</p><table>" + "".join(html) + "</table>" + looks + "\n")
    text = [v["first_line"], *table, "", "Face rule (written before any crop was opened): " + v["rule"],
            "The yes/no is an AI's look at the crops of frames 150-155, not a person's.", "", *v["notes"]]
    (TOP / "LADDER.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))
    exact_txt()


def exact_txt():
    if (HERE / "exact_verdict.json").exists():
        e = json.loads((HERE / "exact_verdict.json").read_text())
        (TOP / "EXACT.txt").write_text("\n".join([f"face holds: {e['face_holds']}", *e["lines"]]) + "\n")
        print((TOP / "EXACT.txt").read_text())


if __name__ == "__main__":
    {"clips": clips, "exact": exact, "sheets": lambda: sheets(sys.argv[2:]), "page": page, "exacttxt": exact_txt}[sys.argv[1]]()
