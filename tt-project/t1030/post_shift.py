#!/usr/bin/env python3
"""t1030: the mechanical part of the shift table (coordinator's update of 21:20 PST 11-29). CPU only; run it as
`tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python post_shift.py <stage>`.
  numbers                 copy the job's clips (with sound) into shift/ as <prompt>_<forwards>f_<arm>.mp4, measure each
                          with this folder's copy of the relayer's shimmer.py (shimmer.jsonl), frame 152 of each clip
  crops [ex4=W:H:X:Y]     the 2x face crop of frames 150-155 for each clip, and look sheets (4 arms a sheet, 1x)
  page                    index.html and, last, SHIFT.txt from shimmer.jsonl, the job's results.jsonl and
                          shift_verdict.json (the yes/no of the AI's look at the crops, written by the worker)
A stage skips what is on disk, so a rerun resumes.
"""
import json, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path("/home/smarton/fasth3/data/t1030/out/4dd5215c522c-shift")
DEST = Path("/home/smarton/fasth3/private/dense-parity-v1t/shift")
ARMS = [(4, "sh12"), (4, "sh8"), (4, "sh6"), (4, "sh4"), (4, "sh3"), (4, "list"), (8, "sh6"), (8, "sh12")]
CASES = {"s6": "alley prompt, seed 6", "ex4": "old case 4, seed 42"}
BOX = {"s6": "320:280:650:315"}  # the relayer's box for the seated person (chat-run/ref/faces.sh), w:h:x:y
ARM_TEXT = {"sh12": "video shift 12 (as served)", "sh8": "video shift 8", "sh6": "video shift 6", "sh4": "video shift 4",
            "sh3": "video shift 3", "list": "sigma list 1, 0.95, 0.85, 0.6, 0"}


def clips():
    for case in CASES:
        for f, arm in ARMS:
            yield case, f, arm, OUT / f"shift_{case}_f{f}_{arm}.mp4", DEST / f"{case}_{f}f_{arm}.mp4"


def ff(*args):
    subprocess.run(["nice", "-n", "15", "ffmpeg", "-v", "error", "-y", *args], check=True)


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def numbers():
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "stills").mkdir(exist_ok=True)
    done = {r["clip"] for r in rows(DEST / "shimmer.jsonl")}
    for case, f, arm, src, dst in clips():
        if not src.exists():
            print("missing", src.name, flush=True)
            continue
        if not dst.exists():
            shutil.copy2(src, DEST / (dst.name + ".part"))
            (DEST / (dst.name + ".part")).rename(dst)
        still = DEST / "stills" / f"{dst.stem}_frame152.jpg"
        if not still.exists():
            ff("-i", str(dst), "-vf", r"select=eq(n\,152)", "-frames:v", "1", "-q:v", "3", str(still))
        if dst.name not in done:
            p = subprocess.run([sys.executable, str(HERE / "shimmer.py"), str(dst)], capture_output=True, text=True, check=True)
            a = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_name",
                                "-of", "csv=p=0", str(dst)], capture_output=True, text=True).stdout.strip()
            rec = json.loads(p.stdout.strip().splitlines()[-1])
            rec.update(case=case, forwards=f, arm=arm, audio_codec=a)
            with (DEST / "shimmer.jsonl").open("a") as h:
                h.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)


def crops(argv):
    box = dict(BOX, **dict(a.split("=", 1) for a in argv))
    (DEST / "crops").mkdir(parents=True, exist_ok=True)
    for case in CASES:
        if case not in box:
            print(f"no box for {case}: give {case}=W:H:X:Y", flush=True)
            continue
        strips = []
        for c, f, arm, _, dst in clips():
            if c != case or not dst.exists():
                continue
            sel = rf"select=between(n\,150\,155),crop={box[case]}"
            ff("-i", str(dst), "-vf", sel + ",scale=iw*2:ih*2:flags=lanczos,tile=6x1", "-frames:v", "1", "-q:v", "2",
               str(DEST / "crops" / f"{dst.stem}_face_f150-155_2x.jpg"))
            strip = DEST / "crops" / f".strip_{dst.stem}.jpg"
            label = f"{f}f {arm}"
            ff("-i", str(dst), "-vf", sel + f",tile=6x1,drawtext=text='{label}':x=10:y=8:fontsize=26:fontcolor=white:box=1:"
               "boxcolor=black@0.65:boxborderw=6", "-frames:v", "1", "-q:v", "2", str(strip))
            strips.append(strip)
        for k in range(0, len(strips), 4):
            part = strips[k:k + 4]
            args = [x for s in part for x in ("-i", str(s))]
            sheet = DEST / "crops" / f"look_{case}_{k // 4 + 1}.jpg"
            ff(*args, "-filter_complex", f"vstack=inputs={len(part)}" if len(part) > 1 else "copy", "-q:v", "2", str(sheet))
            print("sheet", sheet, flush=True)
        for s in strips:
            s.unlink()
        (DEST / "crops" / f"box_{case}.txt").write_text(f"crop w:h:x:y = {box[case]}, frames 150-155, shown at 2x\n")


def page():
    v = json.loads((HERE / "shift_verdict.json").read_text())
    shim = {r["clip"]: r for r in rows(DEST / "shimmer.jsonl")}
    res = {r["name"]: r for r in rows(OUT / "results.jsonl") if "render_s" in r and "error" not in r}
    table, html = [], []
    for f, arm in ARMS:
        cells = {}
        for case in CASES:
            name = f"{case}_{f}f_{arm}"
            r, s = res.get(f"shift_{case}_f{f}_{arm}", {}), shim.get(name + ".mp4", {})
            cells[case] = dict(name=name, sig=r.get("video_sigmas"), shimmer=s.get("shimmer"), p90=s.get("shimmer_p90"),
                               face=v["faces"].get(name, "not judged"), render_s=r.get("render_s"),
                               noise=(r.get("noise_sha256") or {}).get("video"), have=(DEST / (name + ".mp4")).exists())
        a, b = cells["s6"], cells["ex4"]
        sig = ", ".join(f"{x:g}" for x in (a["sig"] or b["sig"] or []))
        table.append(f"{f} forwards, {ARM_TEXT[arm]}: sigmas {sig} | shimmer seed 6 {a['shimmer']}, case 4 {b['shimmer']} | "
                     f"face holds: seed 6 {a['face']}, case 4 {b['face']} | render seconds {a['render_s']}, {b['render_s']}")
        for case, c in cells.items():
            crop = f"crops/{c['name']}_face_f150-155_2x.jpg"
            html.append(f"<tr><td>{CASES[case]}<br><b>{f} forwards, {ARM_TEXT[arm]}</b><br>sigmas {sig}<br>shimmer {c['shimmer']} "
                        f"(worst tenth {c['p90']})<br>face holds: {c['face']}<br>render {c['render_s']} s<br>starting noise sha256 "
                        f"{c['noise']}</td><td>" + (f"<video src='{c['name']}.mp4' controls preload='none' width='480' "
                        f"poster='stills/{c['name']}_frame152.jpg'></video>" if c["have"] else "not rendered")
                        + f"</td><td><a href='{crop}'><img src='{crop}' width='900' loading='lazy'></a></td></tr>")
    head = (f"<h1>10Eros-Max v1.0 Turbo, dense, 10 s: the shift table</h1><p>{v['summary']}</p><p>Face rule (written before "
            f"any crop was opened): {v['rule']}</p><p>The yes/no is an AI's look at the 2x crops of frames 150-155, not a "
            "person's. Shimmer: the relayer's shimmer.py (copy in the task folder); arm D's old clip measures 0.163.</p>")
    (DEST / "index.html").write_text("<!doctype html><meta charset='utf-8'><title>shift table</title><style>body{font:14px sans-serif}"
                                     "td{vertical-align:top;padding:6px;border-top:1px solid #ccc}</style>" + head
                                     + "<table>" + "".join(html) + "</table>\n")
    text = [f"best 4-forward setting: {v['best']}", *table, "", "Face rule (written before any crop was opened): " + v["rule"],
            "The yes/no is an AI's look at the 2x crops of frames 150-155, not a person's.", "", *v["notes"], "", "Card: " + v["card"]]
    (DEST / "SHIFT.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    {"numbers": numbers, "crops": lambda: crops(sys.argv[2:]), "page": page}[sys.argv[1]]()
