#!/usr/bin/env python3
"""t1033 post-processing of job 550's clips (mechanical; the look at the crops is the worker's, verdict.json).

  post1033.py crops     the clips copied into the folder (with their sound), a still of frame 152, the 2x face crop
                        of frames 150-155 of every clip and of the single-pass references, and look sheets (1x)
  post1033.py numbers   shimmer.py on every clip -> shimmer.jsonl (appended, a clip already there is skipped), then on
                        the old D and T clips of old case 4 -> refs.jsonl
  post1033.py times     render seconds per clip from results.jsonl, set-up apart -> times.json
  post1033.py page      index.html and, last, CARD.txt, from verdict.json
Run through harness/bin/fasth3-cpu (one process, nice 19, CPUs 16-23).
"""
import json, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path("/home/smarton/fasth3/data/t1033/out/4dd5215c522c-card")
DEST = Path("/home/smarton/fasth3/private/dense-parity-v1t/card-workflow")
SHIFT = Path("/home/smarton/fasth3/private/dense-parity-v1t/shift")  # task 1030's single-pass clips of the same job tree
OLD = Path("/home/smarton/fasth3/private/lowres-first2-v1t-10s-old-cases")
ARMS = {"6p2": "6+2", "5p3": "5+3", "3p1": "3+1", "2p2": "2+2", "c8p3": "8+3 (card-shaped, extra)"}
CASES = {"s6": "alley prompt, seed 6", "ex4": "old case 4, seed 42"}
BOX = {"s6": "320:280:650:315", "ex4": "832:272:264:222"}  # w:h:x:y, the boxes task 1030 used (s6: chat-run/ref/faces.sh)
REFS = {"single 4f": "{case}_4f_sh12.mp4", "single 8f": "{case}_8f_sh12.mp4"}  # in SHIFT: dense single pass, shift 12


def ff(*args):
    subprocess.run(["nice", "-n", "15", "ffmpeg", "-v", "error", "-y", *args], check=True)


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def clips():
    for case in CASES:
        for arm in ARMS:
            yield case, arm, OUT / f"{case}-{arm}.mp4", DEST / f"{case}-{arm}.mp4"


def crops():
    (DEST / "crops").mkdir(parents=True, exist_ok=True)
    (DEST / "stills").mkdir(exist_ok=True)
    for case in CASES:
        strips = []
        todo = [(ARMS[arm].split()[0], dst, src) for c, arm, src, dst in clips() if c == case]
        todo += [(label, DEST / "crops" / f".ref_{case}_{label.replace(' ', '')}.mp4", SHIFT / name.format(case=case))
                 for label, name in REFS.items()]
        for label, dst, src in todo:
            if not src.exists():
                print("missing", src, flush=True)
                continue
            ref = dst.name.startswith(".ref_")
            if not ref and not dst.exists():
                shutil.copy2(src, DEST / (dst.name + ".part"))
                (DEST / (dst.name + ".part")).rename(dst)
            clip = src if ref else dst
            stem = f"ref_{case}_{label.replace(' ', '')}" if ref else dst.stem
            if not ref:
                ff("-i", str(clip), "-vf", r"select=eq(n\,152)", "-frames:v", "1", "-q:v", "3", str(DEST / "stills" / f"{stem}_frame152.jpg"))
            sel = rf"select=between(n\,150\,155),crop={BOX[case]}"
            ff("-i", str(clip), "-vf", sel + ",scale=iw*2:ih*2:flags=lanczos,tile=6x1", "-frames:v", "1", "-q:v", "2",
               str(DEST / "crops" / f"{stem}_face_f150-155_2x.jpg"))
            strip = DEST / "crops" / f".strip_{stem}.jpg"
            ff("-i", str(clip), "-vf", sel + f",tile=6x1,drawtext=text='{label}':x=10:y=8:fontsize=26:fontcolor=white:box=1:"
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
        (DEST / "crops" / f"box_{case}.txt").write_text(f"crop w:h:x:y = {BOX[case]}, frames 150-155, shown at 2x\n")


TIGHT = {"s6": (122, 136, 256, 256, 2), "ex4": (1200, 0, 464, 544, 1)}  # x, y, w, h in a 2x crop's tile, then enlarged


def tight():
    """The face alone, cut from each 2x crop (no new decode): s6 at 4x of the clip (the head is about 25 pixels
    across in the 1344x768 frame), ex4's rabbit at 2x; the six frames 150-155 as 3 columns x 2 rows."""
    from PIL import Image
    for case, (x, y, w, h, up) in TIGHT.items():
        for src in sorted((DEST / "crops").glob(f"*{case}*_face_f150-155_2x.jpg")):
            im = Image.open(src)
            tw = im.width // 6
            out = Image.new("RGB", (3 * w * up, 2 * h * up))
            for i in range(6):
                cut = im.crop((i * tw + x, y, i * tw + x + w, y + h)).resize((w * up, h * up), Image.LANCZOS)
                out.paste(cut, ((i % 3) * w * up, (i // 3) * h * up))
            out.save(src.with_name(src.name.replace("_2x.jpg", "_tight.jpg")), quality=92)
            print("tight", src.name, flush=True)


def shimmer(path, name, into, **more):
    if name in {r["clip"] for r in rows(into)}:
        return
    p = subprocess.run([sys.executable, str(HERE / "shimmer.py"), str(path)], capture_output=True, text=True, check=True)
    a = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_name",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout.strip()
    rec = json.loads(p.stdout.strip().splitlines()[-1])
    rec.update(clip=name, audio_codec=a, **more)
    with into.open("a") as h:
        h.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def numbers():
    for case, arm, src, dst in clips():
        if dst.exists():
            shimmer(dst, dst.name, DEST / "shimmer.jsonl", case=case, arm=arm)
    for name in ("D_ex4_s42.mp4", "T_ex4_s42.mp4"):
        shimmer(OLD / name, name, DEST / "refs.jsonl", case="ex4", source=str(OLD))
    print("numbers done", flush=True)


def times():
    """Render seconds of each timed clip: the pipeline call's wall time plus the export, and its parts: the prompt
    encode before the first forward, each stage's forwards (first-step set-up apart: a stage's first step minus the
    median of its later ones, 0 for a one-forward stage whose set-up cannot be told apart), the rest (decode etc.)."""
    out = {}
    for r in rows(OUT / "results.jsonl"):
        if r["kind"] != "timed":
            continue
        low, full = r["stage_steps"]
        st = r["step_s"]
        a, b = st[:low], st[low:]

        def split(x):
            if len(x) < 2:
                return {"forwards": len(x), "per_forward_s": None, "setup_s": None, "sum_s": round(sum(x), 3)}
            med = sorted(x[1:])[len(x[1:]) // 2] if len(x[1:]) % 2 else sum(sorted(x[1:])[len(x[1:]) // 2 - 1:len(x[1:]) // 2 + 1]) / 2
            return {"forwards": len(x), "per_forward_s": round(med, 3), "setup_s": round(x[0] - med, 3), "sum_s": round(sum(x), 3)}
        steps = sum(st)
        out[f"{r['key']}-{r['arm']}"] = {
            "render_s": round(r["wall_s"] + r["export_s"], 2), "pipeline_s": r["wall_s"], "export_s": r["export_s"],
            "encode_s": r["to_denoise_s"], "lowres": split(a), "full": split(b), "steps_s": round(steps, 3),
            "after_denoise_s": round(r["wall_s"] - r["to_denoise_s"] - steps, 3), "sections_s": r["sections_s"],
            "step_s": st, "handoff_sigma": r["handoff_sigma"], "video_sigmas": r["video_sigmas"], "job": r["job"],
            "load1": r.get("load1"), "programs_added": r["programs_added"],
        }
    (DEST / "times.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        print(k, v["render_s"], "=", v["encode_s"], "+", v["lowres"]["sum_s"], "+", v["full"]["sum_s"], "+", v["after_denoise_s"], "+", v["export_s"], v["sections_s"])


def page():
    v = json.loads((HERE / "verdict.json").read_text())
    sh = {r["clip"]: r for r in rows(DEST / "shimmer.jsonl")}
    t = json.loads((DEST / "times.json").read_text())
    body, table = [], []
    for case, text in CASES.items():
        body.append(f"<h2>{text}</h2><table border='1' cellpadding='6' style='border-collapse:collapse'><tr><th>arm (small + full forwards)</th>"
                    "<th>render s (as arms D and T are timed: no export)</th><th>shimmer</th><th>face holds (AI look)</th><th>clip</th><th>frames 150-155, 2x</th></tr>")
        for arm, label in ARMS.items():
            name = f"{case}-{arm}"
            face = v["face"][name]
            crop = f"crops/{name}_face_f150-155_2x.jpg"
            tight = crop.replace("_2x.jpg", "_tight.jpg")
            body.append(f"<tr><td>{label}<br>{v['split'][arm]}</td><td>{t[name]['pipeline_s']:.2f}<br>({t[name]['render_s']:.2f} with the export)</td>"
                        f"<td>{sh[name + '.mp4']['shimmer']:.3f}<br>detail {sh[name + '.mp4']['detail']}</td><td>{face}</td>"
                        f"<td><video controls preload='none' width='480' poster='stills/{name}_frame152.jpg' src='{name}.mp4'></video>"
                        f"<br><a href='{name}.mp4'>{name}.mp4</a></td>"
                        f"<td><a href='{crop}'><img src='{crop}' width='900' loading='lazy'></a><br><a href='{tight}'>the face alone, enlarged</a></td></tr>")
        for label in REFS:
            crop = f"crops/ref_{case}_{label.replace(' ', '')}_face_f150-155_2x.jpg"
            ref = v["refs"][case][label]
            tight = crop.replace("_2x.jpg", "_tight.jpg")
            body.append(f"<tr><td>{label} (dense single pass at 1344x768, task 1030's clip)</td><td>{ref['render_s']}</td><td>{ref['shimmer']}</td>"
                        f"<td>{ref['face']}</td><td><video controls preload='none' width='480' src='../shift/{REFS[label].format(case=case)}'></video></td>"
                        f"<td><a href='{crop}'><img src='{crop}' width='900' loading='lazy'></a><br><a href='{tight}'>the face alone, enlarged</a></td></tr>")
        body.append("</table>")
    for arm, label in ARMS.items():
        a, b = f"s6-{arm}", f"ex4-{arm}"
        table.append(f"{label}: forwards {v['split'][arm]} | render seconds {t[a]['pipeline_s']:.2f} (seed 6), {t[b]['pipeline_s']:.2f} (old case 4); "
                     f"with the export {t[a]['render_s']:.2f}, {t[b]['render_s']:.2f} | shimmer {sh[a + '.mp4']['shimmer']:.3f} (seed 6), "
                     f"{sh[b + '.mp4']['shimmer']:.3f} (old case 4) | face holds: {v['face'][a]} (seed 6), {v['face'][b]} (old case 4)")
    html = ("<!doctype html><meta charset='utf-8'><title>10Eros-Max v1.0 Turbo: card two-pass workflow</title>"
            "<body style='font-family:sans-serif;max-width:1700px'><h1>10Eros-Max v1.0 Turbo, 10 s at 1344x768, dense: small pass at 896x512, "
            f"hand-off, short full-size pass</h1><p>{v['summary']}</p><p>Face rule (written before any crop was opened): {v['rule']}</p>"
            "<p>The yes/no is an AI's look at the 2x crops of frames 150-155, not a person's. Every clip has its sound and plays alone.</p>"
            + "".join(body) + "<h2>Notes</h2><ul>" + "".join(f"<li>{n}</li>" for n in v["notes"]) + "</ul></body>")
    (DEST / "index.html").write_text(html)
    rec = ["Render seconds, part by part (reconcile: per-step x steps + stages = whole clip, residue named; seconds):"]
    for name, r in t.items():
        parts = []
        for st, what in ((r["lowres"], "896x512"), (r["full"], "1344x768")):
            if st["per_forward_s"]:
                rest = st["sum_s"] - st["forwards"] * st["per_forward_s"]
                parts.append(f"{st['forwards']} forwards at {what}: {st['forwards']} x {st['per_forward_s']:.3f} + {rest:.3f} set-up on the first = {st['sum_s']:.3f}")
            else:
                parts.append(f"1 forward at {what} with its set-up = {st['sum_s']:.3f}")
        sec = r["sections_s"]
        total = r["encode_s"] + r["lowres"]["sum_s"] + r["full"]["sum_s"] + r["after_denoise_s"]
        loose = (r["encode_s"] - sec["encoder"]) + (r["after_denoise_s"] - sec["vae"] - sec["audio"]) + abs(r["pipeline_s"] - total)
        rec.append(f"{name}: before the first forward {r['encode_s']:.3f} (text encoder {sec['encoder']:.3f}) + {parts[0]} + {parts[1]} + after the last forward "
                   f"{r['after_denoise_s']:.3f} (VAE decode {sec['vae']:.3f}, sound {sec['audio']:.3f}) = {total:.3f}; whole clip {r['pipeline_s']:.3f}; "
                   f"residue, in no named stage: {loose:.3f}; the mp4 export adds {r['export_s']:.3f}")
    text = [f"best arm: {v['best']}", *table, "", *v["beside"], "", *rec, "", "Face rule (written before any crop was opened): " + v["rule"],
            "The yes/no is an AI's look at the 2x crops of frames 150-155, not a person's. First read only: one seed a prompt.", "",
            *v["notes"], "", "The card's workflow settings and where our hand-off differs:", *v["card"]]
    (DEST / "CARD.txt.part").write_text("\n".join(text) + "\n")
    (DEST / "CARD.txt.part").rename(DEST / "CARD.txt")
    print("\n".join(text))


if __name__ == "__main__":
    {"numbers": numbers, "crops": crops, "tight": tight, "times": times, "page": page}[sys.argv[1]]()
