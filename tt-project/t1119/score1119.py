#!/usr/bin/env python3
"""t1119: shimmer_p90 of main / ltx-rt pairs already on disk (HyperFlow, LightX2V), CPU only, no device.

Rule: /home/smarton/fasth3/private/fine-noise/main-vs-ltx-rt/RULE.txt, the task 1119 addendum, appended before this ran.
  measure <scratch dir>   export B's lossless clips at crf 17 into clips/, cut the windows, run shimmer.py; a rerun
                          skips what shimmer1119.jsonl already holds
  table                   write SHIMMER.txt in the result folder from shimmer1119.jsonl
Run as: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1119/score1119.py measure <scratch dir>
"""
import json
import subprocess
import sys
from pathlib import Path

TOOL = "/home/smarton/chat-run/shimmer.py"  # read only, unchanged
F = Path("/home/smarton/fasth3/private/fine-noise/main-vs-ltx-rt")
R2 = Path("/home/smarton/fasth3/private/fine-noise/row2-main/clips")  # read only
HERE = Path(__file__).resolve().parent
OUT = HERE / "shimmer1119.jsonl"
X264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-threads", "2"]
QP0 = ["-c:v", "libx264", "-preset", "veryfast", "-qp", "0", "-pix_fmt", "yuv420p", "-threads", "2"]
WIN = (160, 0, 512, 256)
MODEL = {"hf": ("HyperFlow", 8), "lx": ("LightX2V", 4)}
MAIN_A, LTX_A = "main ef845e9eb28a", "ltx-rt 2c54fa19e0ee"
MAIN_B, LTX_B = "main a98a1131f38f", "ltx-rt 8f79ff9811f4"


def rows():
    """Every clip: pair id, side (main, ltxrt or beside), the crf 17 export, and for B the lossless source."""
    out = []
    for m in ("hf", "lx"):
        for s in (42, 43, 44):
            dsss = m == "lx" and s == 43
            pid = f"A-{m}-s{s}"
            out.append(dict(pair=pid, side="main", tree=MAIN_A, attn="all dense", clip=F / "clips" / f"main-{m}-ex4-s{s}.mp4"))
            name = f"ltxrt-box-lx-dsss-ex4-s{s}.mp4" if dsss else f"ltxrt-box-{m}-ex4-s{s}.mp4"
            out.append(dict(pair=pid, side="ltxrt", tree=LTX_A + " same driver", attn="Sol dsss" if dsss else "all dense",
                            clip=F / "clips" / name))
        for s in (42, 43):
            pid = f"B-{m}-s{s}"
            out.append(dict(pair=pid, side="main", tree=MAIN_B, attn="all dense", clip=F / "clips" / f"main-{m}-c4-s{s}.mp4",
                            src=R2 / "lossless" / f"main-{m}-c4-s{s}.mp4"))
            out.append(dict(pair=pid, side="ltxrt", tree=LTX_B + " exact math", attn="all dense",
                            clip=F / "clips" / f"ltxrt-exact-{m}-c4-s{s}.mp4", src=R2 / "ltx-rt" / "lossless" / f"{m}-exact-dense-c4-s{s}.mp4"))
            out.append(dict(pair=pid, side="beside", tree=LTX_B + " served math", attn="all dense",
                            clip=F / "clips" / f"ltxrt-servedmath-{m}-c4-s{s}.mp4",
                            src=R2 / "ltx-rt" / "lossless" / f"{m}-served-dense-c4-s{s}.mp4"))
    for r in out:
        _, m, s = r["pair"].split("-")
        r.update(set=r["pair"][0], model=MODEL[m][0], forwards=MODEL[m][1], seed=int(s[1:]),
                 counted=not (r["pair"] == "A-lx-s43" or r["side"] == "beside"))
    return out


def scale():
    """Scale rows (RULE.txt, the 21:02 PST line): ltx-rt only, case ex4, the stream's two models. No pair, no word."""
    return [dict(pair=f"S-{m}-s{s}", side="scale", tree=LTX_A + " same driver", attn="all dense", set="S", model=name,
                 forwards=8, seed=s, counted=False, clip=F / "clips" / f"ltxrt-box-{m}-ex4-s{s}.mp4")
            for m, name in (("m025", "Mystic 0.25"), ("v1t", "10Eros-Max Turbo")) for s in (42, 43, 44)]


def ff(*args):
    subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def probe(path):
    p = subprocess.run(["/usr/bin/ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                        "stream=codec_name,width,height,pix_fmt,nb_read_frames", "-of", "json", str(path)],
                       capture_output=True, text=True, check=True)
    return json.loads(p.stdout)["streams"][0]


def shim(path, cwd):
    p = subprocess.run([sys.executable, "-I", TOOL, str(path)], capture_output=True, text=True, cwd=cwd)
    if p.returncode != 0:
        raise SystemExit(f"score1119: shimmer.py failed on {path}: {p.stderr[-400:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def done():
    if not OUT.exists():
        return {}
    return {(d["clip"], d["region"]): d for d in map(json.loads, OUT.read_text().splitlines())}


def measure(scratch):
    scratch = Path(scratch)
    cwd = scratch / "cwd"
    cwd.mkdir(parents=True, exist_ok=True)
    have = done()
    for r in rows() + scale():
        clip = r["clip"]
        if "src" in r and not clip.exists():
            part = clip.with_suffix(".part.mp4")
            ff("-i", r["src"], "-map", "0:v:0", "-map", "0:a?", *X264, "-c:a", "copy", "-movflags", "+faststart", part)
            part.rename(clip)
            st = probe(clip)
            with open(F / "clips" / "index-1119.jsonl", "a") as f:
                f.write(json.dumps({"clip": clip.stem, "frames": int(st["nb_read_frames"]), "size": [st["width"], st["height"]],
                                    "from": str(r["src"]), "export": "x264 veryfast crf 17, no sharpen, yuv420p, sound copied",
                                    "bytes": clip.stat().st_size}) + "\n")
        for region in ("whole", "window"):
            if (clip.name, region) in have:
                continue
            path = clip
            if region == "window":
                x, y, w, h = WIN
                path = scratch / f"win-{clip.stem}.mp4"
                ff("-i", clip, "-an", "-vf", f"crop={w}:{h}:{x}:{y}", *QP0, path)
            m = shim(path, cwd)
            st = probe(clip)
            rec = {k: (str(v) if isinstance(v, Path) else v) for k, v in r.items() if k != "src"}
            rec.update(clip=clip.name, region=region, frames=int(st["nb_read_frames"]), shimmer_p90=m["shimmer_p90"],
                       shimmer=m.get("shimmer"), noise_rms=m.get("noise_rms"), detail=m.get("detail"))
            with open(OUT, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"score1119: {clip.name} {region} shimmer_p90 {m['shimmer_p90']}", flush=True)
            if region == "window":
                path.unlink()
    print("score1119: measure done", flush=True)


def word(ratio):
    return "less on main" if ratio < 0.85 else "more on main" if ratio > 1.15 else "on main too"


def cmp(a, b):
    """(ratio text, word) of one region. Rule lines of 20:47 PST 12-01: no ratio under an ltx-rt number of 0.005; none = no word."""
    if a is None or b is None:
        return "none", None
    if b < 0.005:
        return "-", "on main too" if a - b < 0.005 else "more on main"
    return f"{a / b:.2f}", word(a / b)


def fmt(v):
    return "none " if v is None else f"{v:.3f}"


def table():
    have = done()
    by = {}
    for r in rows():
        d = by.setdefault(r["pair"], {"row": r})
        d[r["side"]] = {g: have[(r["clip"].name, g)]["shimmer_p90"] for g in ("whole", "window")}
        d[r["side"] + "_row"] = r
    lines, tally = [], {}
    for pid, d in by.items():
        r, a, b = d["row"], d["main"], d["ltxrt"]
        (tw, ww), (tn, wn) = cmp(a["whole"], b["whole"]), cmp(a["window"], b["window"])
        near = [g for g, k in (("whole frame", "whole"), ("window", "window"))
                if None not in (a[k], b[k]) and abs(a[k] - b[k]) < 0.005]
        if r["set"] == "B" or wn is None:
            v, near = ww, [g for g in near if g == "whole frame"]
        elif ww is None:
            v, near = wn, [g for g in near if g == "window"]
        elif ww == wn:
            v = ww
        else:
            v = "mixed" if "less on main" in (ww, wn) else "on main too"
        v = v or "no word (the tool gave none)"
        counted = d["ltxrt_row"]["counted"]
        if counted:
            tally.setdefault(r["model"], []).append(v)
        note = (f", inside the measure's grain ({', '.join(near)})" if near else "") + (
            "" if counted else "  [not counted: the ltx-rt clip is Sol dsss]")
        kind = "start frame, ex4" if r["set"] == "A" else "text only, c4"
        lines.append(f"{pid:<9} {r['model']:<9} {r['forwards']} fwd  seed {r['seed']}  {kind:<16}  "
                     f"main {fmt(a['whole'])} / {fmt(a['window'])}   ltx-rt {fmt(b['whole'])} / {fmt(b['window'])}   "
                     f"ratio {tw} / {tn}   {v}{note}")
        if "beside" in d:
            c = d["beside"]
            lines.append(f"{'':<49}  beside, not counted: ltx-rt served math {fmt(c['whole'])} / {fmt(c['window'])}   "
                         f"ratio {cmp(a['whole'], c['whole'])[0]} / {cmp(a['window'], c['window'])[0]}")
    verdicts = []
    for model, vs in tally.items():
        top = max(sorted(set(vs)), key=vs.count)
        n = vs.count(top)
        verdicts.append(f"{model}: {top if n * 2 > len(vs) else 'mixed'} ({n} of {len(vs)} counted pairs"
                        + ("" if n == len(vs) else "; the others: " + ", ".join(v for v in vs if v != top)) + ")")
    sc = [f"{r['pair']:<11} {r['model']:<16} {r['forwards']} fwd  seed {r['seed']}  start frame, ex4  ltx-rt "
          + " / ".join(fmt(have[(r['clip'].name, g)]['shimmer_p90']) for g in ("whole", "window"))
          for r in scale() if (r["clip"].name, "whole") in have and (r["clip"].name, "window") in have]
    body = [
        "export: x264 veryfast crf 17, yuv420p, no sharpen, no scaling, on every clip of this table (one export; no arm at another)",
        "measure: shimmer_p90 of /home/smarton/chat-run/shimmer.py (3 decimals), whole frame / window x160 y0 512x256 (cut lossless from",
        "  the decoded export). 'none': the tool found fewer than 8 blocks with fine detail in the window.",
        "attention: every forward dense on every counted clip, on both trees (main has no Sol switch)",
        f"trees: A {MAIN_A} against {LTX_A} through the same driver (task 1109's clips);",
        f"       B {MAIN_B} against {LTX_B}'s all-dense exact-math arm (task 1060's clips)",
        "ratio: main / ltx-rt, whole frame / window; '-' where the ltx-rt number is under 0.005 (no ratio is formed there).",
        "words: RULE.txt, the task 1119 addendum: under 0.85 less on main, over 1.15 more on main, else on main too; A on whole",
        "  frame and window, B on the whole frame alone (different pictures from the same noise).",
        "",
        *lines,
        "",
        "verdict per model: " + "; ".join(verdicts),
        "",
        f"scale rows, {LTX_A} only (same driver, all dense, the same export and window; read after the table above, not",
        "  counted, no word): the scene of pairs A with the stream's two models",
        *sc,
        "",
    ]
    head, tail = ((HERE / n).read_text() if (HERE / n).exists() else "" for n in ("SHIMMER-head.txt", "SHIMMER-tail.txt"))
    (F / "SHIMMER.txt.part").write_text(head + "\n".join(body) + tail)
    (F / "SHIMMER.txt.part").rename(F / "SHIMMER.txt")
    print("\n".join(body))


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        measure(sys.argv[2])
    elif sys.argv[1] == "table":
        table()
    else:
        raise SystemExit(__doc__)
