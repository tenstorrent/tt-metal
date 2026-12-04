"""post1288.py: task 1288's page and TABLE-SIZE.txt over the clips that exist. CPU only; python -I through fasth3-cpu.
Every clip on the page is the same export: x264 veryfast crf 17 of the lossless yuv420p frames, 24 fps, no filter, no
sharpen. Below each clip its difference video: the clip beside its partner on top, |difference| x8 and x2 below.
Level rows come from rows1288.py (RULE-SIZE.txt (i)), the stage rows from cmp1288.py (stages.txt, RULE-SIZE.txt (ii)).
No time figure is read or written: boxtime.txt is read only for the 30 box-minute cap."""
import datetime
import json
import os
import shutil
import subprocess
import sys
import zoneinfo
from pathlib import Path

import numpy as np

T = Path(__file__).resolve().parent
O = Path("/home/smarton/fasth3/data/t1288/out")
C = O / "cmp"
PAGE = Path("/home/smarton/fasth3/private/lx-ref-dark/size")
PY = "/home/smarton/fasth3/tt-metal/python_env/bin/python"
ENC = "-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24".split()
PST = zoneinfo.ZoneInfo("America/Los_Angeles")
CLIPS = {  # key: (words, lossless frames and record without suffix, width, height, frames)
    "a": ("clip (a): 1344x768 x 124, the shape of the authors' own workflow, shifts 12 / 3", O / "lxa/lxa-ap-d-s44", 1344, 768, 124),
    "b": ("clip (b): 1152x640 x 158, shifts 12 / 3", O / "lxa/lxa-mp-d-s44", 1152, 640, 158),
    "twin": ("part B, ltx-rt set like main: job 540's request again with the stage saves", O / "twin/twin-fp-d-s44", 1344, 768, 158),
    "main": ("part B, tt-metal main: job 514's request again with the stage saves", O / "main-fp-d/main-fp-d-s44", 1344, 768, 158),
}
OLD = {  # earlier clips, shown only as partners of a difference video; not judged again
    "ours477": ("task 1227's full-size clip, 1344x768 x 158 at 12 / 3 (blx04 job 477)", "/home/smarton/fasth3/data/t1227/out/lxd/lxd-fp-d-s44", 1344, 768, 158),
    "twin540": ("task 1275's twin (blx04 job 540)", "/home/smarton/fasth3/data/t1275/out/twin/twin-fp-d-s44", 1344, 768, 158),
    "main514": ("task 1257's clip of main (blx04 job 514)", "/home/smarton/fasth3/data/t1257/out/main-fp-d/main-fp-d-s44", 1344, 768, 158),
}
PAIRS = [  # (file, left, right, scale the right to the left's size, words)
    ("a-diff.mp4", "a", "ours477", False, "clip (a) beside the full-size 158-frame clip of job 477 (its first 124 frames; another length, so another start noise)"),
    ("b-diff.mp4", "b", "ours477", True, "clip (b) beside the full-size clip of job 477 scaled to 1152x640 (bicubic; another size, so another start noise and a slightly other framing)"),
    ("twin-diff.mp4", "twin", "main", False, "ltx-rt set like main beside tt-metal main, this task's two jobs, same request and start noise"),
    ("main-diff.mp4", "main", "main514", False, "tt-metal main, this task's job beside job 514 (the repeat check)"),
    ("twin-repeat-diff.mp4", "twin", "twin540", False, "ltx-rt set like main, this task's job beside job 540 (the repeat check)"),
]
OUT = []


def p(s=""):
    OUT.append(s)


def spec(k):
    return CLIPS.get(k) or OLD[k]


def have(k):
    _, base, w, h, n = spec(k)
    y = Path(str(base) + ".yuv")
    return y.is_file() and y.stat().st_size == w * h * 3 // 2 * n


def run(cmd):
    return subprocess.run(cmd, capture_output=True, check=True).stdout


def export(k):
    _, base, w, h, _n = spec(k)
    out = C / f"{k}-crf17.mp4"
    if not out.is_file():
        tmp = C / f"{k}-crf17.tmp.mp4"
        run(["ffmpeg", "-v", "error", "-y", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", "24", "-i", str(base) + ".yuv", *ENC, str(tmp)])
        tmp.rename(out)
    return out


def reader(mp4, w, h, scale):
    vf = ["-vf", f"scale={w}:{h}:flags=bicubic"] if scale else []
    return subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(mp4), *vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)


def pair(out, left, right, scale):  # frame by frame: [left | right] over [|d| x8 | |d| x2]
    if out.is_file():
        return True
    if not (have(left) and have(right)):
        return False
    _, _, w, h, _n = spec(left)
    ra, rb = reader(export(left), w, h, False), reader(export(right), w, h, scale)
    tmp = str(out)[:-4] + ".tmp.mp4"
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2 * w}x{2 * h}", "-r", "24", "-i", "-", *ENC, tmp], stdin=subprocess.PIPE)
    n = w * h * 3
    while True:
        a, b = ra.stdout.read(n), rb.stdout.read(n)
        if len(a) < n or len(b) < n:
            break
        a, b = np.frombuffer(a, np.uint8).reshape(h, w, 3), np.frombuffer(b, np.uint8).reshape(h, w, 3)
        d = np.abs(a.astype(np.int16) - b.astype(np.int16))
        enc.stdin.write(np.concatenate([np.concatenate([a, b], axis=1), np.concatenate([np.clip(d * 8, 0, 255), np.clip(d * 2, 0, 255)], axis=1).astype(np.uint8)], axis=0).tobytes())
    enc.stdin.close()
    ok = enc.wait() == 0
    for r in (ra, rb):
        r.stdout.close(); r.wait()
    if ok:
        Path(tmp).rename(out)
    return ok


def lines(path, cap=400):
    return [x.rstrip("\n") for x in open(path)][:cap] if Path(path).is_file() else []


def main():
    C.mkdir(parents=True, exist_ok=True); PAGE.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now(PST).strftime("%Y-%m-%d %H:%M PST")
    p(f"TABLE-SIZE.txt, task 1288, written {now} on blx04. The rule: RULE-SIZE.txt beside this file (written 2026-12-03 18:29 PST, before any job).")
    p("Base H3 transformer_ref with the LightX2V reference adapter minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors (sha256 e470d3043fb3...), strength 1.0,")
    p("4 forwards, Euler, shifts 12.0 / 3.0, seed 44, case ex4 with both pictures as two plain references. One seed, one case.")
    p("Measure: mean luma (Y, whole frame) per frame of the x264 veryfast crf 17 export (no sharpen) decoded back; 'holds' when the mean of five frames is 103 or more.")
    p()
    L = {}
    for k, (words, base, w, h, n) in CLIPS.items():
        if not have(k):
            p(f"{k} ({words}): no clip")
            continue
        mp4 = export(k)
        rj = C / f"{k}-crf17.rows.json"
        line = run([PY, "-I", str(T / "rows1288.py"), "clip", k if k in ("twin", "main") else f"clip ({k})", str(base) + ".json", str(mp4), str(w), str(h)]).decode().strip()
        r = json.load(open(rj))
        r["line"], r["words"] = line, words
        r["rendered"] = datetime.datetime.fromtimestamp(Path(str(base) + ".json").stat().st_mtime, PST).strftime("%Y-%m-%d %H:%M PST")
        L[k] = r
        shutil.copyfile(mp4, PAGE / f"{k}.mp4")
        sheet = PAGE / f"{k}-sheet.jpg"
        if not sheet.is_file():
            sel = "+".join(f"eq(n\\,{i})" for i in [0, 8, 24, 120, n - 1])
            run(["ffmpeg", "-v", "error", "-y", "-i", str(mp4), "-vf", f"select='{sel}',scale=448:256,tile=5x1", "-frames:v", "1", str(sheet)])
    p("PART A. Does the level fall with picture size alone or with rows (size times length)?")
    for k in ("a", "b"):
        if k in L:
            p(L[k]["line"])
    for x in lines(C / "size-line.txt"):
        p(x)
    if "a" in L:
        y = L["a"]
        p(f"clip (a) beside its own start: frame 0 {y['five'][0]}, last frame {y['five'][-1]} (the five frames fall by {y['five'][0] - y['five'][-1]:.1f} over the clip; the lowest frame is {y['lowest'][0]} at {y['lowest'][1]}).")
    p("Beside them, from task 1275's table (not judged again): 1344x768 x 158 (job 477) mean of five 78.7 low, 47376 video rows; 896x512 x 158 (job 533) 118.8 holds,")
    p("21056 video rows (0.444); 448x256 gave 113 to 116. Clip (b)'s pictures went in through the pipeline's own 'match' resize (a 40x70 latent each, 1400 rows, about 1120x640);")
    p("task 1275's 896x512 clip used pictures resized beforehand to exactly 896x512.")
    p()
    p("PART B. ltx-rt set like main (a) against tt-metal main (b), same request and start noise, stage by stage.")
    for k in ("twin", "main"):
        if k in L:
            p(L[k]["line"] + " [numbers only: this arm was judged in task 1275]")
    st = lines(C / "stages.txt")
    for x in st:
        p(x)
    if not st:
        p("no stage compare yet (stages.txt is not there)")
    stw = lines(Path(__file__).resolve().parent / "STW.txt") if st else []
    if stw:
        p()
        for x in stw:
            p(x)
    p()
    p("MODEL CARD beside what each clip runs (sources read by task 1275, table in tt-project/t1275/NOTES.md lines 14-23; the copies sit under /home/smarton/fasth3/data/t1275/card-*):")
    p("- Authors' Ref2VA ComfyUI workflow video_minimax_h3_ref2v_lightx2v_turbo.json (it loads the v0.1 adapter): 1344x768 x 124 frames, reference resize 'match',")
    p("  MiniMaxH3SigmaShift 12 / 3, BasicScheduler simple with 4 steps, euler, strength 1.")
    p("- LightX2V GitHub README (ModelTC/MiniMax-H3-Turbo), model table, row 'Ref2VA Turbo 4-step v0.1' (the only Ref2VA row): 544p mixed aspect, shifts 12 / 3, 4 steps.")
    p("- inference_minimax_h3.py lines 76-77: DEFAULT_VIDEO_SHIFT 12.0, DEFAULT_AUDIO_SHIFT 3.0. No card row names our v1.0 768p file.")
    p("- Every clip here: the v1.0 768p adapter file at strength 1.0, Euler, 4 forwards, shifts 12.0 / 3.0 (video sigmas 1, 0.97297, 0.92308, 0.8, 0), seed 44, case ex4.")
    p("- Clip (a): 1344x768 x 124, the workflow's size and length. Differences from the workflow: the adapter file (v1.0 768p here, v0.1 there); our own prompt,")
    p("  pictures and seed (case ex4), not the workflow's; our device pipeline, not ComfyUI.")
    p("- Clip (b): 1152x640 x 158. Differences: the size and the length (no card row or workflow runs 1152x640 or 158 frames), and the same three as clip (a).")
    p("- Part B's two clips: 1344x768 x 158, the workflow's size at a longer length (158 against its 124), and the same three as clip (a).")
    p()
    box = [x.split() for x in lines(O / "boxtime.txt")]
    tot = sum(int(x[2]) for x in box if len(x) > 2 and x[2].isdigit())
    p("JOBS (blx04's broker, one model load each, preemptable, limit 600 s): " + "; ".join(f"job {x[0]} ({x[1]})" for x in box if len(x) > 1) + f". Box-minutes used: {tot / 60:.1f} of 30.")
    p("LIMITS: one seed (44), one case (ex4), one run per shape. The level is the mean luma of the served export; no VBench was ordered. No person watched the clips:")
    p("the reads are numbers, and where stills are described, a model's read of the contact sheets.")
    (PAGE / "TABLE-SIZE.txt").write_text("\n".join(OUT) + "\n")
    made = []
    for f, left, right, scale, words in PAIRS:
        try:
            if pair(PAGE / f, left, right, scale):
                made.append((f, left, words))
        except Exception as e:  # a failed difference video is said on the page, the rest is still written
            made.append((None, left, f"{words}: the difference video failed ({type(e).__name__})"))
    json.dump({"clips": L, "pairs": [m[0] for m in made]}, open(C / "page.json", "w"), indent=1)
    esc = lambda s: str(s).replace("&", "&amp;").replace("<", "&lt;")  # noqa: E731
    h = ["<!doctype html><meta charset=utf-8><title>LightX2V reference clip of ex4: size or rows, and the first stage that parts from main</title>",
         "<style>body{font:14px sans-serif;max-width:1400px;margin:1em auto}video,img{max-width:100%}pre{white-space:pre-wrap;background:#f4f4f4;padding:8px}</style>",
         "<h1>LightX2V plain-reference clip of case ex4: does the level fall with size or with rows, and where ltx-rt parts from main</h1>",
         f"<p>Written {now}. Base H3 with the LightX2V reference adapter, 4 forwards, Euler, shifts 12 / 3, seed 44, both pictures as plain references. Every clip is the "
         "same export: x264 veryfast crf 17 of the lossless frames, 24 fps, no sharpen. The pictures' mean luma is 125.05. Below each clip is its difference video: the clip "
         "beside its partner on top, the absolute difference times 8 (left) and times 2 (right) below. No person watched these clips; the reads are numbers.</p>",
         "<h2>Table</h2><pre>" + esc("\n".join(OUT)) + "</pre>", "<p><a href=TABLE-SIZE.txt>TABLE-SIZE.txt</a>, <a href=RULE-SIZE.txt>RULE-SIZE.txt</a></p>", "<h2>Clips</h2>"]
    for k, r in L.items():
        h.append(f"<h3>{esc(r['words'])}</h3><p>rendered {r['rendered']} on blx04 (broker job {r['job']}), commit {esc(str(r['commit'])[:12])}, {esc(r['size'])} x {r['frames']} frames; "
                 f"mean luma at frames {'/'.join(map(str, r['pick']))}: {'/'.join(map(str, r['five']))}, mean of the five {r['mean_of_five']}</p>"
                 f"<video controls loop muted src={k}.mp4></video><br><img src={k}-sheet.jpg><p>stills: frames 0, 8, 24, 120 and the last</p>")
        for f, left, words in made:
            if left == k:
                h.append(f"<p>difference video: {esc(words)}</p>" + (f"<video controls loop muted src={f}></video>" if f else ""))
    (PAGE / "index.html").write_text("\n".join(h) + "\n")
    print(f"POST1288: table {len(OUT)} lines, clips {list(L)}, difference videos {[m[0] for m in made]}")
    print("\n".join(x[:300] for x in OUT[-4:]))


if __name__ == "__main__":
    main()
