"""post1292.py: task 1292's page and TABLE-BRACKET.txt over the clips that exist. CPU only; python -I through fasth3-cpu.
Every clip on the page is the same export: x264 veryfast crf 17 of the lossless yuv420p frames, 24 fps, no filter, no
sharpen. Under each clip a row of stills at the five frames of its level measure.
Level rows come from rows1292.py (RULE-SIZE.txt (i)), the bracket verdict from its 'bracket' mode (RULE-BRACKET.txt (B)),
the stage rows from cmp1292.py (stages.txt: RULE-SIZE.txt (ii) and RULE-BRACKET.txt (A)).
No time figure is read or written: boxtime.txt is read only for the 20 box-minute cap."""
import datetime
import json
import shutil
import subprocess
import zoneinfo
from pathlib import Path

import numpy as np

T = Path(__file__).resolve().parent
O = Path("/home/smarton/fasth3/data/t1292/out")
C = O / "cmp"
PAGE = Path("/home/smarton/fasth3/private/lx-ref-dark/bracket")
PY = "/home/smarton/fasth3/tt-metal/python_env/bin/python"
ENC = "-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24".split()
PST = zoneinfo.ZoneInfo("America/Los_Angeles")
SAME = "differs in the adapter file (v1.0 768p here, v0.1 in the workflow); our own prompt, pictures and seed (case ex4); our device pipeline, not ComfyUI"
CLIPS = {  # key: (words, lossless frames and record without suffix, width, height, frames, how it differs from the authors' workflow)
    "pin": ("job A: ltx-rt set like main at its default matmul pins (MINIMAX_H3_AGMM_MODE unset), seed 44, 1344x768 x 158, stage saves",
            O / "pin/pin-fp-d-s44", 1344, 768, 158, "differs in length (158 frames against the workflow's 124); the switches that set ltx-rt like main (HiFi2 matmuls, bf16 picture encoder, no step cache); " + SAME),
    "m44": ("job B: ltx-rt as it is, seed 44, 1344x768 x 141 (42 latent frames), the one length between 124 and 158",
            O / "brk/brk-bm-d-s44", 1344, 768, 141, "differs in length (141 frames against the workflow's 124); " + SAME),
    "l45": ("job B, extra: ltx-rt as it is, seed 45, 1344x768 x 158", O / "brk/brk-bl-e-s45", 1344, 768, 158, "differs in length (158 frames against the workflow's 124); " + SAME),
    "a45": ("job B, extra: ltx-rt as it is, seed 45, 1344x768 x 124", O / "brk/brk-ap-e-s45", 1344, 768, 124, "not in size or length (the workflow's 1344x768 x 124); " + SAME),
    "m45": ("job B, extra: ltx-rt as it is, seed 45, 1344x768 x 141", O / "brk/brk-bm-e-s45", 1344, 768, 141, "differs in length (141 frames against the workflow's 124); " + SAME),
}
ENDS = {  # the bracket's ends at seed 44, rendered by earlier tasks on the same commit and switches; measured again here, not judged again
    "a44": ("the bracket's upper end (task 1288, blx04 job 561): ltx-rt as it is, seed 44, 1344x768 x 124",
            Path("/home/smarton/fasth3/data/t1288/out/lxa/lxa-ap-d-s44"), 1344, 768, 124, "not in size or length (the workflow's 1344x768 x 124); " + SAME),
    "l44": ("the bracket's lower end (task 1227, blx04 job 477): ltx-rt as it is, seed 44, 1344x768 x 158",
            Path("/home/smarton/fasth3/data/t1227/out/lxd/lxd-fp-d-s44"), 1344, 768, 158, "differs in length (158 frames against the workflow's 124); " + SAME),
}
OLD = {  # partners of job A's difference videos; not judged again
    "main563": ("tt-metal main (task 1288, blx04 job 563)", Path("/home/smarton/fasth3/data/t1288/out/main-fp-d/main-fp-d-s44"), 1344, 768, 158, ""),
    "bal562": ("ltx-rt set like main with the balanced pins (task 1288, blx04 job 562)", Path("/home/smarton/fasth3/data/t1288/out/twin/twin-fp-d-s44"), 1344, 768, 158, ""),
}
PAIRS = [  # (file, left, right, words)
    ("pin-main-diff.mp4", "pin", "main563", "job A beside tt-metal main (job 563), same request and start noise"),
    ("pin-bal-diff.mp4", "pin", "bal562", "job A beside job 562 (the same request with MINIMAX_H3_AGMM_MODE=balanced), same start noise"),
]
OUT = []


def p(s=""):
    OUT.append(s)


def spec(k):
    return CLIPS.get(k) or ENDS.get(k) or OLD[k]


def have(k):
    _, base, w, h, n, _d = spec(k)
    y = Path(str(base) + ".yuv")
    return y.is_file() and y.stat().st_size == w * h * 3 // 2 * n and Path(str(base) + ".json").is_file()


def run(cmd):
    return subprocess.run(cmd, capture_output=True, check=True).stdout


def export(k):
    _, base, w, h, _n, _d = spec(k)
    out = C / f"{k}-crf17.mp4"
    if not out.is_file():
        tmp = C / f"{k}-crf17.tmp.mp4"
        run(["ffmpeg", "-v", "error", "-y", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", "24", "-i", str(base) + ".yuv", *ENC, str(tmp)])
        tmp.rename(out)
    return out


def reader(mp4):
    return subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(mp4), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)


def pair(out, left, right):  # frame by frame: [left | right] over [|d| x8 | |d| x2]
    if out.is_file():
        return True
    if not (have(left) and have(right)):
        return False
    _, _, w, h, _n, _d = spec(left)
    ra, rb = reader(export(left)), reader(export(right))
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
    p(f"TABLE-BRACKET.txt, task 1292, written {now} on blx04. The rule: RULE-BRACKET.txt beside this file (written 2026-12-03 20:09 PST, before any job),")
    p("which takes its measures from /home/smarton/fasth3/private/lx-ref-dark/size/RULE-SIZE.txt.")
    p("Base H3 transformer_ref with the LightX2V reference adapter minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors (sha256 e470d3043fb3...), strength 1.0,")
    p("4 forwards, Euler, shifts 12.0 / 3.0, case ex4 with both pictures as two plain references, 1344x768. ltx-rt commit 51a4e808fa4c. One case; seed 44, with seed 45 as an extra.")
    p("Measure: mean luma (Y, whole frame) per frame of the x264 veryfast crf 17 export (no sharpen) decoded back; 'holds' when the mean of five frames is 103 or more.")
    p("The pictures' mean luma is 125.05.")
    p()
    L = {}
    for k, (words, base, w, h, n, differs) in {**CLIPS, **ENDS}.items():
        if not have(k):
            if k in CLIPS:
                p(f"{k} ({words}): no clip")
            continue
        mp4 = export(k)
        rj = C / f"{k}-crf17.rows.json"
        line = run([PY, "-I", str(T / "rows1292.py"), "clip", k, str(base) + ".json", str(mp4), str(w), str(h)]).decode().strip()
        r = json.load(open(rj))
        r["line"], r["words"], r["differs"] = line, words, differs
        r["rendered"] = datetime.datetime.fromtimestamp(Path(str(base) + ".json").stat().st_mtime, PST).strftime("%Y-%m-%d %H:%M PST")
        L[k] = r
        shutil.copyfile(mp4, PAGE / f"{k}.mp4")
        sheet = PAGE / f"{k}-sheet.jpg"
        if not sheet.is_file():
            sel = "+".join(f"eq(n\\,{i})" for i in r["pick"])
            run(["ffmpeg", "-v", "error", "-y", "-i", str(mp4), "-vf", f"select='{sel}',scale=448:256,tile=5x1", "-frames:v", "1", str(sheet)])
    p("PART A. Does ltx-rt 'set like main' at its DEFAULT matmul pins match main's saved stages at forward 1?")
    p("(Job 562 ran the same request with MINIMAX_H3_AGMM_MODE=balanced and read 0.01083 / 0.999941 at forward 1 against main's job 563; the pass line is 1/128 = 0.0078.)")
    if "pin" in L:
        p(L["pin"]["line"] + " [beside: job 562 read 87.8/80.2/79.7/80.0/80.0, mean of the five 81.5, clip mean 79.9; main's job 563 76.6/81.4/80.0/80.4/80.5, 79.8, 80.4]")
    st = lines(C / "stages.txt")
    for x in st:
        p(x)
    if not st:
        p("no stage compare yet (stages.txt is not there)")
    p()
    p("PART B. Where between 124 and 158 frames does the level fall? (ltx-rt as it is, the load line of jobs 477 and 561.)")
    p("The pipeline takes only 17n + 5 frames, so 141 frames (42 latent frames) is the one length between 124 (37) and 158 (47).")
    for k in ("a44", "m44", "l44", "a45", "m45", "l45"):
        if k in L:
            p(L[k]["line"] + (" [an end of the bracket from an earlier task, measured again here: the rule's numbers are 110.2 and 78.7]" if k in ENDS else ""))
    rj = lambda k: str(C / f"{k}-crf17.rows.json") if k in L else "-"  # noqa: E731
    try:
        bl = run([PY, "-I", str(T / "rows1292.py"), "bracket", rj("m44"), rj("a45"), rj("l45"), rj("m45"), str(C / "bracket.json")]).decode().strip()
    except subprocess.CalledProcessError as e:
        bl = f"bracket: the verdict script failed ({e.stderr.decode()[-200:]})"
    (C / "bracket-line.txt").write_text(bl + "\n")
    p(bl)
    for x in lines(T / "STEP4.txt"):  # the code read of step 4, written by hand after the verdict
        p(x)
    p()
    p("MODEL CARD beside what each clip runs (sources read by task 1275; the copies sit under /home/smarton/fasth3/data/t1275/card-*):")
    p("- Authors' Ref2VA ComfyUI workflow video_minimax_h3_ref2v_lightx2v_turbo.json (it loads the v0.1 adapter): 1344x768 x 124 frames, reference resize 'match',")
    p("  MiniMaxH3SigmaShift 12 / 3, BasicScheduler simple with 4 steps, euler, strength 1. No card row or workflow runs 141 or 158 frames.")
    p("- Every clip here: the v1.0 768p adapter file at strength 1.0, Euler, 4 forwards, shifts 12.0 / 3.0, case ex4, 1344x768.")
    for k, r in L.items():
        p(f"- {k} ({r['frames']} frames, seed {45 if k.endswith('45') else 44}) against the workflow: {r['differs']}.")
    p()
    box = [x.split() for x in lines(O / "boxtime.txt")]
    tot = sum(int(x[2]) for x in box if len(x) > 2 and x[2].isdigit())
    p("JOBS (blx04's broker, one model load each, preemptable, limit 600 s): " + "; ".join(f"job {x[0]} ({x[1]})" for x in box if len(x) > 1) + f". Box-minutes used: {tot / 60:.1f} of 20; 2 jobs at most.")
    p("LIMITS: one case (ex4); the verdict of part B is seed 44's, one clip; seed 45 is a second read said apart. One run per shape. The level is the mean luma of the")
    p("served export; no VBench was ordered. No person watched the clips: the reads are numbers, and where stills are described, a model's read of the contact sheets.")
    p("No claim that the model is right or fixed comes from this table.")
    (PAGE / "TABLE-BRACKET.txt").write_text("\n".join(OUT) + "\n")
    made = []
    for f, left, right, words in PAIRS:
        try:
            if pair(PAGE / f, left, right):
                made.append((f, left, words))
        except Exception as e:  # a failed difference video is said on the page, the rest is still written
            made.append((None, left, f"{words}: the difference video failed ({type(e).__name__})"))
    json.dump({"clips": L, "pairs": [m[0] for m in made], "bracket": bl}, open(C / "page.json", "w"), indent=1)
    esc = lambda s: str(s).replace("&", "&amp;").replace("<", "&lt;")  # noqa: E731
    h = ["<!doctype html><meta charset=utf-8><title>LightX2V reference clip of ex4: the stage job at default pins, and the level between 124 and 158 frames</title>",
         "<style>body{font:14px sans-serif;max-width:1400px;margin:1em auto}video,img{max-width:100%}pre{white-space:pre-wrap;background:#f4f4f4;padding:8px}</style>",
         "<h1>LightX2V plain-reference clip of case ex4: ltx-rt at its default matmul pins against main, and where between 124 and 158 frames the level falls</h1>",
         f"<p>Written {now}. Base H3 with the LightX2V reference adapter, 4 forwards, Euler, shifts 12 / 3, both pictures as plain references, 1344x768. Every clip is the "
         "same export: x264 veryfast crf 17 of the lossless frames, 24 fps, no sharpen. The pictures' mean luma is 125.05. Under each clip: stills at the five frames of its "
         "level measure. No person watched these clips; the reads are numbers. No claim that the model is right or fixed comes from this page.</p>",
         "<h2>Table</h2><pre>" + esc("\n".join(OUT)) + "</pre>", "<p><a href=TABLE-BRACKET.txt>TABLE-BRACKET.txt</a>, <a href=RULE-BRACKET.txt>RULE-BRACKET.txt</a>, "
         "<a href=../size/RULE-SIZE.txt>RULE-SIZE.txt</a></p>", "<h2>Clips</h2>"]
    for k in ("pin", "a44", "m44", "l44", "a45", "m45", "l45"):
        if k not in L:
            continue
        r = L[k]
        h.append(f"<h3>{esc(r['words'])}</h3><p>rendered {r['rendered']} on blx04 (broker job {r['job']}), commit {esc(str(r['commit'])[:12])}, {esc(r['size'])} x {r['frames']} frames; "
                 f"mean luma at frames {'/'.join(map(str, r['pick']))}: {'/'.join(map(str, r['five']))}, mean of the five {r['mean_of_five']}. "
                 f"Against the authors' workflow: {esc(r['differs'])}.</p>"
                 f"<video controls loop muted src={k}.mp4></video><br><img src={k}-sheet.jpg><p>stills: frames {', '.join(map(str, r['pick']))}</p>")
        for f, left, words in made:
            if left == k:
                h.append(f"<p>difference video (the clip beside its partner on top, the absolute difference times 8 and times 2 below): {esc(words)}</p>"
                         + (f"<video controls loop muted src={f}></video>" if f else ""))
    (PAGE / "index.html").write_text("\n".join(h) + "\n")
    print(f"POST1292: table {len(OUT)} lines, clips {list(L)}, difference videos {[m[0] for m in made]}")
    print("\n".join(x[:300] for x in OUT[-5:]))


if __name__ == "__main__":
    main()
