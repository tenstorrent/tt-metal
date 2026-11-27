#!/usr/bin/env python3
"""Task 832: build the side-by-side sheet of the low-res first steps rows.

Copies the frame sheets and the clips of the eight phases into SHEET/png and SHEET/mp4 and
writes SHEET/index.html: per phase the timed rows, the look, VBench and the audio numbers.

usage: sheet832.py <data dir (t832)> <exabox runs dir> <sheet dir> "<HH:MM PST Mon DD>"
"""
import html
import pathlib
import shutil
import sys

ARMS = {
    "k0": "default: every forward at 1344x768",
    "k2s23": "first 2 forwards at 896x512",
    "k3s23": "first 3 forwards at 896x512",
    "k3s12": "first 3 forwards at 672x384",
    "k4s23": "first 4 forwards at 896x512",
    "k24s23": "first 24 forwards at 896x512",
}

VERDICT = (
    "verdict: PSNR/PCC/audio cosine are a first pass; video: VBench not worse than dense plus a side-by-side "
    "look (visible artifacts or tile seams fail); audio: its own quality (loudness, clipping, noise, "
    "speech/sync where there is speech) for dense and the arm alike, not similarity to dense; a first-pass "
    "miss is reported, never a drop"
)

# phase folder, run folder prefix, model, clip, title, look, VBench, audio
PHASES = [
    (
        "eros_f158_sol", "t832-eros158", "10Eros-Max", "6 s",
        "10Eros-Max, 6 s (158 frames), Sol, 4 forwards, seeds 0-4 (job 241788)",
        "First 2 at 896x512: clean on all 5 seeds, as sharp as the default or sharper; a green lens-flare spot "
        "near the sun on seed 3. PASSES.\n"
        "First 3 at 896x512: clean on all 5 seeds; soft on seeds 0 and 4, like the default; a green lens flare "
        "on seed 3. PASSES.\n"
        "First 3 at 672x384: sharper and higher contrast, but a harsher, painted look, with small artifacts on "
        "3 of 5 seeds: green specks on the fox's face (seeds 1 and 3), thin white lines on the legs (seed 4); "
        "a heart-shaped breath cloud on seed 2. DOES NOT PASS.\n"
        "No tile seams in any row.",
        "Change against the default, mean of 5 seeds (worst seed): first 2 at 896x512: subject +0.004 (-0.010), "
        "background +0.005 (-0.001), imaging +0.039 (+0.025), motion smoothness -0.0001, dynamic degree 0.8 "
        "against 0.8. First 3 at 896x512: subject +0.002 (-0.011), background -0.001 (-0.016), imaging +0.051 "
        "(+0.022), motion smoothness -0.0003, dynamic degree 1.0 against 0.8. First 3 at 672x384: subject "
        "+0.000 (-0.021), background +0.002 (-0.015), imaging +0.056 (+0.035), motion smoothness -0.0023, "
        "dynamic degree 1.0 against 0.8. Not worse than the default on any arm.",
        "Raw audio, before export (mean of 5 seeds): default -35.3 LUFS; first 2 at 896x512 -33.5 (+1.9 LU); "
        "first 3 at 896x512 -33.3 (+2.0 LU); first 3 at 672x384 -40.0 (-4.6 LU, 3 of 5 clips near silent). "
        "No clipped samples in any clip. No speech in this prompt.",
    ),
    (
        "eros_f243_sol", "t832-eros243", "10Eros-Max", "10 s",
        "10Eros-Max, 10 s (243 frames), Sol, 4 and 8 forwards, seed 0 only (job 241550)",
        "4 forwards: the default and the arm are both soft; the arm is not worse. Passes on this one seed.\n"
        "8 forwards: both arms (first 2 and first 4 at 896x512) show a green lens-flare spot on the fox's "
        "forehead, larger with first 4; the default has none. FLAG on one seed.\n"
        "No tile seams. One seed only: see task 789's sheet for 5 seeds of the 10 s clip.",
        "One seed, change against the default: 4 forwards, first 2: subject +0.004, background -0.014, imaging "
        "+0.039. 8 forwards, first 2: +0.006, +0.034, +0.061; first 4: +0.004, +0.026, +0.079. Task 789's 10 s "
        "clips (5 seeds) score level with the default: within 0.01 on every mean.",
        "Raw audio, seed 0: every clip is near silent, the default too. 4 forwards: default -47.6 LUFS, arm "
        "-51.1 (-3.5 LU). 8 forwards: default -43.9, first 2 -48.2 (-4.3 LU), first 4 -46.7 (-2.8 LU). No "
        "clipping. Task 853: after sulphur's export these stay about 3.4 LU under the default.",
    ),
    (
        "hyperflow_f158_sol", "t832-hyperflow158", "HyperFlow", "6 s",
        "HyperFlow, 6 s, Sol, 8 forwards, seeds 0 and 1 (job 241736)",
        "Both arms clean and sharp on both seeds. PASSES. No tile seams.",
        "Mean of 2 seeds (worst seed): first 2: subject +0.006 (+0.004), background +0.005 (-0.000), imaging "
        "+0.037 (+0.035). First 4: subject -0.013 (-0.038), background -0.003 (-0.004), imaging +0.059 "
        "(+0.040).",
        "Raw audio: default -36.9, -38.2 LUFS; first 2 -37.4, -40.5 (mean -1.4 LU; seed 1 near silent); first "
        "4 -33.1, -37.7 (mean +2.2 LU). No clipping.",
    ),
    (
        "hyperflow_f243_sol", "t832-hyperflow243", "HyperFlow", "10 s",
        "HyperFlow, 10 s, Sol, 8 forwards, seeds 0 and 1 (job 241797)",
        "Both arms clean and sharp on both seeds; first 4 on seed 0 has a faint, still green flare over the "
        "trees at the left. PASSES. No tile seams.",
        "Mean of 2 seeds (worst seed): first 2: subject -0.004 (-0.017), background -0.019 (-0.020), imaging "
        "+0.045 (+0.021). First 4: subject -0.027 (-0.034), background -0.009 (-0.019), imaging +0.030 "
        "(+0.021).",
        "Raw audio: default -38.2, -36.0 LUFS; first 2 -40.4 (near silent), -39.0 (mean -2.6 LU); first 4 "
        "-37.1, -35.1 (mean +1.0 LU; seed 0 has a 7.4 dB higher noise floor). No clipping.",
    ),
    (
        "lightx2v_f158_sol", "t832-lightx2v158", "LightX2V", "6 s",
        "LightX2V 4-step, 6 s, Sol, 4 forwards, seeds 0 and 1 (job 241722)",
        "The arm draws marks on the fox on both seeds. Seed 0: red line strokes on the forehead and between "
        "the ears in both frames (the default has one tiny white speck in one frame). Seed 1: a tag-like black "
        "and white object on the chest in both frames, and a greenish nose. FAILS (visible artifacts). No "
        "tile seams.",
        "Mean of 2 seeds (worst seed): subject +0.015 (+0.009), background +0.029 (-0.001), imaging +0.040 "
        "(-0.005). VBench does not see the marks.",
        "Raw audio: default -32.8, -34.7 LUFS; arm -36.3, -32.3 (mean -0.6 LU). No clipping.",
    ),
    (
        "lightx2v_f243_sol", "t832-lightx2v243", "LightX2V", "10 s",
        "LightX2V 4-step, 10 s, Sol, 4 forwards, seeds 0 and 1 (job 241796)",
        "The arm draws marks on the fox on both seeds. Seed 0: green marks beside the ears, a ring on the "
        "nose, and a soft, smeared face in the right frame. Seed 1: orange horn-like strokes beside the ears "
        "in the left frame. FAILS (visible artifacts). No tile seams.",
        "Mean of 2 seeds (worst seed): subject +0.020 (-0.002), background +0.003 (-0.016), imaging +0.063 "
        "(+0.052). VBench does not see the marks.",
        "Raw audio: default -34.5, -37.6 LUFS; arm -31.2, -35.4 (mean +2.8 LU). No clipping.",
    ),
    (
        "base_f158_dense", "t832-base158", "standard H3", "6 s",
        "Standard MiniMax H3, 6 s, dense, 49 forwards, seeds 0 and 1 (job 241778)",
        "Seed 0: the arm is coherent; a small red mark at the fox's eye in the right frame (the default has "
        "red and green flare dots in the background). Seed 1: the arm is softer and darker than the default, "
        "no artifact. MIXED: no clear artifact, 2 seeds. No tile seams.",
        "Mean of 2 seeds (worst seed): subject -0.007 (-0.018), background -0.021 (-0.031), imaging +0.004 "
        "(-0.014).",
        "Raw audio: default -30.9, -35.3 LUFS; arm -29.9, -33.0 (mean +1.7 LU). No clipping.",
    ),
    (
        "base_f243_dense", "t832-base243", "standard H3", "10 s",
        "Standard MiniMax H3, 10 s, dense, 49 forwards, seeds 0 and 1 (job 241853)",
        "Seed 0: the arm draws tower-like or scaffold-like structures in the tree line in both frames, and a "
        "green dot on the fox's leg in three of the five overview frames. Seed 1: clean, purple flares in the "
        "background. FLAG: one clear artifact in two seeds. No tile seams.",
        "Mean of 2 seeds (worst seed): subject +0.013 (-0.013), background +0.000 (-0.004), imaging -0.001 "
        "(-0.038).",
        "Raw audio: default -32.6, -30.9 LUFS; arm -32.5, -32.6 (mean -0.8 LU). No clipping.",
    ),
]

ROW_NOTES = {
    "base_f243_dense": "The default row above is seed 0, whose first step had 17 compiles (5.16 s against 2.81 s). "
    "Clean, seed 1: default 133.71 s = start 0.12 + 49 x 2.691 + rest 1.74 (VAE 1.44), residue -0.019; arm 88.57 s = "
    "start 0.21 + 24 x 0.807 + switch 0.14 + 25 x 2.684 + rest 1.78 (VAE 1.45), residue -0.027; saved 45.14 s.",
    "eros_f158_sol": "In the 'first 3' rows the switch sits inside the one full-size forward (0.971 and 0.976 s "
    "against 0.816 s).",
}

CSS = """
body{font:14px/1.45 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:24px;color:#1b1b1b;background:#fafafa}
h1{font-size:22px;margin:0 0 6px}h2{font-size:17px;margin:28px 0 8px}h3{font-size:15px;margin:22px 0 6px}
table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #c9c9c9;padding:4px 7px;vertical-align:top;text-align:left}
th{background:#eee}.box{background:#fff;border:1px solid #c9c9c9;padding:10px 14px;margin:10px 0;max-width:1250px}
.look{background:#fffbe6;border-left:4px solid #d4b106;padding:8px 12px;margin:8px 0;max-width:1250px;white-space:pre-wrap}
.small{font-size:12.5px;color:#555}img.t{max-width:1350px;width:100%;border:1px solid #999}
.vr{display:flex;gap:6px;max-width:1900px;margin:8px 0}.v{flex:1}video{width:100%;border:1px solid #999}
"""


def table_rows(table_md, model, clip):
    head, rows = None, []
    for line in table_md.read_text().splitlines():
        if not line.startswith("|") or line.startswith("|---"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if head is None:
            head = cells
        elif cells[0] == model and cells[1] == clip:
            rows.append(cells)
    return head, rows


def html_table(head, rows):
    out = ["<table><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in head) + "</tr>"]
    for r in rows:
        out.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>")
    out.append("</table>")
    return "\n".join(out)


def main():
    data, runs, sheet, stamp = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), sys.argv[4]
    (sheet / "png").mkdir(parents=True, exist_ok=True)
    body = [
        "<h1>Low-res first steps: the first forwards at 896x512 (or 672x384) beside the default, four models</h1>",
        f"<div class='small'>FastH3 task 832 · page written {html.escape(stamp)} · exabox nodes bh-glx-120-a06u08 and "
        "bh-glx-120-a07u02, Blackhole Galaxy 4x8 · 1344x768 · prompt: a fox walking toward the camera on snow · the "
        "switch is MINIMAX_H3_LOWRES_STEPS / MINIMAX_H3_LOWRES_SCALE (task 848, on origin/ltx-rt at 3f6678aa7ed), "
        "off by default · rows ran on task 789's head d2306e205dc8</div>",
        f"<div class='box'>{html.escape(VERDICT)}<br>reconcile: per-step x steps + stages = whole clip, residue named"
        "<br><br><b>Result at 896x512.</b> 10Eros-Max 6 s (5 seeds) and HyperFlow pass the look and VBench. LightX2V "
        "fails the look on 4 of 4 clips (marks drawn on the fox), though VBench is level or better. Standard H3 is "
        "mixed: one clear artifact in four clips. 10Eros-Max 10 s, one seed: 4 forwards fine, 8 forwards has a green "
        "flare on the fox's face. <b>At 672x384</b> (10Eros-Max 6 s): small artifacts on 3 of 5 seeds and near-silent "
        "audio on 3 of 5: does not pass. Every arm ran as its own block of gens (arms did not alternate); the first "
        "gen of a block pays compiles and is not timed.</div>",
        "<div class='small'>The full report, with the reconciliation, the VAE decode table, the jobs and the model "
        "cards: <a href='report.md'>report.md</a></div>",
        "<div class='small'>Each sheet: one row per arm, in the order of the list above it. Overview sheets show 5 "
        "frames across the clip; crop sheets show 2 frames, the centre 672x384 at full resolution.</div>",
    ]
    for phase, runpre, model, clip, title, look, vb, audio in PHASES:
        q = data / "q" / phase
        body.append(f"<h2>{html.escape(title)}</h2>")
        head, rows = table_rows(data / "table-all.md", model, clip)
        body.append(html_table(head, rows))
        if phase in ROW_NOTES:
            body.append(f"<div class='small'>{html.escape(ROW_NOTES[phase])}</div>")
        body.append(f"<div class='look'><b>Look.</b> {html.escape(look)}</div>")
        body.append(f"<div class='box'><b>VBench.</b> {html.escape(vb)}<br><b>Audio.</b> {html.escape(audio)}</div>")
        run = sorted(runs.glob(runpre + "-*"))[-1] / "out" / phase
        for rowfile in sorted(q.glob("rows_f*.txt")):
            fw = rowfile.stem.split("_")[1]
            arms = rowfile.read_text().split()
            body.append(f"<h3>{fw[1:]} forwards. Rows, top to bottom: " + "; ".join(html.escape(ARMS[a]) for a in arms) + "</h3>")
            for kind, label in (("crop", "centre crop at full resolution"), ("ov", "overview")):
                for png in sorted(q.glob(f"{kind}_{fw}_s*.png")):
                    seed = png.stem.rsplit("_s", 1)[1]
                    name = f"{phase}_{png.name}"
                    shutil.copyfile(png, sheet / "png" / name)
                    body.append(f"<div class='small'>seed {seed}, {label}</div><img class='t' loading='lazy' src='png/{name}'>")
            seeds = sorted({p.stem.rsplit("_s", 1)[1] for p in run.glob(f"t2v_fox_{fw}_k0_s*.mp4")})
            (sheet / "mp4" / phase).mkdir(parents=True, exist_ok=True)
            for seed in seeds:
                body.append(f"<div class='small'>seed {seed}, clips, left to right in the row order above</div><div class='vr'>")
                for a in arms:
                    src = run / f"t2v_fox_{fw}_{a}_s{seed}.mp4"
                    if not src.exists():
                        continue
                    shutil.copyfile(src, sheet / "mp4" / phase / src.name)
                    body.append(f"<div class='v'><video controls preload='none' src='mp4/{phase}/{src.name}'></video>"
                                f"<div class='small'>{html.escape(ARMS[a])}</div></div>")
                body.append("</div>")
    page = ("<!doctype html><html><head><meta charset='utf-8'><title>Low-res first steps: four models</title><style>"
            + CSS + "</style></head><body>\n" + "\n".join(body) + "\n</body></html>\n")
    (sheet / "index.html").write_text(page)
    report = pathlib.Path(__file__).with_name("REPORT.md")
    if report.exists():
        shutil.copyfile(report, sheet / "report.md")
    print("sheet", sheet / "index.html", "png", len(list((sheet / "png").iterdir())),
          "mp4", len(list((sheet / "mp4").rglob("*.mp4"))))


if __name__ == "__main__":
    main()
