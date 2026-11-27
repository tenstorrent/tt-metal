"""t808: the side-by-side sheet for the user's look (correction #1143): the default clip beside each low-res arm,
same seeds and frames, with the first-pass numbers and the three-dimension VBench read from this task's result
files. Writes /home/smarton/fasth3/private/lowres-upscaler-sheet/ (hard links to the clips and sheets, index.html).
Run: tt-project/harness/bin/fasth3-cpu python3 tt-project/t808/sheet808.py
"""
import datetime
import json
import os
import pathlib
import shutil
import statistics
import zoneinfo

DATA = pathlib.Path("/home/smarton/fasth3/data/t808")
CMP = DATA / "cmp/f158_fw8"
OUT = pathlib.Path("/home/smarton/fasth3/private/lowres-upscaler-sheet")
SEEDS = range(5)
ARMS = {  # arm -> (label, low + full forwards)
    "0": ("default: all 8 forwards at 1344x768", "0 + 8"),
    "2t": ("2 low-res forwards, trilinear upscale", "2 + 6"),
    "5t": ("5 low-res forwards, trilinear upscale", "5 + 3"),
    "2u": ("2 low-res forwards, learned upscaler", "2 + 6"),
    "5u": ("5 low-res forwards, learned upscaler (the card's shape)", "5 + 3"),
}
# medians of seeds 0-4 from tt-project/t808/rows-f158_fw8.txt (blx04 broker jobs 804 and 820):
# whole clip (min-max), encoder, denoise, audio, VAE, set-up before the first low-res / first full-size forward
TIMING = {
    "0": ("10.93 (10.39-11.75)", 0.195, 9.323, 0.046, 1.29, "-", "0.92", "804"),
    "2t": ("9.96 (9.86-11.40)", 0.203, 8.809, 0.046, 0.883, "1.20", "0.75", "804"),
    "5t": ("8.96 (8.51-9.45)", 0.196, 7.44, 0.046, 0.906, "1.28", "1.62", "804"),
    "2u": ("9.98 (9.70-10.22)", 0.296, 8.80, 0.046, 0.852, "0.67", "0.95", "820"),
    "5u": ("7.86 (7.32-8.59)", 0.195, 6.73, 0.046, 0.849, "1.32", "1.00", "820"),
}
DIMS = ("subject_consistency", "background_consistency", "imaging_quality")
LOOK = """Worker's look at the five detail pictures below (the verdict is yours):
- No tile seams and no block artifacts in any row of any seed.
- Every low-res arm is a different take from the default (other pose and framing), as a changed first step gives.
- The trilinear rows (2nd, 3rd) are as sharp as the default or sharper. The learned rows (4th, 5th) are a little
  softer in the fur on seeds 1, 2 and 4, most with 2 low-res forwards; that matches their slightly lower imaging score.
- So the learned upscaler does not look better than the trilinear one here."""


def link(src, name):
    dst = OUT / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    return name


def vbench():
    rows = {}
    for arm in ARMS:
        for seed in SEEDS:
            for line in (CMP / f"vb3/k{arm}_s{seed}.log").read_text().splitlines():
                if line.startswith("VB "):
                    rows[arm, seed] = json.loads(line[3:])
    return rows


def table(head, rows):
    cells = "".join(f"<th>{h}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><tr>{cells}</tr>{body}</table>"


def main():
    quality = json.loads((CMP / "quality.json").read_text())
    vb = vbench()
    now = datetime.datetime.now(zoneinfo.ZoneInfo("America/Los_Angeles")).strftime("%H:%M PST, %b %d")

    timing = [
        (arm, ARMS[arm][0], ARMS[arm][1], *TIMING[arm][:5], *TIMING[arm][5:]) for arm in ARMS
    ]
    first = []
    for arm in list(ARMS)[1:]:
        cell = []
        for key in ("psnr", "pcc", "audio_cos"):
            values = [quality[arm][str(s)][key] for s in SEEDS]
            cell.append(f"{statistics.mean(values):.4g} / {min(values):.4g}")
        first.append((arm, ARMS[arm][0], *cell))
    scores = []
    for arm in ARMS:
        cell = []
        for dim in DIMS:
            mean = statistics.mean(vb[arm, s][dim] for s in SEEDS)
            if arm == "0":
                cell.append(f"{mean:.4f} (seeds {min(vb[arm, s][dim] for s in SEEDS):.4f}-{max(vb[arm, s][dim] for s in SEEDS):.4f})")
            else:
                base = statistics.mean(vb["0", s][dim] for s in SEEDS)
                worst = min(vb[arm, s][dim] - vb["0", s][dim] for s in SEEDS)
                cell.append(f"{mean:.4f} ({mean - base:+.4f}; worst seed {worst:+.4f})")
        scores.append((arm, *cell))

    seeds_html = []
    for seed in SEEDS:
        detail = link(CMP / f"sheets/detail_s{seed}.png", f"png/detail_s{seed}.png")
        videos = "".join(
            f"<div class='v'><video controls muted loop preload='none' poster='' src='"
            f"{link(DATA / f'out/f158_fw8/k{arm}/t2v_fox_s{seed}.mp4', f'mp4/k{arm}_s{seed}.mp4')}'></video>"
            f"<div class='small'>{arm}: {ARMS[arm][0]}</div></div>"
            for arm in ARMS
        )
        seeds_html.append(
            f"<h2>Seed {seed}</h2><div class='small'>Rows top to bottom: "
            + "; ".join(f"{a} ({ARMS[a][0]})" for a in ARMS)
            + ". Each row: the same two frame numbers, centre crop at full resolution (no scaling).</div>"
            f"<img class='t' loading='lazy' src='{detail}'><div class='vr'>{videos}</div>"
        )
    arm_sheets = "".join(
        f"<h3>{arm}: {ARMS[arm][0]}</h3><img class='t' loading='lazy' src='"
        f"{link(CMP / f'sheets/k{arm}.png', f'png/k{arm}.png')}'>"
        for arm in ARMS
    )
    stills = "".join(
        f"<div class='v'><img loading='lazy' style='width:100%' src='"
        f"{link(CMP / f'stills/k{arm}_s0.png', f'png/still_k{arm}_s0.png')}'><div class='small'>{arm}</div></div>"
        for arm in ARMS
    )

    page = f"""<!doctype html><html><head><meta charset='utf-8'><title>Low-res first steps: learned upscaler against trilinear</title><style>
body{{font:14px/1.45 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:24px;color:#1b1b1b;background:#fafafa}}
h1{{font-size:22px;margin:0 0 6px}}h2{{font-size:17px;margin:28px 0 8px}}h3{{font-size:15px;margin:22px 0 6px}}
table{{border-collapse:collapse;margin:8px 0}}td,th{{border:1px solid #c9c9c9;padding:4px 7px;vertical-align:top;text-align:left}}
th{{background:#eee}}.box{{background:#fff;border:1px solid #c9c9c9;padding:10px 14px;margin:10px 0;max-width:1250px}}
.look{{background:#fffbe6;border-left:4px solid #d4b106;padding:8px 12px;margin:8px 0;max-width:1250px;white-space:pre-wrap}}
.small{{font-size:12.5px;color:#555}}img.t{{max-width:1250px;width:100%;border:1px solid #999}}
.vr{{display:flex;gap:6px;max-width:1900px;margin:8px 0}}.v{{flex:1}}video{{width:100%;border:1px solid #999}}
</style></head><body>
<h1>Low-res first steps on 10Eros-Max: the learned x2 upscaler against trilinear, beside the default</h1>
<div class='small'>FastH3 task 808 · page written {now} · blx04, Blackhole Galaxy 4x8 · 10Eros-Max beta7, 1344x768,
6 s (158 frames), 8 forwards, prompt t2v_fox, seeds 0-4 · low-res forwards run at 672x384</div>
<div class='box'><b>What to look at.</b> Each seed below has one picture with five rows (the default on top, then the
four low-res arms) and the five clips side by side. Tile seams or visible artifacts in a low-res row fail that arm
whatever the numbers say.
<p>The learned upscaler is the public community model NVIDIA's Sol-H3 pins (LBH-123-AI/Minimax_h3_latent_Upscaler,
Apache-2.0). It ran on the host CPU between two device jobs, so its time is its own stage: about 290 s for a 6 s
clip at 8 threads (672 s at the 10 s size on 4 threads). The device times of 2u and 5u below do not include it.</p></div>
<h2>Time (blx04, medians of 5 seeds, seconds)</h2>
{table(("arm", "what", "low + full forwards", "whole clip (min-max)", "encoder", "denoise", "audio", "VAE",
        "set-up before first low-res forward", "set-up before first full-size forward", "broker job"), timing)}
<div class='small'>A forward takes 1.046 s at full size and 0.282 s at low res. Denoise = forwards + the two set-up
columns. 5t and 5u run the same forwards; their 1.1 s difference is the set-up before the first full-size forward
(1.62 s against 1.00 s) and came from two different jobs, not from the upscaler.</div>
<h2>First pass against the default clip of the same seed (mean / minimum of 5 seeds)</h2>
{table(("arm", "what", "PSNR dB", "PCC", "audio cosine"), first)}
<div class='small'>About 12 dB means a different take of the same prompt, which every changed first step gives.
These numbers are a first pass only; no arm is ruled out by them.</div>
<h2>VBench, three fast dimensions (mean of 5 seeds; difference to the default; worst single seed)</h2>
{table(("arm", "subject consistency", "background consistency", "imaging quality"), scores)}
<div class='small'>Motion smoothness and dynamic degree were not scored (about 19 minutes a clip).</div>
<div class='look'>{LOOK}</div>
{''.join(seeds_html)}
<h2>Whole frames: one row per seed, every 31st frame</h2>{arm_sheets}
<h2>Stills: middle frame of seed 0</h2><div class='vr'>{stills}</div>
</body></html>
"""
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "index.html.tmp"
    tmp.write_text(page)
    tmp.rename(OUT / "index.html")
    print(f"sheet808: wrote {OUT}/index.html, {sum(1 for _ in OUT.rglob('*') if _.is_file())} files")


if __name__ == "__main__":
    main()
