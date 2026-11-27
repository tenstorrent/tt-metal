"""t807: audio quality of every clip (its own quality, dense and arms alike) and the side-by-side sheet
(dense beside each arm, same seeds and frames) under /home/smarton/fasth3/private/card-sparsity-sheet.
Run as `fasth3-cpu python -I sheet807.py` (skips pictures already built) or `... sheet807.py --page` (page only).
The audio measures are audio828.py's, so the numbers read like the Sol sheet's."""
import html
import json
import os
import re
import shutil
import statistics as st
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote

import numpy as np

D = Path(__file__).resolve().parent
R = Path("/home/smarton/fasth3/data/t807")
PUB = Path("/home/smarton/fasth3/private/card-sparsity-sheet")
AUD = R / "audio.json"
W, H = 1344, 768
ARMS = ["d1", "card13", "card10", "c@1.68", "c@1.97", "wf10"]
B7 = ["card13", "card10", "wf10"]  # beta7 d1 clips are #772's, made before #794's fix: speed only, not in the sheet
# checkpoint folder, cell, title, dense folder, {arm: folder}, seeds
CELLS = [
    ("v1", "eros8_f158", "10Eros-Max v1.0, 6 s, 8 forwards", "dense", {a: a for a in ARMS}, range(5)),
    ("v1", "eros4_f158", "10Eros-Max v1.0, 6 s, 4 forwards", "dense", {a: a for a in ARMS}, range(5)),
    ("v1", "eros8_f243", "10Eros-Max v1.0, 10 s, 8 forwards", "dense.r1", {"card13": "card13.r1", "card10": "card10.r1"}, [0]),
    ("b7", "eros8_f158", "10Eros-Max beta7_fix1, 6 s, 8 forwards", "dense", {a: a for a in B7}, range(2)),
    ("b7", "eros4_f158", "10Eros-Max beta7_fix1, 6 s, 4 forwards", "dense", {a: a for a in B7}, range(2)),
]
WHAT = {
    "d1": "our own schedule: tau 1.0, 1 dense forward, 2 dense layers",
    "card13": 'card "13% SLA, all blocks, start at 0.2": tau 1.13 (from theory), no dense layers',
    "card10": 'card "10% VSA, all blocks, start at 0.2": tau 1.28 (from theory), no dense layers',
    "c@1.68": "card schedule at tau 1.68, which really keeps 13%",
    "c@1.97": "card schedule at tau 1.97, which really keeps 10%",
    "wf10": "tau 1.28 from the first forward, 2 dense layers",
}


def clip(ckpt, cell, folder, seed):
    return R / "out" / ckpt / cell / folder / f"t2v_s{seed}.mp4"


def out(cmd):
    return subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout


# ---- audio (audio828.py's measures) ----
def pcm(path, rate=None):
    cmd = ["ffmpeg", "-v", "error", "-threads", "2", "-i", path, "-vn"]
    return np.frombuffer(out(cmd + (["-ac", "1", "-ar", str(rate)] if rate else []) + ["-f", "f32le", "-"]), dtype=np.float32)


def ebur(path):
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-threads", "2", "-i", path, "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"]
    err = subprocess.run(cmd, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True, check=True).stderr
    s = err[err.rfind("Summary:") :]

    def g(pat):
        m = re.search(pat, s)
        return float(m.group(1)) if m else None

    return g(r"\bI:\s+(-?[\d.]+) LUFS"), g(r"LRA:\s+(-?[\d.]+) LU"), g(r"Peak:\s+(-?[\d.]+) dBFS")


def voiced(x, rate=16000, n=1024):
    k = len(x) // n
    f = x[: k * n].reshape(k, n).astype(np.float64)
    f = f - f.mean(axis=1, keepdims=True)
    lev = 10 * np.log10((f**2).mean(axis=1) + 1e-12)
    w = np.hanning(n)
    ac = np.fft.irfft(np.abs(np.fft.rfft(f * w, 2 * n)) ** 2)[:, :n]
    wac = np.fft.irfft(np.abs(np.fft.rfft(w, 2 * n)) ** 2)[:n]
    lo, hi = rate // 400, rate // 80
    peak = (ac[:, lo:hi] / (ac[:, :1] + 1e-12) / (wac[lo:hi] / wac[0])).max(axis=1)
    return float(((peak > 0.5) & (lev > np.percentile(lev, 10) + 10)).mean())


def measure(path):
    info = out(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate,channels", "-of", "default=nw=1", path]).decode()
    rate, ch = (int(re.search(k + r"=(\d+)", info).group(1)) for k in ("sample_rate", "channels"))
    x = pcm(path)
    x = x[: len(x) // ch * ch].reshape(-1, ch)
    mono = x.mean(axis=1).astype(np.float64)
    n = int(rate * 0.05)
    fr = mono[: len(mono) // n * n].reshape(-1, n)
    lev = 10 * np.log10((fr**2).mean(axis=1) + 1e-12)
    lufs, lra, peak = ebur(path)
    return dict(lufs=lufs, lra=lra, peak=peak, clipped=float((np.abs(x) >= 0.999).mean() * 100), floor=float(np.percentile(lev, 10)),
                voiced=voiced(pcm(path, 16000)) * 100, seconds=len(mono) / rate, rate=rate, channels=ch)


def astats(aud, ckpt, cell, folder, seeds):
    rs = [aud[k] for k in (f"{ckpt}/{cell}/{folder}/{s}" for s in seeds) if k in aud and aud[k].get("lufs") is not None]
    if not rs:
        return None
    col = lambda k: [r[k] for r in rs]
    return dict(n=len(rs), lufs=st.fmean(col("lufs")), lufs_min=min(col("lufs")), lufs_max=max(col("lufs")), lra=st.fmean(col("lra")),
                peak=max(col("peak")), clipped=max(col("clipped")), floor=st.fmean(col("floor")), floor_max=max(col("floor")),
                voiced=st.fmean(col("voiced")))


def averdict(d, a):
    """The arm's audio by its own quality, against the same measures of dense (rule fixed before the numbers were read)."""
    if not d or not a:
        return "not measured"
    bad = []
    if a["clipped"] > d["clipped"] + 0.01:
        bad.append(f"more clipping ({a['clipped']:.2f}% of samples against {d['clipped']:.2f}%)")
    if not d["lufs_min"] - 1 <= a["lufs"] <= d["lufs_max"] + 1:
        bad.append(f"loudness {a['lufs']:.1f} LUFS outside dense's {d['lufs_min']:.1f} to {d['lufs_max']:.1f}")
    if a["floor"] > d["floor_max"] + 3:
        bad.append(f"noise floor {a['floor']:.0f} dBFS above dense's worst {d['floor_max']:.0f}")
    if d["voiced"] > 10 and a["voiced"] < d["voiced"] / 2:
        bad.append(f"voiced share {a['voiced']:.0f}% against dense's {d['voiced']:.0f}%")
    return "differs from dense: " + "; ".join(bad) if bad else "as clean as dense by these measures"


# ---- pictures ----
def count(path):
    return int(out(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)]).split()[0].strip(b","))


def grab(path, idx):
    sel = "+".join(f"eq(n\\,{i})" for i in idx)
    b = out(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(path), "-vf", f"select={sel}", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    return np.frombuffer(b, np.uint8).reshape(-1, H, W, 3)


def bar(text, width, h=32):
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", h - 12)
    except OSError:
        font = ImageFont.load_default()
    im = Image.new("RGB", (width, h), (24, 24, 24))
    ImageDraw.Draw(im).text((8, 4), text, fill=(255, 255, 255), font=font)
    return np.asarray(im)


def pair(a, b):
    return np.concatenate([a, np.full((a.shape[0], 6, 3), 255, np.uint8), b], axis=1)


def window(a, b, w=672, h=384, step=96):
    d = np.abs(a.astype(np.int16) - b).mean(axis=2)
    c = np.pad(d.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return max((c[y + h, x + w] - c[y, x + w] - c[y + h, x] + c[y, x], y, x) for y in range(0, H - h + 1, step) for x in range(0, W - w + 1, step))[1:]


def name(ckpt, cell, arm, seed=None):
    return f"{ckpt}_{cell}_{arm}" + ("" if seed is None else f"_s{seed}")


def pictures(ckpt, cell, title, dense, arms, seeds):
    from PIL import Image

    todo = [a for a in arms if not (PUB / "look" / (name(ckpt, cell, a) + ".png")).exists()]
    if not todo:
        return
    looks = {a: [] for a in todo}
    for s in seeds:
        ref = clip(ckpt, cell, dense, s)
        if not ref.exists():
            continue
        n = count(ref)
        idx = sorted({0, (n - 1) // 4, (n - 1) // 2, 3 * (n - 1) // 4, n - 1})
        fa = grab(ref, idx)
        link(ref, PUB / "mp4" / (name(ckpt, cell, "dense", s) + ".mp4"))
        for a in todo:
            c = clip(ckpt, cell, arms[a], s)
            if not c.exists():
                continue
            fb = grab(c, idx)
            if len(fb) != len(fa):
                print(f"skip {c}: {len(fb)} frames grabbed, dense {len(fa)}", flush=True)
                continue
            link(c, PUB / "mp4" / (name(ckpt, cell, a, s) + ".mp4"))
            rows = [bar(f"{title}, seed {s}: dense (left) beside {a} (right)", 2 * W + 6, 40)]
            for i, x, y in zip(idx, fa, fb):
                rows += [bar(f"frame {i} of {n}", 2 * W + 6), pair(x, y)]
            Image.fromarray(np.concatenate(rows)).save(PUB / "sheets" / (name(ckpt, cell, a, s) + ".jpg"), quality=92, subsampling=0)
            m = len(idx) // 2
            y0, x0 = window(fa[m], fb[m])
            looks[a] += [bar(f"seed {s}, frame {idx[m]}, pixels x {x0}-{x0 + 672}, y {y0}-{y0 + 384}, full size: dense | {a}", 1350),
                         pair(fa[m][y0 : y0 + 384, x0 : x0 + 672], fb[m][y0 : y0 + 384, x0 : x0 + 672])]
            print(f"sheet {name(ckpt, cell, a, s)}", flush=True)
    for a, rows in looks.items():
        if rows:
            Image.fromarray(np.concatenate(rows)).save(PUB / "look" / (name(ckpt, cell, a) + ".png"))


def link(src, dst):
    if not dst.exists():
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)


# ---- page ----
PLAY = """<!doctype html><meta charset=utf-8><title>dense beside the arm</title>
<style>body{margin:12px;font:14px sans-serif;background:#111;color:#eee}video{width:49.6%}</style>
<div id=t></div><video id=a controls></video> <video id=b controls></video>
<p><button onclick="go()">play both from the start</button>
<label><input type=radio name=s checked onchange="snd(0)"> sound of dense</label>
<label><input type=radio name=s onchange="snd(1)"> sound of the arm</label></p>
<script>
const q=new URLSearchParams(location.search),a=document.getElementById('a'),b=document.getElementById('b');
a.src=q.get('d');b.src=q.get('a');document.getElementById('t').textContent='left: dense, right: '+q.get('n');
function snd(i){a.muted=i==1;b.muted=i==0} snd(0);
function go(){a.currentTime=0;b.currentTime=0;a.play();b.play()}
</script>
"""
CSS = """body{font:14px/1.45 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:24px;color:#1b1b1b;background:#fafafa}
h1{font-size:22px;margin:0 0 6px}h2{font-size:17px;margin:28px 0 8px}h3{font-size:15px;margin:22px 0 6px}
table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #c9c9c9;padding:4px 7px;vertical-align:top;text-align:left}
th{background:#eee}td.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.box{background:#fff;border:1px solid #c9c9c9;padding:10px 14px;margin:10px 0;max-width:1250px}
.look{background:#fffbe6;border-left:4px solid #d4b106;padding:8px 12px;margin:8px 0;max-width:1250px}
.small{font-size:12.5px;color:#555}img.t{max-width:1350px;width:100%;border:1px solid #999}"""
AB = {"subject_consistency": "subject", "background_consistency": "background", "imaging_quality": "imaging", "motion_smoothness": "motion"}


def num(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def page(aud):
    ev = {}
    for ckpt in ("v1", "b7"):
        p = R / "out" / ckpt / "eval.json"
        for r in json.loads(p.read_text()) if p.exists() else []:
            ev[(ckpt, r["cell"], r["arm"])] = r
    vbp = R / "vb" / "vbench.json"
    vb = [r for r in json.loads(vbp.read_text()) if "dim" in r] if vbp.exists() else []
    lkp = D / "look807.json"
    looks = {k: v.get("note") for k, v in (json.loads(lkp.read_text()) if lkp.exists() else {}).get("arms", {}).items()}
    e = html.escape
    os.environ["TZ"] = "America/Los_Angeles"
    time.tzset()
    h = [f"<!doctype html><html><head><meta charset='utf-8'><title>10Eros-Max: the model card's sparsity settings beside dense</title><style>{CSS}</style></head><body>",
         "<h1>10Eros-Max: the model card's sparsity settings beside dense</h1>",
         f"<div class='small'>FastH3 task 807 · page written {time.strftime('%H:%M PST, %b %d')} · blx04, Blackhole Galaxy 4x8, text to video, 1344x768, 24 fps</div>",
         "<div class='box'>Every picture shows dense on the left and the arm on the right: same checkpoint, prompt, seed and frame numbers. "
         "Each seed has a full-size sheet of 5 frames (first, 25%, 50%, 75%, last) and a page that plays both clips together. "
         "The picture under each arm is one full-size 672x384 cutout per seed of the middle frame, taken where the two clips differ most.<br>"
         "PSNR, PCC and audio cosine are a first pass: they say how far the arm's clip is from dense's clip of the same seed, not whether it is good. "
         "The verdict is VBench not worse than dense plus the side-by-side look (visible artifacts or tile seams fail), and audio by its own quality "
         "(loudness, clipping, noise floor, voiced share), measured the same way for dense and for each arm.<br>"
         "Audio columns: loudness = integrated LUFS, mean of the seeds (lowest to highest); peak = highest true peak; clipped = highest share of samples at full scale; "
         "floor = 10th percentile of 50 ms frame levels; voiced = share of 64 ms frames with a clear pitch at 80-400 Hz (an upper bound for speech, not a recogniser). Nobody listened to the clips.</div>"]
    md = ["# t807: audio quality per arm (its own quality, same measures for dense and each arm)", ""]
    summ = {}
    for ckpt, cell, title, dense, arms, seeds in CELLS:
        seeds = list(seeds)
        da = astats(aud, ckpt, cell, dense, seeds)
        h.append(f"<h2>{e(title)}, seeds {seeds[0]}-{seeds[-1]}</h2>" if len(seeds) > 1 else f"<h2>{e(title)}, seed {seeds[0]}</h2>")
        h.append("<table><tr><th>arm</th><th>share kept</th><th>later step ms</th><th>clip s</th><th>PSNR dB mean / min</th><th>PCC mean</th><th>audio cosine mean / min</th>"
                 "<th>VBench against dense</th><th>loudness LUFS</th><th>peak dBFS</th><th>clipped %</th><th>floor dBFS</th><th>voiced %</th><th>audio by its own quality</th></tr>")
        md += [f"## {title}", "", "| arm | clips | loudness LUFS mean (range) | loudness range LU | true peak dBFS max | clipped % max | floor dBFS mean | voiced % mean | against dense |", "|---|---|---|---|---|---|---|---|---|"]
        for a, folder in [("dense", dense), *arms.items()]:
            r = ev.get((ckpt, cell, folder), {})
            s = astats(aud, ckpt, cell, folder, seeds)
            av = "" if a == "dense" else averdict(da, s)
            summ[f"{ckpt}/{cell}/{a}"] = dict(s or {}, verdict=av)
            v = "; ".join(f"{AB.get(x['dim'], x['dim'])} {x['gap']:+.{5 if x['dim'] == 'motion_smoothness' else 3}f} {x['verdict']}" for x in vb if ckpt == "v1" and x["cell"] == cell and x["arm"] == a)
            den = r.get("density") or {}
            au = [f"{num(s['lufs'])} ({num(s['lufs_min'])} to {num(s['lufs_max'])})", num(s["peak"]), num(s["clipped"], 3), num(s["floor"], 0), num(s["voiced"], 0)] if s else ["-"] * 5
            cells = [e(a), "-" if a == "dense" or den.get("mean") is None else f"{100 * den['mean']:.1f}%", num(r.get("ms_step"), 0), num(r.get("wall_s"), 2),
                     "-" if a == "dense" else f"{num(r.get('psnr_mean'))} / {num(r.get('psnr_min'))}", "-" if a == "dense" else num(r.get("pcc_mean"), 3),
                     "-" if a == "dense" else f"{num(r.get('cos_mean'), 2)} / {num(r.get('cos_min'), 2)}", e(v) or ("-" if a == "dense" else "not scored"), *au, e(av) or "-"]
            h.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
            if s:
                md.append(f"| {a} | {s['n']} | {s['lufs']:.1f} ({s['lufs_min']:.1f} to {s['lufs_max']:.1f}) | {s['lra']:.1f} | {s['peak']:.1f} | {s['clipped']:.3f} | {s['floor']:.0f} | {s['voiced']:.0f} | {av or '-'} |")
        h.append("</table>")
        md.append("")
        for a in arms:
            if not (PUB / "look" / (name(ckpt, cell, a) + ".png")).exists():
                continue
            links = []
            for s in seeds:
                if (PUB / "sheets" / (name(ckpt, cell, a, s) + ".jpg")).exists():
                    dm, am = (quote("mp4/" + name(ckpt, cell, x, s) + ".mp4") for x in ("dense", a))
                    links.append(f"seed {s}: <a href='{quote('sheets/' + name(ckpt, cell, a, s) + '.jpg')}'>sheet</a> · "
                                 f"<a href='play.html?d={quote(dm)}&a={quote(am)}&n={quote(a)}'>play both</a> · <a href='{dm}'>dense clip</a> · <a href='{am}'>{e(a)} clip</a>")
            h.append(f"<h3>{e(title)}: {e(a)}</h3><div class='small'>{e(WHAT[a])}</div><div>{' &nbsp;|&nbsp; '.join(links)}</div>")
            if looks.get(f"{ckpt}/{cell}/{a}"):
                h.append(f"<div class='look'>Look (FastH3, an AI viewer, stills only): {e(looks[f'{ckpt}/{cell}/{a}'])}</div>")
            h.append(f"<img class='t' loading='lazy' src='{quote('look/' + name(ckpt, cell, a) + '.png')}'>")
    h.append("</body></html>")
    for path, text in ((PUB / "index.html", "\n".join(h)), (PUB / "play.html", PLAY), (D / "audio807.md", "\n".join(md) + "\n"), (R / "audio-summary.json", json.dumps(summ, indent=1))):
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text)
        tmp.replace(path)


def main():
    for d in ("sheets", "look", "mp4"):
        (PUB / d).mkdir(parents=True, exist_ok=True)
    aud = json.loads(AUD.read_text()) if AUD.exists() else {}
    if "--page" not in sys.argv:
        for ckpt, cell, _, dense, arms, seeds in CELLS:
            for folder in [dense, *arms.values()]:
                for s in seeds:
                    p, k = clip(ckpt, cell, folder, s), f"{ckpt}/{cell}/{folder}/{s}"
                    if p.exists() and k not in aud:
                        aud[k] = measure(str(p))
            tmp = AUD.with_name("audio.json.tmp")
            tmp.write_text(json.dumps(aud, indent=1))
            tmp.replace(AUD)
            print(f"audio {ckpt}/{cell} done", flush=True)
        page(aud)
        for c in CELLS:
            pictures(*c)
    page(aud)
    print("sheet807 done", flush=True)


if __name__ == "__main__":
    main()
