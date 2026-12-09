#!/usr/bin/env python3
"""quick1644.py CELL BASIS OUTDIR [SEEDS, e.g. 44,42,43,45]: a first read of one cell's clips, beside the rule-file rows (it replaces none).
BASIS mp4 = the driver's own mp4s (there right after the render); raw = the raw exports the measures script writes.
Per seed (44 from task 1622; 42 and 43 from this task) and arm (off = table floor 0, on = as served):
  valid   bucket, buckets_seen, start-noise sha256 (video), call_s, export_s from the clip record
  bgkept  /home/smarton/chat-run/bgkept.py: kept_50, kept_100, kept_min (a repainted background or a scene cut shows in kept_min)
  luma    mean of the Y plane as stored at frames 0, 60, 120, 240 and the last frame
  sheet   OUTDIR/sheet-s<seed>.png: OFF row above ON row, frames spread over the clip
Writes OUTDIR/quick.json and OUTDIR/QUICK.txt. A clip that is not there is left out and named."""
import json, os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

cell, basis, out = sys.argv[1], sys.argv[2], sys.argv[3]
assert basis in ("mp4", "raw")
SEEDS = tuple(int(x) for x in sys.argv[4].split(",")) if len(sys.argv) > 4 else (44, 42, 43)
size = cell.split("-", 1)[1]; W, H = (int(x) for x in size.split("x"))
NF = {"fl10": 243, "fl15": 362}[cell.split("-")[0]]
WANT = {"fl10": {"on": 77824, "off": 82688}, "fl15": {"on": 113664, "off": 120320}}[cell.split("-")[0]]
PRIV = "/home/smarton/fasth3/private/flash/firstlast-rung-shapes"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
LUMA_AT = [0, 60, 120, 240, NF - 1]
portrait = H > W
cols = 9 if portrait else 6
SHEET_AT = [round(i * (NF - 1) / (cols - 1)) for i in range(cols)]
TW = 224 if portrait else 320; TH = round(TW * H / W / 2) * 2


def paths(seed, arm):
    t = "t1622" if seed == 44 else "t1644"
    lab = f"flash{arm}-{t}-{cell}"; tok = f"ex4s-z{size}-n{NF}-f6-e-s{seed}"
    d = f"/home/smarton/fasth3/data/{t}/out/{lab}"
    raw = f"{PRIV}/{lab}-{tok}-raw.mp4" if seed == 44 else f"{PRIV}/s{seed}/{lab}-{tok}-raw.mp4"
    return f"{d}/{lab}-{tok}.json", (f"{d}/{lab}-{tok}.mp4" if basis == "mp4" else raw)


def grab(clip, idx, vf, pix, fsize):
    sel = "select='" + "+".join("eq(n\\,%d)" % i for i in sorted(set(idx))) + "'"
    raw = subprocess.run(["nice", "-n", "19", "ffmpeg", "-v", "error", "-threads", "2", "-i", clip, "-vf", sel + vf, "-vsync", "0",
                          "-f", "rawvideo", "-pix_fmt", pix, "-"], capture_output=True).stdout
    n = len(raw) // fsize
    return dict(zip(sorted(set(idx))[:n], (np.frombuffer(raw[i * fsize:(i + 1) * fsize], np.uint8) for i in range(n))))


res = {"cell": cell, "basis": basis, "frames": NF, "luma_at": LUMA_AT, "sheet_at": SHEET_AT, "clips": {}, "missing": []}
font = ImageFont.truetype(FONT, 16)
for seed in SEEDS:
    rows = []
    for arm in ("off", "on"):
        js, clip = paths(seed, arm)
        key = f"s{seed}-{arm}"
        if not (os.path.exists(js) and os.path.exists(clip)):
            res["missing"].append(key); continue
        j = json.load(open(js)); r = {"clip": clip}
        ns = j.get("noise_sha256"); ns = ns.get("video") if isinstance(ns, dict) else ns
        r.update(bucket=j.get("bucket"), buckets_seen=j.get("buckets_seen"), want_bucket=WANT[arm], noise=str(ns)[:16],
                 call_s=j.get("call_s"), export_s=j.get("export_s"), job=j.get("job"), host=j.get("host"),
                 warm_up_clip=j.get("warm_up_clip"), first_clip_of_process=j.get("first_clip_of_process"))
        r["rung_ok"] = (j.get("bucket") == WANT[arm] and list(j.get("buckets_seen") or []) == [WANT[arm]])
        b = subprocess.run([sys.executable, "-I", "/home/smarton/chat-run/bgkept.py", clip], capture_output=True, text=True)
        try:
            k = json.loads(b.stdout.strip().splitlines()[-1]); r.update({x: k.get(x) for x in ("kept_50", "kept_100", "kept_min")})
        except Exception as e:
            r["bgkept_error"] = (b.stderr or str(e))[-200:]
        ys = grab(clip, LUMA_AT, "", "yuv420p", W * H * 3 // 2)
        r["luma"] = {str(i): round(float(ys[i][:W * H].mean()), 1) for i in LUMA_AT if i in ys}
        th = grab(clip, SHEET_AT, f",scale={TW}:{TH}", "rgb24", TW * TH * 3)
        rows.append((arm, r, th)); res["clips"][key] = r
    if rows:
        sheet = Image.new("RGB", (TW * cols, (TH + 22) * len(rows)), "black"); dr = ImageDraw.Draw(sheet)
        for y, (arm, r, th) in enumerate(rows):
            dr.text((4, y * (TH + 22) + 2), f"{cell} seed {seed} {arm.upper()} (rung {r['bucket']}, kept_min {r.get('kept_min')}), frames {SHEET_AT}, {basis}",
                    fill="white", font=font)
            for x, i in enumerate(SHEET_AT):
                if i in th:
                    sheet.paste(Image.frombytes("RGB", (TW, TH), th[i].tobytes()), (x * TW, y * (TH + 22) + 22))
        sheet.save(f"{out}/sheet-s{seed}.png")
    a, b = res["clips"].get(f"s{seed}-off"), res["clips"].get(f"s{seed}-on")
    if a and b:
        res[f"s{seed}_valid"] = bool(a["rung_ok"] and b["rung_ok"] and a["noise"] == b["noise"] and a["noise"] != "None")
json.dump(res, open(f"{out}/quick.json", "w"), indent=1)
with open(f"{out}/QUICK.txt", "w") as f:
    f.write(f"QUICK read, task 1644, cell {cell}, basis {basis} ({'the driver mp4s' if basis == 'mp4' else 'the raw exports'}); not a rule-file row.\n")
    f.write(f"{'seed arm':9} {'rung':>7} {'valid':>6} {'kept_50':>8} {'kept_100':>8} {'kept_min':>8} {'call_s':>7} {'load1':>6}  luma at {LUMA_AT}\n")
    for seed in SEEDS:
        for arm in ("off", "on"):
            r = res["clips"].get(f"s{seed}-{arm}")
            if not r:
                f.write(f"s{seed} {arm:4} not there\n"); continue
            g = lambda k: ("%.3f" % r[k]) if isinstance(r.get(k), (int, float)) else "n/a"
            f.write(f"s{seed} {arm:4} {str(r['bucket']):>7} {str(res.get(f's{seed}_valid')):>6} {g('kept_50'):>8} {g('kept_100'):>8} {g('kept_min'):>8} "
                    f"{g('call_s'):>7} {('%.1f' % r['host']['load1']) if isinstance(r.get('host'), dict) and 'load1' in r['host'] else 'n/a':>6}  {' '.join(str(r['luma'].get(str(i), 'n/a')) for i in LUMA_AT)}\n")
print(open(f"{out}/QUICK.txt").read())
