"""t1735 sync look (CPU): one sheet per clip: 6 frames at the onsets of words 1,3,5,.. with the word, and the sound wave below
with the word spans in orange (word times from the measure row). usage: python -I look1735.py <clip.mp4> <measures.jsonl> <out.png>"""
import json, sys
import numpy as np, av
from PIL import Image, ImageDraw
clip, meas, out = sys.argv[1:4]
name = clip.rsplit("/", 1)[-1][:-4]
row = next(json.loads(l) for l in open(meas) if json.loads(l)["name"] == name)
wt = row["word_times"]
c = av.open(clip); fps = float(c.streams.video[0].average_rate); fr = [f.to_image() for f in c.decode(video=0)]; c.close()
c = av.open(clip); a = []; sr = 0
for f in c.decode(audio=0):
    x = f.to_ndarray().astype(np.float32); sr = f.sample_rate; a.append(x.mean(0) if x.ndim > 1 else x)
c.close(); a = np.concatenate(a)
W, H = 1280, 420
img = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(img)
pick = wt[0:12:2][:6]
for i, (w, t0, t1, p) in enumerate(pick):
    k = min(len(fr) - 1, int((t0 + 0.08) * fps)); f = fr[k].resize((208, 117))
    img.paste(f, (i * 213, 0)); d.text((i * 213 + 3, 120), f"{w} @{t0:.2f}s fr{k}", fill="black")
t_end = min(len(a) / sr, 10.2); y0, hh = 150, 250
n = W - 20; env = [np.abs(a[int(j / n * t_end * sr): int((j + 1) / n * t_end * sr)]).max() if int((j + 1) / n * t_end * sr) > int(j / n * t_end * sr) else 0 for j in range(n)]
m = max(env) or 1
for j, e in enumerate(env): d.line([(10 + j, y0 + hh // 2 - int(e / m * hh // 2)), (10 + j, y0 + hh // 2 + int(e / m * hh // 2))], fill=(60, 90, 200))
for w, t0, t1, p in wt:
    x0, x1 = 10 + int(t0 / t_end * n), 10 + int(t1 / t_end * n); d.rectangle([x0, y0 + hh + 5, x1, y0 + hh + 18], outline=(230, 120, 20)); d.text((x0, y0 + hh + 20), w[:8], fill="black")
d.text((10, 400), f"{name}  sound {len(a)/sr:.2f}s  frames {len(fr)} at {fps:g}", fill="black")
img.save(out)
