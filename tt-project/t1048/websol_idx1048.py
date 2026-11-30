import html, os
D = "/home/smarton/fasth3/private/fine-noise/lowres-upscale/"
rows = []
for model, label, amts in (("turbo-6f", "10Eros-Max v1.0 Turbo, 6 forwards", ("0.5", "1.0")), ("turbo-8f", "10Eros-Max v1.0 Turbo, 8 forwards", ("1.0",)),
                           ("mystic-8f", "Mystic 0.25, 8 forwards", ("1.0",))):
    for seed in (42, 43):
        base = f"{model}-1344x768-dense-c4-s{seed}"
        cells = [("no sharpen (the low-res row's control)", f"../clips/{base}.mp4")]
        cells += [(f"luma unsharp {a}" + (" (the web app's setting)" if a == "1.0" else " (half strength)"), f"{base}-unsharp{a}.mp4") for a in amts]
        cells.append(("Chili, its own file", f"../refs/chili-slo-ex4-t2v-10s_{seed}.mp4"))
        for _, p in cells:
            assert os.path.exists(D + "websol/" + p), p
        rows.append((f"{label}, hedgehog seed {seed}", cells))
out = ["<!doctype html><meta charset=utf-8><title>t1048: the web app's sharpen on the same frames</title>",
       "<style>body{font:14px sans-serif;margin:16px;max-width:1500px}video{width:100%;background:#000}.r{display:flex;gap:8px;margin-bottom:18px}.c{flex:1}pre{background:#f4f4f4;padding:8px;overflow:auto}</style>",
       "<h2>The web app's sharpen on the same frames (task 1048, 11-30)</h2>",
       "<p>Every clip here is dense attention on every forward, Euler, served math, 1344x768, 10 s, step cache off. In a row the clips hold the same frames and the same encoder setting "
       "(x264 veryfast crf 17, from the lossless frames); only the sharpen differs. Chili's clip is its own file as it is. Each clip plays on its own; open one in a new tab to see it at full size "
       "(the fur noise is pixel-size).</p>"]
for title, cells in rows:
    out.append(f"<h3>{html.escape(title)}</h3><div class=r>")
    for cap, p in cells:
        out.append(f"<div class=c><video src='{p}' controls loop muted preload=metadata></video><div>{html.escape(cap)} &middot; <a href='{p}' target=_blank>full size</a></div></div>")
    out.append("</div>")
out.append("<h3>Windows measured (frame 100, plain crops)</h3><img src='../sheets/websol-windows.png' style='max-width:100%'>")
out.append("<h3>Table</h3><pre>" + html.escape(open(D + "websol.txt").read()) + "</pre>")
out.append("<h3>Rule (written before the measure)</h3><pre>" + html.escape(open(D + "WEBSOL-RULE.txt").read()) + "</pre>")
tmp = D + "websol/index.html.tmp"
open(tmp, "w").write("\n".join(out) + "\n")
os.replace(tmp, D + "websol/index.html")
print("ok", len(rows), "rows")
