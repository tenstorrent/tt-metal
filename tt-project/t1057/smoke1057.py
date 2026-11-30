#!/usr/bin/env python3
"""t1057: a dry run of post1057.py on made-up numbers and copies of one reference clip, in a scratch folder
(smoke1057.py <scratch>), so a typo does not cost a wake after the device jobs. It writes nothing to the result folder."""
import importlib.util, json, os, random, shutil, sys
from pathlib import Path

root = Path(sys.argv[1])
os.environ["T1057_DATA"], os.environ["T1057_DEST"] = str(root / "data"), str(root / "dest")
spec = importlib.util.spec_from_file_location("post1057", Path(__file__).resolve().parent / "post1057.py")
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
p.DEST.mkdir(parents=True, exist_ok=True)
random.seed(1)
names = [("turbo-plain-c4-s42", 8, 0, p.OUT_T), ("turbo-8p3-lcm-dense-c4-s42", 8, 3, p.OUT_T)]
for c, s in p.CELLS:
    names += [(p.clip("ctl", c, s), 8, 0, p.OUT_M), (p.clip("dense", c, s), 8, 0, p.OUT_M), (p.clip("8p3", c, s), 8, 3, p.OUT_M), (p.clip("6p3", c, s), 6, 3, p.OUT_M)]
for o in (p.OUT_T, p.OUT_M):
    o.mkdir(parents=True, exist_ok=True)
    (o / "results.jsonl").write_text("")
shim = []
for name, m, k, o in names:
    st = [2.4] + [1.6 + random.random() * 0.05 for _ in range(m - 1)] + ([2.3] + [1.9] * (k - 1) if k else [])
    rec = {"name": name, "main_forwards": m, "refine_forwards": k, "step_s": st, "to_denoise_s": 0.9, "render_s": round(0.9 + sum(st) + 1.4, 3),
           "sections_s": {"encoder": 0.6, "denoising": sum(st), "vae": 0.9, "audio": 0.3}, "export_s": 1.1, "host": {"load1": 3.0}, "job": 1,
           "log": ["VAE decode profile x", "adaLN tables: resident"], "noise_sha256": [{"video": "3fde9827836fc7a0aa", "audio": "5db5528fac75b9a4aa"}]}
    with (o / "results.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    shim.append((name, "t1057"))
shim += [(f"{w}-c{c}-s{s}", "reference") for c, s in p.CELLS for w in ("chili", "mystic8e")]
with (p.DEST / "shimmer.jsonl").open("w") as f:
    for name, group in shim:
        sh = [0.01 + random.random() * 0.03 for _ in range(242)]
        f.write(json.dumps({"name": name, "clip": name, "group": group, "frames": 243, "shimmer": 0.015 + random.random() * 0.01, "shimmer_p90": 0.03 + random.random() * 0.02,
                            "noise_rms": 1.0, "detail": 9 + random.random(), **p.spike(sh), "sh": sh, "encode": {"x264": {"crf": "20.0"}, "bit_rate": "9000000"},
                            "sound": {"lufs": -20.0 - random.random() * 5, "true_peak_dbfs": -1.0, "full_scale_share": 0.0, "samples": 1}}) + "\n")
for c in ("4", "1"):
    for k in ("ctl", "dense", "8p3", "6p3"):
        shutil.copy2(p.REF_1045, p.DEST / f"{p.clip(k, c, 42)}.mp4")
m1, m2 = p.tool("shimmer.py"), p.tool("shimser.py")
a = p.measure(p.REF_1045, m1, m2)
print("measure", {k: a[k] for k in p.KEYS}, p.enc_text(p.encode(p.REF_1045)), p.sound(p.REF_1045))
fa = p.frames(p.REF_1045)
print("frames", fa.shape, p.compare(fa[:12], fa[1:13]), p.md5s(fa[:1]), p.cosine(p.pcm(p.REF_1045), p.pcm(p.REF_1045)))
del fa
p.dump("times.json", p.times(p.records()))
p.dump("firstpass.json", {p.cell_name("4", 42): {f"{x}_vs_{y}": {"psnr_mean_db": 20.0, "pcc": 0.9, "sound_cosine": 0.5} for x in ("8p3", "6p3") for y in ("ctl", "dense")}})
(p.DEST / "bg-pairs.txt").write_text(f"mystic-c4-s42_8p3 {p.DEST / 'mystic-dense-c4-s42.mp4'} {p.DEST / 'mystic-8p3-lcm-c4-s42.mp4'}\n")
for stage in sys.argv[2:] or ["bg", "pairs", "stills", "page"]:
    {"bg": p.bgrun, "pairs": p.pairs, "stills": p.stills, "page": p.page}[stage]()
print((p.DEST / "REFINE-SWITCH.txt").read_text()[:6000])
print("bg row", (p.DEST / "bg" / "rows.jsonl").read_text()[:1500] if (p.DEST / "bg" / "rows.jsonl").exists() else "none")
print("judge c4-s42 8p3", json.dumps(json.loads((p.DEST / "judge.json").read_text())["cells"]["mystic-c4-s42"]["arms"]["8p3"])[:1500])
