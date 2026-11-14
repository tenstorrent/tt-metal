"""t650: per cell, gen 1 (pure trace replay) vs gen 0 of the same seed: md5, PCC and PSNR of decoded frames."""
import hashlib, os, subprocess, sys
import numpy as np

R = sys.argv[1]
REF = {"e25g": "1c7e95537ee780b4cbe955b9a2f711ba"}  # #641 r5 / #645 job 631, both gens


def frames(p):
    w, h = map(int, os.path.basename(p).split("_")[3].split("x"))
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", p, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).astype(np.float64)


for d in sorted(x for x in os.listdir(R) if x.startswith("out_")):
    cell = d[4:]
    mp4 = sorted(n for n in os.listdir(f"{R}/{d}") if n.startswith("ltx_av_fast_") and n.endswith(".mp4"))
    md5 = {n: hashlib.md5(open(f"{R}/{d}/{n}", "rb").read()).hexdigest() for n in mp4}
    print(f"{cell}: " + " ".join(f"{n}={m}" for n, m in md5.items()) or "no mp4")
    ref = REF.get(cell.split("-")[0])
    if ref:
        print(f"  vs ref {ref}: " + ("PASS" if mp4 and all(m == ref for m in md5.values()) else "FAIL"))
    g0 = [n for n in mp4 if n.endswith("_0.mp4")]
    gens = [n for n in mp4 if not n.endswith("_0.mp4")]  # gen 1 (first replay) and any extra replays (gen 2, ...)
    if not (g0 and gens):
        print("  gen0/gen1 pair missing"); continue
    for g in gens:
        k = g.rsplit("_", 1)[1][:-4]
        a, b = f"{R}/{d}/{g0[0]}", f"{R}/{d}/{g}"
        if md5[g0[0]] == md5[g]:
            print(f"  gen{k} vs gen0: bit-identical PASS"); continue
        x, y = frames(a), frames(b)
        if x.shape != y.shape:
            print(f"  gen{k} vs gen0: shape differs {x.shape} vs {y.shape} FAIL"); continue
        pcc = np.corrcoef(x.ravel(), y.ravel())[0, 1]
        mse = np.mean((x - y) ** 2)
        psnr = float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)
        print(f"  gen{k} vs gen0: PCC={pcc:.6f} PSNR={psnr:.2f} dB {'PASS' if pcc >= 0.999 and psnr >= 40 else 'FAIL'}")
