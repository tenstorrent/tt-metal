"""t645: md5, then PCC and PSNR of decoded frames, for e25s vs e25soff and e25g vs #641's r5 LTX-2.5 4x8 mp4."""
import hashlib, os, subprocess, sys
import numpy as np

R = sys.argv[1]
PAIRS = [
    ("ltx25-2x4 on vs fuseres-off", f"{R}/out_e25s", f"{R}/out_e25soff"),
    ("ltx25-4x8 vs #641 r5", f"{R}/out_e25g", "/home/smarton/fasth3/data/t634/out_e25on"),
]


def frames(p):
    w, h = map(int, os.path.basename(p).split("_")[3].split("x"))
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", p, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).astype(np.float64)


for label, a_dir, b_dir in PAIRS:
    if not (os.path.isdir(a_dir) and os.path.isdir(b_dir)):
        print(f"{label}: missing run dir"); continue
    names = sorted(n for n in os.listdir(a_dir) if n.endswith(".mp4") and os.path.exists(f"{b_dir}/{n}"))
    if not names:
        print(f"{label}: no common mp4"); continue
    for n in names:
        md5 = [hashlib.md5(open(f"{d}/{n}", "rb").read()).hexdigest() for d in (a_dir, b_dir)]
        if md5[0] == md5[1]:
            print(f"{label} {n}: bit-identical md5={md5[0]} PASS"); continue
        a, b = frames(f"{a_dir}/{n}"), frames(f"{b_dir}/{n}")
        if a.shape != b.shape:
            print(f"{label} {n}: shape differs {a.shape} vs {b.shape} FAIL"); continue
        pcc = np.corrcoef(a.ravel(), b.ravel())[0, 1]
        mse = np.mean((a - b) ** 2)
        psnr = float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)
        print(f"{label} {n}: md5 differ ({md5[0]} vs {md5[1]}) PCC={pcc:.6f} PSNR={psnr:.2f} dB "
              f"{'PASS' if pcc >= 0.999 and psnr >= 40 else 'FAIL'}")
