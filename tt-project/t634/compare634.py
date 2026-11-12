"""t634: compare the on vs off e2e mp4s (same seed, same tree): md5, then PCC and PSNR of the decoded frames."""
import hashlib, os, subprocess, sys
import numpy as np

R = sys.argv[1]


def frames(p):
    w, h = map(int, os.path.basename(p).split("_")[3].split("x"))
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", p, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).astype(np.float64)


for v in ("e23", "e25"):
    on, off = f"{R}/out_{v}on", f"{R}/out_{v}off"
    if not (os.path.isdir(on) and os.path.isdir(off)):
        print(f"{v}: missing run dir"); continue
    names = sorted(n for n in os.listdir(on) if n.endswith(".mp4") and os.path.exists(f"{off}/{n}"))
    if not names:
        print(f"{v}: no common mp4"); continue
    for n in names:
        md5 = [hashlib.md5(open(f"{d}/{n}", "rb").read()).hexdigest() for d in (on, off)]
        if md5[0] == md5[1]:
            print(f"{v} {n}: bit-identical md5={md5[0]}"); continue
        a, b = frames(f"{on}/{n}"), frames(f"{off}/{n}")
        if a.shape != b.shape:
            print(f"{v} {n}: shape differs {a.shape} vs {b.shape}"); continue
        pcc = np.corrcoef(a.ravel(), b.ravel())[0, 1]
        mse = np.mean((a - b) ** 2)
        psnr = float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)
        print(f"{v} {n}: md5 differ ({md5[0]} vs {md5[1]}) PCC={pcc:.6f} PSNR={psnr:.2f} dB "
              f"{'PASS' if pcc >= 0.999 and psnr >= 40 else 'CHECK'}")
