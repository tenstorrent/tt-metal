"""t636: compare the on/off H3 Turbo mp4s. Bit-identical (md5), else PCC and PSNR over all decoded RGB frames.
Pass: identical, or PCC >= 0.999 and PSNR >= 40 dB. Usage: compare636.py <data dir>."""
import glob, hashlib, subprocess, sys
import numpy as np

root = sys.argv[1]
paths = {arm: sorted(glob.glob(f"{root}/out_{arm}/home/h3_turbo_artifacts/*.mp4")) for arm in ("on", "off")}
for arm, found in paths.items():
    if len(found) != 1:
        sys.exit(f"{arm}: expected one mp4, found {found}")
md5 = {arm: hashlib.md5(open(p[0], "rb").read()).hexdigest() for arm, p in paths.items()}
print("md5", md5)
if md5["on"] == md5["off"]:
    print("VERDICT pass: bit-identical")
    sys.exit(0)


def frames(path):
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", path], capture_output=True, text=True, check=True).stdout.strip()
    w, h = map(int, probe.split(","))
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).astype(np.float64)


a, b = frames(paths["on"][0]), frames(paths["off"][0])
if a.shape != b.shape:
    sys.exit(f"VERDICT fail: shapes {a.shape} vs {b.shape}")
pcc = np.corrcoef(a.ravel(), b.ravel())[0, 1]
mse = np.mean((a - b) ** 2)
psnr = float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)
ok = pcc >= 0.999 and psnr >= 40
print(f"PCC {pcc:.6f} PSNR {psnr:.2f} dB")
print("VERDICT", "pass" if ok else "fail")
sys.exit(0 if ok else 1)
