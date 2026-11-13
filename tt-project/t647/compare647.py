"""t647: per-cell verdicts. repro: the test's audio lines (bit-identical, else PCC >= 0.999, asserted in the test).
e2e: the mp4 against #636's (md5, else PCC >= 0.999 and PSNR >= 40 dB over all decoded RGB frames).
Usage: compare647.py <data dir>."""
import glob, hashlib, re, subprocess, sys
import numpy as np

root = sys.argv[1]
REF = "/home/smarton/fasth3/data/t636/out_on/home/h3_turbo_artifacts/fl2va_turbo_1344x768_5s_4fwd.mp4"
fails = 0

log = f"{root}/out_repro/run.log"
try:
    text = open(log, errors="replace").read()
    for line in re.findall(r"(?:capture|replay)[^\n]*(?:bit-identical|waveform PCC)[^\n]*", text):
        print("repro:", line.strip())
    ok = bool(re.search(r"^=+ 1 passed", text, re.M)) and not re.search(r"^=+ .*(failed|error)", text, re.M)
    print("VERDICT repro", "pass" if ok else "fail")
    fails += not ok
except OSError as e:
    print("VERDICT repro fail:", e); fails += 1

found = sorted(glob.glob(f"{root}/out_e2e/home/h3_turbo_artifacts/*.mp4"))
if len(found) != 1:
    print(f"VERDICT e2e fail: expected one mp4, found {found}"); sys.exit(fails + 1)
md5 = {p: hashlib.md5(open(p, "rb").read()).hexdigest() for p in (REF, found[0])}
print("md5", md5)
if md5[REF] == md5[found[0]]:
    print("VERDICT e2e pass: bit-identical"); sys.exit(fails)


def frames(path):
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", path], capture_output=True, text=True, check=True).stdout.strip()
    w, h = map(int, probe.split(","))
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).astype(np.float64)


a, b = frames(REF), frames(found[0])
if a.shape != b.shape:
    print(f"VERDICT e2e fail: shapes {a.shape} vs {b.shape}"); sys.exit(fails + 1)
pcc = np.corrcoef(a.ravel(), b.ravel())[0, 1]
mse = np.mean((a - b) ** 2)
psnr = float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)
ok = pcc >= 0.999 and psnr >= 40
print(f"e2e PCC {pcc:.6f} PSNR {psnr:.2f} dB")
print("VERDICT e2e", "pass" if ok else "fail")
sys.exit(fails + (not ok))
