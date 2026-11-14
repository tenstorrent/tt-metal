"""t648: per cell and seed, compare the AdaLN-tables on vs off mp4s. Bit-identical (md5), else PCC and PSNR over all
decoded RGB frames. Pass: identical, or PCC >= 0.999 and PSNR >= 40 dB. Also prints each arm's "denoise breakdown"
lines (the speed check reads turbo seed 0's; both arms' are warm gens) and the repro cell's result. Usage: compare648.py <data dir>."""
import glob, hashlib, os, re, subprocess, sys
import numpy as np

root = sys.argv[1]


def frames(path):
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", path], capture_output=True, text=True, check=True).stdout.strip()
    w, h = map(int, probe.split(","))
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).astype(np.float64)


fail = 0
for cell in ("turbo", "eros"):
    for arm in ("on", "off"):
        # one dir per arm, or per arm and part (out_<cell>_<arm>_a: seed 0, _b: seeds 1,2)
        for log in sorted(glob.glob(f"{root}/out_{cell}_{arm}/run.log") + glob.glob(f"{root}/out_{cell}_{arm}_?/run.log")):
            for line in open(log, errors="replace"):
                if "denoise breakdown" in line or "t648 gen " in line:
                    print(f"{cell} {arm}:", re.sub(r".*(t648 gen|denoise breakdown)", r"\1", line.rstrip()))
    on = sorted(glob.glob(f"{root}/out_{cell}_on/mp4/{cell}_s*.mp4") + glob.glob(f"{root}/out_{cell}_on_?/mp4/{cell}_s*.mp4"))
    if not on:
        print(f"{cell}: no mp4s"); fail += 1; continue
    for a_path in on:
        name = os.path.basename(a_path)
        b_path = a_path.replace(f"/out_{cell}_on", f"/out_{cell}_off")
        if not os.path.exists(b_path):
            print(f"{cell} {name}: no off mp4"); fail += 1; continue
        md5 = [hashlib.md5(open(p, "rb").read()).hexdigest() for p in (a_path, b_path)]
        if md5[0] == md5[1]:
            print(f"{cell} {name}: VERDICT pass bit-identical md5 {md5[0]}"); continue
        a, b = frames(a_path), frames(b_path)
        if a.shape != b.shape:
            print(f"{cell} {name}: VERDICT fail shapes {a.shape} vs {b.shape}"); fail += 1; continue
        pcc = np.corrcoef(a.ravel(), b.ravel())[0, 1]
        mse = np.mean((a - b) ** 2)
        psnr = float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)
        ok = pcc >= 0.999 and psnr >= 40
        print(f"{cell} {name}: md5 {md5[0]} vs {md5[1]} PCC {pcc:.6f} PSNR {psnr:.2f} dB VERDICT {'pass' if ok else 'fail'}")
        fail += not ok
log = f"{root}/out_repro_on/run.log"
if os.path.exists(log):
    text = open(log, errors="replace").read()
    ok = re.search(r"^=+ 1 passed", text, re.M) is not None
    print("repro on:", "VERDICT pass" if ok else "VERDICT fail", "|", "".join(re.findall(r"^\[t648\] cell .*rc=.*$", text, re.M)))
    fail += not ok
log = f"{root}/out_release_on/run.log"
if os.path.exists(log):
    text = open(log, errors="replace").read()
    ok = re.search(r"^=+ 1 passed", text, re.M) is not None
    print("release on:", "VERDICT pass" if ok else "VERDICT fail", "|", " ".join(re.findall(r"t648 release \w+: [^\n]*", text)))
    fail += not ok
log = f"{root}/out_e2e_on/run.log"
if os.path.exists(log):
    text = open(log, errors="replace").read()
    ok = re.search(r"^=+ 1 passed", text, re.M) is not None
    print("e2e on:", "VERDICT pass" if ok else "VERDICT fail", "|", " ".join(re.findall(r"wrote \S+\.mp4", text)))
    fail += not ok
sys.exit(1 if fail else 0)
