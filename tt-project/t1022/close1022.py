"""t1022: how close arm A's clips (the head's default for the cell, no switch set) are to job 409's clips of the same
seeds (arm T of #1020: the same two low-res forwards, asked for by MINIMAX_H3_LOWRES_STEPS=2 and
MINIMAX_H3_LOWRES_SCALE=2/3). CPU only, through fasth3-cpu.
  python -I close1022.py <A's out folder> <T's out folder> [<arm name, default A> <other arm's name, default T>]
(P S: the default path of the head that runs forward 4 sparse, against arm S's clips of the first2 job)
Per seed: whether the two mp4 files are byte-identical; PSNR of the decoded frames (mean and lowest frame, dB; 99 =
equal); the share of pixel values that differ; the cosine of the two audio waveforms (the .audio.npy beside the
clips). Last line: the summary over the seeds."""
import filecmp, glob, json, re, sys
import cv2, numpy as np

A, T = sys.argv[1:3]
NA, NT = sys.argv[3:5] if len(sys.argv) > 4 else ("A", "T")


def frames(p):
    cap = cv2.VideoCapture(p)
    while True:
        ok, f = cap.read()
        if not ok:
            return
        yield f


rows = []
for a in sorted(glob.glob(f"{A}/{NA}_s*.mp4"), key=lambda p: int(re.search(r"_s(\d+)\.mp4", p)[1])):
    s = int(re.search(r"_s(\d+)\.mp4", a)[1])
    t = f"{T}/{NT}_s{s}.mp4"
    row = {"seed": s, "same_file": filecmp.cmp(a, t, shallow=False)}
    ps, diff = [], []
    for fa, ft in zip(frames(a), frames(t)):
        d = fa.astype(np.float32) - ft
        mse = float((d ** 2).mean())
        ps.append(99.0 if mse == 0 else float(10 * np.log10(255 ** 2 / mse)))
        diff.append(float((d != 0).mean()))
    row |= {"frames": len(ps), "psnr_mean": round(float(np.mean(ps)), 2), "psnr_min": round(min(ps), 2),
            "differing": round(float(np.mean(diff)), 5)}
    try:
        x, y = (np.load(f"{f}_s{s}.audio.npy").astype(np.float64).ravel() for f in (f"{A}/{NA}", f"{T}/{NT}"))
        n = min(len(x), len(y))
        row["audio_cos"] = round(float(x[:n] @ y[:n] / (np.linalg.norm(x[:n]) * np.linalg.norm(y[:n]) + 1e-12)), 5)
    except (OSError, ValueError) as e:
        row["audio_cos"] = None
    rows.append(row)
    print(json.dumps(row), flush=True)
if rows:
    print(f"{NA} against {NT} on {len(rows)} seeds ({', '.join(str(r['seed']) for r in rows)}): byte-identical files "
          f"{sum(r['same_file'] for r in rows)}; PSNR mean {np.mean([r['psnr_mean'] for r in rows]):.2f} dB, lowest seed "
          f"{min(r['psnr_mean'] for r in rows):.2f} dB, lowest frame {min(r['psnr_min'] for r in rows):.2f} dB; audio cosine "
          f"lowest {min((r['audio_cos'] for r in rows if r['audio_cos'] is not None), default=None)}")
else:
    print(f"{NA} against {NT}: no clip of arm {NA}")
