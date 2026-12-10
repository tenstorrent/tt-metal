"""Task 1700: the sound of each clip by its own quality (not against stock), from the samples the job stored
(out/<label>/frames/<clip>.audio.npy, 2 channels, float). Loudness, peak, clipped samples, quiet floor, DC, silence.
After task 1640's audio1640.py, with 10 s clips and four arms.
Run: tt-project/harness/bin/fasth3-cpu <python> -I tt-project/t1700/audio1700.py > <look folder>/rows/AUDIO.txt
"""
import numpy as np

D = "/home/smarton/fasth3/data/t1700/out"
SEEDS = (44, 42, 43)
ARMS = (
    ("A", "fl1700a-stock"),
    ("B", "fl1700b-lr23"),
    ("C", "fl1700a-lofi-56"),
    ("D", "fl1700b-lr23-lofi-56"),
)
N = 201  # about 50 ms a window on a 10 s clip


def db(x):
    return 20 * np.log10(max(float(x), 1e-12))


print("Sound of each clip by itself, from the stored samples (2 channels). dB are against full scale (1.0).")
print("Arms: A stock, B first forward at two-thirds size, C LoFi on forwards 5 and 6, D both. Flash 10 s text.")
print("quiet floor = the 10th percentile of the RMS over 50 ms windows; clipped = samples at 0.999 or more.")
print("arm    seed   RMS dB  peak dB  quiet floor dB  clipped  DC        silent windows %")
means = {}
for arm, lab in ARMS:
    rows = []
    for s in SEEDS:
        a = np.load(f"{D}/{lab}/frames/{lab}-mos-n243-f6-t-s{s}.audio.npy").astype("f8")
        w = a.shape[1] // N
        win = np.sqrt((a[:, : w * N].reshape(a.shape[0], N, w) ** 2).mean(axis=(0, 2)))
        r = (
            db(np.sqrt((a**2).mean())),
            db(np.abs(a).max()),
            db(np.percentile(win, 10)),
            int((np.abs(a) >= 0.999).sum()),
            float(a.mean()),
            100.0 * float((win < 1e-4).mean()),
        )
        rows.append(r)
        print(f"{arm:<6} {s:<4}  {r[0]:7.1f}  {r[1]:7.1f}  {r[2]:14.1f}  {r[3]:7d}  {r[4]:+.5f}  {r[5]:.1f}")
    m = np.array(rows).mean(axis=0)
    means[arm] = m
    print(f"{arm:<6} mean  {m[0]:7.1f}  {m[1]:7.1f}  {m[2]:14.1f}  {int(m[3]):7d}  {m[4]:+.5f}  {m[5]:.1f}")
for arm in ("B", "C", "D"):
    d = means[arm] - means["A"]
    print(f"{arm} against A (means): RMS {d[0]:+.1f} dB, peak {d[1]:+.1f} dB, quiet floor {d[2]:+.1f} dB")
print("Not listened to by a person; speech and sync are not judged here.")
