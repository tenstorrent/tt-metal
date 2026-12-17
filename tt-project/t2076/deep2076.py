"""Task 2076: reads after the dump job that rows2076.py does not make (CPU only).
  deep2076.py <out/dump1> <saved dir> <private dir>
1. the forward-by-forward time profile of the distance between the arms' predicted sound velocity (0.5 s bins);
2. which coordinates of the sound rows' positions differ between the arms;
3. a spectrogram picture of the three arms over 5.8-8.2 s (control, coarse, audio4) from the job's raw wavs;
4. the picture of the candidate arm beside the coarse arm and control (Y PSNR on a few frames, one frame strip)."""
import json, sys, wave
from pathlib import Path
import numpy as np

O, S, P = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
D = O / "dump"


def files(arm):
    m = json.loads((D / arm / "meta.json").read_text())
    out = []
    for c, call in enumerate(m["calls"] if "calls" in m else []):
        pass
    fs = sorted((D / arm).glob("c*-f*-va.npy"))
    return fs


def tgt(arm, f):
    """target sound rows of a dump file (the last 810 rows are the clip's own sound, the rows before are the voice)."""
    a = np.load(f).astype(np.float64)
    return a[-810:] if a.shape[0] == 1320 else a


print("== 1. per forward, distance of the predicted sound velocity coarse against control, per 0.5 s of the clip (80 frames a second)")
fc, fk = files("control"), files("coarse")
print("files:", [f.name for f in fc], "|", [f.name for f in fk])
hdr = "fwd | " + " ".join(f"{b * 0.5:4.1f}" for b in range(20))
print(hdr)
prof = []
for i, (a, b) in enumerate(zip(fc, fk)):
    va, vb = tgt("control", a), tgt("coarse", b)
    row = []
    for s in range(0, 800, 40):
        e = min(810, s + 40)
        row.append(np.linalg.norm(vb[s:e] - va[s:e]) / np.linalg.norm(va[s:e]))
    prof.append(row)
    print(f"{i + 1}   | " + " ".join(f"{r:4.2f}" for r in row))
np.save(S / "v-rel-halfsecond-coarse-control.npy", np.array(prof))

print("\n== 2. positions of the sound rows, control against coarse (first forward's layout)")
pc = np.load(D / "control" / "c0-layout-position_ids.npy")
pk = np.load(D / "coarse" / "c0-layout-position_ids.npy")
ac = np.load(D / "control" / "c0-layout-audio_indices.npy")
ak = np.load(D / "coarse" / "c0-layout-audio_indices.npy")
qc, qk = pc[ac], pk[ak]
for d, n in enumerate(("time", "height", "width")):
    df = np.abs(qc[:, d] - qk[:, d])
    print(f"{n}: rows that differ {int((df > 0).sum())} of {len(df)}, largest {df.max():.4f}; control values {np.unique(qc[:, d])[:4]}..{np.unique(qc[:, d])[-2:]} coarse {np.unique(qk[:, d])[:4]}..{np.unique(qk[:, d])[-2:]}")
tc = np.load(D / "control" / "c0-layout-token_tags.npy")
tk = np.load(D / "coarse" / "c0-layout-token_tags.npy")
print("token tags control", dict(zip(*[x.tolist() for x in np.unique(tc, return_counts=True)])), "coarse", dict(zip(*[x.tolist() for x in np.unique(tk, return_counts=True)])))
vc = np.load(D / "control" / "c0-layout-video_indices.npy")
vk = np.load(D / "coarse" / "c0-layout-video_indices.npy")
for nm, p, v in (("control", pc, vc), ("coarse", pk, vk)):
    q = p[v]
    print(nm, "picture rows: time values", len(np.unique(q[:, 0])), "height values", len(np.unique(q[:, 1])), "width values", len(np.unique(q[:, 2])),
          "width step", float(np.diff(np.unique(q[:, 2]))[:1]), "height step", float(np.diff(np.unique(q[:, 1]))[:1]))


def rd(p):
    with wave.open(str(p)) as w:
        n, ch, sr = w.getnframes(), w.getnchannels(), w.getframerate()
        x = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch).astype(np.float64) / 32768.0
    return x.mean(1), sr


print("\n== 3. spectrogram picture, 5.8-8.2 s, the three arms (raw wavs of job 451)")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(3, 1, figsize=(16, 11), sharex=True)
for k, arm in enumerate(("control", "coarse", "audio4")):
    x, sr = rd(O / f"{arm}-s42.wav")
    t0, t1 = 5.8, 8.2
    y = x[int(t0 * sr):int(t1 * sr)]
    ax[k].specgram(y, NFFT=1024, Fs=sr, noverlap=896, cmap="magma", vmin=-110, vmax=-30, xextent=(t0, t1))
    ax[k].set_ylim(0, 8000)
    ax[k].set_title({"control": "control (dense, 6 forwards)", "coarse": "coarse (C2S coarse-only as built)", "audio4": "audio4 (candidate: sound held in the 2 coarse forwards, stepped in the 4 full forwards)"}[arm])
    for a, b, w in ((6.30, 6.58, "make"), (6.58, 6.93, "carrots"), (7.26, 7.94, "instantly")):
        ax[k].axvline(a, color="w", lw=0.6, ls=":")
        ax[k].axvline(b, color="w", lw=0.6, ls=":")
        ax[k].text((a + b) / 2, 7400, w + " (window from the dense arm)", color="w", ha="center", fontsize=8)
ax[2].set_xlabel("s")
fig.tight_layout()
fig.savefig(P / "spec-5.8-8.2s-three-arms-job451.png", dpi=80)
print("wrote", P / "spec-5.8-8.2s-three-arms-job451.png")

print("\n== 4. picture of the candidate arm (Y plane of the job's raw frames)")
W, H = 1344, 768
fsz = W * H * 3 // 2


def yframe(arm, i):
    p = O / "frames" / f"{arm}-s42.yuv"
    n = p.stat().st_size // fsz
    with open(p, "rb") as f:
        f.seek(i * fsz)
        return np.frombuffer(f.read(W * H), dtype=np.uint8).reshape(H, W).astype(np.float64), n


def psnr(a, b):
    m = ((a - b) ** 2).mean()
    return 99.0 if m == 0 else 10 * np.log10(255 ** 2 / m)


rows = []
for i in (0, 8, 24, 60, 120, 180, 242):
    c, n = yframe("control", i)
    k, _ = yframe("coarse", i)
    a, _ = yframe("audio4", i)
    rows.append((i, psnr(k, c), psnr(a, c), psnr(a, k), c.mean(), k.mean(), a.mean()))
print("frames in file", n)
print("frame | PSNR coarse-control | audio4-control | audio4-coarse | mean Y control coarse audio4")
for r in rows:
    print(f"{r[0]:5d} | {r[1]:6.2f} | {r[2]:6.2f} | {r[3]:6.2f} | {r[4]:6.1f} {r[5]:6.1f} {r[6]:6.1f}")
from PIL import Image
strip = np.concatenate([yframe(arm, 120)[0][::2, ::2] for arm in ("control", "coarse", "audio4")], axis=1).astype(np.uint8)
Image.fromarray(strip).save(S / "frame120-control-coarse-audio4.png")
print("wrote", S / "frame120-control-coarse-audio4.png")
