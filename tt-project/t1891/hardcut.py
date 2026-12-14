"""t1891: read the hard cut in a clip: per-frame luma step, the frames around the largest, and the sound there."""
import sys

import av
import numpy as np

path = sys.argv[1]
c = av.open(path)
v = c.streams.video[0]
print("video", v.codec_context.name, v.width, v.height, "fps", float(v.average_rate), "frames", v.frames)
ys = []
for f in c.decode(video=0):
    ys.append(f.to_ndarray(format="gray").astype(np.float32))
ys = np.stack(ys)
n = len(ys)
d = np.abs(ys[1:] - ys[:-1]).mean(axis=(1, 2))
mean = ys.mean(axis=(1, 2))
order = np.argsort(-d)[:5]
print(
    "frames",
    n,
    "median step",
    round(float(np.median(d)), 2),
    "largest steps (frame, grey levels):",
    [(int(i + 1), round(float(d[i]), 1)) for i in order],
)
k = int(order[0]) + 1
for i in range(max(1, k - 4), min(n, k + 5)):
    a, b = ys[i - 1], ys[i]
    cc = float(np.corrcoef(a[::4, ::4].ravel(), b[::4, ::4].ravel())[0, 1])
    print(f"frame {i}: step {d[i - 1]:.1f} mean {mean[i]:.1f} corr-to-prev {cc:.3f}")
# does the picture after the cut go on from the one before (same scene shifted) or is it another scene?
pre, post = ys[k - 1], ys[k]
for j in (0, n - 1, k - 2, min(n - 1, k + 8)):
    print(
        f"corr frame {k} to frame {j}: {float(np.corrcoef(post[::4, ::4].ravel(), ys[j][::4, ::4].ravel())[0, 1]):.3f};"
        f" frame {k - 1} to frame {j}: {float(np.corrcoef(pre[::4, ::4].ravel(), ys[j][::4, ::4].ravel())[0, 1]):.3f}"
    )
# row bands: does the step sit in the whole frame or in bands (a decode seam)?
rows = np.abs(post - pre).mean(axis=1)
cols = np.abs(post - pre).mean(axis=0)
print("step by 8 row bands:", [round(float(x), 1) for x in rows.reshape(8, -1).mean(axis=1)])
print("step by 8 col bands:", [round(float(x), 1) for x in cols[: len(cols) // 8 * 8].reshape(8, -1).mean(axis=1)])
# duplicates or dropped frames near the cut
print("zero-step frames (held):", [int(i + 1) for i in np.where(d < 0.05)[0]][:20])
c.close()
c = av.open(path)
if c.streams.audio:
    a = c.streams.audio[0]
    sr = a.rate
    chunks = [f.to_ndarray() for f in c.decode(audio=0)]
    x = np.concatenate(chunks, axis=-1).astype(np.float32)
    x = x.reshape(-1, a.channels).T if x.shape[0] == 1 and a.channels > 1 else x
    mono = x.mean(axis=0)
    if np.abs(mono).max() > 2:
        mono = mono / 32768.0
    hop = int(sr / 24)
    m = len(mono) // hop
    rms = np.sqrt((mono[: m * hop].reshape(m, hop) ** 2).mean(axis=1))
    print(
        "audio",
        a.codec_context.name,
        sr,
        "Hz",
        a.channels,
        "ch",
        round(len(mono) / sr, 2),
        "s; rms per video frame around the cut:",
    )
    print([round(float(r), 4) for r in rms[max(0, k - 8) : k + 9]])
    step = np.abs(np.diff(mono))
    w = step[: m * hop - 1]
    big = np.argsort(-w)[:5]
    print(
        "largest sample steps (time s, size):",
        [(round(float(i / sr), 3), round(float(w[i]), 3)) for i in big],
        "cut at",
        round(k / 24, 3),
        "s",
    )
    spec = np.abs(np.fft.rfft(mono[: m * hop].reshape(m, hop) * np.hanning(hop), axis=1))
    flux = np.sqrt(((spec[1:] - spec[:-1]) ** 2).sum(axis=1)) / (spec[:-1].sum(axis=1) + 1e-6)
    of = np.argsort(-flux)[:5]
    print(
        "largest spectral changes (video frame, flux):",
        [(int(i + 1), round(float(flux[i]), 2)) for i in of],
        "flux at cut:",
        round(float(flux[k - 1]), 2),
        "median",
        round(float(np.median(flux)), 2),
    )
else:
    print("no audio stream")
