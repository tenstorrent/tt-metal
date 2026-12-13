"""t1735 sync proxy (CPU, no model): lag between mouth-area motion and the loudness of the sound in a clip.
usage: python -I sync1735.py <clip.mp4>...  -> one JSON line per clip.
Video: gray frames at 96x54; per cell of a 6x6 grid the frame-to-frame |difference|; sound: RMS per video frame.
Both are high-passed (minus a 1 s moving mean) and normalised; for each cell the cross-correlation is taken at lags
-0.5..+0.5 s; the cell with the best peak is the 'mouth' (a speaker fills a few cells, the rest of the picture is still).
Positive lag = the motion follows the sound. null = the same peak with the sound shifted by 3.1 s (what chance gives).
Not SyncNet: a proxy, read with a look at frames and waveform of a few clips."""
import json, os, sys
import numpy as np, av

def load(p):
    c = av.open(p); v = c.streams.video[0]; fps = float(v.average_rate)
    fr = []
    for f in c.decode(video=0):
        g = f.to_ndarray(format="gray")
        h, w = g.shape; fr.append(g[: h // 54 * 54, : w // 96 * 96].reshape(54, h // 54, 96, w // 96).mean((1, 3)))
    c.close(); c = av.open(p); a = []; sr = None
    for f in c.decode(audio=0):
        x = f.to_ndarray().astype(np.float32); sr = f.sample_rate; a.append(x.mean(0) if x.ndim > 1 else x)
    c.close()
    return np.array(fr, np.float32), fps, (np.concatenate(a) if a else np.zeros(0, np.float32)), sr

def hp(x, n):
    k = np.ones(n) / n; x = x - np.convolve(x, k, "same"); s = x.std(); return x / s if s > 0 else x

def peak(m, e, maxlag):
    n = min(len(m), len(e)); m, e = m[:n], e[:n]; best = (-9, 0)
    for L in range(-maxlag, maxlag + 1):
        a, b = (m[L:], e[: n - L]) if L >= 0 else (m[: n + L], e[-L:])
        c = float(np.mean(a * b)); best = max(best, (c, L))
    return best

def run(p):
    fr, fps, a, sr = load(p)
    d = np.abs(np.diff(fr, axis=0)); T = len(d)
    cells = d.reshape(T, 6, 9, 6, 16).mean((2, 4)).reshape(T, 36)
    box = os.environ.get("SYNC_BOX")  # x0,y0,x1,y1 in 1344x768 pixels: the mouth area of a still speaker, one cell
    if box:
        x0, y0, x1, y1 = [int(v) for v in box.split(",")]
        cells = d[:, y0 * 54 // 768:y1 * 54 // 768, x0 * 96 // 1344:x1 * 96 // 1344].mean((1, 2))[:, None]
    hop = int(round(sr / fps)); env = np.array([np.sqrt(np.mean(a[i * hop:(i + 1) * hop] ** 2)) if len(a) >= (i + 1) * hop else 0 for i in range(T + 1)])[1:T + 1]
    w = int(fps)
    e = hp(env, w); ml = int(round(0.5 * fps)); sh = int(round(3.1 * fps))
    best = max((peak(hp(cells[:, k], w), e, ml) + (k,) for k in range(cells.shape[1])))
    null = max(peak(hp(cells[:, k], w), np.roll(e, sh), ml)[0] for k in range(cells.shape[1]))
    return {"clip": p.rsplit("/", 1)[-1], "fps": round(fps, 2), "frames": T + 1, "sound_s": round(len(a) / sr, 2), "lag_ms": round(best[1] / fps * 1000), "corr": round(best[0], 3), "null_corr": round(null, 3), "cell": best[2]}

if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(json.dumps(run(p)), flush=True)
