# task #1773 (message 5339, card level 2): levelled copies of 16-bit WAVs, made on the box from files already there
# (sent through stdin; nothing is brought to the box). The intake setting: a flat gain, then the peak limiter of task
# 1763 (look-ahead 5 ms, release 50 ms, gain smoothed over the look-ahead window) at <limit dBFS>; the gain is searched
# so that the limited file reads <target LUFS> (BS.1770 integrated loudness, the steps of torchaudio.functional.loudness
# in numpy: K-weighting, 400 ms blocks at 75% overlap, gates at -70 LUFS and 10 LU under the gated mean).
# usage: python -I - <src.wav> <dst.wav> <target LUFS> <limit dBFS> [<src> <dst> <target> <limit> ...]
#        python -I - --lufs <file.wav | file.npy at 32 kHz> ...     (loudness only, for the cross-check)
import math, os, sys, wave, hashlib
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
try:
    from scipy.signal import lfilter
except Exception:
    lfilter = None
def db(v): return 20 * math.log10(max(v, 1e-9))
def biquad(x, b, a):
    if lfilter is not None:
        y = lfilter(b, a, x, axis=0)
    else:
        y = np.empty_like(x); b0, b1, b2 = b; _, a1, a2 = a
        for c in range(x.shape[1]):
            x1 = x2 = y1 = y2 = 0.0; xc = x[:, c]; yc = y[:, c]
            for n in range(len(xc)):
                v = b0 * xc[n] + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
                x2 = x1; x1 = xc[n]; y2 = y1; y1 = v; yc[n] = v
    return np.clip(y, -1.0, 1.0)
def lufs(x, sr):
    # x: frames x channels, float64
    w0 = 2 * math.pi * 1500.0 / sr; A = math.exp(4.0 / 40 * math.log(10)); al = math.sin(w0) / 2 / (1 / math.sqrt(2))
    t1 = 2 * math.sqrt(A) * al; t2 = (A - 1) * math.cos(w0); t3 = (A + 1) * math.cos(w0)
    a0 = (A + 1) - t2 + t1
    y = biquad(x, [A * ((A + 1) + t2 + t1) / a0, -2 * A * ((A - 1) + t3) / a0, A * ((A + 1) + t2 - t1) / a0],
               [1.0, 2 * ((A - 1) - t3) / a0, ((A + 1) - t2 - t1) / a0])
    w0 = 2 * math.pi * 38.0 / sr; al = math.sin(w0) / 2 / 0.5; a0 = 1 + al
    y = biquad(y, [(1 + math.cos(w0)) / 2 / a0, (-1 - math.cos(w0)) / a0, (1 + math.cos(w0)) / 2 / a0],
               [1.0, -2 * math.cos(w0) / a0, (1 - al) / a0])
    gs = int(round(0.4 * sr)); st = int(round(gs * 0.25))
    e = sliding_window_view(y ** 2, gs, axis=0)[::st].mean(axis=-1)          # blocks x channels
    g = np.array([1.0, 1.0, 1.0, 1.41, 1.41])[: e.shape[1]]
    l = -0.691 + 10 * np.log10(np.maximum((e * g).sum(axis=1), 1e-30))
    k = l > -70.0
    if not k.any():
        return -math.inf
    rel = -0.691 + 10 * math.log10((e[k].mean(axis=0) * g).sum()) - 10
    k = k & (l > rel)
    return -0.691 + 10 * math.log10((e[k].mean(axis=0) * g).sum())
def limit(y, sr, lim):
    thr = 10 ** (lim / 20); k = max(1, int(sr * 0.005)); amp = np.abs(y).max(axis=1)
    m = sliding_window_view(np.pad(amp, (k, k), mode="edge"), 2 * k + 1).max(axis=1)
    need = np.minimum(1.0, thr / np.maximum(m, 1e-9))
    c = 1 - math.exp(-1 / (sr * 0.05)); gs = np.empty_like(need); cur = 1.0
    for n in range(len(need)):
        cur = min(need[n], cur + (1 - cur) * c); gs[n] = cur
    gs = sliding_window_view(np.pad(gs, (k, k), mode="edge"), 2 * k + 1).mean(axis=1)
    return y * gs[:, None], gs
def load(f):
    w = wave.open(f, "rb"); p = w.getparams()
    assert p.sampwidth == 2 and p.comptype == "NONE", p
    raw = w.readframes(p.nframes); w.close()
    return np.frombuffer(raw, dtype="<i2").astype(np.float64).reshape(-1, p.nchannels) / 32768, p, raw
a = sys.argv[1:]
if a and a[0] == "--lufs":
    t = np.arange(32000 * 5) / 32000; s = np.sin(2 * np.pi * 997 * t)
    print("lufs selftest (997 Hz sine, both channels, full scale; expect about 0.0): %.2f" % lufs(np.stack([s, s], axis=1), 32000))
    for f in a[1:]:
        if f.endswith(".npy"):
            x = np.asarray(np.load(f, allow_pickle=False), dtype=np.float64); sr = 32000
            x = x[:, None] if x.ndim == 1 else (x.T if x.shape[0] < x.shape[1] else x)
        else:
            x, p, _ = load(f); sr = p.framerate
        print("lufs %s: %.2f LUFS, peak %.2f dBFS, %d Hz, %d ch, %d frames" % (f, lufs(x, sr), db(np.abs(x).max()), sr, x.shape[1], x.shape[0]))
    sys.exit(0)
assert a and len(a) % 4 == 0, a
for i in range(0, len(a), 4):
    src, dst, tgt, lim = a[i], a[i + 1], float(a[i + 2]), float(a[i + 3])
    x, p, raw = load(src); sr = p.framerate; l0 = lufs(x, sr)
    g = tgt - l0; steps = 0
    while True:
        y, gs = limit(x * 10 ** (g / 20), sr, lim)
        q = np.round(y * 32768) / 32768; l1 = lufs(q, sr); steps += 1
        if abs(tgt - l1) <= 0.02 or steps >= 25:
            break
        g += tgt - l1
    pk0, pk1 = np.abs(x).max(), np.abs(q).max()
    assert abs(tgt - l1) <= 0.05, ("the gain search did not settle", dst, g, l1)
    assert db(pk1) <= lim + 0.01 and pk1 < 0.999, ("peak over the limit", dst, db(pk1))
    r0, r1 = math.sqrt((x ** 2).mean()), math.sqrt((q ** 2).mean())
    o = wave.open(dst + ".tmp", "wb"); o.setparams(p); o.writeframes(np.round(y * 32768).astype("<i2").tobytes()); o.close()
    os.replace(dst + ".tmp", dst)
    print("level %s -> %s: target %.1f LUFS, limit %g dBFS, gain %+.2f dB (%d steps), loudness %.2f -> %.2f LUFS, peak %.2f -> %.2f dBFS, rms %.2f -> %.2f dBFS (%+.2f dB), limiter at work on %.1f%% of the frames, deepest cut %.2f dB, %d Hz, %d ch, %d frames, src sha %s" % (
        src, dst, tgt, lim, g, steps, l0, l1, db(pk0), db(pk1), db(r0), db(r1), db(r1) - db(r0),
        100.0 * float((gs < 0.999).mean()), -db(float(gs.min())), sr, p.nchannels, p.nframes, hashlib.sha256(raw).hexdigest()[:12]))
