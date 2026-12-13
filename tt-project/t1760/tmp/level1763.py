# task #1763 (message 5314, level proof): levelled copies of 16-bit WAVs, made on the box from files already there
# (sent through stdin; nothing is brought to the box). A flat gain in dB; optionally then a peak limit in dBFS
# (look-ahead 5 ms, release 50 ms, gain smoothed over the look-ahead window; '-' for none).
# usage: python -I - <src.wav> <dst.wav> <gain dB> <limit dBFS or -> [<src> <dst> <gain> <limit> ...]
import math, os, sys, wave, hashlib
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
def db(v): return 20 * math.log10(max(v, 1e-9))
a = sys.argv[1:]
assert a and len(a) % 4 == 0, a
for i in range(0, len(a), 4):
    src, dst, g, lim = a[i], a[i + 1], float(a[i + 2]), a[i + 3]
    w = wave.open(src, "rb"); p = w.getparams()
    assert p.sampwidth == 2 and p.comptype == "NONE", p
    raw = w.readframes(p.nframes); w.close()
    x = np.frombuffer(raw, dtype="<i2").astype(np.float64).reshape(-1, p.nchannels) / 32768
    y = x * 10 ** (g / 20)
    if lim != "-":
        thr = 10 ** (float(lim) / 20); k = max(1, int(p.framerate * 0.005)); amp = np.abs(y).max(axis=1)
        m = sliding_window_view(np.pad(amp, (k, k), mode="edge"), 2 * k + 1).max(axis=1)
        need = np.minimum(1.0, thr / np.maximum(m, 1e-9))
        c = 1 - math.exp(-1 / (p.framerate * 0.05)); gs = np.empty_like(need); cur = 1.0
        for n in range(len(need)):
            cur = min(need[n], cur + (1 - cur) * c); gs[n] = cur
        gs = sliding_window_view(np.pad(gs, (k, k), mode="edge"), 2 * k + 1).mean(axis=1)
        y = y * gs[:, None]
    pk0, pk1 = np.abs(x).max(), np.abs(y).max()
    assert pk1 < 0.999, ("would clip", dst, pk1)
    r0, r1 = math.sqrt((x ** 2).mean()), math.sqrt((y ** 2).mean())
    o = wave.open(dst + ".tmp", "wb"); o.setparams(p); o.writeframes(np.round(y * 32768).astype("<i2").tobytes()); o.close()
    os.replace(dst + ".tmp", dst)
    print("level %s -> %s: gain %+.2f dB, limit %s dBFS, peak %.2f -> %.2f dBFS, rms %.2f -> %.2f dBFS (%+.2f dB), %d Hz, %d ch, %d frames, src sha %s" % (
        src, dst, g, lim, db(pk0), db(pk1), db(r0), db(r1), db(r1) - db(r0), p.framerate, p.nchannels, p.nframes, hashlib.sha256(raw).hexdigest()[:12]))
