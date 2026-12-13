# task #1763 (message 5301, check iii): a copy of a 16-bit WAV at a raised level, made on the box from a file already
# there (sent through stdin; nothing is brought to the box). usage: python -I - <src.wav> <dst.wav> <gain dB>
import math, os, sys, wave
import numpy as np
src, dst, db = sys.argv[1], sys.argv[2], float(sys.argv[3])
w = wave.open(src, "rb"); p = w.getparams()
assert p.sampwidth == 2 and p.comptype == "NONE", p
x = np.frombuffer(w.readframes(p.nframes), dtype="<i2").astype(np.float64); w.close()
y = x * 10 ** (db / 20); pk0 = np.abs(x).max() / 32768; pk1 = np.abs(y).max() / 32768
assert pk1 < 0.999, ("would clip", pk1)
o = wave.open(dst + ".tmp", "wb"); o.setparams(p); o.writeframes(np.round(y).astype("<i2").tobytes()); o.close()
os.replace(dst + ".tmp", dst)
print("gain %s: %s -> %s, %+.1f dB, peak %.2f -> %.2f dBFS, %d frames" % (os.getcwd(), src, dst, db, 20 * math.log10(pk0), 20 * math.log10(pk1), p.nframes))
