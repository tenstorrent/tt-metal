# cut6.py <src wav> <dst wav> <seconds>: the first <seconds> of a PCM wav in the same format (stdlib only, CPU).
import sys
import wave

src, dst, sec = sys.argv[1], sys.argv[2], float(sys.argv[3])
with wave.open(src, "rb") as r:
    p = r.getparams()
    n = int(round(sec * p.framerate))
    assert p.nframes >= n, (p.nframes, n)
    data = r.readframes(n)
with wave.open(dst, "wb") as w:
    w.setparams(p)
    w.writeframes(data)
print(f"channels {p.nchannels} bytes/sample {p.sampwidth} rate {p.framerate} frames {n} of {p.nframes}")
