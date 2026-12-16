"""Task 1981: mono listening aid. python3 mono1981.py <pairs dir> <pair name>...
Per pair, from its level-matched a and b wavs: <name>-mono-a-then-b.wav, the (L+R)/2 mix of each on both channels, 0.7 s apart."""
import sys, wave
from pathlib import Path
import numpy as np

d = Path(sys.argv[1])
for n in sys.argv[2:]:
    parts = []
    for side in ("a", "b"):
        (f,) = [p for p in sorted(d.glob(f"{n}-{side}-*.wav")) if "-then-" not in p.name]
        with wave.open(str(f)) as w:
            fs, ch = w.getframerate(), w.getnchannels()
            x = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, ch).astype(np.int32)
        parts.append(np.repeat((x.sum(axis=1) // ch)[:, None], 2, 1))
    y = np.concatenate([parts[0], np.zeros((int(0.7 * fs), 2), np.int32), parts[1]]).astype("<i2")
    with wave.open(str(d / f"{n}-mono-a-then-b.wav"), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(fs); w.writeframes(y.tobytes())
    print(n, y.shape, fs)
