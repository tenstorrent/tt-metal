# task #1763 (message 5301): loudness rows of the saved float waveforms (wav/<name>.npy, 32 kHz):
# integrated loudness (BS.1770, torchaudio.functional.loudness), peak and RMS in dBFS. Runs with -I from stdin on the
# CPU host at nice 19; prints one JSON line per clip. usage: python -I - <clips root> <label> ...
import sys, json, os, glob, math
import numpy as np
import torch, torchaudio
torch.set_num_threads(4)
SR = 32000
def shape2(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    if x.shape[0] > x.shape[1]:
        x = x.T
    return x
def row(x):
    x = shape2(x)
    l = float(torchaudio.functional.loudness(torch.from_numpy(x), SR))
    pk = float(np.max(np.abs(x))); rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    db = lambda v: round(20 * math.log10(max(v, 1e-9)), 2)
    return {"lufs": round(l, 2), "peak_db": db(pk), "rms_db": db(rms), "peak": round(pk, 4), "ch": int(x.shape[0]), "n": int(x.shape[1])}
t = np.arange(SR * 5) / SR
s = np.sin(2 * np.pi * 997 * t).astype(np.float32)
print(json.dumps({"selftest": "997 Hz sine, both channels, full scale (expect about 0.0 LUFS)", **row(np.stack([s, s]))}))
root = sys.argv[1]
for lab in sys.argv[2:]:
    for f in sorted(glob.glob(os.path.join(root, lab, "wav", "*.npy"))):
        try:
            r = row(np.load(f, allow_pickle=False))
        except Exception as e:
            r = {"error": repr(e)[:200]}
        print(json.dumps({"label": lab, "name": os.path.basename(f)[:-4], **r}))
