"""Task 2028: reads of raw vocoder output (float, channels x samples .npy) or of a decoded recording (.wav), CPU only.
Task 2001's reader (the mallow scene's spoken line; Harry's clip: 5 s) with two more reads: the noise floor (the level of
the quiet 50 ms frames of the mono mix) and, from the recogniser's words, which words of the spoken line were heard and
which words heard are outside the line. A .wav keeps its own rate for peak, clipped samples and raw/<label>.wav (the
bands are read at <rate>). The clips and the reference recording go through this one reader.
python -I read2028.py <out dir> <rate> [--asr <whisper dir>] [--pair <name>=<label a>,<label b>]... <label>=<file.npy|file.wav>...
Per clip one JSON row in <out dir>/read.jsonl:
  lufs (gated, mono mix, the project's reader), peak dBFS, clipped samples (|x| >= 0.999, any channel),
  energy above 4 / 8 / 12 kHz against the speech band (300-3400 Hz), in dB, on speech frames,
  spectral flatness (geometric / arithmetic mean of the power spectrum) on speech frames, 300 Hz-8 kHz and 4-16 kHz,
  95 % roll-off, long-term spectrum by band (dB against the whole), left/right correlation and the level the mono mix loses,
  noise floor: 5th percentile of the power of 50 ms frames (hop 25 ms) of the mono mix, dBFS, and against the speech frames,
  Whisper: text, word error against the spoken line, the line's words heard / not heard, words outside the line,
  mean word probability, mean segment log-probability.
Wavs: <out dir>/raw/<label>.wav (16-bit, as rendered) and, per --pair, <out dir>/pairs/<name>-{a-<label a>,b-<label b>,a-then-b}.wav
at one loudness (the quieter clip's level, or lower if a peak would pass -1 dBFS)."""
import json, re, socket, sys
from pathlib import Path
import numpy as np
from scipy import signal

LINES = "here is something i've never admitted on stream i can't function without strawberry milk".split()
BANDS = [(0, 300), (300, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 12000), (12000, 16000)]
VOICE = (300, 3400)  # the voice band: one more side-against-mid row


def kw(x, fs):
    f0, G, Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    K = 10 ** (G / 20); w = np.tan(np.pi * f0 / fs); vb = K ** 0.499666774155; a0 = 1 + w / Q + w * w
    sh = (np.array([(K + vb * w / Q + w * w) / a0, 2 * (w * w - K) / a0, (K - vb * w / Q + w * w) / a0]),
          np.array([1, 2 * (w * w - 1) / a0, (1 - w / Q + w * w) / a0]))
    f0, Q = 38.13547087602444, 0.5003270373238773; w = np.tan(np.pi * f0 / fs); a0 = 1 + w / Q + w * w
    hp = (np.array([1, -2, 1.0]), np.array([1, 2 * (w * w - 1) / a0, (1 - w / Q + w * w) / a0]))
    return signal.lfilter(hp[0], hp[1], signal.lfilter(sh[0], sh[1], x))


def lufs(x, fs):
    y = kw(x, fs); n, hop = int(0.4 * fs), int(0.1 * fs)
    z = np.array([np.mean(y[i:i + n] ** 2) for i in range(0, y.size - n + 1, hop)])
    L = -0.691 + 10 * np.log10(z + 1e-12); g = z[L > -70]
    if g.size == 0:
        return None
    rel = -0.691 + 10 * np.log10(g.mean()) - 10; g = z[L > max(-70, rel)]
    return float(-0.691 + 10 * np.log10(g.mean() + 1e-12)) if g.size else None


def words_read(ws):
    """Word error of the words heard against the spoken line, and what the alignment with the fewest edits leaves:
    the line's words not heard and the heard words that are no word of the line at that place (a misheard word counts in both)."""
    a, b = ws, LINES
    d = np.zeros((len(a) + 1, len(b) + 1), int); d[:, 0] = range(len(a) + 1); d[0, :] = range(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    i, j = len(a), len(b); hi = set(); hj = set()
    while i > 0 and j > 0:
        if a[i - 1] == b[j - 1] and d[i, j] == d[i - 1, j - 1]:
            hi.add(i - 1); hj.add(j - 1); i -= 1; j -= 1
        elif d[i, j] == d[i - 1, j - 1] + 1:
            i -= 1; j -= 1  # one word heard as another
        elif d[i, j] == d[i - 1, j] + 1:
            i -= 1  # a word heard that the line does not have
        else:
            j -= 1  # a word of the line not heard
    return {"word_err": round(float(d[-1, -1]) / len(b), 3), "line_heard": len(hj),
            "line_missed": [w for k, w in enumerate(b) if k not in hj], "extra": [w for k, w in enumerate(a) if k not in hi]}


def floor(m, fs):
    """Noise floor of the mono mix: the power of 50 ms frames (hop 25 ms); the floor is the 5th percentile of the frames,
    read in dB re full scale and against the mean of the speech frames (frames within 25 dB of the loud ones)."""
    n, hop = int(0.05 * fs), int(0.025 * fs)
    z = np.array([np.mean(m[i:i + n] ** 2) for i in range(0, m.size - n + 1, hop)])
    if z.size == 0:
        return {}
    lv = lambda v: round(float(10 * np.log10(v + 1e-12)), 2)  # -120 = digital silence
    sp = z[z > np.percentile(z, 95) * 10 ** (-25 / 10)]; f5 = float(np.percentile(z, 5))
    return {"noise_floor_dbfs": lv(f5), "noise_floor_rel_db": round(lv(f5) - lv(sp.mean()), 2), "speech_level_dbfs": lv(sp.mean()),
            "quietest_frame_dbfs": lv(z.min()), "frames_25db_under": round(float(np.mean(z <= np.percentile(z, 95) * 10 ** (-25 / 10))), 3)}


def db(v):
    return round(float(10 * np.log10(v + 1e-20)), 2)


def spectrum(m, fs):
    f, _, Z = signal.stft(m, fs=fs, window="hann", nperseg=2048, noverlap=1536, boundary=None, padded=False)
    P = np.abs(Z) ** 2; e = P[(f >= 100) & (f <= 8000)].sum(axis=0)
    sp = e > np.percentile(e, 95) * 10 ** (-25 / 10)
    Ps = P[:, sp]; A = Ps.mean(axis=1)
    band = lambda lo, hi: A[(f >= lo) & (f < hi)].sum()
    speech = band(300, 3400)

    def flat(lo, hi):
        Q = Ps[(f >= lo) & (f < hi)] + 1e-20
        return round(float(np.median(np.exp(np.log(Q).mean(axis=0)) / Q.mean(axis=0))), 4)
    c = np.cumsum(A) / A.sum(); top = lambda lo, v: v if fs / 2 > lo else None
    return {"speech_frames": round(float(sp.mean()), 3),
            "above4k_db": db(band(4000, fs) / speech), "above8k_db": top(8000, db(band(8000, fs) / speech)), "above12k_db": top(12000, db(band(12000, fs) / speech)),
            "above12k_whole_db": top(12000, db(band(12000, fs) / A.sum())),  # the level above 12 kHz against the whole signal
            "flat_03_8k": flat(300, 8000), "flat_4_16k": top(12000, flat(4000, 16000)), "rolloff95_hz": int(f[np.searchsorted(c, 0.95)]),
            "centroid_hz": int((f * A).sum() / A.sum()),
            "ltas_db": {f"{lo}-{hi}": db(band(lo, hi) / A.sum()) for lo, hi in BANDS}}


def stereo(x, fs):
    """Side (L-R)/2 against mid (L+R)/2 on speech frames, whole and by band: what one centred voice leaves outside the mono mix."""
    f, _, Z = signal.stft(x, fs=fs, window="hann", nperseg=2048, noverlap=1536, boundary=None, padded=False)
    M = np.abs((Z[0] + Z[1]) / 2) ** 2; S = np.abs((Z[0] - Z[1]) / 2) ** 2
    e = M[(f >= 100) & (f <= 8000)].sum(axis=0); sp = e > np.percentile(e, 95) * 10 ** (-25 / 10)
    M = M[:, sp].mean(axis=1); S = S[:, sp].mean(axis=1); pick = lambda lo, hi: (f >= lo) & (f < hi)
    return {"side_mid_db": db(S.sum() / M.sum()),
            "side_mid_all_db": db(np.mean(((x[0] - x[1]) / 2) ** 2) / (np.mean(((x[0] + x[1]) / 2) ** 2) + 1e-20)),  # every sample, no frame choice
            "side_mid_band_db": {f"{lo}-{hi}": db(S[pick(lo, hi)].sum() / M[pick(lo, hi)].sum()) for lo, hi in BANDS + [VOICE]}}


def wav16(path, x, fs):
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(x.T, -1, 1), fs, subtype="PCM_16")


def main():
    out = Path(sys.argv[1]); fs0 = fs = int(sys.argv[2]); args = sys.argv[3:]; asr_dir = "/mnt/raid/smarton/fasth3-t1735/dl-whisper"; pairs = []; clips = []
    while args:
        a = args.pop(0)
        if a == "--asr":
            asr_dir = args.pop(0)
        elif a == "--pair":
            n, ab = args.pop(0).split("="); pairs.append((n, *ab.split(",")))
        else:
            clips.append(a.split("=", 1))
    out.mkdir(parents=True, exist_ok=True)
    asr = None
    if asr_dir != "none":
        from faster_whisper import WhisperModel
        asr = WhisperModel(asr_dir, device="cpu", compute_type="float32", cpu_threads=4)
    X = {}; rows = {}
    with open(out / "read.jsonl", "a") as fh:
        for label, f in clips:
            fs = native = fs0; xn = None
            if f.endswith(".npy"):
                x = np.load(f, allow_pickle=False).astype(np.float64)
            else:  # a recording (wav, flac) at its own rate, no pair
                import soundfile as sf
                x, fs = sf.read(f, always_2d=True); x = x.T.astype(np.float64); native = fs
                if fs != fs0:  # read at the clips' rate, so bands and flatness use the same bins; bands above its own Nyquist are dropped below
                    xn = x; x = signal.resample_poly(x, fs0, fs, axis=1); fs = fs0
            x = np.squeeze(x); x = x[None] if x.ndim == 1 else x
            x = x.T if x.shape[0] > x.shape[1] else x
            X[label] = x; m = x.mean(axis=0); l = lufs(m, fs)
            p = x if xn is None else xn  # peak and clipped samples on the samples as they came (a .wav at its own rate)
            r = {"label": label, "file": f, "rate": fs, "channels": int(x.shape[0]), "dur_s": round(x.shape[1] / fs, 2),
                 "lufs": None if l is None else round(l, 2), "peak_dbfs": round(float(20 * np.log10(np.abs(p).max() + 1e-12)), 2),
                 "clipped": int((np.abs(p) >= 0.999).any(axis=0).sum()), "over_0p9": int((np.abs(p) >= 0.9).any(axis=0).sum()),
                 "over_0p7": int((np.abs(p) >= 0.7).any(axis=0).sum()), "rms_db": db(np.mean(m ** 2)),
                 "crest_db": round(float(20 * np.log10(np.abs(p).max() + 1e-12)) - db(np.mean(x ** 2)), 2)}
            if x.shape[0] == 2:
                r["lr_corr"] = round(float(np.corrcoef(x[0], x[1])[0, 1]), 4)
                r["mono_loss_db"] = round(db(np.mean(m ** 2)) - db(np.mean(x ** 2)), 2)
            r.update(spectrum(m, fs)); r.update(floor(m, fs)); r["host"] = socket.gethostname().split(".")[0]
            if x.shape[0] == 2:
                r.update(stereo(x, fs))
            if native != fs:
                r["native_rate"] = native
            if native < fs:
                for key, lo in (("above8k_db", 8000), ("above12k_db", 12000), ("above12k_whole_db", 12000), ("flat_4_16k", 8000)):
                    r[key] = None if native / 2 <= lo else r[key]
            if asr is not None:
                y = signal.resample_poly(m, 16000, fs).astype(np.float32)
                segs, _ = asr.transcribe(y, language="en", beam_size=5, temperature=0.0, word_timestamps=True)
                segs = list(segs); ws = [w for s in segs for w in (s.words or [])]
                words = [t for t in (re.sub(r"[^a-z']", "", w.word.lower().replace("\u2019", "'")) for w in ws) if t]
                r.update(words_read(words))
                r.update({"text": " ".join(s.text.strip() for s in segs), "ref_words": len(LINES), "words": len(words),
                          "word_prob": round(float(np.mean([w.probability for w in ws])), 3) if ws else None,
                          "min_word_prob": round(float(np.min([w.probability for w in ws])), 3) if ws else None,
                          "seg_logprob": round(float(np.mean([s.avg_logprob for s in segs])), 3) if segs else None,
                          "no_speech": round(float(np.max([s.no_speech_prob for s in segs])), 3) if segs else None})
            rows[label] = r
            wav16(out / "raw" / f"{label}.wav", p, native if xn is not None else fs)
            fh.write(json.dumps(r) + "\n"); fh.flush(); print("ROW " + json.dumps(r), flush=True)
    fs = fs0
    for n, a, b in pairs:
        if a not in X or b not in X or rows[a]["lufs"] is None or rows[b]["lufs"] is None:
            print(f"PAIR {n}: skipped, a clip is missing or silent", flush=True); continue
        t = min(rows[a]["lufs"], rows[b]["lufs"])
        t = min(t, *(rows[k]["lufs"] - rows[k]["peak_dbfs"] - 1.0 for k in (a, b)))
        g = {k: 10 ** ((t - rows[k]["lufs"]) / 20) for k in (a, b)}
        xa, xb = X[a] * g[a], X[b] * g[b]; gap = np.zeros((xa.shape[0], int(0.7 * fs)))
        wav16(out / "pairs" / f"{n}-a-{a}.wav", xa, fs); wav16(out / "pairs" / f"{n}-b-{b}.wav", xb, fs)
        wav16(out / "pairs" / f"{n}-a-then-b.wav", np.concatenate([xa, gap, xb if xb.shape[0] == xa.shape[0] else np.repeat(xb.mean(axis=0)[None], xa.shape[0], 0)], axis=1), fs)
        print("PAIR " + json.dumps({"pair": n, "a": a, "b": b, "lufs": round(t, 2), "gain_db": {k: round(20 * np.log10(v), 2) for k, v in g.items()}}), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
