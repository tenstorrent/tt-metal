"""Task 2076: compare the sound of two saved clips (dense = control, coarse = C2S coarse-only), from the raw files only.
Reads the .audio.npy and .wav of both arms (read only), voice.wav and the recognizer result asr2076.json.
Writes analysis2076.json + prints the tables (saved dir), spectrogram PNGs and wav excerpts (private dir), SHA256SUMS.
  fasth3-cpu python_env/bin/python tt-project/t2076/analyze2076.py
"""
import difflib
import hashlib
import json
import re
from pathlib import Path

import librosa
import matplotlib
import numpy as np
import soundfile as sf

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SRC = Path("/home/smarton/fasth3/data/t2069/out/coarse1")
VOICE = "/home/smarton/fasth3/data/flash-fl-voice-packet/fixture/voice.wav"
SAVED = Path("/home/smarton/fasth3/data/t2076/saved")
PRIV = Path("/home/smarton/fasth3/private/t2076-c2s-speech")
ARMS = {"dense": "control-s42", "coarse": "coarse-s42"}
SR, FR, NF = 32000, 400, 810
LINE1 = "Welcome to Greenfield We have the best new garden tools".split()
LINE2 = "Hold on Does this dirt make carrots grow instantly Asking for a friend".split()
TARGET = LINE1 + LINE2
PAD = 0.15
out = {}


def norm(w):
    return re.sub(r"[^a-z']", "", w.lower())


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-9))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0


# ---------- load
raw = {a: np.load(SRC / f"{n}.audio.npy", allow_pickle=False) for a, n in ARMS.items()}
pcm = {a: sf.read(SRC / f"{n}.wav", dtype="int16", always_2d=True)[0] for a, n in ARMS.items()}
for a in ARMS:
    assert raw[a].shape == (2, 324000) and raw[a].dtype == np.float32, (raw[a].shape, raw[a].dtype)
    q = np.abs(pcm[a].T / 32768.0 - raw[a]).max()
    out.setdefault("wav_vs_npy_max_abs", {})[a] = float(q)
mid = {a: raw[a].mean(0).astype(np.float64) for a in ARMS}
side = {a: ((raw[a][0] - raw[a][1]) / 2).astype(np.float64) for a in ARMS}
d, c = mid["dense"], mid["coarse"]

# ---------- 1. waveform differences per 400-sample latent frame
MEL = librosa.filters.mel(sr=SR, n_fft=1024, n_mels=64, fmin=0, fmax=SR / 2)
WIN = np.hanning(1025)[:1024]


def melframes(x, hop=FR):
    """power mel per frame, frame f centred on sample f*hop + hop/2"""
    p = (1024 - hop) // 2
    xp = np.pad(x, (p, 1024 - hop - p))
    n = (xp.size - 1024) // hop + 1
    idx = np.arange(1024)[None, :] + hop * np.arange(n)[:, None]
    S = np.abs(np.fft.rfft(xp[idx] * WIN, axis=1)) ** 2
    return S @ MEL.T


def meldb(x, hop=FR):
    return 10 * np.log10(np.maximum(melframes(x, hop), 1e-12))


Md, Mc = meldb(d), meldb(c)
top = max(Md.max(), Mc.max())
Md, Mc = np.maximum(Md, top - 80), np.maximum(Mc, top - 80)
assert Md.shape[0] == NF, Md.shape
mel_dist = np.abs(Md - Mc).mean(1)
fd, fc = d.reshape(NF, FR), c.reshape(NF, FR)
rd = np.sqrt((fd ** 2).mean(1))
rc = np.sqrt((fc ** 2).mean(1))
rdiff = np.sqrt(((fc - fd) ** 2).mean(1))
rel = rdiff / np.maximum(rd, 1e-9)
shift1 = float(np.abs(Md[1:] - Md[:-1]).mean())
speech = db(rd) > -40
corr = {k: float(np.corrcoef(x, y)[0, 1]) for k, (x, y) in {"mid": (d, c), "left": (raw["dense"][0], raw["coarse"][0]),
                                                           "right": (raw["dense"][1], raw["coarse"][1])}.items()}
env_corr = float(np.corrcoef(db(rd), db(rc))[0, 1])
mel_corr = float(np.corrcoef(Md.ravel(), Mc.ravel())[0, 1])
# best lag of the two loudness curves (1 frame = 12.5 ms)
lags = range(-40, 41)
ed, ec = db(rd) - db(rd).mean(), db(rc) - db(rc).mean()
lagc = [float(np.corrcoef(ed[max(0, -k):NF - max(0, k)], ec[max(0, k):NF - max(0, -k)])[0, 1]) for k in lags]
best = int(np.argmax(lagc))


def first(mask, run=3):
    r = np.convolve(mask.astype(int), np.ones(run, int), "valid")
    i = np.where(r == run)[0]
    return int(i[0]) if i.size else None


w1 = {"corr": corr, "loudness_curve_corr": env_corr, "mel_db_corr": mel_corr,
      "loudness_curve_best_lag_frames": lags[best], "loudness_curve_best_lag_corr": lagc[best],
      "max_abs_diff_frame0": float(np.abs(fc[0] - fd[0]).max()),
      "first_frame_any_diff": int(np.where(np.abs(fc - fd).max(1) > 1e-6)[0][0]) if np.any(c != d) else None,
      "first_frame_rel_ge_0.1_x3": first(rel >= 0.1), "first_frame_rel_ge_0.5_x3": first(rel >= 0.5),
      "first_frame_rel_ge_1.0_x3": first(rel >= 1.0), "first_frame_mel_ge_3dB_x3": first(mel_dist >= 3),
      "first_frame_mel_ge_6dB_x3": first(mel_dist >= 6),
      "first_speech_frame_dense": first(speech), "first_speech_frame_coarse": first(db(rc) > -40),
      "rel_rms_whole_db": float(db(rms(c - d) / rms(d))), "mel_dist_mean_all": float(mel_dist.mean()),
      "mel_dist_mean_speech_frames": float(mel_dist[speech].mean()), "mel_dist_dense_vs_dense_shifted_1_frame": shift1,
      "share_frames_rel_ge_1": float((rel >= 1).mean()), "first_20_frames_rel": [round(float(v), 3) for v in rel[:20]],
      "first_20_frames_mel": [round(float(v), 2) for v in mel_dist[:20]]}
out["waveform"] = w1
print("== 1. WAVEFORM (mid channel, 810 frames of 400 samples = 12.5 ms)")
for k, v in w1.items():
    print(f"  {k}: {v}")
print("  per 0.5 s: t0 | dense dBFS | coarse dBFS | rel RMS(coarse-dense)/dense dB | corr | mel dist dB")
half = []
for i in range(0, NF, 40):
    s = slice(i, min(i + 40, NF))
    xd, xc = fd[s].ravel(), fc[s].ravel()
    row = {"t0": i * FR / SR, "frames": [s.start, s.stop], "dense_db": float(db(rms(xd))), "coarse_db": float(db(rms(xc))),
           "rel_db": float(db(rms(xc - xd) / max(rms(xd), 1e-9))), "corr": float(np.corrcoef(xd, xc)[0, 1]),
           "mel": float(mel_dist[s].mean())}
    half.append(row)
    print(f"  {row['t0']:5.1f} | {row['dense_db']:6.1f} | {row['coarse_db']:6.1f} | {row['rel_db']:6.1f} | {row['corr']:6.3f} | {row['mel']:5.2f}")
out["per_half_second"] = half
# runs of frames where the two waveforms agree (difference at least 6 dB under dense, dense above -45 dBFS), 8 frames or more
ok = (rel < 0.5) & (db(rd) > -45)
agree, i = [], 0
while i < NF:
    if ok[i]:
        j = i
        while j + 1 < NF and (ok[j + 1] or (j + 2 < NF and ok[j + 2])):
            j += 1
        if j - i + 1 >= 8:
            agree.append({"frames": [i, j], "s": [round(i * FR / SR, 3), round((j + 1) * FR / SR, 3)],
                          "rel_db": round(float(db(rms(fc[i:j + 1] - fd[i:j + 1]) / rms(fd[i:j + 1]))), 1),
                          "corr": round(float(np.corrcoef(fd[i:j + 1].ravel(), fc[i:j + 1].ravel())[0, 1]), 3)})
        i = j
    i += 1
out["agree_spans"] = agree
print("  spans where the waveforms agree (diff >= 6 dB under dense, >= 8 frames):")
for r in agree:
    print(f"    frames {r['frames'][0]}-{r['frames'][1]}  {r['s'][0]:.2f}-{r['s'][1]:.2f} s  rel {r['rel_db']} dB  corr {r['corr']}")
print(f"  share of speech frames (dense > -40 dBFS) with rel < 0.5: {float((rel[speech] < 0.5).mean()):.3f}; "
      f"before 5.5 s: {float((rel[:440][speech[:440]] < 0.5).mean()):.3f}; from 5.5 s: {float((rel[440:][speech[440:]] < 0.5).mean()):.3f}")
out["wav_check"] = "see wav_vs_npy_max_abs"
np.save(SAVED / "perframe2076.npy", np.stack([rd, rc, rel, mel_dist]).astype(np.float32))

# ---------- 2. words
asr_path = SAVED / "asr2076.json"
asr = json.load(open(asr_path)) if asr_path.exists() else None
tn = [norm(w) for w in TARGET]


def align(words):
    """target index -> recognised word [text, t0, t1, p] (or None)"""
    hn = [norm(w[0]) for w in words]
    m = [None] * len(tn)
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=tn, b=hn, autojunk=False).get_opcodes():
        if op == "equal" or (op == "replace" and i2 - i1 == j2 - j1):
            for k in range(i2 - i1):
                m[i1 + k] = words[j1 + k]
        elif op == "replace":  # uneven: match by the closest spelling, in order
            j = j1
            for i in range(i1, i2):
                best_j, best_r = None, 0.5
                for q in range(j, j2):
                    r = difflib.SequenceMatcher(a=tn[i], b=hn[q]).ratio()
                    if r > best_r:
                        best_j, best_r = q, r
                if best_j is not None:
                    m[i], j = words[best_j], best_j + 1
    return m


win = {a: [None] * len(TARGET) for a in ARMS}
if asr:
    al = {a: {k: align(asr[a][k]["words"]) for k in asr[a] if k != "ctc_forced" and "words" in asr[a][k]} for a in ARMS}
    forced = {a: asr[a].get("ctc_forced", {}).get("words") for a in ARMS}
    rows = []
    for i, w in enumerate(TARGET):
        r = {"word": w}
        for a in ARMS:
            h = al[a]["w1"][i]
            r[a] = {"w1": h, **{k: al[a][k][i] for k in al[a] if k != "w1"},
                    "ctc_forced": forced[a][i] if forced[a] else None}
            win[a][i] = [h[1], h[2]] if h else None
        rows.append(r)
    for i in range(len(TARGET)):  # a word missing in an arm takes the other arm's window (dense first), else forced
        for a, o in (("coarse", "dense"), ("dense", "coarse")):
            if win[a][i] is None:
                win[a][i] = win[o][i] or ([forced["dense"][i]["t0"], forced["dense"][i]["t1"]] if forced["dense"] else None)
    out["words"] = rows
    out["texts"] = {a: {k: asr[a][k]["text"] for k in asr[a] if "text" in asr[a][k]} for a in ARMS}
    print("\n== 2. WORDS")
    for a in ARMS:
        for k, t in out["texts"][a].items():
            print(f"  text {a:6s} {k:9s}: {t}")
        if asr[a].get("w1"):
            print(f"  segs {a:6s} w1: {asr[a]['w1']['segments']}")

    def cell(h):
        return f"{h[1]:5.2f}-{h[2]:5.2f} {h[3]:.2f} {h[0]}" if h else "    --     -- (missing)"

    def pc(h):
        return f"{h[3]:.2f}" if h else " -- "

    print("  word | dense w1: start-end prob heard | coarse w1: start-end prob heard | w2 mid/left/right/rabbit prob dense ; coarse |"
          " ctc greedy prob dense ; coarse | ctc forced: p_mean (weakest letter) dense ; coarse")
    for r in rows:
        dd, cc = r["dense"], r["coarse"]
        w2 = lambda x: "/".join(pc(x.get(k)) for k in ("w2_mid", "w2_left", "w2_right", "w2_rabbit"))  # noqa: E731
        fz = lambda x: (f"{x['ctc_forced']['p_mean']:.2f} ({x['ctc_forced']['weakest'][0]} {x['ctc_forced']['weakest'][1]:.2f})"  # noqa: E731
                        if x.get("ctc_forced") else "--")
        cg = lambda x: (f"{x['ctc'][3]:.2f} {x['ctc'][0]}" if x.get("ctc") else "--")  # noqa: E731
        print(f"  {r['word']:10s} | {cell(dd['w1']):32s} | {cell(cc['w1']):32s} | {w2(dd)} ; {w2(cc)} | {cg(dd)} ; {cg(cc)} | {fz(dd)} ; {fz(cc)}")
else:
    print("\n== 2. WORDS: no asr2076.json, skipped")
out["windows"] = win

# word-window means of the frame measures, and the word's own sound compared after stretching coarse onto dense
Fd, Fc = meldb(d, 64), meldb(c, 64)
Fd, Fc = np.maximum(Fd, top - 80), np.maximum(Fc, top - 80)


def seg(M, t0, t1, n):
    f = np.linspace(t0 * SR / 64, max(t0 * SR / 64 + 1, t1 * SR / 64 - 1), n)
    f = np.clip(f, 0, M.shape[0] - 1)
    lo = np.floor(f).astype(int)
    hi = np.minimum(lo + 1, M.shape[0] - 1)
    return M[lo] * (1 - (f - lo))[:, None] + M[hi] * (f - lo)[:, None]


def fmean(v, t0, t1):
    a, b = int(t0 * SR / FR), max(int(t0 * SR / FR) + 1, int(np.ceil(t1 * SR / FR)))
    return float(v[a:b].mean())


if asr and all(w is not None for a in ARMS for w in win[a]):
    print("\n  word-window means: word | rel dB (dense win) | mel dist dB (dense win) | mel dist dB (coarse win) |"
          " mel dist dB, coarse word stretched onto dense word | dur dense | dur coarse")
    ww = []
    for i, w in enumerate(TARGET):
        (a0, a1), (b0, b1) = win["dense"][i], win["coarse"][i]
        n = max(8, int((a1 - a0) * SR / 64))
        r = {"word": w, "rel_db_dense_win": float(db(fmean(rdiff ** 2, a0, a1) ** .5 / max(fmean(rd ** 2, a0, a1) ** .5, 1e-9))),
             "mel_dense_win": fmean(mel_dist, a0, a1), "mel_coarse_win": fmean(mel_dist, b0, b1),
             "mel_word_aligned": float(np.abs(seg(Fd, a0, a1, n) - seg(Fc, b0, b1, n)).mean()),
             "dur_dense": a1 - a0, "dur_coarse": b1 - b0}
        ww.append(r)
        print(f"  {w:10s} | {r['rel_db_dense_win']:6.1f} | {r['mel_dense_win']:5.2f} | {r['mel_coarse_win']:5.2f} | "
              f"{r['mel_word_aligned']:5.2f} | {r['dur_dense']:.2f} | {r['dur_coarse']:.2f}")
    out["word_window_measures"] = ww
    lines = {a: {"hedgehog": [win[a][0][0], win[a][len(LINE1) - 1][1]], "rabbit": [win[a][len(LINE1)][0], win[a][-1][1]]}
             for a in ARMS}
else:
    lines = {a: {"hedgehog": [0.0, 4.5], "rabbit": [4.5, 10.125]} for a in ARMS}
    print("  no word windows: lines set to 0-4.5 s and 4.5-10.125 s")
out["lines"] = lines

# ---------- 3. spectrograms and excerpts
PRIV.mkdir(parents=True, exist_ok=True)


def spec(x):
    S = np.abs(librosa.stft(x.astype(np.float32), n_fft=1024, hop_length=64, win_length=256, window="hann", center=True))
    return 20 * np.log10(np.maximum(S, 1e-7))


SP = {a: spec(mid[a]) for a in ARMS}
vmax = max(s.max() for s in SP.values())
vmin = vmax - 75
kmax = int(8000 / (SR / 1024)) + 1


def picture(name, t0, t1, title, letters=True):
    t0, t1 = max(0.0, t0), min(10.125, t1)
    fig, axs = plt.subplots(2, 1, figsize=(min(24, max(11, 2.4 * (t1 - t0) * 3.2)), 7.6), sharex=True)
    for ax, a in zip(axs, ARMS):
        f0, f1 = int(t0 * SR / 64), int(t1 * SR / 64) + 1
        im = ax.imshow(SP[a][:kmax, f0:f1], origin="lower", aspect="auto", cmap="magma", vmin=vmin, vmax=vmax,
                       extent=[f0 * 64 / SR, f1 * 64 / SR, 0, kmax * SR / 1024 / 1000])
        ax.set_ylim(0, 8)
        ax.set_xlim(t0, t1)
        ax.set_ylabel(f"{a}  kHz")
        if asr:
            for w in asr[a]["w1"]["words"]:
                if w[2] > t0 and w[1] < t1:
                    ax.axvline(w[1], color="w", lw=0.8, ls="--")
                    ax.axvline(w[2], color="c", lw=0.5, ls=":")
                    ax.text(max(w[1], t0) + 0.005, 7.55, f"{w[0]} {w[3]:.2f}", color="w", fontsize=9, va="top", clip_on=True)
            fz = asr[a].get("ctc_forced")
            if fz and letters:
                for w in fz["words"]:
                    for ch, s0, s1, p in w["letters"]:
                        if t0 <= (s0 + s1) / 2 <= t1:
                            ax.text((s0 + s1) / 2, 6.6, ch, color="yellow" if p >= 0.5 else "red", fontsize=8, ha="center")
        fig.colorbar(im, ax=ax, pad=0.01, label="dB")
    axs[0].set_title(f"{title}  {t0:.2f}-{t1:.2f} s  mid channel, 8 ms window, hop 2 ms; white: whisper word start + prob; "
                     "letters: wav2vec2 forced (red p<0.5)", fontsize=8)
    axs[1].set_xlabel("s")
    fig.tight_layout()
    fig.savefig(PRIV / name, dpi=110)
    plt.close(fig)


def excerpt(name, a, t0, t1):
    t0, t1 = max(0.0, t0), min(10.125, t1)
    sf.write(PRIV / name, pcm[a][int(t0 * SR):int(t1 * SR)], SR, subtype="PCM_16")


spans = {}
for word in ("instantly", "make", "carrots"):
    i = tn.index(word)
    if win["dense"][i] is None:
        continue
    t0 = min(win["dense"][i][0], win["coarse"][i][0]) - PAD
    t1 = max(win["dense"][i][1], win["coarse"][i][1]) + PAD
    spans[word] = [round(max(0, t0), 3), round(min(10.125, t1), 3)]
    picture(f"spec-word-{word}.png", t0, t1, f'"{word}"')
    for a in ARMS:
        excerpt(f"word-{word}-{a}.wav", a, t0, t1)
t0 = min(lines[a]["rabbit"][0] for a in ARMS) - PAD
t1 = max(lines[a]["rabbit"][1] for a in ARMS) + PAD
spans["rabbit-line"] = [round(max(0, t0), 3), round(min(10.125, t1), 3)]
picture("spec-rabbit-line.png", t0, t1, "rabbit line", letters=False)
for a in ARMS:
    excerpt(f"line-rabbit-{a}.wav", a, t0, t1)
out["spans"] = spans

# band levels every 20 ms over dirt..grow (6.20-7.10 s): where is voice (0-1 kHz), where is hiss (4-8 kHz)
print("\n== 3b. BAND LEVELS dB, 20 ms steps: t | dense 0-1k 1-4k 4-8k | coarse 0-1k 1-4k 4-8k")
fq = np.fft.rfftfreq(1024, 1 / SR)
bands = [(0, 1000), (1000, 4000), (4000, 8000)]
track = []
for t in np.arange(6.20, 7.10, 0.02):
    row = [round(float(t), 2)]
    for a in ARMS:
        x = mid[a][int(t * SR):int(t * SR) + 640]
        P = np.abs(np.fft.rfft(x * np.hanning(640), 1024)) ** 2
        row += [round(float(10 * np.log10(P[(fq >= lo) & (fq < hi)].sum() / 640 ** 2 + 1e-12)), 1) for lo, hi in bands]
    track.append(row)
    print("  %.2f | %6.1f %6.1f %6.1f | %6.1f %6.1f %6.1f" % tuple(row))
out["band_track_6.2_7.1"] = track

# ---------- 4. pitch and loudness
print("\n== 4. PITCH AND LOUDNESS")


def f0s(x, sr):
    f, v, _ = librosa.pyin(x.astype(np.float32), fmin=60, fmax=500, sr=sr, frame_length=2048, hop_length=320)
    return f, v


pitch = {}
for a in ARMS:
    f, v = f0s(mid[a], SR)
    t = np.arange(f.size) * 320 / SR
    pitch[a] = {}
    for ln, (t0, t1) in {**lines[a], "whole": [0, 10.125]}.items():
        m = v & (t >= t0) & (t <= t1)
        pitch[a][ln] = {"median_f0": float(np.nanmedian(f[m])) if m.any() else None, "voiced_frames": int(m.sum()),
                        "p10": float(np.nanpercentile(f[m], 10)) if m.any() else None,
                        "p90": float(np.nanpercentile(f[m], 90)) if m.any() else None, "span": [t0, t1]}
        print(f"  F0 {a:6s} {ln:8s} {t0:5.2f}-{t1:5.2f} s: median {pitch[a][ln]['median_f0']} Hz, p10-p90 "
              f"{pitch[a][ln]['p10']}-{pitch[a][ln]['p90']}, voiced frames {m.sum()}")
vx, vsr = sf.read(VOICE, dtype="float32", always_2d=True)
f, v = f0s(vx.mean(1), vsr)
pitch["voice.wav"] = {"median_f0": float(np.nanmedian(f[v])), "voiced_frames": int(v.sum()), "p10": float(np.nanpercentile(f[v], 10)),
                      "p90": float(np.nanpercentile(f[v], 90)), "rms_db": float(db(rms(vx))), "peak": float(np.abs(vx).max()),
                      "clipped": int((np.abs(vx) >= 0.999).sum()), "rate": vsr, "seconds": vx.shape[0] / vsr}
print(f"  voice.wav: {pitch['voice.wav']}")
out["pitch"] = pitch
loud = {}
for a in ARMS:
    loud[a] = {}
    for ln, (t0, t1) in {"whole": [0, 10.125], **lines[a]}.items():
        s = slice(int(t0 * SR), int(t1 * SR))
        x = raw[a][:, s]
        loud[a][ln] = {"span": [t0, t1], "rms_db": float(db(rms(x))), "rms_db_mid": float(db(rms(mid[a][s]))),
                       "peak": float(np.abs(x).max()), "clipped_samples": int((np.abs(x) >= 0.999).sum()),
                       "clipped_pcm_32767": int((np.abs(pcm[a][s].astype(np.int32)) >= 32767).sum()),
                       "side_over_mid_db": float(db(rms(side[a][s]) / max(rms(mid[a][s]), 1e-9)))}
        print(f"  loud {a:6s} {ln:8s}: {loud[a][ln]}")
out["loudness"] = loud

json.dump(out, open(SAVED / "analysis2076.json", "w"), indent=1)
sums = []
for p in sorted(PRIV.iterdir()):
    if p.is_file() and p.name != "SHA256SUMS":
        sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}")
(PRIV / "SHA256SUMS").write_text("\n".join(sums) + "\n")
print("\nfiles:", *[str(p) for p in sorted(PRIV.iterdir())], sep="\n  ")
