"""snd1783.py <data root>: the sound table of task 1783 from the saved tracks ($D/snd/t1783-<job>/wav/<clip>.npy,
float32 [2, 324000] at 32 kHz), the likeness rows (measures.jsonl, task 1735's measure) and the loudness rows
(lufs.jsonl, BS.1770). Adds per clip: peak, clipped share, noise floor (the mean level of the quietest tenth of the
50 ms frames, as t1760/read1760.py), hiss (the level over 6 kHz in those quiet frames), the share of the energy over
8 kHz, and where the last recognised word ends. Writes $D/rows/SOUND.md, $D/rows/sound.json and one spectrogram
picture per seed and job ($D/snd/spec-<job>-s<seed>.png). CPU only."""
import sys, os, json, glob, re
import numpy as np

D = sys.argv[1]
SR = 32000
ARMS = [  # (job, clip stem, arm, file, forwards that made the sound)
    ("sv1", "em-ex4fl-10-f2r2-2p", "B", "served, 2 + 2 plain", 2),
    ("sv1", "em-ex4fl-10-f2r2-2p-va", "A", "served, 2 + 2 voice", 2),
    ("sv1", "em-ex4fl-10-f4-eu-va", "C", "served, one pass 4 voice", 4),
    ("sv1", "em-ex4fl-10-f2r2-2p-vb", "A-w", "served, 2 + 2 woman's voice", 2),
    ("sv2", "ec-ex4fl-10-f6-eu-va", "D0", "card, one pass 6 voice", 6),
    ("sv2", "ec-ex4fl-10-f2r2-2p-va", "D1", "card, 2 + 2 voice", 2),
    ("sv2", "ec-ex4fl-10-f3r2-2p-va", "D2", "card, 3 + 2 voice", 3),
    ("sv2", "ec-ex4fl-10-f4r2-2p-va", "D3", "card, 4 + 2 voice", 4),
]


def db(v):
    return float(20 * np.log10(max(float(v), 1e-9)))


def local(path):
    x = np.load(path, allow_pickle=False).astype(np.float64)
    if x.ndim == 2 and x.shape[0] > x.shape[1]:
        x = x.T
    if x.ndim == 1:
        x = x[None]
    peak, mono = np.abs(x).max(0), x.mean(0)
    n = len(mono) // 1600
    fr = mono[: n * 1600].reshape(n, 1600)
    lev = 20 * np.log10(np.sqrt((fr**2).mean(1)) + 1e-9)
    quiet = np.argsort(lev)[: max(1, n // 10)]
    spec = np.abs(np.fft.rfft(fr * np.hanning(1600), axis=1)) ** 2  # 20 Hz bins
    hi6 = spec[:, 300:].sum(1) / (1600 * np.hanning(1600).__pow__(2).sum() / 2)  # mean square over 6 kHz, per frame
    tot, hi8 = spec.sum(), spec[:, 400:].sum()
    return {
        "peak": round(float(peak.max()), 4),
        "clipped": round(float((peak >= 0.999).mean()), 5),
        "floor_db": round(float(lev[quiet].mean()), 2),
        "hiss_db": round(db(np.sqrt(hi6[quiet].mean())), 2),
        "over8k_db": round(10 * float(np.log10(max(hi8, 1e-30) / max(tot, 1e-30))), 2),
        "mono": mono,
    }


def rows_of(f):
    out = {}
    if os.path.exists(f):
        for l in open(f):
            l = l.strip()
            if l.startswith("{"):
                r = json.loads(l)
                if "name" in r:
                    out[(r.get("label"), r["name"])] = r
    return out


spk = {}
for j in ("sv1", "sv2"):
    for (_, n), r in rows_of("%s/snd/t1783-%s/measures.jsonl" % (D, j)).items():
        spk[("t1783-" + j, n)] = r
luf = rows_of(D + "/snd/lufs.jsonl")
table, monos = [], {}
for job, stem, arm, what, fw in ARMS:
    for seed in (42, 43, 44):
        n = "%s-s%d" % (stem, seed)
        p = "%s/snd/t1783-%s/wav/%s.npy" % (D, job, n)
        if not os.path.exists(p):
            continue
        r = local(p)
        monos[(job, seed, arm)] = r.pop("mono")
        s, l = spk.get(("t1783-" + job, n), {}), luf.get(("t1783-" + job, n), {})
        wt = s.get("word_times") or []
        r.update(
            arm=arm,
            what=what,
            seed=seed,
            clip=n,
            sound_forwards=fw,
            sA=s.get("sA"),
            sB=s.get("sB"),
            sA_whole=s.get("sA_whole"),
            wer_line=s.get("wer_line"),
            words=s.get("words"),
            text=s.get("text"),
            span=s.get("span"),
            last_word_end_s=(round(float(wt[-1][2]), 2) if wt else None),
            lufs=l.get("lufs"),
            peak_db=l.get("peak_db"),
            rms_db=l.get("rms_db"),
            wav="%s/out/%s/%s.wav" % (D, job, n),
        )
        table.append(r)
os.makedirs(D + "/rows", exist_ok=True)
json.dump(table, open(D + "/rows/sound.json", "w"), indent=1)
f = lambda v, k="%.2f": ("-" if v is None else k % v)
out = [
    "# task 1783: sound rows (ex4 first + last, 10 s, 1344x768; man's voice as reference except B and A-w)",
    "",
    "likeness = cosine to the man's reference over the recognised-words span (task 1735's measure); line 0.68.",
    "",
    "| arm | what | sound forwards | seed | likeness (man) | whole track | to the woman | WER of the line | words | last word ends (s) | LUFS | peak dBFS | clipped | floor dB | hiss dB | over 8 kHz dB |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
]
for r in table:
    out.append(
        "| %s | %s | %d | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
        % (
            r["arm"],
            r["what"],
            r["sound_forwards"],
            r["seed"],
            f(r["sA"], "%.3f"),
            f(r["sA_whole"], "%.3f"),
            f(r["sB"], "%.3f"),
            f(r["wer_line"]),
            f(r["words"], "%d"),
            f(r["last_word_end_s"]),
            f(r["lufs"], "%.1f"),
            f(r["peak_db"], "%.1f"),
            f(r["clipped"], "%.5f"),
            f(r["floor_db"], "%.1f"),
            f(r["hiss_db"], "%.1f"),
            f(r["over8k_db"], "%.1f"),
        )
    )
out += [
    "",
    "| arm | likeness per seed (42, 43, 44) | mean | min | holds 0.68 on | LUFS mean | floor mean | hiss mean | clipped max | WER mean |",
    "|---|---|---|---|---|---|---|---|---|---|",
]
for _, _, arm, what, _ in ARMS:
    rs = [r for r in table if r["arm"] == arm]
    v = [r["sA"] for r in rs if r["sA"] is not None]
    if not rs:
        continue
    m = lambda k: (lambda a: (sum(a) / len(a)) if a else None)([r[k] for r in rs if r[k] is not None])
    out.append(
        "| %s | %s | %s | %s | %d of %d | %s | %s | %s | %s | %s |"
        % (
            arm,
            ", ".join(f(r["sA"], "%.3f") for r in sorted(rs, key=lambda r: r["seed"])),
            f(sum(v) / len(v) if v else None, "%.3f"),
            f(min(v) if v else None, "%.3f"),
            sum(1 for x in v if x >= 0.68),
            len(rs),
            f(m("lufs"), "%.1f"),
            f(m("floor_db"), "%.1f"),
            f(m("hiss_db"), "%.1f"),
            f(max(r["clipped"] for r in rs), "%.5f"),
            f(m("wer_line")),
        )
    )
out += ["", "## recognised text", ""] + [
    "- %s s%d: %s" % (r["arm"], r["seed"], (r["text"] or "-")[:260]) for r in table
]
open(D + "/rows/SOUND.md", "w").write("\n".join(out) + "\n")
print("\n".join(out[6:]))
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import signal

    for job in ("sv1", "sv2"):
        for seed in (42, 43, 44):
            arms = [a for (j, s, a) in monos if j == job and s == seed]
            if not arms:
                continue
            fig, ax = plt.subplots(len(arms), 1, figsize=(14, 2.6 * len(arms)), squeeze=False)
            for i, a in enumerate(arms):
                fq, t, S = signal.spectrogram(monos[(job, seed, a)], SR, nperseg=1024, noverlap=768)
                ax[i][0].pcolormesh(
                    t, fq / 1000, 10 * np.log10(S + 1e-12), vmin=-110, vmax=-30, shading="auto", cmap="magma"
                )
                ax[i][0].set_ylabel("%s  kHz" % a)
            fig.tight_layout()
            fig.savefig("%s/snd/spec-%s-s%d.png" % (D, job, seed), dpi=70)
            plt.close(fig)
    print("spectrograms written")
except Exception as e:  # the table stands without the pictures
    print("no spectrogram pictures:", repr(e)[:200])
