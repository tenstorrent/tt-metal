"""Task 1966: word errors, extra words and loudness of voice clips, from whose1959 rows (text, line span) and the sound tracks.
python -I read1966.py <ref.wav> <out.jsonl> <label>=<rows.jsonl>=<wav dir> ...   (CPU only; run on yyz2-c31u02 at nice 19)
Word error = word edit distance of whisper's words to the user's line / 11 line words. Extra words = whisper words outside the matched
line span (before / after); ref_words = how many of them are words of the reference sample's own transcript.
Loudness: ITU-R BS.1770-4 integrated LUFS (K-weighting, 400 ms blocks, -70 LUFS and relative -10 LU gates), sample peak dBFS."""
import difflib, json, re, sys
from pathlib import Path
import numpy as np
from scipy import signal

RATE = 32000
LINE = "the quick delivery arrives on tuesday morning before the market opens".split()


def kw(x, fs=RATE):
    f0, G, Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    K = 10 ** (G / 20); w = np.tan(np.pi * f0 / fs); vb = K ** 0.499666774155; a0 = 1 + w / Q + w * w
    sh = (np.array([(K + vb * w / Q + w * w) / a0, 2 * (w * w - K) / a0, (K - vb * w / Q + w * w) / a0]),
          np.array([1, 2 * (w * w - 1) / a0, (1 - w / Q + w * w) / a0]))
    f0, Q = 38.13547087602444, 0.5003270373238773; w = np.tan(np.pi * f0 / fs); a0 = 1 + w / Q + w * w
    hp = (np.array([1, -2, 1.0]), np.array([1, 2 * (w * w - 1) / a0, (1 - w / Q + w * w) / a0]))
    return signal.lfilter(hp[0], hp[1], signal.lfilter(sh[0], sh[1], x))


def lufs(x):
    y = kw(x); n, hop = int(0.4 * RATE), int(0.1 * RATE)
    z = np.array([np.mean(y[i:i + n] ** 2) for i in range(0, y.size - n + 1, hop)])
    if z.size == 0:
        return None
    L = -0.691 + 10 * np.log10(z + 1e-12)
    g = z[L > -70]
    if g.size == 0:
        return None
    rel = -0.691 + 10 * np.log10(g.mean()) - 10
    g = z[L > max(-70, rel)]
    return round(float(-0.691 + 10 * np.log10(g.mean() + 1e-12)), 2) if g.size else None


def wer(ws):
    a, b = ws, LINE
    d = np.zeros((len(a) + 1, len(b) + 1), int); d[:, 0] = range(len(a) + 1); d[0, :] = range(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    return round(float(d[-1, -1]) / len(b), 3)


def norm(w):
    return re.sub(r"[^a-z']", "", w.lower())


def main():
    from faster_whisper import WhisperModel
    import soundfile as sf
    B = Path("/mnt/raid/smarton/fasth3-t1735")
    asr = WhisperModel(str(B / "dl-whisper"), device="cpu", compute_type="float32", cpu_threads=4)
    ref, sr = sf.read(sys.argv[1])
    ref = ref.mean(axis=1) if ref.ndim == 2 else ref
    segs, _ = asr.transcribe(ref.astype(np.float32), language="en", beam_size=5, temperature=0.0, word_timestamps=False)
    refw = {norm(w) for s in segs for w in s.text.split()} - {""}
    print("REF words", sorted(refw), flush=True)
    out = open(sys.argv[2], "w")
    for spec in sys.argv[3:]:
        label, rows, wavd = spec.split("=")
        for l in Path(rows).read_text().splitlines():
            r = json.loads(l)
            if r.get("kind") not in ("voice", "plain") or not r["tag"].startswith(label + "-"):
                continue  # each row is read from its own label's folder (was: every row from every folder, so hybrid rows took the card's loudness)
            ws = r["text"].split()
            # extra = words outside the matched line span, by sequence match
            blocks = [b for b in difflib.SequenceMatcher(None, ws, LINE, autojunk=False).get_matching_blocks() if b.size]
            if sum(b.size for b in blocks) >= 7:
                i0, i1 = blocks[0].a, blocks[-1].a + blocks[-1].size - 1
                before, after = ws[:i0], ws[i1 + 1:]
            else:
                before, after = ws, []
            ex = before + after
            tail = r["tag"].split("-", 1)[1]  # e.g. short-f8-s43
            if not (Path(wavd) / f"{tail}.npy").exists():
                continue  # no track kept for this row's kind in this folder
            x = np.load(str(Path(wavd) / f"{tail}.npy"), allow_pickle=False).astype(np.float64)
            x = x.mean(axis=0) if x.ndim == 2 else x
            o = {"file": label, "tag": r["tag"], "prompt": r["prompt"], "seed": r["seed"], "fwd": r["fwd"], "words": r["words"],
                 "word_err": wer(ws), "extra": len(ex), "extra_before": len(before), "extra_after": len(after),
                 "extra_ref": sum(norm(w) in refw and norm(w) not in set(LINE) for w in ex), "extra_text": " ".join(ex),
                 "lufs": lufs(x), "peak_dbfs": round(float(20 * np.log10(np.abs(x).max() + 1e-9)), 2), "text": r["text"]}
            out.write(json.dumps(o) + "\n"); out.flush(); print("ROW", json.dumps({k: o[k] for k in o if k != "text"}), flush=True)


main()
