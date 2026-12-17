"""Task 2047: task 2003's word reader (read2003b.py) with two more columns per clip, from task 2037's gap2037.py.
Old columns as read2003b.py: words with times (faster-whisper), share of the line understood, likeness (ECAPA cosine).
New columns:
  unread_loud_s  seconds at speech level (0.1 s frames of the mono sound over -35 dBFS RMS) that no heard word covers.
                 A word heard from t0 to t1 covers t0 - 0.25 s to min(t1, t0 + 1.0) + 0.25 s: the 1 s cap keeps a
                 stretched word from hiding sound (the reader stretches a word at its end, to the next word's start).
  span_words     each run of such frames of 1 s or more (one other frame inside is bridged) is read alone; its words
                 count only where the reader rates the segment as speech (no_speech < 0.5).
Also kept: loud_s, unread_loud_s_nocap (gap2037.py's number, no cap), longest_span_s, the spans with their text.
  T2003_LINE="<line>" venv/bin/python -I read2047.py <t1735 dir> <voice.wav> <out.jsonl> <label>=<wav|npy> ...
on yyz2-c31u02, CPU only (8 threads). A label already in <out.jsonl> is skipped; a clip that cannot be read gets a
row with "missing"."""
import json
import os
import sys
from pathlib import Path

import numpy as np

B = Path(sys.argv[1])
sys.path.insert(0, str(B / "scripts"))
import measure1735 as m  # noqa: E402

LINE = os.environ["T2003_LINE"]
FR, THR, PAD, MINSPAN, CAP = m.RATE // 10, -35.0, 0.25, 1.0, 1.0


def cover(n, words, cap):
    cov = np.zeros(n, bool)
    for _, t0, t1 in words:
        if cap is not None:
            t1 = min(t1, t0 + cap)
        cov[max(0, int((t0 - PAD) * 10)) : int((t1 + PAD) * 10) + 1] = True
    return cov


def gap(asr, x, words):
    n = x.size // FR
    db = 20 * np.log10(np.sqrt((x[: n * FR].reshape(n, FR) ** 2).mean(1)) + 1e-9)
    loud = db > THR
    un = loud & ~cover(n, words, CAP)
    spans, k = [], 0
    while k < n:
        if un[k]:
            j = k
            while j < n and (un[j] or (j + 1 < n and un[j + 1])):  # bridge one frame, as gap2037.py
                j += 1
            if (j - k) / 10 >= MINSPAN:
                segs, _ = asr.transcribe(x[k * FR : j * FR], language="en", beam_size=5, temperature=0.0,
                                         condition_on_previous_text=False, word_timestamps=True)
                segs = [s for s in segs if s.no_speech_prob < 0.5]
                spans.append({"t0": k / 10, "t1": j / 10, "rms_db": round(float(db[k:j].mean()), 1),
                              "words": sum(len(s.words or []) for s in segs),
                              "text": " ".join(s.text.strip() for s in segs)})
            k = j
        k += 1
    return {"loud_s": round(float(loud.sum()) / 10, 1), "unread_loud_s": round(float(un.sum()) / 10, 1),
            "unread_loud_s_nocap": round(float((loud & ~cover(n, words, None)).sum()) / 10, 1),
            "span_words": sum(s["words"] for s in spans),
            "longest_span_s": round(max([s["t1"] - s["t0"] for s in spans], default=0.0), 1),
            "capped_words": [w for w in words if w[2] - w[1] > CAP], "spans": spans}


def read(asr, spk, ref, label, path):
    x = m._wav(path) if path.endswith(".wav") else m._npy(path)
    segs, _ = asr.transcribe(x, language="en", beam_size=5, temperature=0.0, condition_on_previous_text=False,
                             word_timestamps=True)
    words = [w for s in segs for w in (s.words or [])]
    text = " ".join(w.word.strip() for w in words)
    wer = m.wer(LINE, text)
    row = {"label": label, "text": text, "wer_line": wer, "words_understood": round(1 - min(wer, 1.0), 3),
           "n_words": len(words), "words": [[w.word.strip(), round(w.start, 2), round(w.end, 2)] for w in words],
           "dur": round(x.size / m.RATE, 2)}
    if words:
        t0, t1 = max(0.0, words[0].start - 0.2), min(x.size / m.RATE, words[-1].end + 0.2)
        row["likeness_span"] = m.cos(ref, spk.emb(x[int(t0 * m.RATE) : int(t1 * m.RATE)]))
    row["likeness_whole"] = m.cos(ref, spk.emb(x))
    row.update(gap(asr, x, row["words"]))
    return row


def main():
    from faster_whisper import WhisperModel

    done = set()
    if os.path.exists(sys.argv[3]):
        done = {json.loads(l)["label"] for l in open(sys.argv[3]) if l.strip()}
    spk = m.Speaker(B / "dl-ecapa", B / "work")
    asr = WhisperModel(str(B / "dl-whisper"), device="cpu", compute_type="float32", cpu_threads=8)
    ref = spk.emb(m._wav(sys.argv[2]))
    out = open(sys.argv[3], "a")
    for spec in sys.argv[4:]:
        label, path = spec.split("=", 1)
        if label in done:
            continue
        try:
            row = read(asr, spk, ref, label, path)
        except Exception as e:  # a clip that cannot be read is missing, not a pass
            row = {"label": label, "missing": f"{type(e).__name__}: {e}"[:300]}
        out.write(json.dumps(row) + "\n")
        out.flush()
        print("T2047 row", json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
