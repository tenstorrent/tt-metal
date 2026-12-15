# span1841.py (task 1841): voice likeness of decoded tracks on fixed windows, with the measure of task 1735
# (ECAPA, same references), so the authors' track and ours are read on the same seconds. measure1735.py takes the
# window from the first to the last word it hears; on the authors' forward-4 track the word times put "the" at 0.0 s,
# so its window was the whole clip while ours was 5.08-9.96 s. Also the words heard in the first 5 s alone.
# Use (on the measure host): python -I span1841.py <scripts dir> <set> <ecapa> <whisper> <work> <out.jsonl> <wav16>...
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import measure1735 as m
setdir, ecapa, whisper, work, dst = sys.argv[2:7]
from faster_whisper import WhisperModel
spk = m.Speaker(ecapa, work)
R = m.refs(setdir, spk)
asr = WhisperModel(str(whisper), device="cpu", compute_type="float32", cpu_threads=8)
WIN = {"line": (5.08, 9.96), "first": (0.0, 5.0), "whole": (0.0, 99.0)}
for p in sys.argv[7:]:
    x = m._wav(p)
    row = {"name": Path(p).stem}
    for k, (a, b) in WIN.items():
        e = spk.emb(x[int(a * m.RATE):int(b * m.RATE)])
        row["sA_" + k] = round(m.cos(R["A"]["ref"]["emb"], e), 4); row["sB_" + k] = round(m.cos(R["B"]["ref"]["emb"], e), 4)
        try:  # level of the window (dB of full scale, RMS): the first 5 s against the line's
            import numpy as np
            v = np.asarray(x[int(a * m.RATE):int(b * m.RATE)], dtype=np.float64)
            row["db_" + k] = round(float(20 * np.log10(np.sqrt(np.mean(v * v)) + 1e-9)), 1)
        except Exception:
            row["db_" + k] = None
    for k in ("first", "line"):
        a, b = WIN[k]
        segs, _ = asr.transcribe(x[int(a * m.RATE):int(b * m.RATE)], language="en", beam_size=5, temperature=0.0,
                                 condition_on_previous_text=False, word_timestamps=True, vad_filter=False)
        segs = list(segs)
        row["text_" + k] = " ".join(w.word.strip() for s in segs for w in (s.words or []))
        row["no_speech_" + k] = [round(s.no_speech_prob, 2) for s in segs]
    print("SPANROW", json.dumps(row), flush=True)
    with open(dst, "a") as f:
        f.write(json.dumps(row) + "\n")
