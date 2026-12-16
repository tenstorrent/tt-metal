"""Task 2003: words understood and voice likeness of wavs. Run on the CPU host with the t1735 venv's python -I:
  read2003.py <t1735 dir> <voice.wav> <out.jsonl> <label>=<wav> ...
Words: faster-whisper, word error against the line (word edit distance / 11). Likeness: ECAPA cosine of the span of the words (16 kHz,
channels averaged) against the voice reference, the measure of tt-project/t1735/measure1735.py (imported)."""
import json, sys
from pathlib import Path
import numpy as np

B = Path(sys.argv[1])
sys.path.insert(0, str(B / "scripts"))
import measure1735 as m  # noqa: E402

LINE = "The quick delivery arrives on Tuesday morning before the market opens."


def main():
    from faster_whisper import WhisperModel

    spk = m.Speaker(B / "dl-ecapa", B / "work")
    asr = WhisperModel(str(B / "dl-whisper"), device="cpu", compute_type="float32", cpu_threads=8)
    ref = spk.emb(m._wav(sys.argv[2]))
    out = open(sys.argv[4 - 1], "a")
    for spec in sys.argv[4:]:
        label, path = spec.split("=", 1)
        x = m._wav(path) if path.endswith(".wav") else m._npy(path)
        segs, _ = asr.transcribe(
            x, language="en", beam_size=5, temperature=0.0, condition_on_previous_text=False, word_timestamps=True
        )
        words = [w for s in segs for w in (s.words or [])]
        text = " ".join(w.word.strip() for w in words)
        wer = m.wer(LINE, text)
        row = {"label": label, "text": text, "wer_line": wer, "words_understood": round(1 - min(wer, 1.0), 3)}
        if words:
            t0, t1 = max(0.0, words[0].start - 0.2), min(x.size / m.RATE, words[-1].end + 0.2)
            row["likeness_span"] = m.cos(ref, spk.emb(x[int(t0 * m.RATE) : int(t1 * m.RATE)]))
        row["likeness_whole"] = m.cos(ref, spk.emb(x))
        out.write(json.dumps(row) + "\n")
        out.flush()
        print("T2003 words", json.dumps(row), flush=True)


main()
