"""Task 2073: word times of each wav (faster-whisper, word_timestamps), one JSON line a clip.

Usage: words2073.py <root with dl-whisper> <out.jsonl> <label>=<wav> ...
The times only place the word windows of the spectrogram panels; the text is a recognizer's and is no listen.
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


def main():
    from faster_whisper import WhisperModel

    root, out = Path(sys.argv[1]), sys.argv[2]
    asr = WhisperModel(str(root / "dl-whisper"), device="cpu", compute_type="float32", cpu_threads=8)
    with open(out, "w") as f:
        for item in sys.argv[3:]:
            label, path = item.split("=", 1)
            x, sr = sf.read(path, dtype="float32", always_2d=True)
            x = x.mean(axis=1)
            if sr != 16000:
                n = int(round(len(x) * 16000 / sr))
                x = np.interp(np.arange(n) * sr / 16000.0, np.arange(len(x)), x).astype("float32")
            segs, _ = asr.transcribe(
                x, language="en", beam_size=5, temperature=0.0, condition_on_previous_text=False, word_timestamps=True
            )
            words = [
                [w.word.strip(), round(w.start, 2), round(w.end, 2), round(w.probability, 2)]
                for s in segs
                for w in s.words
            ]
            f.write(json.dumps({"label": label, "words": words}) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
