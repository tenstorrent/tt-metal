"""Task 2037: sound at speech level that the whole-clip reader gives no word for.
Per clip: seconds at speech level (0.1 s frames of the mono sound over -35 dBFS RMS), how many of them lie outside every
heard word (+-0.25 s), and, for each such span of 1 s or more, what the reader hears when it gets that span alone
(a guess at words in sound it had skipped; counted only when it rates the span as speech, no_speech < 0.5).
  venv/bin/python -I gap2037.py <t1735 dir> <t2037 dir>     on yyz2-c31u02, CPU only. Prints GAP json lines."""
import json, sys
from pathlib import Path

import numpy as np

B, Q = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(B / "scripts"))
import measure1735 as m  # noqa: E402
from faster_whisper import WhisperModel

asr = WhisperModel(str(B / "dl-whisper"), device="cpu", compute_type="float32", cpu_threads=8)
FR, THR, PAD, MINSPAN = m.RATE // 10, -35.0, 0.25, 1.0

for f in ("text", "voice"):
    for line in open(Q / f"read-{f}.jsonl"):
        i = line.find("{")
        if i < 0:
            continue
        d = json.loads(line[i:])
        x = m._npy(str(Q / f"in/{d['label']}.npy"))
        n = x.size // FR
        db = 20 * np.log10(np.sqrt((x[: n * FR].reshape(n, FR) ** 2).mean(1)) + 1e-9)
        loud = db > THR
        cov = np.zeros(n, bool)
        for _, t0, t1 in d["words"]:
            cov[max(0, int((t0 - PAD) * 10)) : int((t1 + PAD) * 10) + 1] = True
        un = loud & ~cov
        spans, k = [], 0
        while k < n:
            if un[k]:
                j = k
                while j < n and (un[j] or (j + 1 < n and un[j + 1])):  # bridge one quiet frame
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
        print("GAP", json.dumps({"label": d["label"], "loud_s": round(float(loud.sum()) / 10, 1),
                                 "unread_loud_s": round(float(un.sum()) / 10, 1), "heard_words": len(d["words"]),
                                 "span_words": sum(s["words"] for s in spans), "spans": spans}), flush=True)
