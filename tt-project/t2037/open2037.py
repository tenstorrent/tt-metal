"""Task 2037: the reader again with its drop rules off, to see sound the reader leaves out (a loud span with no words).
faster-whisper drops a segment it rates as no speech; here no_speech / log-prob / compression thresholds are off and each
segment is printed with its ratings. Also the slice named by T2037_SLICES ("label:t0:t1,...") is transcribed alone.
  venv/bin/python -I open2037.py <t1735 dir> <t2037 dir>     on yyz2-c31u02, CPU only. Prints OPEN json lines."""
import json, os, sys
from pathlib import Path

B, Q = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(B / "scripts"))
import measure1735 as m  # noqa: E402
from faster_whisper import WhisperModel

asr = WhisperModel(str(B / "dl-whisper"), device="cpu", compute_type="float32", cpu_threads=8)


def read(x):
    segs, _ = asr.transcribe(x, language="en", beam_size=5, temperature=0.0, condition_on_previous_text=False,
                             word_timestamps=True, no_speech_threshold=None, log_prob_threshold=None,
                             compression_ratio_threshold=None)
    return [{"t0": round(s.start, 2), "t1": round(s.end, 2), "text": s.text.strip(), "logprob": round(s.avg_logprob, 2),
             "no_speech": round(s.no_speech_prob, 2), "n": len(s.words or [])} for s in segs]


for f in ("voice", "text"):
    for s in (42, 43, 44):
        for k in ("plain", "cue"):
            lab = f"{f}-s{s}-{k}"
            segs = read(m._npy(str(Q / f"in/{lab}.npy")))
            print("OPEN", json.dumps({"label": lab, "words": sum(g["n"] for g in segs), "segs": segs}), flush=True)
for spec in filter(None, os.environ.get("T2037_SLICES", "").split(",")):
    lab, t0, t1 = spec.split(":")
    x = m._npy(str(Q / f"in/{lab}.npy"))
    segs = read(x[int(float(t0) * m.RATE) : int(float(t1) * m.RATE)])
    print("OPEN", json.dumps({"label": lab, "slice": [float(t0), float(t1)], "words": sum(g["n"] for g in segs), "segs": segs}), flush=True)
