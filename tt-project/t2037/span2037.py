"""Task 2037: is the lower likeness of the cue clips the shorter span? Likeness (task 2003's measure, ECAPA cosine against
voice.wav) of the plain clips on windows as short as the cue clip's span of words, beside the cue clip's own span.
  venv/bin/python -I span2037.py <t1735 dir> <t2037 dir>     on yyz2-c31u02, CPU only. Prints one SPAN json line per seed."""
import json, sys
from pathlib import Path

B, Q = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(B / "scripts"))
import measure1735 as m  # noqa: E402

spk = m.Speaker(B / "dl-ecapa", B / "work")
ref = spk.emb(m._wav(str(Q / "in/voice.wav")))
rows = {json.loads(l)["label"]: json.loads(l) for l in open(Q / "read-voice.jsonl")}


def lik(x, t0, t1):
    return round(float(m.cos(ref, spk.emb(x[int(t0 * m.RATE) : int(t1 * m.RATE)]))), 4)


for s in (42, 43, 44):
    p, c = rows[f"voice-s{s}-plain"], rows[f"voice-s{s}-cue"]
    xp, xc = m._npy(str(Q / f"in/voice-s{s}-plain.npy")), m._npy(str(Q / f"in/voice-s{s}-cue.npy"))
    c0, c1 = max(0.0, c["words"][0][1] - 0.2), min(c["dur"], c["words"][-1][2] + 0.2)
    p0, p1 = max(0.0, p["words"][0][1] - 0.2), min(p["dur"], p["words"][-1][2] + 0.2)
    w = c1 - c0
    wins, t = [], p0
    while t + w <= p1 + 1e-6:
        wins.append([round(t, 2), lik(xp, t, t + w)])
        t += 1.0
    out = {"seed": s, "cue_span_s": round(w, 2), "cue_span": lik(xc, c0, c1), "plain_span_s": round(p1 - p0, 2),
           "plain_span": lik(xp, p0, p1), "plain_same_length_first": wins[0][1] if wins else None,
           "plain_same_length_windows": wins,
           "plain_same_length_min": min(v for _, v in wins) if wins else None,
           "plain_same_length_max": max(v for _, v in wins) if wins else None}
    print("SPAN", json.dumps(out), flush=True)
