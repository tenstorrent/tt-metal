"""snd1870.py (task 1870, on yyz2-c31u02's CPUs, the venv's python -I): the voice likeness of each clip's sound.
1) tt-project/t1735/measure1735.py's `clips` as it is (ECAPA cosine sA against the set's voice A reference, the
   recognised words with their times) into <out.jsonl>;
2) with the same Speaker and loaders, the cosine of each clip (the words' span, and the whole track) against this
   case's own reference voice file, and that file against the set's voice A reference, into <out2.jsonl>.
Use: snd1870.py <scripts dir> <set> <ecapa> <whisper> <work> <label dir with wav/*.npy> <voice.wav> <out.jsonl> <out2.jsonl>"""
import importlib.util
import json
import sys
from pathlib import Path

S, SET, ECAPA, WHISPER, WORK, LABEL, VOICE, DST, DST2 = sys.argv[1:10]
spec = importlib.util.spec_from_file_location("measure1735", S + "/measure1735.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

m.clips(SET, ECAPA, WHISPER, WORK, LABEL, DST)
spk = m.Speaker(ECAPA, WORK)
ref = spk.emb(m._wav(VOICE))
set_a = spk.emb(m._wav(Path(SET) / "voiceA-ref-16k.wav"))
out = [{"name": "reference", "voice_file_vs_set_A_ref": m.cos(ref, set_a)}]
for ln in Path(DST).read_text().splitlines():
    r = json.loads(ln)
    x = m._npy(Path(LABEL) / "wav" / (r["name"] + ".npy"))
    row = {"name": r["name"], "cos_voice_whole": m.cos(ref, spk.emb(x)), "cos_voice_span": None, "span": r.get("span"),
           "sA": r.get("sA"), "sA_whole": r.get("sA_whole"), "words": r.get("words")}
    if r.get("span"):
        t0, t1 = r["span"]
        row["cos_voice_span"] = m.cos(ref, spk.emb(x[int(t0 * m.RATE):int(t1 * m.RATE)]))
    out.append(row)
Path(DST2).write_text("".join(json.dumps(r) + "\n" for r in out))
for r in out:
    print(json.dumps(r), flush=True)
