"""voice1870b.py (task 1870, blx04 through fasth3-cpu, the ecapa venv's python -I): the ECAPA whole-track cosine of
each clip's sound against the case's reference voice file. The same measure as snd1870.py's `cos_voice_whole` on
yyz2-c31u02 (tt-project/t1735/measure1735.py's loaders and Speaker: speechbrain EncoderClassifier, the track as the
pipeline returned it [2, N] at 32 kHz, channels averaged, to 16 kHz, unit-norm embedding), with 4 threads.
Use: voice1870b.py <measure1735.py> <ecapa dir> <work dir> <voice.wav> <out.jsonl> <name>=<audio.npy> ..."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

MEAS, ECAPA, WORK, VOICE, DST = sys.argv[1:6]
spec = importlib.util.spec_from_file_location("measure1735", MEAS)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
from speechbrain.inference.speaker import EncoderClassifier

torch.set_num_threads(4)
enc = EncoderClassifier.from_hparams(source=str(ECAPA), savedir=str(Path(WORK) / "ecapa-run"), run_opts={"device": "cpu"},
                                     overrides={"pretrained_path": str(ECAPA)})  # the files of <ecapa dir>, no hub call


def emb(x):
    if x.size < m.RATE // 2:
        return None
    with torch.no_grad():
        e = enc.encode_batch(torch.from_numpy(x)[None]).reshape(-1).numpy().astype(np.float64)
    return e / (np.linalg.norm(e) + 1e-12)


rv = m._wav(VOICE)
ref = emb(rv)
# control on this host: the two halves of the reference voice file against each other (the same voice)
out = [{"name": "reference-halves", "cos_voice_whole": m.cos(emb(rv[:rv.size // 2]), emb(rv[rv.size // 2:])),
        "seconds": round(rv.size / m.RATE, 3), "file": VOICE}]
print(json.dumps(out[0]), flush=True)
for a in sys.argv[6:]:
    name, path = a.split("=", 1)
    x = m._npy(path)
    out.append({"name": name, "cos_voice_whole": m.cos(ref, emb(x)), "seconds": round(x.size / m.RATE, 3), "file": path})
    print(json.dumps(out[-1]), flush=True)
Path(DST).write_text("".join(json.dumps(r) + "\n" for r in out))
