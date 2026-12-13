#!/usr/bin/env python3
"""spk1785.py: voice likeness (ECAPA cosine) and WER of task 1785's clips with task 1735's measure, on yyz2-c31u02.
  spk1785.py <measure1735.py> <set dir> <ecapa dir> <whisper dir> <work dir> <label dir with wav/*.npy> <out.jsonl> <line file> [<name>=<anchor.npy at 32 kHz> ...]
Anchors: voice A and voice B of the task-1735 set (their reference recordings), plus each named npy (the reference
clip's own soundtrack). The likeness is read on the spoken span (first word - 0.2 s to last word + 0.2 s) and on the whole track.
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np


def main(measure, setdir, ecapa, whisper, work, label, dst, line, *extra):
    spec = importlib.util.spec_from_file_location("measure1735", measure)
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    from faster_whisper import WhisperModel

    line = Path(line).read_text().strip()
    spk = M.Speaker(ecapa, work)
    R = M.refs(setdir, spk)
    anchors = {"A": R["A"]["ref"]["emb"], "B": R["B"]["ref"]["emb"]}
    for e in extra:
        k, p = e.split("=", 1)
        anchors[k] = spk.emb(M._npy(p))
    asr = WhisperModel(str(whisper), device="cpu", compute_type="float32", cpu_threads=8)
    done = set()
    if Path(dst).exists():
        done = {json.loads(l)["name"] for l in Path(dst).read_text().splitlines() if l.strip()}
    for p in sorted((Path(label) / "wav").glob("*.npy")):
        if p.stem in done or p.stem.startswith("w"):
            continue
        x = M._npy(p)
        dur = x.size / M.RATE
        segs, _ = asr.transcribe(x, language="en", beam_size=5, temperature=0.0, condition_on_previous_text=False,
                                 word_timestamps=True, vad_filter=False)
        words = [w for s in segs for w in (s.words or [])]
        text = " ".join(w.word.strip() for w in words)
        row = {"name": p.stem, "label": Path(label).name, "dur_s": round(dur, 3), "rms": round(float(np.sqrt(np.mean(x * x))), 5),
               "text": text, "words": len(M.norm(text).split()), "wer_line": M.wer(line, text)}
        whole = spk.emb(x)
        row["whole"] = {k: M.cos(v, whole) for k, v in anchors.items()}
        if words:
            t0, t1 = max(0.0, words[0].start - 0.2), min(dur, words[-1].end + 0.2)
            span = spk.emb(x[int(t0 * M.RATE):int(t1 * M.RATE)])
            row.update(span=[round(t0, 2), round(t1, 2)], s={k: M.cos(v, span) for k, v in anchors.items()})
        else:
            row.update(span=None, s=None)
        with open(dst, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: row[k] for k in ("name", "s", "whole", "wer_line", "text")}), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
