#!/usr/bin/env python3
"""Task 1973 (rows only): words of the reference sample among a clip's extra words, under three Whisper sizes.

Per track and model: the heard words, the line's span, the extra words outside it, and which of them are words of the
reference sample's own transcript (the first model's read of the sample, the line's words left out, as task 1966's
read1966.py counts them), split into content words and small words (words1973.py's STOP list). The same count on
plain clips, which had no reference, is the chance level.

  python -I refwords1973.py ROOT LIST.tsv REF.wav OUT.jsonl NAME=MODELDIR[,NAME=MODELDIR...] [THREADS]
  LIST.tsv: tag <tab> track (.npy under ROOT) <tab> file <tab> kind <tab> fwd <tab> seed <tab> prompt
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from words1973 import LINE, STOP, hear, load, span  # noqa: E402


def main():
    root, lst, refp, outp = (Path(a) for a in sys.argv[1:5])
    models = [m.split("=") for m in sys.argv[5].split(",")]
    threads = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    from faster_whisper import WhisperModel

    tracks = [l.split("\t")[:7] for l in lst.read_text().splitlines() if l.strip() and not l.startswith("#")]
    ref = None
    with outp.open("w") as f:
        for name, mdir in models:
            asr = WhisperModel(mdir, device="cpu", compute_type="float32", cpu_threads=threads)
            refw, _ = hear(asr, load(refp))
            own = {w[0] for w in refw} - set(LINE)
            if ref is None:  # the first model's read of the sample is the word list for every count
                ref = own
            print("REF " + json.dumps({"model": name, "text": " ".join(w[0] for w in refw),
                                       "content": sorted(own - STOP), "small": sorted(own & STOP)}), flush=True)
            for tag, track, file, kind, fwd, seed, prompt in tracks:
                ws, sec = hear(asr, load(root / track))
                sp = span([w[0] for w in ws])
                extra = (ws[: sp[0]] + ws[sp[1] :]) if sp else ws
                inside = ws[sp[0] : sp[1]] if sp else []
                row = {"model": name, "tag": tag, "file": file, "kind": kind, "fwd": int(fwd), "seed": int(seed),
                       "prompt": prompt, "line_hit": sp[2] if sp else 0, "n_words": len(ws), "n_extra": len(extra),
                       "ref_content": [[w[0], w[1]] for w in extra if w[0] in ref and w[0] not in STOP],
                       "ref_small": [[w[0], w[1]] for w in extra if w[0] in ref and w[0] in STOP],
                       "ref_in_line_span": [[w[0], w[1]] for w in inside if w[0] in ref],
                       "extra_content": sum(1 for w in extra if w[0] not in STOP),
                       "extra_small": sum(1 for w in extra if w[0] in STOP),
                       "text": " ".join(w[0] for w in ws), "seconds": sec}
                f.write(json.dumps(row) + "\n")
                f.flush()
                print("ROW " + json.dumps({k: row[k] for k in ("model", "tag", "line_hit", "n_extra", "ref_content", "ref_small")}), flush=True)
    print("refwords1973-done", flush=True)


if __name__ == "__main__":
    main()
