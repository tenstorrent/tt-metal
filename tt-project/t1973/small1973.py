#!/usr/bin/env python3
"""Task 1973 (rows only): can a small Whisper find the line as well as the medium one, and what does it cost?

Per track and small model: seconds a clip (word times, beam 1), the line's span, and against the medium model's words
(words1973.py's rows): how far the span's edges sit from the medium ones, and whether a cut at the small model's edges
(with words1973.py's pads) would keep an extra word or clip the line.

  python -I small1973.py BASE LIST.tsv MEDIUM.jsonl OUT.jsonl MODELDIR[,MODELDIR...] [THREADS]
"""
import json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from words1973 import PAD0, PAD1, hear, load, span  # noqa: E402


def main():
    base, lst, medp, outp = (Path(a) for a in sys.argv[1:5])
    models = [Path(m) for m in sys.argv[5].split(",")]
    threads = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    from faster_whisper import WhisperModel

    med = {json.loads(l)["tag"]: json.loads(l) for l in medp.read_text().splitlines() if l.strip()}
    tracks = [l.split("\t")[:2] for l in lst.read_text().splitlines() if l.strip() and not l.startswith("#")]
    with outp.open("w") as f:
        for mdir in models:
            asr = WhisperModel(str(mdir), device="cpu", compute_type="float32", cpu_threads=threads)
            hear(asr, load(base / tracks[0][1] if not tracks[0][1].startswith("/") else Path(tracks[0][1])), beam=1)
            for tag, track in tracks:
                m = med.get(tag)
                x = load(Path(track) if track.startswith("/") else base / track)
                ws, sec = hear(asr, x, beam=1)
                row = {"tag": tag, "model": mdir.name, "seconds": sec, "text": " ".join(w[0] for w in ws)}
                sp = span([w[0] for w in ws])
                if sp:
                    t0, t1 = ws[sp[0]][1], ws[sp[1] - 1][2]
                    row.update(line_hit=sp[2], line_span=[t0, t1])
                    if m and "line_span" in m:
                        a, b = t0 - PAD0, t1 + PAD1
                        kept = [w[0] for w in m["extra_before"] + m["extra_after"] if a < 0.5 * (w[1] + w[2]) < b]
                        row.update(d_start=round(t0 - m["line_span"][0], 2), d_end=round(t1 - m["line_span"][1], 2),
                                   extra_kept=kept,
                                   line_clipped_s=round(max(0.0, a - m["line_span"][0]) + max(0.0, m["line_span"][1] - b), 2))
                f.write(json.dumps(row) + "\n")
                f.flush()
                print("SMALL " + json.dumps(row), flush=True)
    print("small1973-done", flush=True)


if __name__ == "__main__":
    main()
