#!/usr/bin/env python3
"""Task 1973 (rows only): the cut a server could run to end the sound outside the user's line, timed end to end.

Recipe (the timed part): split the track at its pauses (level frames), read each stretch alone with a small Whisper
model (beam 1, no word times), keep the run of neighbouring stretches whose own reads give the line best (most line
words, then fewest other words, then the later run), fade everything else out.
Checks (not timed as the recipe): Whisper medium (beam 5) and the small model on the cut track, and the Silero speech
detector's seconds outside the kept part.

  python -I cut1973.py BASE LIST.tsv OUT.jsonl SMALLDIR [THREADS]
"""
import json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seg1973 import gate, overlap, stretches  # noqa: E402
from words1973 import LEAST, LINE, RATE, level, load, norm, pauses, span  # noqa: E402


def read(asr, x, beam=1):
    segs, _ = asr.transcribe(x, language="en", beam_size=beam, temperature=0.0, condition_on_previous_text=False,
                             word_timestamps=False, vad_filter=False)
    return [w for s in segs for w in norm(s.text)]


def score(names):
    sp = span(names)
    if not sp:
        return 0, len(names)
    return sp[2], len(names) - (sp[1] - sp[0])


def main():
    base, lst, outp, small = (Path(a) for a in sys.argv[1:5])
    threads = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    from faster_whisper import WhisperModel
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    fast = WhisperModel(str(small), device="cpu", compute_type="float32", cpu_threads=threads)
    check = WhisperModel(str(base / "dl-whisper"), device="cpu", compute_type="float32", cpu_threads=threads)
    vopt = VadOptions(min_silence_duration_ms=250, speech_pad_ms=30)
    get_speech_timestamps(np.zeros(RATE, np.float32), vopt)
    read(fast, np.zeros(RATE, np.float32))
    done = set()
    if outp.exists():
        done = {json.loads(l)["tag"] for l in outp.read_text().splitlines() if l.strip()}
    for l in lst.read_text().splitlines():
        if not l.strip() or l.startswith("#"):
            continue
        tag, track, kind, seed, fwd, prompt = l.split("\t")[:6]
        if tag in done:
            continue
        x = load(Path(track) if track.startswith("/") else base / track)
        dur = x.size / RATE
        t = time.perf_counter()
        db, top = level(x)
        st = stretches(pauses(db, top, least=0.3), dur)
        t_split = time.perf_counter() - t
        t = time.perf_counter()
        own = [read(fast, x[max(0, int((a - 0.05) * RATE)) : int((b + 0.05) * RATE)]) for a, b in st]
        t_read = time.perf_counter() - t
        t = time.perf_counter()
        best = None
        for i in range(len(st)):
            for j in range(i, min(len(st), i + 3)):
                names = [w for k in range(i, j + 1) for w in own[k]]
                hit, other = score(names)
                key = (hit, -other, -(j - i), i)
                if best is None or key > best[0]:
                    best = (key, i, j)
        keep = st[best[1] : best[2] + 1] if best and best[0][0] >= LEAST else st  # no line found: nothing is cut
        y = gate(x, keep)
        t_cut = time.perf_counter() - t
        seg = [[s["start"] / RATE, s["end"] / RATE] for s in get_speech_timestamps(y, vopt)]
        inside = sum(overlap(a, b, seg) for a, b in keep)
        cm = read(check, y, beam=5)
        cs = read(fast, y)
        row = {"tag": tag, "kind": kind, "seed": int(seed), "fwd": int(fwd), "prompt": prompt, "model": small.name,
               "stretches": [{"a": a, "b": b, "own_read": " ".join(o), "line_hit": score(o)[0]} for (a, b), o in zip(st, own)],
               "keep": keep, "line_found": bool(best and best[0][0] >= LEAST), "kept_hit": best[0][0] if best else 0,
               "kept_other_words": -best[0][1] if best else None,
               "removed_s": round(sum(b - a for a, b in st if [a, b] not in keep), 2),
               "removed_words": sum(len(o) for (a, b), o in zip(st, own) if [a, b] not in keep),
               "seconds": {"split": round(t_split, 4), "stretch_reads": round(t_read, 2), "pick_and_fade": round(t_cut, 4),
                           "recipe": round(t_split + t_read + t_cut, 2), "reads": len(st)},
               "check": {"medium_text": " ".join(cm), "medium_line_hit": score(cm)[0], "medium_other_words": score(cm)[1],
                         "small_text": " ".join(cs), "small_line_hit": score(cs)[0], "small_other_words": score(cs)[1],
                         "detector_outside_keep_s": round(sum(b - a for a, b in seg) - inside, 2)}}
        with outp.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print("CUT " + json.dumps({k: row[k] for k in ("tag", "keep", "kept_hit", "kept_other_words", "removed_s", "seconds", "check")}), flush=True)
    print("cut1973-done", flush=True)


if __name__ == "__main__":
    main()
