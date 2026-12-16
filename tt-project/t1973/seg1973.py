#!/usr/bin/env python3
"""Task 1973 (rows only): the sound outside the line, by stretches between pauses.

Whisper's word times stretch the line over sound it gives no words for, so a count of extra words misses that sound.
Here the track is split at its pauses (level 30 dB under the speech level for 0.25 s, no model). A stretch is the line's
when it holds the centres of 4 or more well-timed line words of the full read (words1973.py's row); every other stretch
is read by Whisper alone. Then the server-side cut is tried: all but the line's stretches faded out, the whole read again.

  python -I seg1973.py BASE LIST.tsv WORDS.jsonl OUT.jsonl [THREADS]
"""
import json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from words1973 import FADE, LINE, RATE, STOP, hear, level, load, span  # noqa: E402

PAD = 0.05


def stretches(ps, dur, least=0.3):
    out, t = [], 0.0
    for a, b in list(ps) + [[dur, dur]]:
        if a - t >= least:
            out.append([round(t, 2), round(a, 2)])
        t = max(t, b)
    return out


def overlap(a, b, segs):
    return sum(max(0.0, min(b, d) - max(a, c)) for c, d in segs)


def gate(x, keep):
    t = np.arange(x.size) / RATE
    g = np.zeros(x.size)
    for a, b in keep:
        g = np.maximum(g, np.clip((t - (a - PAD - FADE)) / FADE, 0, 1) * np.clip(((b + PAD + FADE) - t) / FADE, 0, 1))
    return (x * (0.5 - 0.5 * np.cos(np.pi * g))).astype(np.float32)


def main():
    base, lst, wordsp, outp = (Path(a) for a in sys.argv[1:5])
    threads = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    from faster_whisper import WhisperModel
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    rows = {json.loads(l)["tag"]: json.loads(l) for l in wordsp.read_text().splitlines() if l.strip()}
    asr = WhisperModel(str(base / "dl-whisper"), device="cpu", compute_type="float32", cpu_threads=threads)
    vopt = VadOptions(min_silence_duration_ms=250, speech_pad_ms=30)
    done = set()
    if outp.exists():
        done = {json.loads(l)["tag"] for l in outp.read_text().splitlines() if l.strip()}
    for l in lst.read_text().splitlines():
        if not l.strip() or l.startswith("#"):
            continue
        tag, track = l.split("\t")[:2]
        if tag in done or tag not in rows:
            continue
        r = rows[tag]
        x = load(Path(track) if track.startswith("/") else base / track)
        t = time.perf_counter()
        db, top = level(x)
        sts = stretches(r["pauses"], r["dur_s"])
        t_split = round(time.perf_counter() - t, 4)
        ws = r["words"]
        nb, na = len(r.get("extra_before", [])), len(r.get("extra_after", []))
        line = ws[nb : len(ws) - na] if "line_span" in r else []
        good = [w for w in line if w[2] - w[1] <= 1.0 and w[3] >= 0.5]
        extra = r.get("extra_before", []) + r.get("extra_after", [])
        out, keep = [], []
        for a, b in sts:
            mid = lambda w: a <= 0.5 * (w[1] + w[2]) < b
            n_line = sum(1 for w in good if mid(w))
            s = {"a": a, "b": b, "line_words": n_line, "full_read_extras": sum(1 for w in extra if mid(w)),
                 "det_share": round(overlap(a, b, r["detector_segments"]) / (b - a), 2),
                 "level_db_rel": round(float(np.percentile(db[int(a * 100) : max(int(a * 100) + 1, int(b * 100) - 1)], 90)) - top, 1)}
            if n_line >= 4:
                s["kind"] = "line"
            else:
                y = gate(x, [[a, b]])[max(0, int((a - 0.3) * RATE)) : int((b + 0.3) * RATE)]
                hw, sec = hear(asr, y)
                sp = span([w[0] for w in hw])
                s.update(text=" ".join(w[0] for w in hw), n_words=len(hw), read_s=sec,
                         prob=round(float(np.mean([w[3] for w in hw])), 2) if hw else None,
                         own_line_hit=sp[2] if sp else 0,
                         line_vocab=sum(1 for w in hw if w[0] in LINE and w[0] not in STOP))
                s["kind"] = "line-by-own-read" if sp else ("voice" if s["det_share"] >= 0.5 else "sound")
            if s["kind"].startswith("line"):
                ka, kb = a, b
                if s["kind"] == "line" and s["full_read_extras"]:
                    # extras with no pause to the line: cut at the word edge as well
                    bef = [w for w in r.get("extra_before", []) if mid(w)]
                    aft = [w for w in r.get("extra_after", []) if mid(w)]
                    if bef:
                        ka = max(ka, 0.5 * (bef[-1][2] + line[0][1]))
                    if aft:
                        kb = min(kb, 0.5 * (line[-1][2] + aft[0][1]))
                keep.append([round(ka, 2), round(kb, 2)])
            out.append(s)
        row = {"tag": tag, "kind": r["kind"], "seed": r["seed"], "fwd": r["fwd"], "prompt": r["prompt"],
               "stretches": out, "keep": keep, "split_s": t_split,
               "outside_voice_s": round(sum(overlap(s["a"], s["b"], r["detector_segments"]) for s in out if s["kind"] == "voice"), 2),
               "outside_sound_s": round(sum(s["b"] - s["a"] for s in out if s["kind"] == "sound"), 2),
               "outside_with_words": sum(1 for s in out if s["kind"] in ("voice", "sound") and s.get("n_words")),
               "full_read_n_extra": r.get("n_extra")}
        if keep:
            y = gate(x, keep)
            cw, sec = hear(asr, y)
            csp = span([w[0] for w in cw])
            seg = [[round(v["start"] / RATE, 2), round(v["end"] / RATE, 2)] for v in get_speech_timestamps(y, vopt)]
            row["cut"] = {"text": " ".join(w[0] for w in cw), "line_hit": csp[2] if csp else 0,
                          "n_extra": (len(cw) - (csp[1] - csp[0])) if csp else len(cw), "whisper_s": sec,
                          "det_outside_keep_s": round(sum(d - c for c, d in seg) - sum(overlap(a - 0.1, b + 0.1, seg) for a, b in keep), 2)}
        with outp.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print("SEG " + json.dumps(row), flush=True)
    print("seg1973-done", flush=True)


if __name__ == "__main__":
    main()
