#!/usr/bin/env python3
"""Task 1973 (rows only): the words a voice clip speaks beyond the user's line.

Per sound track: Whisper words with times; the line's span; each extra word with its time and its source (a word of
the line, of another prompt sentence, of the reference sample's own transcript, or none); the pause between the line
and the extras; the Silero speech detector's segments; and what Whisper hears once everything outside the line is
faded out. The seconds a clip of each read are timed here (CPU, THREADS threads).

  python -I words1973.py BASE LIST.tsv PROMPTDIR REF.wav OUT.jsonl [THREADS]
  LIST.tsv: tag <tab> track (.npy [2, N] at 32 kHz; under BASE or absolute) <tab> kind <tab> seed <tab> fwd <tab> prompt
"""
import difflib, json, os, re, sys, time
from pathlib import Path

import numpy as np

RATE = 16000
# the line the user wrote; LINE1973 in the environment names another one (lower case, no punctuation needed)
LINE = re.sub(r"[^a-z ]+", " ", os.environ.get("LINE1973", "the quick delivery arrives on tuesday morning before the market opens").lower().replace("'", "")).split()
LEAST = -(-7 * len(LINE) // 11)  # the least matched words that count as the line: 7 of the 11-word line
STOP = set("a an the of on in to is was and or with at for it this that i as by be are he she his her".split())
PAD0, PAD1, FADE = 0.10, 0.15, 0.06  # seconds kept before / after the line, and the fade


def to16(x, rate):
    from scipy.signal import resample_poly

    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=0 if x.shape[0] <= 8 else 1)
    if rate != RATE:
        g = np.gcd(int(rate), RATE)
        x = resample_poly(x, RATE // g, int(rate) // g)
    return np.ascontiguousarray(x, dtype=np.float32)


def load(p):
    if p.suffix == ".npy":
        return to16(np.load(p), 32000)
    from scipy.io import wavfile

    rate, x = wavfile.read(p)
    if x.dtype.kind == "i":
        x = x.astype(np.float64) / float(np.iinfo(x.dtype).max)
    return to16(x.T if x.ndim == 2 else x, rate)


def norm(text):
    return re.sub(r"[^a-z ]+", " ", text.lower().replace("'", "")).split()


def hear(asr, x, beam=5):
    t = time.perf_counter()
    segs, _ = asr.transcribe(x, language="en", beam_size=beam, temperature=0.0, condition_on_previous_text=False,
                             word_timestamps=True, vad_filter=False)
    out = []
    for s in segs:
        for w in s.words or []:
            for part in norm(w.word):
                out.append([part, round(float(w.start), 2), round(float(w.end), 2), round(float(w.probability), 2)])
    return out, round(time.perf_counter() - t, 2)


def span(names):
    """[i0, i1) of the line in the heard words and how many of its 11 words matched, or None under 7."""
    sm = difflib.SequenceMatcher(None, names, LINE, autojunk=False)
    blocks = [b for b in sm.get_matching_blocks() if b.size]
    if not blocks:
        return None
    k = max(range(len(blocks)), key=lambda i: blocks[i].size)
    lo = hi = k
    while lo > 0 and blocks[lo].a - (blocks[lo - 1].a + blocks[lo - 1].size) <= 2:
        lo -= 1
    while hi + 1 < len(blocks) and blocks[hi + 1].a - (blocks[hi].a + blocks[hi].size) <= 2:
        hi += 1
    hit = sum(b.size for b in blocks[lo : hi + 1])
    if hit < LEAST:
        return None
    # a misheard first or last word of the line still belongs to the line
    i0 = max(0, blocks[lo].a - blocks[lo].b)
    i1 = min(len(names), blocks[hi].a + blocks[hi].size + (len(LINE) - blocks[hi].b - blocks[hi].size))
    return i0, i1, hit


def sentences(text):
    return [s for s in (norm(p) for p in re.split(r"(?<=[.!?])[\"”']?\s+", text.strip())) if s]


def has_run(seq, run):
    n = len(run)
    return any(seq[i : i + n] == run for i in range(len(seq) - n + 1))


def source(w, sents, line_k, ref):
    if w in LINE:
        return "line"
    for k, s in enumerate(sents):
        if k != line_k and w in s:
            return f"prompt-s{k + 1}"
    return "ref" if w in ref else "none"


def quotes(extra, sents, ref):
    """Runs of 3 or more extra words that stand together in the line, the prompt or the reference sample."""
    out, names, i = [], [w[0] for w in extra], 0
    pools = [("line", LINE)] + [(f"prompt-s{k + 1}", s) for k, s in enumerate(sents)] + [("ref", ref)]
    while i < len(names):
        best = None
        for j in range(len(names), i + 2, -1):
            for name, pool in pools:
                if has_run(pool, names[i:j]):
                    best = (name, j)
                    break
            if best:
                break
        if best:
            out.append({"src": best[0], "words": " ".join(names[i : best[1]]), "at": [extra[i][1], extra[best[1] - 1][2]]})
            i = best[1]
        else:
            i += 1
    return out


def level(x):
    """dB of 20 ms frames every 10 ms, and the speech level (their 90th percentile)."""
    n, h = int(0.02 * RATE), int(0.01 * RATE)
    k = max(1, (x.size - n) // h + 1)
    idx = np.arange(n)[None, :] + h * np.arange(k)[:, None]
    db = 10 * np.log10(np.mean(x[idx].astype(np.float64) ** 2, axis=1) + 1e-12)
    return db, float(np.percentile(db, 90))


def pauses(db, top, drop=30.0, least=0.25):
    out, start = [], None
    for i, q in enumerate(list(db < top - drop) + [False]):
        if q and start is None:
            start = i
        elif not q and start is not None:
            if (i - start) * 0.01 >= least:
                out.append([round(start * 0.01, 2), round(i * 0.01 + 0.01, 2)])
            start = None
    return out


def keep_line(x, t0, t1):
    """Everything outside the line faded to silence."""
    t = np.arange(x.size) / RATE
    a, b = t0 - PAD0, t1 + PAD1
    g = np.clip((t - (a - FADE)) / FADE, 0, 1) * np.clip(((b + FADE) - t) / FADE, 0, 1)
    return (x * (0.5 - 0.5 * np.cos(np.pi * g))).astype(np.float32)


def main():
    base, lst, pdir, refp, outp = (Path(a) for a in sys.argv[1:6])
    threads = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    from faster_whisper import WhisperModel
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    asr = WhisperModel(str(base / "dl-whisper"), device="cpu", compute_type="float32", cpu_threads=threads)
    refw, _ = hear(asr, load(refp))
    ref = [w[0] for w in refw]
    print("REF " + json.dumps({"words": len(ref), "text": " ".join(ref)}), flush=True)
    done = set()
    if outp.exists():
        done = {json.loads(l)["tag"] for l in outp.read_text().splitlines() if l.strip()}
    vopt = VadOptions(min_silence_duration_ms=250, speech_pad_ms=30)
    get_speech_timestamps(np.zeros(RATE, np.float32), vopt)  # the detector's own load is not a clip's cost
    for l in lst.read_text().splitlines():
        if not l.strip() or l.startswith("#"):
            continue
        tag, track, kind, seed, fwd, prompt = l.split("\t")[:6]
        if tag in done:
            continue
        p = Path(track) if track.startswith("/") else base / track
        x = load(p)
        sents = sentences((pdir / f"{prompt}.txt").read_text())
        line_k = next((k for k, s in enumerate(sents) if has_run(s, LINE)), None)
        ws, t_asr = hear(asr, x)
        _, t_greedy = hear(asr, x, beam=1)
        t = time.perf_counter()
        seg = get_speech_timestamps(x, vopt)
        t_vad = round(time.perf_counter() - t, 3)
        seg = [[round(s["start"] / RATE, 2), round(s["end"] / RATE, 2)] for s in seg]
        t = time.perf_counter()
        db, top = level(x)
        ps = pauses(db, top)
        t_lvl = round(time.perf_counter() - t, 4)
        row = {"tag": tag, "kind": kind, "seed": int(seed), "fwd": int(fwd), "prompt": prompt,
               "dur_s": round(x.size / RATE, 2), "words": ws, "text": " ".join(w[0] for w in ws),
               "speech_level_db": round(top, 1), "pauses": ps, "detector_segments": seg,
               "seconds": {"whisper_beam5": t_asr, "whisper_beam1": t_greedy, "detector": t_vad, "level": t_lvl}}
        sp = span([w[0] for w in ws])
        if sp:
            i0, i1, hit = sp
            before, after, line = ws[:i0], ws[i1:], ws[i0:i1]
            t0, t1 = line[0][1], line[-1][2]
            for w in before + after:
                w.append(source(w[0], sents, line_k, ref) + ("*" if w[0] in STOP else ""))
            row.update(line_hit=hit, line_span=[t0, t1], line_prob=round(float(np.mean([w[3] for w in line])), 2),
                       extra_before=before, extra_after=after, n_extra=len(before) + len(after),
                       quotes=quotes(before, sents, ref) + quotes(after, sents, ref))
            if before or after:
                row["extra_prob"] = round(float(np.mean([w[3] for w in before + after])), 2)
            gaps = {}
            for name, a, b in (("before", before[-1][2] if before else None, t0), ("after", t1, after[0][1] if after else None)):
                if a is None or b is None:
                    continue
                lo, hi = int(min(a, b) * 100) - 5, int(max(a, b) * 100) + 5
                gaps[name] = {"gap_s": round(b - a, 2), "floor_db_under_speech": round(top - float(db[max(0, lo) : hi].min()), 1)}
            row["gap"] = gaps
            row["speech_end_s"] = ws[-1][2]
            cut, t_cut = hear(asr, keep_line(x, t0, t1))
            csp = span([w[0] for w in cut])
            row["cut"] = {"text": " ".join(w[0] for w in cut), "line_hit": csp[2] if csp else 0,
                          "n_extra": (len(cut) - (csp[1] - csp[0])) if csp else len(cut), "whisper_s": t_cut}
        with outp.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print("ROW " + json.dumps({k: row.get(k) for k in ("tag", "text", "line_span", "n_extra", "gap", "cut", "seconds")}), flush=True)
    print("words1973-done", flush=True)


if __name__ == "__main__":
    main()
