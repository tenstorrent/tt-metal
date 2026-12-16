"""Task 1959: whose voice is in a clip. CPU only, run on yyz2-c31u02 beside tt-project/t1735's measuring set.

python -I whose1959.py <fasth3-t1735 dir> <list.tsv> <out dir>
list.tsv columns: tag, track (.npy [2, N] at 32 kHz or .wav; relative to the first argument), saved measures jsonl or -,
row name in it, kind (voice | plain), seed, forwards, prompt (long | short | vd), form.
Per clip (rows.jsonl): ECAPA cosine to voice B (sent) and voice A (wrong), over whisper's spoken span, over the line's own
words and over what is spoken after or before the line; median pitch (own autocorrelation tracker, 70-400 Hz); seconds
of sound by an energy gate. derived.json: each voice clip beside the no-voice twin of its seed, the twins of the other
seeds and the same seed's clip with the short prompt. emb.npz keeps the embeddings.
"""
import difflib, json, sys
from pathlib import Path
import numpy as np

BASE, LIST, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(BASE / "scripts"))
import measure1735 as M  # noqa: E402  (FastH3's own script of task 1735)

RATE = M.RATE
LINE = M.norm((BASE / "set" / "line.txt").read_text())


def pitch(x, lo=70.0, hi=400.0):
    """Median f0 (Hz) over voiced 40 ms frames: normalised autocorrelation with the window's own divided out."""
    n, hop = int(0.04 * RATE), int(0.01 * RATE)
    if x.size < 2 * n:
        return None
    fr = np.stack([x[i:i + n] for i in range(0, x.size - n, hop)]).astype(np.float64)
    fr -= fr.mean(axis=1, keepdims=True)
    rms = np.sqrt((fr ** 2).mean(axis=1))
    gate = max(float(np.percentile(rms, 95)) * 10 ** (-30 / 20), 1e-5)
    win = np.hanning(n)
    ac = np.fft.irfft(np.abs(np.fft.rfft(fr * win, 2 * n, axis=1)) ** 2, axis=1)[:, :n]
    wac = np.fft.irfft(np.abs(np.fft.rfft(win, 2 * n)) ** 2)[:n]
    ac = ac / (ac[:, :1] + 1e-12) / (wac / wac[0])
    l0, l1 = int(RATE / hi), int(RATE / lo)
    f0 = []
    for a, r in zip(ac, rms):
        seg = a[l0:l1 + 1]
        pk = float(seg.max())
        if r < gate or pk < 0.5:
            continue
        k = int(np.argmax(seg >= 0.9 * pk))  # the shortest lag near the best peak: no octave drop
        while k + 1 < seg.size and seg[k + 1] > seg[k]:
            k += 1
        lag = l0 + k
        if 0 < k < seg.size - 1:
            y0, y1, y2 = seg[k - 1], seg[k], seg[k + 1]
            d = y0 - 2 * y1 + y2
            lag += 0.5 * (y0 - y2) / d if abs(d) > 1e-12 else 0.0
        f0.append(RATE / lag)
    if len(f0) < 20:
        return {"voiced_s": round(len(f0) * hop / RATE, 2)}
    f0 = np.array(f0)
    return {"f0_med": round(float(np.median(f0)), 1), "f0_p10": round(float(np.percentile(f0, 10)), 1),
            "f0_p90": round(float(np.percentile(f0, 90)), 1), "voiced_s": round(len(f0) * hop / RATE, 2)}


def vad_s(x):
    """Seconds of 20 ms frames within 30 dB of the track's loud frames (95th percentile) and above -50 dBFS."""
    n = RATE // 50
    fr = x[: x.size // n * n].reshape(-1, n).astype(np.float64)
    r = np.sqrt((fr ** 2).mean(axis=1))
    gate = max(float(np.percentile(r, 95)) * 10 ** (-30 / 20), 10 ** (-50 / 20))
    return round(float((r > gate).sum()) * n / RATE, 2)


def line_span(wt):
    """[start, end] of the line's own words in whisper's word times, by sequence match; None under 7 of its 11 words."""
    ws, lw = [w[0] for w in wt], LINE.split()
    blocks = [b for b in difflib.SequenceMatcher(None, ws, lw, autojunk=False).get_matching_blocks() if b.size]
    if sum(b.size for b in blocks) < 7:
        return None, None
    i0, i1 = blocks[0].a, blocks[-1].a + blocks[-1].size - 1
    return [wt[i0][1], wt[i1][2]], [i0, i1]


def cut(x, t0, t1, pad=0.2):
    return x[int(max(0.0, t0 - pad) * RATE):int(min(x.size / RATE, t1 + pad) * RATE)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    spk = M.Speaker(BASE / "dl-ecapa", BASE / "work")
    R = M.refs(BASE / "set", spk)

    def unit(v):
        return v / (np.linalg.norm(v) + 1e-12)

    cen = {v: unit(np.mean([d[k]["emb"] for k in d], axis=0)) for v, d in R.items()}
    man = json.loads((BASE / "set" / "manifest.json").read_text())
    refrows = {"line": LINE, "voices": {}}
    for v, d in man["voices"].items():
        rows = [("ref", d["ref"]), ("second", d["second"])] + [(f"more{i}", r) for i, r in enumerate(d["more"])]
        ps = {k: pitch(M._wav(BASE / "set" / r["wav16k"])) for k, r in rows}
        meds = [p["f0_med"] for p in ps.values() if p and "f0_med" in p]
        same = [M.cos(R[v]["ref"]["emb"], R[v][k]["emb"]) for k in R[v] if k != "ref"]
        refrows["voices"][v] = {"ref_pitch": ps["ref"], "utterance_f0_med": sorted(meds), "same_speaker_cos_min": min(same),
                                "same_speaker_cos_median": round(float(np.median(same)), 4)}
    refrows["A_ref_to_B_ref"] = M.cos(R["A"]["ref"]["emb"], R["B"]["ref"]["emb"])
    sent = BASE / "t1959" / "wav" / "voiceB-sent.wav"
    if sent.exists():
        x = M._wav(sent)
        refrows["sent_file"] = {"dur_s": round(x.size / RATE, 3), "to_B_ref": M.cos(R["B"]["ref"]["emb"], spk.emb(x)), "pitch": pitch(x)}
    (OUT / "refs.json").write_text(json.dumps(refrows, indent=1) + "\n")
    print("REFS " + json.dumps(refrows), flush=True)

    entries = [l.split("\t") for l in LIST.read_text().splitlines() if l.strip() and not l.startswith("#")]
    asr, saved, rows, embs = None, {}, [], {}
    for tag, track, mfile, mname, kind, seed, fwd, prompt, form in entries:
        p = BASE / track
        x = M._npy(p) if p.suffix == ".npy" else M._wav(p)
        wt = None
        if mfile != "-":
            if mfile not in saved:
                saved[mfile] = {json.loads(l)["name"]: json.loads(l) for l in (BASE / mfile).read_text().splitlines() if l.strip()}
            wt = saved[mfile][mname].get("word_times")
        else:
            if asr is None:
                from faster_whisper import WhisperModel
                asr = WhisperModel(str(BASE / "dl-whisper"), device="cpu", compute_type="float32", cpu_threads=8)
            segs, _ = asr.transcribe(x, language="en", beam_size=5, temperature=0.0, condition_on_previous_text=False,
                                     word_timestamps=True, vad_filter=False)
            wt = [[M.norm(w.word), round(w.start, 2), round(w.end, 2), round(w.probability, 2)] for s in segs for w in (s.words or [])]
        row = {"tag": tag, "kind": kind, "seed": int(seed), "fwd": int(fwd), "prompt": prompt, "form": form,
               "dur_s": round(x.size / RATE, 2), "vad_s": vad_s(x), "words": len(wt or []),
               "text": " ".join(w[0] for w in (wt or []))}
        e = {"whole": spk.emb(x)}
        if wt:
            t0, t1 = wt[0][1], wt[-1][2]
            row["span"] = [t0, t1]
            e["span"] = spk.emb(cut(x, t0, t1))
            ls, li = line_span(wt)
            row["line_span"] = ls
            if ls:
                e["line"] = spk.emb(cut(x, ls[0], ls[1]))
                row["pitch_line"] = pitch(cut(x, ls[0], ls[1], 0.0))
                rest = [w for i, w in enumerate(wt) if i < li[0] or i > li[1]]
                row["rest_words"] = len(rest)
                row["rest_where"] = "none" if not rest else "before" if li[1] == len(wt) - 1 else "after" if li[0] == 0 else "both"
                if rest and li[0] == 0 and t1 - ls[1] >= 1.0:
                    e["rest"] = spk.emb(cut(x, ls[1] + 0.2, t1, 0.0))
                elif rest and li[1] == len(wt) - 1 and ls[0] - t0 >= 1.0:
                    e["rest"] = spk.emb(cut(x, t0, ls[0] - 0.2, 0.0))
            row["pitch_span"] = pitch(cut(x, t0, t1, 0.0))
        for k, v in e.items():
            if v is None:
                continue
            embs[f"{tag}|{k}"] = v
            row[f"sB_{k}"], row[f"sA_{k}"] = M.cos(R["B"]["ref"]["emb"], v), M.cos(R["A"]["ref"]["emb"], v)
            row[f"sBcen_{k}"], row[f"sAcen_{k}"] = M.cos(cen["B"], v), M.cos(cen["A"], v)
        rows.append(row)
        with open(OUT / "rows.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print("ROW " + json.dumps({k: row.get(k) for k in ("tag", "vad_s", "span", "line_span", "sB_span", "sB_line", "sA_line",
                                                           "sB_rest", "pitch_line", "rest_where")}), flush=True)
    np.savez(OUT / "emb.npz", **embs)

    def E(tag):  # the line's embedding, else the spoken span's, else the whole track's
        for k in ("line", "span", "whole"):
            if f"{tag}|{k}" in embs:
                return embs[f"{tag}|{k}"]

    c = lambda a, b: M.cos(E(a), E(b))
    plain = [r for r in rows if r["kind"] == "plain"]
    der = {"voice": [], "plain_pairs": {}}
    for r in rows:
        if r["kind"] != "voice":
            continue
        tw = [q for q in plain if q["seed"] == r["seed"] and q["prompt"] == ("long" if r["prompt"] == "long" else "short")]
        same = sorted(tw, key=lambda q: abs(q["fwd"] - r["fwd"]))
        others = [q for q in plain if q["seed"] != r["seed"] and q["prompt"] == ("long" if r["prompt"] == "long" else "short")
                  and (not same or q["fwd"] == same[0]["fwd"])]
        short = [q for q in rows if q["kind"] == "voice" and q["seed"] == r["seed"] and q["prompt"] == "short" and q["tag"] != r["tag"]]
        d = {"tag": r["tag"], "seed": r["seed"], "fwd": r["fwd"], "prompt": r["prompt"], "form": r["form"],
             "sB_line": r.get("sB_line"), "sA_line": r.get("sA_line"), "sB_span": r.get("sB_span"),
             "f0_med": (r.get("pitch_line") or r.get("pitch_span") or {}).get("f0_med")}
        if same:
            d["twin"], d["to_twin"] = same[0]["tag"], c(r["tag"], same[0]["tag"])
            if len(same) > 1:
                d["twin2"], d["to_twin2"] = same[1]["tag"], c(r["tag"], same[1]["tag"])
        if others:
            v = [c(r["tag"], q["tag"]) for q in others]
            d["to_other_twins_mean"], d["to_other_twins_max"] = round(float(np.mean(v)), 4), max(v)
        if short:
            d["short_same_seed"], d["to_short_same_seed"] = short[0]["tag"], c(r["tag"], short[0]["tag"])
        der["voice"].append(d)
    for a in plain:
        for b in plain:
            if a["tag"] < b["tag"]:
                key = ("same seed" if a["seed"] == b["seed"] else "other seed") + (", same prompt" if a["prompt"] == b["prompt"] else ", other prompt")
                der["plain_pairs"].setdefault(key, []).append(c(a["tag"], b["tag"]))
    der["plain_pairs"] = {k: {"n": len(v), "mean": round(float(np.mean(v)), 4), "min": min(v), "max": max(v)} for k, v in der["plain_pairs"].items()}
    tags = [r["tag"] for r in rows]
    der["matrix_tags"] = tags
    der["matrix"] = [[round(c(a, b), 3) for b in tags] for a in tags]
    (OUT / "derived.json").write_text(json.dumps(der) + "\n")
    for d in der["voice"]:
        print("DER " + json.dumps(d), flush=True)
    print("PLAIN " + json.dumps(der["plain_pairs"]), flush=True)
    print("WHOSE_DONE", flush=True)


if __name__ == "__main__":
    main()
