"""Task 1735 measures by RULE-voice.txt. Run with the venv's python -I; every path is an argument.
  measure1735.py anchors <set dir> <ecapa dir> <work dir> <out.json> [<rt dir>]
  measure1735.py clips <set dir> <ecapa dir> <whisper dir> <work dir> <label dir with wav/*.npy> <out.jsonl>
Sound: a clip's track as the pipeline returned it (wav/<name>.npy, float, [2, N] at 32 kHz), channels averaged, to 16 kHz.
"""
import json, re, sys
from pathlib import Path
import numpy as np

RATE = 16000


def _to16(x, rate):
    from scipy.signal import resample_poly
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=0 if x.shape[0] <= 8 else 1)
    if rate != RATE:
        g = np.gcd(int(rate), RATE)
        x = resample_poly(x, RATE // g, int(rate) // g)
    return np.ascontiguousarray(x, dtype=np.float32)


def _wav(path):
    import soundfile as sf
    x, rate = sf.read(str(path), dtype="float32", always_2d=True)
    return _to16(x.T, rate)


def _npy(path):
    return _to16(np.load(str(path), allow_pickle=False), 32000)


class Speaker:
    def __init__(self, ecapa, work):
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
        torch.set_num_threads(8)
        self.torch = torch
        self.m = EncoderClassifier.from_hparams(source=str(ecapa), savedir=str(Path(work) / "ecapa-run"), run_opts={"device": "cpu"})

    def emb(self, x):
        if x.size < RATE // 2:
            return None
        with self.torch.no_grad():
            e = self.m.encode_batch(self.torch.from_numpy(x)[None]).reshape(-1).numpy().astype(np.float64)
        return e / (np.linalg.norm(e) + 1e-12)


def cos(a, b):
    return None if a is None or b is None else round(float(np.dot(a, b)), 4)


ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "x x twenty thirty forty fifty sixty seventy eighty ninety".split()


def _num(m):
    n = int(m.group(0))
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    return " ".join(ONES[int(c)] for c in m.group(0))


def norm(text):
    t = re.sub(r"[0-9]+", _num, text.lower())
    return " ".join(re.sub(r"[^a-z' ]+", " ", t).replace("'", "").split())


def wer(ref, hyp):
    import jiwer
    r, h = norm(ref), norm(hyp)
    if not r:
        return None
    return round(float(jiwer.wer(r, h)), 4) if h else 1.0


def refs(setdir, spk):
    man = json.loads((Path(setdir) / "manifest.json").read_text())
    out = {}
    for v, d in man["voices"].items():
        rows = [("ref", d["ref"]), ("second", d["second"])] + [(f"more{i}", r) for i, r in enumerate(d["more"])]
        out[v] = {k: {"text": r["text"], "id": r["id"], "emb": spk.emb(_wav(Path(setdir) / r["wav16k"]))} for k, r in rows}
    return out


def anchors(setdir, ecapa, work, dst, rtdir=None):
    spk = Speaker(ecapa, work)
    R = refs(setdir, spk)
    a = {"measure": "ECAPA cosine, 16 kHz mono", "voices": {}}
    for v, d in R.items():
        more = sorted(cos(d["ref"]["emb"], d[k]["emb"]) for k in d if k.startswith("more"))
        a["voices"][v] = {"S_same": cos(d["ref"]["emb"], d["second"]["emb"]),
                          "more_min": more[0], "more_median": round(float(np.median(more)), 4), "more_max": more[-1], "more_n": len(more)}
    pairs = [(cos(x["emb"], y["emb"]), i, j) for i, x in R["A"].items() for j, y in R["B"].items()]
    top = max(pairs)
    a["S_other"] = top[0]
    a["S_other_pair"] = [top[1], top[2]]
    a["S_other_ref_ref"] = cos(R["A"]["ref"]["emb"], R["B"]["ref"]["emb"])
    a["S_other_median"] = round(float(np.median([p[0] for p in pairs])), 4)
    if rtdir:
        for v, arm in (("A", "va"), ("B", "vb")):
            p = Path(rtdir) / f"{arm}.npy"
            if p.exists():
                e = spk.emb(_npy(p))
                a["voices"][v]["S_rt"] = cos(R[v]["ref"]["emb"], e)
                a["voices"][v]["S_rt_to_other"] = cos(R["B" if v == "A" else "A"]["ref"]["emb"], e)
    Path(dst).write_text(json.dumps(a, indent=1) + "\n")
    print(json.dumps(a))


def clips(setdir, ecapa, whisper, work, label, dst):
    from faster_whisper import WhisperModel
    spk = Speaker(ecapa, work)
    R = refs(setdir, spk)
    line = (Path(setdir) / "line.txt").read_text().strip()
    asr = WhisperModel(str(whisper), device="cpu", compute_type="float32", cpu_threads=8)
    done = set()
    if Path(dst).exists():
        done = {json.loads(l)["name"] for l in Path(dst).read_text().splitlines() if l.strip()}
    # a label dir holds wav/*.npy (the pipeline's track, 32 kHz) or wav16/*.wav (a served clip's 16 kHz track)
    for p in sorted((Path(label) / "wav").glob("*.npy")) + sorted((Path(label) / "wav16").glob("*.wav")):
        if p.stem in done:
            continue
        x = _npy(p) if p.suffix == ".npy" else _wav(p)
        dur = x.size / RATE
        segs, _ = asr.transcribe(x, language="en", beam_size=5, temperature=0.0, condition_on_previous_text=False,
                                 word_timestamps=True, vad_filter=False)
        words = [w for s in segs for w in (s.words or [])]
        text = " ".join(w.word.strip() for w in words)
        row = {"name": p.stem, "label": Path(label).name, "dur_s": round(dur, 3), "rms": round(float(np.sqrt(np.mean(x * x))), 5),
               "peak": round(float(np.abs(x).max()), 4), "text": text, "words": len(norm(text).split()),
               "wer_line": wer(line, text), "wer_refA": wer(R["A"]["ref"]["text"], text), "wer_refB": wer(R["B"]["ref"]["text"], text)}
        whole = spk.emb(x)
        row["sA_whole"], row["sB_whole"] = cos(R["A"]["ref"]["emb"], whole), cos(R["B"]["ref"]["emb"], whole)
        if words:
            t0, t1 = max(0.0, words[0].start - 0.2), min(dur, words[-1].end + 0.2)
            span = spk.emb(x[int(t0 * RATE):int(t1 * RATE)])
            row.update(span=[round(t0, 2), round(t1, 2)], sA=cos(R["A"]["ref"]["emb"], span), sB=cos(R["B"]["ref"]["emb"], span),
                       sA_second=cos(R["A"]["second"]["emb"], span), sB_second=cos(R["B"]["second"]["emb"], span),
                       word_times=[[norm(w.word), round(w.start, 2), round(w.end, 2), round(w.probability, 2)] for w in words])
        else:
            row.update(span=None, sA=None, sB=None)
        with open(dst, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: row[k] for k in ("name", "sA", "sB", "sA_whole", "sB_whole", "wer_line", "text")}), flush=True)


if __name__ == "__main__":
    {"anchors": anchors, "clips": clips}[sys.argv[1]](*sys.argv[2:])
