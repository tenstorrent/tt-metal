"""Task 2073: what a speech reader hears per speaker in a clip with two quoted lines (task 2047's reader and gap columns).
  venv/bin/python -I read2073.py <t1735 dir> <voice.wav> <out.jsonl> <label>=<wav|npy> ...
on yyz2-c31u02, CPU only (8 threads). Per clip: the words with times (mono, and left and right alone), per speaker the
share of the line's words heard in order with their time span, the heard words that belong to no line, ECAPA likeness of
each speaker's span to the reference voice and of the two spans to each other, and task 2047's unread-sound columns."""
import difflib
import json
import os
import sys
from pathlib import Path

import numpy as np

R = Path(sys.argv[1])
sys.path.insert(0, str(R / "scripts"))
sys.path.insert(0, str(R / "t2047"))
os.environ.setdefault("T2003_LINE", "-")
import measure1735 as m  # noqa: E402
import read2047 as g  # noqa: E402  (gap, cover; its B is sys.argv[1] too)

LINES = [
    ("hedgehog", "Welcome to Greenfield! We have the best new garden tools!"),
    ("rabbit", "Hold on... Does this dirt make carrots grow instantly? Asking for a friend."),
]


def load(path):
    if path.endswith(".npy"):
        x, rate = np.load(path, allow_pickle=False), 32000
    else:
        import soundfile as sf

        x, rate = sf.read(path, dtype="float32", always_2d=True)
        x = x.T
    return x, rate


def hear(asr, x):
    segs, _ = asr.transcribe(
        x, language="en", beam_size=5, temperature=0.0, condition_on_previous_text=False, word_timestamps=True
    )
    return [
        [w.word.strip(), round(w.start, 2), round(w.end, 2), round(w.probability, 2)]
        for s in segs
        for w in (s.words or [])
    ]


def pitch(x, lo=60.0, hi=500.0):
    """Median pitch of the voiced 40 ms frames of a 16 kHz signal (autocorrelation peak, 60-500 Hz)."""
    n, hop, f0 = 640, 160, []
    win = np.hanning(n)
    for i in range(0, x.size - n, hop):
        fr = x[i : i + n] - x[i : i + n].mean()
        if np.sqrt((fr * fr).mean()) < 10 ** (-40 / 20):
            continue
        sp = np.fft.rfft(fr * win, 2048)
        ac = np.fft.irfft(sp * np.conj(sp))
        ac = ac / (ac[0] + 1e-12)
        a, b = int(m.RATE / hi), int(m.RATE / lo)
        k = a + int(np.argmax(ac[a:b]))
        if ac[k] > 0.5:
            f0.append(m.RATE / k)
    if len(f0) < 5:
        return {"voiced_frames": len(f0)}
    return {
        "voiced_frames": len(f0),
        "f0_median": round(float(np.median(f0)), 1),
        "f0_p10": round(float(np.percentile(f0, 10)), 1),
        "f0_p90": round(float(np.percentile(f0, 90)), 1),
    }


class Second:
    """A second recognizer with no language model: torchaudio's wav2vec2 base 960h, greedy CTC (it spells what it hears)."""

    def __init__(self):
        import torch
        import torchaudio

        self.torch = torch
        b = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        self.model, self.labels = b.get_model().eval(), b.get_labels()

    def text(self, x):
        t = self.torch
        with t.inference_mode():
            em, _ = self.model(t.from_numpy(np.asarray(x, dtype=np.float32))[None])
        ids = em[0].argmax(-1).tolist()
        out, prev, words, start = [], None, [], None
        for k, i in enumerate(ids + [0]):
            c = self.labels[i] if k < len(ids) else "|"
            if i != prev and c != "-" or k == len(ids):
                if c == "|":
                    if out:
                        words.append(["".join(out).lower(), round(start * 0.02, 2)])
                    out, start = [], None
                else:
                    if start is None:
                        start = k
                    out.append(c)
            prev = i
        return words


def per_speaker(words):
    heard = [m.norm(w[0]) for w in words]
    ref, owner = [], []
    for name, line in LINES:
        for w in m.norm(line).split():
            ref.append(w)
            owner.append(name)
    sm = difflib.SequenceMatcher(None, ref, heard, autojunk=False)
    hit = {}
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            hit[a + k] = b + k
    out, used = {}, set(hit.values())
    for name, line in LINES:
        idx = [i for i, o in enumerate(owner) if o == name]
        got = [i for i in idx if i in hit]
        row = {
            "line": line,
            "line_words": len(idx),
            "heard_in_order": len(got),
            "share": round(len(got) / len(idx), 3),
            "missed": [ref[i] for i in idx if i not in hit],
        }
        if got:
            row["t0"], row["t1"] = words[hit[got[0]]][1], words[hit[got[-1]]][2]
            row["mean_word_prob"] = round(float(np.mean([words[hit[i]][3] for i in got])), 2)
        out[name] = row
    extra = [w for k, w in enumerate(words) if k not in used and heard[k]]
    return out, extra


def read(asr, spk, ref, label, path, second=None):
    x, rate = load(path)
    mono = m._to16(x, rate)
    words = hear(asr, mono)
    spk_rows, extra = per_speaker(words)
    row = {
        "label": label,
        "path": path,
        "dur": round(mono.size / m.RATE, 2),
        "text": " ".join(w[0] for w in words),
        "words": words,
        "speakers": spk_rows,
        "extra_words": extra,
        "n_extra": len(extra),
    }
    embs = {}
    for name, s in spk_rows.items():
        if "t0" in s:
            embs[name] = spk.emb(mono[int(max(0, s["t0"] - 0.1) * m.RATE) : int((s["t1"] + 0.1) * m.RATE)])
            s["likeness_to_reference"] = m.cos(ref, embs[name])
            s["pitch"] = pitch(mono[int(s["t0"] * m.RATE) : int(s["t1"] * m.RATE)])
            if second:
                s["second_recognizer"] = " ".join(
                    w[0] for w in second.text(mono[int(max(0, s["t0"] - 0.2) * m.RATE) : int((s["t1"] + 0.2) * m.RATE)])
                )
    row["pitch_whole"] = pitch(mono)
    if second:
        row["second_recognizer"] = second.text(mono)
        row["second_text"] = " ".join(w[0] for w in row["second_recognizer"])
    low = []
    for w in words:  # each doubtful word read again alone, cut from the clip
        if w[3] < 0.9 and w[2] - w[1] > 0.08:
            seg = np.concatenate(
                [
                    np.zeros(4800, np.float32),
                    mono[int(max(0, w[1] - 0.1) * m.RATE) : int((w[2] + 0.1) * m.RATE)],
                    np.zeros(4800, np.float32),
                ]
            )
            alone = " ".join(v[0] for v in hear(asr, seg))
            low.append(
                {
                    "word": w[0],
                    "t0": w[1],
                    "t1": w[2],
                    "prob": w[3],
                    "read_alone": alone,
                    "second_alone": " ".join(v[0] for v in second.text(seg)) if second else None,
                }
            )
    row["doubtful_words"] = low
    row["likeness_hedgehog_rabbit"] = m.cos(embs.get("hedgehog"), embs.get("rabbit"))
    row["likeness_whole"] = m.cos(ref, spk.emb(mono))
    row.update(g.gap(asr, mono, [w[:3] for w in words]))
    if x.shape[0] == 2:
        for name, ch in (("left", x[0]), ("right", x[1])):
            row["text_" + name] = " ".join(w[0] for w in hear(asr, m._to16(ch, rate)))
    return row


def main():
    from faster_whisper import WhisperModel

    done = set()
    if os.path.exists(sys.argv[3]):
        done = {json.loads(l)["label"] for l in open(sys.argv[3]) if l.strip()}
    spk = m.Speaker(R / "dl-ecapa", R / "work")
    asr = WhisperModel(str(R / "dl-whisper"), device="cpu", compute_type="float32", cpu_threads=8)
    ref = spk.emb(m._wav(sys.argv[2]))
    try:
        second = Second()
    except Exception as e:
        second = None
        print("T2073 no second recognizer:", type(e).__name__, str(e)[:200], flush=True)
    out = open(sys.argv[3], "a")
    for spec in sys.argv[4:]:
        label, path = spec.split("=", 1)
        if label in done:
            continue
        try:
            row = read(asr, spk, ref, label, path, second)
        except Exception as e:  # a clip that cannot be read is missing, not a pass
            row = {"label": label, "missing": f"{type(e).__name__}: {e}"[:300]}
        out.write(json.dumps(row) + "\n")
        out.flush()
        print("T2073 row", json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
