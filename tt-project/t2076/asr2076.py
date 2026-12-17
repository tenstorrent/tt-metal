"""Task 2076: read two saved sound clips word by word, with times and a probability per word.
Runs on yyz2-c31u02 (CPU only, 8 threads), offline. Input: the saved 32 kHz stereo wav files, never an mp4.
Reads per clip:
  w1        faster-whisper (the cached model, medium.en), beam 5, no initial prompt, language en, mid (L+R)/2
  w2_mid, w2_left, w2_right
            the same model, temperature 0, condition_on_previous_text False, on mid / left / right
  w2_rabbit the same on the mid channel cut to the second line alone (from 0.3 s before w1's "Hold")
  ctc       wav2vec2 base 960h (torchaudio, only if its checkpoint is already cached; nothing is downloaded):
            greedy letters with word times, the word probability is the mean of its letters' top probability
  ctc_forced the prompt's words forced onto the sound with the same model: per word its span, the mean
            probability of its letters and the weakest letter
  HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 venv/bin/python -I asr2076.py <whisper dir> <out.json> <label>=<wav> ..."""
import json
import os
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

LINE = ("WELCOME TO GREENFIELD WE HAVE THE BEST NEW GARDEN TOOLS "
        "HOLD ON DOES THIS DIRT MAKE CARROTS GROW INSTANTLY ASKING FOR A FRIEND")
CKPT = os.path.expanduser("~/.cache/torch/hub/checkpoints/wav2vec2_fairseq_base_ls960_asr_ls960.pth")


def load(path):
    x, rate = sf.read(path, dtype="float32", always_2d=True)
    assert rate == 32000 and x.shape[1] == 2, (rate, x.shape)
    ch = {"mid": x.mean(1), "left": x[:, 0], "right": x[:, 1]}
    return {k: np.ascontiguousarray(resample_poly(v.astype(np.float64), 1, 2), dtype=np.float32) for k, v in ch.items()}


def whisper(asr, x, off=0.0, **kw):
    segs, _ = asr.transcribe(x, language="en", beam_size=5, word_timestamps=True, **kw)
    segs = list(segs)
    return {"text": " ".join(s.text.strip() for s in segs),
            "segments": [{"t0": round(s.start + off, 3), "t1": round(s.end + off, 3), "avg_logprob": round(s.avg_logprob, 3),
                          "no_speech": round(s.no_speech_prob, 4), "temperature": s.temperature, "text": s.text.strip()}
                         for s in segs],
            "words": [[w.word.strip(), round(w.start + off, 3), round(w.end + off, 3), round(w.probability, 3)]
                      for s in segs for w in (s.words or [])]}


def emissions(model, x):
    import torch
    with torch.inference_mode():
        em, _ = model(torch.from_numpy(x)[None])
        return torch.log_softmax(em[0], -1).numpy().astype(np.float64)


def greedy(lp, labels, dur):
    T = lp.shape[0]
    sec = dur / T
    idx, p = lp.argmax(1), np.exp(lp.max(1))
    chars, t = [], 0
    while t < T:
        j = t
        while j + 1 < T and idx[j + 1] == idx[t]:
            j += 1
        if idx[t] != 0:
            chars.append((labels[idx[t]], t, j + 1, float(p[t:j + 1].mean())))
        t = j + 1
    words, cur = [], []
    for c in chars + [("|", 0, 0, 0.0)]:
        if c[0] == "|":
            if cur:
                words.append(["".join(k[0] for k in cur), round(cur[0][1] * sec, 3), round(cur[-1][2] * sec, 3),
                              round(float(np.mean([k[3] for k in cur])), 3)])
            cur = []
        else:
            cur.append(c)
    return {"text": " ".join(w[0] for w in words), "words": words}


def forced(lp, labels, dur, line):
    """Viterbi of the CTC path of `line` (blank 0, '|' between words) over the frame log probabilities."""
    T = lp.shape[0]
    sec = dur / T
    lab = {c: i for i, c in enumerate(labels)}
    toks = [lab[c] for c in line.replace(" ", "|")]
    S = 2 * len(toks) + 1
    ext = np.zeros(S, int)
    ext[1::2] = toks
    skip = np.zeros(S, bool)
    skip[3::2] = ext[3::2] != ext[1:-2:2]
    NEG = -1e30
    d = np.full((T, S), NEG)
    bp = np.zeros((T, S), np.int8)
    d[0, 0], d[0, 1] = lp[0, 0], lp[0, ext[1]]
    for t in range(1, T):
        a = d[t - 1]
        b = np.concatenate(([NEG], a[:-1]))
        c = np.where(skip, np.concatenate(([NEG, NEG], a[:-2])), NEG)
        m = np.stack([a, b, c])
        k = m.argmax(0)
        d[t] = m[k, np.arange(S)] + lp[t, ext]
        bp[t] = k
    s = S - 1 if d[T - 1, S - 1] >= d[T - 1, S - 2] else S - 2
    path = np.zeros(T, int)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(bp[t, s])
    out, k = [], 0
    for w in line.split():
        cs = []
        for ch in w:
            fr = np.where(path == 2 * k + 1)[0]
            cs.append((ch, int(fr[0]), int(fr[-1]) + 1, float(np.exp(lp[fr, ext[2 * k + 1]]).mean())))
            k += 1
        k += 1  # the '|'
        weak = min(cs, key=lambda q: q[3])
        out.append({"word": w, "t0": round(cs[0][1] * sec, 3), "t1": round(cs[-1][2] * sec, 3),
                    "p_mean": round(float(np.mean([q[3] for q in cs])), 3), "weakest": [weak[0], round(weak[3], 3)],
                    "letters": [[q[0], round(q[1] * sec, 3), round(q[2] * sec, 3), round(q[3], 3)] for q in cs]})
    return {"path_logprob_per_frame": round(float(max(d[T - 1, S - 1], d[T - 1, S - 2])) / T, 4), "words": out}


def main():
    from faster_whisper import WhisperModel
    model_dir, out = sys.argv[1], sys.argv[2]
    clips = {l: load(p) for l, p in (s.split("=", 1) for s in sys.argv[3:])}
    res = {l: {} for l in clips}
    asr = WhisperModel(model_dir, device="cpu", compute_type="float32", cpu_threads=8)
    T0 = {"temperature": 0.0, "condition_on_previous_text": False}
    for l, ch in clips.items():
        r = res[l]
        r["w1"] = whisper(asr, ch["mid"])
        for c in ("mid", "left", "right"):
            r["w2_" + c] = whisper(asr, ch[c], **T0)
        hold = [w for w in r["w1"]["words"] if w[0].lower().strip(".,!?") == "hold"]
        if hold:
            t = max(0.0, hold[0][1] - 0.3)
            r["w2_rabbit"] = dict(whisper(asr, ch["mid"][int(t * 16000):], off=t, **T0), cut_from_s=round(t, 3))
        for k in r:
            print("T2076", l, k, "|", r[k]["text"], flush=True)
    del asr
    if os.path.exists(CKPT):
        import torch
        import torchaudio
        torch.set_num_threads(8)
        b = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        model = b.get_model().eval()  # reads the cached checkpoint, no download
        labels = b.get_labels()
        for l, ch in clips.items():
            for c in ("mid", "left", "right"):
                x = ch[c]
                lp = emissions(model, x)
                g = greedy(lp, labels, x.size / 16000)
                res[l]["ctc" if c == "mid" else "ctc_" + c] = g
                print("T2076", l, "ctc_" + c, "|", g["text"], flush=True)
                if c == "mid":
                    res[l]["ctc_forced"] = forced(lp, labels, x.size / 16000, LINE)
        res["_ctc_model"] = "torchaudio WAV2VEC2_ASR_BASE_960H " + CKPT
    else:
        res["_ctc_model"] = "not cached, skipped"
    res["_whisper_model"] = model_dir + " (medium.en, faster-whisper)"
    json.dump(res, open(out, "w"), indent=1)
    print("T2076 wrote", out, flush=True)


if __name__ == "__main__":
    main()
