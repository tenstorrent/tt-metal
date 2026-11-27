"""t863: can the speech of the exported speech clips be understood? A machine check, dense and arm alike. CPU only.

Whisper (distil-large-v3 from the shared model cache, offline) transcribes the exported track of each speech clip
(page mp4, the served export's AAC). The script is the prompt's quoted lines; a 6 s clip rarely fits all of them, so
the number to read is dense beside arm, not the absolute one: script words heard in order (hits / script words) and
word error rate against the script. Also the time span of the recognised speech. Lip sync is not measured here.

Writes /home/smarton/fasth3/data/t863/speech863.json.
Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t863/speech863.py [clip.mp4 ...]
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path("/home/smarton/fasth3/data/t863")
SHEET = Path("/home/smarton/fasth3/private/sol-audio-cause")
MODEL = "/mnt/MLPerf/huggingface/hub/models--distil-whisper--distil-large-v3/snapshots/8031d2e6ce6631b7fc45629dddfc00271116d981"
SPEECH = ("ex1", "ex3", "ex5")
ARMS = ("dense", "card13", "d3", "ns")


def script(prompt):
    """The spoken lines of a prompt: its quoted strings of three words or more."""
    return [q for q in re.findall(r'"([^"]+)"', prompt) if len(q.split()) >= 3]


def words(text):
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace("-", " ")).split()


def wave16k(mp4):
    out = subprocess.run(["ffmpeg", "-loglevel", "error", "-threads", "1", "-i", str(mp4), "-vn", "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype="<f4").astype(np.float32)


class Asr:
    def __init__(self):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        torch.set_num_threads(4)
        self.torch = torch
        self.proc = WhisperProcessor.from_pretrained(MODEL, local_files_only=True)
        self.model = WhisperForConditionalGeneration.from_pretrained(MODEL, local_files_only=True).float().eval()  # stored as fp16

    def __call__(self, x):
        feats = self.proc(x, sampling_rate=16000, return_tensors="pt").input_features
        with self.torch.no_grad():
            ids = self.model.generate(feats, language="en", task="transcribe", return_timestamps=True, max_new_tokens=200)
        seq = ids["sequences"] if isinstance(ids, dict) else ids
        text = self.proc.batch_decode(seq, skip_special_tokens=True)[0].strip()
        stamped = self.proc.tokenizer.decode(seq[0], decode_with_timestamps=True)
        spans = [(float(a), float(b)) for a, t, b in re.findall(r"<\|(\d+\.\d+)\|>([^<]*)<\|(\d+\.\d+)\|>", stamped) if t.strip()]
        return text, spans


def score(text, lines):
    import jiwer

    ref, hyp = " ".join(words(" ".join(lines))), " ".join(words(text))
    if not ref:
        return dict(script_words=0)
    if not hyp:
        return dict(script_words=len(ref.split()), heard_words=0, hits=0, wer=1.0)
    m = jiwer.process_words(ref, hyp)
    return dict(script_words=len(ref.split()), heard_words=len(hyp.split()), hits=int(m.hits), wer=float(m.wer))


def main():
    asr = Asr()
    if len(sys.argv) > 1:  # a quick look at any clips
        for mp4 in sys.argv[1:]:
            print(mp4, asr(wave16k(mp4)))
        return
    prompts = json.loads((HERE / "prompts.json").read_text())
    clips = {}
    for prompt in SPEECH:
        lines = script(prompts[prompt]["prompt"])
        for seed in (0, 1):
            for arm in ARMS:
                key = f"{arm}_{prompt}_s{seed}"
                mp4 = SHEET / "mp4" / f"{key}.mp4"
                if not mp4.exists():
                    continue
                text, spans = asr(wave16k(mp4))
                clips[key] = dict(arm=arm, prompt=prompt, seed=seed, text=text, spans=spans, **score(text, lines))
                print(key, clips[key])
    tmp = OUT / "speech863.json.tmp"
    tmp.write_text(json.dumps(dict(model="distil-whisper/distil-large-v3", script={p: script(prompts[p]["prompt"]) for p in SPEECH}, clips=clips), indent=1))
    tmp.rename(OUT / "speech863.json")


if __name__ == "__main__":
    main()
