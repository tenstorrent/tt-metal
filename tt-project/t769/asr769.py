#!/usr/bin/env python3
# t769: the speech in each clip, judged by itself (user msg 1179): a speech recognizer writes down what the owl says
# and we count how many of the scripted line's words come out, in order. The same measure for today's output and each
# arm; nothing compares an arm's audio with base's. Lip sync is not measured here.
# Usage: HF_HUB_OFFLINE=1 HF_HUB_CACHE=/mnt/MLPerf/huggingface/hub fasth3-cpu python -I asr769.py <q dir> <out.txt>
# CPU only. A rerun skips the clips already in <out.txt>.jsonl.
import difflib
import json
import os
import re
import subprocess
import sys

import numpy as np

ARMS, SEEDS = ("base", "balanced", "lofi"), range(5)
LINE = "Welcome to FreshMart, where we're always ready to help you load up with everything you need. Fresh choices, better living!"


def words(text):
    return re.sub(r"[^a-z' ]", " ", text.lower().replace("fresh mart", "freshmart")).split()


def main(q, out):
    import torch
    from transformers import pipeline

    torch.set_num_threads(4)
    done = {}
    if os.path.exists(out + ".jsonl"):
        done = {r["clip"]: r for r in map(json.loads, open(out + ".jsonl"))}
    asr = None
    want = words(LINE)
    for a in ARMS:
        for s in SEEDS:
            clip = f"{a}_s{s}"
            if clip in done:
                continue
            asr = asr or pipeline("automatic-speech-recognition", model="distil-whisper/distil-large-v3", device="cpu")
            pcm = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", f"{q}/out_{a}_f243/t2v_ex1_s{s}.mp4", "-vn",
                                  "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True, timeout=120).stdout
            text = asr({"raw": np.frombuffer(pcm, dtype=np.float32).copy(), "sampling_rate": 16000})["text"].strip()
            got = words(text)
            hit = sum(b.size for b in difflib.SequenceMatcher(None, want, got, autojunk=False).get_matching_blocks())
            done[clip] = {"clip": clip, "said": text, "line_words": len(want), "matched": hit, "heard_words": len(got)}
            with open(out + ".jsonl", "a") as f:
                f.write(json.dumps(done[clip]) + "\n")
    lines = [f"t769 speech check, 10Eros-Max 10 s clips, t2v ex1, seeds 0-4; scripted line ({len(want)} words): {LINE}",
             "arm        mean share of the line's words heard, in order (per seed)"]
    for a in ARMS:
        share = [100 * done[f"{a}_s{s}"]["matched"] / len(want) for s in SEEDS]
        lines.append(f"{a:<10} {np.mean(share):5.1f} %  ({', '.join(f'{v:.0f}' for v in share)})")
    lines += ["heard:"] + [f"{c}: {done[c]['said']}" for a in ARMS for c in (f"{a}_s{s}" for s in SEEDS)]
    open(out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:3])
