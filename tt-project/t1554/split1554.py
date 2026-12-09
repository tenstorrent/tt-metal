#!/usr/bin/env python3
"""split1554.py <clip.mp4> <tag> [dims]: VBench's background_consistency of one clip as its two terms (RULE-1554).

The same steps as vbench/background_consistency.py: CLIP ViT-B/32 on every frame (vbench.utils.load_video,
clip_transform(224)), L2-normalised; for each frame i >= 1 the cosine with frame i-1 (PRE) and with frame 0
(FIR), each floored at 0; the clip's score is the mean over i of (PRE_i + FIR_i) / 2.
Prints `VB {json}` with background_consistency (to hold against the scored row), bg_pre and bg_fir, and
`SPLIT {json}` with the two terms frame by frame. Runs only through `fasth3-score --py ... --list`.
"""
import json
import os
import sys

import torch

THREADS = int(os.environ.get("FASTH3_SCORE_THREADS", "2"))
torch.set_num_threads(THREADS)
torch.set_num_interop_threads(THREADS)

import clip  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from vbench.utils import clip_transform, load_video  # noqa: E402

path, tag = sys.argv[1], sys.argv[2]
name = "ViT-B/32"  # the call VBench makes (local=False): ~/.cache/clip/ViT-B-32.pt
staged = os.path.join(os.environ.get("VBENCH_CACHE_DIR", ""), "clip_model", "ViT-B-32.pt")
if not os.path.isfile(os.path.expanduser("~/.cache/clip/ViT-B-32.pt")) and os.path.isfile(staged):
    name = staged
model, _ = clip.load(name, device="cpu")
with torch.no_grad():
    feats = F.normalize(model.encode_image(clip_transform(224)(load_video(path))), dim=-1, p=2)
pre = [max(0.0, F.cosine_similarity(feats[i - 1:i], feats[i:i + 1]).item()) for i in range(1, len(feats))]
fir = [max(0.0, F.cosine_similarity(feats[0:1], feats[i:i + 1]).item()) for i in range(1, len(feats))]
n = len(pre)
print("SPLIT " + json.dumps({"tag": tag, "pre": [round(x, 4) for x in pre], "fir": [round(x, 4) for x in fir]}), flush=True)
print("VB " + json.dumps({"tag": tag, "background_consistency": (sum(pre) + sum(fir)) / 2 / n, "bg_pre": sum(pre) / n,
                          "bg_fir": sum(fir) / n, "frames": n + 1}), flush=True)
