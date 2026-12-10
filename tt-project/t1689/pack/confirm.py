"""The chosen 362-frame requests and the warm-up request of rung 326656, through the tree's functions."""
import sys

import numpy as np
import torch
from PIL import Image

import packlib as P

which = sys.argv[1:]
prompt = open("/home/smarton/fasth3/tt-metal/tt-project/t1667/prompt.txt").read()
tok = P.stub().tokenizer
print("t1667 prompt: words", len(prompt.split()), "tokens", len(tok(prompt, add_special_tokens=False)["input_ids"]))
N = 362


def show(name, info):
    print(name, "packed", info["packed"], "rung", info["rung"], "parts", info["parts"], "over", info["over"])
    print("   text tokens", info["prompt_text_tokens"], "vision tokens", info["vision_tokens"], "grids", info["grids"])
    for ref in info["refs"]:
        print("   ", ref)
    sys.stdout.flush()


if "A" in which:
    show("A 123+174+242 with sound", P.packed(prompt, [P.video_ref(123), P.video_ref(174), P.video_ref(242)], N, verbose=False))
if "A0" in which:
    show("A0 same, one-word prompt", P.packed("Play.", [P.video_ref(123), P.video_ref(174), P.video_ref(242)], N, verbose=False))
if "A1" in which:
    show("A1 121+169+241 silent", P.packed(prompt, [P.video_ref(f, sound=False) for f in (121, 169, 241)], N, verbose=False))
if "B" in which:
    refs = [P.video_ref(123), P.video_ref(174), P.video_ref(242), P.audio_ref(317 * 800)]
    show("B A + 7.925 s audio", P.packed(prompt, refs, N, verbose=False))
if "C" in which:
    refs = [P.video_ref(123), P.video_ref(174), P.video_ref(242), P.audio_ref(300 * 800)]
    show("C A + 7.5 s audio", P.packed(prompt, refs, N, verbose=False))
if "D" in which:
    ids = tok(" ".join([prompt] * 30), add_special_tokens=False)["input_ids"]
    for cut in range(3008, 2900, -1):
        text = tok.decode(ids[:cut])
        if len(tok(text, add_special_tokens=False)["input_ids"]) <= 3008:
            break
    print("long prompt: words", len(text.split()), "tokens", len(tok(text, add_special_tokens=False)["input_ids"]))
    refs = [P.video_ref(123), P.video_ref(174), P.video_ref(242)]
    refs += [P.audio_ref(80 * 800), P.audio_ref(80 * 800), P.audio_ref(157 * 800)]
    show("D most: 3 video+sound, 3 audio, 3008 text tokens", P.packed(text, refs, N, verbose=False))
if "X" in which:
    # one frame too many on the longest clip: 243 frames -> 14 groups
    try:
        show("X 123+174+243", P.packed(prompt, [P.video_ref(123), P.video_ref(174), P.video_ref(243)], N, verbose=False))
    except Exception as error:
        print("X error", error)
if "W" in which:
    mod = P.pipeline_module()
    image = mod.MiniMaxH3Pipeline._warmup_image()
    video = np.zeros((N, 256, 256, 3), np.uint8)
    print("warm-up sizes:", image.size, P.pr.resolve_reference_image_size(512, 512, mode="match", target_width=1344, target_height=768),
          P.pr.resolve_reference_image_size(256, 256, mode="match", target_width=1344, target_height=768))
    refs = [
        P.pr.MiniMaxH3Reference(image=image),
        P.pr.MiniMaxH3Reference(video=video, fps=24.0, audio=torch.zeros(2, int(15.0 * 32000)), sample_rate=32000),
    ]
    show("W warm-up of 326656", P.packed("warmup", refs, N, verbose=False))
