"""Formula search over three video references at 362 frames, then the winners through the tree's functions."""
import itertools
import math
import sys

import numpy as np
import packlib as P
from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize

tok = P.stub().tokenizer
ntok = lambda text: len(tok(text, add_special_tokens=False)["input_ids"])
N = 362
LAT_CAP = 149632 // 1008  # condition latent frames that fit the cap


def video_part(frames):
    """(latent frames, vision-block tokens with their timestamps and markers, sound latents) of one clip."""
    m = max(1, (frames - 5) // 17)
    sampled, stamps = P.pr.sample_reference_video_frames(np.zeros((frames, 2, 2, 3), np.uint8))
    h, w = smart_resize(len(sampled), 768, 1344, temporal_factor=2, factor=32, min_pixels=4096, max_pixels=25165824)
    block = (h // 32) * (w // 32)
    tokens = sum(ntok(f"<{stamp:.1f} seconds>") + block + 2 for stamp in stamps)
    return 5 * m + 2, tokens, math.ceil(frames * P.RATE // 24 / 800), len(stamps), block


table = {f: video_part(f) for f in range(48, 361)}
# the best clip per latent-frame count: most prompt tokens, then fewest frames
best = {}
for f, (lat, tokens, sound, blocks, block) in table.items():
    if lat not in best or tokens > table[best[lat]][1]:
        best[lat] = f
print("per latent count: frames, tokens, blocks, tokens/block")
for lat in sorted(best):
    f = best[lat]
    print(lat, f, table[f][1], table[f][3], table[f][4])

rows = []
for count in (1, 2, 3):
    for lats in itertools.combinations_with_replacement(sorted(best), count):
        if sum(lats) > LAT_CAP:
            continue
        frames = [best[lat] for lat in lats]
        tokens = sum(table[f][1] for f in frames) + count * ntok("<Video 1>: ")
        rows.append((sum(lats) * 1008 + tokens, frames, sum(lats) * 1008, tokens, sum(table[f][2] for f in frames)))
rows.sort(reverse=True)
print("top by condition video rows + video prompt tokens: (sum, frames, cond rows, tokens, sound latents)")
for row in rows[:12]:
    print(row)
for count in (1, 2):
    print("best with", count, "videos:", next(row for row in rows if len(row[1]) == count))
