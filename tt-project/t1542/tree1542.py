#!/usr/bin/env python3
"""tree1542.py: what our tree (bb3645e89ac9, the tree of task 1524's device arm lxr-fl) builds for the request of
ref1542.py, with no model and no device: the packed sequence of ref2va with two pictures anchored first and last
(position ids, tags, row indices) for some text lengths, and the start noise's sha256 by the tree's own draws.
Run in the tree's environment (tt-project/t1542/check1542.sh). Writes <out>/layout-tree-<N>.pt and tree.json."""
import hashlib
import json
import sys
from pathlib import Path

import torch

from models.tt_dit.pipelines.minimax_h3 import packing_ref2va
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm

out = Path(sys.argv[1])
lengths = [int(n) for n in sys.argv[2].split(",")]
SEED, FRAMES, LH, LW, AUDIO, PATCH = 44, 72, 48, 84, 405, (1, 2, 2)
out.mkdir(parents=True, exist_ok=True)


def sha(x):
    return hashlib.sha256(x.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


record = dict(layouts={})
for n in lengths:
    references = [
        packing_ref2va.MiniMaxH3PreparedReference(kind="image", anchor=anchor, num_latent_frames=1, latent_height=LH,
                                                  latent_width=LW)
        for anchor in ("first", "last")
    ]
    packed = packing_ref2va.build_ref2va_packed_sequence(torch.zeros(n, dtype=torch.long), references, FRAMES, LH, LW,
                                                         AUDIO, PATCH)
    torch.save(dict(position_ids=packed.position_ids, token_tags=packed.token_tags,
                    video_indices=packed.video_indices, audio_indices=packed.audio_indices), out / f"layout-tree-{n}.pt")
    record["layouts"][n] = dict(rows=int(packed.sequence_length), condition_rows=int(packed.num_condition_video_rows),
                                sha256=hashlib.sha256(packed.position_ids.double().numpy().tobytes()).hexdigest()[:16])

channels = 48  # 96 a row over the (1, 2, 2) patch: 24 would give 96 too; read from the arm's rows below
arm = json.loads(Path("/home/smarton/fasth3/data/t1524/lxr-fl/arm.json").read_text())["noise"][0]
channels = arm["video_rows"][1] // (PATCH[0] * PATCH[1] * PATCH[2])
video, audio = pm.draw_request_latents(
    torch.Generator().manual_seed(SEED), condition_latent_shapes=(), latent_channels=channels,
    num_latent_frames=FRAMES, latent_height=LH, latent_width=LW, num_audio_latents=AUDIO,
    audio_latent_channels=int(sys.argv[3]) if len(sys.argv) > 3 else 64, patch_size=PATCH)[-2:]
condition = torch.cat([
    pm.keyframe_condition_noise(((1, LH, LW),), channels, PATCH, generator=torch.Generator().manual_seed(SEED + off))
    for off in (1000003, 2000003)])
record["noise"] = dict(video_sha=sha(video), audio_sha=sha(audio), condition_sha=sha(condition),
                       video_rows=list(video.shape), audio_rows=list(audio.shape), condition_rows=list(condition.shape),
                       arm={k: arm.get(k) for k in ("video_sha", "audio_sha", "condition_sha")})
(out / "tree.json").write_text(json.dumps(record, indent=1) + "\n")
print(json.dumps(record))
