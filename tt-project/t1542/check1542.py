#!/usr/bin/env python3
"""check1542.py <dir with layout-tree-<N>.pt> <N,N,...> <arm.json>: with the authors' code and no model, what
ref1542.py feeds the transformer against our tree (tree1542.py): the position ids of the authors' layout step after
anchor1542's rewrite equal our tree's by tensor, and the start noise by seed has the device arm's sha256."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import anchor1542  # noqa: E402
from diffusers.modular_pipelines.minimax_h3 import before_denoise as bd  # noqa: E402

where, lengths, arm = Path(sys.argv[1]), [int(n) for n in sys.argv[2].split(",")], sys.argv[3]
SEED, C, FRAMES, LH, LW, AUDIO, PATCH, ACH = 44, 24, 72, 48, 84, 405, (1, 2, 2), 2
build = bd.MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence
record = dict(layouts={})
for n in lengths:
    references = [SimpleNamespace(kind="image"), SimpleNamespace(kind="image")]
    conditions = [torch.zeros(1, C, 1, LH, LW), torch.zeros(1, C, 1, LH, LW)]
    made = build(torch.zeros(n, dtype=torch.long), references, conditions, [], FRAMES, LH, LW, AUDIO, PATCH,
                 ACH, 1, 2)
    position_ids, token_tags, video_indices, audio_indices, _, picture_rows, audio_rows = made
    theirs = position_ids.clone()
    note = anchor1542.anchor_position_ids(bd, position_ids, num_text=n, picture_rows=int(picture_rows),
                                          reference_audio_rows=int(audio_rows), num_latent_frames=FRAMES,
                                          latent_height=LH, latent_width=LW, num_audio_latents=AUDIO, patch_size=PATCH,
                                          audio_channels=ACH)
    note["equals_tree"] = anchor1542.check_against_tree(str(where / f"layout-tree-{n}.pt"), position_ids,
                                                         video_indices, audio_indices)
    note["rows_changed_from_authors"] = int((theirs != position_ids).any(dim=-1).sum())
    record["layouts"][n] = note

noise = anchor1542.OurNoise(SEED)
draws = []
for name, shape in (("condition-first", (1, C, 1, LH, LW)), ("condition-last", (1, C, 1, LH, LW)),
                    ("video", (1, C, FRAMES, LH, LW)), ("audio", (AUDIO * ACH, 32))):
    draws.append(noise.draw(name, shape))
got = anchor1542.noise_rows_sha(bd, draws, PATCH)
want = json.loads(Path(arm).read_text())["noise"][0]
record["noise"] = dict(got=got, equals_device_arm=all(got[k] == want[k] for k in ("video_sha", "audio_sha",
                                                                                 "condition_sha")))
(where / "check.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
print(json.dumps(record, default=str))
if not record["noise"]["equals_device_arm"]:
    raise SystemExit("noise differs from the device arm")
