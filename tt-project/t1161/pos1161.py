"""t1161: the packed-sequence layout of the c4 text clip, our port's packing.py against the authors' layout step.

Positions (t, h, w), modality tags, row indices and the rotary tables for 270 text tokens, 37 latent frames of 16x28
and 207 audio latents; and the timestep values the authors' forward 1 was given.

usage: pos1161.py <our packing.py>     run with the reference venv's python, -I
"""
import importlib.util
import sys
from pathlib import Path

import torch
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3RotaryPosEmbed
from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep

spec = importlib.util.spec_from_file_location("packing", sys.argv[1])
packing = importlib.util.module_from_spec(spec)
sys.modules["packing"] = packing
spec.loader.exec_module(packing)

D = Path("/home/smarton/fasth3/data/t1124")
state = torch.load(D / "ref-r3/text-state.pt", weights_only=False)["values"]
tags = state["text_token_tags"]
f0 = torch.load(D / "ref-r3/forward00.pt", weights_only=True)
audio = f0["xa"].reshape(-1, 32).shape[0] // 2
print(f"text tokens {tags.numel()}, audio latents {audio}, video rows {f0['x'].reshape(-1, 96).shape[0]}; "
      f"the authors' forward 1 timestep {f0['timestep'].flatten().tolist()} ({f0['timestep'].dtype})")
theirs = MiniMaxH3PrepareLayoutStep.build_packed_sequence(tags, 37, 16, 28, audio, (1, 2, 2), audio_channels=2, audio_tag=2, video_tag=0)
ours = packing.build_packed_sequence(tags, 37, 16, 28, audio, (1, 2, 2))
for name, a, b in (("position_ids", ours.position_ids, theirs[0]), ("token_tags", ours.token_tags, theirs[1]),
                   ("video_indices", ours.video_indices, theirs[2]), ("audio_indices", ours.audio_indices, theirs[3]),
                   ("text_indices", ours.text_indices, theirs[4])):
    print(f"{name}: {tuple(a.shape)} {a.dtype}, equal {torch.equal(a, b)}")
cos, sin = packing.build_rope_tables(ours.position_ids, rope_freq_dim=16, rope_theta=10000.0)
rcos, rsin = MiniMaxH3RotaryPosEmbed(16, 10000.0)(theirs[0])
print(f"rotary tables: {tuple(cos.shape)}, cos equal {torch.equal(cos, rcos)}, sin equal {torch.equal(sin, rsin)}")
