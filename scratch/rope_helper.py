"""Time and bit-compare the pipeline's _rope_tables against the per-row pair, at the split recipe's rungs."""
import sys
import time

import torch

from models.tt_dit.pipelines.minimax_h3 import packing
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm

F, THETA, HEAD = int(sys.argv[1]) if len(sys.argv) > 1 else 16, 10000.0, 128


def pos(tokens, rung, frames=243, h=768, w=1344):
    layout = packing.build_packed_sequence(
        torch.ones(tokens, dtype=torch.long),
        packing.video_latent_num_frames(frames),
        h // 16,
        w // 16,
        packing.audio_latent_num_frames(frames),
        (1, 2, 2),
        (),
    )
    p = layout.position_ids
    return torch.cat([p, p.new_zeros(rung - len(p), 3)])


for tokens, rung, size in (
    (40, 79872, (768, 1344)),
    (41, 79872, (768, 1344)),
    (333, 79872, (768, 1344)),
    (57, 36864, (512, 896)),
):
    p = pos(tokens, rung, h=size[0], w=size[1])
    ref_s, new_s = [], []
    for _ in range(5):
        t = time.perf_counter()
        want = pm.prepare_rope_tables(*pm.build_rope_tables(p, rope_freq_dim=F, rope_theta=THETA), HEAD)
        ref_s.append(time.perf_counter() - t)
        t = time.perf_counter()
        got = pm._rope_tables(p, rope_freq_dim=F, rope_theta=THETA, head_dim=HEAD)
        new_s.append(time.perf_counter() - t)
    same = all(torch.equal(a.view(torch.int32), b.view(torch.int32)) for a, b in zip(got, want))
    print(
        f"tokens {tokens} rung {rung} F {F}: per-row {min(ref_s):.4f} s, distinct {min(new_s):.4f} s, bit-equal {same}"
    )
