# kz2c-mask.py <out.npz>: the plan of forward 4 of C2S mode full (job full1's request: fl2va + voice, 243 frames
# 1344x768, packed 78205 rows, rung 81920, sp 8) rebuilt on CPU with the tree's own functions and checked against the
# mask hash full1 logged. Run with PYTHONPATH=<tree>. Writes mask [S, 1, nb, S * nb] (test_t840_profile.py's
# `sol:<npz>` layout; the driver repeats it over the heads) and counts [S * nb] (the op's block_counts).
import sys

import numpy as np

from models.tt_dit.pipelines.minimax_h3.c2s_minimax_h3 import local_block_mask, local_mask_stats, local_radius
from models.tt_dit.pipelines.minimax_h3.vsa_geometry import build_vsa_geometry

WANT = "b1cce9564f6baa76edc0cb10dad7d5f0e9bc650d54d8c6f284f13eaaae89f84a"  # run-full1-1217-130803.log
GRID = (72, 24, 42)  # (t, h, w) tokens: 72 * 1008 video rows = 78205 - 5629 prefix rows; 18 x 6 x 11 = 1188 tiles
# Prefix rows 5629 in 91 tiles; the true split (text | pictures | voice | audio) is not logged. The mask depends only
# on the tile count (prefix tile i is slot i // sp of shard i % sp); the counts of the partial prefix tiles may differ.
SEG = (201, 2016, 970, 2442)
SP, RUNG = 8, 81920

g = build_vsa_geometry(SEG, GRID, sp_factor=SP, padded_len=RUNG)
r = local_radius(g.video_grid)
m = local_block_mask(g, r)
st = local_mask_stats(g, m)
keys = ("blocks", "real_blocks", "prefix_blocks", "video_tiles", "block_pairs_kept", "remote_blocks_needed")
print("radius", r, {k: st[k] for k in keys}, "hash matches full1:", st["mask_sha256"] == WANT)
assert st["mask_sha256"] == WANT, st["mask_sha256"]
nb = m.shape[0] // SP
np.savez(sys.argv[1], mask=m.reshape(SP, 1, nb, SP * nb).numpy(), counts=g.valid_counts.numpy().astype(np.int32))
print("wrote", sys.argv[1], "nb", nb, "kept share", round(float(m.float().mean()), 4))
