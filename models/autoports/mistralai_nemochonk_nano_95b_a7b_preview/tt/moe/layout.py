"""Routed-expert weight layout on device (decode and prefill read the same bytes), and its host conversion.

Per chip c (TP=4) every routed expert e keeps the hidden slice [1024c, 1024c+1024) of its 4096 hidden units:
  W1_e[slice, :]  [1024 hidden, 768 latent]   (checkpoint [out, in] orientation, used with in1 transpose)
  W2_e[:, slice]  [768 latent, 1024 hidden]   (checkpoint [out, in] orientation, used with in1 transpose)
Tiles are stored [N, K] (rows = outputs, cols = inputs), so a bfp8_b face row (16 consecutive K values) lies inside one
MXFP4 32-value scale block: bfp8_b holds e2m1 x e8m0 exactly.

Chip-local hidden tile h (0..31, 32 hidden units) is one "unit" of 48 tiles, in this order:
  24 w1 tiles  W1[h-rows, k-tile 0..23]       (out = hidden tile h, k = latent tiles)
  24 w2 tiles  W2[n-tile 0..23, h-cols]        (out = latent tiles, k = hidden tile h)
so a core that owns hidden tile h computes a_h = act(x @ W1_h^T) [32] and its partial y += a_h @ W2_h^T [768] with no
data from other cores. DRAM bank b (0..7) holds hidden tiles 4b..4b+3 of every expert, expert-major:

  bank b, expert e:  offset = base + e * EXPERT_STRIDE,   EXPERT_STRIDE = 4 units * 48 tiles * tile_bytes
                     unit j (hidden tile 4b+j) at + j * UNIT_BYTES, tile i of the unit at + i * tile_bytes

On device this is one DRAM-interleaved ROW_MAJOR uint32 tensor per layer, shape [512 * 8, EXPERT_STRIDE / 4]: row
r = e*8 + b is page r, which interleaving puts in bank r % 8 = b at page offset r // 8 = e, i.e. exactly
base + e * EXPERT_STRIDE in bank b (pages are EXPERT_STRIDE bytes, a multiple of the 64 B DRAM alignment).
bfp8: tile 1088 B, unit 52,224 B, expert stride 208,896 B per bank, 855.6 MB per layer per chip (28 layers 23.96 GB).
bfp4: tile 576 B, unit 27,648 B, expert stride 110,592 B per bank, 453.0 MB per layer per chip.
"""
from __future__ import annotations

import os
import time

import torch

from . import bfp

E = 512
TOPK = 10
LATENT = 768
HIDDEN = 4096
TP = 4
HID_CHIP = HIDDEN // TP  # 1024
H_TILES = HID_CHIP // 32  # 32 hidden tiles per chip
K_TILES = LATENT // 32  # 24
BANKS = 8
UNITS_PER_BANK = H_TILES // BANKS  # 4
UNIT_TILES = 2 * K_TILES  # 48


def tile_bytes(fmt):
    return bfp.TILE_BYTES[fmt]


def unit_bytes(fmt):
    return UNIT_TILES * tile_bytes(fmt)


def expert_stride(fmt):
    return UNITS_PER_BANK * unit_bytes(fmt)


def layer_bytes(fmt):
    return E * BANKS * expert_stride(fmt)


def expert_units(w1: torch.Tensor, w2: torch.Tensor, chip: int) -> torch.Tensor:
    """fp32 tiles of one expert on one chip in layout order: [BANKS, UNITS_PER_BANK, 48, 32, 32].
    w1 [4096, 768], w2 [768, 4096] in checkpoint orientation."""
    sl = slice(chip * HID_CHIP, (chip + 1) * HID_CHIP)
    t1 = bfp.tilize(w1[sl, :])  # [32 h, 24 k, 32, 32]
    t2 = bfp.tilize(w2[:, sl]).transpose(0, 1)  # [32 h (k of w2), 24 n, 32, 32]
    u = torch.cat([t1, t2], dim=1)  # [32 h, 48, 32, 32]
    return u.reshape(BANKS, UNITS_PER_BANK, UNIT_TILES, 32, 32)


def cache_dir(fmt):
    from ..ckpt import CACHE

    return os.path.join(CACHE, f"moe_experts_{fmt}")


def cache_path(block_idx, chip, fmt):
    return os.path.join(cache_dir(fmt), f"b{block_idx:02d}_c{chip}.bin")


def convert_block(block, fmt="bfp8", batch=32, log=print):
    """Convert one MoE block's 512 experts into the 4 per-chip files (resumable per block: files are written to .tmp
    and renamed when complete)."""
    from .. import ckpt

    paths = [cache_path(block.idx, c, fmt) for c in range(TP)]
    if all(os.path.exists(p) for p in paths):
        return paths
    os.makedirs(cache_dir(fmt), exist_ok=True)
    pre = ckpt.sub(block, "ffn")
    t0 = time.time()
    outs = [open(p + ".tmp", "wb") for p in paths]
    try:
        for e0 in range(0, E, batch):
            es = range(e0, min(E, e0 + batch))
            w1s = [ckpt.mxfp4(f"{pre}experts.{e}.w1") for e in es]
            w2s = [ckpt.mxfp4(f"{pre}experts.{e}.w2") for e in es]
            for c in range(TP):
                tiles = torch.stack([expert_units(w1, w2, c) for w1, w2 in zip(w1s, w2s)])  # [n, 8, 4, 48, 32, 32]
                packed = bfp.pack_tiles(tiles.reshape(-1, 32, 32), fmt)  # tile order = (e, bank, unit, tile)
                outs[c].write(packed.reshape(-1).numpy().tobytes())
        for f in outs:
            f.flush()
            os.fsync(f.fileno())
    finally:
        for f in outs:
            f.close()
    for p in paths:
        assert os.path.getsize(p + ".tmp") == layer_bytes(fmt), p
        os.replace(p + ".tmp", p)
    log(f"block {block.idx} ({pre}) {fmt}: {time.time() - t0:.1f} s")
    return paths


def load_chip_rows(block_idx, chip, fmt="bfp8"):
    """The cached bytes of one (block, chip) as a uint32 [E*BANKS, EXPERT_STRIDE/4] tensor (row r = e*8 + b)."""
    import numpy as np

    from ..common import evict_page_cache

    path = cache_path(block_idx, chip, fmt)
    a = np.fromfile(path, dtype=np.uint32)
    evict_page_cache(path)  # read once per process (90 GB of experts): caching it only thrashed the host (common.py)
    return torch.from_numpy(a).view(E * BANKS, expert_stride(fmt) // 4)


def main():
    import argparse

    from .. import ckpt

    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", default="bfp8", choices=["bfp8", "bfp4"])
    ap.add_argument("--blocks", default="all", help="comma list of block indices, or all")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    moe = [b for b in ckpt.blocks() if b.ffn == "moe"]
    if a.blocks != "all":
        want = {int(x) for x in a.blocks.split(",")}
        moe = [b for b in moe if b.idx in want]
    for b in moe:
        convert_block(b, a.fmt, a.batch, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
