# Muse-Glimmer-1.5-30B on QB2: design and shared contracts

1×4 mesh (ring, 2 links per neighbour), TP=4. H = 6656 (208 tiles), FFN 19968, 32 Q heads / 2 KV heads × 128.
Per chip: 8 Q heads (chip c: heads 8c..8c+7), one KV head (chips 0,1: head 0; chips 2,3: head 1; K and V replicated on
the pair), FFN 4992 (156 tiles). All layers use paged KV with one shared page table (sliding layers read the window's
pages), so vLLM prefix caching works without extra state.

## Measured inputs (tests/probe, 2026-12-25)
- DRAM: 16 KB sequential bursts on NoC0, 1..3 readers per bank at the bank's column: 510 GB/s per chip (data checked,
  AICLK 1.35 GHz checked against the host clock). NoC1 alone 342; NoC1-heavy mixes 410-440. -> weights on NoC0 only.
- Matmul, 1 tile row × 8 columns accumulated in fp32 DEST (full sync), cycles per weight tile at 8 / 16 / 32 rows:
  LoFi 16.4 / 16.4 / 17.6, HiFi2 22.4 / 24.4 / 34.6, HiFi4 46.4 / 48.4 / 66.6 (bfp8 and bfp4 alike; the unpacker's
  ~16 is the lower limit). Relative error against fp64 with bfp8 weights: 1.9e-2 / 4.0e-3 / 3e-4; LoFi with bfp4: 4e-3.

## Weight streams (tt/layout.py) — shared by decode and prefill
26 stream cores (6656 = 26 × 8 tiles; 156 = 26 × 6). Each owns a stream: the tiles it multiplies, in the order it
consumes them. Per layer two DRAM tensors, WIDTH_SHARDED over the 8 banks, one tile wide per bank:
  A (attention): [QKVG: 208 K-tiles × 3 columns, streams 0..23 only] then [O: 32 K-tiles × 8 columns + 8 pad tiles]
  M (FFN):       [GATE 208 × 6] [UP 208 × 6] [DOWN 156 × 8]
Tile order inside a phase: K-major (k, then column). Unit: a GROUP of 24 tiles (no 3 / 6 / 8-column row of tiles
straddles a group). QKVG columns: 72 = q 32, g 32, k 4, v 4; stream s has columns 3s..3s+2.
Streams 0..23: contiguous in bank s % 8 at region s // 8. Streams 24, 25: group g in bank (s - 24) * 4 + g % 4, region 3,
row g // 4. Every bank holds the same number of bytes per layer.
Weights are stored as [K, N] = HF weight transposed; (1 + w) of input_layernorm is folded into q, k, v, g and of
pre_feedforward_layernorm into gate, up (constant inside a bfp block, so quantisation is unchanged); final norm's w into
the LM head. The 1/rms factor is applied after the matmul (a matmul is linear in it).
O and DOWN outputs are partial sums, all-reduced over the 4 chips.
LM head: chip c holds vocab ids [51200 c, 51200 (c + 1)): streams 0..23 64 tile columns, 24 and 25 32 each.

## KV cache — shared
A block = 128 tokens. Per layer one DRAM tensor over the 8 banks; physical block p: bank p % 8, row p // 8, 32 bfp8 tiles
(34816 B): tiles 0..15 = K in DIM-major order, tile d * 4 + j = dims [32 d, 32 d + 32) of tokens [32 j, 32 j + 32);
tiles 16..31 = V in token-major order, tile 16 + j * 4 + d. In every tile rows are tokens, columns dims (K is transposed
by the unpacker, so q @ K^T and e @ V both run as 4-column matmuls over contiguous tiles). K is stored after RMS norm (and RoPE on
the sliding layers), unscaled; Q carries the 3.87. Scores are bounded: |q·k|/sqrt(128) ≤ 3.87·sqrt(128) = 43.8, so
exp() fits fp32 without a max subtraction, and exp-sums and exp-weighted sums from any split of the tokens just add.
A token's row in a bfp8 tile is self-contained (one exponent byte + 16 mantissa bytes per face row): appending a token
copies bytes.

Determinism: a request's numbers may not depend on its slot, its physical blocks or the rest of the batch. Which core
handles a KV block, and the order partial sums are added in, depend only on the block's logical index.
