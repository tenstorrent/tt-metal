# Engram tables: compressibility study (read-only, 2026-12-01; owner question: LZ4 + real-time decompress?)

Samples: 6.3M rows per table (3.2 GB), CPU capped (cores 56-63, nice 19). Scripts / data: the overseer session's scratchpad
(engram_study/), not kept.

## Tables
- Two tables (engram layers 1 and 14): checkpoint `layers.{1,14}.engram.embed.weight` [~384M, 256] F8_E4M3 + `.scale`
  [N, 8] F8_E8M0 (264 B a row, 202.8 GB both). In RAM today: bfp8 rows, 272 B (16 shared exponents + 256 bytes),
  104.4 GB a layer, 208.9 GB both (tt/engram.py:126, tt/engram_bfp8.py:141; already lossy vs fp8, tt/settings.py:1041).
- Indexing: 24 sub-tables (n-gram 2/3/4 x 8 heads), prime sizes ~16M; row = multiply-XOR hash mod prime
  (reference/ngram.py:83-156): every token reads 24 hash-random rows. 8192-token chunk: 196,608 rows a layer (53.5 MB).
- Gather today: C++ copy into tile layout (tt/csrc/engram_host.cpp:237-266), 24 threads; 4.0-4.9 ms gather + 0.6-1.2 ms
  hash a layer in the model; layer 1's job exposed 1.8-4 ms a chunk (HP.1, EH.1).

## Entropy
- Gaussian-like rows, own scale per row; no duplicate / zero rows in 12.6M sampled; not low-rank (50 / 90 / 99 % energy in
  117 / 227 / 253 of 256 components).
- fp8 bytes: 6.55 bits / byte (bound 1.22x); bfp8 rows: bound 1.36x. Redundancy only in the exponent field (2.6 of 4 bits)
  and the scales / shared exponents (~1 bit of 8). Context gains < 0.07 bit / byte.

## Codecs (8 MB contiguous pieces, 1 core)
| codec | fp8 ratio | bfp8 ratio | decompress |
|---|---|---|---|
| LZ4 / LZ4 HC | 0.996 / 0.997 | 1.020 / 1.036 | 9-13 GB/s |
| zstd 1..9 | 1.206 | 1.31-1.32 | 1.36 GB/s |
| shuffle + LZ4 | 1.00 | 1.00 | - |
| entropy bound | 1.222 | 1.36 | - |

## Real time (random rows: every row pays its whole block)
| block | decompressed / layer / chunk | zstd ratio | ms on 24 threads |
|---|---|---|---|
| 4 KB | 805 MB | 1.27 | ~47 |
| 16 KB | 3.2 GB | 1.30 | ~134 |
| 64 KB | 12.9 GB | 1.31 | ~420 |
Only fits: fixed 212 B slots a row (two static Huffman tables, 4 streams, 3 B header; overflow 4e-5 to a side table):
1.283x lossless vs today's bfp8 bytes (0 mismatches), 209 -> 163 GB (-46 GB), decode 500 ns / row / thread = ~4 ms a
layer on 24 threads (+2-4 ms wall a chunk on layer 1's critical path; a faster decoder est. 2-3x better, unbuilt).

## Verdict
- LZ4 / zstd as asked: no (LZ4 saves nothing; block zstd decompresses 15-240x the needed bytes).
- Host compression, if wanted: the 212 B Huffman slots (-46 GB, lossless, +2-4 ms wall a chunk, new C++ codec).
- Bigger levers: (1) ENGRAM_DEVICE=on (P.87: bit-identical, faster) WITHOUT building the host tables: today tt/model.py
  :1241-1243 builds them regardless; skipping (or ENGRAM_TABLE=mmap) frees ~209 GB host RAM; cost 6.6 GB DRAM a chip +
  ~6 min upload at load (the owner's 2026-11-19 trade); (2) bfp4 rows: ~-100 GB, lossy, needs the accuracy ladder;
  (3) 2-bit shared-exponent deltas: -8 GB, ~free, lossless.
