# Task 2041: bf8 Linear weights on the ErosMax web default

State 19:50 PST 2026-12-16. Step 1 (stop condition, from code and records, no device job) is done.
Result: the list is worth about 0.05 s a clip (0.20 s at most), under the 0.3 s bar. By the spec the task stops
here: no switch built, no cache, no device job, no clip opened, no pass lines written, nothing on the lane box.

Cell: ErosMax web default, first + last pictures, 10 s, 1344x768, 8 small + 3 full forwards LCM, device LCM step on.
As served (task 1998, lane yyz2-c21u08): 13.456 s a clip, denoising 11.546 s = 8 small x 0.657 s + 3 full
(2.355 with upscale, 1.921, 1.904). Target 8.0 s, gap 5.456 s.

## The Linears of a block (code, origin/ltx-rt 0f426385c2fe)

A block has four big Linears and one small one; there is no cross-attention and no per-block audio Linear.

| Linear | where | can take bf8 weights | why |
|---|---|---|---|
| to_qkv | attention_minimax_h3.py:210 (ColParallelLinear) | yes | plain all-gather matmul |
| ff1 (FF up, SwiGLU fused) | feedforward.py:145 (ColParallelLinear) | yes | `ff1_dtype` argument exists |
| ff2 (FF down) | feedforward.py:159 (RowParallelLinear) | yes | `ff2_dtype` argument exists; gate applied after the matmul |
| to_out | attention_minimax_h3.py:220 (ColParallelLinear) | no | its fused `residual + gate*out` epilogue asserts weight format == residual format (bf16); bf8 needs the epilogue un-fused (one more pass) |
| adaln_proj | transformer_block_minimax_h3.py:236 | no | float32 on the curve path, 0.55 ms a block |

Widest list: to_qkv, ff1, ff2 in every block.

## Their share of a forward (per-op rows on record, 10 s 1344x768, 9,216 rows a device)

| op | t697/NOTES.md:300-306 (10Eros, 50 blocks, all HiFi2, step 2.25 s) | t1675/FORWARD-GROUPS-1675.txt:22-27 (Flash, 47 blocks, forward 2.058 s) |
|---|---|---|
| to_qkv | 3.35 ms a call, 0.167 s (7.4 %) | 150.0 ms (7.3 %) |
| ff1 | 4.31 ms a call, 0.215 s (9.6 %); LoFi as served 3.39 ms (t765) | 202.5 ms (9.8 %) |
| ff2 | 1.98 ms a call, 0.099 s (4.4 %) | 92.8 ms (4.5 %) |
| list total | 0.48 s (21 %) | 445 ms (21.6 %) |
| to_out (stays bf16) | 2.56 ms a call, 0.128 s | 107.2 ms (5.2 %) |
| attention op | 1.524 s (68 %) | 1399.4 ms (68.0 %) |

As served FF up runs LoFi (about 0.17 s), so the list is about 0.42-0.45 s of a 1.92 s full forward.
No per-op profile of the small forward (0.657 s) is on record.

## What bf8 weights buy (measured records)

Source: the 8-bit work of tenstorrent/tt-metal PR 59880, branch origin/rouzbeh/h3-fp8-matmuls, file
models/tt_dit/models/MiniMaxH3_fp8.md (commit f0db9b47c721), sections 8.2, 8.3, 8.6-8.8; and t435/NOTES.md:44-52 (LTX).

- H3, 5 s 1344x768 (4,864 rows a device), weights only (`w8`): denoise 7.60 -> 7.57 s over 8 forwards, -0.4 %,
  inside the 1.5 % run-to-run spread. Per matmul: to_qkv 1.01x, ff1 0.99x, ff2 1.14x (slower), block 0.99x.
- LTX 8 + 3, weights only: denoise -0.3 % (6.26 -> 6.24 s).
- H3, 15 s (13,952 rows a device), weights only: to_qkv 8.44 -> 5.36 ms (0.64x), ff1 10.61 -> 7.26 (0.69x),
  ff2 0.89x, block 0.92x. Here bf16 to_qkv and ff1 cost 5.1x and 4.3x their 5 s time for 2.9x the rows; bf8
  weights bring them back to 3.2x and 3.0x.
- The cell's full forward has 9,216 rows a device. Its bf16 times on record (to_qkv 3.19-3.35 ms, ff1 4.31 ms)
  are what the 5 s times scale to by rows (3.16 and 4.62 ms) and at or under what the 15 s bf8 times scale to
  (3.54 and 4.80 ms): the excess that bf8 weights removed at 15 s is not there at 10 s.
- The small forward (0.657 s) is in the 5 s size class or under it.

Worth per clip:
- by the records as they stand: 0.4 % of 11.546 s = 0.05 s (8 small 0.02 s + 3 full 0.02 s), inside the noise;
- at most, if the full forwards took a share of the 15 s gain in proportion to rows (-3.2 % each):
  3 x 1.92 x 0.032 + 0.02 = 0.20 s.
Both are under 0.3 s.
- Only if the 10 s full forward behaved like the 15 s one (to_qkv 0.64x, ff1 0.69x, ff2 0.89x) would it be about
  0.39 s (0.124 s a full forward). The per-row times on record speak against it: bf16 to_qkv costs 0.34 us a row at
  5 s, 0.36 at 10 s and 0.61 at 15 s (bf8 weights at 15 s: 0.38); bf16 ff1 0.50, 0.47 and 0.76 (bf8 at 15 s: 0.52).
- Limit of this sizing: it is read across records of two trees (PR 59880's of 10-09, task 697's of 11-20) and two
  other clip lengths; no bf8-weight row exists at 10 s.

The fidelity entry adds nothing that can land: FF up is LoFi as served; to_qkv LoFi is task 1998's arm qkv
(saves 0.18 s, misses 8 lines); FF down does not move with LoFi (bound by its reduce-scatter, 1.02-1.10x).

Where 0.4-0.7 s came from (t1997/ANSWER.md:29, "untested"): it is the size of the whole 8-bit mode of PR 59880
(bf8 weights + bf8 activations + LoFi on every block matmul + un-fused to_out): -4.5 to -6 % of denoise at 5 s,
-10 % at 15 s, at video PSNR 20-24.5 dB against bf16 and 4-8 % error on the first forward's velocity. Its gain is
LoFi and activations, not weights, and FF up LoFi and attention LoFi are served already.

Picture side, for the record: weights only moved the 5 s clip to 28.5 dB / 22.2 dB video PSNR (two prompts) against
bf16, first-forward velocity error 4.3 %.

## Would the switch fit (off by default, today's path bit for bit when unset)

Yes, by code: the Linear classes take `dtype`, `ParallelFeedForward` takes `ff1_dtype` / `ff2_dtype`
(feedforward.py:106-112); the block would read one env name and pass bf8 to to_qkv, ff1, ff2; unset passes today's
arguments. The weight cache keys a leaf on every `Parameter.dtype` (utils/cache.py:123-130), so bf8 leaves get their
own files beside the bf16 ones. `MATH_FIDELITY` (layers/linear.py:23-29) leaves bf8 out on purpose (callers fall back
to HiFi2) and the block passes its own compute config at each call, so a bf8 entry there would change nothing as served. The program cache key of the all-gather matmul
already holds the compute config and dtype in this tree. A built form for an older tree is on
origin/rouzbeh/h3-fp8-matmuls (FAST_H3_FP8, FAST_H3_FP8_LINEARS, FAST_H3_FP8_BLOCKS).

## Not done, and why

Steps 2-7 (pass lines, switch, cache, device job, rows, pairs, 10-at-once seconds, landing): stopped by the spec's
stop condition. No data folder on the lane or the project host, no ledger entry, no broker job.
