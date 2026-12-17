# Task 2005: chip time of the small decode ops, ErosMax two-pass 10 s 1344x768 (blx04, 2026-12-16)

Answer: the small decode ops cost 0.065 s a clip of chip time; the part a fold could remove is 0.012-0.03 s, under the 0.05 s bar. No fold built.

Jobs (blx04 broker, 32 devices, chip clock 1350 MHz, 1-minute host load 49): job 234 (es10 + fl10 in one job), job 242 (es10 only, p3). Both decode the same 4934-op graph (243 x 1152 x 1344 frames; sha es10 edce9347902dfb3d, fl10 df4a93daab34e53f).
Capture: the ops-csv consumer lost frames (decodes make about 11 GB each in 1.2 s). Only the last decode of a job is caught (72% of the op ids on every device, 71-73% in every class: no class bias). Class totals are the class mean x its call count.

| es10 timed decode (job 242), full count | s a clip | calls |
|---|---|---|
| decoder convolutions/attention (matmul, fused matmul, SDPA, rmsnorms, qkv heads) | 1.07 | |
| all_gather (the decoder's own multi-device gather, outside the stitch ranges) | 0.0695 | 33 |
| small: stitch_row (slice .0110, concat .0086, add/sub/mul .0140) | 0.0336 | |
| small: stitch_column (slice .0067, concat .0058, add/sub/mul .0054) | 0.0179 | |
| small: read_canvas (clip .0049, permute .0039, mesh_partition .0015, clamp .0012, typecast .0009) | 0.0124 | |
| small: unpatchify | 0.0012 | 11 |
| small ops total | 0.0650 | |
| outside: mesh_partition .0013 + typecast .0010 | 0.0023 | |
| all classes at full count | 1.1334 | |

fl10 (job 234, same op graph): small 0.064 s, decoder 1.07 s, all classes 1.136 s, against 1.12 s profiled chip in task 1995's job 158.
Profiler overhead as its own bucket (job 242): profiled wall 1.210 s, chip span 1.123 s, so 0.088 s is not chip; the chip is busy 0.87 s of the 72% of ops seen (about 1.13 s at full count), idle gaps are the rest of the span.

What a fold could remove:
- Pure removals (clip, clamp, mesh_partition, typecast, unpatchify): 0.012 s (0.015 s on fl10).
- Slice and concat copies of the stitch if fused into the blend: up to 0.032 s more; the blend arithmetic (add/sub/multiply, 0.019 s) stays. Best case about 0.04 s; deleting every small op would still be only 0.065 s.
- Task 1812's clamp fold measured 0.000 s and skipping thrown frames 0.007 s: consistent.
So the fold sits under the 0.05 s bar on the measured ops; not built.

ab-check: stage bucket beside the earlier A/B: task 1995 (job 158): dispatch 0.548 s, wait for the chip 0.50-0.53 s, chip 1.12 s profiled; here the chip at full count is 1.133 s. Task 1812: small-op fold estimate 0.03-0.10 s: this measure puts the whole class at 0.065 s and the removable part under it. Task 851: device part 0.42-0.45 s on an older tree (different decode; not comparable). Gap reconciled: no contradiction.
gap: 10 s clip against 8.0 s: web default 13.63 s; this cut is 0.012-0.04 s, not taken; gap left unchanged (5.63 s).
Larger open item seen, not ordered: all_gather 0.0695 s a clip in the decode (decoder CCL, not a fold of small ops).
