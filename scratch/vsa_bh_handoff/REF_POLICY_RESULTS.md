# Dense vs VSA attention, one MiniMaxH3Attention layer, WH 4x8 fsdp, traced replay median (ms) — 2026-12-01
Branch jameslee/vsa_wh_fixes (4bd9eb56717a, unpushed). Test: test_scratch_vsa_ref_policy.py (copy here). Log: ref_policy.log.
work = estimated kept (q,k) pairs / dense (host estimate from geometry flags + shared top-k, not measured).

| case | rung dense/VSA | dense_own | dense@VSA rung | vsa_main (work) | vsa_ref trained (work) | prepass | sparse op | rest |
|---|---|---|---|---|---|---|---|---|
| uc6_15s | 240640/240640 | 932.5 | 934.1 | 1225.1 (0.80) | 828.0 (0.29) | 20.2 | 1092.1 | 112.7 |
| uc7_15s | 204544/204544 | 630.9 | 631.9 | 816.1 (0.66) | 421.3 (0.20) | 12.3 | 707.8 | 96.1 |
| uc5_15s | 173824/204544 | 469.5 | 609.1 | 786.6 (0.63) | 443.4 (0.23) | 12.3 | 678.1 | 96.2 |
| uc4_15s | 147712/147712 | 323.7 | 324.0 | 311.6 (0.34) | 182.6 (0.17) | 8.5 | 262.5 | 40.6 |
| uc5_10s | 147712/147712 | 334.2 | 334.8 | 451.5 (0.73) | 302.6 (0.30) | 8.5 | 402.3 | 40.7 |
rest = vsa_main - prepass - sparse op (QKV, norms, RoPE, gate, to_out).

## UC6 15 s kernels only (test_scratch_vsa_uc6_kernels.py, uc6_kernels.log), rung 240640, 30080 rows/dev, traced median ms
kept_block_frac is MEASURED from the block mask read back from all 32 devices.
| variant | op ms | kept block frac |
|---|---|---|
| dense ring q256/k512 (module default) | 832.6 | 1 |
| dense ring q128/k512 | 1247.2 | 1 |
| dense ring q64/k512 | 2402.9 | 1 |
| sparse, main policy s0.9 | 1092.1 | 0.810 |
| sparse, ref videos sparse s0.9 | 695.4 | 0.294 |
| sparse, nothing exempt s0.9 | 559.0 | 0.100 |
| sparse, nothing exempt s0.99 | 445.0 | 0.010 |
| sparse s0.0 (keep all) | routing L1 overflow (1.50 MB > 1.3 MB), not run | |
Fit: ~437 ms floor + ~809 ms per unit kept fraction. Floor = 53 % of dense.

## 2026-12-01: origin of the sparse op's fixed floor (UC6 15 s)

Floor sweep (test_scratch_vsa_floor.py, nothing exempt, op ms):
| rows/dev | k | s0.99 | s0.999 | K/V all-gather alone |
|---|---|---|---|---|
| 8160 | 256 | 22.0 | 21.0 | 6.5 |
| 13312 | 256 | 48.2 | 44.8 | 10.4 |
| 18464 | 320 | 97.3 | 88.7 | 14.3 |
| 25568 | 448 | 253.6 | 226.2 | 19.6 |
| 30080 | 512 | 446.7 | 395.2 | 23.1 |
Floor is not kept work (10x fewer blocks -> -12%) and not the all-gather (23 ms).

Forced passes at UC6 s0.99 (q_blocks_per_pass; ~105 Q blocks per core): default 445, qbpp8 445, qbpp6 445, qbpp4 633,
qbpp2 1169 -> ~77 ms + 20.6 ms per pass; default = 6 slots = 18 passes. Each pass re-streams every K/V piece of the
ring (~480 pieces x 256 KB per head group).

Sum-zone device profile (TT_METAL_PROFILER_SUM, patch sum_zones_profiling.patch, reverted; one trace replay, 32 devices):
| core role | cores | kernel ms (median / max) | reader |
|---|---|---|---|
| group producer | 448 | 349 / 439 | DRAM fetch of K/V 173 ms; credit wait 0.3 ms; rest mcast + flush |
| group consumer | 1152 | 353 / 439 | waiting for the producer's multicast 309 ms; CB backpressure 0 |
| own read (no group) | 416 | 143 / 177 | - |
Compute is busy ~100-160 ms per core in steps (math thread) at 1 % kept; it never stalls the producer.

Conclusion: the floor is K/V delivery: 18 passes x every piece through one serialized producer per head group (fetch
256 KB -> barrier -> wait credits -> multicast -> flush, no overlap between pieces), ~43 us per piece. Passes are many
because at k512 the K and V CBs (2-3 pieces deep, 512-768 KB; estimated, not logged) leave L1 for only 6 resident Q blocks per core. That is also why the
floor grows faster than rows^2 (passes ~ rows x k, bytes per piece ~ k). Second floor: compute steps ~100-160 ms.

Core layout (device 0, UC6): factory numbers the 7x9 SDPA grid row-major, gives each core 104-105 Q blocks of the flat
head-major list; a head = 3-4 consecutive cores (producer = lowest index); 13 cores straddle two heads and read their own
K/V. Rules reproduce the profiled role of all 63 cores. Group finish times: the 5 groups that wrap onto a second row
(heads 1, 4, 12, 6, 9) finish at 439/417/396/355/354 ms vs 292-353 ms for single-row groups (one device, one run: a lead).

End-to-end placement of the floor (UC6 15 s, 8 forwards x 50 layers): dense 510.8 s (steady 55.3 s/step), VSA main
607.2 s (68.2 s/step; Nov 25 campaign). Modeled from layer numbers x 50: sparse op fixed cost 22.4 s/step, 179 s per
request (> the 96 s VSA loses by); without it VSA main would be ~428 s (-16% vs dense). Model predicts +14.6 s/step vs
measured +12.9 s/step.
