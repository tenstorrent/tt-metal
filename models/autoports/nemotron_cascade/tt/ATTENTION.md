# Cascade attention measurements

All times UTC, 26 December 2026. The parent report accounts for token costs and shared wall clock. Device work used committed snapshots from `job.py`. Some waiting intervals overlap evaluation harness preparation.

## Decode

The layer uses one 100-worker program with distributed RMSNorm, QKV projections, paged append, causal SDPA, output projection and TP sum. Eight query heads on each rank share one 128-wide KV head. Store K,V in BF16 for 512 bytes per position on each rank. Thus cached KV alone takes at least 32.768 µs at 32,768 tokens, 131.072 µs at 131,072 and 1048.576 µs at 1,048,576. Replication across pairs permits a local attention traversal. The one-rank synthetic test excludes the distributed projection reduction, compares all ranks independently, permutes physical pages, poisons uninitialized rows with NaNs and checks the appended KV rows exactly.

| Item | Estimate h | Wall h | Outcome |
|---|---:|---:|---|
| Design and implement mixer and harness | 0.40 | 0.108 | 01:43:35–01:50:04, 0d0f9ac2ff2 and 6dd5c4640e8. |
| Descriptor and dispatch buffer | 0.10 | 0.085 | 01:50:04–01:55:10. Set unpack modes as a descriptor property. Reserve 160 KiB extra dispatch space after 1,488-byte shortfall. 96b60aae0af passed first two tokens. |
| FP32 RMSNorm | 0.08 | 0.035 | 01:55:10–01:57:17. Isolated drift by rounding sums and reciprocal on CPU. Layer 19 branch relative L2 0.038204 at ecc2a8f9246, 0.018495 at cac6c756c7c. |
| NoC tree and long position tests | 0.15 | 0.215 | 01:57:17–02:10:13, including queue. The 8,192 position hung at the peer read barrier, logical column 6 waiting for 7. Query mesh coordinates in bed9b79e22f. Measured translated NoC0 x equal 1–7, 10–12, y equal 2–11. |

At f7c125c738a all six checkpoint deltas passed at 128 positions. Relative L2 by layer 5/12/19/26/33/42 was 0.005819/0.017431/0.018495/0.007157/0.007052/0.008262. Shuffled synthetic B1 position 32,768 relative L2 0.001717, PCC 0.99999857. Last valid position 1,048,575 relative L2 0.001762. Worst across 11 positions 0.001821. At b917cb4ec5d B16 passed staggered positions through 65,535. Relative L2 at maximum position 32,768 was 0.001750, PCC 0.99999815.

## Prefill mixer

A writer stripes aligned cache appends or scatters half rows at unaligned offsets. A mesh-local barrier publishes completion before workers stream pages. K,V are read once for a query tile and a group of up to four heads. Retaining FP32 max, denominator and output avoids intermediate score and state rounding. Each traversal skips wholly future pages. Query groups at opposite ends of the sequence pair up to balance causal work. The FPU floor for length T at prefix S uses 4096 × (S × T + T × (T+1) / 2) useful FLOPs per rank. The 100-worker HiFi4 grid at 1350 MHz provides 138.24 TFLOP/s. The read floor accounts for this schedule's repeated KV page reads at 512 GB/s. Each group of H heads for query tile r, indexed from one, reads ceil((S+32r)/128) × 65536 bytes. Projection and TP costs are separate.

| Prefix | Length | H | FPU µs | KV read µs |
|---:|---:|---:|---:|---:|
| 0 | 128 | 1 | 0.24 | 4.10 |
| 0 | 1536 | 2 | 34.98 | 159.74 |
| 0 | 4096 | 4 | 248.61 | 540.67 |
| 32768 | 4096 | 4 | 4225.43 | 8929.28 |

Initial implementation and tests estimated 0.45 h, actual 02:07:53–02:15:03 (0.119 h). 073db3b0545 failed JIT after the shared fabric acquired a BATCH_SIZE dependency. Specifying a full 32-row tile in 7258260c05b fixed it. The synthetic suite then passed at 26ab627b79b, but the CPU projection used BF16 weights with FP32 activations. Casting the checkpoint matrices in the test fixed that. All cases passed on 94bf0981630. Trace medians of three rounds of three launches at the four floor points above were 57.41, 616.71, 2745.11 and 40841.66 µs respectively. The long case samples 434 uniformly spaced query rows for a relative L2 of 0.001770. An unaligned start at 127 with 129 tokens and a start of 3141 with 31 tokens also passed. All checks verify exact cache writes and compare finite attention results to FP32 SDPA. With BF16 QKV from checkpoint projections and FP32 output projection and TP sum on CPU, layer 5/12/19/26/33/42 residual delta relative L2 was 0.003323/0.010109/0.008566/0.004804/0.004968/0.006291. Worst post-residual error was 0.005044.

To support a single captured prompt tile, d8fbc8028b7 takes a valid length in metadata[0,2] when the live count is between one and 31. Estimated 0.06 h, actual 02:19:52–02:23:15 (0.056 h with queue). 1825ec5a843 passed all distinct tail lengths tested (1, 2, 3, 7, 15, 16, 17, 31) plus a full 32-row tile, T128 and checkpoint layers 5 and 19. These include starts and ends crossing page and tile boundaries.

## Stage work

Explicitly handle an append at exactly 1,048,576 cached tokens in the benchmark build only. The reader caps the DRAM table to its normal 32,768 bytes and synthesizes one private page index per user into spare space within CB30. This keeps the full shared read-only prefix intact. All users read their complete KV histories. The ordinary server stops at the configured maximum length.

The profiler uses traced pairs of site 0 and 1 and reports median elapsed time in µs for five runs of ten trace launches, including output projection and TP. Writer cycle counts are separately sampled on the first 84 workers. B16 has a shared read-only prefix at 131,072 and 1,048,576, plus independent last pages. The 1,048,576 B1 case also uses a private last page. Context zero is a separate probe.

| Context | B1 µs | B1 mixer cycles | B16 µs | B16 mixer cycles |
|---:|---:|---:|---:|---:|
| 0 | 148.765 | 53,496 | 654.895 | 515,822 |
| 4,096 | 211.352 | 126,036 | 797.207 | 652,260 |
| 32,768 | 291.278 | 210,347 | 1,818.882 | 2,005,604 |
| 131,072 | 564.422 | 557,646 | 5,690.421 | 7,090,634 |
| 1,048,576 | 2,953.291 | 3,692,617 | 42,375.878 | 55,675,080 |

Profiling and full cache support estimated 0.2 h, actual 02:15:18–02:23:48 (0.142 h including queue). d4f23cf26ea imported a collective pool before its commit landed. After the shared import was resolved, 1821269a0b7 established the first B1 baseline. The table above uses d8fbc8028b7 B1 and 5554661e1f2 B16. This is a synthetic timing test. The separate shuffled page tests verify arithmetic and exact append.

The B1 32,768 case traverses at most five 128-token pages per worker followed by up to six tree levels. Copying six FP32 tiles back to a fixed state bank on each transition costs up to 270,336 bytes of writes plus as many reads on the critical path. At 32 bytes/cycle per direction that alone is around 6 µs at 1350 MHz, with repeated CB waits and handshakes expected to bring potential savings to 10–20 µs. The alternating-bank implementation predicts the child state from its page and merge counts. Host enumeration verified every child for 1–8193 pages and batches 1–16. The first commit attempt hit a temporary git index lock. The normal commit succeeded when it cleared.

Alternating bank estimate 0.1 h. Implementation 02:18:44–02:24:31 (0.096 h) overlapped full cache profiling. Verification ended 02:34:42 after queued jobs. d960d52aa06 retained accurate short attention and exact cache writes with all six checkpoint layers (ffbc7c94080) and B16 synthetic mixed positions (2969c9ae5ad). At 32,768 the B1 sampled mixer improved from 210,347 to 205,712 cycles (3.43 µs), less than expected. The full layer including concurrent projection changes improved to 270.129 µs. B16 sampled mixer at this position was nearly unchanged at 2,011,527 cycles. At 1,048,576 the B1 and B16 whole layers took 2,926 and 41,988 µs.

To make the arithmetic identical across batch sizes, use the same reduction tree with up to 96 logical leaves. A physical core can reduce a power-of-two subtree locally, storing one pending left child at each of four levels. Host enumeration compared the entire reduction order and active bank mapping over 8193 page counts and every supported batch. Moving from 64 to 96 workers cuts the maximum pages per worker from five to three at B1 32,768, potentially saving two 14 µs page traversals at a cost of one extra tree level (about 10 µs). ff5a1b12012 passed all six real layers and 16 B16 synthetic positions from 0 to 65,535. Every first row matched solo bit for bit. Estimate 0.2 h, design and implementation 02:20:00–02:30:42 (0.178 h overlapping the prefill sweep), first verification ended 02:35:11.

Before changing output transfer, the B1 Q-head broadcasts occupied about 22,250 cycles and the interval including the final barrier was over 400,000 cycles in the B16 position-zero probe. Each of 84 output workers needs 2,048 bytes per row. Per source the 172,032-byte transfer thus takes at least 5,376 cycles at 32 bytes/cycle, excluding NoC headers, issue overhead and contention. Direct consumer reads should recover order 10 µs at B1 and 200 µs at B16. The producer retains each output state through the closing barrier.

## Long prefill probe

With a single physically populated, shuffled 1,048,576-token cache on each chip, d88d2d81a38 yielded the following median µs per rank-local program including append, equivalent to the wall time for the four simultaneous ranks. Median of three individual trace replays. Four query rows spanning each chunk were checked against dense FP32 SDPA. Worst relative L2 0.00183 and exact agreement across replicated ranks. Estimated 0.17 h, preparation 02:27:25–02:29:34 (0.036 h), run 02:33:25–02:34:00 (0.010 h).

| Chunk | Prefix 131,072 | Final chunk ending at 1,048,576 |
|---:|---:|---:|
| 32 | 13,555 | 107,884 |
| 128 | 13,578 | 108,013 |
| 512 | 51,948 | 413,776 |
| 1024 | 87,386 | 696,766 |
| 2048 | 97,070 | 774,578 |
| 4096 | 155,159 | 1,216,703 |

A 32-token tile has eight independent heads. Splitting each traversal among twelve workers uses 96 cores and still reads 8 × 512 MiB at the end of a full prompt, a nominal 8.39 ms floor. The measured 107.88 ms with eight workers suggests a 15–25 ms target allowing for DRAM saturation and state exchange. The first valid key for the earliest query must be available to each stripe. Cap the stripe count by this query's visible pages to avoid a local softmax of all negative infinities. Four query tiles at length 128 have 32 independently parallel heads and can use three stripes each.


f4182fbdcfd cut T32 to 2,715.35 µs and 20,994.12 µs at the same two prefixes. T128 measured 10,484.45 µs and 83,280.82 µs. All synthetic cases, including unaligned starts, and checkpoint cases passed, with worst long sample relative L2 0.001794. Estimated 0.25 h, actual 02:27:50–02:32:05 (0.071 h), queued test 02:44:11–02:44:31.

For T4096 at a long prefix the H4 schedule gives 256 tasks on 100 cores in three waves. The last wave has 56 tasks. A worker on the critical path computes 12 query-head tiles. Use all 110 cores and groups of five query-head tiles. This gives 205 tasks in two waves and 10 query-head tiles on the longest path. Since groups can span two neighboring query tiles, compute the causal mask for each tile and clip trailing writes. The upper bound on KV reads in the final chunk falls from 268.4 to 215.0 ms at 512 GB/s. Expect 12–17% lower mixer time for long prefixes. afe87a25b4c estimate 0.17 h, actual 02:42:15–02:46:14 (0.066 h).

For T128 use four heads per traversal and twelve workers per query group when enough visible keys exist. This gives eight independent query groups instead of 32, reducing the read floor at the end of a 1M prompt from 33.55 to 8.39 ms. Grouping means each worker still processes the same number of query-head tiles at long prefixes. Estimated target 40 ms, with a possible penalty at short prefixes from reduced parallelism. d6abb321ef4 estimate 0.1 h, actual 02:46:14–02:47:09 (0.015 h).

## Decode reductions and transfer

64baacd2596 and 93f5dc614ae validated all six real checkpoint layers and a complete positional sweep including every one of the 16 rows against its solo counterpart at 0, 896, 4,096 and 32,768. All outputs matched solo bit for bit. Median traced µs by batch and context include the projections and TP. The transfer experiment is isolated by the writer's markers after reduction and before the output projection.

| Context | 64baacd2596 B1 | 93f5dc614ae B1 | 64baacd2596 B16 | 93f5dc614ae B16 |
|---:|---:|---:|---:|---:|
| 0 | 139.993 | 167.308 | 534.718 | 230.277 |
| 4,096 | 200.065 | 227.488 | 706.465 | 425.146 |
| 32,768 | 262.433 | 290.711 | 1,706.948 | 1,659.256 |
| 131,072 | 520.164 | 546.561 | 5,581.187 | 5,576.689 |
| 1,048,576 | 2,851.944 | 2,875.674 | 41,990.178 | 42,029.110 |

At B16 position zero, independent reads recovered 304.44 µs, above the estimated 200 µs. At B1 the sender bottleneck cost 27.3 µs instead of saving 10 µs. The measured final transfer and barrier interval grew from ~23,080 cycles to ~61,020. Keep independent reads for batched groups. Estimate 0.12 h, implementation including every-row test 02:33:49–02:35:55 (0.035 h), runs 02:45:37 and 02:46:42.

At B1 test a compact broadcast. Each sender has eight contiguous rows of 32 bytes per half-tile. Replacing 64 independent 32-byte transfers by eight 256-byte transfers cuts header and instruction pressure. A local transpose plus one more barrier should take about 5,000–8,000 cycles compared to the previous 23,080. 796ff14e0be estimate 0.1 h, implementation 02:47:09–02:48:03 (0.015 h).

A child merge costs about 11,000 cycles on an unblocked level. Keeping both children and both FP32 scale factors in four DEST tiles, working only on the upper two faces and packing each output once saves five intermediate packs and reloads per level. Estimate 6,000–9,000 cycles per level for a B1 gain of 15–30 µs across seven levels. 8adff8f53a7 estimate 0.12 h, implementation 02:48:03–02:48:26 (0.006 h).

796ff14e0be at 02:56:49 passed all six checkpoint deltas and all 16 synthetic rows at the four positions. The compact solo broadcast and local transpose took 7,574 cycles after the pre-transfer barrier (805 cycles), close to the predicted range. B1 at 0, 4,096 and 32,768 took 128.213, 187.773 and 251.691 µs, 11–12 µs less than the original broadcast. B16 at the same positions took 229.618, 428.801 and 1657.110 µs.

### Grouped prompt measurements

afe87a25b4c ran at 02:55:17 for 24 s. T4096 over 110 cores yielded 2.276 ms, 128.714 ms and 1008.805 ms at prefixes 0, 131,072 and 1,044,480. Improvement was 17.1%, 17.0% and 17.1%. This includes paged append. Sampled relative L2 was 0.001702, 0.001756 and 0.001788. A start at 127 took 2.451 ms and gave 0.001758. At the last chunk the grid's 152.064 TFLOP/s HiFi4 peak implies a useful matmul floor of 115.46 ms and utilization of about 11.4%. Linear interpolation over 256 chunks projects about 776 s in the six mixers combined, excluding projections.

d6abb321ef4 ran at 02:56:21 for 16 s. T128 dropped to 4.679 ms at 131,072 and 34.424 ms on the last chunk at 1M. The latter improved by 58.7%. At 0, 127, 255, 511, 1,024, 2,048, 8,192 and 32,768 the median µs were 88.4, 147.1, 182.4, 223.9, 234.4, 306.8, 538.0 and 1343.0. This costs 25 µs per layer at a cold start compared with 63.4 µs on afe87a25b4c. At 1M the useful matmul floor is 3.98 ms. Overall a linear traversal would take about 850 s in the six mixers alone if using 128-token chunks all the way. All real and synthetic tests passed.

## NoC and memory probes

The balanced-tree B1 leader completed 86 pages at about 18,100 cycles per page at 1M, yet the slowest worker held up the merge until about 41,000 cycles per page. The 96-worker read-only floor is 16,589 cycles per 64 KiB page. At B16 the measured 42 ms is 2.5 times the nominal 16.78 ms KV read floor. In f251c5f6784, each reader samples cycles in issuing and waiting for page reads separately from cycles blocked on a full buffer, omitting initial double-buffer priming and the irregular tail page. Counters use the spare columns of CB36 and only exist when profiling. Estimate 0.06 h, implementation 02:50:58–02:51:58 (0.017 h).

At 03:00:11, 018aeec8946 measured the paired FP32 merge above. A single unblocked merge took 7,490 cycles. At 32,768 the mixer dropped from 168,950 to 142,516 cycles, a 19.58 µs saving. Whole-layer µs at 0, 4,096, 32,768 went to 125.41, 165.33 and 225.71 at B1. At B16 they went to 227.76, 408.08 and 1,620.74. All six real layers and every staggered row against solo passed on this version.

At 03:01:51, f251c5f6784 used the original NoC1 reader and NoC0 writer. Traces omitted counters during measurement. The subsequent sampled program recorded these medians across workers that processed at least one additional full page after the first two. The two cycle columns give cumulative counts per worker divided by its number of sampled pages, then separate medians across workers. The maximum is a single full-page read, including waits on the NoC.

| Batch | Context | µs | Read cycles/page | Free-buffer wait cycles/page | Max read |
|---:|---:|---:|---:|---:|---:|
| 1 | 32,768 | 232.400 | 29,446 | 36,110 | 41,274 |
| 1 | 131,072 | 486.004 | 29,435 | 9,724 | 168,282 |
| 1 | 1,048,576 | 2,848.316 | 24,426 | 4,455 | 394,199 |
| 16 | 32,768 | 1,621.768 | 24,144 | 5,071 | 275,387 |
| 16 | 131,072 | 5,602.922 | 24,896 | 3,785 | 337,978 |
| 16 | 1,048,576 | 42,058.143 | 24,449 | 3,586 | 357,754 |

Projection microbenchmarks at 3889d169879 and related probes showed NoC0 faster at reading matrices. With similar speedups on KV, a T32 prompt tile at 1M could approach 14 ms from 21 ms and the 42 ms decode layer could approach 28 ms. T128 and larger tiles have more independent work per read so expect much less benefit there. NoC0 prompt reader 40b26ce1e9f estimated 0.05 h, 02:57:14–02:58:35 (0.023 h including formatting and waiting). Use 19b11b65167 for B1 and B16 decode with the new direction.

## Persistent 1024-token prompt

A 1024-token program can match T128 arithmetic by using eight successive waves of the T128 stripe assignment, with all eight traversals per worker sharing metadata and setup. Each parent acknowledges a read of its child's entire partial state via a separate L1 semaphore. The child recycles its state only once this arrives. With the measured T128 4.679 and 34.424 ms at the long prefixes, estimate 37 and 275 ms for T1024 against the former 87 and 697 ms. Estimate 0.18 h, implementation 02:59:50–03:03:03 (0.054 h with lock contention). Host scheduling checks covered every length 1 through 4096 and the physical worker boundaries. A git index lock conflict occurred during a commit race. The same operation succeeded after the lock cleared.

The a0488d6c856 T1024 test ran at 03:10:52 for 22 s. At starting positions 0, 127, 128, 4096 and 32768, a full T1024 dispatch gave exactly the same 1024 rows on all four ranks as eight T128 dispatches. The two independent KV caches also matched at every position. Measured medians in ms were 1.012, 1.456, 1.141, 2.562 and 10.009. At 131,072 and the last 1024 rows of a 1M prompt the medians were 35.637 and 274.432 ms, respectively. Worst-case T1024 linear interpolation predicts 846 s across the six mixers for one full 1M prompt, excluding projections. T32 at both long positions improved to 2.137 and 16.300 ms on NoC0. T128 measured 4.674 and 34.535 ms. The test process closed all devices and exited zero. The post-run allocation check timed out on the Slurm controller. Further device launches require the runner's ordinary allocation check.

The 19b11b65167 NoC0 decode test passed shuffled mixed histories and real layer 19 but the profile import referred to a CLI-only variable. The direct CLI accepts the same arguments, and 868fae303a3 fixes the import.

For batched decode, 16 independent producers and 84 consumers had issued 86,016 unicast reads of 32 bytes each. The measured transfer was about 96,000 cycles. In 098b8416db0, 64 workers each own 16 columns. Collect 1024 half-rows into 64 strips in temporary L1, then issue 5,376 contiguous unicast writes. At 512 bytes per strip and 32 bytes/cycle the sender and destination payload floors are 1,344 and 1,024 cycles. Allowing for NoC contention, headers and issue, expect 15–25k cycles. Estimate 0.1 h, design and script 02:53:32–02:54:16, commit 03:04:52–03:05:28 (0.022 h total).

The NoC0 direct profiles at 19b11b65167 ran at 03:15:48 and 03:16:17. The B1 process and checks passed. The B16 process exited zero and closed devices before the Slurm post-check timed out again. The next scheduled probe had no device launch when its pre-check timed out. Estimates for NoC0 decode were 0.08 h, measured device time 0.021 h (17 s first test, 29 s B1, 31 s B16) plus waiting.

| Context | B1 µs | B1 mixer cycles | B16 µs | B16 mixer cycles |
|---:|---:|---:|---:|---:|
| 0 | 102.217 | 51,099 | 196.369 | 114,660 |
| 4,096 | 125.209 | 81,857 | 345.549 | 281,676 |
| 32,768 | 174.992 | 129,219 | 1,197.428 | 1,359,457 |
| 131,072 | 372.956 | 375,602 | 4,277.944 | 5,340,848 |
| 1,048,576 | 2,169.494 | 2,620,495 | 33,057.088 | 42,917,192 |

NoC0 improved all B1 and B16 whole-layer points. At the largest test B16, median worker read and free-buffer waits fell to 6,418 and rose to 12,096 cycles per page respectively. Yet the bottleneck worker took about 32,000 cycles per page. Splitting K and V over two networks can reduce skew. A balanced split limited by ~220 GB/s on the slower network gives a 19.5 ms payload floor. Estimate 21–25 ms with overhead. Keep single-network operation on short histories to avoid delaying the first V read until the writer has published Q.

868fae303a3 ran 03:32:19–03:32:57 after two pre-launch Slurm socket timeouts. All six real checkpoint deltas passed. All 16 rows matched solo at 0, 896, 4,096 and 32,768. At 4,096 the B16 transfer interval fell from 82,234 to 12,233 cycles, exceeding the estimate. B1 measured 92.886, 117.151 and 171.909 µs at contexts 0, 4,096 and 32,768. B16 took 127.008, 258.532 and 1,112.398 µs. Whole-layer comparisons include concurrent weight-prefetch and normalization changes. The measured B16 mixer saved about 53.6 µs at 4,096, comparing 209,344 against 281,676 cycles.

## Separate long streams

c9d91d88673 streams V through the writer after it publishes Q. The reader starts fetching K independently. When a worker would have eight or fewer pages, leave both streams with the reader so that the first V page can arrive during projection. Full and partial pages keep the same NaN-safe tail handling. Estimated 0.20 h. Design and script 02:51:58–02:52:35, 03:17:10–03:17:58, kernel and bitwise test changes 03:33:01–03:34:47 (0.053 h total). The first waiting script was stopped before it could take the job lock to join the ordinary serialized queue. The committed device test at be89bf34c3b ran 03:56:06–03:57:26 (0.022 h). The interval between implementation and the device run overlapped the evaluation launcher and its tests.

| Context | B1 µs | B1 mixer cycles | B16 µs | B16 mixer cycles |
|---:|---:|---:|---:|---:|
| 0 | 95.304 | 52,363 | 128.511 | 45,887 |
| 4,096 | 119.500 | 82,386 | 261.861 | 212,670 |
| 32,768 | 175.608 | 132,406 | 857.546 | 1,011,125 |
| 131,072 | 311.585 | 325,046 | 2,809.955 | 3,550,936 |
| 1,048,576 | 1,384.572 | 1,703,369 | 21,159.494 | 27,570,800 |

The B16 final history now takes 21.16 ms against a 16.78 ms KV-only floor (79.3%). Median K read time in this case was 3,936 cycles per worker per sampled page and the K queue was full for another 15,320 cycles. At B1 the final history took 1.385 ms against the 1.049 ms floor (75.7%). Compared to 19b11b65167 the gains include concurrent projection changes. Most of the reduction is visible in the stage markers. The mixed-position B16 tests covered 0, 4096, 6144, 32768 and 65535, the B4 and B8 tests covered 65535 and 32768. All rows matched solo bit patterns, including near the new threshold. B1 positions 98304 and 1048575 passed the dense SDPA test. The latter had relative L2 0.0017762 and PCC 0.99999857 on all ranks.

## Traced T128 tails

For 65–127 rows, replacing 3–4 launches of T32 with one launch of T128 preserves the count of useful KV reads. The eight-head query groups use the same 12 KV stripes as T32 and one tree per query row. With T32 at 2.137 ms and T128 at 4.674 ms under a 131,072-token prefix, expect 1.7–3.9 ms saved per mixer. At the end of a 1M prompt the estimate is 14–31 ms from T32 at 16.300 ms and T128 at 34.535 ms. At 64 rows or fewer the two-launch alternative can be cheaper. T128 uses metadata[2] for 1–128 valid rows only when metadata[6] is one. It writes only live KV rows and zeroes inactive output. Estimate 0.12 h, implementation and runtime checks 04:05:08–04:08:27 (0.055 h).

Probe 48fb555de5c acquired the device at 04:17:42 and completed in 9.0 s. Four ranks matched the shorter T32 dispatches bit for bit on outputs and the entire KV cache, with all invalid output rows zero. Counts 1, 17, 32, 33, 63, 64, 65, 80, 95, 96, 97, 117, 127, 128 included partial pages, unaligned starts and a prefix of 32,768 tokens. Invalid flags or counts preserved all 128 rows. Maximum synthetic relative L2 error was 0.0017743. Layer 19 post-residual relative L2 was 0.0042447. A 96-row tail at 4,096 measured 0.342 ms per mixer. A 97-row tail at 32,768 took 1.323 ms. The joined tail test on the same revision took 123 s and matched every logit including three further decode tokens. At 128 cached tokens, T33 improved from 58.88 to 48.94 ms and T127 from 137.89 to 73.53 ms. Enable from 33 rows for the joined model.

## Decode arithmetic study

Stage times on be89bf34c3b put the B1 empty-history attention body at 52,363 cycles, including 9,621 for clearing, publishing Q and appending KV, and 32,503 for attention and normalization. At 4,096 history length the reduction adds roughly 7,500 cycles per level. Test four cumulative changes and require exact agreement with the reference path. Keep the default implementation unchanged until measured. Estimate 0.25 h before queueing. The script templates were prepared during prior waits.

| Bit | Change | Expected cycles saved |
|---|---|---|
| 1 | Clear 64 KiB CB5 padding after Q is available | 2,048 per call at 32 bytes/cycle if entirely hidden |
| 2 | Compute the maximum and two full-precision factors in one acquisition | 2,500 per tree level, bringing the measured ~7,500 to ~5,000 |
| 4 | Load the maximum once per pair of score tiles, exponentiate only upper faces | 2,000 per page for 4 tiles × 16 fewer 32-lane SFPU iterations plus two fewer broadcasts |
| 8 | One FP32 format setup across the denominator and four numerator tiles | 1,000 per page after the first, assuming 70 cycles per redundant setup |

Use the same 128-token page, HiFi4, FP32 score and online-state arithmetic, load formats, exact exponential, round-to-nearest final BF16 output and 96-leaf tree. The test harness creates thin translation units under each job's snapshot, each with the probe constant and the absolute path to the same frozen parent source.

Decode study b2cb00414e1 implementation 04:10:15–04:12:41 (0.041 h), excluding prior scripts during queue waits.

## Prompt attention in DEST

A page has 32 × 128 products per head, four tiles. A full FP32 register file can hold these, the running row maximum and the prior maximum concurrently. Contract the QK product, K-axis maximum, exact exponential and previous-state factor into a single acquisition on every unmasked page. This avoids 16 intermediate FP32 writes per four-head group and at least 32 loads of 4 KiB. Try combining all five prior-state updates in one configured loop, then alternatively fuse the rescaled numerator with P × V directly in DEST. Keep the masked calculation intact. Full synchronization can reduce packer overlap on shorter traversals, so compare measured short chunks before selecting a default.

At the final T1024 chunk the KV read floor is 67.080 ms per mixer (524,064 page traversals at 65,536 bytes each). The 96 active workers supply 132.71 TFLOP/s at 1.35 GHz HiFi4, making 33.124 ms the useful FPU floor. Compared with 274.43 ms measured, that leaves 207.35 ms. One iteration per core takes about 67,865 cycles. Fusing QK removes at least 196,608 bytes of L1 traffic at 32 bytes per cycle plus more than 48 source format changes. Assuming 70 cycles per change gives a possible 9,500 cycles saved. Fusing the output saves at least 131,072 bytes of L1 traffic, another 4,096 cycles. Target 40–65 ms saved per mixer. Estimate 0.16 h, implementation and checking 04:14:11–04:17:07 (0.049 h), commit 40647b3448e. T1024 with a 131,072 token prefix has 8.425 ms read and 4.159 ms useful FPU floors. With no prefix those are 0.03686 and 0.01620 ms.

## Tail-page reader

The last partial decode page previously formed its mask by computing and writing 2,048 pairs per worker, then waited for Q and a DRAM commit before loading the final KV page. On be89bf34c3b the measured gap from Q publication through a one-token mixer root was 32,503 cycles. A non-root full page takes only about 16k cycles. Replace every repeated mask row with 64 explicit pair writes, four local NoC copy doublings and one face copy pass. The 8 KiB local payload floor is 256 cycles. Allow ~1.5k cycles in copy and fence overhead. At 6–10 scalar cycles per pair, expect 4–10k visible cycles saved once projection overlap is accounted for. Also stream the already-cached portion of the page before Q publication, then insert the final row straight from the local CB4 into the two active KV buffers. The backing store still receives the writer's append. Avoiding the serialized 64 KiB read has a 2,048-cycle local payload floor, compared with 512 bytes for the current row. Target 2–3k additional cycles. Leave the long two-NoC streams unchanged. Estimated 0.14 h, script and addressing checks 04:20:21–04:21:55 (0.026 h). Offline checks covered the 128 possible masks and all scattered K and V row offsets.

## Combined measurements for the two arithmetic studies

40647b3448e ran 04:24:20–04:27:35 UTC (0.054 h, 0.039 h decode and 0.015 h prompt). Each row below shows the median whole-layer time in µs after each cumulative change. Each candidate matched baseline bits on layer 19 at all 128 short positions and all 16 synthetic mixed-position rows at 0, 128, 255, 4,096 and 32,768.

| Batch | Prior tokens | Original | Delayed clear | + merged factors | + paired exp | + fused updates |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 92.726 | 92.488 | 92.709 | 90.626 | 90.399 |
| 1 | 128 | 91.575 | 89.413 | 88.622 | 87.194 | 85.853 |
| 1 | 255 | 87.518 | 84.877 | 84.227 | 82.433 | 81.873 |
| 1 | 4,096 | 117.391 | 114.502 | 110.087 | 108.377 | 107.863 |
| 1 | 32,768 | 173.586 | 170.167 | 165.418 | 161.741 | 159.382 |
| 16 | 0 | 128.123 | 124.688 | 125.302 | 123.764 | 123.248 |
| 16 | 128 | 137.065 | 133.537 | 132.545 | 131.173 | 131.005 |
| 16 | 255 | 132.757 | 130.393 | 129.668 | 128.215 | 128.238 |
| 16 | 4,096 | 258.616 | 256.513 | 249.957 | 245.866 | 245.945 |
| 16 | 32,768 | 853.242 | 854.774 | 844.556 | 857.293 | 847.045 |

At B1 with 128 prior tokens, measured root cycles from Q publication to the arrival of a child fell from 17,991 to 14,344 with the delayed clear, against a 2,048-cycle estimate. Merging the factors saved 1,005 cycles on the root's final level against an estimated 2,500. Pairing exponentials saved another 2,859 cycles to child arrival, vs the 2,000 estimate. At 32,768, a B1 worker owns 2–3 pages, and the fused update saved 1,516 mixer cycles, near the expected 1,000–2,000. At B16 and 32,768, the paired exponentials regressed wall time by 12.7 µs while shortening the marked mixer by 3,533 cycles. The full combination was faster in all evaluated configurations. Adopt all four in db1754b3ca7. The subsequent reader study starts from this baseline.

Prompt mixer measurements in µs for the same snapshot follow. The third and fourth variants each include fused QK and use alternative approaches to P × V. All T1024 output and KV bits matched eight original T128 launches on every rank at the first four prefixes. All cases passed FP32 checks, sampling long rows as above.

| Prefix | Rows | Original | Fused QK | + combined state update | + fused P × V |
|---:|---:|---:|---:|---:|---:|
| 0 | 1024 | 1,022.67 | 1,026.90 | 1,023.84 | 1,029.14 |
| 127 | 1024 | 1,451.09 | 1,469.30 | 1,479.17 | 1,482.23 |
| 4096 | 1024 | 2,534.04 | 2,469.02 | 2,441.99 | 2,396.23 |
| 32768 | 1024 | 9,978.11 | 9,131.61 | 8,958.92 | 8,484.17 |
| 131072 | 128 | 4,556.84 | 4,135.67 | 4,035.71 | 3,797.04 |
| 131072 | 1024 | 35,602.87 | 32,255.32 | 31,417.43 | 29,507.67 |
| 1047552 | 1024 | 274,359.25 | 247,330.13 | 240,567.73 | 225,182.07 |
| 1048448 | 128 | 34,473.78 | 31,049.53 | 30,250.19 | 28,344.69 |

Choose fused QK and fused P × V (76fe9bbaec3). At 1M, the T1024 saving of 49.18 ms is within the 40–65 ms estimate. This gives 14.71% active-grid HiFi4 utilization and 29.79% of the repeated-read limit. The saving projects to 151 s for the entire 1M prompt across six layers. The small regressions at starts 0 and 127 total at most 0.19 ms across those layers. They do not justify duplicating the captured T1024 programs.

## Tail reader results

76fe9bbaec3 ran 04:36:20–04:38:02 UTC (0.028 h device). After the prompt fusion all six checkpoint layer tests passed. Each of 18 T128 tail and metadata cases still agreed with separate T32 launches, and T1024 matched T128 at prefixes 0, 127, 4,096 and 32,768. For decode, both probes preserved exact bits at every one of 16 independently shuffled rows per trial. Maximum positions were 0, 128, 129, 159, 191, 223, 255, 4,096 and 32,768. Layer 19's checkpoint outputs also matched baseline exactly.

| Prior tokens | B1 baseline µs | + masks | + scatter | B16 baseline µs | + masks | + scatter |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 90.763 | 81.371 | 77.400 | 123.176 | 123.039 | 120.235 |
| 128 | 86.434 | 86.139 | 82.332 | 130.820 | 130.449 | 126.920 |
| 191 | 84.910 | 84.097 | 82.946 | 129.650 | 129.577 | 127.781 |
| 255 | 82.136 | 82.073 | 81.592 | 129.312 | 128.254 | 127.320 |
| 4,096 | 107.915 | 107.607 | 108.271 | 247.325 | 245.684 | 244.308 |
| 32,768 | 160.166 | 159.561 | 160.222 | 845.922 | 844.589 | 845.820 |

Choose both for the shorter cached and uncached decode steps. At position zero the B1 mask change saved 13,716 measured mixer cycles, above the 4–10k estimate. At 128 most of the mask work already overlapped the first page, so this saving fell to 150 cycles. Local insertion saved 4,976 mixer cycles at 128 vs the 2–3k estimate. Larger B1 contexts were unchanged to within 0.36 µs. B16 with 32,768 uses separate networks and keeps the existing tail read. The conversion to static code keeps the same exactness assertion via `test_attention --against 76fe9bbaec3`. The comparison substitutes only the three mixer headers from the given local ancestor, holding projections, TP, CBs and benchmark methodology fixed.

## Denominator study

The prior full-DST implementation's final T1024 traversal takes 225.18 ms per mixer, about 55,700 cycles per worker iteration. The launch spends 8,192 cycles on the mandatory FPU work at peak, plus 12,288 SFPU instructions on the exact score exponentials alone at 24 per 32-element vector. Test whether the remaining work can avoid a distinct denominator pass. Estimate 0.20 h. Initial design, scripts and bounds 04:38:55–04:41:03 (0.036 h).

Use Blackhole row MOP with the four-step K loop collapsed. Eight 1×4 output blocks per four-head iteration can save 960 cycles if three redundant steps of 40 cycles each are removed. Pair numerator loads to halve the four per-head broadcast and add initializations, saving up to ~800 cycles at 50 cycles per init. Test the two free FP32 slots after P × V for denominator rescaling instead of separate acquisition and repeated source changes, expecting around 2,500 cycles at four × three avoided reconfigurations and four avoided syncs. Alternatively compute the complete sum in the two spare slots before packing the score tiles. Replacing three extra packs and the reread saves about 4 × 4 × 4,096 bytes of L1 traffic, a further 2,048 cycles at 32 bytes per cycle, less the cost of the extra SFPU additions. Target 15–30 ms saved per mixer at the final T1024. Retain FP32 everywhere, including exponentials, and test each variant against the original T128 result.

A second option targets the max-column broadcast and scaling in each QK pass. Four separate subtracts currently broadcast eight groups of four rows, each using 22 SFPU instructions. Reusing the broadcast across all four tiles saves 528 instructions per head. Fusing scaling also removes a 32-vector load and store per tile. At four heads this could save 3,136 cycles or 12.7 ms per final T1024 mixer, excluding call overhead and stalls from computed addresses. Keep subtract and scale separate to preserve FP32 rounding. Estimate 0.12 h, design 04:44:37–04:45:31 (0.015 h).

## First-page parallelism

With one cold page T128 runs 32 heads of 32 queries each on only eight active workers. Each worker processes four heads serially. Sharing a KV traversal this way benefits longer contexts. For a single cold page, 32 workers increase the KV payload from 512 KiB to 2 MiB, adding just 3.07 µs of ideal DRAM time against potential savings of three quarters of the masked calculation. With 50–90 µs of masked math, expect 34–64 µs saved per layer, about 0.2–0.4 ms per initial prompt. Also test explicit unrolled stores for fully visible and fully masked halves of each row. This can remove at least 1,792 pairs of comparisons per terminal mask. Estimate 0.16 h. Design and implementation 04:45:48–04:47:42 (0.032 h, including 0.007 h of eval forecasting).

## Final decode comparison

On e6961297de4 against 40647b3448e, the six real layers and all eleven synthetic comparisons passed bitwise. Every B16 row matched the corresponding solo row at mixed positions up to 65,535. B4 and B8 also matched at 65,535. At 1,048,575 cached positions B1 had PCC 0.99999863, relative L2 0.0018042 and max absolute error 0.000016 against FP32. Estimate 0.08 h. Actual 04:51:02–04:53:53 (0.048 h), queued 04:38:55–04:51:02 (0.202 h).

| Prior tokens | B1 before µs | B1 after µs | B16 before µs | B16 after µs |
|---:|---:|---:|---:|---:|
| 128 | 92.994 | 83.777 | 138.014 | 128.138 |
| 4,096 | 118.648 | 109.537 | 260.984 | 245.136 |
| 32,768 | 175.046 | 161.595 | 857.065 | 853.364 |
| 131,072 | 311.493 | 290.349 | 2805.262 | 2808.004 |
| 1,048,576 | 1380.562 | 1448.533 | 21125.736 | 21489.768 |

These are per-layer medians including projections and TP. The final point uses 8,192 shared full pages and a private current page for each row, one page beyond the actual served limit. The one-million-token point regressed 4.92% and 1.72%. At B16 the median mixer cycles decreased from 28,019,154 to 27,183,924 but the maximum stayed above 28.8 million. At B1 the median K issue/read fell from 2,475 to 1,874 cycles, yet the maximum read was 21,885 cycles. KV-only floors are 1,049 and 16,777 µs.

Test scheduling bank reads per worker. Each worker currently issues tiles 0..15 in identical order, often starting on the same bank as the concurrent workers across both networks. Rotate each worker's starting bank and offset the V stream by four banks, then test reversing V order or pairing both tiles from the same bank. Only the long dual-network path changes. Recovering the prior throughput saves 68 and 364 µs per million-token B1 and B16 layer. A further 3–4% is possible if all cores can match the prior median cycle count. Estimate 0.13 h.

## First-page results

The 01e1bf7efb9 study measured 93.66 µs cold T128, 80.82 µs with unrolled stores, 55.44 µs with 32 independent workers, 43.50 µs with both. The combined 50.16 µs saving falls inside the 34–64 µs projection and means 0.301 ms on the six-mixer path before any changes in cross-layer overlap. At 127 cached positions T128 took 150.20 µs before and 147.50 µs after. At 32,768 cached positions T1024 moved from 8.456 to 8.449 ms. Cold, unaligned and long synthetic cases all matched the baseline T128 launches exactly across four ranks including the full cache. Layer 19 passed FP32 checks. Select both options.

## Full-page arithmetic results

Same 01e1bf7efb9 study, one controlled change at a time, reported in ms.

| Variant | T1024 at C32k | T1024 at C131k | Final T1024 at 1M | Final T128 at 1M |
|---|---:|---:|---:|---:|
| Prior | 8.456 | 29.419 | 224.828 | 28.253 |
| Row MOP | 8.374 | 29.140 | 222.505 | 27.984 |
| Also pair numerator loads | 8.366 | 29.108 | 222.204 | 27.930 |
| Also share max and fold scaling | 7.928 | 27.410 | 208.824 | 26.257 |
| Also rescale denominator during P × V | 7.785 | 26.791 | 203.613 | 25.600 |
| Instead rescale denominator during QK | 7.927 | 27.353 | 208.381 | 26.191 |

Each variant matched the original T128 path bit for bit for both outputs and KV at 0, 127, 4,096 and 32,768 prior tokens for T1024, and at 0 and 127 for T128. Each passed sampled FP32 checks including the final 1M chunk. Keep the P × V version with the other three changes. The 13.38 ms max/scale gain matched the 12.7 ms estimate. Total gain 21.22 ms, inside the initial 15–30 ms aim. The dropped QK version's extra SFPU additions cost nearly as much as the savings in traffic. At 1M the remaining multiplier is 3.03× over the 67.1 ms KV read floor and 6.15× over the 33.1 ms HiFi4 FPU floor.

The nine-variant script took 04:56:22–04:58:28 UTC (0.035 h) plus 0.041 h waiting in the device queue. First-page and full-page variants ran separately. Test the static combination against T32 for T128 and T128 for T1024 on the next device job. Bank probe implementation 04:54:06–04:55:19 (0.020 h).

## Two and four prompt waves

The joined trace study adds T256 and T512 between existing T128 and T1024 programs. Use the same four-head, 12-lane geometry for each, giving two or four fully covered 96-worker waves. No kernel changes are required. From 25.6 ms per final T128 at one million, project 51.2/102.4 ms per layer before savings in dispatch and common setup. KV payload floors 16.78 and 33.55 ms. Expect more impact in the joined trace than in SDPA alone. Keep the new lengths optional in serving pending timing and accuracy qualification. The host C++ test exercised the actual geometry header at each prefix from 0 to 4,095 and every 971 tokens thereafter through the context limit. All rows, head groups, lane assignments and active counts matched separate T128 calls for T128, T256, T512 and T1024. Estimate 0.06 h, setup and host checks 05:07:49–05:08:25 (0.010 h).

## Static prefill and KV bank results

Run 31713b8c614 from 05:32:12 to 05:36:01 UTC. Estimated 0.05 h active for both checks, observed 0.064 h after 0.509 h queued. First, the static prefill combination passed all 24 synthetic bitwise comparisons including full cache and all six real FP32 layers. T128 cold measured 41.58 µs. T1024 cold measured 992.51 µs and at 32k, 131k and the end of 1M it took 7.772, 26.751 and 203.497 ms respectively. The peak floor on the full 110-core chip is 28.9 ms for the end of 1M. The current 96 active workers imply 33.1 ms.

Then measure the bank schedule probe in the same snapshot. All four schedules agreed bit for bit on layer 19, B1 at 131,071 and B16 at 32,768 with the latter rows also matching B1. Medians below include projections and TP, in µs.

| Batch | Prior | Original | Rotate | Reverse V | Paired |
|---:|---:|---:|---:|---:|---:|
| 1 | 131,072 | 290.846 | 287.770 | 290.919 | 290.104 |
| 1 | 1,048,576 | 1449.093 | 1465.831 | 1431.798 | 1441.985 |
| 16 | 131,072 | 2798.562 | 2802.220 | 2812.097 | 2784.607 |
| 16 | 1,048,576 | 21650.523 | 21795.965 | 21563.935 | 21180.869 |

Keep the paired schedule for the dual-network path. Its 1M saving was 7.11 µs at B1 against 68 expected and 469.65 µs at B16 against 364 expected. Every B16 1M sample with paired reads (21.154–21.235 ms) beat all baseline samples (21.355–21.728 ms). Median B16 mixer cycles dropped from 27.66 to 26.62 million. The B1 benefit is marginal. Single-network scheduling remains sequential. These changes postdate the d6654d01b53 evaluation build.

## Intermediate-length validation and the long SDPA gap

The joined 396eb18106c run started at 05:38:39. Its standalone portion passed exact four-rank output and KV matching at all selected lengths and prefixes in roughly 20 seconds. T256 cold 177.20 µs, T512 with 127 cached 628.28 µs, T256 and T512 with 32,768 cached 2.021 and 3.961 ms.

The last T1024 dispatch of a one-million-token prompt takes 203.50 ms on 31713b8c614. Each worker processes about 5,461 page iterations. At 1,350 MHz that is 50,308 cycles per iteration, of which HiFi4 FPU work needs at least 8,192 cycles. Four heads share the K,V read, so 64 query groups each read 8,192 × 65,536 bytes, about 34.36 GB total. The DRAM floor at 512 GB/s is 67.11 ms. Actual traffic is a little smaller due to the initial causal boundary. If the current reader sustains 350 GB/s, expect about 98 ms for reads alone. The two accurate matrix products have a combined 33.1 ms FPU floor on 96 workers, with ample SFPU work: at 24 instructions per 32 logits the exponential alone occupies roughly 49.7 ms. A single SFPU calculation through the standard Blackhole LLK waits for the math pipe via `llk_lib/sfpu/common.h`. Merely assigning operations to disjoint DEST slots does not remove that wait.

Use `python -m models.autoports.nemotron_cascade.tt.profile_attention_prefill` in a frozen job. The full kernel always runs and checks sampled FP32 reference results at both ends. Timing cuts receive separate copies in the job directory and never affect model code. The resident variant keeps each lane's first two already-filled buffers, reusing them on later unmasked pages. The drain variant omits even numbers of full pages from compute alone while consuming all KV data normally. Empty combines these. Additional cuts estimate the marginal cost of each matrix product, exponential, max, centering, denominator accumulation, prior numerator and old-state scale factor. A fill calibration estimates the cost of the four replacement fills used to keep valid probabilities and products. The cuts intentionally omit calculations for timing only. Their outputs must never be used as model scores. Differences are exposed costs, not additive stage durations. The host checked parity and retention of at least one complete page on all 3,044,736 combinations of aligned prefix, query tile and lane, and generated all twelve variants. Estimate 0.16 h, design and host checks 05:36:32–05:39:37 (0.051 h).

## Seven-wave design

The last 1M T1024 mixer uses 96 active workers in eight waves. Its 34.36 GB KV payload costs 67.1 ms at peak. A separate FPU team producing QK and P @ V for SFPU workers requires transferring FP32 logits, probabilities and unnormalized results, approximately 103 GB extra per chip. The standard LLK also drains math before SFPU. Instead use the other 14 workers to reduce the number of waves, leaving both pipes on each worker with the existing FP32 rounding.

There are 64 independent four-head tasks. Assign 63 to nine groups of 12 workers in seven waves. Give each of the two remaining workers half of the earliest task. Each processes 12 serial stripes of two heads, saving partial states locally and merging them in exactly the original order. This costs 24 head-stripes per helper vs 28 on regular workers. The extra KV traversal adds at most 1/64 to the read payload. Project 203.5 × 7/8 = 178.1 ms per final T1024 mixer before imbalance and intercore overhead, saving about 25 ms. Measure both the exact tree and throughput before selection. Estimate 0.35 h.

Designed and checked 05:57:23–06:04:00 UTC (0.110 h). A host C++ test verified scheduling and causal limits for every start 0 through 1,700 and matching merge trees for each active count 1 through 12. A descriptor test compared nine existing lengths against the previous defaults and checked the new ranges, per-core CB requirements of 762 and 612 KiB, and unique runtime argument coverage on 110 workers. The seven-wave program is experimental and only requested by `test_attention_prefill --wide`.

## Long prefill stage measurements

At b364b45487c, `python -m models.autoports.nemotron_cascade.tt.profile_attention_prefill --reps 1` ran 12:01:50–12:02:48 UTC (0.016 h) in the serialized device runner. Snapshot `20261226-120150-b364b45487c` contains the complete generated timing cuts and samples. All times are medians of three traced measurements at T1024 after 1,047,552 tokens. The unmodified baseline and repeat passed the FP32 checks, including the sampled rank with PCC 0.99999845 and relative error 0.00178. Timing cuts cannot produce usable model answers.

| Configuration | Time ms | Saving ms |
|---|---:|---:|
| Actual fused program | 203.576 | 0 |
| Actual fused program after all cuts | 203.596 | −0.020 |
| Reuse resident KV | 203.476 | 0.100 |
| Drain KV with minimal math | 89.859 | 113.717 |
| Minimal KV and math | 2.417 | 201.159 |
| Add four replacement fills | 210.167 | −6.591 |
| Omit QK, fill four slots | 191.909 | 11.667 |
| Omit PV, fill four slots | 191.171 | 12.406 |
| Omit exponential, fill four slots | 145.465 | 58.112 |
| Omit centering | 185.628 | 17.949 |
| Omit max, fill one slot | 195.248 | 8.328 |
| Omit denominator packing | 201.223 | 2.353 |
| Omit prior numerator correction | 165.325 | 38.251 |
| Omit old-state rescaling factor, fill one slot | 196.944 | 6.632 |

The original prediction was 98 ms for the reader at 350 GB/s and at least 49.7 ms for accurate SFPU exponentials. The measured reader costs 89.859 ms or about 382 GB/s including setup. Resident KV saves only 0.100 ms. Exponential omission saves 58.112 ms even after four replacement fills. Correcting by the separate four-fill calibration gives a rough 64.70 ms estimate. QK and PV cost about 18.26 and 19.00 ms with the same correction against a HiFi4 floor of 16.55 ms each. The next tests address worker occupancy and SFPU work. These differences cannot be added because the tested stages overlap.

## Live decode batches

In the first Pro30 run, 310,056/446,910 decode steps had five or six active rows. Their actual B16 kernel allocates six workers per row. Running a B6 kernel doubles this to 12 workers per row. At 32,768, six users require 100,663,296 bytes of KV per attention chip, giving a 196.61 µs floor. Twelve workers per user at 16,000 cycles per page and 1,350 MHz imply 253 µs per user before synchronization or reduction. Six workers imply 506 µs. Sixteen workers might reach the bandwidth floor, a rough 56 µs additional opportunity. The 96-leaf virtual reduction tree requires identical ordering even when a physical group is smaller. Measure native and padded widths first.

Use `python -m models.autoports.nemotron_cascade.tt.test_attention_batch --sdpa 4096 32768`. Synthetic one-hot projections at mixed positions check each row against FP32 SDPA and solo bit patterns. Then run real layer 5 weights on the first eight hidden inputs with FP32 residuals, randomized page mappings and BF16 KV. Compare outputs of the complete layer including TP across all ranks against B1. For active rows 2, 4, 5, 6 and 8, measure the native bucket (5 uses 6), padded B16, and B8 for 5–6. Report the median of five two-site trace timings plus three timing samples of the mixer alone. Estimate 0.10 h. Test design and host check 12:28:54–12:31:06 (0.037 h).

## Seven-wave verification

Run e73883c7051 in `20261226-123630-e73883c7051` via `python -m models.autoports.nemotron_cascade.tt.test_attention_prefill --wide --cases 0,1024 127,1024 129,1024 400,1024 831,1024 1536,1024 32768,1024 --sweep-lengths 128 1024 --layers 19 --reps 2`. The queue wait was 0.560 h. Device time 12:36:30–12:36:53 UTC (0.006 h), plus 0.110 h design and host checks against 0.35 h estimated.

All 1,024 outputs and full KV matched eight T128 launches bit for bit on every rank at each of the seven requested starts. The 131,072-prefix T1024 test took 23.494 ms with FP32 PCC 0.99999857 and relative error 0.00172. The last T1024 of a one-million-token prompt took 178.146 ms, PCC 0.99999875 and relative error 0.00179. The 25.430 ms measured saving vs b364b45487c matched the expected 25.4 ms. Other T1024 results were 948.1 µs cold and 6.863 ms with 32,768 cached. Use 110 workers by default for T1024. T128 still uses 96. The test accepts `--no-wide` for a direct eight-wave control. The larger program must also fit with persistent model trace and transport buffers.

## Fused correction study

Each of two pairs of numerators on four heads currently reads and writes a temporary FP32 value in DEST after scaling, then re-reads it for addition. Keeping these values live across the add saves 128 SFPU loads and stores per pair, plus 176 broadcast instructions by sharing a factor. Across the full page that is 2,432 instructions, ~9.8 ms per T1024 at 1M. Also test the single-tile path for the denominator, at most 1 ms extra. Keep separate FP32 multiply and add rounding, then compare every result against baseline T128. Estimate 0.10 h, draft 05:00:18–05:02:11 (0.031 h, overlapping SWE2 coordination and queue).

## Overlap bound

Checked at 06:04:35–06:06:31 UTC. T1024 at the last 1M page needs 33.1 ms of HiFi4 FPU time on 96 workers, half QK and half PV. Reversing FPU/SFPU instruction order within the math thread alone leaves a dependency when the SFPU starts another calculation. Instead issue the exponential on PACK as in the in-tree GPT-OSS fused BA kernel. Use the standard full DEST semaphore for two handoffs per head. The packer consumes a head's maximum and previous-state factor, clears only their DEST half and releases it for the next QK. The packer's exponential and denominator calculation on the other half then overlap the next head's FPU work. A second handoff gates math reuse of those score slots until their packs finish, and gates reinitializing SFPU state. This hides up to 3/4 of the QK time (12.4 ms before synchronization costs). No extra traffic or approximated operations. Estimate 0.31 h.

Private probe drafted 06:06:31–06:07:14 and 06:10:10–06:10:40 UTC. Work thus far including LLK review 0.052 h. For the next head, clear only the freed half via ZEROACC, run QK and signal MATH_PACK. The PACK exponential uses all 32 iterations in FP32 on the opposite four slots. Then both sides rendezvous after PACK drains the last denominator without clearing the pending product. The last head retains the normal full release. No device times yet.

### Joint experiment after moving to seven waves

The full-page profile exposed 38.25 ms for old numerator correction in eight waves, plus at least 11.67 ms for QK. At seven waves the savings from eliminating correction traffic and duplicate broadcasts are bounded at 8.6 ms, with up to roughly 10.9 ms from overlapping the next QK. The test-only `--study` selector compares baseline (0), paired numerator (1), paired numerator with denominator (3), QK overlap only (4) and overlap with paired corrections (5 or 7). Keep the same 128-token split and FP32 rounding. Check against unchanged T128 and retained KV. Earlier LLK investigation and host code are described above. Adaptation, preprocessor checks and integration estimate 0.08 h. A study variant cannot be selected by the ordinary caller.

### Intermediate-width results

At ba9e9df5bb5 all rows matched B1 exactly in the projection-free FP32 SDPA checks at 4,096 and 32,768, with independent mixed positions and randomized page mappings. The complete layer with real projections, FP32 residual and TP also matched B1 bit for bit on all four ranks for every native and padded bucket below. The device run in `20261226-124921-ba9e9df5bb5` took 12:49:21–12:50:39 (0.022 h), after 0.207 h in queue. Times below include input normalization through TP and residual addition. Native bucket B6 serves both five and six rows.

| Live | 4,096 native / padded to 16 µs | 32,768 native / padded to 16 µs | 131,072 native / padded to 16 µs |
|---:|---:|---:|---:|
| 2 | 117.596 / 194.293 | 220.543 / 626.973 | 469.478 / 1,959.979 |
| 4 | 133.864 / 197.143 | 294.562 / 628.142 | 801.094 / 1,962.730 |
| 5 | 143.280 / 195.673 | 374.687 / 631.941 | 1,041.216 / 1,964.624 |
| 6 | 148.457 / 196.658 | 400.301 / 634.358 | 1,099.604 / 1,966.191 |
| 8 | 159.815 / 197.361 | 473.653 / 642.712 | 1,431.759 / 1,976.686 |

A B6 mixer with six active rows at 131,072 took 1,376,980 cycles or 1,020 µs at 1,350 MHz, against a 786 µs KV floor. Interpolation between B4 and B8 at full worker occupancy predicts ~999 µs. For six equal histories, moving from 12 to 16 workers per row therefore has only about 21 µs expected gain. At 32,768, native B6 saved 234 µs vs padded B16 against the original 253 µs estimate. Padding five or six to B8 instead of B6 changes the full-layer measurement by less than 2 µs.

### Allocating more workers to longer contexts

Uneven positions leave substantially more room. Run `python attention_occupancy.py /tmp/nemotron-cascade-qb2/20261226-060709-d6654d01b53` to reconstruct the estimate. Match each d6654 Pro30 monotonic step timestamp to its wall-clock HTTP request windows. Keep steps whose active-row count equals the number of windows. This covers 101,722/116,009 steps at five active rows and all 194,047 at six. The other 14,287 steps had extra windows. Interpolate each request's position from the prompt length through its generated length over the whole request. This approximate clock alignment and interpolation cannot recover the exact per-step page table.

Model the mixer as the larger of 85 µs plus 10.4 µs per page on the busiest worker and 20 µs plus aggregate KV read time. These approximate constants come from the equal-position run above. At 400 GB/s, estimated mixer times for five live rows are 2,412 µs padded to 16, 1,253 µs at native B6, 743 µs with 24 workers for the longest three and 685 µs with adaptive groups. At six rows the respective predictions are 2,221, 1,156, 773 with 24 for the longest two, and 746 µs. Adaptive falls within 2 µs of the best of all full dyadic allocations in this model. The predicted adaptive mixer savings over B6 span 537–570 µs and 366–418 µs for five and six live rows respectively, using 350–512 GB/s effective bandwidth.

The reader uses positions already loaded on every core to assign groups of 6, 12, 24, 48 or 96 workers. Start with six per live row. Double the group of the busiest fitting row until no useful expansion fits. Retain exactly the original 96-stripe order, partial-state merges and rounding on all ranks. Inactive rows share a zero-filled output at worker 96. There is no new host work, collective or metadata transfer.

The offline C++ assignment test checked every active mask at launch widths 1, 2, 4, 5, 6, 8 and 16. It verified disjoint intervals, root and lane assignments and zero-row sources. At every page count 0 through 8,193 and each possible group width, a second test reconstructed the exact parenthesized merge expression and checked each worker's published state bank against the compute schedule. Use `python -m models.autoports.nemotron_cascade.tt.test_attention_batch --sdpa 4096 32768 --study --mixed` to compare native and adaptive execution. The mixed vectors use nearest observed five- and six-user page-count profiles to the marginal 25th, 50th and 75th percentiles. Additional cases mix threshold crossings, sparse inactive rows, holes and permutations. Analysis and design estimate 0.22 h, observed 12:51:05–12:58:30 (0.124 h). The joint prefill study adaptation also took 12:38:15–12:39:46 (0.025 h).

### Combining exact SFPU corrections with FPU overlap

Run db227f20c59 in `20261226-125750-db227f20c59` with `python -m models.autoports.nemotron_cascade.tt.test_attention_prefill --wide --cases 0,1024 127,1024 4096,1024 32768,1024 --sweep-lengths 128 1024 --layers 19 --reps 1 --study 0 1 3 4 7`. Device 12:57:50–12:59:14 (0.023 h) after 0.118 h in queue. Medians in ms from three trace timings per condition.

| Variant | T128 after 131,072 | Final T128 at 1M | T1024 cold | T1024 after 32,768 | T1024 after 131,072 | Final T1024 at 1M |
|---|---:|---:|---:|---:|---:|---:|
| Seven-wave baseline | 3.470 | 25.722 | 0.959 | 6.889 | 23.559 | 178.293 |
| Numerator | 3.377 | 24.834 | 0.959 | 6.707 | 22.904 | 172.655 |
| Both corrections | 3.343 | 24.630 | 0.961 | 6.638 | 22.629 | 170.686 |
| QK overlap | 3.284 | 24.210 | 0.956 | 6.558 | 22.291 | 167.838 |
| Combined | 3.151 | 23.100 | 0.950 | 6.321 | 21.335 | 160.117 |

The combined savings of 18.176 ms at 1M come close to the 19.5 ms budget. T1024 outputs at 0, 127, 4,096 and 32,768 matched static T128 launches byte for byte, including every KV page on every rank. The long T1024 FP32 comparison had PCC 0.99999875 and relative error 0.00179. Real layer 19 checked against FP32 at T128 with and without residual addition, PCC 0.99996507 and 0.99999011. Keep the combined path with no dispatch flag. The updated timing probe removes QK products using the already cleared halves and omits the exponential on the packer. Neither omission needs replacement fills. The newer isolated cuts also leave both handshakes intact. Cleanup and probe adaptation estimate 0.05 h, actual 13:00:43–13:02:10 (0.024 h).

### Packing-thread exponential bound

The seven-wave schedule has 8,192 pages × 8 heads × 128 vectors × 32 query tiles, 268,435,456 vectors. At 110 workers and 1.35 GHz the 24-instruction exact exponential alone costs at least 43.39 ms at 1M, excluding pipeline stalls. The four separate tile calls repeat about 24 immediate loads, 3 reloads and 3 wrappers per head. Test one contiguous call over 128 vectors in the reserved four slots. Expect up to 2 ms. Packing uses neither tilization nor untilization. It has a full 32-entry instruction replay buffer of its own. Measure an explicit 24-instruction replay there, with a ten percent improvement over the previous exposed cost as an optimistic bound of 6 ms. Finally exploit the known sign of the centered FP32 score. Its rounded base-two exponent is nonpositive. If it is zero the reduction polynomial has finite absolute value below two, and if it is negative the biased exponent sum is necessarily below 255. Dropping overflow handling saves 2/24 instructions (3.62 ms) without changing the underflow path or any floating-point result. The test compares each rank and every BF16 output bit at several prefixes, including 1M. Two additional high-gain stress cases exercise underflow and saturation. Test development estimate 0.12 h, 13:03:54–13:07:00 (0.052 h).

### Adaptive decode results and equal-length correction

At 93be01d89c8 the baseline and adaptive code both matched every B1 bit on the complete real-projection tests above, all four chips, holes, permutations and unequal lengths included. Synthetic attention matched FP32 and every live row matched B1. Device 13:05:30–13:08:58 (0.058 h), queue 0.074 h. Median whole-layer times from `20261226-130530-93be01d89c8`, µs.

| B6 profile | Static 5 | Adaptive 5 | Saved | Static 6 | Adaptive 6 | Saved |
|---|---:|---:|---:|---:|---:|---:|
| Mixed P25 | 955.0 | 613.1 | 341.9 | 973.8 | 661.5 | 312.3 |
| Mixed P50 | 1,372.5 | 858.6 | 513.9 | 1,147.4 | 875.0 | 272.4 |
| Mixed P75 | 1,372.9 | 1,175.0 | 197.9 | 1,326.8 | 1,164.0 | 162.8 |
| Uniform 4,096 | 144.3 | 151.2 | −6.9 | 151.0 | 148.2 | 2.8 |
| Uniform 32,768 | 375.6 | 424.0 | −48.4 | 399.1 | 434.3 | −35.2 |
| Uniform 131,072 | 1,040.5 | 1,262.2 | −221.7 | 1,097.2 | 1,270.6 | −173.4 |

Unconditionally assigning every worker increases contention when equally long rows on smaller groups set the critical path. Keep equal groups when the longest row has at most 1.25 times the length of the shortest live row. At the uniform points predict recovery of about 220 and 170 µs at 131,072. All six mixed profiles above have larger length ratios and retain their assignments. The extended C++ test passed three position families for every mask at every width from 1 to 16. Estimate 0.04 h, implementation and offline checks 13:08:35–13:09:52 (0.021 h).

### Eight-head decode precision study

Each rank needs the upper eight rows of a 32×128 score matrix per decode page. The existing row-vector mode visits all 16 rows in the upper two faces. Four SFPU vectors per face per tile are enough. Removing four spare vectors from both faces on four tiles avoids 768 exact exponential instructions per page, plus the spare subtractions and multiplies. Expect ~0.6 µs less per compute-limited page. The three-page critical path at 32,768 could save up to 2 µs directly. A second candidate performs both broadcasts and two separate multiplies with one add inside a single SFPU scope for each of five active state tiles. This replaces two upper-half broadcasts and a second pass for addition. The estimated gain per merge is ~1,350 cycles including setup, or ~7 µs at B1 over seven levels. All operations keep the previous rounding points. Compare candidate outputs on all ranks against the existing code and FP32. Estimate 0.13 h. LLK inspection 13:07:10–13:08:31 and implementation 13:10:17–13:11:44 (0.047 h).

### Combining maximum reduction and centering

The complete-page QK step compares four score tiles, runs a separate horizontal maximum, compares the previous state and broadcasts each row maximum across its 128 columns. Each binary maximum visits 32 vectors and needs two loads, one comparison and one store per vector. The three score comparisons alone cost 384 instructions. Replacing these, the horizontal reduction and the centering broadcasts with a single SFPU scope can save on the order of 300–600 cycles per head, 4–8 ms at 1M, before any new overhead for addressing. Process two four-row groups together. Compare all 128 columns down to eight values, then use the horizontal butterfly to broadcast the maximum to all eight lanes of each row. The previous state of a complete page also contains eight identical lanes. No complete page follows a masked one in that stripe. This allows comparison of the two sets of lanes as-is. Retain column 0 for the existing masked path, intercore merges and normalization. Derive the centered scores in the same scope without contracting subtract and multiply. Compare output bits across normal and high-gain cases. Estimate 0.15 h, design, test integration and static checks 13:13:24–13:15:40 (0.038 h).

### Packing-thread replay measurements

Run 7cbfa63371c in `20261226-133622-7cbfa63371c` via `python -m models.autoports.nemotron_cascade.tt.test_attention_exponential`. Device 13:36:22–13:37:10 (0.013 h), queue 0.455 h. All 30 rank groups matched the baseline in every output bit, including T128 with queries scaled by 40 and T1024 with queries scaled by 32,000. The normal cases also passed the FP32 SDPA sample. Times in ms.

| Prefix | T | Baseline | One call | Replay | Centered replay | Baseline repeat |
|---:|---:|---:|---:|---:|---:|---:|
| 32,768 | 128 | 0.995 | 0.992 | 0.981 | 0.982 | 0.986 |
| 32,768 | 1,024 | 6.311 | 6.297 | 6.276 | 6.231 | 6.318 |
| 131,072 | 1,024 | 21.279 | 21.214 | 21.189 | 21.000 | 21.313 |
| 1,047,552 | 1,024 | 160.124 | 159.436 | 159.465 | 157.557 | 160.140 |

The explicit replay of 24 instructions had little benefit over one call. The centered 22-instruction variant saves 1.908 ms over that replay and 2.567 ms over the original. Further verification combines it with the row maximum candidate. Prepare static headers and timing probe edits, estimate 0.04 h, actual 13:37:27–13:38:11 (0.012 h).

### Uniform and adaptive assignments verified together

Run 0b22e6d652a in `20261226-135017-0b22e6d652a` via `python -m models.autoports.nemotron_cascade.tt.test_attention_batch --sdpa 4096 32768 --mixed`. Device 13:50:17–13:51:48 UTC (0.025 h) plus 0.216 h in queue. The full tests passed again. All measured real-layer and synthetic rows matched B1 on all ranks, including permutations, sparse metadata, masked tails and worker-count boundaries. Keep the corrected assignment as the default.

| B6 profile | Five live, µs | Saved vs static | Six live, µs | Saved vs static |
|---|---:|---:|---:|---:|
| Uniform 4,096 | 141.8 | 2.5 | 147.8 | 3.3 |
| Uniform 32,768 | 373.4 | 2.2 | 397.6 | 1.5 |
| Uniform 131,072 | 1,037.8 | 2.7 | 1,098.0 | −0.8 |
| Mixed P25 | 613.7 | 341.3 | 659.0 | 314.8 |
| Mixed P50 | 856.1 | 516.4 | 870.8 | 276.6 |
| Mixed P75 | 1,171.3 | 201.6 | 1,161.6 | 165.2 |

The spread check recovered 224.4 and 172.6 µs at 131,072 as expected. The measured mixed savings are below the original model predictions of 537–570 and 366–418 µs for the average five- and six-live workloads. Only three sample vectors per user count were measured on the isolated layer, so the corresponding average gain on a full agent workload still requires serving measurements.

### Eight-head score and tree measurements

Run 8c7162783fd in `20261226-141247-8c7162783fd` via `python -m models.autoports.nemotron_cascade.tt.test_attention --pair --layers 19 --tokens 32 --batch 16 --every-row --positions 0 127 128 4096 32768 --extra-cases 1,1048575 --profile 0 4096 32768 131072 --reps 3`. Device 14:12:47–14:14:33 (0.029 h), queue 0.159 h. Baseline and both candidates passed layer 19, FP32 synthetic tests and every B16 row against solo. Both variants also matched the original output bits on all those tests, including the last served position. Times in µs for the complete layer.

| Context | B1 base | B1 eight rows | B1 both | B16 base | B16 eight rows | B16 both |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 77.258 | 76.844 | 78.882 | 121.991 | 119.370 | 120.540 |
| 4,096 | 108.193 | 107.677 | 103.967 | 238.771 | 235.400 | 233.904 |
| 32,768 | 159.361 | 157.873 | 153.685 | 848.219 | 836.298 | 818.013 |
| 131,072 | 288.783 | 287.132 | 278.417 | 2,787.542 | 2,748.339 | 2,696.492 |

At B1 32,768, the eight-row score saves 1.49 µs and the fused update a further 4.19 µs, compared with 2 and 7 µs estimated. Keep both. B1 at zero loses 1.62 µs with no merge or correction work, a cold case with no existing cache. Analysis and activation estimate 0.04 h, actual 14:19:37–14:20:42 UTC (0.018 h), overlapping GPQA preparation.

### Conditional numerator and denominator updates

The complete-page path reads and scales four prior numerator tiles and one denominator before adding the new products. The earlier exposed cost of the numerator alone was 38.25 ms at eight waves. After seven waves and fused correction this leaves about 22–25 ms. At the end of a 1M prompt each of 12 stripes visits roughly 683 pages. On exchangeable, independent maxima the chance that all 32 rows keep their maximum on page j is ((j−1)/j)^32. Its average for j = 2 to 683 is about 84%. The exact decision uses no distribution assumption. Check all 32 actual FP32 factor bit patterns on UNPACK while the FPU runs P × V. If all equal +1, try a direct pack accumulation into the numerator. Keep a fixed numerator bank during the full-page portion using final page parity to preserve the original handoff. Alternatively also pack the old denominator onto the existing column sums. Keep the previous SFPU rescaling whenever any factor differs. This saves about 14 ms if the L1 adder rounds like the SFPU, allowing 4–7 ms for the check, additional branches and pack reconfiguration. A further 3–5 ms may be exposed for the denominator. Reject on any output-bit mismatch. The stress control sets all Q to zero to force the direct path on every page. Test also 40× and 32,000× Q and a nonaligned prefix. Offline bank checks covered all 8,193 cache page counts for each of 12 lanes.

Estimate 0.20 h. Initial study and static code generation 14:24:41–14:27:13, 14:29:05–14:31:06 and 14:35:16–14:35:45 UTC (0.084 h), overlapping the τ³ audit.

### Independent exponential approximation experiment

The usual centered specialization above takes 22 SFPU instructions per vector on PACK. A complete page contains only unmasked keys. For x in [−87,0], compute the nearest integer j to x log2(e) by adding 1.5 × 2^23 in the FMA, then subtract that offset. Its low nine encoded bits already hold j mod 512. Shift them by 23 and add to the bits of a polynomial evaluated on the centered remainder. This gives a normalized exponent without branches. Replace values below −87 by zero after the computation. The absolute tail neglected per logit is at most 1.65e−38. No masked-page or previous-maximum factor arithmetic changes. With the existing two-part ln2 and the constant and linear coefficients fixed at one, fit coefficients on 32,769 points in [−0.34661,0.34661] minimizing the maximum relative error. Try degree 5 (18 instructions) and degree 4 (16). Project 7.2 and 10.9 ms saved on 268 million vectors across 110 cores at 1.35 GHz.

A host FMA emulation on 8,388,609 uniformly spaced FP32 points in [−87,0] gave max relative error 1.96e−7 and 83 BF16 differences (0.00099%) from a double-precision exponential for degree 5. Degree 4 gave max relative error 5.38e−6 and 3,542 BF16 differences (0.0422%). The isolated study runs the actual PACK replay on 409,600 known input logits and then evaluates every alternative against FP32 SDPA. Each of the six 128-token real checkpoint projections generates a synthetic 8,192-token cache via repeated independent shuffles. Use 1,024 query rows per rank, check all 128 terminal rows per rank vs FP32, and count every change from the exact-path BF16 result. Additional randomized caches cover 131,072 and the end of 1M. Separate launches verify bitwise equality of T1024 vs T128 and of T128 tails vs T32 including all cache bits. The study uses independent kernel copies in the frozen job. No model selection is based on one evaluation score.

Estimated 0.30 h. Range reduction and coefficients 14:39:20–14:41:50, host numerical sweep 14:42:34–14:43:01, device test implementation 14:43:39–14:45:37 and static generation checks 14:47:01–14:47:15 (0.086 h total).

### Further exact correction bounds

If the scalar test shows unchanged peaks, no exponential of the previous peak difference need be evaluated. Pack the scaled difference first. Check the 32 values for ±0 on UNPACK and execute the existing exact column exponential in the output stage only when at least one changes. About 8 vectors × 24 instructions plus initialization and synchronization are avoided, up to 3–5 ms on long prompts. A separate candidate folds the previous-maximum subtraction and scale into the same row reduction, preserving the exact difference and multiplication order. Avoid two setup and addressing passes, targeting ~2 ms. Test direct SFPU addition with the same zero-difference condition as a fallback if L1 pack addition rounds differently.

For a group of four entirely unchanged heads, the corresponding exchangeable probability model gives about 59% useful iterations. Read a single mask during the first P × V instead of one mailbox pass per head. In a wholly stationary group, keep the MOP across all heads, compute pairs into all eight FP32 slots and pack directly, then copy and accumulate all prior denominators with one reconfiguration. This saves up to three matmul and three copy reconfigurations and two pack handshakes. Allowing 500 cycles per head gives an optimistic ~4 ms. Test moving the first P × V onto MATH while PACK handles the last QK exponential. The previous overlap covers three of four QK passes and leaves the final exponential without a concurrent matmul. The last free half always occupies slots 0–3 with two or four heads. Publish probabilities in two equal CB batches so the consumer can use the earlier scores during the last exponential. At peak the extra overlap is 14.46 ms ÷ 4 = 3.62 ms on 110 workers, leaving perhaps 2–3 ms after synchronization.

Estimated 0.18 h. First overlap draft 14:56:17–14:58:48 and 15:01:02–15:01:20. Delayed, grouped and SFPU fallback preparation with host kernel generation checks 15:14:00–15:17:51 UTC, combined 0.111 h.

### Row maximum and centered replay verified together

Run f28ef7c8bd1 in `20261226-161621-f28ef7c8bd1` via `python -m models.autoports.nemotron_cascade.tt.test_attention_exponential --cuts rowmax rowmax_centered`. Device time 16:16:21–16:16:56 UTC (0.010 h) after 1.916 h in queue. All 24 rank groups agreed in every output bit, including the two saturation tests at query gains 40 and 32,000. The sampled million-token FP32 comparison gave PCC 0.99999881 and relative error 0.001762. Timings in ms.

| Prefix | T | Original | Fused maximum | Also centered replay | Original repeated |
|---:|---:|---:|---:|---:|---:|
| 32,768 | 128 | 0.982 | 0.969 | 0.957 | 0.980 |
| 32,768 | 1,024 | 6.297 | 6.217 | 6.137 | 6.298 |
| 131,072 | 1,024 | 21.237 | 20.971 | 20.660 | 21.260 |
| 1,047,552 | 1,024 | 160.022 | 157.661 | 155.042 | 160.110 |

The maximum saves 2.36 ms vs 4–8 expected. The second change contributes 2.62 ms in the joint experiment, consistent with its isolated result. Adopt both statically. The study for later changes compares all output bits against the original source in local ancestor 3db8412e5c1.

### Row-address issue bandwidth

The four current score tiles need 128 vector loads, 128 max comparisons, four horizontal reductions, then 128 vectors each of load, add, multiply and store. Before horizontal swaps and setup this is at least 768 instructions × (2,097,152 / 110) heads ÷ 1.35 GHz or 10.85 ms. The 384 dynamic vector loads and stores potentially consume an additional two or three issue cycles each while the control core computes and writes their addresses, worth 10.85–16.27 ms. Compare with a stage omission. Specialize the two possible starting tiles in templates and advance by eight, 24 and eight rows between four successive pairs. All load and store offsets can now be encoded directly in the instruction stream. Expected 4–9 ms after issue overlap and instruction cache effects. Estimate 0.04 h for code and probe setup, 0.02 h device.

Preparation 16:21:46–16:23:06 UTC (0.022 h), including immediate offset and experiment selection. Run the exact comparison using `--options immediate combined` to isolate the maximum/center addresses with and without grouped correction.

### Eight-row tree transfers and scale factors

The 65950df9335 B1 mixer at context 32,768 costs 505.74 µs over six layers vs the 196.61 µs DRAM floor. Seven remote levels send 24,576 bytes each down a critical path. Live data require 512 bytes in each of the left faces of the maximum and denominator, plus eight rows in both upper faces of each of four numerator tiles. Transfer 5,120 bytes instead. The 19,456 byte difference at 32 bytes/cycle and 1,350 MHz is 0.45 µs per level or 3.15 µs per layer without congestion. The additional reads and instructions can easily consume part of that. Separately publish the maximum and denominator before the full numerator transfer has drained to bound residual overlap. Neither variant uses the omitted values for active rows.

The correction factors on each tree level currently touch all 32 rows, including 16 vector iterations of the four-term polynomial across two scales. Only the first eight scalar rows per child are live. With four iterations total, expect ~350 instructions saved per level plus five fewer binary or unary initialization and destination scopes if maximum and scaled differences share a single SFPU scope. Budget 3–5 µs/layer at B1 across seven levels. Retain the same polynomial, two independent rounded correction operations, child ordering and reduction topology. Check every output bit against the production ancestor, including B16-vs-B1 for every row, the saturated context and an unaligned block. Estimate 0.08 h implementation and 0.06 h device for isolated and combined effects.

Static verification 16:51:10–16:54:08 UTC (0.049 h) generated all five private trees from a single immutable input, including separate and grouped timings for both transfers.

### Exact unity in stationary rows

The stock Blackhole SDPA correction applies `calculate_exponential_polynomial<true,4,false,4,true,0x3F80>` in `ckernel_sfpu_sdpa.h`. The constant term rounds to FP32 1.0000001192092896. If this value survives the FMA and store, the exact-factor detector cannot exploit stationary peaks, and bypassing a zero difference changes old results. In particular, bypassing only when *all* rows have zero difference could make a row's answer depend on a later row in its tile. A separate study replaces the full-page correction with the same accurate exponential used for scores. That makes an unchanged row receive the exact mathematical factor one whether any other row has a record or not. Check each optimizing path bit for bit against this new control and compare both controls against FP32 SDPA at actual projected rows, near the context limit, on split chunks and on tails. No relaxation of the original comparison. The 16-vector accurate exponential costs up to ~6 ms above the original eight-vector correction if run on every page and head. Running it for only changing heads could recover ~20–30 ms of the original 155.04 ms. Estimate 0.07 h implementation and 0.03 h testing.

LLK inspection 16:52:13–16:52:48 UTC, implementation 16:55:38–16:56:22 (combined 0.022 h). Host-only generation accepted all seven kernel trees. Use `python -m models.autoports.nemotron_cascade.tt.test_attention_unity`. No path selected by the deployed model.

### Post-fusion stage probes

Run 845e86d6bb7 in `20261226-170251-845e86d6bb7`, 17:02:51–17:04:20 UTC (0.025 device hours, 0.727 h queued). The default mixer passed all six short hidden-state projections, the aligned and unaligned 128 and 1,024 splits, 18 dynamic-length cases including fallback cases, KV bit comparisons and the long-context FP32 sweep. At T1024 after 1,047,552 rows, `profile_attention_prefill --reps 1` gave the following medians in ms.

| Configuration | Traced time | Saving vs baseline |
|---|---:|---:|
| Baseline | 155.176 | 0 |
| Repeated baseline | 155.231 | −0.055 |
| Resident KV | 155.034 | 0.142 |
| Drain KV | 88.085 | 67.091 |
| Minimal work | 2.126 | 153.050 |
| Fill calibration | 160.053 | −4.877 |
| Omit QK, retain handshakes | 151.483 | 3.693 |
| Omit PV, fill four slots | 144.333 | 10.843 |
| Omit exponential | 109.542 | 45.634 |
| Omit centering | 140.520 | 14.656 |
| Omit maximum | 147.138 | 8.038 |
| Omit sum repacking | 153.062 | 2.114 |
| Omit numerator correction | 128.287 | 26.889 |
| Omit prior factor, fill one slot | 149.577 | 5.599 |

The unchanged program measures only 0.14 ms slower than the resident control. QK now exposes 3.69 ms vs 14.45 ms of FPU work. The remaining visible costs include 45.63 ms of exponential work vs about 39.79 ms of SFPU issue for the 22-instruction loop, and 22.69 ms for maximum and centering together vs the 10.85 ms lower bound above. Estimates overlap.

The same run next executed the isolated raw exponential test on 409,600 FP32 values. Production passed with 3.795e−8 maximum absolute error, 7.435e−8 relative error and zero BF16 differences. The alternate degree-five sequence failed the strict 1e−6 limit, maximum absolute 0.138002 and relative 0.195168, with 394,652 BF16 differences. Only synthetic raw values ran. The shell stopped before the unrelated conditional correction tests, which were queued separately. No approximation was promoted. At the negative endpoint x = −ln(2)/2, omitting the last multiply-add predicts expm1(x)/x = 0.845111 instead of exp(x) = 0.707107, precisely the observed absolute and relative maxima. Move the independent underflow bias between the final floating-point multiply-add and integer exponent addition, with unchanged operation count, coefficients and error bounds. Predicted gain over that failed sequence is zero cycles. Diagnosis and edit 17:04:27–17:06:32 UTC, 0.035 h against a 0.05 h estimate.

### Reuse the eight active scale factors across tile pairs

Every tree merge reloads the same two 4 KiB factor tiles five times. At 32 bytes/cycle this costs 1,280 cycles per level before handshakes, or 6.64 µs in a seven-level reduction. The factors are also packed once and broadcast five times. A candidate keeps all four vectors of eight live rows across the two children in SFPU LREG4–7. The final load retires the column mask in LREG6 before using that register for scale data. Only copy and pack operations use the intervening machinery. No subsequent SFPU initialization may clear the four registers until all values are processed. With half-DST synchronization unchanged the four available tiles now fit two independent pairs. This cuts five broadcast preparations to one and five separate update handshakes to three. Estimate 7–13 µs/layer at B1 32,768. Combining with active-row factor calculation and short reads tests how much overlap remains.

The same scheme can cache the left scale only for subsequent pages in a stripe. Removing four 4 KiB factor loads and two handshakes offers at least 512 cycles of transfer headroom per noninitial page before setup. At B16 32,768, 16 private leaves and roughly 43 pages leave around 27 such updates per busiest worker. If bandwidth permits, target ~10–20 µs/layer. Preserve the distinct multiply and add operations and compare every output bit on all four ranks with the current production mixer. Estimated implementation 0.10 h and first device trials 0.06 h.

Planning 17:28:33–17:30:31 UTC, implementation and host verification 17:30:31–17:32:11, 0.061 h total. The ten distinct kernel trees generated with correct slot selections and child-only ownership. Use the current build as control before and after all candidates. The additional studies are `held` (remote and local tree updates), `pages` (within-stripe updates), `tree` (held with the short-transfer and eight-row variants), `whole` (also the within-stripe variant) and `whole_early` (publish maximum and denominator first).

### Immediate row addresses and stationary update results

Study 6aac47bfbe8 in `20261226-192358-6aac47bfbe8`, 19:23:58–19:25:34 UTC (0.027 h device, 2.325 h queued). Run `test_attention_exponential --against 3db8412e5c1 --reps 1 --options immediate direct sum late group add delta early`. All comparisons use identical queries, KV and page permutations. Times in ms, three trace samples each.

| Prefix | T | 3db control | 845e default | Immediate offsets | Grouped bypass | Fused difference | 3db repeated |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,193 | 1,024 | 2.620 | 2.596 | 2.518 | 2.598 | 2.567 | 2.614 |
| 32,768 | 128 | 0.993 | 0.963 | 0.938 | 0.965 | 0.957 | 0.990 |
| 32,768 | 1,024 | 6.352 | 6.135 | 5.956 | 6.079 | 6.021 | 6.323 |
| 131,072 | 1,024 | 21.366 | 20.769 | 19.743 | 18.899 | 18.649 | 21.381 |
| 262,144 | 1,024 | 41.347 | 40.120 | 38.157 | 34.661 | 34.112 | 41.303 |
| 1,047,552 | 1,024 | 160.265 | 155.275 | 147.087 | 124.228 | 122.366 | 160.237 |

All 40 immediate-offset rank comparisons matched the 3db control bitwise, including both extreme query gains, two gain-zero checks and the maximum context. Adopt the immediate addresses, saving 8.188 ms at 1M vs the 4–9 ms estimate. Verification of all stage-cut generators and both archived controls plus static activation 19:25:39–19:26:46 UTC, 0.019 h vs estimated 0.04 h.

The combined *experiment* failed its final bitwise assertion. Both checks for actual +1 passed every output comparison but cost 155.794 and 155.796 ms at 1M. The zero-difference bypasses failed 32/40 rank comparisons each, matching the nonunit constant-term prediction. At 1M the delayed and grouped paths each changed 15,555/1,048,576 BF16 values per rank at maximum absolute difference 0.00003052. Delayed correction took 124.362 ms, the SFPU add-only path 140.454 ms and early PV 122.927 ms. None of these bypasses are enabled by this result. The independent exact-unity study combines immediate offsets with a corrected, per-row reference and now permits jointly measuring the fused difference and early PV. A speedup while changing numbers still needs full-model validation.

### Preserving the prior correction factor

At a stationary maximum, the observed LLK polynomial's rounded constant is 0x3f800001. Preserve its multiply even when all differences are zero. A ten-instruction arithmetic body with one row-counter increment per two vectors uses 11 replay entries. For the four numerator tiles and denominator, 80 repeats per head need at least 880 cycles or 12.43 ms at 1M. Arithmetic alone costs up to 2.26 ms more than adding without scaling, but a contiguous multiply-add traversal eliminates factor loads, broadcasts and scale exponential calls. The earlier add-only path saved 14.82 ms. Target 8–14 ms with the original rounding. Check a second variant with the difference fused into maximum and the first PV overlapping the last exponential.

Independently, index all addresses in the ordinary rescaling path using the same advancing row counter as the maximum. Five tiles by eight bands by eight dynamic current-state loads and stores is 320 addresses per head. Removing two issue cycles per address could save up to 9.04 ms and a single broadcast initialization instead of three may save a further 1–2 ms. Target a combined 4–8 ms. This path uses no data-dependent condition.

Estimated setup and testing 0.10 h. Design 19:28:38–19:29:48 UTC and implementation plus generated-source checks to 19:31:37 (0.050 h). Use `test_attention_exponential --against 845e86d6bb7 --reps 1 --options indexed indexed_once fixed fixed_early`. None of these paths are selected in the model by this study.

### Counted tails beyond T128, 19:52 UTC

Opt-in `CASCADE_LONG_TAILS=1` reads metadata word 2 as the valid length
129 through capacity when word 6 equals 1 on T256, T512 and T1024.
Shorter calls retain the ordinary T32 or T128 path. A single T1024
at context 32,768 previously took 5.96 ms compared with approximately
0.96 ms for T128. Replacing seven or eight separate launches could save
0.76 to 1.72 ms per mixer near that point. Padding and the two serial
worker assignments can reduce that gain, particularly for shorter tails.
The inactive tile write loop covers every unused whole tile exactly once
for every supported tail size on both grids in a host enumeration.
The device probe compares active output bits and full shuffled KV bytes
across all four ranks against T128 launches, checks NaN-padded inputs
produce zeroed inactive outputs and measures dense FP32 agreement.
Implementation estimate 0.05 h, initial implementation 0.046 h.

### Decode QK and PV in full DEST

Full-page QK has four FP32 tiles and eight live rows. Keeping all four
in DEST through maximum, centering and exponentiation skips 16 KiB of
writes, 32 KiB of raw score reloads and two reloads of a broadcast
maximum, about 1,792 cycles at 32 B/cycle. The baseline SFPU maximum
processes four times as many rows and uses separate launches for
centering and scaling. Eliminating their overhead could add ~1,500
cycles. Keeping PV in DEST through the numerator update saves a further
32 KiB of round-trip traffic, 1,024 cycles. Expect 2.5–4.5 µs per
compute-limited complete page, or up to ~100 µs at B16 per layer at
32K after allowing some memory contention. At B1 32K three pages leave
about 5–12 µs per layer. Full synchronization may slow tree and head
steps, so compare it separately. Keep the original masked path,
FP32 online correction, per-page denominator reduction order and
all original bitwise checks. Estimate 0.12 h, start 19:56:28 UTC.

Implementation and host generation through 19:58:30 UTC, 0.034 h.
The test-only descriptor supplies full synchronization when selected.
`test_attention --score-studies sync qk pv` generates three independent
copies of the active kernels and compares their outputs with the
original half-sync layer at the beginning and end of the run.

### Direct placement of left subtrees

At B16 and 32K, each worker processes 16 virtual leaves. Copying each
of 15 completed left subtrees into its stack bank transfers 737,280
bytes in L1. That is 17.07 µs at 32 B/cycle, excluding synchronization.
Instead, pack the last page of an even leaf to bank 37, or complete the
last merge of an odd leaf directly into the next stack slot. Retain the
usual parity on the rightmost leaf of each worker. Expect 17–30 µs at
B16 and 4–8 µs for four users, no B1 benefit. The private host simulation
covered all 1,516,605 valid worker assignments for 1..8,193 pages and
6..96 dyadic slots, checked no occupied stack slot is overwritten,
the same ordered final leaves and parity, and no unconsumed state.
Probe with `--score-studies stack sync qk pv joined`, where the first
uses the original half-sync arithmetic and the final uses both changes.
Estimate 0.05 h, implementation and host checks 20:01:14–20:02:01 UTC
(0.013 h).

### Decode scale and transfer experiment

Run a0586a133f2, snapshot `20261226-201050-a0586a133f2`, 20:10:50–20:15:46 UTC after 0.753 h waiting. Reproduce with `test_attention --layers 19 --tokens 32 --batch 16 --every-row --positions 0 127 128 32768 --profile 0 4096 32768 --reps 3 --merge-studies short early held pages factor both overlap tree whole whole_early`. All ten candidates and the repeated baseline matched the original bits for real and synthetic outputs. Every synthetic B16 row also matched B1 across all four ranks and all comparisons passed the FP32 checks. Values are whole-layer medians in µs.

| Variant | B1 0 | B1 4096 | B1 32768 | B16 0 | B16 4096 | B16 32768 |
|---|---:|---:|---:|---:|---:|---:|
| Control | 77.650 | 104.137 | 153.216 | 121.033 | 234.810 | 818.031 |
| short | 77.486 | 103.965 | 153.889 | 120.874 | 238.392 | 822.935 |
| early | 77.198 | 101.764 | 152.209 | 119.562 | 234.560 | 818.179 |
| held | 77.875 | 95.043 | 143.519 | 120.515 | 231.207 | 806.231 |
| pages | 77.794 | 103.857 | 153.181 | 120.146 | 233.778 | 812.626 |
| factor | 77.390 | 100.206 | 148.542 | 118.338 | 236.451 | 813.901 |
| both | 77.431 | 100.689 | 150.356 | 117.483 | 237.410 | 817.406 |
| overlap | 76.873 | 97.925 | 147.951 | 118.750 | 236.620 | 816.287 |
| tree | 77.226 | 92.007 | 139.667 | 116.877 | 226.623 | 796.540 |
| whole | 76.954 | 91.959 | 139.749 | 120.215 | 226.429 | 793.784 |
| whole_early | 77.376 | 89.536 | 137.109 | 119.502 | 224.592 | 794.599 |
| Repeat | 77.136 | 103.424 | 152.572 | 121.188 | 233.601 | 826.604 |

Device time 296.1 s (0.082 h).

Estimated device time 0.06 h each for transfer and retention. The isolated short reads regressed B1 at 32K by 0.67 µs against a 3.15 µs traffic bound. Early publication recovered 1.68 µs over short reads. Holding the factors saved 9.70 µs (7–13 expected), using only eight scalar rows saved 4.67 µs (3–5 expected), and holding within-page factors saved 5.41 µs at B16 (10–20 expected). The combined `whole_early` variant saved 16.11 µs at B1 and 23.43 µs at B16 at 32K. Select it for the next combined trials. Keep CB27 allocated for archived comparisons, though the two tree factors now live only in the SFPU. Host generation checks verified archived variants match all four source files in the original snapshot. Analysis and promotion work 20:12:46–20:14:24 and 20:15:49–20:16:15 UTC, 0.034 h vs 0.07 h estimated.

### Counted tails and immediate address verification

Job `20261226-210106-25575d328f9` from 21:01:06–21:02:05 UTC
(0.016 h on device after 0.756 h waiting). The 31 long-tail and
fallback cases gave exactly the same active BF16 output and all
shuffled KV bits as full T128 launches and their final partial T128
launch. Inactive output rows were zero despite NaN inputs. All 18
short-tail and fallback cases against T32, seven standard split
comparisons, and the six real layer checks passed. The candidate and
old control also matched every output bit in all 30 rank groups for
the ordinary and extreme-gain tests. Measured prefill mixer ms follow.

| Prefix | Rows | 845e86d6bb7 | 25575d328f9 | Repeated control |
|---:|---:|---:|---:|---:|
| 32,768 | 128 | 0.975 | 0.931 | 0.971 |
| 32,768 | 1,024 | 6.169 | 5.895 | 6.167 |
| 131,072 | 1,024 | 20.720 | 19.741 | 20.722 |
| 1,047,552 | 1,024 | 155.298 | 146.925 | 155.260 |
| 8,193 | 1,024 | 2.586 | 2.515 | 2.578 |
| 262,144 | 1,024 | 40.061 | 38.132 | 40.144 |

The job then exited 1 before the independent experimental unity
comparison. The CPU fixture took a 1,024-row tail view of each of
four rank projections. Flattening those slices with torch.view
failed on noncontiguous strides. ba47f063f2c uses reshape for
upload staging, preserving every comparison. Diagnosis, fix and
requeue 21:02:05–21:02:44 UTC (0.011 h against 0.02 h estimated).

### Exact correction results and joined candidate

Snapshot `20261226-212837-ba47f063f2c` used 74.02 s (0.021 h)
after 0.432 h waiting. The original control at 845e86d6bb7, active
candidate and four arithmetic studies passed every bitwise output
comparison on all ten input sets and four ranks. Times in ms.

| Prefix | Rows | Active | Indexed | Once | Fixed | Fixed early |
|---:|---:|---:|---:|---:|---:|---:|
| 8,193 | 1,024 | 2.511 | 2.468 | 2.461 | 2.516 | 2.441 |
| 32,768 | 128 | 0.929 | 0.910 | 0.917 | 0.936 | 0.903 |
| 32,768 | 1,024 | 5.895 | 5.762 | 5.726 | 5.870 | 5.635 |
| 131,072 | 1,024 | 19.744 | 19.111 | 18.989 | 18.845 | 18.100 |
| 262,144 | 1,024 | 38.129 | 36.851 | 36.737 | 35.672 | 34.202 |
| 1,047,552 | 1,024 | 147.049 | 141.809 | 141.282 | 132.842 | 127.328 |

At the limit the archived control took 155.394 and 155.462 ms.
Indexing once saved 5.77 ms against 4–8 predicted. Fixed-factor
multiplication saved 14.21 ms against 8–14. Starting PV early
and combining scaled difference with maximum saved a further 5.51 ms.

The independent exact-unity experiment subsequently failed on the
first projected 8K history. Its control changed 68/4,194,304 BF16
values. Group and delta matched the new control. The combined variant
failed FP32 comparison at PCC 0.985055, relative error 0.185909.
The second early grouped PV used upper DEST slots still occupied by the
last head's exponentials. c63c2dd3bdf clears those four slots after
packing. The fixed-factor path never issues this second grouped PV,
so its source is unchanged. Diagnosis, edit and host checks
21:29:51–21:31:03 UTC (0.020 h vs 0.05 h estimate).

The next candidate exposes `CASCADE_FIXED_PEAK=1` only for 256,
512 and 1024 query traces. T128 and T32 keep the original control.
The option preserves the existing scaled exponent and its bit pattern
at zero. It leaves all masked pages and reduction topology unchanged.
`test_long_tails` explicitly selects the unmodified static control
when capturing its second set of traces. Test generation preserves
the archived probe bodies. Estimate 0.10 h implementation, 0.07 h
device. Source and host checks from 21:31:14–21:33:47 UTC, 0.043 h.

### Exact against the original and corrected controls

Snapshot `20261226-215037-c63c2dd3bdf` completed 21:50:37–21:53:13 UTC
(0.043 h on device after 0.326 h waiting). The fixed branch and the
corrected-unity branch each ran against its own arithmetic control.
All 100 rank groups matched their respective controls, all 80
split and KV comparisons passed, and each projected checkpoint
history also passed the FP32 checks. Each corrected branch therefore
preserves its *own* reference operation. Only the first family
preserves the original output. Times below are medians in ms with
T1024 and 1,047,552 prior tokens.

| Control | Mode | ms | BF16 changes against original on six projected 8K histories |
|---|---|---:|---:|
| Original | Reference | 146.997 | 0 |
| Original | Indexed once | 141.355 | 0 |
| Original | Fixed multiply | 132.551 | 0 |
| Original | Fixed multiply, early PV and fused difference | 127.071 | 0 |
| Original | Reference repeat | 147.020 | 0 |
| Corrected | Reference | 150.292 | 410 |
| Corrected | Grouped PV | 116.941 | 410 |
| Corrected | Grouped PV and fused difference | 115.005 | 410 |
| Corrected | Grouped PV, early PV and fused difference | 113.782 | 410 |
| Corrected | Reference repeat | 150.341 | 410 |

The joint corrected case passed after clearing the upper half of
DEST before the second grouped PV. Corrected means a full-page
factor of exactly 1 for an unchanged peak. The denominator here is
25,165,824 BF16 values. This test does not establish equivalence
on all model logits. At 32K T1024 the fixed early path beat the
corrected grouped early path 5.645 to 5.802 ms. At 131K the corrected
path took 17.685 ms vs 18.092 for fixed. At 1M the corrected path
saved a further 13.289 ms over fixed. The original repeated-control
gain was 19.949 ms at 1M. Proceed with the fixed-factor implementation
for the joined tests. No changed arithmetic is selected by these runs.

### Short polynomial verification

The same snapshot tested 409,600 raw FP32 centers on every chip after
the scheduling fix. Measured raw errors use FP64 host exp. The
projected comparison uses the six real weight sets and the 1M
comparison uses synthetic queries, all measured against original BF16.

| Degree | Raw maximum absolute / relative | Raw BF16 changes | Projected changes / 25,165,824 | 1M changes / 4,194,304 | T1024 at 1M ms |
|---|---:|---:|---:|---:|---:|
| Original | 3.795e−8 / 7.435e−8 | 0 | 0 | 0 | 146.896 |
| 5 | 1.187e−7 / 1.890e−7 | 2 | 1,854 | 22,604 | 138.204 |
| 4 | 4.138e−6 / 5.377e−6 | 174 | 80,564 | 118,704 | 134.627 |

The degree-five and degree-four variants saved 8.692 and 12.269 ms
respectively. Relative differences in the BF16 outputs at the limit
were 0.000146 and 0.000383. Each passed its raw error, underflow,
split, cache and FP32 projection checks. Combining either polynomial
with corrected unity would require a separate accuracy qualification.
The production candidate retains the original probability exponential.
Result analysis 21:53:13–21:53:59 UTC (0.013 h vs 0.03 h estimated).

### Full correction trial

`CASCADE_UNITY=1` opts into the probability kernel's accurate FP32
exponential for every online correction. Includes complete and masked
pages and both sides of all tree merges on prefill and decode. The
eight active decode heads require four SFPU iterations per face.
`CASCADE_UNITY=2` uses eight per face and the straightforward
ungrouped update for a bitwise control. Zero leaves the current
arithmetic in place. Packed T128 and T32 traces use the same correction
and are the short-split controls. Estimate a further 13 ms per T1024
at the limit. Additional work over seven decode merge levels is
bounded by 14 calls × (eight 22-instruction vectors plus setup),
roughly 2–4 µs at 1.35 GHz before subtracting the replaced polynomial.
Per-page updates add one such call. Verify this separately on B1/B16
before choosing a production default.

The two arithmetic modes each run their own strict split, rank and
cache checks. An optional independent comparison of 31 final prompt
and 93 forced decode positions measures drift to the original
arithmetic. It does not provide a substitute for FP32 qualification.
Setup estimate 0.14 h, device 0.18 h across three slots. Source work
21:54:34–21:58:25 UTC, 0.064 h.

### Exact production implementation

Snapshot `20261226-220514-f891a3616a1`, `CASCADE_FIXED_PEAK=1`,
compared against the archived static kernels of `c63c2dd3bdf`. Ten
isolated cases across all four ranks matched bitwise before and after,
including all-zero queries, extreme gains and unaligned starts.
These T1024 medians use synthetic BF16 queries and shuffled KV pages.

| Prefix | Original ms | Fixed peak ms | Original repeat ms |
|---:|---:|---:|---:|
| 8,193 | 2.514 | 2.439 | 2.512 |
| 32,768 | 5.889 | 5.632 | 5.883 |
| 131,072 | 19.685 | 18.078 | 19.725 |
| 262,144 | 38.051 | 34.100 | 38.044 |
| 1,047,552 | 146.999 | 127.055 | 146.987 |

At the last 1024 tokens the measured 19.944 ms reduction matches
the forecast from the generated kernel (19.949 ms). The T128
control at 32K took 0.934, 0.939 and 0.937 ms. All 35 isolated
splits reproduced every active output and the whole KV allocation.
The full joined model with counted traces matched the original
static traces on 20,316,160 logits across 31 cases, four complete
1,031,979,008-byte cache comparisons, a packed batch of three,
snapshot restore, seeded draws and eight headless continuations.
Mean headless T1024 time at prefix zero was 119.533 vs 119.435 ms.
Device wall 22:05:14–22:08:29 UTC, 0.054 h vs 0.07 h estimated
after 0.200 h in queue.

These joined cases end by position 1,313. At that length, 12
stripes can assign every page to a separate core. The new
`test_long_tails --long-prefix 16384` mode also compares two full
16K prompt runs, their caches and three further tails of 255,
511 and 1023 tokens. This exercises multiple complete pages
per stripe and a second pass on the 96-leaf decode tree.
The additional three prompts and nine forced decode rows enter
the paired drift test. Estimate 0.04 h implementation and 0.01 h
additional device per build. Source and host checks 22:05:53–22:07:08
UTC (0.021 h). Timing analysis and write-up 22:08:29–22:09 UTC,
approximately 0.01 h.

### Exact power-of-two scale probe

The existing 22-instruction PACK replay finishes by extracting the
reduced result's exponent, adding a signed integer and writing the
new exponent with an underflow guard. Try a multiplication by a
normal exact power of two instead. Keep the same rounding, two
range-reduction terms and six Horner multiply-adds. The scaled
polynomial is in [0.707, 1.415] for unsaturated arguments.
For integer shift −127 or below even its upper bound is smaller
than the least normal FP32 value. For −126 and a polynomial below
one, rely on the normal product's flush to zero only after proving
that branch matches at the raw-bit level. Clamp both the scale and
the reduced argument (or polynomial result) on large negative
inputs to avoid invalid products. Two schedules test whether
initializing a scale early hides the final multiply latency.

One fewer replay slot across 268,435,456 vectors per chip yields
1.81 ms at 1.35 GHz and 110 cores before stalls or overlap.
Avoiding three dependent instructions could save up to 7.23 ms.
`test_attention_scale` exercises the existing 409,600-value error
test and then compares every FP32 bit on a second 409,600 values,
including 131,072 across the normal/subnormal transition. It then
uses all four ranks of the ordinary prefill program. No model or
arithmetic defaults change. Estimate 0.08 h source, 0.03 h device.
Study 22:15:08–22:18:49 UTC, 0.061 h including the queue wait.

### Corrected online factors through decode

`20261226-222653-de446a08bca` compared `CASCADE_UNITY=1` with the
ungrouped corrected control. The short programs and decode also
use the corrected factors. The grouped and ungrouped corrected
variants matched every BF16 bit across the six 8K projection
histories, all ten isolated trials on four chips and 60 unaligned,
full and partial splits (22 against T32, 38 against T128).
Every split's full KV allocation matched. Maximum tested prefix
1,047,552 followed by 1024 queries. All six original layers
passed the FP32 residual tests.

| T1024 prefix | Fixed peak ms | Ungrouped corrected ms | Grouped corrected ms | Repeat corrected control ms |
|---:|---:|---:|---:|---:|
| 8,193 | 2.439 | 2.549 | 2.513 | 2.546 |
| 32,768 | 5.632 | 5.996 | 5.809 | 6.024 |
| 131,072 | 18.078 | 20.117 | 17.648 | 20.141 |
| 262,144 | 34.100 | 38.813 | 32.073 | 38.860 |
| 1,047,552 | 127.055 | 150.237 | 113.435 | 150.385 |

Fixed timing is from f891a3616a1 above. The additional saving at
the limit was 13.620 ms vs 13 ms forecast. Linear interpolation
between the measured gains, anchored at zero for an empty prefix,
across 1024 chunks × six attention layers estimates cold 1M savings
of 57.68 s for fixed vs original, plus 37.00 s for corrected vs
fixed. By 32K the corresponding estimates are 25.7 ms saved and
19.8 ms lost. These extrapolations use independent Gaussian data.
Actual prompts can have different rates of maximum changes.

| FP32 comparison | Fixed arithmetic | Corrected |
|---|---:|---:|
| Mean relative error, 24 projected 128-row samples | 0.002114171 | 0.002114204 |
| Worst relative error | 0.0028686 | 0.0028686 |
| Worst PCC | 0.99999422 | 0.99999422 |
| Max absolute | 0.049595 | 0.049595 |
| Synthetic 1M T1024, relative on 8 rows | 0.0017617 | 0.0017620 |
| Synthetic 1M T1024, max absolute | 0.000017 | 0.000017 |

Corrected changed 532/25,165,824 projected BF16 values relative
to the original. This exceeds the earlier 410 because masked
updates and both tree factors now also use the accurate
exponential. There is no material FP32 improvement on these
samples. Prefer fixed when the priority is retaining exact
logits across builds. Corrected requires separate qualification.

Decode changed its corrections at every site. The corrected
8-head path matched all bits from a full 32-row corrected control.
B16 at 0, 127, 128, 4096 and 32768 matched all 16 individual
B1 launches for all three variants. B1 at 1,048,575 prior tokens
reached PCC 0.99999845, relative error 0.0017198 and maximum
absolute 0.000011. B1/B16 full attention layer at 32768 cost
132.521/789.868 µs against 133.809/796.573 and 133.331/797.052
in the two all-row controls. This comparison isolates active
row count within the corrected arithmetic. Device time
22:26:53–22:29:21 UTC (0.041 h after 0.307 h queued).
Analysis and documentation 22:28:14–22:30:30 UTC, 0.038 h vs
0.04 h estimated.

### Selection after the joined 16K comparison

`20261226-225913-9aa1e408a00` used the original BF16 expert
default with `CASCADE_FIXED_PEAK=1` and `CASCADE_UNITY=0`. A cold
16,384-token prefill matched the unmodified control on every
final logit and on all 1,220,722,688 bytes of the KV, convolution
and SSD allocation. Across 34 tails all 22,282,240 compared logits
and five additional complete cache snapshots matched exactly.
Each trial included the three decode continuations, alternate
trace schedule, restore and seeded sampling. The 16K pair took
2.0292 and 2.0358 s. Headless T1024 at prefix zero averaged
119.240 and 119.087 ms. No substantial gain was expected there.
Wall 22:59:13–23:02:17 UTC, 0.051 h after 0.498 h queued.

Select fixed peak for 256, 512 and 1024 tokens. Leave 32 and
128, packed queries and decode unchanged. `CASCADE_FIXED_PEAK=0`
restores the original. Corrected unity remains opt-in. The
historical `test_attention_unity` probe explicitly uses the
ungrouped original control regardless of the current defaults.
Selection and reporting 23:02:17–23:03 UTC, about 0.012 h.

### Arithmetic comparison in full attention decode

`20261226-232707-9aa1e408a00`, same programs, active-head policy,
weights, seeds and inputs, fixed peak enabled on prefill only.
Mode 0 keeps the original page and tree factors. Mode 1 uses the
corrected exponentials. Each entry is the median of five
measurements of six two-step traces, µs per complete layer.

| Batch | KV before step | Original | Corrected | Original repeat |
|---:|---:|---:|---:|---:|
| 1 | 0 | 70.936 | 71.255 | 71.011 |
| 1 | 4096 | 81.852 | 83.746 | 81.718 |
| 1 | 32768 | 127.520 | 129.401 | 127.741 |
| 1 | 131072 | 244.905 | 245.881 | 245.096 |
| 1 | 1048576 | 1348.418 | 1347.131 | 1343.954 |
| 6 | 4096 | 122.273 | 124.704 | 123.255 |
| 6 | 32768 | 361.585 | 363.049 | 362.278 |
| 16 | 0 | 117.973 | 115.084 | 117.959 |
| 16 | 4096 | 222.985 | 225.867 | 222.670 |
| 16 | 32768 | 789.379 | 788.450 | 786.329 |
| 16 | 131072 | 2625.302 | 2615.452 | 2622.649 |
| 16 | 1048576 | 19536.888 | 19414.625 | 19547.891 |

At 4K and 32K with one or six users the extra cost across six
layers is approximately 6.7–11.8 µs per step relative to the
bracketing controls. The earlier Diamond 198, Pro 30, Terminal and
τ³ runs together used about 1.15 million decode steps. At this
increment the extra cost would be 8–14 s, before the effect of
changing logits and output lengths. This estimate is illustrative.
It does not assume these four measurements cover every batch and
context. At B16 and 1M corrected saves 0.767 ms per step. All
B16 and B6 output rows matched solo, and synthetic B1 with 1,048,575
prior tokens gave relative L2 0.0017198 in both modes with
PCC 0.99999839 vs 0.99999845. Keep fixed as the default for
frequent B1 and B6 decoding, short prompts and unchanged logits.
Timing of the full test 23:27:07–23:30:32 UTC, 0.057 h after 0.413 h
queued. Estimate 0.07 h. Analysis 23:30:32–23:31 UTC, about 0.01 h.

### Direct stack and complete-page decoder fusion

`20261226-234745-9aa1e408a00` compared a0586a133f2 and current
controls to each isolated option. Median complete layer time
in µs over five samples, each with three two-step trace replays.

| Variant | B1 0 | B1 4K | B1 32K | B16 0 | B16 4K | B16 32K |
|---|---:|---:|---:|---:|---:|---:|
| a0586a133f2 | 72.098 | 96.950 | 144.989 | 118.974 | 233.023 | 818.049 |
| Current | 72.186 | 82.855 | 128.737 | 119.271 | 223.450 | 787.360 |
| Stack only | 71.468 | 83.247 | 129.015 | 117.431 | 220.892 | 782.641 |
| Full DST only | 72.053 | 83.995 | 131.777 | 118.389 | 229.982 | 795.915 |
| Full DST, QK | 71.560 | 81.400 | 124.733 | 119.157 | 213.573 | 752.130 |
| Full DST, QK and PV | 72.826 | 82.568 | 125.350 | 118.874 | 214.026 | 740.953 |
| Full DST, QK, PV, stack | 72.273 | 82.667 | 125.645 | 117.426 | 210.585 | 736.967 |
| Current repeat | 71.834 | 82.842 | 129.321 | 119.664 | 224.338 | 789.105 |

Eight variants matched on all four ranks, 32 FP32-golden rows
at layer 19, B16 including masked, complete and multiple pages
and B1 at position 1,048,575. Each active B16 row matched its
independent B1 replay and every written K and V matched the
projected inputs. Directly saving completed left subtrees into the
stack avoids copying six FP32 tiles per saved state. Keeping QK
in DST until the probability pack recovered most of the improvement.
The same on PV and direct stack gained a further 15 µs at B16
and cost 0.91 µs at B1. Favor the combined trial for multiuser
throughput. Expected full-layer gains 3.38/51.27 µs B1/B16 at
32K from midpoint controls, pending paired production tests.

Study 23:47:45–23:51:52 UTC, 0.069 h after 0.287 h queued.
Production opt-in implementation estimate 0.08 h source and
0.07 h device. Use `CASCADE_FUSED_GQA=1` to select this trial.
Source and analysis 23:50:50–23:53:34 UTC, about 0.046 h.

Use `python verify_attention_stack.py` on a CPU. The fixture
compiles the actual page traversal, published-bank selection and
dyadic assignment functions against a checked array of circular
buffer slots. It tracks ordered intervals and verifies every
occupied bank, parent/child alignment, final active bank and
consumption. All 1,516,605 valid worker assignments in each
arithmetic layout passed, including every 1..8193 page count
and every dyadic group size. This is a host traversal test.
It does not simulate the Tensix arithmetic. The five generated
study sources still matched the 9aa1e408a00 snapshot byte for
byte after moving the header. Source and CPU checks
23:57:40–23:58:40 UTC (0.017 h, estimated 0.04 h).

### Power-of-two boundary fixture

`20261227-000843-923f97a2596` passed the 409,600-value raw error
checks for both 21-instruction sequences. Maximum absolute
error 3.795e−8 and relative 7.435e−8, zero changed BF16 values,
matching the control. The next independent check stopped on
the fixture's size assertion. The boundary-window addition
promoted int32 words to int64, then exposed both halves of each
word in a float32 view. This gave 425,984 inputs. Construct
the offsets as int32. The same host check then produced the
intended 409,600 nonpositive values. No edge comparison or
production timing ran before this repair. Device 7.00 s
(0.002 h) after 0.281 h queued. Diagnosis and host check
00:08:49–00:09:10 UTC, about 0.006 h vs 0.02 h.

### Production full-DST decision

`20261227-001354-12aea6fffbf` exercised the actual candidate via
`test_attention --fused-pair --layers 5 12 19 26 33 42 --tokens 32
--batch 16 --every-row --positions 0 127 128 4096 12287 12288 32768
--extra-cases 1,1048575 --profile 0 4096 32768 131072 1048576 --reps 3`.
Times are entire attention layers including the two projections.
The final column multiplies the per-layer saving relative to the
midpoint of controls by six. A negative means a slowdown.

| Batch | Prior KV | Original µs | Full DST µs | Repeat original µs | Six-layer saving µs |
|---|---:|---:|---:|---:|---:|
| 1 | 0 | 72.052 | 71.760 | 70.990 | −1.434 |
| 1 | 4096 | 83.039 | 82.376 | 82.629 | 2.748 |
| 1 | 32768 | 129.270 | 124.892 | 128.868 | 25.062 |
| 1 | 131072 | 245.427 | 235.011 | 246.015 | 64.260 |
| 1 | 1048576 | 1359.981 | 1289.134 | 1356.635 | 415.044 |
| 16 | 0 | 120.053 | 118.308 | 119.335 | 8.316 |
| 16 | 4096 | 224.177 | 210.232 | 225.022 | 86.205 |
| 16 | 32768 | 793.001 | 739.158 | 788.505 | 309.570 |
| 16 | 131072 | 2619.096 | 2507.698 | 2613.250 | 650.850 |
| 16 | 1048576 | 19568.839 | 18726.219 | 19484.901 | 4803.906 |

Measured 32K layer gains 4.177 and 51.595 µs vs forecast 3.38
and 51.27. Both control comparisons passed bitwise. All 192 golden
rows and the synthetic cases passed their FP32 checks. Each of the
21 B16 packs matched solo on every row. A further
`test_attention_batch --sdpa 127 4096 32768 --mixed --reps 4`
matched all 60 synthetic rows and all ten groups of packed or
sparse requests with positions at KV page and worker-count
transitions. B6 at 4096/32768/131072 took 120.445/336.460/1024.087
µs. The six-user Pro workloads ran in 532.837/699.782/912.100 µs.
No additional L1 circular buffers. Use full DST by default and
`CASCADE_FUSED_GQA=0` for the original. This changes only the
ATTENTION layer. No exponent or tree order changed.

Device time 00:13:54–00:18:03 UTC, 0.069 h after 0.085 h queued.
Analysis and selection 00:16:52–00:18:39 UTC (0.030 h including
waiting for the remaining sparse cases, 0.03 h estimated).

### Remaining bitwise opportunities at one million tokens

Piecewise trapezoids through the measured fixed-peak T1024 times
at prefix 8,193 through 1,047,552 above, with zero cost at prefix
zero for sizing, sum to about 398 s for 1,024 chunks and six
attention layers. Adding 110 ms per chunk for the rest of the
forward pass (109.864 ms headless at short prefix on 296a33e7a88)
gives ~511 s. This is an estimate using synthetic KV pages.
It omits serving overhead and the dependence of stationary maxima
on the prompt. A further 5% end-to-end improvement needs about
25.5 s, or 8.3 ms per mixer on the last T1024 assuming a linear
gain with prefix length.

* There are 768 four-head stripes in seven waves on 110 workers.
  Two workers split a single four-head task. The last wave is
  already close to full. On 845e86d6bb7 removing the KV reads
  saved just 0.142 ms before the recent math reductions. The
  measured read-only time of 88.085 ms is still well below
  127.055 ms. Changing KV reuse alone is unlikely to help.
* The existing schedule overlaps three QK products and one PV
  product with four exponential passes. Consider scaling the
  old stationary state on PACK while MATH runs the next PV,
  storing the scaled state separately and using L1 accumulation
  for the addition. Both operations must round independently.
  At most 3/4 of a 14.45 ms PV floor remains to hide, and removing
  two SFPU instructions across five tiles saves up to 4.52 ms of
  issue. This requires five extra FP32 tile writes per head per
  page, about 9.04 ms at 32 bytes/cycle per core. If serialized
  this leaves 6.3 ms before the stationarity fraction, branch
  and format costs. Four PV tiles leave only four free slots
  for those five tiles. With the earlier 84% illustrative
  stationarity rate this looks like less than 5 ms. It would
  need a different synchronization schedule to hide those writes.
* Two separately rounded operations center and scale a vector.
  A load macro folding two of the four load, arithmetic and
  store instructions would save 3.62 ms at ideal issue across
  268,435,456 vectors. Folding one load into the max comparison
  would save another 1.81 ms. Immediate offsets already saved
  8.19 ms of the earlier 22.69 ms exposed by the two skip tests.
  The old issue gap is therefore mostly gone.

These are sizing estimates with overlapping costs. No single
bitwise alternative above looks likely to recover 8.3 ms. Leave
corrected unity off. At 1M its extrapolated ~37 s saving comes
with changed BF16 activations and higher short-context costs,
without a clear FP32 gain. No joined cross-arithmetic or corrected
packed-prompt comparison was performed. All selected defaults
above use the original factors.

Estimate 0.09 h. Design review, calculations and draft from
00:23:15–00:28:32 UTC, 0.088 h overlapping the queue.

### Exact exponent reconstruction decision

Run `20261227-003135-becf7444117` with `CASCADE_UNITY=0`,
`CASCADE_FIXED_PEAK=1` and `test_attention_scale --reps 1`.
All three algorithms gave raw maximum absolute error 3.795e−8,
relative error 7.435e−8 and zero BF16 differences on 409,600
inputs. A further 409,600 boundary inputs, including 131,072 near
the normal to subnormal transition, matched the original FP32 bits
on every rank. All 40 four-rank attention comparisons were exact,
including zero query, gains 40 and 32,000 and an unaligned prefix.
The following medians use three samples in ms.

| Prefix | T | Original | Late | Early | Original repeat |
|---:|---:|---:|---:|---:|---:|
| 32,768 | 128 | 0.932 | 0.924 | 0.930 | 0.934 |
| 8,193 | 1,024 | 2.436 | 2.425 | 2.456 | 2.440 |
| 32,768 | 1,024 | 5.640 | 5.589 | 5.579 | 5.624 |
| 131,072 | 1,024 | 18.046 | 17.885 | 17.897 | 18.104 |
| 262,144 | 1,024 | 34.155 | 33.732 | 33.752 | 34.177 |
| 1,047,552 | 1,024 | 127.028 | 125.533 | 125.489 | 127.341 |

The midpoint control gives incremental savings of 1.651 ms late
and 1.696 ms early, near the one-instruction 1.81 ms estimate.
The same trapezoid estimate gives 5.11 and 5.15 s respectively
for the cold 1M prompt, about 1%. Keep the 22-instruction
implementation. The 21-instruction alternatives remain isolated
to the tests. Neither went through joined qualification.

Board 00:31:35–00:32:12 UTC, 0.010 h after 0.226 h queued.
Analysis and documentation 00:32:12–00:32:52 UTC, ~0.011 h
against 0.02 h estimated.

### Maximum-context accuracy investigation, Dec 27 UTC

On a92c409a7b6 in `20261227-031414-a92c409a7b6`, the very first
logit at position 1,048,191 already has KL 0.20807 against the
FP32 trajectory and the wrong top choice. The first decode row
on each new page at 1,048,192, 1,048,320 and 1,048,448 gives KL
0.00137, 0.00101 and 0.01654 respectively. The largest scored
KL of 1.51337 is at 1,048,437, inside a page. These point
measurements give no evidence of an isolated last-page error.

**Addressing check.** The adapter receives one row of 8,192
one-based physical pages. Each prompt call overwrites table row
zero before replay when needed. Warmup has its own guard pages.
The 1,048,192 prompt tokens use 1,023 calls of 1,024 tokens
followed by 512 and 128. The 640-token tail is below the 641
cutover for the longer trace. Every prompt call in this fixture
starts on a 128-token boundary. The writer appends K and V before
a barrier and only then publishes metadata to the reader. B1
decode has 96 physical workers with one stripe each. The worker
owning the current page appends it before either NoC consumes the
last row. Physical page 8192 ends at tile 131087 and is addressed
with 32-bit indices. The 8193-page benchmarking override is off.

`python verify_attention_max.py` in 2740237ea65 compiled the
kernel schedule and mask helpers on CPU. The test models page
loops and linear addresses, runs the actual mask functions with
host copies and checks the expected bits. The three schedules
visited 263,761,113 main, 8,366,094 helper and 327,480 shorter
prompt pages per layer. All 262,048 query head tiles had exactly
one final causal mask. All 32,756 distinct prompt query tiles
and 384 decode calls matched the expected mask at every
row and column. The decode sweep traversed 3,145,344 pages,
visited each logical page once per step, had one append owner per
step and no tile-order or buffer-bound violation. This models
the addressing and leaves the device memory contents and actual
inter-core synchronization to be checked separately.

**Numerical check.** `max_attention.py` in 7626bff6c62 uses only
PyTorch and the original checkpoint. It verifies all captured
suffix K and V writes against both replicas, compares K, V and
prefill Q with the FP32 projection of the exact TT input, and
runs FP32 softmax on contiguous logical KV blocks. The sampler
is uninvolved. The decoder does not export Q or the mixed result.
For decode only, estimate Q by rounding RMS-normalized rows and
the projection to BF16. Compare the measured residual increment
after O with FP32 O of the replayed SDPA. A separate FP32 Q
path keeps the same K,V and `--exact-tail` also replaces the
captured suffix's K,V with projections in FP32. No path replaces
the older cached history. The independent CPU self-test covers
a shuffled page table and five causal rows over two paths with
unaligned boundaries, verified against torch SDPA. A separate
512-token synthetic fixture with layer 5 checkpoint weights and
a 256-row prefill slice gave residual update relative error
below 1e-5 on all four test positions.

Review, CPU diagnostic implementation, fixture and checks
03:24:53–03:28:29 UTC, about 0.060 h vs 0.10 h estimated.
The initial commit hook sorted imports. The subsequent commit
passed. Address check and interpretation 03:29:23–03:32:13 UTC,
about 0.047 h vs 0.06 h estimated. Estimate 0.08 h for the
captured-row sweep, depending on concurrent CPU work.

**QKV capture and key conditioning.** The 32K observer ran
as 8df9c01ca0f on the aligned cache in
`20261227-034023-8df9c01ca0f`. All 1,024 appended rows on
each of 6 layers matched the projected K,V in both copies.
Spot rows 31,744, 31,871, 32,766, 32,767, 32,768, 32,895,
32,896, 33,013, 33,023, 33,024, 33,151 include the prefill
boundary, every decode-page edge and an interior row. Across
24 prefill comparisons, the largest mixed-output relative
L2 error against FP32 attention on device Q,K,V was 0.004254.
Across 66 projection comparisons with the original O weights
and fixed cache, the largest relative error on the added
update was 0.005829. The L19 update changed by 0.03873
on row 32,768 when replacing suffix K and V with FP32 values.

The normalized coordinates 1,428 and 2,550 are among the three
largest columns of the norm-weighted K projection by L2 on every
layer. A constant subtracted from the K input merely translates
every key by one vector in real arithmetic. For each query the
same number is subtracted from every softmax score. Earlier
snapshots must use the same convention. In the CPU simulation
add the translation back after rounding K so all variants share
the earlier K cache exactly.

`calibrate_keys.py` and `max_condition.py` in 67d9656fc98
test 64 uniform random IDs (seed 914), 256 independent chat tokens
and a 2,048-token repeat of that calibration chat. Neither the
accuracy prompts nor the benchmark questions set the offsets.
Use medians of the last 256 available RMS outputs after gamma.
For channel 2,550 on L33 these offsets are -19.875, -32.5
and -2.46875, while the measured 32K suffix median is +113.75.
On L42 they are -75.5, -72 and -54.25 vs +85.91.
Long-position sign changes can magnify rounding if using
one fixed origin, particularly in the later layers.

The alternative is to retain the BF16 residual of the RMS
output on the two tiles containing these channels. Add two
matmuls to K only, then pack the final key to BF16. Two of 84
feature tiles serve four of 40 output tiles on each rank.
That adds 8 / 3,360 or 0.24% to QKV arithmetic, 2.38% to the
K-worker critical path. Each of those four workers reads an
extra 4 KiB per 32-token tile. A planning allowance of 1–3 µs
per decode layer is 6–18 µs per step, including the extra
SFPU work. Allow 3–6 µs per 128 prompt rows per layer, or
0.15–0.30 s over a cold million-token input. These are
estimates before measurement.

For the 32K capture, independently reproject the last 1,408
keys from the measured layer inputs. For each query merge
the earlier 31,744-token distribution with the causal suffix
using the two log partition sums. Replace just the K-induced
change in the residual while preserving other observed errors.
The reference reprojects Q, K, V and O in FP32, leaving the
old cache fixed. A direct PyTorch SDPA calculation gave the
same measured relative residual errors to within 7e-7.
This is a local sensitivity test. Six-layer root sum of
squares aggregates relative errors in six distinct hidden
states, without estimating downstream logits.

| Layer | Measured | All inputs rounded, simulation | Low part on 2 tiles | Low part on all 84 | Center pair, 2048 calibration | Exact suffix K |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | .00221 | .00220 | .00215 | .00214 | .00227 | .00213 |
| 12 | .00388 | .00401 | .00368 | .00369 | .00343 | .00337 |
| 19 | .00889 | .00798 | .00494 | .00474 | .00382 | .00339 |
| 26 | .00381 | .00360 | .00358 | .00355 | .00329 | .00270 |
| 33 | .00624 | .00496 | .00410 | .00420 | .00574 | .00239 |
| 42 | .00520 | .00502 | .00444 | .00431 | .00715 | .00346 |
| RSS | .01340 | .01214 | .00959 | .00946 | .01125 | .00724 |

The all-input limit uses an FP32 K-projection input, still
packing K to BF16. Exact K removes both quantizations. This
leaves the other errors untouched. The discrete rounding
steps can cause small reversals in individual layers.

The max-length observer at `20261227-034657-8df9c01ca0f`
matched all logits of the a92 adapter with zero maximum absolute
difference. All 16,000 projected rows matched both K,V replicas
in each of six layers. The first 32,768 positions of the two
goldens have the same IDs. Their entire stored nonduplicate
K and V prefixes were bitwise equal across the two independent
runs, 201,326,592 bytes.

Replay positions were 1,032,192, 1,048,191, 1,048,192, 1,048,437
and 1,048,575. The worst relative L2 mixer error at the two prompt
positions across six layers was 0.001939, or 0.003204 for one
head. Across all 30 comparisons the maximum residual increment
error versus FP32 O on fixed QKV was 0.006012, giving at most
0.003784 relative error on the hidden output. Correcting the
queried Q alone changed the projected update by at most 0.009569.
The 16,384-row K,V replacement had a much smaller effect than
at 32K, at most 0.000373. The largest attention score was
16,060.90 in L12. Every output was finite.

The sensitivity run tested positions 1,048,191, 1,048,192, 1,048,437,
1,048,470 and 1,048,575. RSS of the measured residual errors was
0.00696, unchanged to five decimal places by the sparse K correction,
the full precision projection input or FP32 keys. Subtracting a
fixed center gave 0.00697. Relative to the same Q,V, RSS due to
suffix K error alone went from 0.00022 to 0.00017 with two-tile
correction. Earlier K history is still fixed in this comparison.
Given the small measured bound here I left the correction and
centering out of the kernels. No device comparison of either change
was made.

Reproduce the CPU probes from the repo root with
`A=models.autoports.nemotron_cascade.tt`, `W` the pinned snapshot,
`L` and `M` the long and maximum observer job roots, and `C` a new
local calibration output path.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
nice -n 15 python -m "$A.calibrate_keys" "$W" "$C" --n 2048
positions=(31744 31871 32766 32767 32768 32895 32896 33013 33023 33024 33151)
nice -n 15 python -m "$A.max_attention" "$L" --weights "$W" --exact-tail --positions "${positions[@]}"
nice -n 15 python -m "$A.max_condition" "$L" "$W" "$C" "${positions[@]}"
nice -n 15 python -m "$A.max_attention" "$M" --weights "$W" --exact-tail --positions 1032192 1048191 1048192 1048437 1048575
nice -n 15 python -m "$A.max_condition" "$M" "$W" "$C" 1048191 1048192 1048437 1048470 1048575 --compare-prefix "$L"
```

The two replay computations took about 0.012 h of CPU wall time
in total vs 0.08 h estimated, excluding waiting for the captures.
K diagnosis, independent synthetic and passage calibration,
comparison and design from 03:45:30 to 04:01:49 UTC took about
0.272 h, overlapping other work and capture. Estimate was 0.16 h
for the diagnostic and 0.50 h for the optional production prototype.
No production prototype was committed for this bound.

**Full layer 5 control.** The complete FP32 trajectory through
layer 4 and its full K,V projections are available for layer 5.
With `E` the output directory of `reference.max_layers`, run
`nice -n 15 python -m "$A.max_first_key" "$M" "$E" "$W"`.
It streams 8,192-row blocks for the full projection control and
16,384-row blocks for FP32 SDPA. The five queries match the
maximum-length replay above, including the worst-KL position.
Four fall in the independent `5.pt` reference and all four
agree with that direct CPU SDPA (atol 5e-5, rtol 2e-5).

Full-context K,V relative L2 against FP32 were 0.004227 and
0.012095. Both had their largest single-row errors at position
4,949, 0.324 and 0.658. Starting from the full FP32 hidden
state, rounding only the normalized input and projected output
to BF16 gave K,V errors 0.002125 and 0.002262. Both controls
use original weights and the same query scale and causal mask.
Only the final 16,384 positions have a corresponding saved TT
residual before the mixer. In that suffix, the total errors
were 0.003875 and 0.012062. Reprojecting TT residuals in FP32
isolates 0.003249 and 0.011838 inherited error, and comparing
device K,V with this reprojection isolates local errors of
0.002113 and 0.002316. The worst suffix K,V row at 1,045,619
had pre-L5 residual error 0.503, inherited K,V errors 0.0883
and 0.470, and total K,V errors 0.0888 and 0.470.

This table reports relative L2 error over the five queries.
Except for the final row, the mixer and O projection use FP32.
Q is exact until explicitly changed. The second column measures
the projected attention update before adding the skip connection.
The last two columns hold the residual path to the FP32 or TT
value, respectively.

| K,V and Q source | O update | FP32 skip | TT skip |
|---|---:|---:|---:|
| BF16 input and K,V pack on FP32 teacher | .000487 | .000204 | .004644 |
| Device K only | .002632 | .001104 | .004760 |
| Device V only | .002047 | .000859 | .004760 |
| Device K,V | .003330 | .001397 | .004868 |
| Device K,V and FP32 Q on TT input | .008158 | .003422 | .005841 |
| Device K,V with device or estimated Q | .008354 | .003504 | .005897 |
| Measured TT update | .009418 | .003951 | .006126 |

The rounded K,V control changes the hidden output by 0.000204
when both Q and residual are exact. The largest change in this
path decomposition occurs when including the inherited Q input
error. The controls cover one layer, without propagating the
changes through later routing decisions. They do not determine
the final logit change or prove the cause of the 1M failure.

Estimate 0.06 h, actual 04:00:39–04:03:10 UTC, 0.042 h for
full K,V control code and replay. The two-thread CPU calculation
took 69 s including startup. No board jobs were added. Documentation
overlapped computation plus about 0.012 h afterwards, against
0.02 h estimated.

### Precision of the GQA projections, Dec 27 UTC

The 1M miss prompted a second set of controls. Compensating Mamba, expert
and TP reductions upstream can lower inherited residual error. In that
regime the errors local to an attention layer may matter more.

`attention_error.py` used the 8df9c01ca0f captures ending at 33,152 and
1,048,576. It kept the measured earlier K,V and every observed incoming
residual fixed. It reprojected the last 1,408 and 16,384 tokens respectively,
including their K,V. Both trajectories used FP32 matmul accumulation, online
attention and O reduction. A split operand means BF16 rounded high plus its
BF16 residual. These are CPU precision controls, excluding HiFi4 product
alignment error and SFPU effects. The metric is the root sum of squares
across layers 5, 12, 19, 26, 33 and 42 of each layer's relative post-residual
L2 error against the same operation in FP32. This aggregate measures the
local errors at fixed inputs. It does not predict final logit error.

| Change relative to original attention, all with FP32 TP | 33,152 | 1,048,576 |
|---|---:|---:|
| BF16 input, Q, K, V and output operand | .011490 | .005518 |
| Split input | .008229 | .004641 |
| Split input and O operand | .007376 | .002463 |
| Split input and O operand plus ideal unrounded Q | .006447 | .000151 |

The short set used absolute rows 31744, 31871, 32766, 32767, 32768, 32895,
32896, 33013, 33023, 33024 and 33151. The long set used 1032192, 1048191,
1048192, 1048437 and 1048575. The low ideal-Q error on the long set benefits
from identical K,V used by the teacher and all variants before 1032192.

`query_sensitivity.py` measures the effect of rounding Q on top of the split
input and O operand. All device simulations share the measured K,V, except
the last row where they use BF16 versions of the exact teacher K,V.
The synthetic reference draws each K,V independently and uniformly between
the BF16 cell's nearest-rounding midpoints, with seed 8153. This estimates
rounding uncertainty only. It cannot capture inherited upstream drift.

| Reference and incoming residual for the 1M comparison | BF16 Q | Split Q | FP32 Q |
|---|---:|---:|---:|
| Same fixed live K,V and residuals, all layers | .002460 | .00000886 | .00000592 |
| Synthetic higher-precision K,V, same residuals, all layers | .002942 | .001657 | .001657 |
| Actual FP32 teacher L5 K,V, same TT residual | .001481 | .001399 | .001399 |
| Full L5 teacher including upstream residual | .005831 | .005841 | .005841 |
| Exact incoming L5 residual on both paths, rounded teacher K,V on test | .000648 | .000115 | .000115 |

The final row used 26 teacher positions, 1032192, 1048191, every 17 rows
from 1048192 through 1048566, and 1048575. The relative O update went
from .001396 to .000248 and worst row after residual from .001050 to .000178.
This motivates checking split Q after the upstream precision work.

`CASCADE_WIDE_ATTENTION` starts at 0. Mode 1 retains a second BF16 term
of the normalized residual inside the Q,K,V projection. Mode 2 additionally
splits the normalized FP32 attention result for the O projection. During
decode, the low RMS operand and the two O operands share CB60 storage.
The QKV publication barrier separates their lifetimes. The extra storage
uses worker slab bytes 131072 through 303103 when worker TP is enabled.
T32 and larger prompts use two contiguous 1024-column planes per row for
the O projection. These paths keep the 128-token page format and the
KV allocation unchanged. They reuse the original FPU weights.

HiFi4 additional work at 1.35 GHz is 127.43 µs per 1024-token projection
for 40 QKV columns and 48.55 µs for 84 O columns. At B1, executing
the full 32-row tiles adds 3.98 and 1.52 µs of FPU work per layer.
Splitting Q adds one more QK product on each page. At 1M this adds
86.7 ms of FPU work across six layers for the final 1024-row chunk on
110 workers, roughly 44 s for an entire cold prompt at the compute peak.
Wall-time effects depend on overlap with existing work.

Estimated total investigation and implementation 1.5 h. The first
six-layer bound took 04:37:09–04:39:29, .039 h. Modes 1 and 2 were
committed at 7c3dfe0d44a and the first hardware test at 967256a833b
by 04:45:33, .101 h for implementation and test preparation. The
inherited-cache controls ran 04:45:15–04:47:31 and the 26-row
teacher 04:52:17–04:53:29 (.058 h combined including CPU overlap).

**Isolated mode 1 and 2 trial.** Commit 967256a833b ran at
05:00:45 UTC, exit 0 in 69.01 s (.019 h, estimated .04 h).
`test_attention_precision.py` used the last 1024 incoming rows for
layers 19 and 33 from the 8df9c01ca0f maximum capture, restarting
attention at zero context. These prompt trajectories differ from the
full teacher. Each decode user i receives the captured test prefill's
computed keys and values for rows before i, then appends row i.
All six layer/mode cases passed bitwise checks across T1024/128/32
and separately across B16/1 for the common active rows. K and V matched
the corresponding prefill projections, including replication across ranks.
The test used `CASCADE_TP_FP32=1 CASCADE_WIDE_RELAY=11 CASCADE_WIDE_RETURN=1`.
Measured µs for layer 19 are medians of five traces in each case. The
trace alternates the two TP sites and replays the pair 4 times per
sample at T128+, 16 otherwise.

| Mode | B1 | B16 | T32 | T128 | T1024 | T1024 L19 relative post | T1024 L33 relative post |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 70.4 | 98.3 | 209.8 | 183.7 | 1754.4 | .027527 | .002073 |
| 1 | 82.5 | 108.2 | 291.6 | 216.6 | 1977.1 | .010707 | .001814 |
| 2 | 93.4 | 117.8 | 299.2 | 304.2 | 2374.1 | .010531 | .001744 |

Relative to mode 0 the projected layer sum for B1 increases by .073
or .138 ms across the six attention layers. Mode 2 improves the
T1024 post error of L19 by 1.6% vs mode 1, and L33 by 3.9%. Shared
KV remains BF16 throughout. On T1024 layer 19, mode 2's relative
errors against the local FP32 projections are .001664 Q, .001728 K,
.001739 V, and .01406 after SDPA. The corresponding mode 0 figures
are .001857, .002360, .002344, and .03975.

**Query and alignment choices.** Commit 844b32ebbd6 adds two
independent settings on top of the split input and O operands.
Mode 3 keeps the FP32 Q projection as high BF16 and residual BF16.
The 40 original high columns are followed by 32 low Q columns,
so K and V keep their original offsets. The same K page serves
two QK matmuls accumulating in the same FP32 destination. Both
masked and unmasked products use this rule before online softmax.
Mode 4 additionally places the high term of the normalized residual
and O operand on a grid with step 2^(peak exponent - 3), per group
of eight input channels. This reuses the Mamba `face_split.hpp`
implementation. The query high term still uses nearest BF16.
No K or V plane or softmax logic is added. Estimated .35 h, actual
04:48:43–05:02:38, .232 h including lock, hooks and probe preparation,
overlapping the preceding device job.

`attention_alignment.py` predicted the following effect before
the trial using the inferred HiFi4 K8 exponent alignment model
in `reference/face_alignment.py`. For each of the six layers it
samples 12 evenly spaced projected rows and fixed-stride checkpoint
columns, and tests both KV heads against the first 32 and 128
regularly spaced historical K rows. Each entry is the RMS across
layers of relative product error in parts per million. These single
matmul controls include activation rounding and product truncation,
excluding accumulated upstream errors. The final two columns estimate
an alternative grid applied to Q for QK itself. This was excluded
from mode 4 because the benefit for QK was smaller and inconsistent.

| Input grid | Q | KV | O | QK head 0 | QK head 1 |
|---|---:|---:|---:|---:|---:|
| Plain high BF16 | 321.5 | 424.9 | 817.4 | 500.5 | 560.6 |
| 2 bits / 8 | 125.1 | 96.2 | 205.5 | 481.4 | 244.6 |
| 3 bits / 8 | 94.9 | 64.5 | 273.9 | 417.3 | 288.2 |
| 4 bits / 8 | 97.3 | 74.0 | 407.1 | 445.4 | 391.7 |
| 3 bits / 16 | 126.7 | 71.2 | 271.6 | 418.1 | 289.2 |

One thread at nice 19, estimated .017 h, actual 04:59:15–05:00:01,
.013 h overlapping implementation. Three bits per eight channels
was the best common grid on Q and KV. A dedicated O grid was
deferred given O's smaller measured contribution.

**Split query and K8 hardware check.** Commit 844b32ebbd6 ran
05:11:21–05:14:01 UTC, 160.04 s (.044 h, estimate .05 h).
Same environment and cold prompt data as the preceding test. Decode
starts at row 641, with user i seeing the prefix of length 641+i. Every
mode passed exact checks at both layers across T1024, 512, 256, 128,
32 and separately across B16, 8, 6, 4, 2, 1. Extra tests replayed
aligned T128 slices of the larger projected rows in place, exercised
the counted tails at lengths 641, 289, 161, 33 and 15 and checked
appended cache data and untouched sentinels byte for byte.

| Mode | B1 µs | B16 µs | T128 µs | T1024 µs | L19 Q error | L19 post error | L33 Q error | L33 post error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 106.9 | 130.8 | 346.7 | 2357.7 | .001664 | .010531 | .001708 | .001744 |
| 3 | 97.7 | 151.7 | 375.4 | 2380.4 | .000186 | .010478 | .000365 | .001728 |
| 4 | 113.7 | 146.3 | 320.4 | 2489.2 | .000071 | .009907 | .000114 | .001701 |

Errors use T1024. Timing rows use L19. Mode 4 substantially improves Q,
while post-residual error changes by 5.9% at L19 and 2.5% at L33.
T32 L19 post error is slightly worse with K8 splitting (.007573 vs
.006539 for mode 3). The full model is needed to select the policy.

The same test also measured the last 1024 tokens of one million
teacher-forced rows on L5. Inputs are the exact FP32 incoming residual
and the exact teacher's K,V rounded to BF16 through row 1047551.
TT projects the remaining K,V and Q, computes attention and the output
projection and performs FP32 TP reduction. It compares all 1024 rows
against the FP32 teacher. The T1024 mixer and eight independent T128
calls at the same aligned offsets agreed exactly. The timing column
is five-sample median for the isolated mixer including host submission
and blocking synchronization.

| Mode | Relative post | Worst row | 1M tail mixer ms |
|---|---:|---:|---:|
| 2 | .000799 | .001732 | 129.203 |
| 3 | .000454 | .000781 | 137.015 |
| 4 | .000284 | .000463 | 137.262 |

The measured mode 4 versus 2 increment extrapolates to about 25 s
over a cold 1M prompt's six attention mixers, less than standalone
FPU time because work can overlap. Neither timing includes the other
model layers. Tests ran as `tt.test_attention_precision` with
`--teacher /tmp/cascade-reference/max-diag/exact --modes 4 3 2
--layers 19 33 --sizes 1024 512 256 128 32 16 8 6 4 2 1
--decode-prefix 641 --verify-joins`.
The interval before board acquisition, 05:02:38–05:11:21,
included documentation and waiting, .145 h in total.

### Selective K precision, Dec 27 UTC

`reference.trajectory_attention` found that BF16 cache rounding at
unchanged FP32 inputs contributed a mean relative O-update error
of .011749 on L12 and .011074 on L19 for the twelve selected
agent positions. `cache_condition.py` separately rounds K and V
at the same positions (784, 785, 787, 807, 808, 883, 538, 536,
564, 561, 556, 811) on the same 1024-token teacher. It reconstructs
the exact score product, masked softmax, mixed attention and O
projection first. All these reference updates are within 6.75e-7
relative error of the stored teacher updates. Subsequent figures hold
those FP32 inputs fixed. They include operand rounding and omit
device FPU alignment error, SFPU error and propagation through other
layers. The selected examples are conditional diagnostic outliers.

| Layer | K rounded | V rounded | Split Q | Split Q and K | Split Q, K and V | Plus second-order QK |
|---|---:|---:|---:|---:|---:|---:|
| 5 | .000845 | .000622 | .000990 | .000622 | .000003 | .000002 |
| 12 | .011758 | .000731 | .011750 | .000729 | .000032 | .000019 |
| 19 | .011057 | .000616 | .011074 | .000617 | .000031 | .000017 |
| 26 | .003038 | .000912 | .003133 | .000913 | .000008 | .000006 |
| 33 | .003724 | .000830 | .003860 | .000830 | .000011 | .000008 |
| 42 | .003451 | .000829 | .003553 | .000829 | .000009 | .000007 |

Columns report mean relative O-update L2 error. Each of the first
two columns rounds just that operand. In the remaining columns,
unsplit cache operands are BF16. First-order K correction reduces
the mean relative post error from .006543 to .000384 on L12 and
.006923 to .000388 on L19 in this model. The isolated V effect
is appreciably smaller, and a second-order score product gains little.

`CASCADE_SPLIT_KEYS` selects a comma-separated subset of the six
layer indices for modes 3 and 4. The default is empty. Commit e458f01a029
keeps a separate paged BF16 key residual at these layers and retains
the same absolute positions and page count. Each plane adds 32768
bytes per page per rank (269,778,944 bytes at 8233 pages). All 40
projection columns now emit two components to fill complete DRAM
stripes. The V residual occupies padding and is never cached. The
projection uses 80 of 84 tiles in aliased CB4 during decode.
Prefill and decode use the same high and low planes. Every masked
and full-page product accumulates Q_hi K_hi, Q_lo K_hi and Q_hi K_lo
in FP32 before softmax. The omitted second-order product costs
another complete QK matmul. Decode keeps two 32-tile pages in CB13.
The projection FIFO shrinks by up to 36 tiles to make room, preserving
the 12-tile consumption pattern with an 8-tile final transfer. It
does not reduce usable KV capacity.

Per selected layer, the incremental FPU floor at the final 1M T1024
chunk is 14.45 ms. The current traversal uses two four-head groups per
32 rows. The helper cores split the first group into two pairs and
therefore issue one additional page stream. This reads 17.44 GB extra
per rank for the final chunk, 34.064 ms at peak bandwidth. All 1024
chunks together add 17.45 s at peak bandwidth or 7.4 s of FPU work.
Independent costs can overlap. Decode adds 16.384 µs of DRAM work at
B1/32768, .524288 ms at B1/1M and 8.388608 ms at B16/1M.

Estimated 2 h including tests and investigation. Initial implementation
and static integration 05:11:22–05:18:54 UTC, .126 h including hooks.
The agent decomposition used one CPU thread at nice 19, estimated
.004 h, measured 05:19:49–05:19:53, .001 h. Additional work on the
CPU probe and reporting to 05:21:30 took .042 h.

**Device check e458f01a029, Dec 27 05:32:16–05:33:24 UTC.**
Estimated .022 h, measured 68.01 s (.019 h), following about .22 h on
the queue. The first part of the queue overlapped the agent
decomposition, documentation and preparation of the next speed tests.
The test used the prior flags, changing to `--layers 12 19 --modes 4
--split-key`. All checks passed. T1024 and eight T128 calls agreed
exactly at the end of the 1M teacher. Both cold layers matched across
T1024, 512, 256, 128 and 32 and across B16, 8, 6, 4, 2 and 1 at
prefix 641. All key, value and low-key writes matched the projected
operands, including every counted tail and packed view tested.

| Layer and source | Q relative | K high | K with low | V | Post relative |
|---|---:|---:|---:|---:|---:|
| 5, final 1024 of 1M | .0000827 | .001649 | .0000412 | .001621 | .000268 |
| 12, cold 1024 | .0000251 | .001623 | .0000364 | .001809 | .002412 |
| 19, cold 1024 | .0000706 | .001689 | .0000496 | .001701 | .002807 |

L19 post error was .009907 without low K. L5 improved less, from
.000284. L12 measured 2501.0/1244.7/658.9/323.6/303.0 µs for
T1024/512/256/128/32 and 155.3/122.2/117.4/114.6/111.7/127.8 µs
for the six decode buckets in descending order. Final T1024 SDPA
on L5 took 175.030 ms vs 137.262 ms without low K. If the increment
scales linearly with context, all six layers would add about 116 s
per cold 1M prompt. This motivates the following traffic probes.

### Reducing movement of compensated operands

At 1M, mode 4 with low K makes a B1 layer read 768 MiB of K and V.
The mandatory DRAM time is 1.573 ms, 9.437 ms for six layers, and
151.0 ms for those layers at B16. One query row of eight heads over
96 workers needs .065 ms at HiFi4 peak or .259 ms counting the full
hardware tiles. The last 1024 prompt rows instead need 57.8 ms per
layer on 110 workers. The current repeated page schedule reads 52.32
GB and therefore requires at least 102.19 ms. These figures describe
attention only. All comparisons below hold precision fixed.

* d2c5f5b6238, `CASCADE_ATTENTION_GATHER`, uses independently
  selectable bits. Bit 1 pulls both normalized operands during the same
  barrier and only at the 40 projection columns, reducing the read
  volume by 60%. It retains the completion barrier on the outstanding
  projection weights. Bit 2 reads the one active user row straight into
  transposed head order on the worker that consumes it. This removes
  the separate local transpose. Only the lane that owns the last page
  needs to fetch K and V for the current token. A full B16 QKV transfer
  would copy 8.19 MB over 100 workers. Direct pulls need at most 96 ×
  64 × 64 + 16 × 12 × 64 = 405,504 bytes. The first projection's CB6
  values occupy at most two slots, immutable until the later mixer
  barrier. The O projection consumes a subsequent slot or CB62.
* `CASCADE_GQA_V_WRITER=1` moves V onto the writer's network. The
  reader keeps both K planes. This allows issuing 32 KiB of each
  96 KiB page on NoC1 concurrent with the reader, with room to hide
  a substantial fraction of the 37.77 ms increment in the 1M trial.
* ce154dd3d8d, `CASCADE_GQA_SHARE=1`, tests a different schedule.
  Two workers handle adjacent groups of four query heads for the
  same 32 rows. They share lane, page order and double-buffer phase.
  One reads high K, one low K, and each reads half the V page.
  Each issues 48 KiB from its peer after both have completed DRAM.
  A second sequence counter protects reuse and partial-page cleanup.
  Seven waves of nine groups retain four pairs and one independent
  group per wave. The two helper workers keep the original serial
  treatment of the four remaining heads. For T1024 this lowers the
  DRAM floor to about 58 ms, 37 streams instead of 65. Each paired
  worker adds about 5.4 ms at 32 bytes per cycle across 4,781 pages
  at maximum context, plus two semaphore exchanges per page. Expect
  a net gain of 10–30 ms if memory stalls dominate. The standalone
  host schedule test used C++17, GQA_SHARE=1, Q_HEADS=4, KV_LANES=12
  and PREFILL_WORKERS=100 and 110. All 12,288 and 7,168 cases
  respectively passed the coverage, stable partner, lane count and
  double-buffer phase checks.

Estimates .20 h for gather and NoC1 stream, .15 h for paired reuse.
Preparation and commits 05:26:26–05:34:19 (.131 h) and
05:34:19–05:37:23 (.051 h), respectively. Trial order chosen to
measure the independent stream before the more complex paired scheme.

**Device checks.** The tests used mode 4 and split K. FP32
tensor-parallel reduction, relay setting 11 and return setting 3 stayed
fixed. The B1 L5 test at position p uses the true FP32 input at p
and the rounded FP32 prefix K,V. L12 uses the same 1024-row cold
test as above. Each configuration matched control on all ranks.
d2c5f5b6238 ran 05:42:59–05:44:09 UTC (estimated .04 h,
measured .019 h). ce154dd3d8d ran 05:45:36–05:46:29
(estimated .017 h, measured .015 h). Preceding validation,
documentation and waiting after 05:37:23 took .093 h before
the first test.

| Layer, batch and prior positions | Control µs | Paired RMS µs | Direct Q µs | Both µs | Control again µs |
|---|---:|---:|---:|---:|---:|
| 5, B1, 0 | 101.22 | 98.40 | 96.38 | 92.81 | 101.18 |
| 5, B1, 128 | 103.69 | 100.46 | 98.57 | 95.42 | 103.36 |
| 5, B1, 32768 | 181.24 | 183.24 | 183.26 | 180.03 | 181.06 |
| 5, B1, 1048575 | 1967.86 | 1970.92 | 1969.71 | 1969.23 | 1969.42 |
| 12, B1, 641 | 106.29 | 103.26 | 101.49 | 98.57 | 105.83 |
| 12, B16, 641 through 656 | 154.27 | 188.20 | 143.05 | 165.89 | 154.91 |

The short B1 gain is 7.5–8.4 µs per layer with both settings,
about 48 µs for all six layers. On the longest B1 example the
cache reads alone use 80% of theoretical bandwidth. The gather
is no longer measurable there. For B16, paired RMS replaces an
efficient ring. Direct Q alone saves 11.5 µs per layer.

| Final L5 SDPA time (ms) | Enabled | Disabled | Enabled again |
|---|---:|---:|---:|
| V on writer, T1024 | 151.976 | 174.238 | 153.241 |
| Paired readers, T1024 | 153.981 | 174.671 | 154.242 |
| V on writer, T128 | 23.996 | 23.550 | 23.447 |
| Paired readers, T128 | 23.990 | 23.636 | 23.917 |

Both reduce the T1024 cost by 20–22 ms. V on writer has the
slightly better measured result with simpler synchronization.
A linear extrapolation over all six layers and all chunks saves
66 s per cold 1M prompt for V on writer. This is a component
estimate. No comparable gain appeared at T128 with a full cache.

cf89e8255c1 adds an automatic gather selector and a separate
mixed and inactive test. The repeated pair of kernels visits each
active count in each of six buckets on randomly placed users.
Physical pages are shuffled, with a zero page reserved to detect
stray writes. All active rows must match separate B1 computations
and every page must remain identical to a known T1024 prefill.
Only the two largest occupancies in each bucket are timed. Cold
SDPA schedule comparisons now alternate control, V on writer,
paired readers, V on writer and control. Estimated .09 h including
the test implementation and launch. Preparation 05:46:02–05:47:50 UTC
took .030 h, overlapping the end of the paired test and the start
of the precision study.

### Score alignment and residual value error, Dec 27 UTC

The split K trial still had .002412/.002807 relative post error on
cold L12 and L19. To distinguish the remaining sources I held all
incoming activations fixed. `tt.attention_probabilities` uses the same
agent history and twelve diagnostic positions as `cache_condition.py`.
It reconstructs Q,K,V and O from original FP32 operands. On these
1024-row prompts the 12 page stripes hold at most one 128-row page
each. The numerator matmul consumes each unnormalized exponential.
The denominator keeps the FP32 sum. The probe therefore rounds
the numerator on each page before adjusting for the global maximum.

The P estimate uses TF32 truncation, and separately tests rounding
to nearest. The JIT chooses TF32 on unpack of a Float32 source
with FP32 destination accumulation and B-format exponents.
The QK arithmetic estimate uses the inferred HiFi4 K8 alignment
model in `reference.face_alignment` on the high product and, with
`--all-terms`, on every score product. Projection and SFPU errors
are omitted. These are diagnostic estimates, not hardware results.

| Change | L12 update | L19 update |
|---|---:|---:|
| Round V alone | .000731 | .000616 |
| Truncate P alone | .000229 | .000271 |
| Round P alone | .000059 | .000052 |
| Split Q,K, no alignment or P,V rounding | .000032 | .000031 |
| Include QK alignment | .002810 | .002544 |
| Include QK alignment and V rounding | .002934 | .002618 |
| Include QK alignment and P truncation | .002804 | .002564 |
| QK alignment, P truncation, V rounding | .002932 | .002637 |

These are means of the twelve per-row relative L2 errors. Correcting
P alone has almost no effect on the last row of this comparison.
Correcting V alone would reduce it by .000128/.000073. A second
P or V matmul costs another 14.45 ms at peak on T1024 at the 1M
limit per layer. A low V plane additionally needs 269,778,944
bytes per rank per layer at 8233 physical pages, .524 ms DRAM time
for B1 at 1M, and 34.1 ms of DRAM time in the current repeated
T1024 traversal. Both interventions together require at least two
extra matmuls to keep the two first-order products.

The larger opportunity is suppression of QK high-product alignment
error. In mode 4, `CASCADE_QUERY_BITS` changes the high query from
BF16 nearest to the indicated number of fractional bits on a grid
shared by eight channels. The low query is still the BF16 residual.
This adds no matmul or DRAM traffic. `CASCADE_KEY_BITS` similarly
changes K on split layers. Coarse splits make the fourth product
essential. With a key grid the kernel includes Q low × K low in
the same FP32 score accumulator, with no additional KV storage.
Its extra FPU work is 14.45 ms at peak on the final T1024.
The host's existing million-position teacher cache is prepared on
the same grid. L5 queries and all KV updates in the last 1024
positions continue to use the real TT projection.

| Q/K bits and products | L12 post | L19 post |
|---|---:|---:|
| 0/0, three | .001612 | .001648 |
| 3/0, three | .000769 | .000906 |
| 4/0, three | .000762 | .000997 |
| 4/4, omit both-low term, negative control | .003531 | .003027 |
| 4/4, four | .000436 | .000443 |
| 4/4, four with perfect V and P | .000142 | .000124 |

The table includes all modeled alignment terms, using the same
agent history and mean per-row metric. The 4/4 setting has enough
predicted gain to revisit V precision after qualification.

**Ordering control.** The next CPU study uses rows 43, 128,
213, 299, 384, 469, 555, 640, 725, 811, 896 and 981 of the
same 1024-row cold input at `8df9c01ca0f` as the device probe.
Its L12 cross-order comparison failed on 14 of 393216 probabilities
at absolute tolerance 5e-6 and relative tolerance 1e-5. Comparing
FP32 softmax computed by scaling before shifting with the device
order of shifting before scaling gave a maximum absolute
difference .00014269 at a raw dot product of 120623.84. Maximum
absolute raw product was 190452.30. Each paged decomposition
separately agrees with the direct global softmax using its own
order at the same tolerances. L19's maximum cross-order difference
was .00000492. The mean relative post effect of the order alone
was .00000065 at L12 and .00000122 at L19. The diagnostic retains
the strict cross-order assertion after printing the measurements.
Use `--from-tail --all-terms --third-query` and these `--positions`,
with `--layers 12` and `--layers 19` separately.

| Q/K bits on cold sample | L12 post | L19 post |
|---|---:|---:|
| 0/0, three | .002289 | .002774 |
| 3/0, three | .001249 | .001241 |
| 4/0, three | .001333 | .001374 |
| 4/4, four | .001006 | .000499 |
| 4/4, three with rounded sum | .001029 | .000556 |
| 4/5, four | .000993 | .000468 |
| 4/5, three with rounded sum | .001011 | .000490 |
| 3/5, four | .000984 | .000474 |
| 3/5, three with rounded sum | .000999 | .000499 |

Here post is relative L2 over all selected rows together. A third
query operand `BF16(Q_hi + Q_lo)` can replace the two products
against K low by one product. It only rounds the Q component
paired with the small key residual. The optimistic saving is one
full QK product, about 44 s over all six layers of a 1M cold
prompt if the kernel is compute bound, versus preparing the
third operand once per 32 queries per worker.

CPU studies used one thread at nice 19. Estimated .10 h for the
agent study and .10 h per projection option. The first two CPU
trials ran 05:48:50–05:49:19 (.008 h) and 05:49:32–05:51:35
(.034 h). Initial diagnosis, tests and implementation overlapped
those trials from 05:47:19 through 05:51:24 for Q (746896e7374)
and 05:51:09–05:52:37 for K (e8cce12f3ea), .068 and .024 h
respectively. CPU checks of K packing used 8193 rows, zeros and
all bit widths. The 4-bit decomposition lost .0000367 relative
L2 on this random input. The third-operand study was estimated
at .10 h. The cross-order comparison failed after 7.08 s
(.002 h). The independent ordering and operand diagnostics took
146.54 s (.041 h) from 05:54:20. Diagnosis, analysis, staging and
documentation starting 05:53:06 overlap the CPU measurements.

The above includes work through 05:59:12 (.102 h), including
the initial standalone code for the rounded third operand.
e31a67d400b exposes `CASCADE_ROUND_QUERY=1` with coarse K. The
SFPU adds the high and low operands once per query. It packs
the result in CB58 (4 BF16 tiles/8 KiB per query tile), shared
over the entire KV stripe. Each dot product uses the high and
low Q components against K high. The third product uses the
rounded query against K low. Expected gain at long context
depends on how much of the fourth product's 14.45 ms floor is
visible. Additional test setup and commit 05:59:12–06:00:37,
.024 h including hooks.

### Conditional score estimates on longer histories

`tt.attention_pairs` measures a conditional approximation on the last
16384 positions captured at 8df9c01ca0f. Reproject FP32 Q,K,V from
actual incoming residuals for each layer. Place the last prompt chunk
in context, selecting suffix rows 15872, 15903, 15904, 15999, 16000,
16001, 16031, 16032, 16127, 16256, 16351 and 16383. The first four
are prefill rows. The rest are decode. These probes use the complete
16384-row suffix as context, omitting prior history. The distinct
`--full` option includes all inherited cache pages before that suffix.

First compute complete FP32 attention and a V-only rounding control.
For score perturbations, retain the highest-mass 128 keys per query
head and stratify another 384 samples over the remaining mass.
Reweight by the modeled score changes. Approximately 44.4%/54.1%
of L12/L19 probability is estimated by stratification. The largest
absolute dot products were 182894 and 5308. Changing the sample
from 32 exact and 64 stratified to 128 exact and 384 stratified
preserved the ranking of the two rounded 5-bit K variants. Their
score-effect estimates move with sampling, so these comparisons
are directional. The paired product model matched an independent
matrix implementation to 3.82e-6 maximum absolute on 34 random
queries with seven keys each.

| Bits and products | L12 post, scores only | L19 post, scores only | L12 plus V rounding | L19 plus V rounding |
|---|---:|---:|---:|---:|
| Exact QK | 0 | 0 | .000720 | .000150 |
| 4/5, four | .000050 | .000045 | .000717 | .000157 |
| 4/5, rounded third | .000079 | .000080 | .000720 | .000172 |
| 3/5, four | .000072 | .000080 | .000720 | .000169 |
| 3/5, rounded third | .000102 | .000098 | .000724 | .000180 |

All columns use relative L2 of the concatenated selected post
rows. The ordering of high-score choices favors testing 4/5,
with either three or four products, ahead of 3/5. With these
grids, the next avoidable error is V storage. This conclusion
is conditional on the measured inputs and omits propagation.
Estimate .12 h. Script development and review 06:00:37–06:03:17
(.044 h) plus two overlapping nice 19 CPU probes of .008 h
and .019 h. An independent paired-product cross-check ran in
parallel with code review about 06:07:32–06:07:42, .003 h.

### Optional compensated V

aa6c74bae36 introduces `CASCADE_SPLIT_VALUES`, a subset of
`CASCADE_SPLIT_KEYS`. Selecting all six layers costs 1,618,673,664
additional bytes per chip at 8233 pages. The final four columns of
the 80-tile QKV projection already contain the low V component.
In decode the tail owner gathers these columns for its own row,
commits the paged write and, for local appends, inserts them before
publishing the page to the mixer. In prefill the wide projection,
aligned and partial writes and packed offsets use the same layout.
The reader, writer and paired-reader options share an invariant
high-then-low order for both operand buffers. Zero padding applies
to both V planes, including the final partial page. The masked,
early, regular and grouped matrix products accumulate P times both
V components in FP32 before any online rescaling or normalization.
The prefill mask buffer holds one complete mask to accommodate the
extra value storage. No extra projection or cache positions are
introduced. The 1M T1024 peak costs are the additional V matmul
and traffic reported above. At B1/32768 each selected layer adds
16.384 µs of mandatory reads. Estimated .30 h. Staging and commit
06:03:18–06:07:58 UTC, .078 h. The standalone test additionally
checks the fourth plane's exact projection agreement and inactive
cache sentinels.

### Device matrix for compensated gathers

cf89e8255c1, Dec 27 06:16:13–06:18:34 UTC. Exit 0 in 141.03 s
(.039 h). All four scalar gather modes and the original auto
selector passed exact equality on all four ranks at every active
count in every tested bucket. The tests included shuffled page
tables, sparse placements, independently computed B1 controls and
byte comparisons of the entire prefilled cache, including the unused
zero page. The table gives per-layer µs for L12 at precision mode
4 with split K, FP32 TP, relay 11 and return 3. Balanced inputs
have initial positions 641, 642 and so on. In the mixed portion
the left operand of each slash is the bucket width, the right the
number of active rows. Parentheses around a bucket indicate the
balanced test.

| Bucket or mixed | 0 | 1 | 2 | 3 | 0 repeat |
|---|---:|---:|---:|---:|---:|
| (16) | 155.72 | 189.00 | 142.90 | 165.64 | 155.06 |
| (8) | 121.91 | 117.96 | 118.03 | 115.93 | 122.57 |
| (6) | 118.32 | 113.47 | 113.80 | 112.09 | 117.75 |
| (4) | 115.24 | 110.90 | 109.92 | 109.78 | 115.11 |
| (2) | 112.13 | 109.93 | 107.50 | 105.42 | 112.69 |
| (1) | 106.30 | 103.79 | 101.92 | 99.11 | 106.45 |
| 1/1 | 105.68 | 103.48 | 101.13 | 97.86 | 105.59 |
| 2/2 | 113.11 | 108.30 | 107.16 | 105.28 | 111.69 |
| 2/1 | 112.01 | 108.13 | 106.53 | 103.69 | 112.12 |
| 4/4 | 113.18 | 111.45 | 108.60 | 106.89 | 113.83 |
| 4/3 | 113.33 | 109.62 | 107.61 | 105.50 | 113.63 |
| 6/6 | 118.64 | 114.15 | 113.54 | 111.32 | 118.77 |
| 6/5 | 115.25 | 110.18 | 109.22 | 107.59 | 115.33 |
| 8/8 | 121.89 | 118.02 | 118.86 | 115.78 | 122.20 |
| 8/7 | 119.73 | 115.58 | 115.14 | 112.94 | 119.49 |
| 16/16 | 159.10 | 188.04 | 145.79 | 169.47 | 159.34 |
| 16/15 | 159.27 | 189.66 | 145.28 | 168.87 | 158.94 |

Gather 3 won for B1–B8, gather 2 for B16 in all 17 tests.
`CASCADE_ATTENTION_GATHER=auto` now applies that selector.
The scalar settings remain available. The original auto measurements
used 3 only at B1 and 2 elsewhere. The change to the selector does
not change any scalar kernel.

Cold T1024 control, V on writer, paired-reader, V on writer and
control times were 2130.02, 2123.04, 2122.62, 2127.44 and 2131.72 µs.
T128 in the same order gave 241.81, 265.44, 242.61, 241.31 and
243.07 µs. All outputs, projections and cache writes were exact.
No consistent cold advantage for paired readers was seen, and
V on writer had slightly better long-context throughput.

The CPU controls and note preparation at 47e6a896843 continued
through 06:09:39 (.028 h since 06:07:58). The following device
queue wait to 06:16:13 took .109 h, separate from the test itself.

5fb083873a1 applied the selector after the measurement. Estimate
.02 h for the choice. Review and commit 06:18:34–06:19:24 UTC,
.014 h.

### Query and key grid timing

e8cce12f3ea ran 06:19:39–06:21:45 UTC (.035 h versus an
estimate of .067 h), with a .004 h gap after the selector
change. This snapshot kept gather 3 at B1 and 2 at B16.
`tt.test_attention_precision` used `--teacher` with exact L5
at 1M, `--layers 12 19 --sizes 1024 128 32 16 1 --modes 4
--split-key --decode-prefix 641 --verify-joins --query-bits
0 4 4 3 --key-bits 0 0 4 0`. V used the writer. A full
T1024 agreed exactly with eight T128 calls at the maximum
context for each row in the table. All cold prompt widths,
packed and partial writes, K low components, TP ranks and B1
versus B16 on the same positions agreed exactly within each
precision setting.

| Q/K bits | L5 post, 1M | L12 post, cold | L19 post, cold | L5 mixer ms | L12 T1024 µs | T128 µs | B1 µs | B16 µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0/0 | .000268 | .002412 | .002807 | 151.627 | 2126.20 | 239.00 | 104.35 | 156.63 |
| 4/0 | .000232 | .001457 | .001498 | 149.179 | 2147.29 | 249.96 | 100.03 | 143.89 |
| 4/4 | .000222 | .001169 | .000752 | 158.638 | 2156.92 | 242.20 | 100.41 | 143.80 |
| 3/0 | .000228 | .001475 | .001307 | 149.968 | 2148.47 | 243.15 | 98.87 | 142.78 |

The 4/4 option reduced the relative T1024 post error at every
probe layer. The final mixer cost 7.01 ms extra versus control,
about 22 s on a cold 1M prompt if it scales linearly. Raw
high-plane K error increased from .001649 to .020595 on L5.
Its two-plane reconstruction reached .000051 and the subsequent
score product benefited from the shared grid. Rounding just Q
helps, though less on L19. The additional degree of freedom
is the fifth key bit and a local third query.

### Rounded query and the fifth K bit

e31a67d400b compared 4/5 with a four-product score, 4/5 with
a three-product score and 3/5 with a three-product score. The
three-product kernel combines both query planes only for the
small K component. The main K term keeps both products at
full precision. The fixture, checks and cold sizes match the
previous table. Add `--query-bits 4 4 3 --key-bits 5 5 5
--round-query 0 1 1` in place of the earlier bit grid.

| Q/K bits, products | L5 post, 1M | L12 post, cold | L19 post, cold | L5 mixer ms | L12 T1024 µs | T128 µs | B1 µs | B16 µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4/5, four | .00022204 | .0011771 | .0007318 | 161.637 | 2156.39 | 241.52 | 100.15 | 143.33 |
| 4/5, three | .00022214 | .0011843 | .0007492 | 150.576 | 2167.64 | 243.80 | 100.18 | 143.72 |
| 3/5, three | .00022348 | .0011798 | .0007527 | 150.381 | 2162.29 | 240.86 | 100.08 | 143.51 |

All three configurations passed exact cache, TP and split-join
checks within configuration. The fifth K bit reduced reconstructed
L5 error to .00004389, with high-plane error .01028244. At 4/5
the three-product path saves an estimated 34 s per cold 1M
across six layers. This uses linear growth from zero to the
measured 11.061 ms delta at the last of 1024 chunks. The same
estimate across 17 cold prompts is .16 h. The added post error
on L5 was .00000010. Keep four query bits, pending full-model
checks. K35 estimated .05 h and ran 06:47:16–06:48:42 UTC
(.024 h), with .015 h to the next run.

Parallel preparation included .238 h between the last query
trial and 06:36:00, and .124 h from 06:39:52 to K35, including
queue waits and review. The max observer at 5d6dc37f56d ended
on a descriptor allocation error after position 1048224 in
`collective.py`, before any tensors for the inherited controls
were saved. Its .243 h run overlapped that interval. Initial
triage took .012 h at 06:45:33. The descriptor correction is
tracked with the observer.

### Compensated V and independent NoC streams

aa6c74bae36 ran 06:49:35–06:51:44 UTC in 129.03 s (.036 h
versus .05 h estimated). Add `--split-value --probe-v` and
use `--sizes 1024 512 256 128 32 16 8 6 4 2 1 --query-bits
4 4 --key-bits 5 5 --round-query 0 1`. All 11 sizes passed
on L12 and L19 for both arithmetic modes. Checks include exact
cache and output comparison across splits, independent ranks
and inactive slots. Both T1024 results agreed exactly with
eight T128 appends at 1M. The estimated added L5 mixer time
was 30–50 ms. The actual additions were 23.897 ms for four
products and 44.734 ms for three. Four products improved
accuracy and reduced the T1024 latency for this schedule. The
timing reversal is reproducible between rounds of the writer
test. T128 and the short 641-position measurements are shown
separately.

| Q/K products | L5 post, 1M | L12 post, cold | L19 post, cold | L5 mixer ms | L12 T1024 µs | T128 µs | B1 µs | B16 µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| four | .00021974 | .0006469 | .0005288 | 185.534 | 2178.15 | 242.94 | 101.70 | 151.51 |
| three | .00021987 | .0006609 | .0005523 | 195.310 | 2187.55 | 244.50 | 101.36 | 150.62 |

| Q/K products | Last chunk size | V on writer, ms | V on reader, ms | V on writer repeat, ms |
|---|---:|---:|---:|---:|
| four | 1024 | 186.115 | 283.611 | 185.739 |
| four | 128 | 27.691 | 30.717 | 27.699 |
| three | 1024 | 196.118 | 275.815 | 196.372 |
| three | 128 | 26.190 | 35.104 | 26.066 |

Reconstructed V on L5 improved from .0016210 to .0001592.
Full four-product Q4K5 with low V reduced cold post error on L12
by 45.0% and L19 by 27.7%. The smaller L5 gain at 1M suggests
checking inherited conditional errors again once the long teacher
is saved. Across all six layers the estimated incremental TTFT
per cold 1M is 73.4 s versus full Q4K5 with only one V plane or
107.4 s versus three-product Q4K5 with only one V plane. These
correspond to about .35 h or .51 h for 17 cold requests.

### GQA decode stream controls

ab8a0157dc3 added `tt.test_attention_streams` at 06:36:00–
06:39:52 UTC. Estimated .06 h, actual .064 h. Four 256-byte
planes at 32768 tokens cost 32 MiB/chip/layer, or 65.536 µs
at 512 GB/s. B16 multiplies those numbers by 16, with independent
randomly permuted physical pages. An additional V plane costs
16.384 µs at B1 and 262.144 µs at B16. Across all six layers
at 80% bandwidth the corresponding added times would be .123 ms
and 1.966 ms. The shape makes stream balance important. At B1
the 257 pages including the new append are spread across 96
workers, and most workers read just three pages. Moving V to
the other NoC spends a large fraction of that time waiting for
the initial Q transfer. The stagger control instead varies
the bank selected by each worker on the same NoC.

**Cross-rank sharing bound.** Even an ideal halving of four-plane
DRAM traffic can save only 32.768 µs/layer at B1 under the DRAM
floor, or 41 µs/layer if both versions sustain 80%. Transferring
the remote half of the cache in the latter interval calls for
409.6 GB/s per rank, beyond the direct links. A distinct mapping
could exchange the 4096-byte query with its paired rank and
use the still-free lower half of each tile for eight more heads.
To preserve the exact virtual merge tree, one rank could own
leaves 0–31 and 64–79 and the other leaves 32–63 and 80–95.
Only 48 workers would then source memory in parallel. Two
partial numerators with their maxima and sums would have to
cross back for a final local merge. With an estimated 12–25 µs
of exchange delay and lower worker occupancy there is little
margin over the local method. This is a bound only. The benefit
would grow at larger batches.

**Randomized page timing.** ab8a0157dc3 ran from 07:07:01
to 07:07:53 (.014 h, estimate .02 h) after a .255 h wait
including analysis and documentation from the previous test.
`tt.test_attention_streams --modes 00 45 45r 45v 45rv`
used mode 4, FP32 TP and auto gather. All rank and cross-batch
checks passed exactly. All times below are traced complete
decoder-layer timings in µs, excluding host conversion. Each timing
is the median of five averages over 16 paired replays.

| Q/K bits | Score products | V planes | B1 | B16 |
|---|---:|---:|---:|---:|
| 0/0 | 3 | 1 | 178.167 | 1055.595 |
| 4/5 | 4 | 1 | 179.034 | 1077.352 |
| 4/5 | 3 | 1 | 178.822 | 1055.863 |
| 4/5 | 4 | 2 | 210.190 | 1409.978 |
| 4/5 | 3 | 2 | 208.894 | 1389.506 |

For the four-product score, low V adds .187 ms at B1 and
1.996 ms at B16 across six such layers, close to the full
bandwidth estimate at B16. At B1 with three products and
two V planes, activating the independent V writer above
one page per worker cost 193.178 µs versus 208.894 before
and 209.374 after. Staggering the same-NoC reads alone
cost 207.662 µs. This suggests an all-layer gain near 96 µs
at 32768. Projection overheads and cache writes are included.

3ecd51c4c74 permits the same change in the integrated layer,
using `CASCADE_GQA_B1_STREAM=1`. The selector only affects split
V with batch size one. Valid settings are 1 through 8 pages per
worker, with the unchanged threshold of 8 when unspecified.
The reader and writer compile with the same constant. The
earlier reader-only regime still covers contexts 0 through
12287, even with the new setting. A host C++17 test extracted
the exact selector and verified all contexts 0 through 1048576
with each of the eight possible thresholds. Staging, hook and
host check 07:07:53–07:09:31 (.027 h versus .04 h estimated).

### Sharing paired requests on four-plane caches

The 110-worker prefill at T1024 with two K and two V planes
issues 37 full streams when adjacent query groups share pages,
compared with 65 if each group independently sources its
data. At 1M this is approximately 39.73 GB and 69.79 GB.
Their DRAM floors are 77.6 and 136.3 ms. Additional costs are
a 64 KiB peer read and two rendezvous operations per shared
page. With duplicate loads removed, a speedup of 8–30 ms
over the two-NoC version seemed practical. Executing four
QK plus two PV products sets a nominal HiFi4 floor of 86.73 ms,
or 72.28 ms for three QK products and two PV products.

At aa6c74bae36, `tt.test_attention_precision` with
`--layers 12 --sizes 1024 128 --modes 4 --split-key
--split-value --verify-joins --query-bits 4 --key-bits 5
--probe-peers` used the same L5 teacher and L12 snapshot as
before. The three-product test used `--round-query 1` and
the four-product test `--round-query 0`. Each compared
a paired pass, an independent-reader pass and a repeated
paired pass, with `CASCADE_GQA_V_WRITER=0`. All active
outputs matched exactly on every rank at T1024 and T128.
The cold L12 tests also matched across sizes.

| QK products | Last chunk | Paired, ms | Independent, ms | Paired repeat, ms |
|---|---:|---:|---:|---:|
| three | 1024 | 167.420 | 275.194 | 167.673 |
| three | 128 | 26.290 | 36.466 | 26.545 |
| four | 1024 | 178.080 | 283.669 | 178.913 |
| four | 128 | 27.556 | 28.581 | 27.481 |

Four products with paired readers save 7.43 ms at the final
T1024 versus V on the writer. The extrapolated cold 1M saving
is 22.8 s. Three products save a further 11 ms at final T1024
but require a numerical change. Retain full arithmetic as the
preferred high-accuracy configuration. For this cache layout,
paired reading applies only to aligned prefill. The decode
V streaming policy is independent.

Estimate .025 h per paired test. Wait and notes covering
07:09:31–07:11:47 took .038 h. The three-product (07:11:47)
and four-product (07:12:36) tests took 49.01 s and 40.01 s
(.014 and .011 h).

### Choosing the single-user decode threshold

The first test at ab8a0157dc3 used `--schedules writer
--test-batch --modes 45v`. Both B1 and B16 used the early
split. The second at 3ecd51c4c74 used the integrated B1
control with `--schedules b1 --modes 45v`. At every width
the full Q4K5 projection and both planes of K and V were
present. Each paired test repeats the original eight-page
threshold after the one-page measurement. All estimates
in the table are traced per-layer µs. A dash denotes an
untested context.

| Prefix | Both-width test B1, old / early / old | Both-width test B16, old / early / old | B1-only test, old / early / old |
|---|---|---|---|
| 512 | 98.614 / 99.017 / 98.859 | 143.795 / 143.422 / 143.408 | 98.910 / 99.111 / 98.843 |
| 4096 | 113.592 / 113.519 / 113.436 | 313.636 / 294.285 / 313.955 | 113.345 / 113.721 / 113.385 |
| 8192 | 125.830 / 125.760 / 126.227 | 452.805 / 453.132 / 452.811 | — |
| 12288 | — | — | 154.521 / 143.256 / 155.071 |
| 16384 | 160.476 / 158.099 / 160.165 | 826.119 / 825.846 / 826.550 | 160.185 / 156.945 / 160.399 |
| 24576 | 195.682 / 176.920 / 195.730 | 1062.249 / 1061.905 / 1062.684 | — |
| 32768 | 212.330 / 194.924 / 212.009 | 1412.240 / 1411.067 / 1412.221 | 209.668 / 194.371 / 209.685 |
| 49152 | 253.239 / 229.030 / 253.327 | 1984.099 / 1989.717 / 1982.078 | — |
| 65536 | 285.290 / 268.778 / 283.843 | 2642.771 / 2645.725 / 2642.894 | 286.240 / 272.231 / 285.566 |

Both jobs exited cleanly with exact all-rank, cross-schedule
and B1-versus-B16 checks. At B1 and 32768 the integrated
threshold saved 15.31 µs/layer, or 91.8 µs across six layers
against 96 µs projected. At B16 the writer already runs above
6143 tokens under the original threshold. The 4096 result
suggests testing earlier streaming on the other batch sizes
too. The two tests ran 07:27:56–07:28:57 UTC and 07:28:57–
07:29:38 UTC (.017 h and .011 h versus .015 h projected each).
Review and waiting after the paired test accounted for .244 h.

3d13e5aaa13 adds `CASCADE_GQA_MULTI_STREAM` for split-value
paths with B > 1. The default threshold is still eight pages
per worker. At threshold one a six-user or seven-user request
in a twelve-worker group activates the writer above 1535
tokens instead of 12287. The per-group condition uses the actual
allocated slots, so two different sequences can independently
select the writer. The pre-implementation estimate from B16
4096 was 90–110 µs across six layers at intermediate lengths.
Even if present for all 483,974 measured Diamond steps this
amounts to at most 53 s. The branch affects far fewer steps.
The offline SFPI toolchain compiled reader and writer across
all six widths. The opt-in test repeats the full-cache layout
with both balanced rows and mixed lengths, keeping row zero
fixed against the B1 controls. Implementation and validation
07:30:15–07:32:17 UTC (.034 h versus .06 h estimated),
overlapping timing projections in the eval notes.

### Single-user short contexts

At B1 the two stream thresholds are inert at length 128.
The measured layer at prefix 512 takes about 99 µs, or
594 µs summed over six layers. At 128 the input projection
weight floor is 80.64 µs and the output projection floor is
64.51 µs across six layers. KV contributes another 1.54 µs.
The difference includes normalization, control, online
reduction and TP. Estimate 3–7 µs of possible savings per
layer from short transfers, or about 0.5–1.3 tokens/s/user
at 174 tokens/s.

53c5624d17f adds `CASCADE_GQA_B1_MOVE`, initially zero on
every layer. Only split-V B1 with gather 3 can use these modes.

* Bit 1 uses the 40 QKV producers for up to eight pages. Each
  sends both halves of its two planes directly to local Q
  or packed KV destinations. One barrier retires the entire
  exchange. All 100 workers, including the four outside the
  96-worker tree, read the same position for this branch.
* Bit 2 uses the common wide projection's twelve-tile normalized
  transfers so input math can start before all 84 operands arrive.
  Bit 16 instead sends to the forty projection workers from the
  84 normalized producers. The two settings are exclusive.
  The original `gather_normalized` function moved unchanged from
  the Mamba writer to `wide_gather.hpp`.
* Bit 4 uses the barrier after output clearing to retire the
  current KV append when the local tail already has that row.
  A dual-NoC read still retains its preceding append fence.
* Bit 8 initializes the local read-packet state once per output
  worker before the transpose of all eight head rows.

Offline SFPI passed NCRISC, BRISC and all three TRISCs for
settings 0, 15 and 29. The B1 and B16 Mamba writers compiled
with the shared helper. A C++ test extracted the actual
`send_columns` function, substituted packet observers and
checked every source and destination against the prior pull
layout for page counts 0 through 8. It checked that no packet
was duplicated or omitted and all 100 cores reached the barrier.
Estimate .11 h, actual 07:33:40–07:38:23 UTC (.079 h),
including coordination on the shared files.

### Multi-user threshold results

At 3d13e5aaa13, `--schedules multi --all-buckets --test-batch
--mixed --modes 45v` passed equality against both the existing
code and B1 at all eight contexts on all four devices. Other
than row zero, mixed contexts repeat fractions 1/2, 1/4, 1/8
and 1 of the specified prefix. Timing below is the midpoint
of the original controls minus the one-page threshold in
µs for one layer. Positive values indicate a saving.

| Load | Batch | 1024 | 2048 | 4096 | 8192 | 12288 | 16384 | 24576 | 32768 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| balanced | 2 | -0.32 | -1.25 | 0.41 | -15.90 | -10.85 | -13.10 | -4.26 | 11.69 |
| balanced | 4 | 0.29 | 0.11 | -12.51 | 0.27 | 1.33 | -1.75 | 0.11 | 0.75 |
| balanced | 6 | 0.30 | -14.36 | -6.66 | 9.26 | 1.24 | 1.57 | -0.28 | 1.77 |
| balanced | 8 | -0.32 | -16.10 | -4.77 | 13.88 | -0.34 | 0.24 | -0.74 | 0.76 |
| balanced | 16 | -14.92 | -0.78 | 19.58 | 0.47 | 0.13 | -0.41 | 1.08 | -1.09 |
| mixed | 2 | 0.10 | -0.18 | -0.14 | -12.36 | -3.12 | -23.41 | -11.24 | 0.03 |
| mixed | 4 | 0.28 | -0.37 | 0.25 | -11.54 | -14.98 | -7.48 | -15.23 | -3.20 |
| mixed | 6 | 0.10 | -0.32 | -10.52 | -3.59 | -3.83 | 6.34 | -19.98 | -16.60 |
| mixed | 8 | -0.14 | -0.81 | -11.79 | -1.64 | -5.56 | 8.15 | -10.55 | -15.06 |
| mixed | 16 | -8.57 | -8.11 | -1.88 | -4.38 | 0.07 | -15.34 | -64.92 | -100.00 |

The writer threshold of eight remains preferable for B2 and up.
At equal B8/8192 the control, one-page and repeat times were
295.220, 281.066, 294.673 µs. Across six layers this saves 83.3
µs, just below the 90–110 µs estimate. At mixed B16/32768 the
same comparison gave 779.864, 881.237 and 782.615 µs. Sending
V on the writer too soon introduces waits for the initial
projection. The change also competes with requests already
using both networks. Very uneven batch lengths are common
when an evaluation client starts a new problem. Keep the
extra setting available for diagnostics only. Estimated .025 h,
actual 07:56:34–07:57:59 UTC (.024 h), plus .004 h for
inspection. The run overlapped the probability study.

### Short decode transfer results

At 53c5624d17f these were the µs saved per layer against
the midpoint of the original controls. The standalone trial
ran the Q4K5 compensated path with two value planes and
the one-page single-user threshold. For positions 0–1023
the current row is included in the direct-gather limit of
eight pages. The timings at 1023 and 1024 straddle this change.

| Move mask | 128 | 192 | 255 | 256 | 512 | 1023 | 1024 | 4096 | 32768 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.73 | 3.22 | 3.35 | 2.13 | 1.79 | 2.09 | -0.61 | 0.04 | 0.09 |
| 2 | 7.19 | 7.46 | 7.26 | 7.90 | 7.42 | 8.33 | 7.96 | 9.85 | 3.24 |
| 4 | -0.40 | 0.14 | -0.24 | 0.16 | 0.20 | 0.18 | 0.12 | 0.11 | -1.19 |
| 8 | 0.15 | 0.10 | -0.36 | -0.24 | -0.02 | 0.43 | 0.15 | 0.25 | 0.18 |
| 16 | 4.26 | 4.05 | 3.93 | 4.51 | 4.05 | 4.32 | 4.37 | 8.19 | 4.42 |
| 7 | 11.82 | 11.50 | 11.62 | 11.67 | 7.97 | 11.13 | 8.21 | 10.17 | 4.72 |
| 15 | 11.70 | 11.58 | 11.71 | 11.87 | 8.37 | 11.51 | 8.35 | 8.95 | 4.65 |
| 21 | 6.44 | 7.91 | 8.41 | 6.07 | 4.73 | 8.09 | 4.92 | 8.22 | 4.39 |
| 29 | 6.76 | 8.37 | 8.66 | 5.73 | 4.67 | 8.12 | 5.21 | 7.85 | 4.18 |

All B1 variants matched on all four devices. The solo result
also matched B16, including the 1023/1024 boundary. At 128
the two controls were 99.211 and 98.288 µs. Mask 7 achieved
86.927 µs, or 11.82 µs/layer against the 3–7 µs estimate.
Across six layers this would save 70.9 µs, roughly 2.17
tokens/s/user at 174 tokens/s. At 32768 the same setting
measured 189.503 µs against 194.282 and 194.170 µs. Recommend
7 for single-user decode. Mask 15 was marginally better on
some short points but 1.22 µs slower at 4096. The non-mover
settings used by other batches are unchanged. Estimated
.03 h, actual 08:00:52–08:01:54 UTC (.017 h). Review, waiting
and concurrent eval timing work 07:38:23–07:48:43 UTC (.172 h
including .077 h also covered in eval notes).

### Accuracy of the probability and value product

The first four-plane cache results left L12 with a post-layer
relative norm error of 0.0006469 and L19 with 0.0005288 under
a fixed input. The next candidates were the exponent-to-FPU
conversion, alignment of P and V within a group of eight
positions, and the interaction between numerator and denominator.
The goal was to improve the update while keeping the K and V
storage, page contents and query/key grids unchanged. Changing
the temporal V grid would require rewriting past V as new tokens
in the same eight-row group arrive.

`tt.attention_pv` at a23d6fa9cbd projects incoming TT residuals
from the final 1024 rows of snapshot 20261227-034657-8df9c01ca0f
with FP32 checkpoint weights. For twelve fixed causal positions
it compares the update and residual to FP32 SDPA. Each case uses
the same four Q4K5 products with the K8 alignment estimate, page
maximum, denominator and inter-page rescaling as explicit in
the script. The CPU model omits SFPU and TP error, assumes ideal
QKV and O projections, and uses explicit FP32 exp. Within this
model the probability-split forecast combines P before the
V-low product and recomputes the denominator after the grid
conversion. This forecasts sensitivity and is separate from
the device check.

| CPU estimate | L12 post | L19 post |
|---|---:|---:|
| FP32 P, unrestricted PV | .00017940 | .00007425 |
| FP32 P, estimated PV alignment | .00037647 | .00025684 |
| Truncated TF32 P, estimated PV alignment | .00037960 | .00027057 |
| Nearest TF32 P and matched denominator | .00037582 | .00025509 |
| Three-bit P grid and aligned residual product | .00017978 | .00007700 |
| Four-bit P grid and aligned residual product | .00017994 | .00008027 |
| Three-bit V grid per scalar | .00033874 | .00026039 |
| Three-bit V grid per eight positions | .00034114 | .00026195 |

The matched denominator improvement alone is small. Keep the
original FP32 exponentials for the denominator. Add a three-bit
grid to the operands sent to the FPU. One SFPU pass forms high
and low BF16 tiles in groups of eight positions, followed by
the four products of both probability and both value planes,
all accumulated in one FP32 destination. A single extra CB of
16 KiB per core holds eight transient BF16 tiles. The fixed-peak
path waits for the last probability tile before starting PV.
The existing `CASCADE_UNITY` experiment cannot be combined with
this path. The paired selector is off by default. Use
`CASCADE_PV_MODE=2` with mode 4 and split K/V layers, optionally
limiting the work with `CASCADE_PV_LAYERS=12,19`. The selection
is pinned at cache allocation. Both decode and prefill use the
same per-layer flag and build key.

Each selected layer adds two QK-equivalent matmuls with no
additional DRAM transfers. At the last T1024 this adds a 28.9 ms
HiFi4 floor on top of 86.7 ms for four QK and two PV products.
The expected cost including the SFPU and extra L1 round trip
is 55–80 ms there, or 28–41 s across the full 1M prefill for
one affected layer. This estimate motivated per-layer selection.
Forecast L12 and L19 post errors are around .0003 and .00025
respectively once upstream projection error is included.

Offline SFPI passed both decode extremes and all three prompt
head counts. A CPU-only extraction of `weight_tiles`,
`page_layers` and `Cache` confirmed that `roofline.check_precision`
accepts matching bulk/page PV counts 1, 2 and 6. It rejected
deliberately inconsistent counts. Cache selection rejected
non-attention layer IDs. Estimated .20 h investigation and .25 h
implementation. The first estimate and controls used 07:48:43–
07:51:35 UTC (.048 h). Implementation, SFPI validation and
metadata controls used 07:51:35–07:56:44 UTC (.086 h).
The two CPU studies took .008 h and .012 h within the first
interval. Estimated board time .04 h.

#### Cheaper probability grids

A second CPU pass compares all four aligned products with the
original denominator in `tt.attention_pv --planes products`.
Each entry is the relative post-layer norm on the same twelve
rows. Omitting the smallest product here means dropping
P-low times V-low.

| Bits | Group | Products | L12 | L19 |
|---:|---:|---:|---:|---:|
| 3 | 8 | 4 | .00018093 | .00008709 |
| 3 | 16 | 4 | .00018289 | .00009402 |
| 3 | 32 | 4 | .00018379 | .00009931 |
| 3 | 128 | 4 | .00019072 | .00010835 |
| 4 | 16 | 4 | .00018122 | .00008468 |
| 3 | 8 | 3 | .00018335 | .00009824 |
| 3 | 16 | 3 | .00019066 | .00010767 |

Retain all four products. A common four-bit grid over a
sixteen-position face needs one local row maximum instead of
two masked half-row maxima. It removes about 15–20 SFPU
instructions per pair of vectors. At 8.59 billion scores
for the final T1024, 110 workers, 32 lanes, two vectors per
pair, this suggests a 13–18 ms saving before issue stalls or
overlap. No extra workspace is needed. Further removing all
the shuffles with a per-position grid fails the CPU test.
`--planes columns` estimates best post errors .00034576 and
.00022297 with two fractional bits. Adjacent pairs with
three fractional bits give .00033197 and .00021154.

The additional `--planes fixed` study holds the coarse spacing
constant and models one stripe of eight consecutive pages.
The comparison uses the actual running maximum through each
page. A 1/32 grid yields .00018304 and .00009054, close to
the four-bit face grid (.00018115 and .00008465). It avoids a
peak estimate and uses one shared immediate. A CPU float
control swept all 16,777,217 multiples of 2⁻²⁴ from zero through
one. Adding 393216 then subtracting 393216 always rounded to
the same 1/32 multiple as multiplying by 32, rounding to
nearest even and dividing by 32. Smaller probabilities may
still be represented only in the low plane, so check both the
short and long device outputs.

7dc4aa8c940 implements `CASCADE_PV_GRID=4x16` for the face-wide
grid and `5x0` for fixed spacing. The default `3x8` retains the
original SFPU split on paired layers. Independent prefill tests
use `--pv-grids 4x16 5x0` on the same mesh. The compiled flags
are shared between prompt and decode. Both alternatives passed
offline SFPI for B1, B16 and three prefill head counts, including
all three TRISCs at each width. Neither changes layer selection,
CB usage or FPU work. Estimate .15 h. Investigation and
implementation used 07:56:44–08:05:46 UTC (.151 h including
the queue monitoring above). Product, column and fixed CPU
estimates used .014, .018 and .016 h within this interval.
A second CPU run produced the same logged original and product
numbers exactly in .028 h.

#### Longer fixed-history PV controls

`tt.attention_pv --planes suffix --layers 12 19 5 26 33 42`
uses the same captured residuals over 16,384 tokens, including
the last prefill row (15999) and last decode row (16383). Q,K,V
and O are recomputed in FP32 before testing the K8-aligned
four-product Q4K5 score approximation and two BF16 V operands.
The FP32 reference uses the same inputs. Maintain independent
running maxima for twelve interleaved prefill stripes or
96 decode stripes before a final merge in FP32. The earlier
history before the 16,384 rows is excluded. The table gives
relative L2 of the concatenated post-layer rows, multiplied
by a million. The unpaired control truncates P to TF32.
Ideal PV uses FP32 P and unrestricted products after the
same QK approximation. Small differences in either direction
can result from cancellation in the complete branch.

| Index | Unpaired | Ideal PV | 3×8 | 4×16 | 5×0 |
|---:|---:|---:|---:|---:|---:|
| 5 | 114.54 | 12.30 | 13.22 | 14.40 | 19.64 |
| 12 | 197.93 | 31.33 | 31.18 | 31.52 | 32.47 |
| 19 | 136.39 | 43.72 | 44.23 | 43.82 | 44.90 |
| 26 | 130.03 | 34.08 | 34.99 | 34.66 | 37.24 |
| 33 | 47.58 | 6.70 | 6.82 | 7.22 | 7.39 |
| 42 | 242.99 | 22.26 | 22.92 | 25.31 | 31.21 |

Layers 12 and 42 have the largest conditional gains.
An early-layer perturbation also changes future layers and
cached activations, which this probe cannot quantify. Check
all six layers together before removing any. The faster
constant spacing gives the greatest penalty on 5 and 42
but is still well below the corresponding unpaired errors.
Estimated .20 h, CPU execution 08:07:54–08:14:15 (.106 h)
with one nice-19 thread. Setup and review 08:06:02–08:07:54
and 08:14:15–08:14:43 UTC (.039 h).

Offline inspection of the SFPI math object for a four-head
prefill worker gives a second cost estimate. With LTO off for
disassembly, the first body before the paired replay contains
roughly 69, 38 and 16 SFPU and pointer-advance instructions
per pair of vectors on the three paths. At 1.35 GHz their
nominal issue times are 62, 34 and 14 ms per layer at the final
T1024. This predicts a larger 4×16 gain than source-level
operation counting because even short shuffle chains incur
extra scheduling stalls. The actual device compiler uses LTO.
These estimates omit overlap, branches and pack/unpack waits.
Offline inspection 08:10:12–08:11:40 UTC (.024 h versus .04 h
estimated), in parallel with the fixed-history run.

#### Paired PV on the device

At 0ec70c49fa9, an offline
descriptor check selected `CASCADE_PLANE_CLIP=1`,
`CASCADE_PV_MODE=2`, `CASCADE_PV_GRID=5x0`,
`CASCADE_GQA_SHARE=1`, `CASCADE_GQA_B1_MOVE=7` and
`CASCADE_GQA_B1_STREAM=1` with automatic gathers, both
split caches, Q4, K5 and mode 4. A stand-in for the pybind
descriptor types captured the live `attention_prefill.run`
arguments. All prompt kernels including packed pages used
the same PV bits. T128/256/512/1024 paired output included
`CLIP_DENSE` in addition to sharing. T32 and decode keep
their original projection split. CB usage was 493568 bytes
at T32, 911360 at aligned prompt sizes and 774144 on the
two additional workers at T1024. The decode selectors gave
the same probability arithmetic for every bucket.

Offline SFPI initially reported an out-of-range assertion
for the wide writer when given the probe's default ten
coordinates. Supplying the eleven coordinates generated by
the actual T1024 descriptor completed the check. B1 and B16,
T32, T128 and both T1024 worker subsets passed on NCRISC,
BRISC and all three TRISCs. Estimate .05 h, actual 08:22:17–
08:24:02 (.029 h). Queue waits 08:15:02–08:22:17 and
08:24:02–08:41:12 (.407 h together) overlapped other trials.

The device command uses `tt.test_attention_precision`, the
20261227-034657-8df9c01ca0f input snapshot and the exact
1,048,576-row teacher cache for L5. It selects `--modes 4
--layers 12 19 --sizes 1024 512 256 128 32 16 8 6 4 2 1
--decode-prefix 641 --split-key --split-value --verify-joins
--query-bits 4 --key-bits 5 --round-query 0`. The L12/19
comparisons use the original unpaired dense projection
weights. All PV candidates share the four QK products, both
K and V planes, shared T1024 reads, automatic gathers, FP32
partials and the same ring. The first candidate a23d6fa9cbd
ran 08:41:12–08:42:22 UTC (70.01 s, .019 h versus .04 h
estimated). T1024 at L5 matched the eight T128 calls exactly.
The three-bit grid cost 122.48 ms extra at the final T1024,
more than the forecast 55–80 ms. Its CPU forecast omitted
QKV and O projection errors. The observed improvement on
short T1024 cases was consequently smaller than projected.

7dc4aa8c940 repeated the same measurements with
`--pv-grids 4x16 5x0`. All candidates passed the all-rank
and join checks. Measured 09:01:43–09:03:37 UTC (114.02 s,
.032 h versus .05 h estimated). The 4×16 and 5×0 columns are
independent arithmetic comparisons to FP32. Within each
column, all positions and appends checked by the harness
matched exactly across the tested layouts.

| Measurement | 3×8 | 4×16 | 5×0 |
|---|---:|---:|---:|
| L5 final T1024 mixer, ms | 300.972 | 269.321 | 245.919 |
| L5 relative post error | .00018131 | .00018226 | .00018372 |
| L5 relative update error | .00037392 | .00037587 | .00037888 |
| L12 cold T1024 post | .0005713 | .0005714 | .0005719 |
| L12 cold T1024 mixed | .0011144 | .0011144 | .0011145 |
| L19 cold T1024 post | .0004607 | .0004605 | .0004618 |
| L19 cold T1024 mixed | .0005890 | .0005892 | .0005899 |
| L12 T1024, µs | 2336.505 | 2284.449 | 2254.370 |
| L12 T128, µs | 249.853 | 250.249 | 249.920 |
| L12 B1 at 641, µs | 107.819 | 105.717 | 104.671 |
| L12 B16 at 641, µs | 157.690 | 155.439 | 153.802 |

The 5×0 grid is preferable for the next joined trial. Its
extra L12/19 post error versus 3×8 is below .000002 while
the mixer at 1M is faster by 55.05 ms. The face-wide grid
saved 31.65 ms, near the second estimate from compiled
instruction counts. These probabilities and paired V
together add 67.42 ms versus the unpaired-P control with
both V planes. If the cost scales with context, this is
about 34.5 s/layer over the cold 1M path. The cold update
and inherited-cache tests still need the joined FP32 and
timing checks to decide on activation. The second job
waited behind other users of the same local runner between
08:42:22 and 09:01:43 UTC (.323 h).

### Overlapping the next split with the current value product

In the 5×0 variant the extra 67.42 ms includes about 28.9 ms
of additional matmul floor, ~14.5 ms SFPU issue and another
24 ms exposed by staging, storage and loss of the previous
overlap between final QK and first PV. A lower bound for
the four-plane QK plus the four probability/value products
is 115.6 ms before tile padding, copy, SFPU and correction.
Compulsory shared reads are about 77.6 ms, already below
the math floor. The existing 110-worker assignment uses
seven nearly full waves. Reducing contention or changing
worker allocation alone is unlikely to recover 3% of a
complete 1M prefill.

5842fe2fc5e tries `CASCADE_PV_OVERLAP=1` only at T1024
with the fixed-peak schedule and the fixed 1/32 grid. The
writer still appends all KV and clears any empty tail tiles
first. After the writer retires its last write, the reader
gets metadata and can release queries to compute. Compute
then reuses the 16 BF16 tiles of CB2 as a double buffer.
The first head uses the original conversion. For every
subsequent head the pack thread splits two future tiles
in DST4…7 at a time, while the math thread accumulates the
current four products in DST0…3. The lower bank stays live
over both handoffs. Coarse and residual P are consumed in
that order first with coarse V and then with residual V.
The final mask, denominator and running-state corrections
stay on their original paths. No extra cache bytes, work
tiles or persistent storage are allocated.

This could hide three of four splits and associated tile
packs. With 1024 SFPU instructions and eight BF16 packs
per head, expect 15–22 ms improvement before handoff costs,
or 46–68 s across six layers at 1M if the gain scales with
context. Require at least 3% projected end-to-end saving
and exact independent controls. All five kernels compiled
on both T1024 groups. The first offline PACK compile needed
the two-tile offset specified in raw rows because
`DEST_TILE_SIZE_RAW` is only available on MATH in this
translation unit. The PACK object repeats the same fourteen
data opcodes as MATH, with low results two slots away rather
than four and one row increment of four replacing two
increments of two. The check compared the disassembled
instructions directly.

Estimate .15 h development and .025 h on device. Study
08:58:03–09:03:06 and implementation 09:03:06–09:05:47
UTC used .129 h, overlapping the second probability trial.

#### Bound on skipping zero coarse probabilities

The fixed coarse grid rounds probabilities below 1/64 to zero.
If all 32 query rows in one head give zero coarse weights
across 128 positions, two of the four products could in
principle be skipped. The optimistic compute bound is
28.9 ms per layer times that fraction. Before designing
any skip path, I took the final 32 prefill rows in each
`attn-{index}.pt` captured at 8df9c01ca0f. Reorder the K cache
by the saved table, include all 8188 complete prior pages
and multiply the saved projected Q against K in FP32. Take
each row's maximum over the 128-key page, subtract the
running maximum on each of twelve interleaved stripes,
and divide by √128. Count pages with all 32 scaled differences
below −4.2, slightly below log(1/64). The sample estimates
opportunity on earlier TT activations. It is insufficient as
a proof of zero on a later device build.

| Layer | Across all heads | Least sparse rank |
|---:|---:|---:|
| 5 | 23.47% | 6.51% |
| 12 | 20.11% | 10.27% |
| 19 | 19.48% | 0.03% |
| 26 | 4.65% | 3.11% |
| 33 | 0.54% | 0.28% |
| 42 | 1.26% | 0.29% |

All ranks rendezvous at the output of each layer. Even if the
least sparse rank could save the full corresponding share of
two dense matmuls, the sum across all six would save about
5.92 ms on the final chunk or 3 s over 1M. This is too small
to justify extra checks and branches on every page. CPU only.
Estimate .04 h. Review 09:06:42–09:07:30 and execution
09:07:30–09:08:09, about .024 h including the .011 h probe.

#### Timing and correctness of the overlap trial

The first trial started 09:45:23 UTC after other queued
work. Waiting from 09:08:09 to 09:37:37 used .491 h.
During the rest of the wait I checked score precision.
At 5842fe2fc5e the baseline L5 SDPA median was 244.825 ms.
The first overlapped result differed at 2,902,393 of
8,388,608 mixed activation entries (34.6%). Its maximum
absolute difference of 100,663,296 precludes any use.
The exactness assertion stopped the test before the timing
loop. The device job used 25.01 seconds (.007 h).

47e7faec2e0 targets the overlap fault. The previous replay
issued a MATH counter update from PACK in the inner loop
while MATH used its own counters for PV. The revised loop
advances by two raw rows with each residual store using
PACK address modifier six, as in the exponent kernel.
It also initializes the PACK SFPU explicitly before that
loop. The two T1024 variants compiled on all three TRISCs
after adding the FP32 template argument to the SFPU init.
A failed comparison now also reports mismatches by head.
Estimate .08 h investigation, .025 h device. Review and
implementation 09:45:54–09:49:42 UTC took .063 h including
the local commit hook.

The second device run (47e7faec2e0, 09:52:56–09:53:17 UTC,
.006 h) held the baseline at 244.718 ms and failed with
exactly the same mismatch count and maximum. Both the
initial and revised replays are disqualified. The first
four heads of the coarse output had 162156, 241426,
244174 and zero differing entries across the four ranks.
For heads 4–7 the counts were 193135, 244515, 254382
and zero. The worst absolute errors grew from .401 on
the first member of a group to 262144 on the second
and 100663296 on the third. This pattern rules out a
uniform loss in the P split. The last head reads split
terms prepared by its predecessor and is always exact.

The first three heads issue a direct FP32 copy into
destination slots 4 and 5 before starting a new product
in slots 0–3. Blackhole's
`llk_math_eltwise_unary_datacopy.h` follows that transfer
with a CLR_16 operation to mark a destination as valid.
The face indices are computed with `dst_index & 3`.
The previous head's numerator could therefore become
visible to an accumulator that relied on zero flags.
fcb24b950d2 explicitly reestablishes zeros in the lower
bank immediately after the first pair of copies, without
touching the loaded upper bank. The second pair must
retain the first partial. Both worker variants compiled
on the three compute threads. Review and implementation
09:53:17–09:55:43 UTC took .041 h versus .08 h estimated.
Estimate .025 h for the same unchanged comparison.

### Clipping Q and K at the high-grid boundary

On a shared K8 grid with five fraction bits, the high
coefficient of the largest element is between 32 and 64
in magnitude. Rounding to 64 raises the alignment exponent.
Clamping the leading operand to ±63 before forming its
BF16 residual allows the high Q and K fractions to occupy
ten bits in total. All four score products are retained.
The cost is a min and max per Q or K channel, once on the
projection path and never per KV read. Neither cache size
nor tile counts increase.

The following CPU comparison uses the input samples of
`attention_pairs` from 20261227-034657-8df9c01ca0f. Only
the captured suffix of 16,384 tokens participates. The
original 12 rows plus 24 equally spaced rounded positions
from 15,872 to 16,383 inclusive give 34 distinct rows.
After FP32 normalization, generate FP32 Q, K and V and
the two simulated projections below. Compute per-eight
alignment error as in `attention_probabilities.matmul`
for each term. Add this correction to the FP32 projection
of the summed planes. In the paired projection use the
six-bit normalized input, four-bit weight, clipped high
terms and BF16 residuals. The mixed case uses these pairs
for the first 16,000 prompt rows and a three-bit normalized
input split with ordinary BF16 weights for 384 decode rows.

For each score plane multiply the two BF16 terms in FP32
and apply the same K8 correction to the product. Sum the
four planes and softmax the causally valid logits after
subtracting the maximum and scaling by 1/√128. Multiply
the change in probabilities by the exact V, apply FP32 O
and divide the resulting norm by the FP32 post-residual
norm. The projection-only column skips the score split
and alignment error. Values below are **estimates ×10⁶**
of this relative error. The histories use earlier device
residuals. These estimates exclude history before the
suffix, online softmax rounding, V and O projection drift
and subsequent propagation.

| Layer | Projection | Projection only | Q4 K5 | Q5 K5 clipped |
|---:|:---|---:|---:|---:|
| 5 | paired | 3.25 | 12.48 | 6.99 |
| 5 | mixed | 20.09 | 22.87 | 20.49 |
| 12 | paired | 39.75 | 133.20 | 62.80 |
| 12 | mixed | 56.63 | 138.39 | 74.43 |
| 19 | paired | 24.67 | 49.86 | 38.96 |
| 19 | mixed | 43.27 | 65.22 | 55.31 |

A smaller 12-row comparison keeping the largest 128
probabilities plus 384 stratified samples predicted L12
paired error increasing from 69.9 to 73.7 in these units.
The expanded control included the entire 16K prefix for
each selected query and captured a large L12 outlier.
The worst paired row improved from 554.16 to 194.29.
The clipped grid appears worth measuring. This comparison
alone cannot predict the top-1 gate at maximum context.

The CPU probes used one low-priority thread. A temporary
AVX512 implementation accelerated the alignment model.
The first comparison exposed a signed maximum on unsigned
exponent sums. The corrected version matched the PyTorch
helper exactly on three 8×2688 by 128×2688 BF16 products
including zeros. Estimate .12 h total for CPU bounds,
actual 09:37:37–09:43:40 UTC (.101 h). This includes the
12-row 32+64 and 128+384 estimates (.003 and .010 h),
temporary vectorization and controls, the projection-aware
128+384 estimate (.027 h) and the expanded comparison
(.030 h).

09f963af848 adds `CASCADE_QK_CLIP=1` on mode-4 layers
with split keys and Q5 K5. It rejects the three-term
rounded query and other grid widths. The shared projection
helper covers T32, decode, page and bulk paths. Levels
without a low K plane retain their selected query grid.
This selector is independent of `CASCADE_PLANE_CLIP`,
which controls dense weights and their normalized inputs.
A CPU sweep exercised 1,960 selector cases. On T32, 128,
256, 512 and 1024 synthetic layouts, add/subtract offset
rounding with clipping produced the same high and low
BF16 entries as the teacher cache preparer. Each layout
also rejected the unclipped negative control. The device
test checks the Q and K grid spacing, residual bound and
presence of clipped terms. Estimate .07 h, implementation
and checks 09:43:40–09:46:04 UTC (.040 h).

The board trial used the same exact L5 teacher and L12/19
short snapshot as the PV-grid study with unpaired dense
weights, PV grid 5×0, `--query-bits 4 5 --key-bits 5 5
--round-query 0 0 --qk-clip 0 1`. Both cases passed the
all-rank, exact packed/resume layout and cache append
checks on T32,128,256,512,1024 and B1,2,4,6,8,16 at prefix
641. The last T1024 at 1M matched eight T128 appends.
All entries use 09f963af848. Device 09:51:48–09:52:56 UTC
(.019 h versus .04 h estimated).

| Measurement | Q4 K5 | Q5 K5 clipped |
|:---|---:|---:|
| L5 post, final T1024 | .00018372 | .00018329 |
| L5 query | .00009129 | .00008494 |
| L12 post, cold T1024 | .00057192 | .00056191 |
| L12 query | .00004112 | .00002980 |
| L12 mixed | .00111452 | .00112187 |
| L19 post, cold T1024 | .00046184 | .00046013 |
| L19 query | .00007946 | .00007286 |
| L19 mixed | .00058986 | .00058827 |
| L12 post, B1 | .00036244 | .00035125 |
| L19 post, B1 | .00051256 | .00052438 |
| L12 T1024, µs | 2249.27 | 2254.98 |
| L12 T128, µs | 247.94 | 249.51 |
| L12 B16, µs | 154.48 | 153.82 |
| L12 B1, µs | 104.04 | 104.48 |

The short unpaired layer test shows a clear reduction in
the error of projected queries and smaller reductions in
the error of most full layer outputs. Some single-token
results were worse. This motivates a complete model
measurement before choosing the release precision.

### Exact overlapped probability split after clearing the accumulator

At fcb24b950d2 the only kernel change since the last failure
was explicitly clearing the lower half of DEST after copying
the first two tiles of the next head to 4 and 5. The same
`--probe-pv-overlap` test passed. This result supports the
stale accumulator diagnosis. The command used mode 4,
split K and V, Q4 K5, PV grid 5×0 and the same teacher
and joins as the earlier probability grid study. The
overlapped path uses this grid independently of Q or K
clipping. The first, repeated and re-disabled outputs
matched all 8,388,608 entries of the original mixed
tensor exactly, including both planes on all four ranks.
T1024 matched eight independent T128 dispatches with
the same initial cache. L12 and L19 passed their original
tests of counted and packed layouts, cache writes, prompt
widths and decode buckets. All 23 saved FP32 comparison
records reproduced the non-overlapped Q4 K5 records at
09f963af848 exactly.

| L5 SDPA at 1M (T1024) | Five synchronized measurements, ms | Median, ms |
|:---|---:|---:|
| Before | 242.982, 245.798, 246.435, 246.421, 246.417 | 246.417 |
| Overlapped | 229.767, 231.319, 232.683, 233.197, 233.483 | 232.683 |
| After | 243.832, 246.470, 246.475, 246.607, 246.526 | 246.475 |

The mean of the two control medians exceeds the candidate
by 13.763 ms (5.59%), slightly below the initial 15–22 ms
forecast. With six layers and linear cost over 1024 chunks
of increasing context, that projects to 42.28 s saved at
1M, or 3% of a 1409 s baseline. The measured 232.68 ms is
still 2.01× the 115.6 ms matmul floor. This projection
excludes changes outside the attention mixer. At prefix
zero the L12 whole layer used 2254.88 µs at T1024 versus
2249.27 µs in the earlier control. Most work there is
outside the full-page branch.

The candidate can be selected for integrated validation
with `CASCADE_PV_OVERLAP=1`, paired probabilities and
values, fixed peak and the 5×0 grid. Only the T1024
complete-page branch changes. Use REPORT.md for final
integrated measurements and settings. Device 10:15:40–
10:16:52 UTC on December 27, .020 h versus .025 h
estimated. Other queued work delayed the trial about
.33 h after the fix. Preparing and checking the records
at 09:49:52–09:53:17, 09:55:51–09:56:24 and 10:16:39–
10:17:19 used approximately .077 h versus .1 h estimated,
including time observing these device runs.
