# TP4 MoE stage

Each 9×8 worker array holds a replicated BF16 tile row of MLP inputs in CB0. Four workers compute 32 sigmoid scores each. One writer per valid token selects eight experts by biased score and normalizes the unbiased scores using aligned integer significands. A coordinator sorts the union in expert order for all rows. In each group of eight experts the 72 workers each compute 32 local intermediate channels. The SiTU result is multiplied by the per-row routing weight before BF16 conversion. All workers gather these 72 tiles, each projecting one output stripe and carrying its FP32 partial across groups. The caller sums CB16 across ranks. Keep the gate bias in FP32 when loading the checkpoint. Include FP32_COPIES in the unpack_to_dest_fp32 tuple when constructing the compute config.

A B1 chip reads 0.59 MB of router weights, 21.23 MB of gate/up and 10.62 MB of down weights. At 512 GB/s the useful DRAM floor is 63.36 µs. A group does 216 tile matmuls on each worker, or 10.24 µs of HiFi4 math at 1350 MHz. One 72-tile activation exchange moves 144 KiB per worker. At larger batches unused slots in the final group repeat expert zero with a zero multiplier. CB42–50 add 340 KiB per worker. Semaphore 5 counts score stripes, 6 broadcasts phase completion and 7 counts arrivals at the coordinator. The program initializes all three to zero.

## Attempts on 18 December 2026

| Start UTC | Work | Estimate h | Actual h | Outcome |
|---|---|---:|---:|---|
| 15:34 | Design, packing and first fused stage | 0.5 | 0.11 | CPU simulation on 32 positions at visits 0, 5, 18, 23, 47 agreed on all top-eight sets. TP sums vs FP32 had 0.00201–0.00320 relative error and 0.99984–1.00046 gain. Across all 48 visits BF16 input rounding alone changed the selected set in 10 of 1536 rows. |
| 15:41 | Device diagnostic | 0.4 | 0.17 | 6e45bf1792 and e30da49c7d detected the coordinate gap between columns 7 and 10. All ranks report identical NoC0 and NoC1 maps. Split at the gap in a2761c89d43. B1 took 194.30 µs traced including I/O, 134.19 µs within the median worker and 39.15 µs gathering 32 rows. First row changed by up to 0.00807 at B16. |
| 15:51 | FP32 copy and partial gather | 0.15 | 0.04 | 8f3296e606b removed rounding through SrcA on each group boundary. Reading the two first face rows at B1 reduced activation gathering from 39.15 µs to 4.19 µs. On visit 0 the median B1 worker took 97.66 µs including routing. |
| 15:53 | Larger prefill | 0.7 | 0.13 | Grouped up to 32 tokens per assignment block. e5bea54a3d failed in SFPI 7.95.0 (rvtt_synth_split compiler error for the tilize call on TRISC2). |
| 16:01 | Blackhole fast tilize | 0.2 | 0.07 | Compiled the failing TRISC2 kernel offline and confirmed fast_tilize works. 150bd0480c ran 32, 128, 512, 579 and 2048 rows in 1.46, 2.12, 3.42, 3.74 and 10.34 ms on visit 0. Overlap was exact. |
| 16:05 | Activation broadcast and prefetch | 0.15 | 0.09 | Reverted the 144-multicast exchange and extra down staging. On visit 5, 2048 rows regressed from 10.38 ms at a54ef04881 to 13.23 ms at 2f6db9947b. The latter ran with 1368 KiB worker memory. Route captures showed identical expert choices on all TP ranks. |
| 16:10 | Confirm baseline exchange at 1368 KiB | 0.05 | 0.07 | 1f5c9e068cd measured 2.116–2.119, 3.423–3.428 and 10.369–10.379 ms for visits 0 and 5 at 128, 512 and 2048 positions. Shared prefixes matched exactly. Visit 23 exceeded the strict check, see below. |
| 16:16 | Router accumulation | 0.10 | 0.07 | Three 24-tile dot products with an FP32 SFPU sum reproduced both near ties at visits 18 and 23. Removed the experiment and retained all acceptance checks. |
| 16:20 | Attribute numerical differences | 0.10 | 0.04 | 75c913454f9 added packed CPU arithmetic at the device-selected expert IDs. Tested at a0bbd34910. Matched-choice rank relative error was 0.00185–0.00207 for visits 18, 23 and 47. The independent choice checks still failed on the same two near ties. |
| 16:40 | Profile and split DRAM readers | 0.22 | 0.15 | f02957a74d6, opt-in only. Gate and up reads on the writer for 2–4 worker rows reduced median worker time from 97.8 to 91.5–93.0 µs at B1. At B16, two rows reduced visits 0 and 5 from 686.62/582.22 to 623.00/532.52 µs. Outputs identical across all tested variants. |
| 16:50 | Match decoder expert sums | 0.16 | 0.15 | 076a3f21922 gathered the FP32 partial before each expert. First 32 rows on all 4 ranks now agree bitwise with decoder on 25 cases over five visits. Full shared prefixes agree at all lengths. 2048 tokens took 10.58 ms vs 10.38 ms on visit 5. Independent CPU routing discrepancies persist at visits 18 and 23. |
| 16:52 | Trim final decoder expert wave | 0.10 | 0.14 | 7d503b4ddd0 omitted unused experts. Across 5 visits, three rows of gate/up on the writer lowered B1/B3/B16 median worker times from 97.77/298.92/577.56 µs to 88.26/222.82/500.52 µs. 60 probes passed with identical overlaps. |
| 17:00 | Expert accuracy attribution on CPU | 0.12 | 0.03 | 2f89fc5949b tested 32 actual dispatched positions. Holding expert IDs fixed, inner weights were BF16-exact. Relative errors in the table below. |
| 17:01 | Opt-in decoder and dynamic replay | 0.06 | 0.02 | c796e391aff adds dual-reader configuration to decoder with CB51 aliased onto CB1 after routing. Full-model validation is separate. |
| 17:03 | Device precision | 0.22 | 0.14 | 92ba17f7f31 passed all 40 device tests on micro_fp32. Lower input and activation precision results below. |
| 17:06 | Earlier scratch clear | 0.10 | 0.33 | aa6341459e passed 30 cases. Median B1/B3/B16 time with 3 writer rows was 87.75/210.89/485.16 µs versus 88.26/222.82/500.52 µs without early clearing. |
| 17:08 | Scaled cache and wiring | 0.16 | 0.10 | 045c652d02e and b6414b7c88b prepare and load 46 GiB across all 24 physical layers separately. Verified a saved expert per layer bitwise against FP32 reconstruction on all ranks. |
| 17:14 | Wide scaled prefill | 0.40 | 0.44 | 83141bfadea passed S. 52fa920d47e matched decoder on all four ranks for all 75 cases across S, X and XA. See details below. |
| 17:27 | Share high and low inputs | 0.20 | active | c505c273449 broadcasts each expert input to all nine workers in its row. |
| 17:30 | Long corpus and timing | 0.25 | active | cf298274388 generates 2048 normal prompt rows using reference layers 0–5 on the CPU. Visit 0 and 5 goldens include FP32 MoE inputs and outputs and the eight selected IDs. |
| 17:31 | Reuse repeated weights | 0.25 | active | fde0a1e9238 shares gate/up along runs of adjacent rows with the same expert and retains down weights across the same run. |
| 17:34 | Profile and separate readers | 0.25 | active | f60579606c5 adds stage timing. 2d4e1e59680 separates gate/up and down onto opposite NoCs. |
| 17:39 | Distribute router selection | 0.18 | active | 9e3f2af4917 shares projected scores across 64 workers for short prompts. |

### Device results on 8f3296e606b

A frozen 1×4 diagnostic ran all 72 workers and traced each of visits 0, 5, 18, 23 and 47 on micro_fp32. The diagnostic includes reading a redundant 10.62 MB of input per chip, the output and timing writes, and dispatch. Each row matched all selected expert IDs from BF16-input CPU routing. Maximum route weight difference was 0.000522. Each batch shared a prefix with the next. All shared TP sums matched bit for bit.

| Rows | Median trace µs | Max relative error vs FP32 | Gain range | Max per-rank relative error vs packed CPU |
|---|---:|---:|---|---:|
| 1 | 149.41 | 0.00359 | 0.99988–1.00318 | 0.00210 |
| 3 | 357.74 | 0.00356 | 1.00015–1.00247 | 0.00190 |
| 16 | 646.77 | 0.00336 | 1.00038–1.00118 | 0.00202 |
| 32 | 1000.12 | 0.00330 | 1.00035–1.00081 | 0.00192 |

### Prefill design

The first 128 positions from the 579-position short golden touch 91.21 distinct experts on average across 48 visits. Grouping assignments by expert takes 100.27 nonempty 32-row blocks, compared with 225.10 for four independent 32-row unions across the same visits. The useful weight floor is 0.71 ms per visit. Loading once per 32-row assignment block gives 0.78 ms before final-group padding. At 512 positions the same figures are 117.67 experts and 195.21 blocks or 0.92 and 1.52 ms. Repeating the 579 rows to reach 2048 gives 571.15 blocks and 4.44 ms.

Plan one program with row-major X striped across workers. Route 32 tokens per worker, collect sparse records and broadcast the stable expert-major schedule. Group eight expert blocks per wave. Reuse the nine-channel-tile split for SiTU, gather all activation tiles and run eight 9-tile down projections on each output stripe. Scatter-add each projection's rows to local FP32 output in stable expert order. The caller handles TP reduction.

### Near-tie diagnostic

At visit 18, 579 rows, the grouped result exceeded the 0.007 rank-relative check against CPU with BF16 inputs (0.00977). Both exchange methods reproduced it. For row 528 the CPU scores for the last two candidates differ by 0.0000109. The BF16 CPU chose expert 37. The device selected expert 8 on all four chips, agreeing with FP32. The TP sum had 0.02450 relative error over all 579 rows against FP32 and 0.00297 on the subset with unchanged BF16 reference routes. The original per-rank check remains enabled.

At visit 23, row 572, all TP ranks picked 82 as the eighth expert, matching FP32. BF16 CPU picked 57 at a margin of 0.0000425. Per-rank relative error against BF16 CPU was 0.009202 and the TP result was 0.008769 against FP32. The assertion stopped the job before visit 47.

The three-way split diagnostic in e036736cf19 completed all five visits and all five chunk sizes. Shared prefixes were bitwise identical in every case. The same two rows exceeded the packed CPU relative-error bound at 579 rows and when repeated at 2048. At visit 47, two further rows (116 and 276) had changes at margins below 0.000031, one of which agreed with FP32. This visit met the rank-relative bound.

### Decoder profile

At 32768 tokens on 6d25cf86a5, the B1 reader took 24.6 µs for the fastest gate/up stripe and 67.56 µs for the slowest. The B16 case had 239 waves and the average gate/up completion skew was 45.13 µs per wave. B16 activation gather took 17.15 µs per wave at the median worker. Splitting gate/up and down across opposite NoCs aims to reduce the gap between the 62.21 µs weight floor per eight-expert wave and the observed roughly 90 µs. This preserves static NoC routes, all attention traffic and the order of the FP32 additions.

### CPU attribution at 32 micro positions

At visits 0, 5, 18 and 23 all selected experts use NVFP4. The inner product E2M1 × E4M3 fits in BF16 exactly. Apply each gate/up outer factor after the matmul. Fold the down factor into the routed activation just before converting to BF16. The CPU study holds the reference top-eight expert set fixed. Recomputing routing with either one or two input terms selected those same sets at all five visits.

| Variant | Relative error for NVFP4 visits | Visit 47 (MXFP8) |
|---|---:|---:|
| Current BF16 | 0.00232–0.00320 | 0.00201 |
| Both outer factors separate | 0.00160–0.00219 | 0.00201 |
| Plus low input | 0.00121–0.00148 | 0.00128 |
| Plus low routed activation | 0.00107–0.00162 | 0.00153 |
| Both low terms | 2.44–3.20 × 10⁻⁶ | 2.96 × 10⁻⁶ |


### Scaled expert device measurements

S separates FP32 outer factors from the BF16 inner weights. X adds the BF16 residual of the normalized input, including in router projections. A adds the BF16 residual of the activation after multiplying the routing weight and the down factor. XA retains both terms. For B1–16, the decoder uses the bottom two tile faces for these residuals. The down projection carries two independent FP32 accumulators through the selected experts and merges them only after the last group.

The table gives median worker time and relative TP-sum error over visits 0, 5, 18, 23, 47 on the 32-row micro golden. All 40 cases in 92ba17f7f31 matched selected IDs and preserved the first row bitwise across batch sizes. The maximum XA relative error was 0.001082 at B1 and 0.000931 at B16.

| Mode | B1 µs | B1 error | B16 µs | B16 error |
|---|---:|---:|---:|---:|
| S | 88.56 | 0.002282 | 507.71 | 0.002133 |
| X | 88.51 | 0.001502 | 507.66 | 0.001547 |
| A | 91.74 | 0.001223 | 626.27 | 0.001663 |
| XA | 92.29 | 0.000706 | 628.61 | 0.000848 |

For grouped prefill, pass the factors tensor after the four original weight tensors. X takes a separate row-major BF16 input with the same padded [rows,2304] shape as the high input. With either low term enabled, use 16-token groups and exact accumulation. At 2048 rows, XA allocates 1240 KiB of CBs per worker. Reading the expert inputs from DRAM frees the L1 needed for the second FP32 accumulator.

Averaged over all 48 short goldens, repeating the 579 positions when necessary, 16-token groups produce 15.77, 40.04 and 135.38 waves for 128, 512 and 2048 tokens. The XA DRAM floors, including repeated router matrices, gate/up and down blocks, repeated high and low inputs on nine workers and dense outputs, are 1.16, 3.20 and 11.26 ms. At 2048 tokens the input reads alone take 2.65 ms at 512 GB/s. S retains 32-token groups and a persistent input stripe. Its corresponding floors are 0.81, 1.58 and 4.60 ms.


### Grouped prefill with separate factors

The scaled probe at 52fa920d47e compared grouped prefill with 16-token decoder launches at each of visits 0, 5, 18, 23 and 47. For each of S, X and XA, all four rank outputs, selected IDs and FP32 route weights matched bitwise at lengths 17, 128, 512, 579 and 2048. The last length repeats the 579-token corpus. This initial test used four repeats with a timing helper that executes groups of eight, so its reported latencies are invalid. The warmup produced the numerical comparison. cf298274388 changed the timed run to eight repeats.

| Mode | Changed ID sets vs FP32 over 2895 positions | Relative error on matching ID sets | Worst error including all sets |
|---|---:|---:|---:|
| S | 14 | 0.001756–0.002341 | 0.024393 |
| X | 3 | 0.001467–0.001725 | 0.015253 |
| XA | 3 | 0.000757–0.000917 | 0.015193 |

The first 2048 distinct positions in the long teacher-forced corpus yielded 579 S assignment blocks and 1086 XA assignment blocks on average at visits 0 and 5. Counting one weight load for contiguous runs of one expert within an eight-slot wave gives 181.5 loads for S and 241 for XA. The traffic floor for S falls from 4.67 to 1.54 ms and for XA from 8.94 to 2.35 ms assuming the inputs are shared within each row for XA. At 128 tokens the same comparison gives 0.97 to 0.91 ms for S and 1.12 to 0.95 ms for XA. Separating the two DRAM readers and parallelizing the top-eight selection aim to shorten the 128-token case.
