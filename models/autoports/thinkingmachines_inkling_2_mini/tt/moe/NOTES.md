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
| 17:27 | Share high and low inputs | 0.20 | 0.55 | c505c273449 broadcasts each expert input to all nine workers in its row. |
| 17:30 | Long corpus and timing | 0.25 | 0.24 | cf298274388 generates 2048 normal prompt rows using reference layers 0–5 on the CPU. Visit 0 and 5 goldens include FP32 MoE inputs and outputs and the eight selected IDs. |
| 17:31 | Reuse repeated weights | 0.25 | 0.33 | fde0a1e9238 shares gate/up along runs of adjacent rows with the same expert and retains down weights across the same run. |
| 17:34 | Profile and separate readers | 0.25 | 0.34 | f60579606c5 adds stage timing. 2d4e1e59680 separates gate/up and down onto opposite NoCs. |
| 17:39 | Distribute router selection | 0.18 | 0.26 | 9e3f2af4917 shares projected scores across 64 workers for short prompts. |
| 17:50 | Correct gate/up multicast address | 0.20 | 0.17 | f60579606c5 and 9e3f2af4917 failed on the 86 tokens in noninitial expert blocks. ffe2cf50acc uses the newly reserved producer address and passed all 16 test cases. |
| 17:51 | Short reads and column relays | 0.20 | 0.16 | e96d974349d passed eight comparisons. Column relays reduce activation gathering from 35–42 to 9 µs per wave. |
| 17:55 | Parallel assignment table | 0.18 | 0.16 | a4c0e5bba30 passed six tests. Prefix counts and independent worker writes reduce 2048-token dispatch setup from 1.08 to 0.51 ms. |
| 18:01 | Direct fast launcher | 0.18 | 0.10 | 93034de1063 passed all 42 comparisons against narrow decode. S uses dual reads, distributed top-eight, weight reuse and column relays. X and XA share input and reuse weights. |
| 18:03 | Share single-term input stripes | 0.12 | 0.16 | c72e0815158 trades persistent X stripes for more gate/up staging. Also measure XA and X with column relays. |
| 18:06 | Overlap next-wave broadcasts | 0.15 | 0.13 | 58a807007ef gives even and odd waves different semaphore pairs. Passed all eight cases but regressed 128-token S to 1.32–1.44 ms. |
| 18:09 | Two 32-token groups | 0.20 | 0.14 | 9e1cfefca6b halved repeated gate/up loads but blocked on the second input tile. Exact in all cases, slower at 2048 with 6.48–6.59 ms. |
| 18:12 | Second direct launcher | 0.15 | 0.14 | f101f252744 passed all 42 cases. The original fast=True choice remains available. |
| 18:14 | Dual streams with low input | 0.16 | 0.19 | 68397bf4ca6 overlaps down weights with gate and up loads and distributes router choices for groups of 16 tokens. |
| 18:17 | Full high and low tiles | 0.18 | 0.14 | 18bf2a02791 computes 32 input rows at a time, merging and splitting residuals in adjacent destination tiles. |
| 18:19 | Stage low terms concurrently | 0.18 | 0.12 | e5b796d5f44 reclaims schedule storage on prompts up to 1024 tokens for an independent second input buffer. |
| 18:26 | Third direct launcher | 0.14 | 0.10 | 6eb81381f06 selects dual reads and distributed routing on X and XA through 1024 rows and retains the second setting on larger X and XA prompts. |
| 18:28 | Remove unsuccessful experiments | 0.06 | 0.03 | Preserved the active preprocessed C++ across 60 file and macro combinations. Compared all 200 launcher descriptor configurations on the CPU and retained all accuracy assertions. |
| 18:35 | Overlap individual activation sends with late workers | 0.18 | 0.13 | e316d0c9203 matched the original scaled XA variant in all 40 cases, including routes and live output bits. The direct multicast variant was much slower. Removed it after recording the timings below. |
| 18:43 | Publish a prefix of ordered activations | 0.22 | 0.12 | 1c405430679 supports prefixes of five, six and five plus one. 96 host transfer simulations passed. See device results below. |
| 18:53 | Precise SiTU softcap | 0.25 | 0.14 | Native compile, CPU attribution and device results below. |
| 19:02 | Resident W13 and W2 across token blocks | 0.45 | 0.19 | Offline compilation for all five processors and schedule tests passed. See device results below. |
| 19:15 | Full denominator in route weights | 0.10 | 0.06 | Host comparison and native BRISC compilation passed. See device results below. |
| 19:30 | Correct alternating columns on B1 | 0.08 | 0.02 | 88fd6d97c1 matched base and ROUTE at B1 on visit 0. SINGLE failed the first check at 0.932 relative error and 0.498 gain. Process both even and odd columns. |
| 19:34 | B1 overlap and corrected SiTU | 0.08 | 0.03 | 4becb24b9b passed 60 cases at B1 and B16. See timing below. |
| 19:38 | Both column sets on B1 | 0.08 | 0.02 | 64a9d833f3 passed 70 cases at B1 and B16. See timing below. |
| 19:39 | Larger gate/up and down transfers | 0.12 | 0.08 | Native compilation and 3872 simulated worker schedules passed. Awaiting device validation. |
| 19:42 | Resident weights on hardware | 0.08 | 0.01 | 701bd7cad4 passed all ten comparisons across visits 0 and 5. See timing below. |
| 19:44 | Diagnostic integration | 0.06 | 0.02 | 5a0856a8481 preserved mode 3 through 1024 and on non-XA. Mode 4 uses resident kernels on larger XA. |
| 19:46 | Packed routing and projection overlap | 0.40 | 0.12 | Native compilation and CPU checks passed, including prefetch safety on 216 schedules. Device results below. |
| 19:54 | Assign expert projections across 108 workers | 0.70 | 0.12 | Native compilation for both unicast and multicast control and 224 host schedules passed. Device results below. |
| 20:01 | Contiguous partitions and shared W2 | 0.25 | 0.06 | Compiled all five RISCs offline and checked 448 partition schedules. Device results below. |
| 20:12 | Measure 72-worker overlap | 0.08 | 0.02 | 865325bf31 passed 36 cases. |
| 20:19 | Measure 108-worker overlap | 0.08 | 0.01 | 8a98e57bd1 passed 50 cases. |
| 20:24 | Measure contiguous partitions and W2 sharing | 0.08 | 0.01 | d2d89cb323 passed 24 cases. |
| 20:35 | Select opt-in schedule at five widths | 0.12 | 0.08 | d2d89cb323 passed 70 cases. Host tests compared 660 launch calls including all older modes. |
| 20:38 | Two-stage B16 activation exchange | 0.16 | 0.05 | Six native builds and 3243 simulated waves passed. |
| 20:41 | Overlap short prefill and parallelize router columns | 0.22 | 0.11 | 712 schedule cases, 792 launch descriptor checks, five native builds at both one and eight planes. |
| 21:36 | Balance resident prefill and measure PACK | 0.32 | 0.14 | Three native flag combinations, 548 Python schedules and 16384 native host cases passed. |
| 21:44 | Offload one W2 copy using local NoC | 0.25 | 0.10 | Compiled J and K for all five processors. Simulated 266240 row copies and 16380 batch sequences. |
| 21:50 | Share one router stream over paired inputs | 0.17 | 0.07 | Native builds with and without input scattering, all 2048 cache ownership checks and the old instruction streams passed. |
| 21:57 | Start down projection before the last nine activation stripes | 0.11 | 0.04 | Five native builds passed, with unchanged default instructions. Host simulation checked 124416 face transfers. |
| 22:00 | Split gate and up reads between networks | 0.16 | 0.04 | Native builds passed for one and two rows. Simulated 1452 FIFO interleavings. |
| 22:05 | Parallel top-eight for paired prefill | 0.13 | 0.04 | Compiled N and EHNY and verified unchanged TMXACD native instructions. Host check compared 8192 buffers to the original selection. |
| 22:07 | Interleaved gate and up columns | 0.1 | 0.04 | Both O and OW native builds passed. Verified 54288 gate/up sequences and unchanged TMXACD instructions. |
| 22:09 | Forward complete activation rows directly into CB47 | 0.14 | 0.04 | Native multicast and unicast builds passed. Simulated 1337 waves at 1–32 active positions. |
| 22:12 | Batch disjoint W2 projections across expert boundaries | 0.11 | 0.04 | Native compilation and unchanged TMXACD verified. The host schedule test covered 1304 cases and 2248736 token assignments. |
| 22:15 | B16 activation exchange hardware comparison | 0.08 | 0.016 | 2178331683 passed all 50 comparisons across four ranks at B1 and B16. |
| 22:20 | Screen BFP8_B coefficient error | 0.04 | 0.02 | Neither orientation was lossless on expert 0 of any checkpoint layer. |
| 22:21 | Eight masked high terms and one low term for W13 and W2 | 0.3 | 0.07 | Native builds passed at one and eight router planes. Host emulation verified 4096 input tiles. |
| 22:25 | Extend eight product classes to resident prefill | 0.12 | 0.03 | Native builds passed with one and eight router planes. TMXACD instructions unchanged with the option off. |
| 22:28 | Representation floor with fixed IDs | 0.14 | 0.07 | Ten CPU cases passed across five visits with two and three BF16 terms. |
| 22:31 | Short schedule hardware comparison | 0.07 | 0.016 | 0e9229e39b passed all 36 bitwise comparisons. |
| 22:34 | Preserve 15 additional activation bits in W2 | 0.2 | 0.07 | Both native programs compiled. Verified 23068672 synthetic values, 3538944 weighted activation values and 4194304 lanes through the compiled host decoder. |
| 22:39 | Reuse cleared masks between projections | 0.10 | 0.07 | Five native decoder instruction streams unchanged with the option off. Verified 5000 ring slots on the host with FINE_A. |
| 22:44 | Reuse masks for both W13 projections in the team | 0.1 | 0.03 | Compiled paired FINE_A and unpaired two-term variants. The five native streams for the original TMXACD match. |
| 22:46 | Overlap input masking and consumption | 0.10 | 0.05 | AHEAD compiles for both programs with FINE_A. Masked narrow instructions unchanged with the option off. |
| 22:48 | First joint masked projections | 0.05 | 0.006 | a92f48f87c failed during JIT. Enabled TRISC2 RVV in the isolated decoder descriptor. |
| 22:51 | Bound FP32 accumulation order on CPU | 0.08 | 0.02 | Sequential tile-order cumsum raised relative W13 error from 1.95–2.14 to 1.95–2.15 ppm, excluding TT rounding. |
| 22:52 | Isolate projection gain and orthogonal error | 0.12 | 0.04 | Native DM and three TRISC builds passed. FP64 row-zero reconstruction within 0.37 ppm of W13 after fitting the outer factor and 0.29 ppm of the saved MoE after TP. |
| 22:55 | Merge short expert sums in SFPU | 0.16 | 0.07 | All three modes compiled for both programs, including a joint build with router sums and FINE_A. |
| 23:00 | Reuse uploaded weights across the precision sweep | 0.05 | 0.01 | Python compile passed. Added per-visit signed gain and orthogonal residual measurements. |
| 23:01 | Joint eight-plane decoder and team prefill | 0.04 | 0.019 | f7b2cd6828 passed 60 bitwise comparisons. 2048 tokens fell from 56.47 to 25.54 ms on average. |
| 23:03 | Screen wider RVV masks offline | 0.06 | 0.04 | e32m4 spilled a live vector. e16m4 in two groups of four avoided spills, but required a second pass over the input. No device or source changes. |
| 23:07 | First dot measurement | 0.02 | 0.002 | b7f509c53d stopped before launch. Switched the probe to the required eight replays per trace. |
| 23:14 | Narrow short sums with corrected router | 0.05 | 0.006 | 55e2fca951 matched both ungrouped variants. The first short-sum result failed the accuracy assertion. |
| 23:15 | Separate the lifetime of partial dots from the sums | 0.14 | 0.05 | Native builds with temporary CB4 and ordered W2 retention passed. Awaiting board confirmation. |
| 23:25 | FP64 dot comparison | 0.025 | 0.004 | 546afce891 passed 80 cases. W2 by expert reduced mean arithmetic error from 2.82 to 0.61 ppm. |
| 23:27 | Mask the BF16 residual term | 0.10 | 0.045 | Narrow and team builds compiled without vector spills. Host checked 5000 ring slots including packed W2 tails. |
| 23:38 | Reworked partial sum comparison | 0.05 | 0.008 | ef449ab750 matched the full baseline and failed mode 1 at 59.95 gain. |
| 23:39 | B1 projection snapshots | 0.12 | 0.045 | Offline build succeeded. Added diagnostics to capture post-gate state and each transition of the down sum. |
| 23:42 | Sparse row writes on masked expert weights | 0.2 | 0.08 | Native narrow and team builds passed without vector spills. Host checked 9000 single-column and paired ring slots. |
| 23:46 | HiFi2 with left inner weights on isolated dots | 0.09 | 0.04 | Native orientation build and 24×2 checkpoint samples passed. |
| 23:50 | 14684e690e, W13 quarters with ordinary and FINE_A tails | 0.04 | 0.031 | 40 exact B1/B16 schedule comparisons passed, W2 grouped accumulation remains unverified. |
| 23:54 | Batch eight RHS masks, subtract signed W13 quarters | 0.11 | 0.044 | Five-controller native builds passed narrow and wide. FP64 signed controls at 1/8/72 tiles recovered the original outputs exactly. |
| 23:58 | Isolate left-oriented sparse products and strided activation transpose | 0.10 | 0.041 | 100 host tile permutations and native builds passed. |

## Attempts on 19 December 2026

| Start UTC | Work | Estimate h | Actual h | Outcome |
|---|---|---:|---:|---|
| 00:07 | b5f804934f sparse RHS narrow timings | 0.04 | 0.018 | All 20 schedule comparisons passed on five visits. B16 median fell from 4573 to 1435 µs, B1 rose from 140 to 243 µs. |
| 00:08 | Folded lanes for narrow W13 and W2 | 0.23 | 0.084 | 724 schedule tables and 192 exact sparse host contractions passed. Five RISC builds passed and all five instruction streams match when disabled. |
| 00:13 | Same folded reduction in grouped prefill | 0.14 | 0.063 | First native build exposed a narrow-only helper under a shared include. Corrected the guard. Five RISC builds pass. |
| 00:17 | Share folded inputs between W13 and W2 consumers | 0.08 | 0.042 | Five native builds passed. Disabled instructions matched all five folded baselines. |
| 00:20 | 1dbd81003b, capture projection states | 0.02 | 0.0063 | Stopped on the original raw router order check. Reference stores the unsorted top eight. |
| 00:21 | Verify raw router order and align captured states with saved expert order | 0.025 | 0.012 | All micro-reference IDs and scales recovered exactly after synthetic cyclic permutations. |
| 00:34 | 651a644499, issue all eight sparse products as one MATH group in prefill | 0.03 | 0.0093 | 24 bit-exact runs at visits 0 and 5. No changes to routing. |
| 00:35 | Load four adjacent rows together in each PACK load | 0.07 | 0.037 | 9,000 emulated ring slots passed. Native compiler required constant group extraction indices. Disabled instructions match all ten baselines. |
| 00:48 | d3f0c39c41 W2 snapshots | 0.02 | 0.0064 | SUM=1,2 failed in the first running sum. Direct per-expert dots 0.47–1.36 ppm. SUM=0,3 controls passed. |
| 00:49 | Explicit initial down accumulator | 0.07 | 0.043 | Five native builds pass and disabled instructions match. Check all snapshots, including each expert and intermediate sum. |
| 00:52 | Preserve unmasked low products with sparse RHS | 0.12 | 0.034 | Verified 6,000 ring slots and each high and low product on host. Five RISC builds passed narrow and wide and ten disabled streams matched. |
| 01:04 | c08572b850, B1 and B16 sparse RHS batching and loads | 0.025 | 0.0183 | 100 schedule comparisons passed at five visits with direct and quartered W13. |
| 01:06 | Validate narrow buckets against the same 2048-token prefill reference | 0.05 | 0.022 | Argument binding and Python compilation passed. |
| 01:15 | Carry the first high lane in the low product | 0.07 | 0.037 | 6,000 ring slots and 1,024 integer partial sums passed. Narrow and paired prefill build with either dispatch. Disabled builds match ten native instruction streams. |
| 01:26 | Include lane-zero prefill and decode comparisons in the same test | 0.01 | 0.006 | Validated argument binding and two- and three-schedule dispatch. |
| 01:26 | c97e3aa884 folded decode and paired transfers | 0.025 | 0.0150 | All 100 executions passed. The best B1/B16 medians were 120.75/872.65 µs per visit. |
| 01:29 | Preserve local WO and test folded projections with signed TP | 0.055 | 0.022 | Five native RISC builds passed in each shape, including a grouped narrow router. |
| 01:36 | Expose FIRST_LOW for tight full-graph L1 | 0.025 | 0.010 | Parent reported insufficient L1 for 40-page prefill at 1328 KiB. 768 checks on host dispatch and visit 24 transition passed with 32 pages. |
| 01:30 | Integrated folded decoder native replay | 0.075 | 0.049 | After fixing missing dual-read and precise-attention definitions in the replay, all five RISCs compiled at B1 and B16. The trial uses 132.6/132.1 kB of relocatable text vs 133.2 kB on separate low products. |
| 01:34 | Four high rows per pass for 16-token tiles, optional sparse stores | 0.14 | 0.106 | 18,326 mixed row products matched the integer host reference. The first host check used an incorrect inverse tile permutation. All three new variants built offline, and all ten disabled instruction streams matched. |
| 01:42 | Folded decode transfer diagnostics | 0.05 | 0.025 | Seven argument checks passed on CPU. Both early B1 and full-row B16 built for all five RISCs. |
| 01:46 | Expose folded expert groups on the diagnostic graph | 0.065 | 0.043 | 32 CB layouts and 480 visit schedules passed. The flag retains the two-term XA inputs, the signed TP choice and packed prompts. |
| 01:49 | 549454afd5, all low schedules on 2048-token prefixes | 0.09 | 0.0687 | 288 prefill traces and 3,168 optimized narrow calls passed. Both high-only schedules agreed exactly with input masks. |
| 02:08 | 38e2df9c00, grouped decoder vs folded prefill at 1328 KiB | 0.035 | 0.0172 | 528 optimized decoder calls and 48 prefill traces matched all raw rank-local output bits. No route changes on the two 2048-token prefixes. |
| 02:11 | Share W13 folded triples, expand W2 during input transfer | 0.175 | 0.097 | 6,086 host triples and 64,800 randomly reordered barrier arrivals passed. Built with router copies or short-column routing. Disabled native instructions match on all five RISCs. |
| 01:59 | Double the paired gate and up weight burst | 0.07 | 0.042 | 27,648 ring checks passed for ordinary and rotated reads. Five native builds passed on each of three variants. All five disabled instruction streams matched. |
| 01:51 | Direct low products in spare matrix destinations | 0.105 | 0.077 | 56 random seeded partial sums verified. All five RISCs built for ordinary and batched masks in narrow and grouped schedules. All ten masked-only instruction streams matched. |
| 02:19 | Overlap scalar input reads and share folded W2 expansions | 0.105 | 0.067 | 972 peer checks, 41,176,512 host coefficient checks and three sets of native builds passed. All five disabled instruction streams match. |
| 02:32 | a20171660a, compare four grouped multirow transfers | 0.03 | 0.0143 | All 100 executions passed. B16 median dropped from 855.55 to 648.27 µs. |
| 02:33 | Reuse retired attention tiles in the optional folded ROWSEND schedule | 0.04 | 0.024 | 96 buffer layouts and 3,360 visits checked on host including compact KV and both expert precisions. |
| 02:36 | Acknowledge two-tile captures without sending their address through MATH | 0.060 | 0.046 | Checked 121,064 ring rotations including 16-bit counter rollover. Native triple and shared input builds passed. Disabled instructions match across all five RISCs. |
| 02:53 | 72e789bd45, six approaches to sharing folded inputs | 0.05 | 0.0304 | All 144 wide comparisons and 264 grouped decoder calls passed. Shared W2 at 2048 rows took 5.02 ms against 11.48 ms with private inputs. |
| 02:55 | Broadcast expanded W13 stripes over worker-only rectangles | 0.12 | 0.119 | Host emulation passed 432,432 mappings across two NoCs and two transfer modes. Four alias layouts and native builds passed. All five disabled instruction streams matched. |
| 03:01 | Split private W13 row expansion among PACK and both data movers | 0.10 | 0.073 | Four CB layouts passed. Host emulation checked 20,307,456 coefficient pairs, 1–3 producer builds passed and the control matched all five native instruction streams. |
| 03:06 | Adjacent W2 partials and two triples per activation read | 0.085 | 0.060 | Host emulation verified 1,114,112 coefficient pairs and balanced FP32 reductions in 7,680 slots. Native builds passed with both modes and the control matched all five instruction streams. |
| 03:07 | 2c22ddcfa7, full folded prefill schedule sweep with signed TP | 0.065 | 0.0524 | All 320 prefill comparisons and 528 grouped decoder calls passed. Sharing W2 reduced median 2048-row time to 21.608 ms from 27.959 ms with private pipelined operands. |
| 03:10 | Integrate optional INK_WIDE_FOLD_DOWN | 0.035 | 0.019 | Graph and launcher signatures passed host validation. All 3,360 visit schedules passed including late and compact expert drops. |
| 03:15 | Compact decoder face reads and four-row folded gate diagnostics | 0.095 | 0.073 | Seven native variants built, all five control instruction streams and 92 common sigmoid and tanh operations matched. Host emulation verified 1,797,120 pairs of 32-bit activation words. |
| 03:21 | Direct compact row publication and contiguous W2 projections | 0.065 | 0.056 | All six native builds passed, five control streams matched. Host checks simulated 3,264 wave handoffs and all trimmed ring rotations. |
| 03:24 | Fetch gate and up weights from both NoCs on each active worker | 0.060 | 0.043 | Five native variants passed. The five disabled streams matched. Simulation exercised 2,304 interleavings across all worker roles, trimmed tails, grouped and individual down reads. |
| 03:27 | Record PACK subtotals in the folded prefill diagnostic | 0.035 | 0.024 | Host timing layout passed at 116 waves. Native builds covered ordinary and paired down stages and all disabled instructions matched. |
| 03:29 | Cooperative W13 device test and opt-in graph | 0.07 | 0.10 | Device 0.054 h. 384 exact comparisons. Two local processors shortened 2048 rows from 21.60 to 18.69 ms. |
| 03:35 | Chunked W13 lead and alternating schedules | 0.06 | 0.04 | Five masks checked over 20,183,040 high and low pairs. Unselected binaries retain all five instruction streams. |
| 03:37 | Repeated W2 reuse and adjacent W13 peer exchange | 0.12 | 0.08 | Probe-only. C++ checked 1,113,214 waves and 7,992,498 slots. All five baseline instruction streams match. |
| 03:42 | Adjacent W13 column pairs with shared folded inputs | 0.14 | 0.11 | Probe-only. Exhaustive ownership check for 2,198,340 columns. All five baseline instruction streams match. |
| 03:51 | Compare ordered products independently of folded controls | 0.035 | 0.025 | Explicit ordered baseline plus CACHE, SEPARATE_LOW and DIRECT_LOW. CLI and call checks passed. |
| 03:49 | Token-balanced spans and ordered prefill controls | 0.08 | 0.08 | 635,280 CPU span checks. All five baseline instruction streams match. |
| 03:53 | W2 lane layout and double capture | 0.07 | 0.054 | 3b11dc806a passed 384 comparisons. Neither W2 option improved overall time. |
| 03:57 | Defer W2 result reduction by one triple | 0.08 | 0.07 | Host emulation verified 3,919,560 ordered scatters and both ring lifetimes. Baseline machine words unchanged. |
| 04:02 | Pair consecutive decoder W2 products | 0.07 | 0.06 | Ordered host checks passed for 1,320,547 additions under both schedules. Ordinary narrow and wide instruction streams unchanged. |
| 04:06 | Add lane-zero control after ordered baselines | 0.03 | 0.02 | All 12 planned prefill cases bound to the expected low modes, plus narrow CLI validity. |
| 04:10 | Exchange only expanded B1 rows | 0.06 | 0.03 | Probe only. The host checked 224M active BF16 lanes and all five processor images remain identical with this option off. |
| 04:13 | Pair ordered decoder gate and up | 0.08 | 0.04 | Probe only. All five processors compiled for first-lane and direct low products. The host checked 87,750 masked tiles and disabled instruction streams. |
| 04:15 | Isolate decoder pair scratch | 0.03 | 0.02 | Kept the 24-page QKV and controller ring unchanged. CB56 masks passed native compilation for first and direct low terms without changing the base instruction streams. |
| 04:18 | Share paired prefill input expansion | 0.10 | 0.06 | Probe only. Both serial and concurrent column schedules compile. The host checked 11,959,488 input pages and unchanged physical layout. |
| 04:20 | Ordered and folded stage probe | 0.07 | 0.04 | bd25aaca5c passed 550 cases. B16 ordered separate 1654→1130 µs direct. Folded 649→605 µs with repeated expert reuse. |
| 04:23 | Signed ordered and folded controls | 0.03 | 0.03 | Added a sign-inverted W2 comparison and paired ordered decoder diagnostics. The signed inverse preserved 147,456 CPU values including signed zeros. |
| 04:25 | Compact B1 ordered cache controls | 0.07 | 0.05 | Checked 5,184 packets, 20,736 face rows, interleaved weight order and native five-processor builds. |
| 04:52 | Enable direct ordered products by explicit flag | 0.06 | 0.03 | INK_ORDERED_DIRECT keeps cached B1 and applies only on ordered, expanded visits. Signed 2048-prefix B16 and micro checks passed. |
| 04:51 | Signed ordered comparison | 0.08 | 0.05 | 67a733cc38 matched decoder outputs, routes and repeated signs across all cases. Direct was fastest at all tested prefill lengths. FIRST_LOW stayed in the probe. |
| 05:13 | Ordered decoder kernel budget | 0.04 | 0.03 | Measured 392 B extra isolated post-LTO text for DIRECT_LOW compared with SEPARATE_LOW. |
| 05:22 | Signed narrow ordered experts | 0.03 | 0.014 | 903cee81fd passed 60 cases at B2/4/8/16, with identical FP32 rank payloads and route records. |
| 05:16 | Wide dispatch and storage checks | 0.12 | 0.10 | Checked the width controls against 13,440 visit schedules and 4,992 full pilot settings. Same 1,296 KiB CB allocation as the cooperative route. |
| 05:55 | Folded prefill timing and accuracy | 0.08 | 0.054 | a7a29ce2fe passed 336 full rank comparisons, with zero route changes. Paired W13 lowered 2048 by 5.43 ms per folded visit. |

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


### Timings on distinct long-prompt positions

The exact baseline cf298274388 and direct launcher 93034de1063 both match every narrow decoder FP32 rank output on the two saved visits. The fast launch comparisons used the public call without debug records, for 32, 64, 128, 256, 512, 1024 and 2048 positions. All these widths fill whole tiles. The earlier 52fa920d47e tests at 17 and 579 positions exercised partially filled tiles and verified zero padding. The following traced durations in milliseconds use the median of the last three synchronized batches of eight launches.

| Rows | S baseline | S fast | X fast | XA baseline | XA fast |
|---:|---:|---:|---:|---:|---:|
| 128 | 2.114–2.241 | 1.185–1.311 | 2.212–2.360 | 2.545–2.690 | 2.226–2.381 |
| 2048 | 10.665–10.673 | 6.707–6.856 | 12.740–12.750 | 20.195–20.402 | 13.506–13.629 |

At 128 rows, the FP32 reference selected 110 and 121 distinct experts, implying a useful floor of 856.5 and 942.0 µs including one router matrix at 512 GB/s. The S fast times reach 72.3% and 71.9% on that basis. At 2048 rows, 119 and 126 distinct experts give 926.5 and 980.9 µs, for 13.5% and 14.6%. This measure excludes repeated reads of any expert. At 2048 rows S differed in selected sets from the CPU reference on 7 and 11 rows. XA differed on 1 and 3.

On visit 0 at 128 rows, routing was 204 µs until 9e3f2af4917 distributed the top-eight search over 64 writers. That reduced routing to 50 µs. The run shared by S and XA at ffe2cf50acc verified the corrected repeated-expert multicast address. At 2048 tokens sharing only the XA inputs reduced trace time from 20.28 to 18.29 ms. Sharing the expert weights too reduced it to 13.62 ms. For S, multicasting each activation down its worker column into retired router storage then reading nine contiguous columns reduced the trace time from 8.83 to 6.87 ms. Prefix counts at a4c0e5bba30 reduced it further to 6.24 ms.


The second setting fast=2 uses shared input and parallel assignment writes on longer S prompts. X and XA also use column relays and parallel assignment writes. In f101f252744, direct timings in milliseconds were as follows. All 42 comparisons at the same seven widths again preserved all live FP32 elements on all four ranks.

| Rows | S fast=2 | X fast=2 | XA fast=2 |
|---:|---:|---:|---:|
| 128 | 1.197–1.283 | 1.671–1.805 | 1.703–1.818 |
| 2048 | 4.961–4.990 | 8.756–8.816 | 9.631–9.698 |

The 2048-row S time at visit 0 dropped from 6.86 to 4.99 ms. Using the same CPU selected-set denominator as above, this is 18.6% of peak useful DRAM throughput. Visit 5 reaches 19.8%. The remaining gap includes repeating blocks for busy experts, row-local input broadcasts, activation exchanges and ordered FP32 accumulator gathering.


### Two-term experiments

On 68397bf4ca6 distributing top-eight selection and issuing down weights on the writer passed all 24 comparisons at 32, 64, 128, 256, 512 and 1024 rows. XA at 128 rows ran in 1.283 and 1.360 ms on visits 0 and 5. The router completed in 55 µs on visit 0, versus 245 µs with serial selection on each 32-row stripe.

The paired full-tile attempts 18bf2a02791 and e5b796d5f44 both failed numerical comparison on all elements at 128 rows on visit 0. The former took 2.11 ms and the latter 1.92 ms, both slower than the passing two-term path. The second buffer reduced input wait from 43 to 20 µs per wave but did not restore accuracy. These experiments, the slower S variant on two tiles and the alternate semaphore pipeline were removed from the current code. The commit IDs above retain the investigation and its original assertions.


### Third launcher comparison

6eb81381f06 passed all 42 direct-launch checks at visits 0 and 5 on the long prompt. All four TP ranks were identical to narrow decode on live rows. These direct checks used the same seven aligned widths. The third mode applies distributed routing and dual weight reads when the low input is present and the prompt has at most 1024 rows. Longer prompts and all S calls take the same path as fast=2. Timings are milliseconds.

| Rows | X fast=3 | XA fast=3 |
|---:|---:|---:|
| 128 | 1.287–1.357 | 1.295–1.361 |
| 512 | 2.560–2.624 | 2.594–2.679 |
| 1024 | 4.401–4.497 | 4.701–4.768 |
| 2048 | 8.825–8.913 | 9.596–9.747 |

The same compiled settings can exhibit timing variation. For example, at 128 positions on visit 0, S was 1.197 ms in the second test and 1.458 ms in the third despite selecting the same options. The 75% useful weight bandwidth goal is still unmet. The largest remaining performance gap is the long prompt. On the 2048-token XA input at visit 0, 136 waves each needed about 15 µs gathering inputs, 33 µs to finish SiTU after inputs, 6 µs at the activation barrier and 9 µs gathering activations. These are overlapping measurements on individual cores, so the component medians do not sum to the overall timing.

CPU comparison after f02c09b384d also matched the post-format files against 6eb81381f06. It compared four kernel files across five precision settings and three flag combinations with C preprocessing and checked 200 launcher configurations through inert Python descriptor records. This is separate from the direct-launch device checks on 6eb81381f06.


### Overlapping B1 expert activations

On b808f17174, at B1 with context 32768 and both low terms, the final worker entered each stage at the times below. Times are means over 48 visits in µs from the last worker entering MoE. The full stage costs 4.39 ms against a useful 3.04 ms bandwidth floor. Saving 0.4 ms needs at least 8.34 µs per visit.

| Router schedule | Gate and up reads | SiTU | Down reads | Gathered activations | Rank result |
|---:|---:|---:|---:|---:|---:|
| 14.56 | 75.12 | 79.01 | 81.51 | 87.53 | 91.41 |

In the e316d0c9203 isolated probe, unicast gathering after all rows completed produced rank results in 87.18–89.44 µs. Multicasting each 32-byte face row directly to both worker rectangles regressed to approximately 500 µs. The routed expert schedule with INK_MOE_ROUTE took 11.26–11.80 µs on those tests, compared with 12.58–13.07 µs on the baseline. The INK_MOE_BLOCK variant also changed the router projection from 8-tile blocks to 24-tile blocks, using CB48 before the down projection. Both options preserve operation order. CPU comparison of the original and unrolled selection loops across 100,000 random and tied-score inputs matched exactly.

The B1 INK_MOE_PUSH option with INK_MOE_EARLY permutes the physical assignment of the workers that produce activations. The down projection retains its ascending expert order. Physical rows 0–2 and 6–7 finish around 55–63 µs and send each active face row to the corresponding tile on all consumers. INK_MOE_SIX also includes row 5, which takes around 70 µs. Each worker can start projecting the prefix once these sends have retired. The rest of the activation arrives by direct reads when the remaining workers finish. There are no new CBs. Pushes into CB47 sum to its capacity of 72 pages. The alternative INK_MOE_SPLIT signal includes row 5 with the prefix but pulls its nine stripes separately while processing the first 45. Batch sizes above one use the original exchange.


A timing model for b808f17174 assumes a 1.25 µs schedule improvement, 1.1 µs for each barrier and a 7.2 µs cost to send or receive all 72 active stripes. It scales receive time by the number of stripes and estimates the arrival of each of eight groups of down weights by uniform interpolation between the first request and final delivery. The estimated per-token savings are 0.38 ms with five early experts and 0.44 ms with six. Raising the send cost to 9 µs reduces the latter to 0.38 ms. These are predictions before device testing.


### Precise SiTU softcap

Enable INK_MOE_SITU in decode and pass precise_situ=True to prefill program or launch. Both default to the existing activation. A second decode-only option INK_MOE_SINGLE visits only the first four rows on B1. The sigmoid already uses the FP32 exponential and two reciprocal corrections. Replace the two stock Sollya softcaps with the controller's rational approximation to tanh. The positive denominator allows the native SFPU reciprocal estimate and two Newton corrections. Sign clearing after each product preserves the rounding point. With a low input or activation term only the top two faces carry live rows.

The CPU probe tt.moe.situ compares tanh on a signed logarithmic sweep from 1e-20 to 0.1, a dense sweep from −40 to 40 and the eight saved positions in each of five visits. It holds the gate, up and route values at their saved FP32 values. It uses the actual W2 weights with two BF16 terms for the routed activation. The reciprocal seed is a BF16-rounded reciprocal, so these CPU values are estimates of the approximation error. Maximum relative error on the sweeps was 2.96e-7 and 3.59e-7. A separate CPU check of the stored W13 values at all 48 visits gave median activation relative error 1.71e-7 with the rational approximation and 7.97e-4 with the stock polynomial.

| Visit | Stock activation rel | Precision activation rel | Stock output rel | Precision output rel |
|---:|---:|---:|---:|---:|
| 0 | 0.0006145 | 1.76e-7 | 0.0004528 | 1.75e-6 |
| 5 | 0.0010024 | 1.54e-7 | 0.0008483 | 1.91e-6 |
| 18 | 0.0007479 | 1.81e-7 | 0.0006786 | 1.94e-6 |
| 23 | 0.0009052 | 1.81e-7 | 0.0008561 | 2.03e-6 |
| 47 | 0.0008038 | 1.83e-7 | 0.0006409 | 1.84e-6 |

Offline TRISC1 compilation of the XA decoder, XA grouped prefill and S grouped prefill emitted identical inner function bytes. Each vector iteration uses two SFPU destination loads and one store, with no spills. After expanding the replayed instructions, the loop executes roughly 144 instructions per 32 lanes, versus 97 in stock SiTU. XA needs 16 iterations versus 32 in the original, approximately 2304 versus 3104 instructions excluding setup. The initial one-vector version took about 310 instructions across both live faces. Each vector handles four rows and half the columns, so the corrected implementation needs two vectors per face. These counts are static estimates, not cycle measurements. Descriptor comparisons on the CPU checked 200 default cases and 200 enabled cases, with the SiTU flag the sole difference.


### Resident weights for long prefill

The opt-in program option resident=True is for exact XA. It reuses the router and parallel dispatch from grouped prefill. The diagnostic is tt.moe.prefill.scaled_probe --resident --precise-situ --long --modes XA --visits 0 5 --rows 128 2048. Existing launch modes do not enable it.

1. Cache high and low inputs striped over 72 workers, with at most 29 full rows per worker. Run the existing high and low router, keep FP32 bias and scores, and build the sorted assignment table. Copy token IDs to a compact 48 KiB schedule on every core. Keep each 9-worker row's route weights only for its own contiguous eighth of the schedule.
2. After all copies are complete, each of the eight worker rows independently projects its token blocks. Its nine columns each hold both 72-tile matrices for one W13 stripe until the last local use. Even when one expert dominates the prompt, equal-length spans limit the total extra W13 reads to seven whole experts. Each activation goes to the column that produced it and the worker row given by the block number modulo eight. Padding blocks reuse the last expert.
3. At the global completion barrier, W13 and all remote input reads have retired. Clear both 32-channel output accumulators, including padded token positions. The first activation push orders the first read of those accumulators. Gather 36 activation tiles at a time. Each of the 72 workers retains its nine W2 tiles until the expert changes. At most four 16-token blocks for one expert share a matmul stage. Within one expert each token appears at most once. Load the current high and low FP32 partials before processing these blocks, scatter each result and then continue in ascending expert order. Add the low term once after the last expert.

The four releases count 72, 144, 216 and 288 arrivals. Every program starts both synchronization words at zero. There is no per-wave global barrier. CB1 shares its 288 KiB with the dispatch plan and the low FP32 accumulator. The cached high and low inputs share 264 KiB with the high accumulator. CB0 shares 144 KiB with the final activation gather. CB7 shares another 144 KiB with W2. The distributed activation store uses 288 KiB, shared with router dispatch scratch. All other CBs total 104 KiB plus 4 KiB for optional timing. The descriptor has 1232 KiB per worker without timers and 1236 KiB with them.

The following estimates use the first 2048 distinct long-prompt IDs in tt.moe.prefill.resident_check --long. Byte counts are per chip. The older path includes a repeated expert 0 for the last four empty assignment slots on visit 0. This adds one expert read to the earlier estimate that counted only live blocks.

| Visit | Unique experts | Prior W13 and W2 reads | Resident W13 reads | Resident W2 reads | W2 sub-batches | Prior weight MB | Resident weight MB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 119 | 239 | 126 | 119 | 361 | 951.53 | 492.36 |
| 5 | 126 | 244 | 133 | 126 | 368 | 971.44 | 520.22 |

With 128 router projections, repeated bias tiles, factors, one cached input, one router input and one output, the resident DRAM traffic is 626.65 and 654.52 MB. The resulting 512 GB/s floors are 1.224 and 1.278 ms. The compute floor is 1.420 ms at 1350 MHz, from 576 router tiles, 136 × 144 gate/up tiles and 136 × 8 × 9 down tiles on the busiest worker at 64 cycles per matmul. Each chip additionally moves about 1.36 GB of expert input and 1.44 GB of activation data from L1 over the two compute phases. The initial estimate of 5–7 ms per visit includes exposed tilizing, local gathers, rank accumulation and expert changes. This is a target, not a measurement. The previous 2048-row XA path took 9.60–9.75 ms per visit.

CPU checks covered 192 shapes from the repeated 48 micro visits, eight real long-prompt prefixes and 16 synthetic cases with either all tokens going to eight experts or even distribution over 128. Token IDs were distinct within each sub-batch, the sequence for each token matched its sorted top eight exactly and W2 read counts matched the distinct experts. The launch checks cover 200 unchanged defaults and 20 resident descriptors. All five processors compiled offline, and the corrected SiTU inner body matched the XA decoder byte for byte.

### Route weight normalization

With INK_MOE_NORM in decode or precise_norm=True in grouped prefill, share a single integer reciprocal across all eight selected experts. The top eight choices and sum order are unchanged. The previous calculation rounded the denominator to about 15 bits of precision and truncated each quotient. The new one shifts the full sum until its highest bit reaches bit 31, estimates a reciprocal from the top 16 bits, takes one Newton step and multiplies each numerator by that reciprocal. Native BRISC disassembly of the decoder probe and long prefill writer shows one DIVU, two MULHU for the correction and one MULHU per quotient.

The host test compiled the route function in writer.hpp twice and fed the same selected scores to both versions. At all 27,792 token positions in the 48 short goldens, relative L2 error in the route weights fell from 1.402e-5 to 6.220e-8. The largest absolute difference fell from 0.000501 to 9.54e-7. Holding the 384 stored W2 samples fixed and changing only this normalization, relative output error fell from 2.448e-5 to 6.689e-8. A separate 600,018-row check against FP64 division included uniforms, log uniforms, scores smaller than the routing epsilon, zero, one, and one-hot scores. Maximum relative error was 1.20e-7. Both device probes accept --precise-norm.

### Device results for corrected SiTU and route normalization

Both 4becb24b9b and 64a9d833f3 enabled SITU and NORM on top of XA, with TRIM, EARLY and three worker rows reading gate and up on the writer. Across visits 0, 5, 18, 23 and 47 on micro_fp32 at B1 and B16 every variant agreed with the baseline on all four rank outputs and all route records, including the sign of zero. The first position also agreed across batch sizes. Median TP-sum relative error against FP32 was 0.000333 at B1 and 0.000389 at B16, down from 0.000706 and 0.000848 with the stock activation and integer normalization. Maximum errors were 0.000437 and 0.000443. The largest route weight error was 0.000475 at B16, so changes in scores on the device still matter after improving the normalization.

B1 times in µs below measure the last worker's completion from the last worker entering MoE, with the median over four chips then over five visits. The baseline of the first job took 87.20 µs. Rows starting with SINGLE are from the second job, whose baseline took 87.46 µs. Every non-baseline row uses ROUTE.

| Additional options | Scheduled | SiTU | Last W2 | Activation ready | Result |
|---|---:|---:|---:|---:|---:|
| None | 11.46 | 73.50 | 78.66 | 82.41 | 86.29 |
| BLOCK | 10.96 | 73.37 | 78.27 | 81.71 | 85.60 |
| PUSH | 11.32 | 74.18 | 78.63 | 80.05 | 81.61 |
| PUSH SIX | 11.37 | 73.78 | 78.82 | 81.25 | 82.51 |
| PUSH SPLIT | 11.54 | 74.92 | 79.09 | 80.30 | 81.63 |
| SINGLE | 11.38 | 73.65 | 78.91 | 82.34 | 86.22 |
| SINGLE BLOCK | 10.92 | 71.78 | 78.15 | 80.44 | 84.32 |
| SINGLE PUSH | 11.49 | 72.04 | 78.67 | 77.96 | 79.57 |
| SINGLE BLOCK PUSH | 11.23 | 72.00 | 78.72 | 77.59 | 79.39 |
| SINGLE BLOCK PUSH SIX | 11.26 | 71.75 | 78.14 | 79.15 | 80.44 |
| SINGLE BLOCK PUSH SPLIT | 11.29 | 72.66 | 78.80 | 78.07 | 79.67 |

The best result extrapolates to 3.81 ms per 48 visits and a 0.387 ms saving. The bandwidth floor is 3.04 ms. The median complete diagnostic trace, including a redundant input read and profile writes, took 134.89 versus 141.70 µs. Measure end-to-end throughput separately. At B16 the combined option yielded a median worker time of 611.65 versus 597.63 µs. The B1 overlap and single-token activation path are disabled at B16.

The INK_MOE_W13 and INK_MOE_W2 diagnostics in precision_probe --compare independently target the final weight arrival. The former streams 24 gate/up tiles per read group through CB48 on the workers that use the reader. CB48 holds three groups, compared with two 8-tile groups in CB1. The latter combines two adjacent down weight groups for one barrier, with a 9-tile final transfer on an odd tail. These affect neither arithmetic nor bytes. At the observed 78.72 µs weight arrival, saving 0.3 µs or more on the critical path would meet the 0.4 ms extrapolated target. Native builds for the reader and all three compute RISCs succeeded. Simulated producer/consumer interleavings covered 8–128 selected experts, all eight worker rows and all four combinations, checking for blocked or wrapped transfers.

### Resident weight measurements

The 701bd7cad4 diagnostic used distinct long-prompt prefixes, both precision flags and each of the two saved visits. The resident path and fast=3 each agreed exactly with the B16 decoder's live rank outputs. The resident path also matched all route records and all padding rows were zero. The 2048-token prompts had one and three top-eight set changes against FP32, respectively. On unchanged sets the TP sums had 0.000339 and 0.000317 relative error. The full prompt errors were 0.002875 and 0.003854.

| Rows | Visit 0 fast=3 ms | Visit 0 resident ms | Visit 5 fast=3 ms | Visit 5 resident ms |
|---:|---:|---:|---:|---:|
| 17 | 0.671 | 0.846 | 0.643 | 0.805 |
| 128 | 1.297 | 1.572 | 1.360 | 1.713 |
| 579 | 2.909 | 2.832 | 2.954 | 2.895 |
| 1024 | 4.655 | 4.536 | 4.720 | 4.582 |
| 2048 | 9.526 | 8.634 | 9.626 | 8.544 |

Resident traces include route records and timing writes. At 2048 positions the last worker completed compact dispatch in 0.818–0.822 ms, then gate/up through activation storage in another 3.92–4.12 ms. The down projection and final combination took another 3.51–3.55 ms. This fell short of the 5–7 ms estimate despite the weight savings.

### Profiling the remaining long-prompt cost

The optional prefill.scaled_probe --resident --experiments base P PM PMX PMXA --fast4 --wide-grid --precise-situ --precise-norm --long --modes XA --visits 0 5 --rows 128 1024 2048 compares each stage with the decoder. All resident configurations use 1236 KiB per core including timing. Additional timestamps measure input arrival, activation publishing and W2 gather service. The no-transfer grid probe writes each worker's own coordinates to DRAM before any remote L1 operation. It checks all 108 points against the physical coordinates, on both NoCs and all four ranks, in addition to checking the original 9×8 map.

- P separates the token index from the route weights in the dispatch table. Each route owner writes a 16-bit token and a 32-bit weight to identical offsets on the coordinator. Broadcast only the header and token index to all workers, then read the contiguous local range of weights. The previous full-plan and scalar compaction phases took about 440 µs together. At 2048 rows this reduces the broadcast from about 149 KiB to 36 KiB and replaces the local scalar loop with one DMA copy.
- M runs eight contiguous K steps per gate/up call. It also turns W2 into one 9-step block call for up to four rows of tiles, each using one shared weight stripe. The K order is unchanged.
- X uses both NoCs to retrieve the 144 KiB high and low terms when the expert's gate/up matrix is already resident. The writer reserves each slab, then the reader and writer own disjoint halves. Synchronization words 3 and 4 count prepared and completed slabs. At expert boundaries the reader streams weights instead.
- A begins restoring the next W2 batch while PACK waits for the previous result. This only happens within the same expert. The token sets must be disjoint, which is checked by resident_check.py. Pending batches are consumed before the next gather.

These changes leave the 72-core FPU and DRAM floors unchanged. The budget is 0.1–0.25 ms less dispatch time, 0.5–1 ms less W13 time and 0.35–0.8 ms less W2 time. These are estimates before device validation. All five programs compiled offline with PMXA, and 250 original descriptor configurations matched 5a0856a8481. The 108-worker grid code also passed host checks on three simulated rectangular topologies.

### 108 workers

The T experiment in tt.moe.prefill.scaled_probe uses 12 groups of nine workers for gate and up, then 36 groups of three for the down projection. Each trio owns two adjacent output stripes, and each of its three workers owns every third 32-token output tile. W13 assignments are sorted by expert and then partition. Each worker's local sequence for W2 is a subsequence of that table. The high and low sums for each token and both output stripes remain on one worker in FP32 across all eight experts. When adjacent blocks have the same expert and fit the destination, one operation restores, multiplies and scatters two token blocks by two output columns. This preserves the per-token K order. T uses multicast for schedule distribution and unicast for activations. TU also uses unicast for control. TM, TMX and TMXA enable the projection and transfer diagnostics described above.

The L1 budget stays at 1236 KiB including timestamps. Double buffering two high and low 144 KiB row slabs uses 288 KiB. The input cache shrinks from 29 to 19 rows per worker, and the activation store has 116 pages distributed with a 12-way stripe. A 60 KiB compact plan stores all token IDs and the local weights. CB49 and CB51 use the same eight slots. Their producers advance in lockstep, so PACK can replace the current prior with the current result after its dot products. Only the following disjoint positions may be prefetched.

CPU route schedules in tt.moe.prefill.team_check cover the 48 micro visits at four lengths, two long visits at four lengths and 24 skewed or uniform synthetic cases. They verify unique output ownership, exact per-token expert order, scratch alignment and non-overlapping prefetches. The following floors use distinct long-prompt prefixes. Weight reads include W13 repeated at boundaries and one W2 load per active partition. Inputs, router projections and outputs are also counted. Sharing W2 would lower DRAM traffic, as shown in the last column. Earlier contiguous partition estimates predicted lower traffic than this cyclic implementation.

| Rows | Visit | W13 blocks per worker | Max W2 blocks per worker | Compute ms | DRAM ms | With W2 sharing ms |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0 | 20 | 109 | 0.257 | 1.183 | 0.898 |
| 128 | 5 | 22 | 109 | 0.271 | 1.326 | 0.983 |
| 1024 | 0 | 57 | 236 | 0.618 | 1.637 | 1.101 |
| 1024 | 5 | 59 | 241 | 0.636 | 1.723 | 1.153 |
| 2048 | 0 | 100 | 413 | 1.062 | 1.789 | 1.240 |
| 2048 | 5 | 102 | 419 | 1.081 | 1.872 | 1.299 |

A first-order extrapolation from the measured resident projections at 2048 gives 2.9–3.1 ms for W13 at 100–102 blocks and 2.6–2.7 ms for W2 at 826–838 output tiles. Including setup gives a target near 6.5 ms before the individual micro-optimizations. The short case remains bandwidth bound.

Add C to T to group contiguous token tile rows instead of every third tile row. On the two 2048-token CPU prefixes this gives 97 and 98 W13 blocks per worker and 294 and 307 W2 reads per trio. It lowers the direct DRAM bounds to 1.698 and 1.768 ms and the compute bounds to 1.041 and 1.053 ms.

The D option reads each pair of W2 stripes once for every trio that needs it. The global schedule identifies a participating source worker and a destination CB offset in each active partition. Each receiver reserves 18 tiles before posting an arrival to the source. The source uses a separate cumulative arrival count per sending partition, sends the 36 KiB stripe pair unicast to each active peer and releases each receiver after a write barrier. Semaphores 0–2 count requests and 5 counts completions. Hardware allocates all counters at zero. Strict ascending expert order across partitions keeps these waits acyclic. With C and D together the 2048-token DRAM bounds become 1.245 and 1.299 ms. This trades about 232 and 240 MB of DRAM reads for unicast traffic. The CPU check includes the destination byte offset of every remote write under cyclic and contiguous assignment.

### Shape sweep with precise SiTU and route normalization

On 865325bf31, all 30 instrumented 72-worker cases and six direct launches agreed exactly with the decoder on live rank outputs. All padding was zero. The 108-worker NoC coordinates agreed across all four ranks, using three rectangles spanning the two ranges of physical columns 1–7 and 10–13. The indexed token plan reduced 2048-row dispatch after routing from 442 to 284 µs. Splitting W13 reads between both NoCs shortened gate/up processing from 4.03 ms with PM to 2.11 ms with PMX. PMX took 6.499/6.430 ms overall. PMXA took 6.488/6.489 ms, with W2 still taking about 3.55 ms.

On 8a98e57bd1 the 108-worker schedules matched all 50 instrumented cases, including 17 and 579 rows. Multicast distributed the 2048-row schedule in 297 µs versus 438 µs for unicast. Splitting W13 reads and pipelining W2 improved this shape from 7.696/7.276 ms (T) to 5.310/5.351 ms (TMX) and 5.060/5.100 ms (TMXA). Gate/up and down projections took 2.07 and 2.15 ms. The first d2d89cb323 run also matched on all 24 comparisons for TMXA with C, D and CD. The largest gain was at 1024 rows, from 3.292/3.436 ms to 3.009/3.024 ms with CD.

The second d2d89cb323 run used five distinct lengths of the same long-prompt prefixes. Each entry shows visit 0 / visit 5 in ms from eight traced iterations. Mode 4 uses its direct launch without instrumentation. The other measurements include per-token route records and worker timestamps. Every instrumented case checks the rank-local partial, expert IDs and FP32 route weights against B16. All launches check padded outputs too.

| Rows | Mode 4 | PMX | TMX | TMXA | TMXAC | TMXAD | TMXACD |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1.292/1.359 | 1.549/1.666 | 1.943/2.104 | 1.928/2.108 | 1.957/2.153 | 1.612/1.741 | 1.634/1.775 |
| 256 | 1.672/1.717 | 1.845/1.929 | 2.407/2.499 | 2.385/2.458 | 2.315/2.395 | 1.896/1.959 | 1.857/1.925 |
| 512 | 2.549/2.707 | 2.438/2.504 | 2.861/2.888 | 2.791/2.811 | 2.711/2.777 | 2.227/2.250 | 2.194/2.249 |
| 1024 | 4.674/4.749 | 3.703/3.775 | 3.323/3.327 | 3.318/3.550 | 3.182/3.198 | 3.053/3.058 | 3.025/3.019 |
| 2048 | 8.624/8.554 | 6.417/6.431 | 5.312/5.326 | 5.030/5.108 | 4.984/5.064 | 5.039/5.107 | 4.963/5.071 |

Mode 5, exposed as INK_WIDE_TEAM, uses TMXACD for scaled XA at 512 rows and above. It follows mode 4 elsewhere. At 2048 the two visits averaged 5.017 ms versus 8.589 ms for mode 4. A linear 48-visit extrapolation saves about 171 ms per 2048 tokens before accounting for the other layers' routing differences. The measured stage is still well above the 1.245–1.299 ms DRAM and 1.041–1.053 ms compute lower bounds. At 512 the corresponding bounds are 0.996–1.087 ms and 0.401–0.412 ms. At 1024 they are 1.085–1.163 ms and 0.601–0.618 ms.

The 2048-token precision discrepancies were unchanged from the resident measurements. The comparison used the original single-plane router. Split router and full graph timings require their own validation. For a direct isolated check use prefill.scaled_probe --fast5 --resident --experiments TMXACD --precise-situ --precise-norm --long --modes XA --visits 0 5 --rows 128 256 512 1024 2048 under tools/job.py.

### Multi-token decoder activation exchange

The 76ebb30aba telemetry at B16 and 32768 cached positions showed 1442 expert loads across 48 visits. Their gate/up/down bytes alone cost at least 11.213 ms at 512 GB/s. Measured MoE was 19.549 ms plus 0.057 ms of final down projection. The route and schedule took 19.85 µs on average per visit. For 158 full waves, the mean latest gate/up read was 57.28 µs after the previous gather, SiTU finished by 60.58 µs, workers reached the gather after 62.57 µs and down reads finished by 65.26 µs. The last of 72 peer reads finished after 98.44 µs, spending 35.87 µs gathering. Reducing the exchange to 10–15 µs would save about 3.3–4.1 ms on full waves alone. There were also 44 trimmed final waves.

The diagnostics leave the W2 K order unchanged. Add one name to the --compare combinations in precision_probe. PUSH still handles B1 where enabled.

- RELAY reads nine active stripes on each worker of a live row after the usual barrier. Each worker then multicasts its complete 18 KiB row to the other seven members of its column. A second barrier protects the down projection until every multicast completes.
- ROWCAST first transmits each 2 KiB activation to the nine workers of its row, split over two translated NoC rectangles. After the barrier every receiver pulls one 18 KiB block per live row from its own column. Two nine-tile slots in CB3 allow a one-wave skew. In the decoder, attention has pushed all 24 tiles of CB3, the output projection consumed them and all workers finished normalization before this stage. The isolated probe allocates CB3 explicitly.
- ROWSEND substitutes nine individual writes for the two row multicasts.

All six native BRISC builds with and without PUSH compiled. A host simulation checked 3243 waves over every active count from eight through 128, including each destination tile and wrapped row slot. Device results pending.

### Short-prefill schedule

Over the 48 short reference visits at 128 tokens, the mean number of distinct experts was 91.21. Chunking assignments into 16-token expert blocks yields 122.83 live blocks and 3.33 padding slots across 15.77 waves. Of the 126.17 slots, 78.31 are the only block of their expert in the wave. Reusing adjacent weights needs 96.50 reads of each expert matrix on average. The 512 GB/s lower bound for unique experts alone is 709.23 µs. With repetition, padding, router weights, biases, input and output it reaches 783.04 µs or 37.59 ms over 48 visits. On the two long reference prefixes the latter estimates are 919.1 and 996.9 µs. The earlier 68397bf4ca6 traces spent about 55 µs in routing and another 56 µs creating the global plan. Each wave took about 67 µs.

The prefill.scaled_probe diagnostics use --share --dual --reuse both --spread --exchanges columns --experiments base F FL FLZ FLZQ Q --precise-situ --precise-norm --long --modes XA --visits 0 5 --rows 17 128 256. They do not change fast modes 1–5.

- F loads eight counts before updating any of them. Every route has eight distinct experts, so the same transformation applies to per-expert placement cursors.
- L waits for the previous activation barrier only before sharing W13 across workers. A singleton needs local CB availability alone. Every pass covers 144 tiles and wraps CB1 exactly.
- Z repeats the last active expert in zero-length padding. This reduces average matrix reads from 96.50 to 95.65 and saves 6.64 µs in the byte floor.
- Q assigns the four columns of each router tile row to four workers. This needs at most 64 workers for 256 tokens. Each independently reads that input and one column of router weights. The extra input traffic at 128 tokens costs 6.91 µs at peak DRAM throughput. A 48-tile CB6 stream leaves CB1 aligned across worker rows. Bounding the plan at 256 rows reduces it to nine FP32 pages, keeping instrumented L1 usage at 1164 KiB for 128 and 1196 KiB for 256 tokens.

The goal is a 100–160 µs speedup at 128 rows, mostly from W13 lookahead. Native builds for one and eight router planes passed. On the unmodified diagnostic settings the five native instruction streams matched the earlier version. The host schedule check compiled the same C++ planner as the device and checked all live token, expert and weight entries for 712 cases. These covered each row count from one through 256 under two synthetic distributions and four prefix lengths from every short visit and two long visits. Device timing and validation remain pending.

### Cost of the 2048-row projection phases

The direct mode 5 choice corresponds to the instrumented TMXACD schedule at 2048 tokens. It spends roughly 0.69 ms in routing and dispatch and 2 ms in each projection. These diagnostics isolate opportunities in all three parts. None is selected by a fast launch mode.

- V encodes a partition and a local FP32 row offset in the existing 16-bit token field. The input paths recover the original token. The down projection uses one four-face RVV copy per stripe with no partition division or channel indexing in the inner loop.
- G publishes contiguous runs of assignments for one expert on each route owner. At 2048 positions this reduces the 32256 individual token and weight messages to 8394 and 8040, preserving byte offsets at both ends.
- R rotates each team's starting activation block independently for its nine W13 stripes. On the two long CPU prefixes the largest number of simultaneous input requests per source worker, averaged across synchronized iterations, fell from 46.9 and 44.5 to 22.9 and 23.3. A split expert may require one more weight load per stripe.
- B balances W13 by charging each 288 KiB weight stripe like two 144 KiB input blocks. Bound each of the twelve teams to 1–116 blocks. The estimated busiest loads fell from 135 and 144 block equivalents to 121 and 122. Under B the longest span is 107 blocks on both visits. This raises the compute floors to 1.109 and 1.114 ms and lowers the DRAM floors to 1.229 and 1.289 ms. With both B and R, the DRAM bounds reach 1.279 and 1.339 ms.
- I measures PACK along the critical path. Its intervals include waiting for data, UNPACK and MATH. It separately tracks the two RVV copies, destination wait and output packing. Timings use the spare words after the per-wave records.

The target is 0.1 ms less dispatch time, 0.2–0.4 ms less gate/up and 0.3–0.5 ms less down projection at 2048. All five native instruction streams were unchanged for TMXACD with these options disabled. The CPU scheduler tests cover both contiguous and cyclic partitions, four synthetic patterns for every length through 2048 in the compiled C++ assignment routine, and 548 Python checks including all short visits and both saved long prefixes. Use tt.moe.prefill.team_check --spans, adding --contiguous and --long as needed. Device results pending.

### Down projection copy experiments

At 2048 tokens the down projection restores and saves 301989888 bytes per chip in each direction. Every token visits eight experts and carries two FP32 accumulators over 2304 channels. Copying both sets between local buffers on PACK requires 1.208 GB of L1 reads and writes per chip. The J and K options test whether moving one direction to BRISC reduces PACK stalls.

Use J with TV to scatter the newly packed partials through the local NoC, or K with TV to restore them before the next projection. The copies preserve the exact FP32 bits. Each uses four 64-byte transfers per token and stripe, about 43691 packets per worker at 2048 tokens. At 32 bytes per cycle and 1350 MHz the bus floor for the payload is 65 µs per worker, before issue overhead. At an estimated ten cycles per packet the issue cost is 324 µs. The target is 0.2–0.4 ms less time in the down projection if this work overlaps another batch.

CB55 shares retired scale storage and signals completion of a batch. No more than two dependent buffers are active at once. Two batches need at most eight tiles in the CB49/51 ring. They can overlap only within one expert, so their tokens are disjoint. Both paths consume every signal before switching experts or advancing to another group. A native host test used the same address and batching functions as the device with emulated local transfers. It checked all token addresses for one to 64 tile rows and all patterns of expert boundaries through twelve activation blocks. Both options passed for cyclic and contiguous partitions. Hardware timing and validation remain pending.

### Paired router input

E makes each of 64 active router workers project two 16-token slabs with a single weight stream. While tilizing the second slab, its output CB57 overwrites the consumed first half of CB7. The four scores per column live in CB44 until selection finishes. The same 64 KiB storage then backs the compact schedule in CB54. This brings the instrumented allocation to 1240 KiB. Every output uses the original K order and the same high and low input halves.

H also sends each live high and low row to its cache owner before the input can be reused. The existing dispatch barrier ensures all cache writes complete before any projection reads. At 2048 rows E removes 38797312 bytes of router and bias traffic on the single-plane path, and H removes 18874368 bytes of duplicate input reads. Together these reduce the TMXACD bandwidth lower bounds from 1.245 and 1.299 ms to 1.132 and 1.187 ms. The target is at least 0.08 ms less router time. The two new builds compiled for all five processors. A host test checked every router output lane, the paired row-major slabs and cache ownership at all 2048 lengths. With these options and prior diagnostics disabled, TMXACD still produced identical native instructions. Device results pending.

### B1 exchange after the fifth producer row

At 32768 cached positions the 2c8aaec2bc trace reached SiTU output last on rows 5, 4 and 3 at roughly 67, 72 and 75 µs. The PUSH gather ran until 81 µs and the last W2 arrived near 80 µs. Releasing the first 45 stripes by the 73 µs mark leaves about 3 µs for the next 18 while the last nine stripes finish SiTU. Expect no more than 2.5 µs per visit improvement with this change alone, about 0.12 ms per decode.

SEVEN under PUSH assigns physical rows 3 and 4 to sorted expert slots 7 and 6. It waits on 63 producers before the first release. PACKET optionally reuses NoC command state across four 32-byte faces. Both leave multi-token schedules and all prior options unchanged. Hardware timings pending.

### Split W13 reader placement

The B1 critical path at 2c8aaec2bc ended with row 3 finishing W13 and W2 at 73.26 and 79.55 µs. Writer rows 0–2 finished W13 at 56.85 µs. TANDEM assigns the first 72 tiles of each row 3 weight stripe to the writer while the reader fetches the next 72 tiles concurrently. TWIN includes both rows 3 and 4. The gate uses CB51 and the up projection uses CB48, in the same order as before.

BRISC W13 traffic per wave rises from 7.96 MB to 9.29 or 10.62 MB, leaving 22.56 or 21.23 MB for NCRISC. The DRAM bound remains 63.36 µs including one router. The target is a 1–3 µs improvement in the last down-weight arrival and a 2–5 µs earlier release of the activation gather. The host checks covered 8–128 selected experts, three schedules and both W2 burst lengths. The first offline MATH build lacked INK_MOE_EARLY in its local command. Recompilation with the same flags as the diagnostic passed.

### Parallel top-eight selection

At 2048 positions each router worker scans 32 sets of 128 scores. The 390 µs from entry to the latest router finish at d2d89cb323 includes the projection and these scans. N selects the decode kernel's unrolled candidate loop. Y adds an independent scan on the reader for the last 16 rows, under paired routing E. The reader waits for a CB58 credit, writes its records and publishes CB59 before the writer releases the score buffer. Both use the existing 4 KiB of CB42 for two independent 1 KiB windows and 2 KiB of token records. No extra DRAM traffic is required.

The expected reduction for 16 fewer serialized rows at 4–5 µs per scan is 64–80 µs. In the host comparison, paired buffers covered every valid length from one to 32, positive and negative bias-adjusted scores, ties and both processor orders. All IDs and normalized weight bits matched the scalar loop, including on outputs using the register candidate loop.

### Reuse an input tile across gate and up

O writes each eight-tile gate burst and matching up burst to alternating pages of CB1. A two-column row MOP then consumes both sets of weights with one traversal of the input. At 98 iterations this avoids rereading 13.78 MiB per core without changing the DRAM or arithmetic floor. The matrix engine still receives 144 tile products per block and each output has the same K order. At 32 bytes per cycle the avoided input reads represent about 335 µs of L1 service.

W under O also releases the last-use weight stripe in 16-tile groups. This allows the next read to begin roughly 6 µs earlier than releasing all 144 pages at once, or up to 72 µs across twelve changes of expert. Host checks simulated producer stalls, isolated and repeated experts and lengths through 116 blocks. The target is a 0.1–0.2 ms improvement at 2048 tokens.

### Row-local forwarding on B16

In the 2c8aaec2bc B16 timing capture, the 199 full waves took 97.82 µs on average from the latest previous gather to the latest current gather. Median final SiTU output times by row were 49.01, 48.94, 48.72, 60.00, 57.50, 51.81, 42.82 and 39.95 µs. The barrier released all rows at 62.46 µs on average and the activation exchange took another 35.36 µs.

Under FORWARD, each worker first reserves all 72 pages of CB47. A barrier confirms all receivers are free before the new wave. Row senders write the nine local stripes in place using ROWCAST or ROWSEND. Semaphore 5 counts the nine acknowledged writes, accounting for preceding score messages. Each row then forwards 18 KiB per column directly into the other seven workers' output slots. COLUMNSEND uses seven unicasts in place of a multicast. The next global barrier confirms every row arrived. A trimmed last wave transmits only live rows. No CB3 staging is needed.

At 32 bytes per cycle and 1350 MHz, one 18 KiB message takes at least 0.43 µs and seven take 2.99 µs, excluding setup and contention. This aims to overlap most of the first six rows' transfer with the last two W13 projections and save 20–25 µs per full wave before considering the other exchange variants. The host simulation randomized row and column deliveries, checked every live destination and confirmed the original native instructions with the options disabled.

### Packing disjoint W2 operations

At 2048 tokens the two long inputs require 1158 and 1171 activation blocks across all three output partitions. Pairing only adjacent blocks of the same expert cuts this to 722 and 732 batches. S also permits aligned neighbors from different experts if a sorted merge proves their token sets disjoint. This leaves 588 and 596 batches. At 512 positions, the decline is from 345 and 363 to 232 and 221. Restricting the proof to nonoverlapping token ranges would leave 638 and 652 batches at 2048.

A cross-expert pair holds two independent two-column products in four destination tiles, with a weight change between them. Both use the original K and expert order. No speculative restore crosses such a pair. If half the measured two milliseconds on the down projection scales with batch count, the expected saving is at most 0.19 ms before merge overhead. The host test checked all route orderings, weight loads, prefetch dependencies and ring capacities on every saved visit, both contiguous and strided token ownership and synthetic inputs through 704 tokens per partition.

### Measured B16 exchange

Job 2178331683 used XA with NORM and SITU on visits 0, 5, 18, 23 and 47 of micro_fp32. The base option was the three-row early read path. Main adds ROUTE, SINGLE, BLOCK and PUSH. The median B16 visit had 46 selected experts in six waves. All times are µs. The result column is measured to the last worker, excluding input upload. Trace includes both probe I/O and timing records.

| Option | B1 result | B16 barrier | B16 gather | B16 result | B16 trace |
|---|---:|---:|---:|---:|---:|
| Base | 87.85 | 2.10 | 35.07 | 609.03 | 663.52 |
| Main | 79.38 | 2.18 | 34.02 | 587.85 | 665.98 |
| Main + RELAY | 79.85 | 1.93 | 14.06 | 480.08 | 541.60 |
| Main + ROWCAST | 79.75 | 5.09 | 10.13 | 463.62 | 521.89 |
| Main + ROWSEND | 79.46 | 1.73 | 10.05 | 444.18 | 500.14 |

All raw FP32 rank partials and route records matched the corresponding baseline within each batch. The first position matched across batch sizes. Maximum TP-sum relative errors against FP32 were 0.0004374 at B1 and 0.0004429 at B16. At 199 full waves in 2c8aaec2bc, saving 23.97 µs per full gather would yield 4.77 ms before changes in other timings or shorter final waves. This is a projection. No integrated speed was measured in that probe.

### Exact inner coefficients and the masked dot experiment

A CPU test on expert 0 of each layer evaluated the unsigned seven-bit magnitude grid with one shared exponent per 16 elements. Both tensor orientations were tested with the outer factor removed. The fraction of changed coefficients ranged from 7.087% to 9.256% for the twenty NVFP4 layers and from 9.995% to 10.282% for the four MXFP8 layers. No sampled 32×32 tile was lossless. The masked experiment retains the BF16-exact coefficients.

INK_MOE_PLANES=8 assigns the high BF16 component of input column k to class k mod 8 and uses the first pass alone for the low component. Both terms accumulate separately into FP32 before their usual merge. The W13, W2 and router weight layouts stay unchanged. PACK constructs eight input tiles in CB60. Decoder diagnostics can alias this temporary onto CB3 only when ROWCAST and ROWSEND do not use that space. Precision probes use an explicit buffer instead. Router masking is an independent diagnostic with --route-planes 8.

Per full decoder wave the math bound rises from 10.24 to 81.92 µs at 1350 MHz. Local input staging writes 216 × 8 × 2048 bytes per worker, at least another 81.92 µs of L1 service at 32 bytes per cycle, partly overlappable. The DRAM bound for expert weights is unchanged. The target is about 2e-6 relative error on individual products and below 1e-5 at the rank output when holding device routes fixed. Native instructions for the unmasked path match the previous build.

The prefill launch supports planes=8 on exact XA with precise_situ and precise_norm and the validated 108-worker team mesh. It uses one TMXACD schedule for every shape from one through 2048 rows. Both W2 output stripes use the same eight masked input tiles, each in its original K order. CB60 adds 32 KiB in this diagnostic, for 1268 KiB on the instrumented path. At 2048 tokens the masked matrix floor is about 8.2 ms per layer. With 98 gate/up blocks and 410 W2 blocks per worker, staging writes 291.7 MB per worker, or about 6.75 ms of raw L1 service. This is a precision control.

### Short schedule measurements

The 0e9229e39b job used the one-plane router, scaled XA, NORM, SITU and the two long CPU goldens. Values are µs per trace at visits 0 / 5. Every case matched all raw rank-local FP32 results and route records against B16 and returned zero padding.

| Schedule | 17 | 128 | 256 |
|---|---:|---:|---:|
| Original | 683.81 / 648.39 | 1287.57 / 1372.28 | 1666.70 / 1726.05 |
| F | 678.92 / 649.36 | 1258.94 / 1326.75 | 1609.82 / 1672.48 |
| FL | 705.47 / 728.98 | 1300.66 / 1362.94 | 1627.28 / 1674.11 |
| FLZ | 702.76 / 667.29 | 1291.74 / 1360.80 | 1625.50 / 1663.14 |
| FLZQ | 682.29 / 662.94 | 1286.86 / 1345.05 | 1633.32 / 1684.82 |
| Q | 670.22 / 630.41 | 1274.38 / 1340.96 | 1673.81 / 1709.69 |

F gives the best 128 and 256 averages. At 128 it cuts planner time from 56 to 29 µs on visit 0. The mean 37 µs improvement fell short of the 100–160 µs goal. Earlier singleton loads under L did not shorten the full waves. Q has the best measured 17-token latency.

### Expert output precision before hardware rounding

Run the CPU module tt.moe.plane_floor to keep expert IDs fixed and vary the number of BF16 terms in the normalized input and weighted activation. The router scores and route weights use the same input approximation. CPU matmuls accumulate in FP32 and use exact inner BF16 coefficients. The softcap uses the rational approximation from tt.moe.situ. The table gives relative L2 errors against the first eight saved positions of each visit.

| Visit | W13, two terms | MoE, two terms | MoE, two terms with torch.tanh | MoE, three terms |
|---|---:|---:|---:|---:|
| 0 | 2.14e-6 | 2.43e-6 | 2.43e-6 | 3.70e-7 |
| 5 | 1.95e-6 | 2.53e-6 | 2.53e-6 | 3.44e-7 |
| 18 | 1.95e-6 | 2.80e-6 | 2.80e-6 | 3.93e-7 |
| 23 | 2.10e-6 | 2.98e-6 | 2.77e-6 | 4.00e-7 |
| 47 | 2.07e-6 | 3.11e-6 | 3.09e-6 | 4.59e-7 |

Two terms approximate the input itself to 2.45–2.49e-6. Three terms reconstruct all sampled FP32 inputs exactly. At three terms the effect of the tanh approximation alone is 1.36–1.82e-7. The device projection control uses two terms.

### Higher precision W2 input

INK_MOE_FINE_A requires INK_MOE_PLANES=8. Use --fine-a with --planes 8 in either device diagnostic. It leaves X and all coefficients unchanged. The first BF16 word stores the truncated FP32 high part. The second stores bits 1–15 in a normal BF16 encoding. Bit 15 gives the sign and bits 1–14 plus 0x2000 give the magnitude, with biased exponents in 64–191. No additional memory or transmissions are needed.

PACK reconstructs the FP32 value without bit 0, then subtracts the truncated high part. Two BF16 values exactly represent the remainder at ordinary activation magnitudes. The first two passes carry those terms in the lower faces. The eight high passes remain unchanged. The native decoder uses 29 vector operations per 16 values, without vector spills. Restoring one 16×32 tile thus costs about 928 vector operations. Even one operation per cycle would add about 50 µs per full decode wave and 2.54 ms across 410 W2 blocks at 2048 rows.

Maximum relative L2 loss from dropping one bit was 7.04e-8 across the 48 saved weighted activation samples. At fixed expert IDs on visits 0, 5, 18, 23 and 47, the CPU module tt.moe.plane_floor --terms 2 --fine-a predicts total output errors of 1.60, 1.74, 2.07, 2.08 and 2.50 ×10⁻⁶. Hardware results remain pending.

### Reusing the zero faces

The narrow precision probe accepts CACHE under --planes 8. It clears CB60 once at the start of the projection and leaves the six or seven unused lower faces zero across all subsequent tile rotations. SINGLE also avoids copying inactive rows at batch one. The write bound drops from 3.54 MB to 1.99 MB per worker per wave without FINE_A at full batch. Batch one writes 48 KiB initially and at most 0.18 MB per wave without FINE_A. Measure separately to check that synchronization and PACK cost still allow an improvement.

### Reducing the cost of precise prefill

The resident diagnostic accepts TMXACDO to interleave gate and up weights in the eight-plane projection and reuse each set of input masks for both accumulators. The suffix 8 in TMXACD8 and TMXACDO8 clears the mask ring once per invocation and reuses its zero faces. The original TMXACD diagnostics and launch remain available.

At 2048 tokens, 98 W13 blocks and 410 W2 blocks per worker require 17802 masks. Pairing cuts this to 10746 with the same K and product order in each destination. The combined variant lowers the minimum mask write service from 6.75 to 2.29 ms per invocation without FINE_A, or 99.0 MB per worker. Matrix and DRAM bounds remain unchanged.

The narrow descriptor in tt.moe.probe.program lacked the RVV setting of the integrated decoder and wide programs. This affected the decoder comparison in both precision probes. No expert kernels ran in a92f48f87c.

AHEAD on the narrow probe, or the suffix 9 in resident prefill diagnostics, transfers one input address per contiguous eight-tile W13 or nine-tile W2 group. PACK can then prepare the next masked tile before UNPACK retires the current one. Credits in CB60 still protect both slots in prefill and all three in decode. The minimum matrix and L1 times stay the same. Perfect overlap can hide 7 of 8 W13 products and 8 of 9 W2 products during masking.

### Isolated partial sums

The module tt.moe.dot_probe projects true checkpoint inputs through a full 2304-wide W13 and W2 in separate programs. Each rank receives one W13 expert and its own 288 channels of the eight selected W2 experts. The W2 matrix uses row zero's selected set in ascending order. Only the first W2 position recreates the corresponding complete routed sum. Other rows measure real activation samples on this fixed matrix.

The device returns the high and low FP32 accumulators separately. Compare each with FP64 products on exactly the same BF16 inputs. For y with reference r the signed gain error is dot(y−r,r)/dot(r,r). Subtracting this times r leaves the orthogonal residual. Report both and the overall relative L2 error in parts per million. The FP32 input measurement includes the additional two-term representation error.

For one through four groups, independent FP32 sums stay in DEST for the full projection and use up to three SFPU adds per tile at completion. Additional groups reload the previous sum from CB49 every three partials. The 27.31 µs matrix floor per worker is unchanged at 72 × 8 tiles of HiFi4 at 1350 MHz. The extra SFPU floor for four groups is at least 3 × 32 instructions or 71 ns per projection.

### Initial expert sums, rejected after 55e2fca951

INK_MOE_SUM requires INK_MOE_PLANES=8. Equivalent probe arguments are --expert-sum 1, 2 or 3 and --planes 8. The prefill launcher accepts expert_sum, mask_cache, mask_ahead and paired_gate. The latter three select the 8, 9 and O scheduling options independently. Use --route-sum with --route-planes 8 to enable the separate router control.

Mode 1 accumulates eight K tiles in W13 or nine in W2. Mode 2 uses four or three tiles. Mode 3 uses one tile. W2 partials end at expert boundaries and are added in expert order. W13 and W2 keep the current partial in DEST tiles 2 and 3 and the running sum in 0 and 1. In prefill, one row of two output tiles can now be live at a time. No input, weight or CB layouts change.

A decode wave adds and clears 26, 60 or 216 FP32 tiles. With 32 lanes per vector, the additional arithmetic bound is 1.23, 2.84 or 10.24 µs per wave at 1350 MHz, before loads, stores, setup and synchronization. All performance and accuracy claims require device validation.

Use --parts 0 1 2 F0 F1 F2 with tt.moe.precision_probe --planes 8 --modes XA to reuse the same uploaded expert weights across six schedules. Prefix F selects the packed W2 tail. Every schedule retains independent route, rank and batch consistency checks.

### Joint expert and router precision on device

The f7b2cd6828 run used eight expert and eight router planes, two BF16 terms, scaled weights, corrected SiTU and normalization. Both long prefixes at visits 0 and 5 matched all raw FP32 rank outputs, route IDs and route coefficients of the narrow decoder. All padded outputs were zero. None of the 4096 token sets differed from the corresponding CPU selections.

Each cell lists visit 0 / visit 5. Times are µs per trace with records. The direct baseline launch also passed all 12 comparisons.

| Tokens | TMXACD | + mask cache | + paired W13 | + pipelined masks | Relative error, ppm |
|---:|---:|---:|---:|---:|---:|
| 1 | 944 / 967 | 769 / 768 | 642 / 610 | 573 / 573 | 9.29 / 9.04 |
| 17 | 4901 / 4393 | 3829 / 3432 | 2889 / 2660 | 2657 / 2439 | 9.71 / 6.09 |
| 128 | 11946 / 13484 | 9148 / 10282 | 6100 / 6753 | 5529 / 6115 | 8.19 / 4.87 |
| 512 | 20523 / 21082 | 15652 / 16044 | 10299 / 10555 | 9350 / 9583 | 6.97 / 3.68 |
| 1024 | 31797 / 32526 | 24265 / 24769 | 15851 / 16224 | 14397 / 14744 | 6.31 / 3.45 |
| 2048 | 56166 / 56766 | 42660 / 43091 | 28026 / 28289 | 25400 / 25688 | 5.68 / 3.36 |

At 2048 rows, TMXACDO89 averaged 1.70 ms for routing, 0.30 for the schedule, 14.18 for gate/up through the activation fence and 9.23 for W2. The matrix floor is 8.2 ms. The unoptimized control took slightly longer than the initial 25–55 ms estimate. Pipelining and reuse brought it near the low end. These measurements use the wide program, including for a single row.

### Isolating the SFPU merge

The initial short-sum control resumed matrix accumulation in destinations that had seen SFPU fills. It failed on visit 0, row zero with gain 62.66. The ungrouped selection and projection probes passed within this same job. Corrected router sums with ungrouped experts gave relative errors of 2.07 ppm at B1 and 6.05 ppm at B16. The combined ROUTE, SINGLE, BLOCK, PUSH, CACHE and AHEAD variant matched the ungrouped baseline on every rank. The combined stage measured 138 µs at B1 and 3.26 ms at B16.

The replacement releases the destination before issuing any further matmul after a sum. Mode 1 sums two W13 halves, plus the contribution from each individual W2 expert. Mode 2 sums four W13 quarters, plus each W2 contribution. Mode 3 keeps the four W13 quarters and the original ungrouped W2 dot. The latter separates the W13 and W2 effects. All preserve the original worker partition and activation transport.

Mode 1 keeps the gate and up halves in four FP32 tiles until both are complete. Mode 2 and 3 use CB4 to retain one gate sum in decode or the two first-half projections in paired prefill. Configure buffers(gate_scratch=True) for those decode tests to alias independent CB4 counters over retired CB43. Prefill reserves 8 KiB on each worker. Both modes add six FP32 SFPU adds for the gate/up pair, or 0.14 µs at a minimum of 32 lane groups per tile. Ordered W2 uses an additional add per expert plus seven FP32 pack/reload pairs per full decoder wave, or 56 KiB of extra L1 traffic.

### Measured projection gain and orthogonal residual

Job 546afce891 passed all 80 projections and padding checks. The table reports means across visits 0, 5, 18, 23 and 47 in ppm. Compare device sums with FP64 on exactly the same split BF16 inputs. The last column compares to FP64 on the original FP32 input. High and low products were returned separately and combined once on the host.

| Projection | Groups | High error | Low error | Both terms | Gain error | Orthogonal | Original input |
|---|---:|---:|---:|---:|---:|---:|---:|
| W13 | 1 | 0.473 | 284 | 0.627 | −0.047 | 0.624 | 2.211 |
| W13 | 2 | 0.199 | 284 | 0.454 | +0.016 | 0.454 | 2.167 |
| W13 | 4 | 0.105 | 284 | 0.421 | +0.025 | 0.420 | 2.160 |
| W13 | 8 | 0.077 | 284 | 0.414 | +0.018 | 0.414 | 2.159 |
| W2 | 1 | 2.758 | 332 | 2.823 | +0.077 | 2.822 | 3.731 |
| W2 | 2 | 0.951 | 332 | 1.104 | +0.059 | 1.102 | 2.573 |
| W2 | 4 | 0.601 | 332 | 0.817 | +0.043 | 0.815 | 2.457 |
| W2 | 8 | 0.242 | 332 | 0.611 | +0.034 | 0.610 | 2.397 |
| W2 | 24 | 0.127 | 332 | 0.564 | +0.015 | 0.564 | 2.385 |

Directional error dominates. Separating W2 by expert gives the largest improvement. For the actual first W2 row, the mean error on the split inputs fell from 3.04 to 0.62 ppm. Since the low contribution is very small, its 284–332 ppm local error accounts for about 0.4–0.55 ppm of total output error.

### Additional low-term mask control

INK_MOE_MASK_LOW is available under INK_MOE_PLANES=8. Use --mask-low with the dot, narrow or team diagnostic and mask_low=True for the wide launcher. In each lower BF16 face, lane k goes into pass k mod 8. For FINE_A, put the last tiny term in the pass four places away. This keeps the same number of matrix products and permits only one middle and one tiny contribution per contraction group. The minimum mask write service on paired prefill rises from 2.29 to 4.08 ms for 10746 masks per worker. The corresponding full decode wave rises from 1.99 MB to 3.54 MB of writes per worker before reconstructing FINE_A.

### Isolating the remaining SUM failure

The replacement for SUM=1 still failed on the first B1 input. Keep all grouped modes disabled outside diagnostics pending verification. Use tt.moe.state_probe to capture each worker's weighted activation, up projection and route tile in the same PACK lifetime as the ordinary activation. For ordered W2 the probe also captures the accumulator and the most recent dot at each of seven transitions. No production program enables these CBs. The largest diagnostic uses an additional 72 KiB per worker and 5.31 MB of writes per rank, at least 10.4 µs of DRAM service.

### Weight-side masks

Use the precision probe with --mask-low and the WEIGHT_MASK diagnostic after CACHE+AHEAD. Prefill uses weight_mask=True with mask_low=True and --weight-mask on the TMXACDO89 comparison. All require eight planes and ordinary low activation terms.

For each K tile, the previous fully masked schedule wrote eight BF16 tiles of input masks regardless of the sparsity pattern. The new schedule clears CB60 once and writes just the nonzero rows of each of eight weight tiles. The eight phases of the dot remain in order and each operand pair contains exactly the same product. The narrow ring has three groups of eight masks. Paired prefill uses two groups of sixteen masks in 64 KiB. Input activations stay resident.

The write bound per full B16 wave drops from 3.54 to 0.44 MB per worker, or 10.24 µs before accounting for instruction issue. The matrix bound is still 81.92 µs. At 2048 tokens, paired W13 and W2 need 21492 masked weight tiles per worker. Their 44.0 MB of writes cost at least 1.02 ms alongside the existing 8.2 ms math floor and about 3 ms in routing and other scheduling. Initial targets are 40–55 ms for 48 B16 layers and 13–17 ms per 2048-row visit.

### Left-oriented products

Check the identical grouped contractions with transposed inner weights on the left and inputs on the right using `tt.moe.dot_probe --mask-low --left --groups 1 2 4 8`. Each inner coefficient in the sampled W13 and W2 matrices from the first 24 visits had a zero final BF16 bit. Verify this condition again in every device trial. Keeping six fractional bits on the left operand with HiFi2 should halve the matrix floor to 41 µs per fully masked B16 wave and 4.1 ms per 2048-row prefill visit. Transposition, masking and downstream activation order may limit any practical gain.

### Fully masked low terms and W13 controls

14684e690e compared original and cached single-row, ahead, push, blocked routing at visits 0/5/18/23/47. Eight expert and router planes, router partial sums, precise SiTU and normalization, with low-term lane masks. The route choices and output bits agreed within each schedule comparison. W13 quarters alone (SUM=3) are correct. The remaining SUM=1 failure needs W2 isolation.

| Tail | W13 groups | B1/B16 median stage µs | Mean ppm vs CPU | Mean ppm using device routes | Device-route gain ppm |
|---|---|---|---|---|---|
| Ordinary | 1 | 139.7/4579 | 4.38/4.89 | 3.90/3.93 | 0.265/0.425 |
| Ordinary | 4 | 141.1/4578 | 4.29/4.85 | 3.72/3.62 | −0.040/0.051 |
| FINE_A | 1 | 151.9/5799 | 3.99/4.49 | 3.41/3.42 | 0.280/0.433 |
| FINE_A | 4 | 153.3/5840 | 3.84/4.42 | 3.22/3.30 | 0.125/0.072 |

### Batched sparse masks and signed W13

INK_MOE_MASK_BATCH issues one MATH group for eight consecutive masked RHS products while keeping the activation fixed. Each projection keeps the same matrix order. The number of product dispatches per decoder wave drops from 1728 to 216 on MATH, with the same 81.92 µs matrix floor. Request with MASK_BATCH and WEIGHT_MASK in the narrow comparison or --weight-mask --mask-batch with TMXACDO89 in prefill.

Test a sign correction for additive accumulation bias with --expert-sum 3 --signed-w13. The host negates the second and fourth 576-channel slices within every W13 matrix. Both schedules then subtract the adjacent partials and add those two differences. This preserves the number of SFPU operations and the original unscaled matmul in exact arithmetic. The mean error divided by reference RMS is reported separately from multiplicative gain.

### Sparse left-oriented controls

Run --sparse in the dot comparison to replace full tile masks with nonzero-row updates on each RHS. In the left-oriented case the two added variants consume an already transposed activation, or fuse the transpose into masking via a strided load. Compare each variant against the full mask of the same orientation, including padded zero rows. The 72-tile inner loop has a 27.31 µs HiFi4 floor and 13.65 µs HiFi2 floor. An additional 10.6 MB of unmasked weight reads costs at least 20.7 µs per launch and is not amortized across repeated rows in this diagnostic.

### Sparse weight mask, narrow results

With eight masked high and low lanes and ordinary XA at b5f804934f, both optimized schedules matched the reference device routes and all output bits in all comparisons at visits 0/5/18/23/47. At B16 the weight mask reduced the stage median 4573→1435 µs and full trace median 4644→1509 µs. W13 in the first visit took 170.5 µs per wave before arrival of the activation, versus 635.8 µs. At B1 the sparse weights cost 243 µs per stage against 140 µs for input masks because the latter skip all unused token rows. Retain single-token input masking.

### Folding three tokens into each W13 and W2 group

INK_MOE_FOLD is a separate --fold narrow experiment. Group up to three tokens per expert, leaving expert IDs in ascending order and increasing token IDs within a group. For each selected token multiply eight high rows with disjoint K modulo eight lanes and a single unmasked low row. Reduce the eight FP32 results by a balanced tree. SiTU uses the recovered high and low sums and applies the route weight once. W2 uses the same expansion and reduction. Its PACK controller adds each recovered dot directly to the token's FP32 stripe. This changes the accumulation order relative to serial masks. Require raw bit equality across batches and the corresponding wide fold before use.

Across 444 B16 slabs from the first 12 short visits, mean requested expert slots rise from 44.90 to 62.14 in 8.19 waves. Across 256 slabs from the first two 2048-token visits those counts rise from 47.61 to 64.18 in 8.48 waves. Each full wave requires 63 µs for weight reads and 10.24 µs for matrix work at peak. The nominal DRAM floor is about 0.49–0.51 ms per B16 visit. The initial target is 0.8 ms. CB60 uses 24 BF16 tiles. CB61 and CB62 stage two FP32 tiles each.

### Folded prefill

The --fold --experiments TMXACDO path keeps grouped prefill's 108 workers and 16-token planning blocks. For each block the worker reuses the same resident weight matrix across triples of rows. Within W13, the unfolded results are returned to their original rows before SiTU. W2 adds each recovered down dot into the token's final stride. The same vector operations reduce the K-lane tree and restore both activation terms in narrow and wide.

On exact 2048-prefix routes at visits 0 and 5, the busiest W13 worker issues 81,072 and 78,768 HiFi4 tiles. W2 issues 38,124 and 38,160. The respective math floors are 5.65 and 5.54 ms per visit. At 128 rows these floors are 538 and 582 µs. Expansion of fully filled 2 KiB tiles at the same critical workers would require 2.83 and 2.77 ms at peak write rate. Only 27 of 32 rows need writing even in the full triples. The initial end-to-end target is 14–18 ms at 2048, allowing for vector instruction issue, routing and scheduling.

### Reuse the folded inputs

FOLD_PAIR interleaves the two matrices in each eight-tile weight burst and uses a two-column product. This halves the W13 expansions from 144 to 72 per slot. FOLD_ACT expands the activation just once before the gather. The nine W2 inputs for each slot are then ready for a direct matmul. Across a full wave this cuts local expansions from 216 to 73 per worker when both are active, with at most 126,144 bytes of sparse row writes per worker versus 373,248. A single-token gather with FOLD_ACT must exchange all 2048 bytes instead of just four rows. Measure each change independently with an otherwise identical schedule.

### Snapshot order control

The CPU reference selects topk with sorted=False while the device emits descending biased-score order. For the projection-state diagnostic, check each raw device ID against a fresh descending CPU topk. Apply the CPU permutation to each pair of captured IDs and scales, then check all IDs against the original unsorted saved IDs and check scales against the saved weights before reading any activation snapshots.

### Batched sparse products and larger loads

651a644499 compared narrow unbatched masks to both prefill launch methods using TMXACDO89, MASK_LOW, WEIGHT_MASK, MASK_BATCH, eight router and expert planes, router partial sums and corrected SiTU and normalization. Every route, active partial and padding value passed. The 2048-row FP32 relative errors were 4.895 and 3.288 ppm. At visit 0 the last arrival was 2.00 ms for compact routing, 14.10 ms for W13 completion and 22.16 ms for W2.

| Rows | Fast visit 0 µs | Fast visit 5 µs | Timed visit 0 µs | Timed visit 5 µs |
|---|---:|---:|---:|---:|
| 1 | 536 | 533 | 541 | 537 |
| 17 | 2360 | 2176 | 2374 | 2177 |
| 128 | 4880 | 5407 | 4876 | 5413 |
| 512 | 8251 | 8452 | 8238 | 8469 |
| 1024 | 12717 | 13010 | 12729 | 13013 |
| 2048 | 22453 | 22691 | 22474 | 22707 |

The 22.45 ms duration at 2048 rows is 2.74 times the 8.2 ms matrix floor. INK_MOE_WIDE_LOAD replaces 64 individual loads per weight tile with 16 four-row loads. The compiler emits contiguous stores from subregisters with no moves. At one column this drops native PACK instructions from 326 to 244 per tile, or 13.12 µs saved per full decode wave at one scalar instruction per cycle if PACK is the only bottleneck. The source and destination byte counts and matrix order remain unchanged. Use --mask-bench in the prefill test to compare batching and larger loads independently.

### W2 seed

d3f0c39c41 validated exact route ordering and isolated the grouped-W2 corruption. For B1 visit 0, the up projection and weighted activation were within 2.24 ppm, and the route tiles agreed exactly in every mode. With SUM=1, the first expert dot in destination 2 was within 0.58 ppm. The first cumulative result in destination 0 was already off by 9.93 times the reference norm. With SUM=2 the corresponding errors were 0.57 ppm and 184,740 times the reference norm. In each case subsequent expert dots were accurate and the absolute error persisted across the accumulation. Ordinary W2 delivered 2.075 ppm with ungrouped W13 and 1.950 ppm with W13 quarters.

On the first wave, destination 0 had received neither matrix work nor explicit data when the SFPU addition read it. An initial design routed the first expert directly into destination 0. The simpler tested build initializes CB49 with a real FP32 zero and loads the same accumulator tile as in every subsequent wave. This adds one 4 KiB write and one read per worker in grouped W2 only, about 0.19 µs at a 32-byte/cycle endpoint. Narrow and wide then both load the prior explicitly before each expert.

### Separate low products

For the high-only arithmetic, combine eight RHS masks with a ninth unmasked product on the low faces. Every K step still generates one low contribution and the same ordered high contributions. This is a distinct numerical control from masking both terms and from grouping sparse token rows. Use SEPARATE_LOW with WEIGHT_MASK, CACHE and AHEAD in the decoder. Use --separate-low with --weight-mask and TMXACDO89 in grouped prefill. Both require ordinary low terms and leave MASK_LOW absent.

The high and low halves are copied once into separate zero-padded tiles. The 24-page decode ring holds two 12-page slots. Paired prefill uses two 20-page slots, adding 16 KiB per worker compared with ordinary weight masks. Full decode wave math rises from 81.92 to 92.16 µs. The paired 2048-row matrix floor increases from 8.2 to 9.2 ms. The X split traffic adds 0.44 MB of writes per B16 wave and 22.0 MB per 2048-row visit per worker at the previous 10,746-tile estimate.

### Sparse weight load ablation

In c08572b850, the end of the isolated stage was the timestamp at output availability on each worker. The values are median microseconds over five visits. All variants were bit-identical to the corresponding original input masks. With ungrouped W13 and B16 the mean additive error was 2.526 ppm of reference RMS and 1.464 ppm when compared to rank partials using device routes. W13 quarters gave the same additive error at B16.

| Mask schedule | Ordinary B1 | Ordinary B16 | Quartered B1 | Quartered B16 |
|---|---:|---:|---:|---:|
| Input masks with row trimming | 139.83 | 4656.70 | 140.64 | 4581.05 |
| WEIGHT_MASK | 242.93 | 1442.77 | 243.78 | 1445.72 |
| WEIGHT_MASK + MASK_BATCH | 242.70 | 1441.99 | 243.16 | 1449.95 |
| WEIGHT_MASK + WIDE_LOAD | 192.17 | 1146.52 | 194.08 | 1153.23 |
| WEIGHT_MASK + both | 192.75 | 1151.00 | 192.53 | 1143.87 |

WIDE_LOAD alone improved the ordinary B16 median by 20.5%. The two issue modes were within 1% on all B16 schedules using identical loads. For direct comparisons in tt.moe.prefill.scaled_probe, --compare-decode adds exact optimized narrow checks at lengths 1, 3, 7 and 15 and in 16-row steps over the whole prefix. With --weight-mask --separate-low, --both-terms also checks the fully masked schedules against their independent decoder reference. --mask-bench crosses batching and load width.

### Include lane zero in the separate low product

Use FIRST_LOW with SEPARATE_LOW in the narrow comparison, or --first-low with --separate-low in grouped prefill. The first matrix input combines only K multiples of eight from the high term with every low coefficient. The other seven products use sparse weight masks and the full high term. Paired prefill can place both inputs in the first two unused mask slots, reducing the ring from 40 to 32 pages. Use the column count to select that layout because the common header instantiates narrow helpers even for a grouped program.

The nominal matrix floors return to 81.92 µs for a full decode wave and about 8.2 ms at 2048. The extra 1024-byte write of the first masked face pair is partly offset by omitting 256 bytes per weight tile. Relative to SEPARATE_LOW that adds 166 kB per worker per decode wave and 5.50 MB per worker per 2048-row visit, at least 3.84 µs and 0.127 ms of write service.

### Folded decoder

The same five visits on four batch sizes agreed on every selected ID, scale and output bit across variants and repeated inputs. The timing rows are stage medians in µs. The accuracy rows are means in ppm of reference RMS. The paired input version at B1 keeps the compact activation transfer. At every other tested size the full pre-expanded activation was faster.

| Schedule / metric | B1 | B3 | B7 | B16 |
|---|---:|---:|---:|---:|
| Folded | 142.50 | 332.30 | 605.65 | 1109.71 |
| ROUTE, SINGLE, BLOCK | 123.51 | 333.22 | 596.65 | 1092.74 |
| + FOLD_PAIR | 120.75 | 311.87 | 558.32 | 1060.69 |
| + FOLD_ACT | 143.63 | 288.04 | 515.07 | 927.39 |
| + both | 145.34 | 287.25 | 494.16 | 872.65 |
| Relative error | 2.61 | 2.65 | 2.84 | 2.97 |
| Signed mean error | +0.009 | +0.040 | +0.047 | +0.036 |
| Relative error, device routes | 2.21 | 2.16 | 2.08 | 1.89 |

At B16 the best time is 1.71 times the estimated read floor after grouping triples. The precision and additive bias improvements reflect independent K-lane sums and per-expert down reductions. They do not establish whole-model route or accuracy equivalence.

The integrated decoder reserves CB61 for local WO operands. The folded narrow check now assigns its product scratch to CB53, sharing the two retired CB44 score pages, and keeps CB62 as the restoration pair. Wide checks still use CB61 for products and reserve CB53 for timing. With --both-signs repeat the comparisons after negating all W2 weights on odd ranks and subtract those ranks at TP summation. With --group, the optimized decode comparison uses the grouped router.

### Full 16-token blocks

Use --fold-schedules triples quads sparse sparse4 with --fold for the grouped prefill comparison. The three-row schedule remains the default. Quads keeps triples on partial slots. At 16 rows, issue one ordinary product for all low terms, retaining the bottom faces in CB62. Four subsequent products recover the independent high sums of four rows each. The previous six products shrink to five with the same tree and low addition. The --tight setting tests the 1328 KiB worker allocation used by the integrated FP32 history graph.

At 2048 real prefix rows, 913 and 906 slots are full for visits 0 and 5. The slowest W13 team shrinks from 563/547 to 473/461 products and W2 from 2118/2120 to 1814/1821. The corresponding 2048 matrix floor falls from 5.65/5.54 to 4.78/4.70 ms. At 128 the same estimate is 0.502/0.543 ms vs 0.538/0.582 ms.

Sparse stores are an independent experiment. Clear the 24-page mask ring once, then write only the 16 live BF16 words per 8 by 16 face strip. Before reusing rows 24–26 for a fourth high group, clear all three prior low rows. The dense case writes 512 bytes and the strided case 64 per high input row and tile. A full high tile costs another 192 bytes of clearing. These are byte counts only. Strided 16-bit store latency on this core is unmeasured.

### Folded exchanges

On B1, compare FOLD_PAIR with FOLD_PAIR+PUSH+FOLD_PUSH and the existing stripe splits. Each selected expert has just the first active token. Keep expert order in the sorted receive buffer, waiting at each of the two published prefix boundaries before any dependent W2 dot. A compact transfer reads 128 bytes per stripe in each of 72 receivers. It needs at least 0.21 µs per worker at 32 bytes/cycle. The intended improvement is to hide the wait for later producers.

On larger batches, compare FOLD_PAIR+FOLD_ACT with and without ROWSEND, ROWCAST and RELAY. For ROWSEND and ROWCAST the isolated probe allocates CB55 to hold the two alternating 18 KiB stripe rows because the usual CB3 space is occupied by masks. Full-wave NoC payload to receive is 144 KiB per worker, a 3.41 µs endpoint floor. A reduction from 33 to 10 µs per full gather, as observed previously for dense activations, would save roughly 9 ms across 48 B16 visits.

### Comparing masked and unmasked low products

549454afd5 used eight disjoint classes on the high terms, eight router planes in four partial sums, corrected normalization and SiTU. The comparisons covered visits 0 and 5 of the 2048-token prefix. Each decoder schedule matched the corresponding input-mask reference on lengths 1, 3, 7, 15 and all 128 B16 slabs. Each grouped prefill schedule also matched those bits at 1, 17, 128, 512, 1024 and 2048 rows under direct launch and instrumented traces. Instrumented launches checked every route and scale. No selected set differed from FP32 on either prefix. Relative output error at 2048 rows was 4.918/3.318 ppm for both high-only schedules and 4.895/3.288 ppm for both-term masks.

Times below are µs per visit for visits 0/5. Narrow times are medians over the 128 slabs. The 128 and 2048 columns use the direct prefill launcher.

| Low term | Loads | Batch eight | B16 | 128 | 2048 |
|---|---|---|---:|---:|---:|
| Masked | One | No | 1648/1605 | 4886/5411 | 22494/22722 |
| Masked | One | Yes | 1643/1616 | 4875/5415 | 22470/22694 |
| Masked | Four | No | 1309/1257 | 3984/4372 | 18354/18547 |
| Masked | Four | Yes | 1303/1266 | 3995/4377 | 18350/18546 |
| Separate | One | No | 2289/2217 | 5868/6514 | 27019/27277 |
| Separate | One | Yes | 2287/2217 | 5896/6506 | 27015/27273 |
| Separate | Four | No | 1936/1885 | 4975/5489 | 22837/23018 |
| Separate | Four | Yes | 1937/1887 | 4955/5507 | 22819/23035 |
| First | One | No | 2496/2425 | 5983/6625 | 27910/28182 |
| First | One | Yes | 2489/2408 | 5966/6634 | 27918/28167 |
| First | Four | No | 2226/2165 | 5359/5924 | 25014/25227 |
| First | Four | Yes | 2233/2160 | 5356/5955 | 25044/25244 |

The first-lane variant saves 16 KiB at the cost of about 10% more prefill time than the separate product. In these measurements PACK costs more than the extra matrix step. The 40-page separate prefill ring ran here with worker_l1_size=1368 KiB. Full-graph tests must account for the smaller 1328 KiB allocation and its small L1 partition.

### Folded expert groups on tight L1

38e2df9c00 ran with 1328 KiB of worker L1, 24576 bytes of small L1, eight router planes and four partials, precise SiTU and normalization. Both ordinary and alternating signs across TP weights were checked on visits 0 and 5. Each optimized grouped decoder ran lengths 1/3/7/15 and 128 slabs of 16. All 528 calls matched the corresponding ordinary folded decoder. Both the direct launcher and instrumented prefill traced each of 1/17/128/512/1024/2048 valid rows and matched all four decoder partials bitwise. Every instrumented route record matched and padding was zero.

| Visit | Signed TP | B1 µs | Median B16 µs | 128 µs | 512 µs | 2048 µs | FP32 rel ppm at 2048 |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | No | 104.05 | 886.02 | 3139 | 8551 | 28386 | 2.469 |
| 0 | Yes | 104.52 | 887.11 | 3132 | 8553 | 28403 | 2.469 |
| 5 | No | 104.03 | 856.95 | 3306 | 8296 | 28022 | 2.313 |
| 5 | Yes | 103.88 | 855.51 | 3299 | 8297 | 28002 | 2.313 |

Each high K class now has an independent dot. RVV reduces eight FP32 results in a balanced tree. W2 adds each expert's high and low dot before accumulating the ordered expert contributions. This changes the arithmetic compared with the single-accumulator separate-low path, which measured 4.918/3.318 ppm. Full-model comparisons are needed before changing any defaults. Visit 0 at 2048 rows took 2.00 ms through compact schedule publication, 14.82 ms in gate/up through the activation fence, and about 11.55 ms from the fence through output. This exceeds the 14–18 ms target. The 5.65 ms floor counts only matrix work on the busiest workers.

### Fused diagnostic interface

`INK_MOE_FOLD` requires the dual, early, trimmed two-term expert path with scaled weights, eight high planes, precise SiTU and precise normalization. It removes CACHE, AHEAD and compact push options that belong to other schedules. The precision transition also drops FOLD when it drops PLANES. W13 uses one shared copy per active pair. The narrow path sends folded activations to W2 above batch one. Prefill forces TMXACDO at every prompt length.

The decoder reuses the retired CB31 storage for the two FP32 W13 results in CB62 and retired CB44 router scores for CB53 partials. Both have independent rotation counters. CB60 reuses CB3 as before. No additional L1 allocation was required across 32 checked combinations of tiny heads, paired cache, resident inputs, small controllers and local WO. The 480 dispatched visits include both precision transitions at visit 24, all decode widths, signed TP and packed prompts. The full-model and serving checks remain separate.

### Sharing expanded rows during prefill

The 28.39 ms visit at 2048 rows is dominated by 14.82 ms gate/up and 11.57 ms down times, compared with 3.84 and 1.81 ms matrix floors. Two transfer-worker trials preserve the triple reduction tree, order and existing counters in the other stages.

* The grid option splits each 2304-channel input between nine workers. Each expands eight K tiles and the peers pull the nine stripes into consecutive positions in CB7. Every live stripe uses one 16 KiB slot of the retired router input CB0. The other slot allows a fast peer to advance once before all readers finish. Alternating semaphore 3 and 4 counters work after epoch 3 in place of the earlier high/low read handshake. An arrival for the next step guarantees that the sender completed all reads for this stripe. Each coordinator supplies all nine local users once. At 563 groups per worker the total external reads per consumer are 73.8 MB, or at least 1.71 ms at 32 bytes per cycle.
* The local option copies nine W2 tiles to the retired mask buffer CB60. BRISC then writes diagonal high lanes and dense low terms directly into the zeroed CB56 ring. Triple groups replace the former 36-page dense transfers. This leaves TRISC2 responsible for consuming and reducing the matrix outputs.
* Both paths keep the same tight worker allocation. The lab names are `--fold-schedules grid local both`. Target 16–19 ms per visit on 2048 real rows. A host harness compiled the actual coefficient loops, compared 41,176,512 valid BF16 cells against ordered high classes and dense low rows and tested two independent ring periods. A randomized simulation checked delayed deliveries over 40 independent nine-peer traces. Native builds covered shared router banks, short-column routing, timing and direct launch without record buffers. The initial disabled compile changed register allocation after a source operand moved across the retirement mask load. Restoring its original order recovered the five original streams.

### Paired W13 bursts for folded decode

A full wave reads eight experts at a floor of 62.2 µs per chip, of which 41.5 µs is W13. The paired W13 consumer originally loaded four K tiles each for gate and up into a 16-page ring. At c97e3aa884 the last W13 burst on visit 0 took 55.2 µs at B1 and mean arrivals were about 55 µs at B16. An 8-tile burst per column should cover all eight memory banks and halve the number of read barriers, targeting 3 µs per wave. It keeps 32 BF16 pages, separately addressed as CB56 and CB57. The diagnostic shares both on the same buffer as the rows have disjoint ownership. `FOLD_BURST` halves the barrier count. `FOLD_ROLL` also rotates the issue order by worker while leaving the accumulation order intact. `W2` measures a second independent change, reading two expert down stripes together.

### Direct low-term experiment

The separate low product copies both halves of each input tile into zero-padded slots in the PACK ring, even when every expert uses just one or two token rows. `DIRECT_LOW` keeps the dense product of the original tile in the next destination pair and the eight ordered sparse products in the first destination pair. A short SFPU copy installs the dense lower faces after matmul. Both pairs start from the previous ordered FP32 sum on W2. This keeps the same arithmetic in all valid rows, uses the 32-page prefill and 24-page decoder rings, and avoids both input copies. The trial disables the two-row W2 matmul since the second row's destinations are occupied. It applies only to sparse high weight masks. The nine-pass projection costs at least 92.16 µs per full 72-worker wave and 9.23 ms at 2048 prefill rows on 108 workers. The target at visit 0 is 1.4 ms per decoder B16 visit and 19 ms per 2048-row prefill visit, close to the reduced PACK traffic of the masked-both-term path. No model-level dispatch is enabled.

### Sharing W2 expansion and overlapping scalar loads

The first transfer variant emitted dependent halfword load/store pairs, visible in the BRISC instruction stream. The issue variant schedules eight independent loads before their eight stores. The team's down projection can also assign one source tile to each of nine consumers of the same partition. Each producer forms up to six triples and keeps two blocks alive. The 36 output stripes per partition then exchange four replicated groups of nine. Each group reads in K order while keeping its own W2 matrix weights.

The existing W13 counters are cleared after the last W13 transfer, before global epoch 4. Down sharing then uses the alternating arrival protocol once per 16-token block. It preserves the original signed TP and expert order, and uses the same 24-page CB60 and 72-page CB56. For 2118 W2 products, the busiest consumer receives 34.7 MB over the NoC at a floor of 0.80 ms, with the same 1.81 ms matrix floor. The ideal scalar issue floor for 3-token groups falls from 4.07 ms to 0.45 ms at one scalar load or store per cycle. Target 3–5 ms for W2.

Use `--fold-schedules issue teams` to compare overlapping scalar loads with and without shared W2 inputs, both with shared W13. The additional names early, split and down isolate shared W13, private W2 and shared W2 respectively.

### Folded activation exchange by row

The a20171660a micro traces measured five visits each at B2, B4, B8 and B16 with the 16-worker router, paired gate/up, scaled two-term activations, eight independent high classes and precise SiTU. In addition to the folded control, all four schedules matched each row and route record. Times are median µs per visit over visits 0, 5, 18, 23 and 47.

| Activation path | B2 | B4 | B8 | B16 | B16 gather per wave |
|---|---:|---:|---:|---:|---:|
| Pull each stripe | 211.76 | 318.27 | 503.72 | 855.55 | 32.90 |
| Relay | 176.51 | 259.83 | 416.34 | 715.16 | 13.35 |
| Row multicast | 168.43 | 244.29 | 391.71 | 661.07 | 9.23 |
| Row unicast | 164.46 | 238.48 | 382.75 | 648.27 | 9.83 |

The optional `INK_MOE_ROWSEND` path uses two slots of nine contiguous BF16 tiles. At B16 the row unicast barrier and receive cost 1.63 + 9.83 µs per wave against a receive floor of 3.41 µs. The extrapolation is a 9.95 ms saving across 48 identical visits. Folded visits enable CB55 over 32 retired BF16 tiles in CB22 with no change in memory size. B1 keeps its compact gather. Plain late and middle expert visits retain their previously tested CB3 exchange, since expert masking is then inactive. Host checks covered INK_LIGHT_POST at 24 visits and mixed KV at 30/36/42 with and without retained late masks and plain compact expert visits.

### Removing per-triple address handoffs

The prefill product buffer CB61 spans exactly two FP32 tiles and every triple consumes a pair. In the optional stream diagnostic, UNPACK acknowledges both tiles after observing each complete pack. PACK waits for the next reservation, reads the same two addresses and performs the reduction before writing them again. This removes the tile-address mailbox read on MATH and keeps the output format configured through each gate group and the entire down phase. The final reservation is released with one push and acknowledgement after the last reduction. Only the resident triple layout qualifies.

At 563 gate/up and 2118 down products, a 250-cycle saving on each mailbox round trip would recover 0.50 ms per visit at 2048 rows. Additional gains depend on how much matrix work can run during the previous reduction. The floor of 5.65 ms for the matrix work is unchanged. The suffix `-stream` selects this diagnostic on the folded schedules.

### Timing shared W2 and W13 operands

At 1328 KiB per worker and 24 KiB small buffer reserve, 72e789bd45 tested visits 0 and 5 at 1, 17, 128, 512, 1024 and 2048 rows. Both the recorded and direct launch for each width, visit and schedule reproduced the raw decoder outputs on each TP rank with zero padding. The recorded rows matched all selected indices and route scales. Relative FP32 differences for the complete 2048 rows were 2.469 and 2.313 ppm. The following times are ms per visit on layer 0. W13 and W2 used separate timing traces.

| Schedule | 128 | 512 | 2048 | W13 at 2048 | W2 at 2048 |
|---|---:|---:|---:|---:|---:|
| Private PACK expansion | 3.135 | 8.559 | 28.386 | 14.820 | 11.482 |
| BRISC W2 private | 3.698 | 10.243 | 34.500 | 14.821 | 17.583 |
| BRISC W13 shared | 3.200 | 8.860 | 32.055 | 18.457 | 11.460 |
| Both BRISC paths | 3.765 | 10.508 | 38.181 | 18.395 | 17.588 |
| Both with overlapping loads | 3.014 | 8.283 | 29.723 | 17.559 | 10.106 |
| Both overlapping and W2 shared | 2.546 | 6.858 | 24.712 | 17.347 | 5.021 |

In visit 5 the first and final schedules took 27.995 and 24.722 ms. The disjoint W2 teams cut W2 time to 5.014 ms from 11.511 ms. Retaining private W13 and sharing W2 suggests 21.9 ms at visit 0.

In shared W13 each receiver gets 563 × 144 KiB of expanded tiles or 83.0 MB, with an endpoint floor of 1.92 ms and an independent matrix floor of 3.84 ms. The measured 17.35 ms is consistent with nine nearly collinear peers traversing a shared link. The optional write and cast modes push nine separate copies or one multicast per contiguous rectangle. They send only to the nine coordinates already present in each team's route map. Two independent cumulative counts fence slot availability and write completion. The receiver rotates a new CB57 alias over the retired 144-page CB7 to preserve alignment for partial router rows. The multicast target is 9 ms or lower for W13.

### Parallel local expansion

The solo, duo and trio diagnostics read a private row-major block of high and low activations into a 72-page alias of the retired tilized input. PACK directly expands the first 72, 36 or 24 horizontal tiles. In duo, BRISC expands the remaining 36 tiles into a 4-slot ring over the retired router buffer. In trio, BRISC and NCRISC each write 24 tiles into disjoint halves of the same 3-slot ring. The existing arrival counters let BRISC publish complete intervals to UNPACK and are cleared before the shared down pass.

The scalar path does 288 loads and stores per complete triple and input tile. For 563 products, one data mover handling 36 tiles needs at least 4.32 ms of issue time. Two data movers each handling 24 tiles need at least 2.88 ms concurrently. These estimates omit pointer arithmetic, reads of the weights and row data, group tails and synchronization. The 3.84 ms matrix floor remains, with the same eight K classes and reduction order. Target W13 times are 10 ms for duo and 8 ms for trio, compared with 14.82 ms using only PACK on tilized data.

### Adjacent W2 partials

The down projection's `--fold-w2 1` mode stores the eight high K classes in matrix rows 0, 2, 4, 6, 1, 3, 5, 7. RVV loads two adjacent rows at a time. It forms the same four pairwise sums, two quartet sums and final FP32 sum as before. At 2118 products the 12 face reductions per triple can each avoid four explicit address calculations and four vector loads. The total byte count remains the same.

In `--fold-w2 2`, one remote read of two adjacent activation tiles supplies six tokens. UNPACK issues both rows of the two-by-two block for each of the nine weight tiles in order. The two output pairs are captured in separate two-page rings using the pipelined protocol. The second pair is ignored for blocks whose final group has three or fewer real tokens. Processing 16 rows requires three such groups at the same 1.81 ms W2 matrix floor for 2118 products, plus any padding incurred on shorter groups. The target is 4.3 ms, compared with 5.02 ms using separate 2 KiB activation reads. Both diagnostics are restricted to the shared W2 groups.

### Shared W2 integration

Probe 2c22ddcfa7 included the 16-worker decoder router, one prefill router bank, short-prompt columns and grouped issue. Visits 0 and 5 used real 2048-token prefix states with and without alternating TP signs. All 160 direct and 160 instrumented prefill outputs matched the decoder on all four TP partials with zero padding. All route records matched and there were no expert set changes against FP32. Relative FP32 errors on the full prefix were 2.469 and 2.313 ppm. The table shows median direct launch times in ms across visits and signs.

| Mode | 1 | 17 | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Private triples with stream | 0.190 | 0.901 | 1.618 | 2.818 | 4.813 | 8.200 | 14.739 | 27.959 |
| Private quads | 0.192 | 0.918 | 1.609 | 2.801 | 4.738 | 7.890 | 13.706 | 25.530 |
| Shared inputs and stream | 0.194 | 0.776 | 1.370 | 2.258 | 3.729 | 6.610 | 12.670 | 24.486 |
| Shared W2 and stream | 0.187 | 0.810 | 1.405 | 2.231 | 3.873 | 6.426 | 11.476 | 21.616 |
| Shared W2 | 0.190 | 0.813 | 1.394 | 2.226 | 3.885 | 6.409 | 11.472 | 21.608 |

The pipelined handoff alone was near the measurement spread at 2048 rows. Shared W2 spent 1.484 ms on routing, 0.289 on dispatch, 14.605 on W13 and 5.025 on W2. The independent matrix floor for the two projections remains 5.65 ms on visit 0. Adding `INK_WIDE_FOLD_DOWN` to `INK_MOE_FOLD` enables only W2 sharing and grouped scalar issue. Compact or late visits that discard folded projection masks also drop this option. No default or decoder arithmetic changes.

### Compact activation lines and four-row gates

The high and low activations of a folded slot occupy at most three rows of each face. The optional FOLD_LINE diagnostic in the precision probe combines them into a contiguous 128, 256 or 384 byte message for B1, B2 and larger batches. The last two such messages fit in the unused tail of the routing scratch. At B1 this reduces the command count per full gather from 288 to 72 and keeps the 9 KiB payload. The compact row-unicast variant uses a contiguous nine-stripe destination at each stage and transfers at most 27 KiB per receiver. Its endpoint floor at B4 is 0.64 µs compared with 3.41 µs for nine full tiles per row. The consumer still needs to form the sparse rows before multiplication. Target a B1 saving of 3 µs and a B2–4 saving of 4 µs per full wave.

FOLD_SHORT enables the four-row SiTU for every folded decoder slot and initializes unused scale rows only once. FOLD_GLU additionally applies both input corrections, the gate and up scales, nonlinearity, route weight, down scale and residual split in one callback. It keeps the same rounding points. The native callback contains no stack loads or stores. All 92 checked SFPU sigmoid and tanh operations and operands match the existing four-row gate. Processing two vectors per face instead of eight saves twelve such iterations, or about 0.82 µs of SFPU issue per wave before the combined callback removes additional handoffs. Target 1–3 µs per wave at B2–16. The experiments use no additional CBs and are confined to the precision probe.

### Direct publication and contiguous W2 projections

With FOLD_LINE, a full wave needs at most 72 × 384 bytes per worker. The FOLD_FAN experiment uses alternating 36-page halves of the full 72-page CB47. Each producer unicasts the compact activation to all 72 workers immediately after SiTU. The publication fence proves that every previous wave reservation has completed. This retires all references to the next half before writing starts. The logically full CB advances by 72 pages throughout. No additional storage or zero fills are required.

FOLD_SLOT expands all nine W2 tiles of a compact expert at once. Reserve 12 pages for each slot except the final odd slot, which reserves 24. The three smaller products without FOLD_SLOT each reserve four pages or eight on the final odd slot. Both variants restore the 24-page mask ring to the same boundary on every wave. For a full wave, removing 16 handoffs at 100 cycles each is worth about 1.2 µs before any extra overlap. These options require FOLD_LINE. FOLD_FAN is exclusive to direct activation delivery.

### Interleaving gate and up reads on both NoCs

FOLD_BOTH alternates the ownership of four consecutive K tiles between local data movers. Each burst carries both gate and up tiles for those K indices. The first owner changes with worker parity, distributing the initial requests over all eight DRAM banks. One 72-page rotation on CB48 from NCRISC precedes its ordered W2 stream. BRISC uses the existing 16-page CB51. FOLD_BLEND keeps rows 0 through 2 on BRISC alone and uses alternating owners for the remaining rows.

At eight active slots the three writer rows issued 7.96 MB on BRISC against 23.89 MB on NCRISC. Shared reads change this to 10.62 and 21.23 MB, while blended reads change it to 14.60 and 17.25 MB. The DRAM floor is unchanged at 62.2 µs. The target is a 3–6 µs improvement per full wave on the first-arrival imbalance. No new addresses or buffers are needed. Probe timing includes the last arrival of both streams.

### Folded stage timing

The optional `--fold-clocks` argument measures PACK time in input conversion, W13 issue, capture and balanced reduction, destination restore, activation, W2 setup, issue, capture and scatter. It reuses the 11 counters at offset 720 in the existing per-worker record page, beyond the 696 W13 samples beginning at word 16. The direct fast launch stays uninstrumented. The reported values include time waiting for UNPACK, MATH and the data movers. Three additional counter updates per W2 product at 20 cycles each would add 0.094 ms to the profiled 2048-row visit.

### Cooperative W13 measurements

At 6ca534ccf9, visits 0 and 5, positive and signed TP, all 384 comparisons against the folded decoder produced identical rank partials and expert sets. This covers both direct and instrumented launches at 1328 KiB per worker with 24 KiB reserved. Median direct time per visit in milliseconds follows.

| Variant | 1 | 17 | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Shared W2 | .187 | .811 | 1.392 | 2.227 | 3.872 | 6.398 | 11.470 | 21.599 |
| Local PACK | .195 | .843 | 1.387 | 2.251 | 3.917 | 6.460 | 11.566 | 21.708 |
| PACK and BRISC | .195 | .795 | 1.349 | 2.005 | 3.340 | 5.535 | 9.967 | 18.688 |
| Three processors | .197 | .837 | 1.349 | 2.152 | 3.688 | 6.087 | 10.892 | 20.391 |
| Remote writes | .195 | .776 | 1.363 | 2.256 | 3.587 | 6.438 | 12.176 | 23.996 |
| Multicast | .196 | .809 | 1.424 | 2.405 | 3.820 | 7.024 | 13.911 | 26.843 |

At 2048 rows cooperation brought the measured W13 phase from 14.606 to 11.654 ms and held W2 at 5.044 ms. The visit 0 matrix floors are 3.84 and 1.81 ms. Enabling `INK_WIDE_FOLD_DUO` alongside `INK_WIDE_FOLD_DOWN` and `INK_MOE_FOLD` selects PACK and BRISC for chunks padded to 64 rows or more. Ordered, unmasked and ordinary visits retain their original schedules. The CPU selection check covered 4320 combinations of visit, mixed KV, light post, ordered and batch settings plus launch argument binding for five padded widths.

### Staggering BRISC and PACK work

The original duo emits a 36-tile BRISC batch after PACK has supplied the first 36 tiles of each triple. The probe can publish groups of 12 instead. Five masks assign BRISC the leading 24, 36, 48, alternating or final 36 tiles. All six groups always multiply in increasing K order. Both rings hold a whole number of groups. For every triple, a fully exposed 36-tile suffix costs 72 tile products, or 1.92 ms across 563 triples at 64 cycles each and 1.35 GHz. The 3.84 ms floor is unchanged. The target saving is 0.8 ms per visit at 2048 rows. In the CPU ring check, each of the five choices matched the original slot, diagonal and low address over 220 varying token counts. The experiment adds no buffers and is disabled in every graph.

### Sharing repeated decoder weights

At most three tokens occupy a folded slot. When more choose the same expert, the sorted routing schedule contains consecutive copies. Over the 48 short reference visits, these are useful per-chip DRAM savings at 512 GB/s. A W2 stripe costs 1,327,104 bytes per expert across all workers and a W13 pair costs twice that number.

| Batch | Occupied slots | Unique experts | Shareable W13 pairs | W2 saving µs | W13 saving µs |
|---|---:|---:|---:|---:|---:|
| 4 | 21.17 | 19.77 | 1.25 | 3.62 | 6.50 |
| 16 | 61.79 | 42.68 | 12.52 | 49.54 | 64.88 |

FOLD_KEEP retains nine W2 pages until the last consecutive copy of an expert. This works across waves as well as within them. FOLD_MATES pairs adjacent equal expert rows within each wave. Each side reads half the interleaved gate and up tiles and writes them to its partner one row away in the same verified grid column. The receiving ring aliases CB47. A receiver signals 16 credits after reserving its previous activation buffer. The sender then adds one completion credit for each of nine 16 KiB packets following a write fence. The partner consumes the incoming tiles and local tiles in the original K order. The activation publication barrier separates the last packet and the first activation write. Requiring the whole reservation, the publication barrier and a 72-page rotation avoids overlap across waves. The partner transfer floor per paired worker is 4.6 µs at 32 GB/s. The combined DRAM bound improves by 5.49 ms per 48 visits at B16, before scheduled overlap, peer traffic and start delays.

The host test used the compiled reuse and pairing functions for all equal-neighbor patterns of length 1 through 17, 75,000 random cases through length 128, and short batches 1, 2, 3, 4, 8, 12 and 16 at every visit. It checked W2 FIFO retention through wave boundaries, W13 K order, peer coordinates, and odd tails. Real inputs comprised 146,075 waves, 64,854 peer pairs and 91,468 retained W2 stripes. The options are restricted to the grouped router and ordered ROWSEND in the diagnostic probe.

### Pairing W13 output columns

Each new W13 worker expands eight input tiles and multiplies them into gate and up for two adjacent columns. The four FP32 destinations use identical K order. Column eight has a separate set of single-column workers. Four disjoint groups divide the full block list among 21, 22 or 23 workers per pair, with the remaining 24, 20 or 16 workers assigned to the ninth column. The result always lands in the original nine-stripe stash. One whole weight burst stays on the worker across repeated blocks. A second weight burst occupies CB57 after the router retires. Reducing the input ring from 24 to 16 pages allows both FP32 product and reduction rings to grow from two to four pages with unchanged total L1. Thirteen of the 16 input pages serve as W2 redistribution scratch after the full W13 fence.

The 22-worker paired case shares the input expansion once per pair, about 5/9 of the previous expansion work. Its ideal critical-path W13 matrix floor at 2048 rows is 3.84 × 24 / 22 = 4.19 ms before slot imbalance. Applying the 12/20 single-worker ratio to the previous 14.71 ms solo W13 time suggests about 8.83 ms for that group. Target a 2 ms improvement over the measured 11.65 ms cooperative W13 time. Host tests enumerated all 115 legal multiples of 12 blocks for each setting, checking the worker, column, source interval, local address and exact one-time destination coverage. The probe requires more than 32 live tokens.

### Ordered prefix comparison

The precision probe option `--also-ordered` runs an independent original high-only baseline before each folded visit. The cached activation path, separate activation halves and direct low destination path all compare their raw TP partials, expert IDs, routing weights and batch prefixes bit for bit. The folded sweep retains its own independent baseline. These groups preserve different summation orders and are never treated as interchangeable for the exact checks. No graph dispatch changes.

### Balancing according to tokens and expert changes

For the 2048-token layer 0 prefix, the paired workers using 22 workers per pair run at most 314 triples. The W13 matrix floor is 4.287 ms. The single-column group runs up to 348 triples. For layer 5 the corresponding counts are 311 and 351 with a paired matrix floor of 4.246 ms. The diagnostic work split estimates a unit per slot plus one per triple. Each expert transition adds one more unit above 512 tokens and three at shorter lengths. A local scan splits cumulative cost at the nearest available boundary, leaving at least one slot and at most 116 for each remaining worker. The layer 0 predicted paired maximum falls to 290 triples. The ordinary cooperative projection has a predicted 527 in place of 563, reducing its matrix floor by 0.246 ms. The target is 0.5 ms saved at 2048. Host tests covered slot counts 12 through 1392, all supported worker group widths, both cost rules, constant and random occupancies.

The independent switch `--compare-ordered-low` runs both SEPARATE_LOW and DIRECT_LOW against the same ordered narrow baseline, including signed weights when requested. The probe can select a 4096 or 8192 byte small allocation reserve with the tight 1328 KiB worker layout. These choices are confined to diagnostics.

### W2 issue and capture timings

The 3b11dc806a profile compared both signed and unsigned TP weights on visits 0 and 5. Each direct and recorded launch at 1, 17, 64, 128, 256, 512, 1024 and 2048 rows produced bit-identical rank payloads with zero route changes against the folded decoder. Median times in milliseconds follow. The counter columns describe the recorded run.

| W13 | W2 | 128 | 512 | 2048 | W13 at 2048 | W2 at 2048 |
|---|---|---:|---:|---:|---:|---:|
| Private | Ordinary | 2.234 | 6.407 | 21.601 | 14.624 | 5.008 |
| Private | Adjacent | 2.237 | 6.411 | 21.612 | 14.623 | 5.029 |
| Private | Two triples | 2.347 | 6.651 | 22.239 | 14.817 | 5.657 |
| Cooperative | Ordinary | 2.002 | 5.541 | 18.700 | 11.656 | 5.009 |
| Cooperative | Adjacent | 2.012 | 5.544 | 18.703 | 11.666 | 5.036 |
| Cooperative | Two triples | 2.112 | 5.791 | 19.338 | 11.654 | 5.642 |

The 2048-row PACK counters on the worker with the most total ticks measured 2.848 ms reducing ordinary W2 products, rising to 3.151 ms for adjacent lanes. Other counters include stalls until W13 finishes on all workers. Plain W2 retains its 1.81 ms matrix floor. The two-triple option also computes padded products. Keep both experimental W2 modes in the probe.

### Overlapping W2 capture with the preceding reduction

The ordinary 2048-row measurements leave about 2.16 ms outside the measured 2.85 ms reduction on the busiest PACK worker, subject to variation in the final worker. The matrix floor is 1.81 ms. The optional lagged probe alternates two complete product rings. PACK queues the current result and releases DEST before reducing the preceding pair. A full-ring reservation still waits for the previous UNPACK acknowledgement before PACK touches its data. The last product drains before output publication. All scatters run on the same processor in their original block, token and column order.

The paired-column path carries four pages through both rings, with only two outputs required by W2. The ordinary path uses two pages. A host emulation of the actual queue methods checked all block counts from zero through 480 for each size and verified 1,959,780 column scatters in each case. No extra memory is required. Target 0.6–1.0 ms saved per 2048-token visit.

### Two decoder products per capture

The FOLD_JOIN diagnostic keeps consecutive W2 outputs in separate FP32 destinations until they can be packed as a pair. The last odd product uses only the first result. The optional FOLD_OVERLAP uses the same alternating ring protocol as prefill. CB53 and CB62 are both two-page FP32 buffers. The W13 restore has consumed the last CB62 tile before the down projection starts. Every wave drains its final W2 result before W13 starts again. All three processors obtain one common row table address at the start of each wave. PACK then reads the corresponding row codes directly during reduction.

With eight live slots the original schedule issues eight captures and the new one issues four. Saving even 250 cycles per eliminated acknowledgement would recover 0.74 µs per wave. Target 1–3 µs with the reduction overlap. The matrix floor remains 72 tile products or 3.41 µs per W2 wave. A CPU emulation executed the actual queue and scatter control flow for every occupied slot count 1–128 across 80 random trials each. The direct and delayed paths matched all 1,320,547 expected additions per mode, including the tail and W2 retention controls. Rechecking the shared prefill queue maintained the same 3,919,560 ordered scatters. Disabling the experiments retained the five compiled instruction streams for both shapes.

### Ordered lane-zero control

The ordered comparison now appends FIRST_LOW to SEPARATE_LOW and DIRECT_LOW. The prefill comparison finishes both independent signs and both visits in each form. FIRST_LOW uses the original dense product for all low lanes and K class zero on the upper faces. The subsequent seven masked products keep their original order. It needs 32 prefill pages and permits the original paired W2 dispatch. This variant has an 8.2 ms prefill matrix floor at 2048, compared with 9.23 ms for nine products. All three variants still have to match the ordered decoder bit for bit.

### B1 exchange of nine expanded rows

On the isolated folded probe, `FOLD_ONE` moves the dense low correction from row 24 to row 8 of each W2 activation tile. Its addition still follows the balanced eight-way reduction. W13 keeps its ordinary layout. The compact B1 transfers require one token and a single wave, so each worker may publish into its own slot after the initial fence retires the earlier user of CB47. A pull costs 800 B per stripe, `ONE_SPLIT` reads two 288 B face fragments, and `ONE_SEND` sends 800 B to each consumer before the same publication fence. Inactive activation rows cannot affect any consumed matrix row.

Each receiver needs 57,600 or 41,472 B instead of 147,456 B. At 43.2 GB/s per endpoint the payload bounds are 1.33 or 0.96 µs versus 3.41 µs, excluding requests and congestion. Even an ideal gain of 2.45 µs across 36 folded visits removes only 0.088 ms from a token. A host address sweep with sentinels checked 223,948,800 active BF16 lanes, the reduction order and all 72 worker locations. All five processors compile for all three options, with no change to ordinary folded instruction words. Board timings and exactness remain pending.

### Sharing ordered gate and up inputs

In the decoder probe, ORDER_PAIR reuses the folded four-pair gate/up layout while retaining the original serial K order. The 32-page mask ring holds two slots of 16 pages apiece. The FIRST_LOW layout uses pages 0 and 1 for the two input tiles. DIRECT_LOW instead uses two independent destinations. Every W2 block retains the same stride between mask planes, accessing only the even RHS pages. The probe swaps the 32 and 24-page allocations when ROWSEND is active to keep the original total scratch size.

Per active expert wave this halves W13 mask handoffs from 144 to 72 and removes 144 KiB of input reads and 216 KiB of input writes in FIRST_LOW. An ideal 32-byte/cycle L1 port saves 5.12 µs of writes per wave. The matrix floors stay at 81.92 µs for FIRST_LOW or 92.16 µs for DIRECT_LOW. Target a 15 µs gain per wave plus a separately measured reduction from the existing row exchange. A host address sweep checked both starting slot parities, W13, live tails of one to eight W2 slots and 87,750 alternating sparse weight pages without intermediate clearing. Native compilation retained all five ordinary FIRST_LOW instruction streams. No graph changes are enabled.

The pair probe now uses CB56 for the 32-page mask slots so the 24-page CB60 ring shared with earlier QKV and controller kernels can keep its original rotations. A graph would alias CB56 over retired attention CB22 and put the row buffers over retired CB3. The ring clear still occurs once before the first gate projection. The W2 and gate consumers both advance by 16 pages at a time.

### Sharing expansion in the paired-column schedule

The paired-column probe can split its nine ordered K chunks between PACK and BRISC. Three, four or five chunks go to BRISC. Each uses eight BF16 pages in one of two alternating slots in the retired router-score buffer, CB58 over CB44. The two final BF16 output tiles fit in CB46 over CB42 after selection and dispatch. Releasing the previous activation before posting the next scale bounds the source at two pages. Each K chunk still contributes to both output columns in its original order.

For 290 triples on the longest paired worker of the 2048-token visit, moving four chunks per triple saves about 16 MB of PACK writes, at most 0.37 ms of payload at a 43.2 GB/s port, plus their address calculations and masks. The 3.96 ms W13 matrix floor on this worker does not change. Target 0.5–1.0 ms for reductions in work and handoff stalls. A host sweep covered 1–116 blocks, partial and padded triples, every chunk mask and 11,959,488 input pages. The physical CB sizes match the pre-existing paired schedule. All five instruction streams for that schedule also remain unchanged. The cooperative modes apply only with `--fold-schedules` names such as `columns20-four-work`.

### Ordered and folded decoder comparison

Job bd25aaca5c checked visits 0, 5, 18, 23 and 47 on each width and schedule below. Every output bit, router ID and scale agreed with the corresponding independent ordered or folded baseline on every rank. Repeated batch prefixes matched bit for bit. The 100 ordered and 450 folded launches had maximum relative errors against FP32 of 8.08 and 3.46 ppm respectively. The table gives median µs per expert stage. PAIR throughout the lower section means the folded gate pair. ACT means the common expanded activation with row sends.

| Order | Schedule | 1 | 2 | 4 | 8 | 16 |
|---|---|---:|---:|---:|---:|---:|
| Ordered | Original | 698.8 | 1326.2 | 1993.4 | 2732.9 | 4057.7 |
| Ordered | Cached | 122.0 | 945.5 | 1433.4 | 1981.0 | 2948.0 |
| Ordered | Separate | 266.1 | 546.7 | 817.3 | 1119.8 | 1653.6 |
| Ordered | Direct | 174.2 | 378.8 | 554.4 | 762.7 | 1130.3 |
| Folded | Original | 142.0 | 271.9 | 395.9 | 639.3 | 1097.1 |
| Folded | PAIR | 102.7 | 243.3 | 360.4 | 587.2 | 1057.4 |
| Folded | ACT | 93.5 | 163.3 | 236.5 | 380.9 | 648.6 |
| Folded | ACT W2 | 96.7 | 166.3 | 246.2 | 393.4 | 673.4 |
| Folded | ACT burst and roll | 99.1 | 165.2 | 241.0 | 383.5 | 648.1 |
| Folded | ACT both | 94.7 | 149.4 | 223.8 | 359.3 | 636.8 |
| Folded | ACT both blended | 109.7 | 188.4 | 281.6 | 453.5 | 791.1 |
| Folded | PAIR short GLU | 101.8 | 234.8 | 348.6 | 579.5 | 1025.7 |
| Folded | ACT short GLU | 92.7 | 158.7 | 233.4 | 371.9 | 633.0 |
| Folded | ACT both blended short GLU | 107.2 | 185.0 | 275.2 | 441.9 | 770.9 |
| Folded | Line | 98.7 | 176.7 | 267.8 | 445.1 | 779.9 |
| Folded | Line slot short GLU | 97.6 | 170.7 | 258.9 | 428.2 | 746.5 |
| Folded | Line slot short GLU fan | 95.8 | 170.3 | 259.5 | 432.9 | 756.7 |
| Folded | Line slot short GLU row | 96.2 | 168.7 | 256.2 | 424.0 | 739.8 |
| Folded | Both line slot short GLU fan | 96.3 | 154.5 | 241.0 | 397.8 | 719.2 |
| Folded | ACT keep | 93.6 | 163.5 | 238.0 | 381.7 | 648.0 |
| Folded | ACT mates | 93.7 | 164.2 | 235.7 | 373.4 | 619.1 |
| Folded | ACT keep mates | 94.1 | 163.9 | 235.8 | 368.6 | 604.9 |

Across 12 ordered and 24 folded visits, the two independent median improvements at B16 would save 7.33 ms before end-to-end overhead and interactions. Only the isolated stages have been measured. B1 keeps its cached ordered route. The folded B2–8 path benefited most from both local readers. At B16, reuse across repeated experts was more valuable.

The decoder probe now accepts `--signed-down` to measure the odd-rank sign convention before comparing to the independent baselines. `--also-pairs` extends `--also-ordered` with row transfers and first or direct low terms on interleaved W13. The multiply count and read floor remain unchanged. The direct decoder measured 26.8–38.2 µs of activation exchange per wave on two B16 visits in bd25aaca5c. Prior row sends took about 10 µs for the same full payload. Target an additional 15–25 µs per wave before any W13 gain.

### Ordered cache pairs at batch one

The optional `--also-cache` extension to `--also-ordered` compares two activation-mask changes on the original B1 precision path. CACHE_PAIR shares each input between the gate and up columns with 72 expansions instead of 144. CACHE_LINE packs four 32-byte activation rows in order before each transfer into its usual 2048-byte slot. The eight-way mask consumes those compact rows in place and copies the low row once. It supports the early prefix push and independent pull protocols. These controls require exactly one row, the cached high planes and ordinary low terms.

The W13 and W2 matrix floors are 54.61 and 27.31 µs. In bd25aaca5c visit 0 the cached W13 including SiTU took 65.59 µs and activation exchange took 8.42 µs. Compact transfer uses the same 9 KiB payload per receiver and reduces request count from 288 to 72. Target 4 µs from sharing and 4 µs from compact transfer or overlap. The host packet sweep checked each live face row across the pull, push and split prefix orders, with no changes to the ordinary native instruction streams.

### Direct low products on the ordered prefix

The optional INK_ORDERED_DIRECT flag requires one existing INK_ORDERED_EXPERTS boundary. B1 retains the single-token cached path. Widths 2–16 use a second pair of destinations to evaluate the low term, then install its two faces without changing lane order. Ordered prefill also uses direct low products, requiring 32 instead of 40 mask pages. The marker disappears from every later visit. Existing compact and late expert policies are unaffected.

The host checks exercised 13,440 schedule combinations and 8,232 B2/B4 QKV combinations including packed prompts and the optional compact face layout. No change occurred in any other flag, and the host bound the prefill launch arguments. The unsigned narrow reference at bd25aaca5c and both TP sign conventions on visit 0 at 67a733cc38 matched the ordered raw rank payloads exactly. Integrated checks still belong to the full graph.

### Signed ordered projection measurements

Job 67a733cc38 compared the three corrections on both signs at visits 0 and 5 with a 1328 KiB worker and 4096-byte small reserve. In every case the decoder lengths 1, 3, 7, 15 and all 128 slabs of 16 over the 2048-token prefix matched the original ordered decoder, including every FP32 bit of all four rank partials. Both direct and recorded prefill launches matched those same rank payloads at each prompt length. All 144 prefill checks passed, with zero route changes. Values are medians over the four input and sign combinations. The B16 column uses the decoder median over each 128-slab run.

| Ordered low product | B16 decoder ms | 1 | 17 | 64 | 128 | 512 | 2048 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Separate | 1.888 | .397 | 1.925 | 3.172 | 4.795 | 8.250 | 22.755 |
| Direct | 1.272 | .334 | 1.533 | 2.529 | 3.811 | 6.661 | 18.660 |
| First | 2.184 | .416 | 2.070 | 3.403 | 5.156 | 8.944 | 24.926 |

At 2048 tokens the recorded W13 and W2 phases dropped from 12.424 and 8.234 ms to 9.469 and 6.542 ms respectively. The unchanged 9.23 ms matrix floor includes both. Grouping the first high lane with the low term lowered the operation count but added masked activation stores. Its W13 and W2 phases took 13.613 and 9.416 ms. Retain only direct for the optional prefix optimization.

The median direct reduction per eight-expert wave in bd25aaca5c was 83.88/86.75/88.64/87.62 µs at B2/4/8/16. Using each short-reference route set to count waves and averaging across complete slabs, six ordered visits predict 1.01/1.72/2.68/3.83 ms saved per decoder step. Twelve predict 2.01/3.11/4.64/6.46 ms. These are isolated-stage projections only.

### Signed decoder validation

Job 903cee81fd negated W2 on the odd ranks and subtracted their contributions at reduction. It ran the independent ordered baseline, separate correction tiles, and direct correction products over the same short-reference prefixes at visits 0, 5, 18, 23 and 47. All 60 launches matched the corresponding raw rank partials, expert IDs and scale records bit for bit, including common prefixes across batch widths. The peak FP32 relative error after signed reduction was 6.65 ppm.

| Projection stage, median µs | B2 | B4 | B8 | B16 |
|---|---:|---:|---:|---:|
| Separate | 545.1 | 821.3 | 1117.2 | 1657.9 |
| Direct | 371.1 | 549.6 | 762.1 | 1122.7 |

Post-LTO isolated decoder expert text summed over five processors measured 43,104 B for separate corrections, 43,496 B for direct and 43,180 B for folded pairs. Direct left both DM sizes unchanged. The UNPACK, MATH and PACK deltas were −228, +2516 and −1896 B. These are static estimates with the grouped router, four signed router sums and eight planes. Integrated kernel config size still depends on full-program linking, arguments and alignment.

### Selecting the folded schedule by physical prompt width

Job a7a29ce2fe used both signed and unsigned W2 on the 2048-token prefixes for visits 0 and 5, the tight 1328 KiB layout, a 4096 B small reservation and one bank of router replicas. For all seven schedules and six lengths the direct and recorded launches matched every FP32 rank bit from the independent folded decoder. All records matched the router IDs and weights of that same decoder. The largest observed relative error versus the FP32 visit was 2.469 ppm, with zero expert-set changes.

Median times in ms across both signs and visits. The last three columns use recorded stages for 2048 tokens, with the first including routing, dispatch and the compact metadata copy.

| Schedule | 64 | 128 | 256 | 512 | 1024 | 2048 | Dispatch | W13 | W2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| duo | 1.345 | 2.000 | 3.348 | 5.542 | 9.965 | 18.680 | 1.749 | 11.652 | 5.009 |
| duo-work | 1.323 | 1.906 | 2.975 | 5.169 | 9.421 | 18.100 | 1.818 | 11.035 | 5.060 |
| lead-work | 1.338 | 1.956 | 3.032 | 5.244 | 9.535 | 18.300 | 1.816 | 11.215 | 5.064 |
| columns20-work | 1.507 | 2.121 | 2.835 | 4.628 | 8.351 | 15.809 | 1.819 | 8.684 | 5.018 |
| duo-work-lag | 1.324 | 1.905 | 2.979 | 5.165 | 9.419 | 18.109 | 1.819 | 11.043 | 5.053 |
| lead-work-lag | 1.336 | 1.959 | 3.022 | 5.235 | 9.525 | 18.290 | 1.817 | 11.222 | 5.060 |
| columns20-four-work-lag | 1.363 | 1.910 | 2.468 | 3.880 | 6.986 | 13.251 | 1.814 | 6.033 | 5.057 |

The optional INK_WIDE_FOLD_TUNE flag requires INK_WIDE_FOLD_DUO. It selects duo-work at 128 tokens and columns20-four-work-lag at 256, 512, 1024 and 2048 tokens. Other trace lengths retain their existing schedule. At 64 tokens the balanced control helped visit 0 but slowed visit 5 by about 2%. The visit filter removes this flag for the ordered expert prefix and for all ordinary expert suffixes. The graph chooses by padded trace width, independently of tokens and page tables.

The long case uses 22 workers per pair of W13 stripes and 20 for the final stripe. Each worker balances triples with cold weight reads and sends chunks 0, 2, 4 and 6 of nine to BRISC for input expansion. The matrix floor on the longest paired worker is 3.96 ms at visit 0. The ordinary W2 floor stays at 1.81 ms. The lagged W2 capture on the unpaired control made little difference. In the selected paired measurement lag and BRISC assistance changed together, so this comparison does not isolate their contributions.

Compared with the existing DUO control, 5.429 ms per 2048-token visit projects 2.61 s saved over 30 folded visits at 32K. At 128 tokens the matching projection is 2.82 ms. These estimates exclude changes in other visits and launch overhead. Whole-graph testing remains separate.
