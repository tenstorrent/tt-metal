# DSA inside a decode program

- 2026-12-18 01:20 UTC. Design and source study estimated 0.06 h, elapsed 0.05 h. The DeepSeek B1 decoder keeps roles on disjoint workers, the GPT-OSS row attention carries FP32 scores with BF16 probabilities and TP-local partials. The reference uses one shared K and V, four of 16 Q heads here, and replicated 4-head index scores. Select the entire causal prefix up to 2048 tokens.
- 01:23 UTC. Dense-prefix DSA fragment and golden test estimated 1.2 h. Floor on one chip at 1350 MHz, BF16 caches. KV bytes 1024 × min(context,2048), up to 4.096 µs at 512 GB/s. HiFi4 QK and PV cost 16 full tile matmuls on each of 64 workers at 2048, 0.759 µs. Eight reducers each do 8 tile matmuls for the final sum, 0.379 µs. The conventional roofline excludes softmax, tilize and synchronization. The cache-write leader waits for QKV and index projections on (0,1), writes through to the two caches, and releases all workers. Each worker reads 32 KV rows, tilizes and computes QK. Four workers normalize 2048 logits each. All workers then compute local PV and scatter into eight reducers, each combining 64 partials for one 32-column output and handing that slice back to (0,1). Shared layouts on all cores keep CB addresses identical. This avoids at least two additional dispatches, about 10 µs measured from the parent probe, and DRAM intermediates.
- Sparse extension estimate 1.8 h. Additional indexer read 256 × context, 2.048 / 16.384 / 524.288 µs at 4K / 32K / 1M. HiFi4 32K cost 16 × 4 tile matmuls per worker, 3.034 µs. Overlap reads of existing index keys with projections where bandwidth permits. No need to normalize the four mixing weights by a common positive constant for ranking. Preserve absolute positions and map to physical pages only for loads and stores.

Dense-prefix result (01:27 UTC, 0.083 h elapsed). f599d97db1 on layer 5 passed positions 0, 17, 32, 235, 511 and a shuffled six-user batch including inactive -1. Single-user 38.510–40.287 µs standalone including the handshake and dispatch, six-user trace 124.564 µs. Worst relative error on merged heads 0.00467, after projecting against fp32 layer output 0.00825. All four ranks matched both complete caches and repeated traces exactly. At 511 prior tokens, KV read floor 1.022 µs. Further work should target the non-DRAM time.

Sparse work started 01:28 UTC. Above 2048 tokens, 64 contiguous score stripes are balanced to within one 32-token tile. Stream BF16 index keys as rows for FPU dot products, combine four heads on SFPU in FP32, and form the first radix histogram concurrently on BRISC. Select from 64 bins per iteration via a row/column/row sum on a logical 8×8 grid. Further passes process only the cutoff bin. Resolve exact ties by earliest absolute position. No gather to a single ranking worker or DRAM round trip. With 32K inputs this avoids at least 128 KiB of one-way FP32 traffic into a single L1 endpoint and a serial scan of 32768 scores. A design with one serial instruction per score would take at least 24.27 µs just for the scan.

Sparse result (01:36 UTC, 0.133 h elapsed). The initial 923e0f38e9 matched only 1,007 selected positions out of 2,048 at 4096. CPU simulation also found a race in the vertical histogram. 19053e563d alternated the inbox and semaphore to pass 192 simulated cases through 1,048,577 entries, and confirmed the discrepancy occurred before the sort. Odd columns retained their unmixed head-0 dot product. b7a51ff9b4 iterated both SFPU registers for every group of four tile rows and passed 2048/4096/32768 standalone in 59.639/64.463/140.238 µs. Within the BF16 projection test, 2048/2047/2048 exact index matches, worst relative output error 0.00479. In a separate diagnostic run the two larger cases matched all 2048 and the device scores selected exactly the same stable top-k as CPU sorting those scores. At 32K the standalone gap including dispatch and handshake is 119.758 µs over pure DRAM. Mixed dense, inactive and all-tied sparse rows passed with stable earliest-position tie resolution. These are extended synthetic caches after position 511, not full-model long-context metrics.

Prefill estimate 1.8 h starting 01:38 UTC. Row-major projection input and output make an independent program practical. Releasing the decode projection workers gives 110 attention workers. Keep cache insertion, indexer and attention in one dispatch. Each core processes two adjacent queries, reusing one index-key read for both. At 32K average prefix, indexer bytes per query 2,097,152 (4.096 µs) and KV up to 2,097,152 (4.096 µs). Avoid a second index-key read, worth 4.096 µs in the average 32K DRAM floor. At HiFi4 the FPU cost is 512 × 4 / 2 + 64 × 16 full tile products on average, 0.883 µs per query at 1350 MHz and 110 workers. A 16 µs/layer/token target allows 2.376 million cycles per worker per token. L1 holds one bounded stripe of candidate scores and positions, 2048 previous winners across stripes, QK logits, unnormalized probabilities and one group of V tiles. BRISC selects while NCRISC reads paged index keys. Whole cache rows stay in DRAM.
01:44 UTC. Profiling estimate 0.10 h, no intended speed change. Measure writer cycles spent consuming index scores, selecting and distributing IDs, waiting for SDPA and packing the output. Treat a measurement on one pair per core as a latency sample. Compare whole-step time on longer chunks separately.

acbd541fd7a (01:46, 0.14 h elapsed including queue). Tested at 128 rows with starts 0/2027/4096/32768, times 2.723/13.426/19.479/71.721 µs per query including debug index writes. Exact cache and deterministic replay, at least 2046/2048 matching index positions in checked cases. The bounded local selection algorithm also matched 100 CPU stable-sort test cases through length 1,048,577.
b010dc9a4b (01:47, 0.05 h elapsed). At 440 rows and starts 4096/16384/32768 measured 14.794/30.611/48.766 µs per query. At 16K, median per-core times were 661 µs waiting on and consuming scores, 1242 µs selecting, 15 µs delivering positions and 332 µs for attention. The slowest worker spent 1659 µs in attention, suggesting uneven load on the NoC.
01:45 UTC. First selector change estimate 0.3 h. Two current scans of every key for the first digit read 3 × 32-bit words per score after scores are produced. Build the histogram while the score producer runs and start with a 256-bin signed exponent/mantissa mapping to shorten the next pass. Save at least one read and histogram-update loop per score from the serial selection stage (minimum 3 × 16384 issue cycles per query at 16K mean prefix, 0.33 µs/query across 110 workers). Retain exact all-bits fallback on out-of-range cutoffs.

24babdb8e3 elapsed 0.07 h. Median 32K selection dropped from 2414 to 1127 µs per query per core, but the slowest score stream increased from 2384 to 6759 µs. Total 14.153/31.479/48.768 µs per query at 4K/16K/32K. Retain temporarily to test load balancing. The new initial histogram matched stable CPU selection on 100 synthetic cases.
01:50 UTC. Split index and KV reads between NoCs, estimate 0.12 h. At 32K the 1.49 ms median and 6.76 ms maximum score stream leave as much as 5.27 ms per core per query on the critical path. Assign two thirds of workers to NOC1 and the rest to NOC0 to target a 10 µs/query reduction in measured time across 110 cores.

640ecaf4f4e (0.04 h elapsed) reduced the maximum 32K score stream to 2250 µs and measured 11.744/23.118/35.521 µs per query at 4K/16K/32K. The same split NoCs with 54 workers, leaving room for projection fusion, took 17.031/37.382/63.313 µs per query at 0082d07c368. This 5.3–27.8 µs per query cost far exceeds two additional dispatches amortized over 440 rows. Split prefill into projection input, sparse attention and projection output programs while sharing the row-major projection buffers. Both worker-count measurements include debug index output.
01:54 UTC. Four-query reuse and 11-bit first histogram estimated 0.22 h. Each SFPU register pair already computes four rows, of which only two are live. Filling the other rows cuts 2.048 µs/query from average 32K index-key traffic, halves dot product work, and gives a 4K/16K/32K opportunity of 1/4/8 µs per query given the profiled score-stream times. The first digit is now eleven exact bits of the ordered key. This removes exponent clamping branches in the per-key loops at the cost of 8 KiB per query in histogram scratch. At 110 workers and 440 rows, compare two and four rows per group.

0e51e6b0f0c (0.08 h elapsed) passed with four-query score reuse and measured 11.679/19.819/32.557 µs per query at 4K/16K/32K. Compared to 640ecaf4f4e the 16K median score stream fell to 596 µs per query per core while attention increased to 591 µs and selection increased to 652 µs.
01:58 UTC. Compact stable selection estimated 0.3 h. In a 32K prefix the four-query selector would perform four 8K reductions per query, copying 2048 key/index pairs four times. Keep position implicit in one 32-bit key per score, carry explicit IDs for the 2048 previous winners only, alias index scratch with the idle attention score CB, and use 24K stripes for four queries. This saves 128 KiB per query of scalar stores to L1 plus 3 × 4096 carry copies through a 24K prefix and avoids 2 of 3 full selection rounds there. Opportunity at 16K is the profiled 5.36 µs/query selection stage across 110 workers, targeting 2–3 µs reduction.

6a8dd036b4c (0.06 h elapsed) passed the 200-case CPU selector simulation and device tests at 4096/16384/24574/32768 with four queries in 10.024/15.761/21.854/26.136 µs per query. At 16K selection fell from 652 to 295 µs per core and ID delivery to <1 µs, giving an overall reduction of 4.058 µs per query. Two queries increased the 4K/16K/32K times to 10.900/20.560/33.328 µs. Keep four queries on long chunks.
02:01 UTC. Index-key read coalescing and unrolled score ingest estimated 0.15 h. With 8 DRAM banks and pages of 32 contiguous tokens, read four 256-byte index-key rows from a bank in one packet. On a 16K prefix this cuts the packet count from 4096 to 1024 per query. At four query rows, index reads have a 2.05 µs floor, the median 0e51e6b0f0c stream cost 5.42 µs/query across 110 cores. Recover chronological order on the writer while unrolling the hot loop by eight and keeping the final partial page on individual reads. Target 1.5 µs per query.

Sustained 3520-row runs at fd1742b381a (same kernel as 6a8dd036b4c) took 5.508/14.046/20.370 µs per query with prefix lengths 0/16384/28672, including diagnostic index writes.

02:03 UTC. Projection integration check estimated 0.16 h. The shared decode layout projects 3072 to 2304 and 1024 to 3072 with 24 FPU workers. At HiFi4 the two projections cost 312 tile products per query or 0.134 µs across 110 cores, 0.616 µs on the 24 projection cores. Weight bytes per 128 rows total 20,447,232, 0.312 µs/query at peak DRAM rate. Check the full pair against the saved attention update before adding the residual.

ca10b2e98dd (coalesced keys 0.10 h elapsed including queue, integrated test 0.07 h elapsed). 440 rows at 4K/16K/24574/32K measured 9.549/14.518/19.555/22.604 µs per query. Median score-stream time at 16K fell to 412 µs per core. Layers 5 and 64 at offset 17 and sizes 1/128/257 matched the saved attention update with PCC ≥0.99995 and relative L2 ≤0.00998, including both projections, normalized key and query inputs, cache writes, paged gathers and full output projection sum. The three programs took 0.906–0.991 ms for 128 rows and 1.627–1.641 ms for 257 rows. These measurements exclude the residual and cross-device sum.

02:07 UTC. TP4 sharing prototype estimate 0.65 h. Assign four of sixteen adjacent queries to each rank, then publish the selected IDs to identical workers on the ring. At 16K, the 412+295 µs per-worker score stream and selection combined across 110 workers give 6.43 µs per query. Computing once per four ranks can save 4.82 µs/query before transfer and synchronization. IDs cost 8192 bytes/query, or 6144 bytes per rank received. At the 32-byte/cycle L1 ingress rate, one service core would need at least 0.14 µs/query. A single sender streaming 4096 bytes/query in two directions at 7 GB/s effective link rate would take 0.59 µs/query. Target 3 µs per query net at 16K and 7 µs at 32K. Use one program, one remote-ready semaphore and two program semaphores on the sender and workers, keeping the existing replicated mode as control.
02:11 UTC. Batched normalization adaptation estimated 0.16 h. Keep the existing 64 attention workers, 24 projection workers and two index normalization helpers, sharing row buffers with the boundary on 2/4/8/16-row programs. The 24 KiB parameter read is once per invocation (0.048 µs minimum) while per-row L1 traffic of 6144 bytes each way per helper has a 0.284 µs floor at 32 bytes/cycle and 1350 MHz. Preserve full FP32 moment reductions and the batch-one semaphore contract.

The 3520-row coalesced follow-up 76460131a3c at prefixes 0/16384/28672 took 5.302/12.111/17.458 µs per query (savings 0.206/1.936/2.913 relative to fd1742b381a).
02:12 UTC. Wide residual integration check estimated 0.10 h. Reuse the projection-pair harness and verify every rank against saved normalized inputs, updates, residual outputs and untouched cache slots. Expect no speed change to the kernel.
02:13 UTC. BFP8_B KV variant for the one-million-token arena estimated 0.7 h. Eight DSA layers storing 1,048,576 rows each need 10 GiB per chip with 1024 bytes K/V and 256 bytes index key per row. The measured 6.68 GiB free after weights fits 544-byte K/V and unchanged 256-byte index keys (6.25 GiB). Store each pair of K/V rows as one native 1088-byte BFP8_B tile, with independent 32-byte exponent and 512-byte data regions per row. Hardware pack/unpack stays inside each program. Reading two pieces per selected row and refetching shared exponents costs 576 bytes/row for decode and 640 bytes/row over two prefill passes. The 2048-row decode DRAM floor drops from 4.096 to 2.304 µs. This is a capacity experiment. Keep BF16 by default and compare to the same FP32 checks.

BFP8_B CPU sensitivity (02:18 UTC, 0.02 h). All eight 512-row layer goldens using BF16 query inputs and BF16-rounded attention heads. Recompute with FP32 softmax and either BF16 KV or emulated round-to-nearest-even BFP8_B KV. Projected attention relative error ranged 0.00315–0.00409 with BF16 and 0.00818–0.00903 with BFP8_B, worst compressed row 0.01704.

02:18 UTC. Bound sender traffic while checking fabric stability, estimate 0.10 h. Four workers × four rows × 8192 bytes give a maximum of 128 KiB in a window. A barrier per window at even 10 µs would add 27 × 10 µs over 1728 rows or 0.156 µs per query. Accumulate notifications monotonically so an early next-window increment cannot be erased by reset.

544ad2dd0d4 (0.16 h elapsed) passed fused batched layer 5 at batch two in 173.513 µs and sixteen in 787.403 µs. df0304bd38c and 3e7dc92f037 failed the compressed cache byte check, although the decode projected relative error was ≤0.02279. The default packer rounds the 7-bit magnitude before another rounding at the shared exponent. CPU emulation reproduced all 300 bitwise word differences and maximum absolute/relative discrepancies. Request the precise packer mode. Estimate 0.10 h to check it. 3e7dc92f037 failed host runtime argument setup for 16 active fabric workers. Give each NoC group only its own runtime arguments. Estimate 0.05 h.
02:23 UTC. Decode index pagination and high digit estimate 0.25 h. The 4K to 32K standalone latency increased by 75.775 µs at b7a51ff9b4. Coalescing four index rows into one read reduces requests at 32K from 32768 to 8192, saving up to 14.22 µs at 50 issue cycles × 384 fewer requests per worker and 1350 MHz (14.22 µs issue time). At the 94th percentile on the eight short layer goldens, index scores ranged from 9.77 to 173.29. Begin ranking with sign and a 5-bit window of the exponent plus two mantissa bits covering approximately 2.5 through 448 before refining the 21 remaining bits. Fall back to full-width ranking if the cutoff is outside that interval. Skipping one pass over 512 values at 20 cycles each saves 7.59 µs per worker at 32K. Combined target 20 µs at 32K.

02:26 UTC. Dynamic prefill row count estimate 0.18 h. Keep projection buckets at their fixed padded lengths. DSA should read a single metadata tensor containing the absolute start and count, write only real cache rows, then zero the padded attention outputs. The extra stores cost at most 2048 bytes per padded row (0.004 µs peak DRAM). The rank-sharing variant keeps sender and receiver iteration counts fixed, with no cache insertion or attention for inactive positions.

2ed8e1238ac (wide 0.27 h elapsed) passed complete DSA prefill layers 5 and 64 with start 17 for 1/128 rows. Maximum normalized input/update/residual relative L2 0.00307/0.01442/0.00435 across all ranks. Full 128-row path took 0.842 and 0.733 ms respectively.
The precise packer test 2ed8e1238ac (0.11 h elapsed) reduced projected relative error to ≤0.01587 and left exactly 167 mismatched words, now from ties alone. The Blackhole ISA packer rounds halfway cases away from zero, unlike the host implementation, as documented in tests/tt_metal/tt_metal/llk/test_hadamard_compute.cpp. The CPU ties-away simulation reproduced the 167 count, maximum absolute difference 16842752 at [4703,237] and relative maximum 0.0995321. Keep the precise packer and compare every cache word to this hardware-format oracle.

315204842d8 passed all four checks. Dynamic prefill (0.12 h elapsed) ran traces at 32 and 128 rows, shuffled pages and changing lanes on layers 5 and 64. Precise BFP8_B (0.34 h elapsed) matched every cache word at mixed positions 0/17/inactive/511/4096 and took 163.318 µs. Compressed prefill also passed with 127 active and one padded row at prefixes 0/2027/4096. The TP4 sharing prototype (0.43 h elapsed) passed the 128-row check at prefix 4096 with 25.466 µs/query. It remains disabled while testing sustained throughput at longer prefixes.

91b94720126 (0.23 h elapsed) measured 64.297/135.446 µs on the original decode path at 4K/32K. Coalesced index reads reduced this to 62.163/96.110 µs, and the high-digit window variant to 57.894/94.630 µs. All six results matched all 2048 indices.
02:35 UTC. Prefill L1 reduction estimated 0.16 h. At maximum table width (128 KiB) and four queries, recycle disjoint cache and attention workspaces, splitting radix scratch between the idle 256 KiB QK score and 128 KiB probability allocations. Reuse scores for 128 KiB value tiles after softmax. Reduce the 24K stripe to 14K for four queries. A 16K prefix now needs two reductions instead of one, with an extra pass over 2048 candidates per query (0.55 µs at 40 cycles each across 110 workers) and another 2048 winner copies. Target 778 KiB with BF16, 791.56 KiB with BFP8_B, at most 823.56 KiB with TP4 sharing.

The non-sharing compressed path retains the second eight-tile input buffer, bringing the peak to 800.0625 KiB. At table widths above 64 KiB the sharing path uses at most two queries per rank to keep the four-rank ID allocation within 64 KiB. All figures include static circular buffers and exclude the separately allocated semaphore region.

3fa0393ee2d (0.11 h elapsed) passed the 128-row dynamic replay and cache guards at table width 32768. CPU simulation matched 770 stable-sort cases, including all three query counts and both packed and plain index input layouts.

02:40 UTC. Decode prefetch estimated 0.35 h including fused harness. One 32K B1 sweep has 8,388,608 bytes of index keys and 16.384 µs minimum read time. Per worker, all 512 prior rows fit in 128 KiB, so stream them before the projection-ready semaphore, alongside the 26.16 µs minimum for input weights. The combined read floor exceeds the projection-only floor, so savings are bounded by independent startup, compute stalls and the gap between projection runtime and projection traffic floor. Windowed decode increases by 36.736 µs from 4K to 32K, of which 14.336 µs are minimum extra DRAM time. Target 10 µs on a full DSA mixer with B1 at 32K. For a 1M sweep the minimum is 524.288 µs, with 512 score tiles to produce per worker. Group four tiles per read barrier in the long tail to reduce synchronization cost. At 0.5 µs per read turnaround and 384 fewer barriers the potential gain is 192 µs.

3fa0393ee2d passed 440 prefill rows at prefixes 4096/14334/16384/32768 in 9.861/15.736/16.654/25.232 µs/query with the smaller static buffers. Compressed prefill also passed with 127 live rows in a 128-row launch at 3f10836a231.

4ee0b4c78e4 prefetch trial (0.07 h elapsed) passed exact fused residual equality at layer 5 with 511/4096/32768/1048575 prior tokens. Windowed decode took 115.294/140.960/178.807/1371.813 µs, prefetch took 116.360/136.870/200.035/1497.819 µs. Despite saving one short-context read round trip, the long-context regressions outweigh the gain. Drop prefetch. Windowed decode matched all 2048 selected IDs in both mixed all-ties batch and compressed 1M checks, including exact cache readback. The 1M standalone stage took 1312.872 µs with projected relative L2 0.007704. Enable packed index-key reads and windowed first digit for blocks divisible by 32. Positions beyond 511 use synthetic continuation keys.

02:44 UTC. Decode dual NoC estimate 0.12 h. A 1,048,576-row sweep at 3f10836a231 took 1312.872 µs standalone BFP8_B with packed index reads and windowing, against a 524.288 µs minimum index-key traffic time. Fused 32K prefetch at 4ee0b4c78e4 increased latency 178.807 to 200.035 µs. Keep prefetch disabled. Balance 32-row reads across both NoCs as in prefill, no frontloaded reads, and compare with four-page read groups at 1M and 32K. Before the attention tail, the 32K windowed path has 36.736 µs above 4K with 14.336 µs extra DRAM. Aim to save 7 µs at 32K and 200 µs at 1M.

f3dcfe13a5 dual NoC trial (0.07 h elapsed). Full layer decode at 511/4096/32768/1048575 took 115.360/139.606/179.651/1372.279 µs on the original NoC versus 94.438/120.971/166.077/1530.598 µs using both, with exact agreement. Use both on contexts supporting at most 65536 tokens, retaining single NoC for the 1M arena. On 1728 prefill rows, rank sharing at 6250766328 took 10.153/12.496 µs per query at 16K/32K, versus 14.654/21.959 on the local path at f3dcfe13a5. Both tests use 108 workers and include debug index transfers.

02:46 UTC. Four user groups for B16 estimate 0.6 h. Existing full layer at 511 takes 787.403 µs for sixteen users against 173.513 for two, or 43.85 µs extra per user. At 32K each extra user requires at least 20.48 µs for BF16 KV and index reads, while the standalone windowed B1 layer component takes 94.63 µs. Run four groups of sixteen workers, each computing four adjacent logical stripes per worker and emitting the same 64 partial PV products as B1. Preserve B1 stable order of the selected IDs and the floating-point reduction order. At best 4x faster on the synchronization component and unchanged total DRAM and FPU work. Target ≥250 µs improvement at B16 32K.

70b9b8bb76 (0.09 h elapsed) simulated four groups on the CPU for 36 cases to 1,048,577 keys and matched the single-group order exactly, then passed mixed positions 0/inactive/511/4096 repeated four times in 291.085 µs. B16 32K standalone improved from 1391.838 to 920.814 µs. Four groups use 436 KiB static CBs per worker at 32K, 576 KiB at 256K, plus 22.0625 KiB with compressed KV. Enable for B4/B8/B16 up through 256K context. Keep the single group for larger tables.

49a1176f3e B8 mixed positions 32768/32767/4096/2048/127/511/0/inactive matched exactly for every selected ID and every head, taking 368.892 and 251.831 µs with one and four groups. Fused layer 5 at B2/B4/B8/B16 passed in 177.246/223.021/342.822/606.888 µs.

f2c516bbdd2 checked the chip-sharing path on smaller prefill chunks. At 4096/32768/131072, 128 rows and one query per worker with fabric took 14.428/28.982/67.793 µs per query versus 12.930/34.794/104.273 using two local queries per worker. At 512 rows with sharing and one query per worker the times were 10.606/19.983/47.113 µs per query.

02:52 UTC. Context sharding in one prefill program estimated 0.65 h. The TP4 sender at 128 input rows and four queries per worker would use just eight workers per chip. Assign four workers to each group of four queries and divide the context into four non-overlapping stripes. Exchange exact local winners and retain one merged query per worker. Use 32 workers at 128, 64 at 256 and 64 at 512 (two stripes for the latter). At a 1M prefix, sharing four query rows and four ranks gives a 32.768 µs/query index traffic floor, instead of 131.072 µs for one query shared across ranks or two queries per rank at 262.144 µs. A merger gathers four ordered sets of 2048 survivors (64 KiB, at least 1.52 µs per worker), then locally selects the best 2048. Cost extrapolated from a 16K calibrated selection is about 200 µs per worker or 1.56 µs/query at 128 rows. Target 2× the speed of local prefill at ≥128K.

02:57 UTC. Two workers per merged query, estimate 0.17 h. 151bc28a83b (0.07 h elapsed) passed at 2027/4096/32768/131072 in 14.814/16.928/31.574/78.856 µs per query with four context shards. The 128-row case used just 32 workers, and selection became slower than the 67.793 µs one-query fabric baseline at 128K. At 128K the median per-core gather, selection, merge/transfer, attention times were 892/925/239/355 µs per query. Use 64 workers. After the four remote rank lists arrive, forward the latter half by on-chip write to the other worker in the pair. For one merged query the copy is 16384 bytes, costing 0.38 µs at 32 bytes per 1350 MHz cycle. Halving the 925 µs selection and 355 µs attention term gives up to 20 µs per query across 32 workers before a larger merge. Try two- and four-query grouping.

151bc28a83b passed 509 active rows with a 512-row launch, two context shards and sharing in 11.502/18.910/42.079 µs per query at prefixes 4096/32768/131072. CPU simulations validated 835 cases with up to four context shards, plus 580 cases with two workers sharing the merged rows, through 1,048,576 positions.
02:59 UTC. Extend full TP4 dynamic replay to a prior sparse context, estimate 0.09 h. Compare both changed and untouched slots in permuted arenas and the full wide residual, using an independently computed synthetic continuation from the FP32 model. No speed change intended.

03:01 UTC. Monotone cutoff pruning in the BRISC selector estimate 0.32 h. At 131K with 128 rows and 4 shards the measured 925 µs of selection per query per core corresponds to 28.9 µs per query. Carry the exact smallest retained key when a buffer fills. Subsequent keys below that threshold, or equal and later, cannot survive. In 8192 slots per row, uniform i.i.d. scores give approximate reductions at lengths 8192, 32768, 131072 and 524288, plus a final one. Compare 5 to 74 reductions at 1M before sharding. The 1M minimum index traffic time for the four-shard path remains 32.768 µs per query. Target 10 µs per query at 131K and 100 µs at 1M. Test exact ties, monotonic sequences and sharded merges.

03:05 UTC. Wire BFP8_B allocation and benchmark seeding estimate 0.12 h. A deterministic 576 Ki-slot limit leaves the 16-user 32K benchmark in BF16 (including page guards), with at most 5.625 GiB per chip allocated to all eight attention layers. The measured 6.68 GiB free after weights fits a compressed 1M cache of 6.25 GiB per chip. Keep the index keys in BF16 in both layouts. Validate dynamic replay with byte-level cache guard checks and projected outputs against the same FP32 oracle.

Two-worker sharing (0.12 h elapsed) passed at 128 rows, prefixes 4096/32768/131072. One query over two shards took 14.641/26.529/53.735 µs at ee088cfbc7. Two queries over four shards took 13.396/25.513/45.647 µs at 7c82de9349. Four queries over eight shards took 13.039/24.845/54.950 µs at ee088cfbc7. Dynamic replay with shuffled pages (0.18 h elapsed including queue) passed in 4dfed3107f at offset 4096 with two queries over four shards and offset 2027 with the local schedule.

Pruning at 4dfed3107f (0.15 h elapsed) gave 28.909/54.165 µs at 32K/128K for eight shards, versus 24.845/54.950 µs unpruned. Four shards took 25.613/49.408 versus 25.513/45.647 µs. Keep off for these ranges. The CPU comparisons covered 2324 cases and matched exact stable selection including ties. On a Gaussian 1M query with no sharding, pruning reduced full radix reductions from 74 to 5. On strictly increasing scores they rose to 171.

The CPU seeding helper (0.04 h elapsed) produced a 1,048,672-row packed cache and BF16 index keys from layer 5 in 18.11 seconds including interpreter startup, peak RSS 3.42 GiB. This is a one-time benchmark setup cost, outside trace timing.

03:11 UTC. Automatic selection of the shared prefill path estimate 0.07 h. At 128 rows and 32K prefix, TP4 sharing with four queries and eight shards gave 24.845 µs per query at ee088cfbc7 versus 34.794 µs locally at f2c516bbdd. The maximum gain across eight layers is 79.6 µs/token at this prefix, before any impact on the projection programs. Keep local execution for small chunks and short tables. Compare dense and full replay with sharing automatically selected at 32K.
03:11 UTC. Decode TP4 index scan estimate 0.7 h. A 1M scan at 524.288 µs DRAM floor falls to 131.072 µs by partitioning the index stream across TP4. The 1372.279 µs fused B1 time at f3dcfe13a5 includes ~115 µs independent projection and attention work. Have each rank retain 2048 explicit key/ID pairs and exchange them in 16 packets of 1024 bytes per rank. At 7 GB/s per direction those packets need at least 2.34 µs. Merging 8192 winners across 64 workers costs another distributed radix round, bounded empirically by 57.894 µs for a complete 4K layer component. Target 500–600 µs per layer, 6.2 ms saved across eight layers at 1M. The 32K case is unlikely to benefit once fabric and the second radix pass are counted.

03:18 UTC. Skip sparse index broadcasts in dense prefills, estimate 0.13 h. With 128 rows each TP4 chip currently sends 32*8192 bytes of dummy index data in both directions at starts 0–1920. At 7 GB/s/direction, removing 262144 bytes saves at least 37.4 µs in the sender or ~0.29 µs/token for one layer before accounting for barriers, about 4.8 ms over all 2048 tokens and eight layers if fully exposed. Cache updates stay synchronized by the existing on-chip barrier. Check both fully dense and mixed dense/sparse chunks under dynamic replay.

The CPU selector simulation at e40d734ce79 (0.13 h elapsed) matched exact stable top-2048 membership in all 28 TP4 cases through length 1,048,577. It executed one 64-thread selector per rank followed by a 64-thread global merge over 8192 retained key and absolute-position pairs. The complete layer probe uses a second fabric link for this exchange and compares independent and distributed index scans. Rounding differences can arise because the order of the retained set controls which 32 keys contribute to a softmax partial. Each mode still requires bitwise-identical reduced residuals across ranks.

The dense-prefix schedule simulation (0.025 h elapsed) passed 294 launches through length 1,048,576, including zero and partial prompts, starts on both sides of position 2048, and multiple work epochs. Each live row was assigned once, and all queries needing sparse selection reached the exchange.

03:22 UTC. B1 page table distribution estimate 0.19 h. At the standard block size 32, a 1M context uses a 128 KiB page table. All 64 index workers currently read one copy each from the same DRAM bank. At 64 GB/s per bank that takes at least 131.072 µs. Slice the read across the workers and circulate 64 slices using local NoC writes before the cache-insertion barrier. A single table read costs 2.048 µs, each worker's local broadcast costs at least 3.0 µs at 32 B/cycle and 1.35 GHz. For the fused layer, the ~41 µs projection floor (14 MB projected up, 6 MB projected down) can hide much of the broadcast. Target 80 µs per layer at 1M. Leave smaller contexts unchanged and probe with the single-rank and distributed indexers.

The CPU mock (0.016 h elapsed) reconstructed every worker's table with a single copy read from DRAM. It passed nine lengths from 16385 through 524288 bytes, including partial final stripes and randomized sender order.

03:24 UTC. Canonical position order estimate 0.24 h. Distributed and independent selection can assign the same IDs to different 32-way partials. Sort selected IDs into chronological order before both local and global distribution. Each of 64 workers has 32 selected keys on average. Under random order, 248 adjacent swaps at ~15 cycles per comparison costs ~2.8 µs on one core, ≤6 µs across two sequential selections per rank. Use gapped insertion for concentrated winners and chronological tie groups. Budget 10 µs for the typical long-context query, before the estimated 80 µs table saving. Require the complete layer residual bitwise identical to a single-rank canonical run.

The CPU mock (0.04 h elapsed) executed 42 cases through 1,048,577 rows including monotone increasing, monotone decreasing, all equal, quantized ties and Gaussian scores. TP4, independent 64-worker and grouped 16-worker selectors returned the same sequence of 2048 IDs as stable top-k followed by sorting on position. The fused probe now requires bitwise-identical outputs and updates across modes, with chronological ordering enabled whenever a distributed mode is compared.

03:29 UTC. Coarse prefill compaction prototype estimate 0.23 h. At 131K prefix and 128 queries, pruning cost 940 µs per worker per query to select with two queries and four shards, over 18% slower than unpruned selection. In intermediate reductions discard all scores below the first 11-bit radix bucket crossing 2048 positions. Preserve the complete crossing bucket and chronological tie order. Complete precise selection only on the final buffer or if fewer than 1024 entries can be discarded. If a cutoff is positive, compare raw positive FP32 encodings as signed integers before converting accepted scores. At 1M with two queries over four shards, each chip reads 32×1M×256/2 bytes or 65.536 µs per input token minimum. At 32 scores/tile, 8K tiles of 2 queries per worker and 60 fewer issue cycles for eight comparisons can save 8192×8×60/(1350×128)=22.76 µs per token. Target another 10 µs from avoided complete reductions.

The host simulation (0.03 h elapsed) passed 3753 comparisons against exact stable top-k in packed and unpacked layouts with one to eight shards. On eight real layer-5 queries and a 1M synthetic continuation, four-shard compaction replaced 96 full selections with 32 full selections and 72 one-pass compactions. For eight shards, it replaced 243 with 64 full selections and 216 compactions. All intermediate cutoffs were positive. Both variants still require hardware timings.

03:33 UTC. Support 512-row internal windows for larger metadata batches, estimated 0.14 h. This is a capacity change, retaining the same per-token index stream and selection schedule as a 512-row launch. A 1024-row batch avoids 512*2*(2304+1024+2*3072) = 9.25 MiB per chip of projected, mixed, partial and indexer-normalized scratch storage. Share the original start and valid count across launches, adjusted by a runtime row offset. Verify replay through the 512-row boundary and a final partial launch.

2ac0347ef7e. The standalone TP4 scan at absolute positions 511/4096/65535/131072 took 41.248/61.448/136.671/158.487 µs. Above the 65536-token partition threshold, both cases had full overlap with the FP32 top-2048 selection on BF16 inputs. All shuffles and cache guard comparisons passed. The 128-row dynamic prefill using four queries, eight shards and the dense skip passed at prefix 2027. Its schedule covered separate dense, transition and sparse launches, including zero active rows. The CPU replay oracle (0.025 h elapsed) also validated 25 schedule entries across active capacities 128/1024/2048.

2ac0347ef7e also passed exact all-tie selection at 65,537 keys, taking 251.839 µs. With a BFP8_B cache, the dynamic prefill at prefix 2027 passed using a 1M-capacity table and two queries over four shards. At position 1,048,575 the complete B1 layer gave 1373.111 µs independently, 1274.183 with a shared page table, 640.649 with a TP4 index search, and 562.539 using both. BF16 updates and residuals matched across all modes on all ranks. Enable the combined path on single-row tables covering at least 262144 tokens, with 32-aligned block sizes. Within these tables, at 65536 active tokens start TP4 search and at over 16 KiB of live table start sharing that table. Require chronological order from 65536 active tokens in every batch bucket using those tables.

03:40 UTC. B16 ownership prototype estimate 0.42 h. In the full 32K run at 2ac0347ef7e, one DSA layer took 1353.15 µs with 848.28 µs in index, KV and attention. Assign one of four waves to each chip, rotate the remaining three waves locally and send the first wave's selected IDs once. At 512 GB/s, the index DRAM floor falls from 262.144 to 65.536 µs per layer. The per-rank 32 KiB broadcast takes at least 4.68 µs at 7 GB/s per direction, mostly concurrent with the first wave's QK/PV. Using one link for the subsequent 96 KiB wide projection exchange adds at least 7 µs over two links. Aim for 300–400 µs saved per layer including score computation and ranking. Require exact heads and selected IDs against the non-distributed batch schedule.

The 1M compressed standalone TP4 scan at e5a57cea66 passed the exact index set, projected relative error 0.00699 and byte-for-byte cache comparisons at 564.593 µs. The B16 host simulation (0.06 h elapsed) validated 1024 randomized schedules with shuffled deliveries, dense and sparse users and inactive lanes. It checked that every user gets exactly one cache update per rank and that every sparse worker receives its assigned 128 IDs.

03:48 UTC. Dense B16 bypass prototype estimate 0.09 h. The owner mode sends 64 packets (32 KiB) per direction even when none of the 16 users needs top-k. Skip the inter-chip packets for fully dense contexts, a saving of at least 4.68 µs/link and up to ~25 µs for 64 synchronous packet reads. Keep the cache writes and four QK/PV waves active on every chip. The one-link residual exchange remains sequential and cannot overlap the second fabric link until the next launch.

695cc7f280 B1 independent versus TP4 at 65535 was 212.426 versus 212.902 µs, and at 131072 it was 279.033 versus 225.778 µs. The B1 1M feedback baseline took 21.3983 ms with 12.106 ms in all eight DSA layers. These numbers precede the automatic TP4 switch.

0a72f689b2 passed B16 ownership on mixed positions 32768/32767/4096/2048/127/511/0/inactive repeated twice. Every head and ID matched independent single-group selection. It took 338.664 µs versus 710.087 µs. The same snapshot passed all nine 1024-row prefill schedule entries with offset 2027 (maximum relative error 0.007553 for updates and 0.002346 for residuals, unchanged guard slots). a722c222dd completed the direct B16 comparison against four local groups. At positions 511/4096/32768 the full layer changed from 599.162/801.271/1326.494 µs to 631.305/701.112/843.230 µs with bitwise-identical BF16 updates and residuals. Enable owners on 32-aligned B16 tables covering 4096–262144 positions. Include the fully dense bypass for short and inactive sequences.

03:55 UTC. Prefill all-head ownership estimate 0.55 h. The 509 active rows padded to 512 at 151bc28a83 took 18.910 µs at 32768 including index debug transfers. Each rank reads the same 2 MiB BF16 KV per sparse query. Run all sixteen heads on one rank per query, retaining replicated cache writes. This reduces the KV floor from 4.096 to 1.024 µs/query at BF16. Each chip sends 1536 B per prompt row to distribute Q and another 1536 B to return the output, a traffic floor of 0.44 µs at 7 GB/s. Index work and precision stay unchanged. At 32K target 3–5 µs/token saved, 0.79–1.31 seconds over eight layers. Initial schedule uses one 512-row window, four queries per index worker, two context shards and 64 workers. Check mixed dense/sparse boundaries, padded rows, shuffled pages and byte-exact K/V updates.

The all-head schedule simulation (0.05 h elapsed) covered 100 cases. Each active query received all four source vectors, and every four-head result arrived in its original column shard. Both directions stayed within their mailbox boundaries. ce6b97fbfb B16 dense bypass (0.02 h work) passed every bitwise comparison. At positions 511/4096/32768 the owner timings were 610.316/700.375/843.021 µs, versus 598.055/801.539/1326.161 on the baseline. Using a second link for the index exchange still costs 12.261 µs at 511. At 1M, bab05844a4 full-model feedback took 13.5868 ms including 4.737 ms in the eight attention layers, versus 21.3983 and 12.106 ms in 695cc7f280.

06fbfb4b66 measured 40.7248 ms at B16, 32K for the full feedback path, with 6.699 ms in DSA versus 10.825 at 2ac0347ef7. At 6327a765ec, all nine dynamic 2048-row prefill schedule entries passed at offset 2027 using 512-row internal windows. The maximum relative error for the output projection update was 0.007553.

fe907cfdf4 passed the first all-head ownership tests (0.17 h elapsed). With 127 prompt tokens padded to 128, two queries and two shards, the attention-only times including index readback were 3.107/6.760/9.522/20.441 µs per token at prefixes 0/2027/4096/32768. The 128-row baseline with four queries and eight shards took 13.039/24.845 µs at 4096/32768. All rank-local cache bytes and guards matched. Next check dynamic replay with input and output projections and mixed partial windows before any default schedule changes.

04:06 UTC. Support split shards with all-head ownership estimate 0.17 h. At 128 rows and 32K, the new path spends 808.9 + 697.9 µs per worker on score streaming and selection, or 11.8 µs per prompt row. With two queries and four shards, all 64 workers contribute to this phase and 32 finish QK/PV. The larger merge costs up to ~300 µs per worker based on prior eight-shard probes, leaving an estimated 3.5 µs per prompt token to gain. Query sharing keeps the IK traffic floor at 2.048 µs, while four queries and eight shards reduces it to 1.024 µs. Check exact equality with the same independently computed four-head output schedule.

The host simulation (0.02 h elapsed) passed 130 cases covering all three split shapes, including owner worker enumeration, Q routing, head gathering, mailbox sizes and inactive output suppression.

04:18 UTC. Opt-in chronological prefill ordering estimate 0.16 h. A cutoff resolved by earliest absolute position gives exact top-k sets but not the same order of softmax and PV partial sums across independent, shared and pruned runs. Use two stable radix passes over the final 2048 IDs. With 32-bit IDs and 1024 low bins, each pass costs at least 6 × 2048 issue cycles, or ≥0.071 µs/token for two passes at 512 rows, assuming 256 owners over four ranks doing two rows per owner. Calibrate the actual penalty at 4K and 32K and compare all BF16 heads and ordered IDs against an unpruned four-head run.

59d6729848. At 1M, with 128 rows, two queries, four shards and a compressed cache the coarse compaction prototype passed all device comparisons at 156.472 µs per token. This compares with 218.052 at e4e7736064 for the unpruned selector. The median per-core selection time fell from 4504 to 1339 µs. The chronological ordering simulation passed 1224 cases (0.02 h elapsed), covering dense boundaries, one to eight shards, partial rows and the last supported absolute index.

04:21 UTC. Pair index-score tiles, estimate 0.18 h. At 32768, with 509 queries padded to 512, four index rows and two shards (151bc28a83), the 225.67 µs per-core, per-query score phase takes 1805 µs or 3.53 µs/token, versus a 1.024 µs/token DRAM floor and 0.19 µs/token matmul floor. The current kernel reconfigures tilization, matmul and SFPU for every single 32-token tile of index keys. Run two tiles per setup with two FP32 destinations, one copy of the four mixing weights and no additional L1, reusing the idle K_T buffer for the paired keys. Retain the singleton path for the final tile. Target 0.7 µs/token reduction at this prefix. Require the selected IDs and BF16 outputs to match the same selector exactly.

04:21 UTC. Fill the first stripe, estimate 0.08 h. With two shards and four query rows, 16K entries fit in each worker's live score row. The first stripe has no carry, so its capacity can increase from 14336 to 16384. At 32768 and 512 active queries this removes the entire second reduction, saving a copy of 2048 winners per query, 8192 bytes of histogram clearing, one tie pass and the carry lookup. Measured selection at 32768 was 2048 µs per worker including final tail. The mean 16K prefix already fits in one stripe. This matters to the final 4096 prompt tokens. Target 1 µs/token reduction in the final 4096 and 0.125 µs/token on average.

The first-stripe selector passed 7546 simulated stable selection comparisons (0.025 h elapsed) through 1,048,580 keys with one to eight shards, including packed index keys and exact alignment crossings. Every check used chronological ordering.

04:24 UTC. Two-way raw score exchange estimate 0.37 h. At 512 rows, four queries, two shards and 32768 keys, the 151bc28a83 selection and merge/transfer times correspond to 4.0 and 1.97 µs per token respectively. Give each of two workers the four query score arrays for its half of the context as usual, then exchange complete score rows and their 11-bit histograms instead of computing eight separate local top-2048 lists followed by four more top-k reductions for the query owners. Transfer up to 144 KiB to each peer and 128 KiB within each core. At 32 B/cycle and 1.35 GHz this costs at least 6.45 µs per worker, 0.013 µs/token, before congestion. This removes four copies of 2048 local winners, two complete per-query merge scans over 4096 keys and one set of remote ID lookups per worker. Twice 16384 candidate indices fit in 128 KiB of CUTOFF. Top-k reduction runs once per final query, using 128 KiB each for two whole queries, and no extra L1. Target 1.25 µs/token at 16K and 2 µs/token at 32K.

The two-worker host simulation checked 1596 cases (0.03 h elapsed), with independent threads performing the ordered exchanges over 2048 and 32768 boundaries. All sorted positions matched a global stable sort. The 998ee5ef41 512-row all-head probe took 5.378/12.629/31.962 µs per token for prefixes 4096/32768/131072 and passed the nine-entry dynamic 2048-row schedule. For the static 32768 prefix, median per-core times per query were 902 µs in score ingestion, 1012 µs in selection, 313 µs in ID handling and 627 µs in attention and returning heads.

04:34 UTC. Long-context cutoff refinement estimate 0.42 h. On 649b6c0273 with a 1M table, 512 rows and two shards all cache and head checks passed (maximum relative output error 0.00224) but row 31 selected 2042 out of the CPU's 2048 IDs, below the unchanged 2044-ID gate. On CPU, the FP32 cutoff gap here is 0.000198 and FP64 gives the same 2048 winners. Re-evaluate a narrow window around the final cutoff using exact BF16 mantissa products and signed 64-bit accumulation, with rounding to an ordered FP32 key. At 64 candidates per query, four heads × 128 channels × 64 candidates × 40 cycles per scalar product and 256 query owners, the added work is about 3.79 µs/token. Rereading 16 KiB of index keys per query across TP4 costs at least 0.008 µs. This is for contiguous long prompts only, keeping the 32K path untouched. Check the entire original 1M case, a compact selector, all-zero mixing and canonical comparison.

The host check of the refinement arithmetic (0.04 h elapsed) exercised 36,864 contenders, the top 4096 for each of nine rows in the original layer-5 1M test. Compared with a full FP64 sum rounded to FP32, the largest absolute difference was 0.00001526. Row 31 matched all FP64 results exactly and every row matched the complete CPU top-2048 set. The hardware path only revisits the closest candidates in the final shard merge. The accuracy of other candidates remains bounded by the existing FPU reductions.

9b83f4aadc. The 512-row all-head path with chronological ordering matched every BF16 output and index position against the four-head path with the same sharding at prefixes 4096/16384/32256/32768 in 5.933/11.083/12.649/12.600 µs per token. At 3432118551, 127 rows padded to 128 with two queries and four shards matched every ID and every output exactly. The corresponding times for prefixes 0/2027/4096/32768/131072 were 8.868/7.278/7.671/18.032/39.400 µs per query. The 128-row compressed 1M-table dynamic replay passed with these settings.

04:37 UTC. Integrated 512/2048 prefill comparison estimate 0.16 h. Reuse identical projected input, shared input and output projection weights, and the same 512-row windows with separate caches. Check attention updates, residuals, index keys and KV cache contents after variable valid counts, including empty and partial final windows, with canonical ordering optional. At prefix 32K, the attention-only timing difference of 6.28 µs/token predicts up to 12.86 ms improvement per 2048-row layer. The mixed and projected intermediate traffic is unchanged.

04:46 UTC. Eight-query prefill index reuse estimate 0.29 h. At 1M, the 512-row four-query TP4 index scan has a 32.768 µs per-input-token DRAM floor (16.384 µs averaged over a cold 1M prompt). Use all 32 rows of the matrix engine supplying four heads of eight independent queries. Bring those floors down to 16.384 and 8.192 µs. At 64 workers per chip with four shards, the 32768 pairs across 256 KiB of radix scratch allow 4096 key/position pairs per query, 2048 of them prior winners. To avoid additional L1, keep local positions in the otherwise idle histogram space until the final merge. The higher reduction count and scalar score-stream overhead may dominate. Measure 1M and 512K endpoints and compare chronological IDs with the original four-query layout. The 30 µs target at 1M requires both this reuse and lower scalar processing cost.

The 7636433f2b raw score capture at absolute position 1048095 confirmed every selected position matched the stable CPU ordering of the device scores. Median absolute score error was 0.00891, maximum 0.06556. Individual dot products differed by up to 0.05826 before weighting. 8f320b5eb8 re-evaluated the close candidates and recovered 2048/2048 CPU positions in each of the nine cases at 257.540 µs/token. Median worker time increased from 15234 to 15745 µs including refinement.

At 7636433f2b paired tiles and a full first stripe passed all chronological bitwise comparisons. At 4096/16384/32256/32768 the times were 5.871/8.474/10.914/12.682 µs. Score ingestion at the last prefix cost 919 µs per worker per row, versus 904 µs before pairing. The main reliable gain was the elimination of the second selection at 32256. Direct score exchange at 8f320b5eb8 took 4.105/4.665/6.906/9.240/13.248 µs/token at 2027/4096/16384/32256/32768, with identical heads and index positions. The last test exceeds a 32K prompt and falls back to the normal local selection path. These times include index transfers.

Eight-query code and simulation took 0.04 h. The host tests covered 9016 selection cases with four and eight queries, including the extended scratch layout and 1M capacity. The index-weight and SFPU mappings also passed 1536 coordinate checks.

04:50 UTC. Split eight-query compaction estimate 0.32 h. On f1c50b1fbd with compaction and four queries, median 1M score time was 2874 µs per-core per-query or 44.91 µs/token globally for 512 prompt tokens. With eight queries, the 64-worker case has 2,097,152 score candidates per worker. Even 10 issue cycles each would take 15.53 ms per worker or 30.34 µs/token. Divide work evenly between the two data movers to halve that bound. Keep two logical score CBs over one allocation so neither consumer can permit overwrite alone. Reuse the 128 KiB of low CUTOFF scratch as two independent 64 KiB selectors, each holding 8 KiB of counters, 32 KiB of winner positions and 24 KiB of scratch. Aim for at least 12 µs/token reduction at 1M and a score stream below 25 µs/token.

The shared selector host test (0.04 h elapsed) compared 5264 stable selections with packed and plain key reads, including the split eight-query memory layout and single-consumer fallback.

04:53 UTC. B1 decode timing and paired tile prototype estimate 0.20 h. The 1M attention layer at 562.54 µs includes index selection, a four-rank candidate exchange, attention and the wide projections. The TP4 index traffic floor alone is 131.07 µs, and one worker's 128 index tiles cost at least 24.27 µs at 4×64 HiFi4 cycles per tile. Timestamp the region from projected input and page-table arrival to score completion, local selection, global exchange, merged reduction and attention. Test distributing the 64 workers between both NoCs and pairing score tiles independently. Aim to save 60 µs/layer with no additional L1 and identical BF16 updates.

05:02 UTC. Hybrid prefill selector estimate 0.19 h. Use all-head ownership and chronological ordering for shared prefill windows. With four queries use raw score exchange for whole groups ending by token 32768, where every score fits in L1. Use compact selection for longer prefixes and incomplete groups on larger tables. Keep two queries with four shards on a 128-row prompt so 64 workers are active. At a 131072 prefix, f7decc1889 measured 20.211 µs/token with compaction, versus 31.962 for the baseline. At 16384 the direct path measured 6.906 µs. The switch reuses all existing buffers, and the maximum static CB budget at 1M including compressed tiles is 807.5625 KiB. Check replay and exact updates, residuals and both caches over an empty window, the transition and 2048 rows including fragmented pages.

The 7a7237c3dd 2048-row DSA test matched every projection update, residual and both complete caches against 512-row controls using chronological ordering, including empty and partial windows. The control versus query-owner and direct exchange times including wide projections were 12.982 versus 7.213 µs per token at prefix 2027, 21.531 versus 11.689 at 30720. f7decc1889 512-row query-owner without direct exchange or canonical ordering matched the standard 512-row baseline at those positions. The corresponding times were 12.488 versus 6.844 and 20.940 versus 14.564. At the same snapshot compact selection with canonical ordering passed all bitwise checks at prefixes 2027/4096/32768/131072 in 5.862/6.638/12.168/20.211 µs per token without projections.

Hybrid host verification (0.03 h elapsed) passed 2100 comparisons spanning the exact 32768 cutoff, including the first longer window, through 1M. At 1M page capacity the 128-row and 256-row owner variants use 783.5625 KiB each. The 512-row four-query variant uses 807.5625 KiB, and four independent internal windows run sequentially for 2048. All use 64 attention workers per chip, plus one sender.

05:06 UTC. Share a conservative bound across four index shards, estimated 0.20 h. At 1M, each worker handles 262144 keys for each of eight queries. Instead of always retaining 2048 local winners, exchange the lower bound of the coarse bucket containing each shard's 512th score at 2048, 8192, 32768 and 131072 processed keys. The minimum bound leaves at least 512 winners from each shard across the seen prefix unless an earlier stronger bound already applies. Retain every tie and a further 8192 FP32 key units below the bound for refinement. On 16 layer-5 queries with extended index keys, prefilter simulation reduced the number of intermediate exact selections per query from 12.06 to 1.75 and total examined candidates from 125003 to 48254 including checkpoints. Per worker, four rounds of 32-byte packets on three links for each data mover cost less than 1 KiB or 0.024 µs at the 32 B/cycle floor. Target 4–8 µs per input token, subject to actual scalar and histogram times.

The four-shard host test took 0.07 h. The two consumers use separate counters, each with four base-four digits for the four successive checks. This keeps a future update from satisfying an earlier wait. The comparison to stable sorting passed 3570 cases, including 1M slots, repeated ties, and lengths just above and below the last sharing round. This is an opt-in experiment.

At 6ef4e255c8, the four-rank B1 decode profile with 1M table capacity and compressed KV showed 540.576 µs at position 1048575, 241.563 at 131072 and 183.088 at 32768. Paired scores gave 542.696/236.968/184.391. Two NoCs gave 544.322/213.304/166.852. Both changes together gave 557.756/214.211/171.815. All matched original residuals and attention updates bitwise. Median worker time on the first test was 79.10 for projections plus table, 173.50 for scoring, 126.18 for local selection, 14.22 for exchange, 34.47 for global selection and 74.40 for attention. At 1M the one-NoC score scan reached 387 GB/s or 76% of the 512 GB/s floor.

05:12 UTC. Decode first radix pass early rejection estimate 0.13 h. The 1M TP4 local selector examines 4096 pairs per worker in its first pass, yet consumes only about 32 winners. Compute one inclusive minimum key from the globally chosen first bin, then compare solely against that key before reading the token position or computing a new digit. Loading one key and a branch per rejected pair gives an ideal 8192 cycles, 6.07 µs of the 126.18 µs local total. Target a 55 µs saving per layer with identical ordered score and token pairs.

The decode filter simulation took 0.03 h and matched stable sorting on 91 cases up to 1,048,577 keys, including both saturated tails and many equal values. The host check also covered both sides of each of the 63 interior bin boundaries.

3bb604febe. At the 1048064 prefix the compact four-query two-shard selector and final cutoff refinement reached 107.139 µs/token. Every sampled row, including 1048095 and 1048096, recovered all 2048 CPU-selected positions. Median times per worker were 2882 µs for score ingestion, 854 for local selection, 1307 for ID exchange and refinement and 972 for attention.

05:14 UTC. Decode-to-prefill consistency diagnostic estimate 0.12 h. Compare a single row through every observable DSA buffer on both paths, using one set of parameters, one residual and two identical shuffled caches. Prioritize the first differing stage and exact active rows over timing. The 512-row prefill already has a separate exact test comparing four 128-row pieces with one large window. Even a single differing row among the 114 decode-produced rows in the first 1280-row session hit can produce distinct reused KV or recurrent state.

05:18 UTC. Native radix order in hybrid prefill (estimate 0.07 h). Keep the same direct score exchange below 32768 and default compaction above 32768, but retain each selector's radix traversal order in place of the two chronological passes. The purpose is exact comparisons with the original path. At 32K, the host selector produced identical ID order across 3840 comparisons of Q4/S2, Q2/S2, Q2/S4 and Q4/S8, plus 1280 raw-score/direct comparisons. These checks spanned prefixes from 2048 through 32764 and included 64 layer-5 queries with synthetic extensions, exact ties and adversarial concentrations of winners. The check_bridge diagnostic took 0.04 h and compares a decode row against one active prefill row, including the cache transition, Q and index normalization, all four ranks of output heads and the residual.

The native variant took 0.025 h. Q8/S4 without split at 2c48c28561 matched all chronological heads and ID positions at 2027/32768/131072 in 4.653/16.288/31.411 µs/token. The 131072 median worker spent 4216 of 7677 µs on local selection. The 64-worker Q8 HiFi4 index matmul floor at 1M is 32768×4×64/(4×8×64×1350) = 3.03 µs per input token, versus the 16.384 µs read floor and 0.544 µs for the subsequent 2048-row TP4 BFP8_B gather. Q4 compaction at 131072/1048064 suggests about 480 s of attention alone for all eight layers across 1M input tokens if interpolated linearly.

05:20 UTC. Overlap split-index key reads and narrow the shared cutoff buckets. Estimated 0.14 h. At 1M, one worker consumes 8192 IK tiles for eight queries in a four-shard group. At the 16.384 µs per-token scan floor and 512 rows, each 8 KiB tile has only 1382 cycles. Issue the next eight bank reads before ingesting the previous four rows to overlap the DRAM latency. Simulating a 14-bit (18 omitted bits) monotonic cutoff bucket instead of 11 bits on 16 layer-5 queries eliminated all intermediate exact selections (previous mean 1.75/query) and reduced the mean candidates visited in sharing rounds from 41136 to 34142, about 17%. Keep the number of bins fixed by using saturated tails and only use this bound to eliminate proven losers. Target 5–10 µs/token at 1M with no added L1.

The narrowed-cutoff simulator took 0.025 h and passed all 1785 packed-key cases through 1M and every bucket edge on both sides of zero. The fine cutoff requires shared cutoff, while read overlap is independent and requires the split index.

7f42bcda4a confirmed default T512 versus four T128 pieces matched exactly, including active lengths 0/1/505/512 and complete caches at prefixes 0, 2027, 4096, 14100. Corresponding 128-row times were 4.665/13.951/15.019/20.202 µs/token and 512-row times 4.786/12.342/13.745/15.989. The session drill without generated rows at ecc86174d4 restored 1152 and 4096 prompt rows, with all 384 logits vectors identical to cold.

05:27 UTC. Schedule differential, estimated 0.12 h. The 7f42bcda4a full-model timing at 4096 failed an exact comparison between consecutive trace replay and synchronizing every layer. Bind two consecutive dependent DSA layers and shared projection workspaces. Compare memory from the same traces grouped and one at a time, including both layer residuals, the final update and both caches at each layer, with independent data in every trial. At 4096 these two DSA layers cost about 52 ms per pass based on measured 207 ms for eight, allowing repeated verification.

The schedule diagnostic took 0.04 h. The original timing and the per-layer replay at 7f42bcda4a differed by up to 1.147 in final logits, before comparison to any prior version. No direct-exchange lifetime violation was found. After 0cee062935 added the separate MoE projection-panel reader fence, 08695fbec4 passed five repeats and synchronized breakdowns at both 2048 and 4096, with the same DSA settings. At 4096 the eight DSA layers took 205.15 ms or 6.26 µs/token/layer including projection and synchronization.

3aa29a50cf. With compressed cache format, maximum table width and a canonical T128 control, the T2048 hybrid matched every active output, both residual and update, and both caches exactly. This included a prefix of 31744 with query groups on either side of the 32768 raw-score exchange limit. At prefixes 2027 and 31744, integrated times dropped from 21.746/32.068 to 8.580/14.869 µs/token. At 08695fbec4 T128 hybrid reached 13.642/25.894 versus control 23.430/31.445 µs/token. Canonical T512 also matched all T128 outputs under the original layouts on a 4096-page table.

08695fbec4. The intentional exact comparison in check_bridge failed at attention heads, after normalization, Q and KV projections, indexer inputs and both cache writes matched across all six tests. Position 0 was identical through the final residual. At position 1166, 2974 of 4096 head values differed by up to 0.03125, with maximum residual delta 0.0009765625. Selection is still dense there. Decode normalizes FP32 exponentials then rounds probabilities and each worker's PV partial to BF16. Prefill accumulates products of unnormalized BF16 exponentials, applies the reciprocal at the end, and rounds the result to BF16. A prompt including previously generated decode rows thus need not match cold prefill exactly. Reusing only the prefill rows avoids a cross-mode dependency.

At 0cee062935 Q8/S4 with compaction and no split passed 524288 and 1048064 compressed prefixes at 67.547/93.946 µs/token. At 1M this is 39.7 µs/token for score ingestion, 30.8 for local selection, 11.7 for merge and refinement and 9.6 for attention, including time waiting for the slowest workers.

05:32 UTC. Estimate 0.25 h for six index shards per eight-query group and a compact final merge. Raise active index workers from 64 to 96 at a 512-row capacity, preserving 64 attention owners. The additional 32 workers bring the HiFi4 matmul floor down from 3.03 to 2.02 µs at 1M while leaving the DRAM floor of 16.384 µs unchanged. Aim for a 5 µs reduction with split ingestion. Six local lists could increase merge traffic from 8192 keys to 12288, so publish actual per-row survivor counts before the merge. Read only those candidates rounded to a whole 32-byte NoC granule, bounding the extra wire traffic by 32 bytes per peer and avoiding selection of thousands of dummy entries. Compare canonical ID sets and chronological output against Q4/S2. No additional CBs are needed.

Six-shard and truncated-list host checks (0.06 h) passed 4018 exact selection cases with Q8/S4 and Q8/S6 and 252 layouts. Each worker broadcasts a 32-byte count vector and uses a base-eight counter for the four rounds. In a six-shard group use at least 342 keys per shard for a safe cutoff. At 820f2bcfb9 Q8/S4 split passed the 1M compressed probe at 83.107 µs/token and Q2/S4 compressed T128 with compaction and refinement passed at 167.607. Together with the two Q4/S2 results this covers all three query widths. Enable final cutoff refinement at absolute positions 262144 or later on sharded paths. Raw-score diagnostics retain the original arithmetic. Use --no-refine for explicit comparisons.

1d2ad334ef integrated native-order hybrid on a 33792 context matched every original logit at 128 and 4096 tokens, three trials each and synchronized replays. At 4096, DSA including projections used 199.49 ms or 6.09 µs per token per layer.

05:46 UTC. Short DSA prefill estimate 0.33 h. At 1d2ad334ef all eight 4096-token DSA layers took 199.49 ms or 6.09 µs per row. Reaching 75 ms requires 2.29 µs per row. For complete dense windows through 2048, use eight adjacent queries with four heads apiece as all 32 tile rows. A shared key/value read lowers the BW floor at position 2047 to 2048×1024/(8×512 GB/s) = 0.512 µs. On 64 workers the 2×64×8 HiFi4 tile products take 0.095 µs per input token. Each query fits the same final 32-key tile because block-aligned starts and eight-token run lengths divide 32. Preserve chronological keys and every per-row causal mask. Bypass all fabric traffic on dense windows, retain the same four-shard and two-shard selectors beyond 2048. Target 1.3 µs per dense row without projections.

05:46 UTC. Query normalization timing and worker sweep estimate 0.10 h. The baseline serializes 64 rows per worker at T512, with 6144 bytes each direction per row and a 0.024 µs DRAM floor. Use central worker strips before placing projection readers and boundary helpers. At 48 workers at most eleven rows per worker remain. Target a sixfold reduction in this stage with identical row arithmetic.

The grouped dense prototype took 0.05 h. All 1,179,648 final-tile mask coordinates for one to eight active queries at all aligned starts through 2048 matched the per-row causal mask. The normalization sweep and panel synchronization took 0.025 h, and all 2184 worker and length combinations matched the original stride including partial panels.

At acf38e9a84 Q8/S4 split with prefetched key reads and finer shared cutoff bins passed compressed 32768/131072/1048064 prefixes at 10.944/18.226/60.560 µs/token. Median worker time for local selection at 1M fell from 30.8 µs/token without splitting or bounds to 0.40 µs, leaving 39.6 µs on scoring, 10.6 on the final exchange and refinement and 7.2 on attention.

05:52 UTC. Group QK and exponential tiles in fours, estimated 0.12 h. For the 2048-key gather, 64 separate tilize and matmul configurations plus 64 serial exponentials can dominate. Use 32 tiles of PROBS as a transient K workspace after selection and before softmax. With four columns in a batch, preserve the eight reduction tiles per output and a separate scalar tail of zero to three blocks. Keep the same EXP order and FP32 normalizer. Existing 2027-prefix median attention was 544 µs per row per worker, corresponding to 2.125 µs per token at 64 workers and two rows per worker. Nominal BF16 TP4 read floor is 1.024 µs per token, so aim for 0.3 µs savings within the 1.1 µs gap.

Grouping code and order checks took 0.03 h. Every key tile count 1 through 64 emitted the original sequence, applied the mask once on the final tile, and stayed within a single contiguous circular-buffer segment.

05:57 UTC. Prefill L1 estimate 0.06 h. Reclaim 56 KiB in the 807.56 KiB compressed 1M Q4/S2 case to meet the 760 KiB budget. Cache fills finish before scoring, and the final score tile precedes any QK data from the IDS handoff in a single epoch. This allows IQ, IK_RM, IK and LOGITS to reuse Q, Q_RM, DATA and OUT respectively. Single-key K_T is live after SORT and before PROBS. Keep separate K_T with paired scoring, which consumes K_T during index selection. The alias changes do not alter DRAM volume or math.

The final single-epoch change took 0.03 h and reuses SUMS for both IQ and Q, saving 72 KiB. All 456 simulated combinations of table width, parameters, cache dtype, sharing and blocking preserved distinct live allocations and expected page sizes. The largest unpaired T128, T256 or T512 case uses 751.56 KiB with ID exchange or 735.56 KiB with query exchange.

At c7195cf1c2 a T512 normalization sweep using 8/16/32/48 workers passed at 0.697/0.358/0.190/0.140 µs/token. A 32-worker strip cuts the normalization stage by 0.507 µs per row before projection overlap.

06:00 UTC. Estimate 0.07 h for a long-table trial using split score ingestion inside full 2048-row prompt traces. On a 1M arena use 512-row internal windows with 64 or 96 scoring workers and 64 attention workers. Retain chronological ordering across all capacities, as a different grouping changes intermediate radix order. The score scan floor is 16.384 µs per row at 1M. Relative to the unsplit eight-query profile at 93.946 µs/token the isolated four-shard variant saved 33.386 µs/token, with an estimated linear-context mean saving of ~16 µs/token.

The long-table trial took 0.015 h. All 168 host configurations retained the original short workers below 262144 and on 128/256-row suffixes, and switched only the full 512-row windows at large table capacity. Use --hybrid --long-shards 4 or --hybrid --long-shards 6 for these comparisons.

06:03 UTC. Estimate 0.12 h for a BF16 dual-NoC gather. At 8f320b5eb8 median worker attention alone consumed 543.7 µs per query or 2.124 µs/token. The 2048×1024/4-byte gather has a 1.024 µs/token DRAM floor. Each worker has both data movers free after selection, with separate NoCs. Split each 32-key block into two 16-row bursts using the same DATA address with independent credits. Both bursts must arrive before tilization. Use the same 8192 bytes of physical indices, split evenly, and send the cache-ready flag before either side can start gathering. The target is 0.5 µs/token saved with no extra L1.

The split gather took 0.025 h. Its host C++ simulation checked 29,655,040 512-byte writes at lengths 1 through 8192 for disjoint destinations, exact order, matching queue credits and complete padding.

At fa3b459fe9 Q8/S6 compressed with shorter merges matched all Q4/S2 chronological heads and selected IDs at 32768 and 131072. Times were 9.409 and 14.761 µs/token. Eight-row dense groups matched every standard four-head output and ID at prefixes 0, 512, 1536, 2027, 2048 and 3584. At 2048/3584 median attention took 555/558 µs per worker per query, and direct exchange took 69/99 µs without chronological reordering. Standalone times of 3.784/4.164 µs/token include fabric, cache writes, debug ID readback and dispatch. The prefix-512 host timing was an outlier at 4.992 µs/token despite a median worker time of 21.54 µs and maximum 30.31 µs per query. Use traced measurements for comparisons.

06:06 UTC. Extend split gather to packed KV, estimated 0.08 h. Each processor should fetch sixteen tokens, including its half of the exponent reads. Double-buffer the 8.5 KiB packed tiles so gathering the next group can overlap format conversion. A single eight-query owner previously spent 1007 µs per row gathering and evaluating packed KV at 32768, or 3.93 µs per input token. The 2048×(512+128)/4-byte packet floor is 0.64 µs, including the two exponent reads. Target 1 µs per input token saved, peak single-epoch L1 of 744.06 KiB at 1M versus 735.56 KiB without the extra packed queue.

The packed split took 0.015 h. The C++ simulation matched all exponents, payloads and padding byte for byte against the original gather on 6600 cases across both passes, all valid counts and randomized slots. Input 47 and its alias publish one queue entry each per group.

25f77a7651. The integrated eight-row dense path with 32 normalization workers and pipelined projections matched T128 controls bitwise on all active updates, residuals and caches. T2048 measured 2.744/5.184/9.669 µs/token at 0/2048/30720, respectively, on a 4096-page table.

At 485ccf55bb Q8/S6 compressed with shorter exchanges passed 131072 and 1048064 at 17.632/46.060 µs/token. At 1M the median worker profile gives 27.14 µs in score gathering, 0.18 µs local selection, 9.25 µs in merge and refinement and 7.17 µs for attention plus return.

06:08 UTC. Split direct score selection estimate 0.15 h. The 8f320b5eb8 Q4/S2 profile at 16384 spent 422.6 µs per row on score gathering and 470.3 µs on the raw-score exchange, selection and chronological sort. The native direct path skips the 170 µs sort. With 64 workers, the two remaining serial stages cost roughly 2.82 µs per input token against an IK read floor of 0.512 µs. Let the reader also consume the odd score rows and select the second row after exchange. Limit to the existing direct path with 32768 or fewer keys, so all query positions fit in 16 bits and two 64 KiB scratch regions coexist. Target 1 µs/token savings for T512 at 16384, with identical ID order and no L1 increase.

The split direct selector took 0.04 h. A four-thread C++ simulation of both workers and both data movers matched stable selection on 1596 query rows at lengths up to 32768, including repeated scores, all ties, partial tiles and both physical key layouts. With incomplete direct groups or longer prefixes the usual score path still runs.

06:12 UTC. Parallel final merge estimate 0.10 h. At 1M the split six-shard index still spends 9.25 µs/token in exchange and refinement. The two local winners can be merged separately on BRISC and NCRISC. In each half of CUTOFF, reserve 48 KiB of raw scores, 48 KiB of IDs, 8 KiB for the histogram and 24 KiB for 12288 16-bit candidates. After selection, map the result to global IDs in place. Give each refinement its own key slot. Two aliases of the metadata CB transfer permissions before and after the peer reads, then the existing barrier releases the shared lists. The wire volume stays fixed. Aim for 4 µs/token at 1M with unchanged precision and L1.

The two-processor list merge took 0.035 h. Moving list lengths into unused words in the per-worker metadata page makes the two final ID writes independent. The threaded simulation of both shards and local data movers passed 4018 cases, including 1M tokens, ties and both four- and six-shard profiles. The simulation checks ranking before refinement.

47f1076eee. L1 input bypass passed the complete T2048 versus T128 exact windows at 2.603/5.015/9.447 µs/token for prefixes 0/2048/30720. Grouped QK and exponential operations passed every short standalone control but gave negligible change at prefixes 2048/3584. The attention medians were 557.7/558.5 µs per worker per query, versus 555.3/558.0 without grouping. Leave grouping off.

06:17 UTC. Estimate 0.055 h for normalization to L1. With 32 matched helper and normalization workers, leave all 16 rows per worker in CB52 (96 BF16 tiles). Bypass one 6144-byte DRAM read, one write, and the six index-query projection rereads per row. Aggregate saving 25165824 bytes per T512, 0.096 µs/token at 512 GB/s. Pack the normalized values directly to L1 and reuse the current panel barriers.

L1 normalization took 0.013 h. A host mapping check covered all 129312 rows across launch sizes 64 through 512, including partial panels, and matched the packed slot and boundary-reader addresses exactly. The bypass deliberately leaves the internal DRAM normalization scratch unused.

f9c44dbb30. BF16 dual-NoC gathering passed the exact checks at six prefixes through 3584. At 2048/3584 median sparse attention took 425.6/425.4 µs per query per worker, down from 555.3/558.0, saving 0.51 µs per input token. At 1536 dense attention dropped from 54.3 to 43.1 µs per query per worker.

71a34241ab. The direct two-processor selection matched all native heads and selected positions at 2048, 16384, 32256 and 32768, including the fallback after crossing the raw-score limit. At 16384 and 32256 direct score ingestion fell from 422.6/814.4 to 351.7/675.8 µs per worker per query. Native-order selection used a further 172.9/261.1 µs respectively.

06:19 UTC. Revisit paired scoring with both processors consuming scores. Estimate 0.08 h. The original single consumer still set the throughput at 32768. Now the split 32768 stream takes 675.8 µs per query per worker or about 3564 cycles per 32 keys, against a 1382-cycle per-worker read floor. At 1M with 96 workers the score stream uses 3434 cycles per tile versus a 2074-cycle floor. Test whether pairing after removing the consumer bottleneck can save 0.3 and 3 µs/token, respectively. Delay the second processor's reads by one more tile so odd and even stream lengths drain in order. The 16 KiB K_T workspace stays separate from SORT during paired scoring.

Preparing paired split scoring took 0.015 h. A host queue simulator explored 243098 interleavings and intermediate states at lengths 1 through 128 tiles, for one- and two-tile publication with two independent readers. It checked forward progress and contiguous circular-buffer writes, including odd tails.

At a1dd76f021, Q8/S6 with parallel final selection took 14.028/41.440 µs/token at compressed prefixes 131072/1048064. All nine sampled 1M queries recovered the entire CPU top-2048. At the endpoint the median worker spent 1528 µs per query in exchange and refinement, down from 2367 µs. The integrated direct split matched all T128 updates, residuals and caches for prefixes 2048, 30720 and 31744 at 5.051, 8.361 and 10.598 µs/token including projection.

06:27 UTC. Estimate 0.08 h for larger index reads. Pair two independently addressed 32-key pages into a 16 KiB request group with 16 bank packets. Give IK_RM the existing 32 KiB DATA buffer and IK the 16 KiB Q_RM buffer. This lets the reader gather two more pages while processing both preceding score blocks. The Q8/S6 DRAM floor per 64 keys is 4147 cycles at 512 GB/s versus the previous 6884 cycles at 1M. Aim to save 2 µs/token by reducing time spent waiting for the next response and preserving request order. Test at Q4/S2 as well.

The paired-read implementation took 0.02 h. Simulating both score producers and both consumers for lengths 1 through 128 tiles covered 1823336 states including odd tails and both placements of the read barrier. Every state before completion admitted progress and every burst was contiguous.

ee83f2c53b. Compressed dual-NoC gathering passed the 131072 and 1048064 endpoints at 13.555/43.610 µs/token. At 1M median worker time for gathering and attention dropped from 1836 to 1478 µs.

76cbb3c929. L1 query normalization combined with both direct selection and KV gathering on two processors matched T128 controls on every active update, residual and both caches. T2048 elapsed times were 2.411/4.338/7.558 µs/token at prefixes 0/2048/30720. Adding paired index scoring to the standalone direct split matched all controls and cut score processing at 16384/32256 from 351.7/675.8 to 333.3/638.9 µs per worker per query.

06:34 UTC. T128/T256 direct selection estimate 0.15 h. At prefix 30720 the T128 control at 76cbb3c929 took 24.280 µs/token. Give each two-query group a single final selection per row at contexts through 32768, retaining the compact path above the threshold. The two local score lists need at most 128 KiB in SORT. A 128 KiB merged score row, 16 KiB local histograms, 32 KiB remote histograms and 64 KiB of uint16_t candidate positions fit in CUTOFF. The raw exchange is ≤160 KiB per owner or 3.8 µs at 32 B/cycle, compared with 10.1 µs per token between current T128 timings at 2048 and 30720. Aim for 4 µs per row saved with exact outputs at each capacity and unchanged L1, including one active row.

The shorter direct path took 0.025 h. The threaded C++ simulator passed 2492 exact stable selection checks for Q2/S2, Q2/S4, one and two active rows, packed and unpacked key pages, and all-tie, random and monotone inputs. Before chronological sorting, all 1246 packed cases also matched the original staged radix order.

2f0934a51e. A production-sized dispatch ring let the full Q8/S6 T2048 compressed window check run with 32768 pages. All active updates and residuals, plus every cache element, matched the T512 canonical control. Timings at 0/31744/131072 were 2.899/10.146/15.975 versus 6.237/27.047/58.592 µs/token. The original 69 KiB ring had been 176 bytes too small for the split-merge verification program. At fbcd334795 paired tiles on Q8/S6 did not alleviate the 1M scan. It used 7037 µs per worker per query, versus 6947 unpaired.

06:39 UTC. Preload compact score groups on RISC, estimate 0.08 h. At 1M, Q8/S6 uses about 3434 cycles per 32-key tile, giving each RISC an average 26.8 cycles per score across its 128 scores. The DRAM floor allows 16.2 cycles per score. Test grouping four independent L1 loads before any compare or store, and reject raw negative scores before constructing an ordered key. This could hide three cycles per load, equivalent to 3 µs per input token. Retain exactly the previous threshold and chronological order. Sign-ordered negative values below the threshold have larger unsigned encodings. Keep both representations of zero for the final ordered check.

The compact preloading prototype took 0.018 h. Host C++ tests passed 3299232 comparisons for packed columns, tail lengths 1 through 32, both signs of zero, extreme cutoffs and randomized FP32 bits. These checks compare each retained position and every key bit against the ordered selector.

2e438dd497. The compressed 1M arena passed T2048 canonical Q8/S6 with parallel merge against T512 windows at 2.905/9.567/15.405 µs/token for prefixes 0/31744/131072. The corrected test ring matches production.

2e438dd497. B1 decode using a 1M page table, compressed KV and first-pass key filtering matched every baseline residual and attention update bitwise. At positions 32768/131072/1048575 the original shared-table selector cost 183.422/236.913/535.154 µs per layer. Filtering reached 177.858/228.676/481.994 and filtering with both NoCs reached 161.404/207.209/490.344. Single-NoC median local selection at 1M fell to 69.60 µs, compared with 126.18 in the original 6ef4e255c8 profile.

8fcf20e6c4. T128 direct selection matched every control output and cache at 2048/16384/30720/32768 with times of 6.839/10.559/13.972/19.703 µs/token, versus 14.000/20.802/24.856/25.469 for the control. With paired Q4 scoring, adding larger read groups changed the per-worker median at 32256 from 638.88 to 638.08 µs.

06:52 UTC. Estimate 0.25 h for 384-row internal windows and one query per worker with four shards. T4096 DSA at 76cbb3c929 projects to 110.6 ms, and interpolating the T2048 measurements over a full T32768 prompt gives roughly 1.5 s. Remaining model TTFT targets are 0.60 and 4.60 s respectively. With an ideal 512 GB/s per chip the BF16 TP4 sparse gather takes 1.024 µs per token. The median two-reader worker measured 425.6 µs per query or 1.66 µs per token over 64 workers. Similarly at prefix 16384 direct ingestion and ranking were 351.7 + 172.9 µs per query per worker, 2.05 µs per token versus the 0.512 µs IK read floor. Use 96 workers for both stages on four 384-row pieces of a 2048-row launch, retaining one 512-row piece to maintain complete 64-row projection panels. With evenly distributed throughput, 96 workers could reduce the two stages from 3.71 to 2.47 µs per token. Target a 0.2 s DSA reduction at T32768 after the extra program launches, exchange and DRAM overhead. No extra scratch is required. Avoid the four-shard plan on 1M tables where the compact six-shard selector suits longer scans.

22288b161d. T256 with shorter direct selection matched all T128 residuals, updates and both caches at 2048/16384/30720/32768, running at 4.851/7.226/9.551/14.578 µs/token. Enable the two-query direct branch at T128 and T256 whenever the owning group ends by 32768.

The T384 prototype took 0.035 h. The host four-shard simulation verified 8008 raw radix permutations and sorted ID sets against the original staged selection and stable CPU sort. Cases included one through four active rows per group, both physical layouts, with and without split ingestion. Mapping checks exercised 320 combinations of capacity and table shape with contiguous output and bounded scratch offsets.

16663fdf7a. The T384 candidate on T2048 matched the T128 control on all active updates, residuals and cache contents at prefixes 0/2048/16384/30720/31744 with 2.338/4.267/5.715/7.084/9.745 µs per token. This would save about 0.07 s at T32768 against 76cbb3c929, below the target of 0.2 s. The long Q8/S6 T2048 split merge also passed the 1M table test at 0/31744/131072 with 2.438/8.818/13.745 µs per token. Preloading compact score groups gave no improvement, at 14.522/41.693 for the standalone compressed T512 path with prefixes 131072/1048064 versus 14.028/41.440 at a1dd76f021.

07:03 UTC. Two-page lookahead for the prefill index, estimate 0.08 h. Preparing key page i+1 already overlaps score computation of page i. However page i+1 cannot reach TRISC until NCRISC finishes consuming score tile i. Use the existing two-page key queue and four-tile score queue to keep an additional page in flight. For Q4/S2 at 32256 the split score stream took 675.8 µs per worker query versus a read floor of 262.14 µs. At Q8/S6 and 1M it took 6947 µs versus 4194 µs. Target savings are 0.4 µs/token near T16K and 6 µs/token near T1M. Keep cutoff broadcasts and score order unchanged.

The lookahead prototype took 0.02 h. Host simulation checked 2131451 queue states for key and score blocks of one or two pages, one through 131 total pages, independent consumers and periodic waits every eight or 64 tiles. All publications stayed contiguous and every nonterminal state admitted progress. The one-epoch condition on owned queries guarantees a four-tile LOGITS alias on both consumers.

07:06 UTC. Estimate 0.12 h to order by bit position and process both owners in parallel. Profile 1797577323 with a 1M page table takes 2.262 s in eight DSA layers at 32768. The 170 µs per worker-query chronological sort accounts for roughly 174 ms. At up to 131072 positions, a bitset costs 4096 words or fewer, each selected ID needs one read-modify-write, and a bit scan emits 2048 positions. The per-row instruction floor is at least 2048 × 12 cycles for insertion and emission or 18.2 µs. For longer contexts keep radix sorting, but assign the two rows to the two data movers in the split merge. Target 0.12 s at 32768 and 2 s at 1M.

The chronological path took 0.025 h to implement. A host C++ check compared 7200 rows against full sorting, including shuffled contiguous positions, random sets, repeated IDs, 131072 positions on either side of the bitset limit and longer prefixes through 31457280. A preliminary scratch canary at 65011712 positions exposed that the split merge needs a separate bound for its 128 KiB private halves. The descriptor now enforces that bound. All device contexts through 1M fit.

07:09 UTC. The 1M arena uses precise BFP8_B K/V and BF16 index keys, 800 B per token per layer or 6250 MiB per chip at 1,048,576 rows, leaving about 202 MB after trace capture. A single BF16 replacement costs 480 MiB. Investigate whether static permutations or reciprocal scales of the Q/K and V/O weight columns recover accuracy at no cache or throughput cost. Estimate 0.10 h for the eight-layer sensitivity study and 0.12 h to implement the best transform, conditional on its gain. The device packer uses nearest rounding with ties away from zero and clips magnitudes to 127.

The calibration study took 0.012 h. Recompute attention on all eight 512-token layer goldens with BF16-rounded inputs and heads, measuring relative error in the projected update against equivalent BF16 K/V. The current packer averages 0.009651. K-only compression gives 0.007054, V-only 0.006960. The highest channel RMS is 2.12–2.59× the median for K and 1.21–1.99× for V. Sorting by weight row norm gives 0.009668, sorting by observed channel RMS 0.009410, and rounding channel RMS to binary scales worsens accuracy. Tie-to-even in the same physical BFP8_B cache lowers mean error to 0.008698, a 19% reduction in squared error. Correct only exact ties at insertion before writing the row, preserving the selected-slot readers.

The ties-to-even correction took 0.03 h. The input comes from the existing uncompressed K/V staging page. For a 16-value block and exponent gap d, a BF16 significand divisible by 2^d with quotient 1 modulo 4 is halfway above an even magnitude. Subtract one from that packed byte and canonicalize negative zero. The CPU check matched 8290560 normal BF16 bit patterns paired with all possible finite shared exponents at or above their own.

4f0c59c51f. Index lookahead on T2048 with T384 windows matched all T128 control values and ran in 4.200/5.540/6.808/9.572 µs per token at prefixes 2048/16384/30720/31744. Long Q8/S6 lookahead took 14.074/41.100 µs per token at 131072/1048064, a smaller gain than expected.

07:13 UTC. Single-launch early selector in the long arena, estimate 0.24 h. The long geometry measured 0.002873 KL at 32768 with BF16 and 0.003207 with BFP8_B, versus 0.001832 on the previous geometry. Recover native-order prefill arithmetic through position 32767, keeping chronological sorting at later positions. In a six-worker cluster the first four workers already own the same adjacent query pairs as two Q4/S2 groups. Let them run the direct selector for complete early groups, leaving the last two workers free until the next cache insertion. Prefill through 32768 measured 2.262 s for DSA in 1797577323 versus 1.5 s projected on short geometry. For Q4 at 16384 the per-row read floor is 0.512 µs for the index and 0.544 µs for compressed K/V. Target 0.35 s at 32768 with no additional launches or L1.

Implementation took 0.05 h. The early selector supports one through four active queries per pair. An additional completion notification on the peer semaphore fences reuse of the 16 KiB IK workspace for incoming histograms. No ID inbox, sender traffic, or scratch size changes. The host simulation used two pairs of RISC threads on the two-worker subranges. Native radix order matched a whole-row selector and the selected set matched a stable CPU sort in 3920 cases. A shared scan planner passed 14364 checks of row ownership, disjoint key intervals and boundary handling for all 0–512 valid counts and four or six workers.

25dfa7da7a extra host verification. A further 1008 mixed cases tested four or six score shards on Q8 groups straddling 32768. Native winners before the boundary matched a direct selector. All subsequent lists were chronological. At 910af7c796, the ordered bitset with Q8/S6 passed all T512 control updates, residuals and cache slots over four prefixes at 5.477/7.216/8.237/13.354 µs per token. The BFP8_B ties-to-even device check passed every cache word, but with canonical geometry mean KL at 32768 regressed from 0.003207 to 0.003925. Retain the original packer.

07:19 UTC. Exact Q26 refinement arithmetic, estimate 0.10 h. At 1M in 1797577772, median per-core exchange plus refinement used 1661 µs per query versus 507 µs at 131072 where refinement is absent. For the common shift range 0 through 15, the largest aligned magnitude is 65025 × 32768, smaller than INT32_MAX. Sign and shift the product as a 32-bit word and widen only to accumulate. Read BF16 pairs in a single word to reduce L1 traffic and retain the original 64-bit path for exceptional magnitudes. At 64 candidates and 512 values for each, the scalar floor at 12 arithmetic operations per value is 291 µs. Target a 0.8 µs/token reduction at 1M while preserving every refined FP32 key.

The arithmetic probe took 0.025 h. A CPU C++ differential built with undefined-behavior checks passed 147000 bitwise FP32 comparisons across four- and eight-query layouts. Input exponents covered shifts −21 through 25, plus randomized mixed shifts, signs and exact zeros.

07:22 UTC. Estimate 0.10 h for tagged index reads. In the previous long run at 1048064 the median score stream of 6791 µs/query per worker corresponds to 26.5 µs per token, against the 16.384 µs read floor. Issuing two pages in a burst did not help at 32K. Test distinct tags instead, allowing TRISC to consume the first while the second is still in flight. Keep four 8 KiB pages in the existing gather buffer and publish one page at a time. Target 1.5 µs per token improvement at 1M with unchanged arithmetic.

The tagged-read probe took 0.02 h. A host model explored 2137714 combinations of request, retirement, score publication and both consumers, including pauses at shared cutoffs and tails of 1–134 pages. No live slot was reused and all unfinished states could progress.

de6f6512a8. In the 1M arena, native early selection recovered the shorter layout's long_32768 mean KL of 0.002784, compared with 0.003207 using chronological order throughout. It also improved agent_33811 mean KL from 0.002284 to 0.002050. Short zero-prefix KL stayed at 0.002787. The two 32768-token prefix timings were 6.761 and 6.749 seconds, compared with 7.260 and 7.194 on 60c32a41f3. These numbers include the rest of the model, whose configuration can vary by commit.

07:27 UTC. Share index key reads between adjacent query groups, estimate 0.2 h. At 1797578602 the 1M split gather, bitset order and lookahead profile took 39.046 µs/token. Median per-worker score ingestion, selection, exchange/refinement and attention cost 6539, 47, 1581 and 1295 µs per query respectively. The first stage alone used 25.54 µs/token or about 328 GB/s on the IK stream. Neighboring groups overlap at all but one 32-key page per shard. For each shared pair of pages fetch alternate pages, swap over the local NoC and consume the same keys on both workers, halving the DRAM floor to 8.192 µs/token. An 8 KiB packet takes at least 256 NoC cycles per sending core. Preserve each worker's original tile stream and overlap the transfer with ingestion of the previous pair. Target 4 µs/token at 1M and 0.15 µs/token at 32768.

The alternate-page prototype took 0.04 h. A host C++ model with one thread per reader consumed 7258618 key pages and exchanged 1832638 on the shared path. It verified slot reuse and publication order for packed Q8/S6, Q8/S4, Q4/S2 and Q4/S4, with full and partial query windows, all four cutoff broadcast thresholds, unequal key intervals and the native-to-chronological boundary. The peer semaphore is never reused for another phase.

0adcd30ded. Compressed T2048 with 384-row internal windows and score lookahead matched all T128 controls and complete caches at 0/2027/30720/31744/126976, taking 2.517/5.227/8.067/10.729/22.035 µs per token. On compressed Q8/S6, alternate page reads passed the three endpoints at 7.566/12.350/37.660 µs per token, versus 7.724/13.050/39.046 at 2bfb26c33e. At 1M the median score stream dropped only from 6539 to 6423 µs despite halving the DRAM traffic.

07:34 UTC. Estimate 0.40 h to store BF16 index keys as four complete 32×32 tiles per 32-token page. Transfer one 1 KiB half tile per DRAM bank, then pass the already tiled stream directly to the matrix engine. At 1M, the observed 6423 µs per query per worker on Q8/S6 costs 25.1 µs/token. The 512 GB/s read floor is 16.384 µs/token before sharing or 8.192 after, and 4 HiFi4 tile products per 32 keys cost 2.02 µs/token on 96 workers. At 400 saved cycles per page one could save 3.16 µs/token at 1M. Target this while preserving the 256 B/token BF16 storage size, shape, every logical key and the page table. The only extra traffic is a scatter on append and sparse near-cutoff reloads.

07:40 UTC. Implementation and static checks took 0.10 h. The optional `--tiled-index-cache` uses the same 256-byte interleaved BF16 rows. Four rows in each of eight banks give 1024 contiguous bytes per bank per page, enough for the left and right faces of 16 positions of one 32×32 tile. Append issues eight 32-byte writes with matching low six source and destination bits. Refinement reads 32 bytes for even positions and a 64-byte aligned pair ending at the requested row for odd positions. A host mock checked 1,024 shuffled page appends against all previously written words, 1,024 full or partial reads including causal masking, 1,024 refinement reloads and alignment. Independent PyTorch packing and unpacking matched all bits on 1, 8, 17 and 512 pages. Device checks compare natural and tiled full-layer outputs plus unpacked cache bytes across trace replays. The separate paired-score experiment requires its original tilization buffer.

40cb567af3. Faster near-cutoff arithmetic passed compressed Q8/S6 at 32768/131072/1048064 in 7.394/12.089/38.637 µs per token. The separate tagged-reader path at 78bad95259 cost 7.488/13.000/40.959 µs per token, so retain ordinary reads for this geometry. At 78bad95259 short alternate-page sharing with T384 passed but cost 4.232/5.673/7.018/9.764 µs per token at 2027/16384/30720/31744, slower than the independent readers.

07:42 UTC. Estimate 0.14 h for exact score rejection via SFPU maxima. At 1M in 40cb567af3 the median per-core score pass took 6703 µs, or 26.18 µs/token against a 16.38 µs/token DRAM floor. Each RISC examines four rows per tile, 128 FP32 words in total. With a uniform distribution and a global cutoff, only about 6.1% of 32-key groups contain a winner. Once a provisional cutoff is available, test rejecting complete rows at once. Compute maxima across both faces and eight lane instances into a spare row of the same output tile. The extra SFPU operations are about 60 cycles in the 1657-cycle budget per tile. Saving 2–3 cycles per input score could yield 4–6 µs/token at 1M.

The maxima prototype took 0.03 h. Host C++ models ran 12,879,120 comparisons for PITCH 4/8, bank-packed and chronological columns, contiguous and interleaved lane layouts, signed zero and random finite FP32 values. They rejected 53,388 full tiles. All retained keys and IDs matched exact scalar comparisons. With `--max-scores --dump-row` the probe also checks every device maximum against the unpacked row before verifying stable top-2048 IDs.

07:46 UTC. Paired BFP8_B conversion estimate 0.12 h. At 40cb567af3 Q8/S6 spends 1277 µs per worker per query on the attention and return at 131072, equivalent to 4.99 µs per input token. The paired K/V 64-byte exponent and 256-byte row reads cost 0.64 µs/token at 512 GB/s. Each query currently alternates 128 separate dequantize and tilize setups. Share these setups between consecutive 32-row blocks in the existing 16-tile unpack and packed queues. Keep eight-tile credits because a partial prefix can leave both rings half consumed. Save 64 setup pairs and aim for 0.3–0.6 µs/token, without changing the layout or math.

Host ring checks used the dequantization and tilization loops on every count 1 through 2048, including odd wrap points. The same 1,122,304 tile indices emerged in order. Copy and tilize setup counts each fell from 140,288 to 71,680. Prototype time was 0.025 h.

At b0e1f845ce the 8-user compressed tiled-index check with positions 0/17/−1/511/2048/2049/2078/4096 passed all cache checks and matched all 2048 reference winners per sparse row.

530e649f85. Full compressed B1 decode with and without tiled indexing returned identical updates and residuals at all three positions. At 32768/131072/1048575, the original rank partition took 161.34/207.50/489.90 µs per layer, tiled took 160.64/210.81/491.24. The speed difference does not justify changing decode by itself.

ae031e6c5b. `--kv-pairs` with four-query ownership and compressed split gathering matched every attention head and selected index against the unpruned four-head kernel at prefixes 0/512/1536/2027/2048/3584/30720. Median per-worker attention plus return cost 639/665/824 µs per query at the last three prefixes.

b86eeaae82. The `--max-scores` raw probe verified all 5152 maxima for a complete active query at both 32768 and 131072. The stable top-2048 sort of the original raw scores matched the selected set for both probes. The Blackhole cross-compiler emits a 22-instruction loop for each pair of rows, four repetitions per eight-query tile.

eb1be73f6c. Tiled T2048 vs natural T128 controls matched every active update, residual and logical cache byte on shuffled pages in a 1M table. At prefixes 2027/30720/31744/262144 with 0/1/513/2041/2048 active rows, full-window time was 5.135/8.600/8.731/20.627 µs per token.

eb1be73f6c. All twelve packed groups of three and four requests matched cold controls with the tiled index cache, including uneven lengths and idle entries. The standalone Q8/S6 check with paired K/V conversion required a 72,720-byte program, 2032 bytes beyond the default 69 KiB kernel configuration ring. Use the production reservation for the standalone check as well as integrated checks.

### B16 decode projection and attention experiments

Allow 3.4 engineer hours, including 0.08 h first profiling and 0.55 h parallel
normalization. Profile 1797576068 has mean event times 8.61, 246.76, 593.68,
815.63, 836.39 µs per DSA layer for the first residual/RMS step, up projection,
attention, down projection + TP and final residual respectively at C32768.
Across eight layers the up and down paths take 1.905 and 1.776 ms around
2.775 ms of attention. The 1.3562 ms step floor is 169.53 µs/layer, including
38.45 µs weights, 65.54 µs index keys under four-way ownership and 65.54 µs KV.
Target 380–500 µs/layer by sharing the gather across projection cores, doing
norm concurrently across users and reducing serialized attention waves.

B16 schedule 1 gathers each raw or normalized input stripe on one core before
broadcasting packed tiny tiles to peers by ordinary NoC writes. Requests to
the boundary fall from 73,728 to 6,144 for input and from 24,576 to 1,024
for output projection. Same arithmetic, 2.78 MiB of extra NoC forwarding.
Keep schedule 0 as an exact output control.

In schedule 2, DSA workers 0–15 and 16–31 normalize one query and one
key each before reading the page tables. Worker 32 notifies the boundary
after receiving all 16 key completions. The norm uses the existing three-tile
reduction over the same repeated values as the serial version. Additional
scratch per helper is 58 KiB. This removes a serial dependency spanning 16
rows without changing storage precision or the order of accumulation.

Experiment for 16 users with a BF16 cache and four-way tensor parallelism.
Each rank owns four users and runs all 16 query heads in the same QK and
PV tiles. All ranks still publish all 16 new KV rows. Compared with the
four-wave index-owner path, the new path exchanges 12 × 2 KiB of Q and
12 × 2 KiB of output rather than three remote copies of 32 KiB of IDs.
The 64 logical partials per head retain their original reduction order.
At C32768 this reduces cache reads from 33.55 to 8.39 MB/rank, giving
a cache and index DRAM floor of 81.92 µs. Estimate 1.1 h and a potential
155–210 µs attention time (1.10–1.54 ms step saving across eight layers).

Baseline 1797582331 measured 88.47 µs index scan, 74.95 µs select and
about 178 µs of subsequent work. This revises the all-head estimate to
roughly 240–265 µs. The filter modes also reuse the B1 first-bin rejection
test for the 2048-candidate stripe. At 32768, 1797582389 completed all
schedule comparisons before a Python variable shadowing error advancing
to 4096. All three produced identical update and residual with measured
840.48, 547.41 and 466.96 µs respectively including instrumentation.

Schedules for B2/4/8, estimate 0.12 h. The B16 timing in 1797582389
shows the maximum gather interval falling from 109 to 15 µs at the input
and from 192 to 11 µs at the output. At these smaller batches ideal
projection and KV read floors per layer at C32768 are approximately 38.45
plus 4.10/8.19/16.38 µs respectively. Index keys are replicated for
these buckets, adding 32.77/65.54/131.07 µs. Target 35/75/160 µs saved
by keeping the same 24 stripes and reducing row counts for gathers and
normalization lanes proportionally. No additional allocated buffers.

1797582678 re-ran 16 users at decode positions 127/511/4096/32768.
Schedules 0/1/2 matched exactly for both the update and the residual.
Schedule 2 took 237.64/238.03/331.23/465.94 µs, saving 2.98–2.99 ms
over eight layers. Supply an independent KV read-sharding factor to the
decode floor. Full query owners shard the index and KV by four while
index-only owners shard just the index. The table is still replicated.

Detailed all-head profile and index probes. Estimate 0.12 h for counters
and two-deep tagged reads. The 90 µs index scan at C32768 has a read
floor of 65.54 µs. Test overlapping one following 8 KiB page and a second
variant pairing consecutive page computations with the existing math.
Target 8 µs per layer. Refine the split of the previous 75 µs selection
measurement between histogram exchange, filtering and distribution.

B4/B8 all-head ownership, estimate 0.3 h. With the same 64 logical
stripes, use 64 physical workers per local user and run one or two local
rounds. The unavoidable index plus KV reads at C32768 fall from 73.73 or
147.46 µs to 18.43 or 36.86 µs respectively. The two rounds use different
group leaders' query and result mailboxes. Receiving all 16 result writes
of one round before launching the next protects shared partial tiles.
Target 0.5–1.6 ms per step across eight layers, subject to fabric overhead.

1797582950 compared four schedules for query ownership and filtering in
B16. Residuals and attention updates matched exactly. At C32768, index
ownership took 465.83 µs, adding early rejection took 441.85 µs, full
head ownership took 353.95 µs and combining both took 328.15 µs. At
positions 127/511/4096 the combined schedule took 179.32/178.55/220.03 µs.
Against the original full-model 6.69 ms for all sparse layers, this gives
an estimated 2.63 ms at C32768 and a new 0.963 ms read floor.

Fast B16 radix test, estimate 0.15 h. The median filtered selection took
53.95 µs at position 32768 in 1797582950. Avoid extracting the first
digit again for approximately 128 winners plus 120 surviving ties per
worker. Preload four consecutive keys to reduce the dependency on each
L1 load. Tag each position with its logical B1 stripe when scanning the
page and keep winners in four corresponding 2048-entry lists. Reuse
the first 32 KiB of PV, which is still empty until after selection.
This replaces two later owner searches per retained ID by a copy in
stripe order. Estimated potential saving 8–18 µs per layer, with no
change to the chosen IDs or reduction order.

A 16-thread C++ host mock of both original and new kernels checked
6,866,885 scores over 132 cases at 2049 to 262144 positions. The complete
2048-ID sequences matched exactly, including ties at multiple digits,
all-zero logits of both signs, signed scores across the saturated first
bins and final partial tiles. A full sort with a
position tie-break checked every retained set separately.

Long prompt analysis, estimate 0.10 h for detailed concurrent timings.
At T512, Q8/S6 ownership on 96 workers per chip handles 128 local query
rows in 16 groups. A complete 1M scan reads 4 GiB per chip. At 512 GB/s
this is 16.384 µs per token at the endpoint, 8.192 averaged over the prompt.
At 64 cycles per tile, the four 32×32×32 matmuls for each 32 positions
take about 2.02 µs per token at 1M with no SFPU or tilization costs.
The measured score stream on 1797578602 is 25.54 µs, or 3230 cycles
per 32-key tile on each worker. Each data mover handles 128 scores per
tile with only 25 cycles per score, including waits and compactions.
Adjacent workers exchanging half their key pages cut traffic in half
yet 1797578602 and 0adcd30ded reached 39.05 and 37.66 µs respectively.
Measure actual stalls at the key queue, issue, barrier and score queue,
plus ingestion, shared cutoffs, both integer refinements and TP return,
while still checking the complete layer's attention and IDs.

08:11 UTC. Estimate 0.22 h for exact four-head near-cutoff dots. At 1797578602 the median TP4 Q8/S6 score stream / local selection / exchange+refinement / attention+return at prefix 1048064 cost 25.54/0.18/6.18/5.06 µs per layer per token after multiplying each worker-query median by 2/512. A cold million-token prompt projects to about 218 s DSA, including 111 s in the index scan and 42 s in exchange plus refinement. This integrates 1797578565 short compressed windows with synthetic long profiles using the 262144 refinement discontinuity. At 131072 exchange costs 1.64 µs. Saving half of the jump above it would recover 2.27 µs per token on the final 786432 rows, about 14 s across eight layers. This is an estimate, not a measured full prompt.

For each of the up to 96 near-cutoff competitors, all four query heads use the same key. Reuse each decoded key coefficient four times and precompute the query coefficients once in the free Q_RM page. For a BF16 word with biased exponent e and signed significand m in [−255,255], use m × 2^(e−121) whenever 121 ≤ e ≤ 144. The product of two such coefficients is exactly the old Q26 dot term when e_q+e_k ≤ 266. For each channel precompute the maximum exponent across heads. Keep the old backup for products exceeding the original shift range and use the original sign-magnitude truncation per lane for unrepresentable coefficients. The two processors have independent 8192 B halves of Q_RM until all selected IDs are published. Each needs 2048 B for interleaved query coefficients, 512 B of exponent metadata and 4096 B of key scratch.

The implementation took 0.04 h for code and CPU verification. Each 8 KiB
half of Q_RM holds 2560 B of query coefficients and limits, 512 B of
exception indices, 384 B of near-cutoff positions and an aligned 4096 B
batch of 16 key rows. No additional circular buffers. For 327,680 cases
each, C++ host execution matched both the original and fast refinement
routines bit for bit, including 127,920 fallback decisions. Cases include
signed zero, many exponent pairs on each side of the 24-bit shift bound,
and all eight row addresses.

### Shared index-key reads for million-token prompts

Estimated 0.65 h prototype and 0.20 h host verification. T512/Q8/S6 reads 16 copies
of a 256 MiB BF16 index cache at 1M, or 16.384 µs per token at 512 GB/s.
A single 16-way multicast per shard needs 1.024 µs/token DRAM and at least
~2 µs/token across six source NoCs. At peak the FPU issues four tiles per 32 keys
per worker, about 2 µs/token at 64 cycles per tile. Prior pairwise sharing
suggests scalar scoring can hide much of the traffic gain. Test exact selected
IDs and outputs, and separate data wait from score filtering costs.

Prototype and host verification took 0.06 h. Six source workers each
read two full 32-key pages per round and multicast to 16 query workers.
Each worker uses the last 48 KiB of SUMS for three such pairs during
the scan. Registration follows cache insertion and normalization. IQ
occupies just the first 8 KiB of the same allocation until the scan
ends. Direct reads handle both edges, sparse windows with fewer than
512 active rows, or starts before 32768. A separate credit counter per
slot prevents any fast consumer from releasing a late reader's bytes.

Host simulation checked every prefix through 1048064 for aligned shared
ranges and conservative progression of 32,780 rank/offset schedules
around all cutoff boundaries. In each simulated round, assume the two
lookahead pages must have arrived before releasing a cutoff, but conservatively
delay granting their credits until after the cutoff. For device checks
use `--multicast-index --check-transport` alongside Q8/S6, split index,
lookahead and prefetch. This requires every rank-local ID and every
output head to match direct index reads exactly.

Batch profiling. 1797583990 compared schedule 0 and 2 for B4 at
127, 511, 4096, and 32768 positions. The latter reduced 32768 from
407.08 to 296.15 µs and 127 from 218.03 to 107.88 µs with identical
results. 1797584003 showed no benefit from the B16 tagged-read and
paired-score variants at 32768, costing 332.54 and 332.82 µs against
329.53 for independent filtered scans.

### Screening candidate rows ahead of compaction

Estimate 0.15 h including host simulation. Job 1797584173 at 1048064
measured 38.70 µs per token. The 27.12 µs score stream comprised
18.39 µs consumption, 4.22 µs cutoff sharing, 2.72 µs issuing reads and
1.8 µs other work. DRAM alone costs 16.38 µs without sharing, so test
both the independent and multicast paths. Maximum possible saving from
consumption alone is 18.39 µs. Target 4–8 µs per token at 1M.

Across 8 DSA layers using 32 real queries and 196608 noisy keys derived
from each layer's short golden, 248 of 256 per-query lower bounds were
positive after 32768 tokens per shard. With a 3.5% margin for histogram
rounding, only 10.7–17.3% of 32-key pages had any survivors. Before
calling the full candidate routine, test each block of four rows against
the existing per-lane SFPU maxima. When the ordered cutoff is nonnegative,
signed integer comparison suffices even for signed zeros. The full path
still handles negative bounds and the final block of every shard.

Host mock tests for the new precheck took 0.03 h including
implementation. For 3,219,736 score comparisons, the 13,294
early rejections preserved every key and position in the scalar
reference, including both signs of zero and partial pages.

### Exact shortlist repair after cutoff rescoring

Estimate 0.2 h including a host differential test. Job 1797584173 at
1048064 took 4.80 µs for exchange and refinement, of which the slower
median rescoring pass cost 0.66 µs. Replacing the second histogram and
full selection over 2048–12288 entries with an insertion sort on at most
96 competitors could save 0.5–1.1 µs at long prefixes. The sorted final
IDs make the pre-sort order immaterial on this path.

All original winners outside the rescoring interval have keys above its
upper edge. All original losers outside have keys below its lower edge.
Keep the former and fill the remaining slots from a stable sort of just
the rescored subset. Fall back to full selection if a selected key from
this subset falls below the low edge or a rejected key rises above the
high edge. No additional cutoff approximation or static scratch.

Host differential tests took 0.04 h including implementation. Each of
two mock score paths matched the full two-pass selector on 39,011,511
candidate keys, including repeated keys, zero-width intervals, dense
ties, saturation near both integer endpoints, and arbitrary key changes.
Stable repair succeeded for 4410 test rows. Another 2190 rows exercised
the full fallback. The test compares all post-refinement key bits and
the complete 2048-element set after sorting for chronological order.

### Decode ownership bounds and timings

A CPU mock of the 16-worker grouped and 64-worker owner paths returned
the same ordered 2048 positions on 7,133,115 scores in 132 trials through
262144 positions. All 2048 high digits at their low and high edges passed
each of the 64 cutoff inequalities. Every nonempty sparse shard fit the
allocated stripe for every context through capacities 4096, 33792, 131072
and 262144. The B4 and B8 paths use one or two rounds with independent
inboxes. Inactive rounds drain the incoming packets and skip KV and
index reads and writes for inactive users.

At context 32768, job 1797584498 for B4 took 296.22 µs with dual index
scans and 169.95 µs with filtered ownership. Job 1797584625 measured
511.71 and 261.37 µs for B8. The B16 bin-range experiment in 1797584476
reduced 329.50 to 312.65 µs per layer, an isolated saving of 134.8 µs
across the eight attention layers.

### Long prompt transfer and selection controls

At 1797584988, screening alone matched every head and rank-local ID for
both 524288 and 1048064. At the latter, median score consumption fell from
18.39 to 6.88 µs per token but key-read waits rose from 0.36 to 10.37.
Total time was 37.99 µs per token versus 38.70. At 1797585506 multicast
alone matched all outputs at 32768, 131073 and 1048064, and took
8.65/14.91/41.41 µs. At 1797585554 four-head rescoring with shortlist
repair matched full selection with the same recalibrated keys for
262144/524288/1048064 in 17.85/25.08/37.98 µs per token.

Allow 0.15 h for integrated trace controls and delayed multicast. At
131073, startup and lockstep across early cutoffs raised median key
issue time from about 87 to 621 µs per worker query. At 1048064 a
32768-token initial direct span still leaves over 80% of the scan
eligible for multicast. Its direct DRAM floor is 3.1 µs per token, and
the remaining shared traffic costs about 0.84 µs per token. Target an
additional 1–2 µs per token by admitting all serialized cutoff work
through the third barrier on individual readers before sharing.

Integration and simulation took 0.04 h. The host progression model
passed 32,780 rank/offset schedules apiece for direct spans of 0, 2048,
8192, 32768, and 131072 tokens. It also verified aligned shared ranges
for every prefix start through 1048064. Reserve the five extra counters
only on the 102 local sources and consumers to leave room for both
fabric connections on the sender. Independent packet decoding exactly
covered each target set on 5000 random worker layouts.

Decode validation at 1797585134, 1797585401 and 1797585619 covered 3/4,
5/8 and 8/8 active lanes at positions 0/1/31/32/2047/2048/4095/32768.
All outputs and updates matched dual indexing. Each run checked all
touched and untouched cache and index bytes on each rank. At 1797585318
the B16 default matched all 179,200 routing decisions in each of four
32K and 4K trajectory and forward comparisons. The eight DSA layers
cost 2.498 ms per feedback step at 32K.

### Reducing synchronization across index consumers

Job 1797585819 with 16-way multicast and row screening matched every
output and rank-local ID at 524288 and 1048064, taking 28.08 and
39.10 µs per token. At the latter the median worker spent 5.91 µs
issuing reads including waiting for shared keys, 6.79 µs at cutoffs,
6.89 µs consuming scores and 1.65 µs waiting for the FPU. Moving the
tilization off the scoring workers would recover at most that 1.65 µs
under perfect overlap, so leave that experiment on the host.

Estimate 0.20 h for four-way groups. Two independent streams per
loader on 12 workers raise the DRAM floor from 1.024 to 4.096 µs per
token at 1M, but limit the lockstep to four groups of queries. Each
loader sends one stream on each NoC, with distinct credit and ready
counters. Use only semaphores 0–12 already present on the local
sources. Target 3 µs savings from the combined 12.7 µs issue and
cutoff time. Keep the direct fallback for all partial windows and the
full shared-range edges, with no new static buffers.

Implementation and host validation took 0.04 h. On 2000 synthetic
worker layouts, the physical packet coverage, source channel and credit
destination matched for every reader. Three progression runs with
direct spans 0 and 32768, including the original 16-reader mode, passed
98,340 rank/offset schedules and all key starts through 1M.

### Aligning the final shared cutoff

With screening, a direct span of 32768 and four-head rescoring plus
stable shortlist repair, job 1797586221 matched every output and ID at
262144/524288/1048064 and took 17.36/23.41/33.93 µs per input token.
At 1048064 the 4th cutoff raises median shared-cutoff time from 2.09
to 7.03 µs. The same delta for direct reads is 2.02 µs.

Estimate 0.18 h to separate scores from their final cutoff exchange by
0–14 pages per worker. The six shards can pause for cutoff exchange
at a different page for every one of the 16 multicast consumers. Align
all those pauses for each source at the same physical page. Stage the
extra scores until the exchange, then process them in original order.
The exact same set of 131072 keys defines the last histogram on each
shard. The two data movers each copy at most 1792 words from L1,
at most 0.026 µs per token at 10 cycles per word. Reserve 14336 bytes
in unused ID slots until selection finishes. Target 1.5–2.9 µs at 1M.

Implementation and host verification took 0.03 h. All 18,041,344
staged FP32 words appeared once in their original order, without
touching a cutoff packet or inbound query slot. A progression check
passed 81,568 schedules over both four-way and sixteen-way groups and
every start position through 1M.

### Sharing pre-tiled pages and narrowing row summaries

The four-reader schedule at 1797586590 passed all exact comparisons,
taking 21.47/34.64 µs per token at 524288/1048064. At 1048064 it cut
the median score time to 18.13 µs but the slowest scan took 27.14 µs.
The slowest cutoff took 13.08 µs, versus 4.88 µs for the median.

Estimate 0.25 h for source tilization with eight or sixteen readers plus
an independent single-value summary per row. An eight-reader source
group uses one NoC per source and has a 2.048 µs per-token DRAM floor.
Instead of repeating the tilization of each 8 KiB key page on every
worker, have each loader produce two pages per step. The upper bound
on gains from measured scoring stalls alone is 1.75 µs per token.
Combining all four SFPU registers before the lane maximum cuts four
reader loads per query down to one. Across 5462 tiles and four query
rows that is 65544 fewer loads per worker. At four cycles per skipped
load and two fewer logic operations, the ceiling is another 0.57 µs
per token. Keep scoring order and thresholds unchanged. Validate every
selected ID and every output with and without delayed sharing.

Source tilization, controls and host validation took 0.07 h including
the initial 0.04 h prototype. The host checks covered 35,323,904 BF16
words, 6,439,472 score comparisons, 3000 worker layouts and 40,784
eight-reader schedules. Only the loader cores reserve two additional
32 KiB queues. The four-reader variant uses both load processors and
cannot run the single-source tilizer. The raw-score probe additionally
checks all 16 lanes of each row against its maximum.

### Short prompt parallel selection

Job 1797586920 took 0.679 and 5.871 s for 4096 and 32768 tokens. Under
per-stage synchronization the eight DSA layers cost 0.113 and 1.410 s,
versus 0.0057 and 0.0551 s of useful matrix work. For a 384-row
window, the 24 four-query groups read 24 copies of the BF16 index
cache. The DRAM floor is 0.512 µs per token at 16384 and 1.024 at
32768. Four HiFi4 tile products per shard-page have floors 0.063 and
0.126 µs. TP4 ownership costs 1.024 µs for the BF16 K/V traffic and
0.126 µs for 128 eight-tile QK and PV steps. A single 3072×2304
input and 1024×3072 output projection take at least 0.134 µs at 512
MACs per cycle across 110 workers, or 0.104 µs just to read the BF16
weights once at 512 GB/s.

The 384-row profile at 1797581999 measured 0.84/1.61 µs for score
generation, 1.08/1.55 for selection, 1.58/1.69 for KV and TP return
at 16384/32384. Combined results at 1797577698 give about 2.0 µs
per token for projections, residuals and dispatches. These profiles
are for synthetic prefixes. At 2048, the small score pass took only
0.14 µs, with selection 0.40 and KV/return 1.50 µs.

Allow 0.35 h for parallelizing the final sparse selector. The current
row owner reads all four raw score ranges and their histograms and
sums 2048 bins before ranking. The 160 KiB NoC floor is just 0.010
µs per token at 32 B/cycle and 384 rows. Give each data mover half
of the row, find only the first crossing bin and count exactly how
many higher keys and ties each half contributes. Scatter both results
into the original winner and tie arrays at their exact offsets. Resume
the original stable radix selector with the tie array. Target 0.5–0.8
µs at 32K without changing key order, ties, or scratch allocations.

Implementation and host verification took 0.04 h. Two host threads
ran the data movers' partition, semaphore handoff and resumed selector
on 87,647,985 keys. The entire ordered set of 2048 IDs matched the
existing one-thread selector in all 5000 trials. In 1000 of these the
selected set was also checked against a stable sort, covering ascending,
descending, random, heavy ties and identical columns through 32768 keys.
The opt-in variant uses one additional local semaphore on the Q4/S4
layout. A partial four-query group keeps the original direct path.

### Prompt projection overlap and isolated timings

Estimate 0.25 h. The input and output programs together account for
about 2.0 µs per token of the standard prompt. At 24 FPU workers and
512 MACs per cycle, the 3072×2304 and 1024×3072 projections take at
least 0.427 and 0.190 µs per token. Weights are loaded once per 64
rows, corresponding to 0.432 and 0.192 µs at 512 GB/s. With one
32-row activation buffer each, reading the next 32 rows of the input
projection from L1 costs at least 4.55 µs per worker at 32 B/cycle.
For the output projection the corresponding DRAM read of all workers'
slices costs at least 3.07 µs. Overlap one such read per panel with
current math. Also test grouping the output projection into 128 rows,
halving the second weight traffic while retaining every K step and
the existing per-64-row boundary releases. Target 0.15–0.3 µs per
token. Time each program separately under trace replay at T384.

Host control checks took 0.025 h with implementation. The reference
and candidate visited the same 910,304 activation and output strips
with identical completion counts across capacities 64 through 512.
The larger 128-row output panel requires 425984 bytes of projection
scratch and does not increase the input program's 700416-byte peak.

### Splitting the short attention head transfer

At 1797587408 the 4096-token native windows passed full and partial
update, residual and cache comparisons. Costs were 3.404, 4.330, 5.403
and 6.895 µs per token at 0, 2048, 12288 and 28672. For 384 rows the
KV plus TP return phase previously cost 1.50–1.69 µs against a KV
read floor of 1.024. The return consists of 96 × 3 × 2048 bytes of
payload per rank, plus barriers after every 16 local rows. At 32 bytes
per cycle, the local source NoC read floor is 0.036 µs per token.
Every 2048-byte read and fabric send is individually synchronized.
At 400 cycles of added latency each that costs another 0.222 µs.
Estimate 0.20 h. Assign alternating owners to two ring senders, aiming
for 0.1–0.2 µs per token by splitting the messages and periodic
barriers between independent links. Each sender must release its own
inboxes only after its owners finish reading their query packets.
Add per-component timing to the standard short-profile check.

Implementation and host scheduling checks took 0.03 h, covering
1,774,080 messages over 770 complete or partially filled launches.
Every source and receiver agreed on the worker-to-link mapping and
message counts. Each active output row arrived exactly once per rank.

### Short-window score sharing

Estimate 0.18 h. The standard 384-row, four-shard schedule reads 24
copies of the BF16 index at a floor of 0.512/1.024 µs per token at
16384/32768. The score stage took 0.84/1.61 at 16384/32384 in
1797581999. At 32K, sharing eight groups per reader lowers index DRAM
traffic from 192 MiB to 24 MiB per 384-row launch, a 0.128 µs per
token floor. Four shard workers process the same page positions for
all but the direct edges. This path has no periodic cutoff and uses full
raw scores. Test pre-tilization and aim to save 0.2–0.5 µs per token,
bounded by the 0.77 and 1.48 µs gaps to the new memory floors.

Host validation and implementation took 0.025 h. The original and
new grouping passed 4000 synthetic physical layouts, including both
sender locations. Shared page bounds and the actual score-consumer
mode matched on 11,649,408 legal short schedules. A shortened or
out-of-range window, including any crossing 2048 or 32768, takes
only the standard direct reads.

At 1797587725 the two-processor selection matched all IDs and full
head outputs at 2027/2048/16384/32384. Selection alone dropped from
1.08 to 0.61 µs per token at 16384 and from 1.55 to 0.88 µs at 32384.
KV gather took about 1.20 µs, the final wait and unpack 0.03 µs
together, and the TP return 0.38–0.48 µs.

### Count the second digit during parallel selection

Estimate 0.08 h. At 16K and 32K the exact parallel selector in
1797587725 took 0.61 and 0.88 µs per token, or 0.77 and 1.11 µs for
the slowest workers. Host layer projections on 512 queries per layer
and extended IK reveal median first-digit ties of 161–3219 at 32K,
up to 11515. The next digit leaves 1–15 median ties. Even one RISC
load and store per tie costs at least 2n cycles, with a dependent
offset, key, histogram lookup and increment costing substantially
more in practice. Count the next byte during the scatter into two
separate histograms in reclaimed incoming histogram slots. Preload
keys in blocks of four to reduce load stalls, retaining chronological
order within both halves. Target 0.1–0.25 µs per sparse token.

Projection timings in 1797587931 at 16K and 32K were 1.09/1.10 µs
for input and 0.99/1.00 µs for output per token, body 4.05/5.58 µs.
Individual replays include 0.41/0.45 µs total excess over the combined
trace. Integrated totals were 5.72 and 7.23 µs.

Actual 0.025 h including a two-thread control test of the revised
scatter. Ordered IDs matched the original selector on 87,647,985
keys in 5000 distributions and the stable winner sets matched 1000
full host sorts. The dual sender probe 1797588081 matched at prefixes
0, 2027, 16384 and 32384. Time on the slowest worker dropped from
1228 to 1162 µs at 16K and from 1685 to 1625 µs at 32K.

### Share tiled prompt activations across W1 workers

Estimate 0.20 h. W1 took ~1.10 µs/token in 1797587931 at 384
rows before adjusting for replay overhead. Its math and DRAM floors
are both 0.43 µs/token. A 64-row panel consumes 384 KiB of BF16 X
on each of 24 W1 workers. Use 16 free workers, a pair per three W1
workers, to prepare the two 32-row strips concurrently. The resulting
lower bound per producer is 3 × 192 KiB / (32 B/cycle × 1.35 GHz),
13.7 µs per panel if unicast. Two independent strip rings let each
producer prepare the next strip while consumers read this one. W1
overlaps current math with that preparation but still has to gather
the pair into a contiguous 384 KiB activation slot. Target 0.1–0.2
µs/token on both dense and sparse windows. Retain the 700416-byte
high water and the same accumulation order.

Actual 0.05 h through host checking. Tested 4096 random physical
layouts and 110592 strip reads with consumer progress randomized.
The earlier 1797588273 prefetched-panel trial saved about 0.1 µs on
input projection while output was effectively unchanged at T384.
The 1797588289 shared IK read trial passed all four prefixes but
time to score at 32K fell only from 620 to 609 µs on a 384-row window.

### Merge six score histograms at the four sparse cutoffs

Estimate 0.35 h including replay and host tests. Job 1797588487 took
13.15 s over positions 409600 to 425984. Assuming 135 µs/token for
non-DSA work leaves 83 µs/token per layer, several times the layer-5
profile using a uniform noisy cache. Six regions from different
segments of the short and 32768 reference inputs reproduced the skew
on host. For layer 48 after 32768 keys per shard, 93% of 32-key groups
would be processed by the current lower bound vs 16% at a shared
threshold (64 queries and a 2% score margin). Layer 64 gave 88% vs
18%, layer 5 gave 65% vs 17%. This is a distribution study, not
device timing. A weak shard lowers the min of all six local bounds.

At the existing four checkpoints, collect a 2048-bin histogram per
shard, split the four queries of each data mover among four reducers,
and return the common crossing digits. Allocate four 8192-byte
histograms plus six 4096-byte half-histogram receive slots inside each
existing 64 KiB scratch half. A full checkpoint reads at most 48 KiB
per reducer (1.14 µs at 32 B/cycle and 1.35 GHz), normally just the
positive half. Four such reads cost 0.036 µs/token for T512 even if
both data movers serialize. Do not change the candidate rescoring gap
or tie comparison. Cap each source's contribution at 2048 and target
2048+96 survivors before applying a stronger threshold, keeping room
for all 96 possible rescoring changes and the original key-distance
margin. Also compare signed score maxima on nonpositive thresholds.
Target at least 20 µs/token in the second half of a full 1M prompt.

Actual 0.09 h for implementation and host checks. A threaded C++
harness matched the direct global clipped quantile for 2048 cutoffs
using 7,127,775 keys. Tested 12 concurrent processors including
coincident positive and negative keys, all four rounds, both sign
ranges, empty and concentrated shards. Two host replay controls
reconstructed every input and cache byte at shuffled page offsets
and verified head ordering. The full recorded replay additionally
requires bitwise mixed-head agreement with the capture and the old
selector's IDs on all ranks. The new pruning bound leaves the original
score gap intact. Check the cases in which score repair falls back
to full selection, since local compactions can change candidate order.

### Hierarchical winner offsets for B1 decode at 32K

Estimate 0.20 h. 1797575966 used a large compressed arena but at
C32768 still scored the whole context locally. Its two-NoC profile
showed 59/26/27/23 µs for inputs, score scan, selection, attention
before final projection. BF16 read floors at C32768 are 27.65 and
12.29 µs for padded input and output projections, 16.38 µs for
index and 4.10 µs for selected K/V. Reduce the global selection
distribution overhead separately from pruning on the first digit.
Each of the 64 processors currently delivers winner counts with 64
writes and 64 atomics, followed by a 64-peer completion signal.
Exchange eight row totals in each row and then eight row sums in
each column. Signal only the actual destinations of the final
index packets by the number of entries written. The two prefix
rounds and one to three destination counts cost about 34 NoC
commands instead of 192. Keep source order, row assignment,
first-match ties and all softmax arithmetic identical. Target
8–14 µs per layer together with the first-pass high-bin filter.

Actual 0.04 h to implement and verify on host. The 64-worker C++
model ran the original, local-filter and row-prefix selectors over
6,866,885 scores in 132 cases. Ordered IDs matched byte-for-byte
and agreed with a stable CPU sort for all ties and saturation cases.

Further global-cutoff host validation used 298,462,464 keys and
matched all final selected IDs, including 20 fallbacks from local
score repair to full selection. At 294912-key six-region inputs
across layers 5–64, full local list events fell from 3371–3758 to
270–410 per 64 queries. In layer 48, 542923 tiles were examined by
the old filter vs 224778 with a global bound.

### Earlier global cutoffs for long prefills

The eight captures from 1797589892 have strongly skewed scores. At
layer 48, all 512 rows have a negative 2048th largest index score.
Layers 64 and 57 have 460 and 172 such rows. Checking raw FP32
scores for 64 rows per layer, the local minimum bound plus unsigned
screening examined 3,240,515 tiles across those layers versus 1,287,614
with global bounds and signed screening. On the synthetic six-region
layer 48 probe 1797590044 the global variant matched every device
head and ID at prefixes 262144, 524288 and 1048064 in 23.35, 38.93
and 71.81 µs/token with index readback.

Estimate 0.08 h for moving the four global checkpoints from multiples
of four to approximately three, at 2048, 6144, 18432 and 61440 keys
per shard. Each worker sees up to 174784 keys. For equal interval
ratios the fourth root of 174784/2048 is 3.04. Number of exchanges
at 1M and L1 usage stay fixed. Some shorter lengths now execute
one more exchange. Target 1–3 µs/token. Use --compare-spacing for
both global schedules on identical inputs, --compare-cutoffs for
original vs global, or --global-cutoff --spaced-cutoff for just the
new variant. The new variant requires --align-cutoff.

Implementation and CPU tests took 0.04 h. For 128 rows across the
eight captured layers, changing the spacing reduced examined 32-key
tiles from 313639 to 289174, full local lists from 41 to 19, and
local exact sorts from 12 to 9. CPU replay over 234,823,680 scores,
including synthetic temporal stretches by repeating each 32-key
page twice or four times, matched selected IDs. An additional
15,736,320 synthetic scores matched with ties, both signs and six
full fallback sorts. A 12-thread simulation exercised four rounds
on 7,127,775 scores and 2048 thresholds. The multicast progression
test checked 40,976 schedules and address bounds for every position
through 1M. The replay CLI preserves identical RNG state between
candidates for individual files, directories and globs.

### Adaptive exact fallback at a full intermediate list

Estimate 0.18 h. Above 4064 candidates the coarse histogram normally
drops at least 1024 entries and leaves the rest in order. A concentrated
score distribution can require an exact selection of 2048 from up to
4096. In a monotonically rising stream one worker with four query
rows per data mover and 174784 keys per row sees up to 85 full sorts
per row when every fallback retains exactly 2048. Each sort can scan
all 4096 keys six times after histogram formation, then copy scores
and IDs and look up the minimum threshold. With a conservative 10
cycles per entry in six passes that is 182 µs per full list at
1.35 GHz or 121 µs/token over 340 lists. Bound the exact path with
two histogram passes, one scatter and two 8 KiB local NoC reads.
At 32 B/cycle the reads alone take 0.38 µs per list. With 10–20
cycles per entry per pass, aim to recover 50–90 µs on a long hot
shard, up to 0.18 µs/token per eliminated full list on a critical
worker. No extra memory, synchronization or arithmetic approximation.

Implementation and host verification took 0.08 h. The replacement
uses an 11-bit digit and a 10-bit digit, recovering the original
eight-bit digit boundaries for the output order. That order matters
if two scores become equal after correction. When all scores tie
the first 2048 already have the required order. The opt-in flags are
--adaptive-compact and, for paired runs, --compare-compaction.

Native host checks preserved every ordered key, ID and threshold
across 17,560 forced fallback lists containing 71,654,472 keys.
A replay of FP32 scores computed from the eight recorded layers
at prefix 262144 checked all 4096 query rows and 6335 exact
fallbacks, including chronological shard boundaries. In the table,
the last column sums each layer's maximum across its data movers.

| Bound | Full intermediate lists | Exact fallbacks | Sum of maxima |
| --- | ---: | ---: | ---: |
| Original | 43718 | 5699 | 52 |
| Global | 1146 | 316 | 11 |
| Global, earlier | 616 | 320 | 9 |

Layer 5 accounts for 313 of the 320 earlier-global fallbacks.
At the optimistic saving of 90 µs per list, a critical path through
seven such lists saves 1.23 µs/token in layer 5. Across the eight
layers a maximum of 9 lists gives about 0.20 µs/token per layer,
assuming one critical worker throughout each layer. Gains may be
larger if the slowest worker changes at each synchronization point.
At 1M, monotonically increasing synthetic scores triggered 84 exact
fallbacks in a single row on the busiest shard across all three
schedules. All ordered keys, positions and thresholds still matched.

### Reuse K and V in the short prompt attention window

Estimate 0.18 h. On 1797588081, remapping and gathering 2048 BF16
K/V rows took 456.5 and 491.3 µs on the median worker at prefixes
16384 and 32384. The DRAM floor for 96 × 2048 × 1024 B is 393.2
µs (1.024 µs/token). A single worker's QK and PV schedule uses
1024 full tile products at HiFi4, at least 48.55 µs at 64 cycles
per product, or 0.126 µs/token. Tilization, exponentiation, softmax,
extra precision and overlap determine the real execution floor.
Use the cache-population barrier to stage 128 BF16 K/V rows on each
of 96 workers at an additional DRAM cost up to 24.6 µs per window.
Assign rows round robin. Read both 512-byte halves over NoC as needed
in exactly the same ID order. At 32 B per cycle, the per-worker NoC
injection floor is 48.5 µs excluding contention. Aim to reduce the
median K/V phase by 0.3–0.5 µs/token for contexts 4K–16K, equivalent
to 79–131 ms over all 32768 rows in eight layers if sustained. Add
instrumentation separating math backpressure and actual transfers.

Implementation and host checks took 0.06 h. Compare --local-kv
with the direct path using --profile and --check-transport. The
extra scratch is a 128 KiB KV array plus 8 KiB to hold the upper
address words, for a peak allocation of 754 KiB on a worker with
a 32768-byte table. Score projection using 64 real queries and
the first and last 32K key slices in each of the eight 262144-row
captures predicted a mean 68.2% hit rate for the first 4096 and
last 8192 rows together, versus 57.3% for the latest 12288 alone.
These estimates use truncated index histories. With shorter prompts
up to 12288, all rows are resident. Unwritten slots in the new
window come from projected BF16 K,V directly. A simulated page
table and attention gather checked 1200 partial and full launches,
9,753,253 staged rows, 9,587,582 reads of K or V from peer scratch
and 1,986,304 direct reads. All addresses matched the logical rows
of the original 11,573,886 direct reads.

### Use sixteen-row matrix operands for sparse attention

Estimate 0.14 h for opt-in --half-index and --half-attention. The
384-row Q4/S4 short path uses sixteen of 32 rows in every IQ tile
and in sparse Q and probability tiles. With 64 cycles per full
HiFi4 tile product, a 32K scan of four 128-channel Q rows costs
at least 1024 × 64 / 1350 = 48.55 µs per worker. QK and PV together
need another 1024 products. The Blackhole 16×32 input kernel runs
eight recorded matrix instructions per fidelity instead of sixteen.
Time saved is bounded by 24.27 µs per phase, or 0.063 µs/token for
a 384-row window, less any savings hidden behind DRAM, tilization
or selection. Try this together with local KV. Fully packed dense
groups still need 32 rows. Preserve the same K traversal, full
destination tile stride and unmodified softmax.

Implementation and CPU verification took 0.03 h. Each of the two
half-height views advances by two tiles per full page. Source geometry
is restored after each product. A host mock ran 4,243,968 tile
products for each of the grouped and individual QK loops. It verified
all activation offsets, dimensions and output slots for all QK/PV
row counts through 2048 and each shard length through 8192. The same
DRAM and L1 buffers are used. Only a device run can verify the LLK's
arithmetic and unpack reconfiguration.

Estimate 0.2h for detaching skewed consumers from the shared credit
stream. In 1797590044 at 1048064, per-token issue time including
shared-K waits rose to 38.9 µs on the slowest processor versus 9.3 µs
median. The 16-reader stream cannot advance more than six pages
past any one consumer. Let data movers with long lists after the
third global cutoff fetch the remaining shared range independently,
without stalling other groups. At 174752 keys per shard with 32768
already read, a fallback adds at most 34.7 MiB, a 0.139 µs/token
DRAM floor. Sixteen such fallbacks per chip cost 2.22 µs. Retain
the shared signals through the last broadcast to avoid slot reuse
races. Target 5–10 µs at 1M without changing score order.

The opt-in `--detach-at 3456` acts once a list reaches 3456
candidates during the shared portion. A reader leaves only after
releasing both 32-token pages. Each departing reader subtracts its
completed credits for each of three slots and adds 32768 instead.
The remaining readers must all release a slot before it can wrap,
since none can acknowledge a future payload. The low field stays
below 16 × 912 credits. The final broadcast must land before scratch
reuse even when the worker switches to a direct read. A host check
of the same credit functions passed 4800 randomized schedules with
4, 8 or 16 readers, 3589720 pair publications and 38502 departures.
Actual effort 0.11h before hardware verification.

### Fifth global cutoff at 65536 keys per shard

Estimate 0.10 h, opt-in. CPU replay of the data movers on a six-region
cache with 1048704 keys (174784 per shard), 32 queries per layer,
tested the four original checkpoints and three alternatives. Layer
48 processed 722079 32-key tiles and reached a full local candidate
list 6238 times with the original min-of-six bound. Four global
checkpoints reduced those counts to 212601 and 569. Adding a fifth
at 65536 keys per shard gave 189682 and 270. All selected IDs matched
across the eight layers and all schedules. The fifth update adds at
most another 48 KiB per reducer, or 1.14 µs at 32 B/cycle. The extra
integer histogram plus group alignment must save more than ~300 µs
per busy worker to be worthwhile. Aim for 2–5 µs/token in the final
half-million rows. Keep the same ID staging, L1 peak and counters.

Implementation and host checks took 0.14 h, including adapting the
schedule to the shared reads. Each of the two later checkpoints can
defer a maximum of 14 score tiles. Five rounds use 30 bits of each
semaphore and 1280 of the 2048 inbox bytes. A host simulation passed
7,127,775 keys and 2560 thresholds on 12 concurrent processors.
Address and progress checks covered every start position through 1M
and 48,980 schedules for each of 4, 8 and 16 readers per stream.
`--fifth-cutoff` requires both global and aligned cutoffs and excludes
the earlier spacing schedule.

### Use independent bounds for alternating groups of eight keys

Estimate 0.15 h. On the 1M, six-region layer-48 probe 1797590044
the median processor spent 4.01 µs per input token consuming tiles
and the slowest spent 22.64 µs, including screening and compaction.
One passing lane currently forces all 32 scores of that row to be
examined. Blackhole's SFPLOAD separates even and odd columns. Each
32-token key page uses column (j % 8) × 4 + floor(j / 8), so one of the
two existing maxima suffices to reject 16 keys in two runs of eight.
The remaining score comparisons, list writes and total ordering are
unchanged. With one surviving score the inner-loop read floor drops
from 128 to 64 bytes per examined row. No extra DRAM, L1 or SFPU work.
Aim for 1–4 µs saved at 1M and compare against an unscreened control.

Implementation and host checks took 0.035 h. A host model of the
four-row SFPLOAD layout, the existing SFPU maximum and both score
ingestion loops matched scalar ordering over 8,586,667 scores in each
loop, including 5,063 partially skipped groups and 35,555 completely
skipped groups. Unscreened and deferred tiles examine both halves.
In device probes with `--screen-rows --screen-bands --dump-row 31`,
check every even and odd maximum against the raw score tile before
checking winners.

### Small-list finalization and narrower final merge

Estimate 0.14 h. At the 262144 capture, 84.5% of layer-5 and 98.1%
of layer-48 shard rows on the CPU had at most 2048 candidates at
finalization. Bypass the 2048 histogram clears and send their IDs
unchanged. An 8192-byte local NoC copy takes at least 0.19 µs per
worker. Even four full rows per processor would cost 0.0015 µs per
input token at T512. At 1797590044 prefix 1048064, the combined
exchange, final selection, rescoring and stalls took 7.89 µs per token.
Most winners are close in exponent, so the 11 highest bits offer
little separation in a merge. For the final chronological path only,
center 2048 bins on the middle incoming score and saturate both tails.
On a crossing tail keep the original full selector. Otherwise rank
the exact 16 remaining bits in two byte passes, retaining input order
on ties. No additional L1 or DRAM. Aim for 0.5–1 µs per token saved.

Implementation and initial tests took 0.035 h. Host differential tests
matched chronologically ordered IDs across 4000 lists with 28,564,469
total keys, including 731 fallbacks, ties, exact bin crossings and both
saturated tails. Checked 67,371,008 forwarded ID bytes including padding
in all eight positions, for each list length from 0 to 2048. The host
mock used the simulated L1 address translation for both widths, with
a second run under the address and undefined-behavior sanitizers.
`--fast-tail` requires split merge and chronological output.

### Overlap the next pair of index reads with multicast

Estimate 0.08 h. On the 1M layer-48 regional stress probe 1797594342,
a reader spent 12.24 µs per token issuing, waiting for and copying
keys with `--detach-at 3456`. A 512-query window after 32768 keys per
shard has about 2218 shared 16 KiB pairs and 196608 direct keys per
query group. Without extra direct tails the DRAM floor is 3.9 µs at
512 GB/s, and broadcasting the pairs takes at least 1.64 µs per token
at 32 B/cycle. Overlap issuing and fetching pair j+1 with waiting for
the destination slot, multicast and notification of pair j. Hiding
0.35–0.70 µs per fetch saves 1.5–3 µs per input token if the source is
the bottleneck. No change in total traffic or L1 peak.

The implementation and host checks took 0.025 h. The host mock ran
the same read, barrier and publication code on 3000 randomized streams
per mode. It verified 2,065,494 pairs with and without overlap. Even
when two loaders share a worker the two ping-pong sources per stream
fit in 64 KiB. `--overlap-loader` works only with the raw-page loader.

Hardware results before loader overlap. At synthetic regional layer
48, prefixes 524288 and 1048064, the four checkpoints and 16-reader
stream at offset 32768 took 38.93 and 71.81 µs/token in 1797590044.
Four readers in 1797593730 took 34.94 and 60.37, and starting at
131072 keys per shard in 1797593781 took 32.71 and 49.94. Detaching
at 3456 candidates in 1797594342 took 32.29 and 45.39, with 6/64 and
9/64 of the output workers reporting a direct tail. The extra global
checkpoint on its own in 1797594454 took 32.02 and 54.52. In all cases
the exact ID and output comparisons passed. Job 1797594508 verified
every even and odd bound on 4097 complete tiles at prefix 131072.

### Eight-key blocks within a score row

Estimate 0.07 h. After allowing readers to depart in 1797595805, the
slowest processor still spent 22.37 µs/token on selection and ingestion
at prefix 1048064. Dropping the one-instance rotation from score
reduction keeps parity and separates the remaining four-element
lanes by their second column bit. Across the two faces this yields
four bounds over eight contiguous chronological keys apiece. Check
four maxima per row, same as ungrouped screening. A single live key
requires eight scalar score loads instead of sixteen (parity test) or
thirty-two (full test). The 32 B/cycle read floor per such group is
1, 2 or 4 cycles respectively. No extra L1, synchronization or DRAM.
Aim for 1–3 µs per token on long skewed inputs.

Implementation and checks took 0.035 h. The simulated Blackhole
register mapping matched all 16 output bound words over 320000 rows.
The two ingestion paths each matched 8,586,667 scalar comparisons,
including 35,555 fully skipped and 20,916 partially skipped rows.
Use `--screen-octets --screen-rows --dump-row 31` to check each bound
word on hardware. Do not combine with the one- or two-bound modes.

### Adaptive final shard compaction

Estimate 0.08 h. The most expensive local selectors in 1797595805
still spent 8.08 µs per input token reducing their candidate lists.
The small-list shortcut in 1797594913 helped median workers but left
the longest selector unchanged. Use the existing exact two-histogram
path for a final crossing bucket of more than 1024 entries when its
count exceeds the remaining quota. Preserve the original selector on
narrow or exactly filled buckets. Send the 2048 position winners to
their final scratch row in the same 8192-byte local copy used on
intermediate lists. No extra L1 or DRAM. Copies of both IDs and
scores to final buffers cost at least 0.38 µs per list, vs dozens
of microseconds to move each selected entry individually. Target
0.3–1 µs per token on skewed inputs, identical IDs even after rescoring.

Implementation and CPU verification took 0.02 h. In 10,685 crowded
lists with 33,736,671 scores, the adaptive path matched the original
winner keys, ID order, and exact threshold, including all ties. Use
`--adaptive-compact --adaptive-final` with merge lengths enabled.

Hardware checks for eight-key bounds and early departure. In job
1797596997 the 4097 eight-key summaries at 131072 matched all raw
scores. On layer 48 regional inputs at 524288/1048064, MC32768
detaching at 3456 with overlapping key reads in job 1797595805 took
32.76/44.49 µs per query, versus 32.48/44.21 with MC65536 in job
1797596828. Reducing departure to 2944 alone took 33.45/44.33 in
1797596746. MC32768 with 3456, overlapping reads, two 16-key bounds
and adaptive compaction took 31.20/42.07 in 1797596872. All matched
the unscreened baseline on all rank-local heads and IDs.

### Skip unused DSA projection columns during B1 decode

Estimate 0.18 h. The B1 profile in 1797593454 at C32768 shows 58.1 µs
to score launch, 25.4 for scores, 16.9 selection, 19.3 attention and
25.3 remaining in down projection, TP reduction and the wide residual.
The minimum durations at 512 GB/s are 27.65 µs input weights, 16.38
index keys, 4.10 K/V, and 12.29 output weights. On the last DRAM bank
three columns are padding. Skip their reads and computation. This
cuts bank 7 input bytes from 9×196608 to 6×196608. Saving up to
9.22 µs at 64 GB/s on that bank could overlap the K LayerNorm with
remaining projections. Keep the physical weight layouts and all
useful dot products unchanged. Defer W2 until W1 completion within
each bank so no W2 reads can consume the savings. Aim to remove
5–9 µs per layer, then compare this with omitting the bank barrier.

Implementation and CPU verification took 0.04 h. A mock of the actual
DRAM reader checked 1212 packet source and destination addresses over
24 workers and 69 input columns in each of the plain and deferred
schedules. All 3072 output tiles retained their original addresses.
Use the fused layer's `--dsa-projection 0 1 2` to compare both schedules
against the baseline. `--profile` now includes projection checkpoints.

### B1 query fanout and score counters

Estimate 0.10 h. In job 1797593454 all 64 query workers wait on
one signal source, then read 2048 Q bytes, 1024 IQ bytes and 32
mix bytes each from a single L1. At 32 B/cycle per NoC and 1350 MHz
the shared read port floor is 2.30–4.60 µs depending on distribution.
Use eight groups. Each group leader reads the same query, then
signals seven peers to read the leader's local copy. The two hops
on the slowest worker cost a minimum of 1.08 µs at 32 B/cycle, plus
the leader's notifications. Overlap clearing the 8 KiB IQ buffer
with projection while keeping all active bytes identical. No extra
L1 or semaphores. Target 2–4 µs per layer. Measure score wait time,
histogram, filter, distribution, QK, softmax, PV and reduction too.

The implementation and host checks took 0.03 h. A C++ mock exercised
the reader for 1088 worker invocations per schedule, including inactive
queries, 2047/2048 and partially filled final pages. Each consumer
received exactly one required notification. The Q, IQ, weight bytes
and zero padding matched in all cases under randomized reader orders.
Use `dual_prefix`, `dual_query` and `dual_group` to compare the existing
path, early preparation and grouped query reads respectively.

### In-band phase numbers for the B1 histograms

Estimate 0.20 h. The C32768 local selector in 1797593454 took
16.87 µs. Each radix digit uses three 8-way exchanges of 32 B per
worker. The eight payloads need at least 8 cycles at 32 B/cycle.
Three synchronization rounds currently add 24 individual atomic
increments, 3 write barriers and 3 atomic barriers per digit, plus
the receiver waits. Try carrying the phase in each aligned 32-bit
counter. At capacities ≤131072 each count fits in 18 bits. Place
one bit at 18 through 24 for the seven possible local passes. Each
exact sum of eight shifts the tag three bits. The second sum produces
at most bit 30. Consume a partial only when all eight words contain
the required tag. Check every final word too. No reliance on packet
arrival order or simultaneous arrival of different words. Clear
mailboxes and rendezvous while projections run. Preserve the alternate
vertical inbox and the separate prefix protocol. Target 3–6 µs/layer.

Implementation and CPU verification took 0.04 h. The 64-thread C++
host model poisoned the inboxes before each query and delivered
each packet's words in a different order with preemption. Across 132
cases and 5,296,013 scores, every selected position matched the
original selector in order. The same IDs matched a stable CPU top-k,
including the 131072-key limit, tiny scores, saturated
digits and exact ties. Use `dual_tags` with direct input reads and
`group_tags` with grouped reads. The established paths are unchanged.

### Captured long-context queries with 32768 historical keys

B1 replay harness estimate 0.08 h, implementation 0.03 h. Use
`tt.dsa.check` with `--replay-index` and a directory or list of
individual prompt captures. `--positions` sets the retained history
length, default 32768. `--replay-row` chooses a row within each
capture. For BF16 tests, decode the earlier compressed K/V values
exactly to BF16 and take current K/V from the projection. Use cached
normalized index keys and the actual query, index queries and head
weights. Randomize pages identically for each schedule. At 32768
the index and selected K/V read floors remain 16.38 and 4.10 µs.
Test all ID positions, every head and cache copies against the same
checks as other standalone cases. The CPU extraction checks covered
40 even and odd windows on all eight layers from 1797589892.

A CPU estimate using these projected inputs and FP32 dot products
against the final 32768 historical keys from each capture gave
2.98 histogram iterations on average over 4096 queries. The busiest
worker had 276 winners on average, 424 at p95, and 501 at maximum
out of 512 locally available keys. The real workload has markedly
uneven selections, beyond the uniform 32 winners per worker average.

### B1 first-digit lookup

At C32768 job 1797598780 took 148.98, 148.17 and 145.50 µs in
projection schedules 0, 1 and 2. All cache writes, residuals and
updates were identical. Median projection to score start fell from
58.02 to 48.05 µs with deferred output reads. Some of this
gain was lost to longer score and histogram waits. At C2047/2048/65535
the original path took 97.17/113.60/183.77 versus 94.19/110.94/183.06.

Estimate 0.14 h. The same job shows 25.07 µs for index scores with
4.90 µs on BRISC waiting for page readiness. Ingestion therefore
costs 20.17 µs against the 16.38 µs read floor at C32768. Prepare a
lookup table of all 2048 possible digit addresses in the currently
unused 8 KiB winner buffer while projections run. Load four adjacent
keys per face, compute histogram addresses and interleave counter
updates. First-pass positions are contiguous, so derive IDs from the
local offset during filtering and skip their stores during ingestion.
No extra scratch or coefficient buffers. Target 3–4 µs per layer at
32768. Keep masked tails and the score dump on the original path.

Actual implementation and CPU verification took 0.03 h. The 64-thread
selection harness matched all 2048 ordered IDs across 132 cases and
5,296,013 scores, both with the original acknowledgements and with
reordered, tagged histogram packets. Checked the entire 2048-entry
address map and four boundary patterns in every 11-bit interval,
including both zero encodings. Use `dual_digits` with direct reads,
`group_digits` with grouped reads, `tag_digits` with tagged histograms,
or `all_digits` with both optimizations.

### Stage index keys before 384-row prompt scoring

Job 1797598608 took 4.925 s at length 32768 with 4096-row prompt
chunks. With per-layer synchronization the eight DSA layers cost
1.07153 s, vs a 0.05515 s useful matrix floor. The per-query costs
for each chunk in order were 2.68, 3.41, 3.72, 4.00, 4.29, 4.59, 4.91
and 5.10 µs per layer. Interpolating the short window medians in
1797594172 and the faster scatter from 1797590552 suggests 0.218 s
for index scores, 0.094 s selection, 0.168 s KV and attention math,
0.059 s return, leaving 0.533 s for projections, residuals, dispatch,
dense prefix and work outside those timers. These are estimates from
different synthetic profiles.

Estimate 0.17 h. At each full 384-row sparse window, 24 groups read
the same prior index pages. Loading each page once lowers the average
index read floor from ~0.134 s to ~0.006 s through 32K, excluding
recent pages and the shorter 256-row windows. During scoring the
selector needs only 32 KiB of its 256 KiB scratch. Stage historical
index keys in the unused region, then read aligned fragments via NoC.
Only pages strictly before the new window are shared. A second
rendezvous returns this storage to the selector before it overwrites
any scores. Keep independent loads on mixed dense/sparse windows,
partial windows and the long fallback. No additional L1 or semaphores.
Target 0.05–0.08 s saved at 32768 including the second rendezvous.

Implementation and CPU checks took 0.03 h. The C++ guard and scan
agreed for 11,649,408 release participants for each of the 1, 2, 4
and 8-way slice layouts. Each layout matched 4,084,496 packet
addresses with randomized page tables, including all 949 historical
page counts. The affected 1–8 KiB local transfers are aligned and
within the unused selector range. Use `--local-index 4` alongside
`--parallel-select --fast-scatter --dual-sender --local-kv`.

Job 1797599288 passed all fused checks on 2047, 2048, 32768 and
65535 prior keys. Combining grouped query reads and phase tags took
96.99/109.61/143.29/177.11 µs, compared with 97.01/113.92/148.41/184.33
for the original selector. At 32768 the median histogram duration
fell from 13.19 to 7.87 µs.

### Share BF16 input-projection weights between two panels

Estimate 0.2 h for a paired W1 experiment. At T384, 1797588273
took ~1.0 µs/token for BF16 up and ~1.0 µs/token for down in
separate trace replays. At 24 workers, the 3072×2304 up projection
costs at least 0.427 µs/token at 512 MAC/cycle and 1.35 GHz, plus
a DRAM bound of 0.432 µs/token at one BF16 copy per 64 rows and
512 GB/s. Run independent pairs of workers, one per 64-row panel.
Read each DRAM stripe once per pair of panels, then forward locally.
New floors are 0.214 and 0.216 µs/token. At 32 B/cycle forwarding
576 KiB per 128 rows costs at least 0.107 µs/token. Keep 32 entry
workers, 24 qnorm workers and 48 up workers for 104 total. Preserve
the exact matmul and output order within each panel. Target
0.15–0.30 µs/token, or 39–79 ms over 32K in eight layers.

Implementation and host checks took 0.06 h. A four-thread host mock
ran the new weight reader and credited every packet over 72000
24-KiB copies, preserving both readers' addresses and release order.
A second mock ran paired activation reads and writes for 128, 256,
384 and 512 rows and compared 61440 input and output strip addresses
with and without prefetching. The 24-way LayerNorm ring occupies at
most 22 of its 32 allocated rows. Both W1 workers keep their original
700416-byte L1 footprint. Use --paired-up in the prefill trial.

### Start the B1 index scan independently of Q, K and V

Estimate 0.13 h. In 1797599942 all_digits + projection 2 was exact
at C2047, C2048, C32768, C65535 and took 94.08, 107.07, 135.88 and
175.29 µs. At C32768 all index query workers finished within ~33 µs
but the slowest raw QKV worker needed ~45 µs. Input weights alone
need 27.65 µs at 512 GB/s. The 8 MiB of index keys needs another
16.38 µs. Test early launch once all six index query stripes and
the normalized index key are ready. This can overlap up to ~12 µs
of waiting, provided enough banks are available and W2 can still
prefetch before the end of sparse attention. Keep the other barrier
for the current row's K,V and Q. Target 5–10 µs per DSA at C32768.

Implementation and CPU checks took 0.04 h. A host mock of the
64 readers ran 4352 worker cases across masked positions and every
sensitive boundary from 0 through 131071. It checked every Q, IQ
and multiplier byte against the projected row, the exact K, V and
IK writes through a permuted page table, and the notification counts.
The original QKV release contributes 1 to semaphore 3. The seven
extra producers add 2 each, so no early release can mask a missing
index stripe at 14, or a missing QKV completion at 15. Projection
schedule 3 enables this split only for grouped B1 queries with BF16
cache through 131072. All other paths keep schedule 2.

### W2 sender reads in groups of eight

Estimate 0.05 h. The T384 output projection in 1797588273 was
~1.0 µs/token on a separate trace versus 0.19 µs/token at peak
FPU throughput. Two links each read 192 rows of 6144 bytes. Even
at 32 B/cycle each link needs 27.3 µs to pull its rows. At 250
cycles of latency per read barrier, batching eight instead of one
could recover up to 31.1 µs per sender (~0.08 µs/token). Reuse the
GDP connection's independent read queue without changing the fabric
writer, numerical path or row-release conditions. At depth eight
the sender's payload queue grows by 72 KiB to 96 KiB. Sender scratch
at 512 rows, with its other 386 KiB of static buffers, stays below
the W1 peak of 684 KiB. Test jointly with --paired-up and --parts
so both projection programs are timed separately.

Implementation and host checks took 0.01 h. A C++ host mock of the
existing pull kernel checked 258624 row addresses and panel waits for
each of 1, 4, 8 and 16 rows per group, including the final partial
group, both one- and two-link layouts and capacities 64 through 512.
Use --dsa-pull-rows 8 to evaluate the eight-row variant.

### Profile the short prompt's key and score queues

In job 1797600475, sharing index keys from L1 preserved all updates,
residuals and cache data for T4096 but gave no measurable speedup.
The latest P32384 profile in 1797594172 took 619.46 µs per worker
for the 256 score pages and 324.23 µs for K/V gathering and attention.
The index DRAM floor is 393.2 µs, and 256 pages of 4 HiFi4 tile products
at 64 cycles/product take 48.55 µs. Saving 350 cycles/page of BF16
data packing would take 66 µs off a 384-row window at this length, or
about 23 ms across all eight layers of a 32768-token prompt assuming
linear cost and no other bottleneck. Estimate 0.08 h to instrument
the raw-key and two score queues and probe Blackhole fast tilization.

Implementation and host checks took 0.04 h. A host mock checked
1024 tilization sequences, covering 4-, 8- and 32-tile inputs and
both halves of each K/V row. Use --scan-profile --compare-fast-tiles
on a short direct split run. The nine counters show key reservation,
issue, barrier, odd-row queue wait, odd-row processing, release,
even-row wait, even-row processing and TP return. Hardware checks
compare every attention head, ordered position and cache word against
ordinary BF16 tilization for each prefix.

### Extend B1 digit lookup to million-token allocations

Estimate 0.22 h. A large page table switches B1 to TP4 indexing
above 65535 positions but still reads every key locally below the
threshold. Job 1797599942 showed that the short-table optimized
B1 path could remove 10 µs at C32768. At C1048576 the index DRAM
floor with TP4 is 131.072 µs per chip. Processing every fourth key
leaves the per-worker list at most 4096 entries, with no more than
262144 scores per rank. Keep TP exchange, exact score order and
the partition boundary, and support two rounds of selection with
one set of inboxes. Avoiding two rounds of old histogram exchanges
could save 5–20 µs at long positions. At low positions the tag and
lookup work is hidden by input projection as before.

The selected packets are ordered by score key then position within
each worker's tie range, with chronological reordering unchanged.
The first pass of the rank-local selector derives IDs from the
absolute rank origin. The final pass over TP candidates must read
the explicit IDs from the exchange. Each score histogram has at most
seven rounds. Reserve 19 count bits and put the increasing round
number above bit 18, masking the tag out of partial sums and
reapplying it before publishing. An older tag is smaller and cannot
contain every bit of a newer tag. A later tag cannot overwrite a
live one because each histogram step requires participation by
every worker, with the vertical partials alternating slots. Accumulate
both selection prefixes on semaphores 10 and 11, reserving 12–14
for TP. Semaphore 8 counts the initial all-pairs handshake and the
received lengths for each subsequent 32-position scatter.

Implementation and host checks took 0.08 h. The 64-thread C++ NoC
mock ran 9,668,605 keys over 20 lengths and distributions, including
a full 1,048,576-way tie, all 14 rounds, interleaved partial word
delivery, and lengths 65535, 65536 and 65537. Every rank matched
the original ordered IDs byte for byte and agreed with stable CPU
top-k. Select tp_digits via --index-mode or --modes for a device A/B.

### Two-level exact quantile for long prompt cutoffs

Cold 1M in 1797600720 took 395.859 s. In 1797596872 the 1048064
layer-48 regional stress profile had 29.37 µs/token score time of
which 11.92 was spent in global cutoffs including barriers. In
1797599603 at 262144 the eight real layers spent 2.63–8.72 µs/token
in those cutoffs. Barrier delays include score imbalance, so the
achievable saving is much smaller. The 2048-column histogram takes
up to 2048 × 6 clipped sums and at most 48 KiB transferred per
checkpoint, 1.14 µs per worker at 32 bytes/cycle. Negative cutoffs
are common on layers 48 and 64 and scan over 1024 columns.

Estimate 0.20 h to pack a 4096-entry list into 2048 halfword counts,
reduce adjacent counts in groups of 64, and scan the coarse then
fine histogram with full per-shard caps in both passes. A packed
32-bit sum cannot carry because a complete row has at most 4096
items. Cut data transfers to 6 × (128 + 128) bytes and the clipped
sum loop to at most 96 columns, retaining the original threshold
on every checkpoint. At 45 issue cycles per skipped column and four
checkpoints, a 1500-column scan can save at most 0.37 µs/token,
plus reductions in clearing, key lookup, and compaction costs.
Use a threaded host reference and compare all exact device outputs.

Actual 0.055 h including host checks. Twelve concurrent processors
ran four consecutive rounds on 28282168 keys. Every one of the 8192
quantiles matched a stable host sort after clipping each input shard
at 2048 keys, with ordered candidate lists. Use --compare-fast-cutoff
with --global-cutoff for device comparisons to the full selection.

### Pair score tiles in the long multicast scan

Estimate 0.12 h. At prefix 1048064 with 5459 key pages per shard,
job 1797596872 took 29.37 µs/token for index scoring, of which 11.92
was spent in cutoffs and 3.54 consuming scores. At 4 × 64 = 256 HiFi4
cycles per 32 keys per worker, compute alone takes at least
2.02 µs/token. Paired FPU dispatch cuts 2730 tilize/reconfigure
sequences per worker without changing the number of tile products.
At 500 cycles of overhead per sequence this is 1.97 µs/token at 1M.
Use the 16 BF16 tiles aliased to DATA for two eight-tile buffers.
Preserve the four FP32 score slots and allow three pages of lookahead
before either input stream blocks. Run SFPU screening independently
on both products, with the final singleton retaining its old path.

Implementation and host tests took 0.032 h. The two consumers,
one key source and one compute processor advanced to completion
across 626962 reachable queue states through 5462 pages. At 4, 8
and 16 multicast readers, 122352 rank/start schedules passed the
conservative three-page lookahead check including every cutoff
boundary. There is no new CB or semaphore. Reuse the existing score
pair helper with two additional SFPU reductions. The device A/B
uses --paired --screen-rows --multicast-after 32768 --align-cutoff,
comparing every output and rank-local ID against singleton scores.

### Separate the skewed score scan from shared-cutoff delays

The 1M parts replay of 1797600720 measured 261.4 s for all eight
attention layers, 31.16 µs/token/layer. The cold unsynchronized run
took 395.86 s total. Earlier profile samples include only the four
query owners of each six-worker cluster. Diagnose the skew on all
96 workers per chip, including the two associates without outputs.

A CPU routing study took 0.05 h. On 512 captured queries at prefix
262144 (first 64 from each layer, 262080 physical keys), page-strided
shards examined 3616211 bands compared to 2078477 with contiguous
shards and caused 1017 full list compactions instead of 137. Reject
this approach. Using a preliminary sample of one in five pages
reduced compactions to 22 and the number of 16-key bands to 1503414,
but rescoring that sample costs at least 0.82 µs/token of additional
direct traffic and 0.40 µs of extra HiFi4 work. The sample also needs
a new histogram of more than 8700 elements per worker per query.

Estimate 0.08 h to time the direct and shared portions separately,
and to split each global cutoff into histogram, first synchronization,
quantile, and second synchronization. Four 64-byte records per worker
cost 24 KiB per 512-row window (0.048 µs per chip at 512 GB/s), sent
after the original timestamps. No new L1 pages or production changes.

Actual 0.043 h including a simulated 384-worker report. The host
asserts every identity and rejects missing workers on full windows.
Use --scan-epochs with --global-cutoff and 512 active rows for this
diagnostic. Each report lists median, maximum and the elapsed cost
on the slowest shard, in microseconds per input token.

### Three index shards per compact direct query group

Estimate 0.22 h. The compact T4096 cold-profile job 1797603142 took
0.1244 s on DSA through P4096 and 1.6692 s through P32768. The last
4096-token window took 0.2597 s, 7.93 µs per token per layer.
Suffix +4096 after 32768 took 0.8074 s total compared with 0.9216
s in 1797598608 on the smaller cache. Keep that long path unchanged.
When using eight queries with six shards, early dispatch through
32768 keys normally leaves two of the six workers idle. Assign the
first extra worker to rows 0–3 and the second to rows 4–7. For each
group of four rows, two original owners plus one helper now scan
three disjoint partitions under one 512-token trace. Keeping QK,
PV and output ownership intact preserves their numerical order.

At 32768 the BF16 key traffic floor remains 1.024 µs per input token,
and the key dot-product time on a worker drops from 512 × 256 cycles
to 342 × 256 cycles at HiFi4, 0.063 µs/token saved at 1.35 GHz.
Saving one third of the 4.13 µs/token growing term would save up to
1.38 µs/token near the end or about 0.16 s for a cold 32K prompt.
Two remote histograms rather than one add one 16 KiB NoC packet per
owner and 4096 additions, below 0.01 µs/token at issue peak. Reuse
both halves of DATA after index tilization drains. Before selection,
stage exchanged scores in the idle 96 KiB above CUTOFF histograms.

Implementation and host checks took 0.047 h. A six-thread NoC mock
checked 245760 partitions from 2049 through 32768 keys and 768
concurrent histogram and score exchanges, including partial groups.
Every owned row matched the complete contiguous scores and full
2048-bin histogram before either selector reused its scratch.
Use --third-direct with --early-direct --long-shards 6 in the trial
or with --early-direct --queries 8 --shards 6 in the isolated check.

### Early compact KV residency

Estimate 0.14 h. For 128 local rows and 2048 selected positions in
a 512-token window, packed K/V and exponent reads use 640 bytes per
position or 0.64 µs/token of DRAM time at 512 GB/s. Read each pair
once into the unused tail of TEMP, which otherwise stores the page
table. Through P32768 only 4096 bytes of the table are live. A
1M-slot layout leaves space for 112 pairs × 1088 bytes per worker,
21504 positions total. Staging 11.7 MB takes at least 22.85 µs
per 512-row window, about 0.045 µs/token. At P32768 a uniform
selection hits 65.6% of the resident entries, for up to 0.375 µs
net saved per query at peak rates. Keep the first 4096 and newest
17408 rows in L1. No extra CB allocation. Do not stage anything
after 32768 positions and leave the cache rows in their original
BFP8_B representation even for the current window.

Initial build and host validation took 0.08 h. A mock NoC address
test checked shuffled pages of 32, 64 and 128 rows and table buffers
of 32, 64 and 128 KiB. All 600810084 K/V addresses including their
exponents matched the original mapping, including odd partial pairs,
L1 cache misses and the transition at position 32768. The extra barrier
runs only when staging and follows the existing cache write barrier.
Long contexts pay a per-address test of the staging bit.

### B1 asynchronous index-key reads

Estimate 0.10 h. The tp_digits job 1797603113 spent 190.26 µs on
the 1M scan and 27.02 µs at 32768. BRISC waited for scores for
82.24 µs and 13.48 µs respectively. At 512 GB/s the 64 MiB TP shard
and 8 MiB local stream each need at least 131.07 and 16.38 µs.
The 128 blocks at 1M each cost 256 cycles for four HiFi4 matrix
products or 24.27 µs of compute per worker at 1.35 GHz. Target
15–30 µs at 1M and 2–5 µs at 32K. Keep two 8192-byte key requests
outstanding on each score worker with a separate transaction ID
for each slot. Use the same four-slot 32 KiB key queue as heads_tag.
For tp_stream restrict the pair buffer to its true maximum. Up to
65535 keys each of 64 workers handles at most 1024 positions.
Longer contexts divide the 32-key pages across four ranks and then
64 workers. At 1M this is only 4096 positions per worker. The later
TP merge needs 128. At that capacity the reduction in pair scratch
saves 96 KiB per worker for a net 80 KiB saving.

Implementation and host checks took 0.02 h. The compiled worker
partition functions covered all 255852736 participating stripes
at every count from 1 to 1048576. A state enumeration checked 57027
queue states across zero to 128 key pages, including all page ring
wraps. No read slot could be reused before its consumer released it.
Compare tp_digits against tp_stream or all_digits against all_stream
with projection schedule 2. These are opt-in modes.

### Unpack compact K/V once for early windows

Estimate 0.18 h. A 512-token window at P4096 gives each active
query 2048 selected entries, reading 1024 tiles through the
dequantizer. At 1.35 GHz, 64 active owners each handling two
queries and sixteen values per cycle, this costs at least
0.190 µs/token before setup overhead. Use the inactive upper
part of the page table to hold 56 BF16 token pairs per worker
from the normal BFP8_B unpacker. At most 10752 positions fit.
An extra DRAM read of 5376 pairs costs at least 11.42 µs per
window at 512 GB/s. After the usual cache barrier unpack a
maximum of 56 tiles per worker once, then use the two BF16
data movers. The lower bound on this unpack is 2.65 µs per
window. Both data movers still read the complete selected K
and V values. Target 0.3–0.7 µs/token saved through P10752
(25–60 ms of a 32K prompt). Longer windows take one branch
and may also use the independent packed residency variant.

Implementation and host checks took 0.04 h. Across all active counts
through 10752, the CPU mock matched every staged row lookup (57808128)
on a shuffled page table, and every K/V input and exponent mapping
(39847936) for dense, sparse and partially occupied gathers. The
address-only test does not model the packer's arithmetic, which
still needs the device bitwise window comparison. Enable with
--expand-compact. When used with --resident-compact, the latter
takes over after 10752 positions.

### Order long B1 TP candidates by local position

Estimate 0.16 h. For 128 projected queries from all eight captured
layers of 1797603235, CPU emulation at P811008 found up to 889 of
2048 rank-local winners in one worker, compared with a balanced 32.
Across layers, the median busiest-worker chronological ordering took
1811–3862 comparisons and 716–1274 shifts. Assuming nine issue cycles
per comparison, seven per shift and twelve per output pair, this costs
18–36 µs before writing the packets. A 4096-element stripe has a
128-word presence bitmap and needs 16 KiB of score storage indexed
by position. At 32 cycles per winner plus 1520 cycles per full bitmap
this could save 11–23 µs on the busiest worker at 1.35 GHz. The lower
bound at 889 winners for just two stores and two loads is 2.63 µs at
one per cycle. Reuse the idle 32 KiB KV queue until the global prefix
barrier, keeping the small-list path and output packet order unchanged.
Do not use this direct mapping for the rank merge, whose explicit
positions can span the whole prompt.

Implementation and CPU validation took 0.03 h. The 64-thread
selector mock checked 9668605 synthetic scores, including 1M identical
keys, and 6488064 emulated scores from the first captured row at
P811008 in all eight layers. The ordered packets yielded identical
final IDs in every rank relative to the control, and their contents
matched a separate stable CPU top-k. The tp_bitmap mode uses the
existing synchronous reads and tp_stream_bitmap adds the two-page
pipeline. When every replay variant uses TP, compare against
tp_filter_dual to preserve the original chronological output order.

### Interleave two direct score rows

Estimate 0.13 h. Job 1797604326 with 32384 history tokens and a
384-row BF16 window consumed 524.3 µs in the odd-row selector and
518.1 µs in the even one, running concurrently. Each processes
16384 scores in a full window, about 43 cycles per key at 1.35 GHz.
At one scalar memory instruction per cycle, reading a score and
counter then storing both has a 48.5 µs floor. Index-key DRAM traffic
at 512 GB/s takes at least 393.2 µs on this layout and the FPU
products alone take 48.55 µs per worker. Saving ten issue cycles per
key could remove up to 121 µs per window and about 40 ms over eight
layers through a cold 32K prompt. At the last compact window the
three-shard layout reads roughly 21845 keys per processor. Interleave
two independent row histograms and avoid sign branches, preserving
every in-row read/modify/write order and the IEEE signed-zero rule.

Implementation and host checks took 0.04 h. A mock checked 1904826
output key words, including 7999 full tile pairs, and all histogram
bins under repeated keys, branch-cut values, both zero signs and
partial score pages. Clang RV32IM+Zba+Zbb generated a branch-free
paired inner loop, issuing both independent counter loads before
either increment. Use --interleave-rows on a paired direct scan.
The long sparse selection path keeps its original histogram logic.

### Chronological tiled scan

Estimate 0.24 h, implementation and host checks 0.12 h. Correct the
nominal HiFi4 bound above to 64 cycles per 32×32×32 tile product.
Four products per 32 index keys cost at least 256 cycles. With 96
workers arranged as 16 groups of six stripes over eight queries,
1M takes 5462 pages × 256 / (1350 × 512) ≈ 2.02 µs/token.
The score microprobe in 1797605006 measured 1199 cycles/page for raw
keys and 637 for pre-tiled keys. At 811008 the difference corresponds
to 3.43 µs/token vs 8.85 µs/token waiting on scores in the critical
worker of 1797605044. Saving all 562 cycles at every page would remove
4.44 µs/token at 1M, about 18.6 s across eight layers of cold prefill.

The experimental --tiled-scan reuses the existing tiled BF16 index
cache and preserves the DRAM shape, physical page mappings and multicast
packet sizes. Even and odd score columns now represent even and odd
positions. The four-head refinement reads eight keys per 4 KiB, using
aligned reads and a 32-byte skip for odd positions. Host tests passed
4096 shuffled refinement batches and 100000 band-screened pages,
including tails, signed zero and negative scores. The device probe
checks all selected positions and outputs against row-major keys.

Tiled tp_digits decode compatibility, estimate 0.06 h, actual 0.02 h.
At 1M an index worker processes 128 pages with a 24.27 µs math floor,
and a TP4 shard requires 131.07 µs DRAM time. The 1199→637 cycle
microprobe difference applied to every page would amount to 53.29 µs
per worker, but it used eight queries and earlier tiled decode showed
little improvement. The aim here is to preserve the decode selector
when testing tiled prefill. The 64-thread-per-rank host harness
matched all 2048 selected positions in order on 9668605 scores,
including ties, partial pages and the transition at 65536 tokens.

### Starting shared reads after 8192 positions

Estimate 0.09 h, implementation and CPU validation 0.04 h. The pilot
replay in 1797605578 took 17.21 µs/token at 262144, of which the
critical worker spent 10.37 µs/token scanning and 2.58 issuing reads.
For a 512-row full window, directly fetching 32768 BF16 index keys on
each of 96 cores costs at least 3.072 µs/token at 512 GB/s. Starting
the 16-reader multicast after 8192 keys per worker instead reduces
this floor by 2.16 µs/token after accounting for the shared reads.
Additional synchronization may offset the savings.

The --early-stream probe requires a recent-key pilot and the original
32768-position configuration. At starts of 262144 or more it moves
the 32768-key cutoff into the shared part and reuses the final
checkpoint's temporary storage. Every reader reaches the same physical
page before exchanging counts. Replay the extra 0–14 score pages from
that storage in order, after deriving bounds from the original subset.
Partial windows continue to read directly. A host model checked 48980
rank and position schedules, alignment at all legal starts through 1M,
and 18041344 deferred FP32 score words across both checkpoints.

### TP bitmap with a padded page table

Estimate 0.08 h, implementation and host verification 0.04 h. On the
layer 30 capture at 811008, job 1797606164 returned identical
ordered IDs and heads with tp_digits, tp_bitmap and tp_stream_bitmap.
Trace times were 398.567, 345.176 and 344.715 µs. A benchmark replay at
1M with feedback tokens can pad a 32-token table to 32800 pages.
At that bound the BF16 index-key DRAM floor is 131.20 µs per rank.

The separate tp_bitmap_pad probe requires B1, block size 32 and at
most 32800 table pages. The TP4 scan holds up to 262400 keys per
rank under the existing 19-bit count mask. A stripe has at most
4128 keys. The 4128 scores and 129 bitmap words fit in the original
32 KiB KV input buffer before any gathers. The original selector
limits and the 14 tag phases remain unchanged. Host checks covered
every active count through 1049600. Tiled and row-major score streams
both matched 13768832 simulated scores against stable CPU ranking
and the previous selector's exact emission order, including all
ties, mixed signs, a concentrated 129th page and partial pages.

### Group local completion of DSA output rows

Estimate 0.18 h, implementation and host checks 0.04 h. With eight-row
pulls, two links and 32 receivers, 1797605626 measured 368–381 µs per
384-row output projection including fabric and residuals. The matrix
floor at 24 workers is 12 × 32 × 96 × 64 / (24 × 1350) = 72.82 µs.
Two senders each inject one local and two remote 6144-byte writes per
assigned row. At 32 bytes/cycle this takes at least 81.92 µs. If each
completion barrier exposes 350 cycles of latency then replacing two
with one saves 24.9 µs per window, about 17 ms over eight 32K layers.

The --dsa-publish-rows option uses groups of 2, 4 or 8 only on DSA
exits with 64-row panels and two links. Each sender waits for a whole
group in its existing CB15 and preserves fabric order. Its completion
barrier precedes both the local notifications and the release of all
source pages. The group divides the read burst, the two-burst ring
and each 32-row heartbeat interval. No additional ring or CB alias
is needed. --dsa-exit-workers 64 halves the per-worker depth in CB4.
Every receiver and sender still allocate CB4 followed by CB53 with
identical depth and addresses. A host simulation checked 165888 row
transfers across both links, all four ranks and 64–512 rows, including
ring wrap, local address, notification order and heartbeat spacing.

GDP and MoE use the same sender but have separate stream credit and
L1 reuse conditions. The DSA option intentionally excludes those
windows. Keep the existing one-row sender for the diagnostic control.

#### Adjacent projection experiment

For a 384-row window, 1797605626 spent about 380 µs on each projection
including normalization and communication. The FPU floors on 24 workers
per projection are 164 µs (W1) and 73 µs (W2). A 16/32 split would leave
at least five W1 columns on one worker per bank and a 273 µs lower bound,
or 328 µs preserving the three-column weight layout, to bring W2 to 55 µs.
The 24/24 split keeps the weights and K order unchanged. Six passes over
W1/W2 and transfers of mixed, partial, projected and residual rows cost
about 174 MB or 340 µs per combined call at peak DRAM bandwidth.
A 550–630 µs combined time could save 75–120 ms in 8 layers × 8 chunks
of 4096 × 9 adjacent pairs. Estimated 0.40 h, about 0.24 h to host checks.

The optional `--overlap-projections` pairs equal 384- or 512-row windows.
The current attention finishes before W1 may reuse projected rows. W2
reads mixed rows and publishes its partials for the current residual while
W1 consumes the next residual via 32 shared helpers and 24 LayerNorm
workers. Each 64-row panel uses existing producer counters on disjoint
sets. CB52 has 32 rows per worker. Helpers register the full current rank
bundle in CB4 with private CB53 arrival counters before computing entry.
They consume it only after the final entry panel. The last projection
and irregular boundaries retain the serial schedule. Cache updates stay
in original order. All scheduling happens before capture.

Host descriptor checks covered both window sizes at offsets zero, 256 and
the last pair ending at 4096. The 106 roles have disjoint mover cores,
five semaphore slots and at most 700416 bytes of circular buffers per
core. All CB52 producer and consumer base addresses match, as do CB4/53
across receivers and senders. For 4096 rows the short schedule takes 24
calls instead of 33 and the long schedule 17 instead of 24. The window
test checks exact normalized inputs, residuals, updates and both caches
during replay at full and partial counts.

### Reusing disjoint pilot counts

Estimate 0.12 h for workload modeling and 0.26 h for the implementation
and host checks. About 0.11 h total through host validation. On the eight
811008-token captures, 1797607443 took 35.32 µs/token in attention. The
critical scan averaged 28.05 µs/token and consuming candidates including
selection took 13.08 µs/token across direct and shared reads. The four
128-wide index products cost 256 cycles per 32 positions, or about
1.56 µs/token on 96 workers here. With 32 queries per layer, a CPU
model using approximate FP32 scores found 29513 surviving candidates,
9165 screened bands and 9.4 compactions on the busiest processor per
group of eight queries. Retaining three fine groups and all 32 coarse
counts gave 17757 candidates, 6254 bands and 2.4 compactions. Reusing
all fine counts would give 17471, 6171 and 2.2 respectively. A 4–6 µs
reduction looks possible before extra bookkeeping and NoC delays.

The opt-in `--pilot-carry` uses `--sample-blocks` with `--fast-cutoff`.
Worker zero samples the suffix of logical shard four. Workers one to
five sample adjacent pieces of shard five. On each reducer and each
data mover, one 900-byte record fits in a private 1024-byte half of
MASK. No Q mask is populated until the final ID list arrives. The
record stores counts for each true shard, clipped at 2048, for all
coarse bins and for the crossing fine group and the next two groups.
The pilot requests at most 384 bytes per peer for fine counts using
the same barriers. Subsequent rounds reuse only local evidence.

For each true shard require its live exclusive end to be at or before
the first sampled key. Otherwise mask out its pilot contribution. All
eligible sampled keys have the same scores when scanned in order. Thus
at every edge we have a lower bound on the number of distinct keys at
or above that edge. A shard can later retain 2048 or fewer, so add
the disjoint counts **before** capping each shard's total at 2048.
An omitted fine group can only lower the bound, reaching at worst
the low edge of its coarse group. Earlier cutoffs are monotone. Keep
the existing 96 replacement entries and 8193-key margin for refinement.
No new positions are emitted by the pilot.

Host C++ tests asserted disjointness over 58777208 combinations of
exclusive end through 1049600, seven checkpoint distances and eight
sample configurations. All 24000 packed reductions agreed with a
scalar capped histogram including ties, empty lists, saturated bins,
both mover halves and all four disjointness masks. Results stayed
between live-only and full disjoint quantiles. A concurrent host mock
ran 96 groups of 12 processors through four checkpoint broadcasts
with 21318439 keys. Each threshold was shared, conservatively bounded
and retained survivors in input order. Device tests must additionally
compare the final selected IDs, attention outputs and integrated caches.

### Split compact suffix scans on 384-row windows

Estimate 0.20 h, through CPU checks 0.08 h. In 1797607711 the
4096-row chunk ending at 32768 took 0.636 s. The next chunk took
0.908 s, an increase equivalent to 8.3 µs per token per DSA layer.
At 32768 keys, scanning 24 groups per chip at 256 bytes per key
costs at least 393 µs per 384-row window at 512 GB/s. Each worker
scores 256 pages at 256 cycles of HiFi4 matrix work per page, a
49 µs floor. Above 32768 a single processor used to compact all
four rows on its own. Splitting that work could save 2–4 µs per
token on a 384-row window. These windows cover 1536/2048 and
3840/4096 rows of the respective chunks.

With `--split-suffix`, after position 32768 BRISC retains rows 0–1
and NCRISC takes rows 2–3. Each processor consumes the same score
tile through the existing pair of LOGITS descriptors. Both retain
the exact per-row pass order, including all tie breaks. BRISC has
the first 72 KiB of CUTOFF for counts and scratch. NCRISC uses
80–128 KiB for its own histogram, 2048 selected IDs and up to
8192 candidate positions. The upper 128 KiB holds score rows 2–3.
Each row has its original private 8 KiB ID slot. BRISC waits for
the existing semaphore 4 before packing and merging. No additional
CB, semaphore or launch is needed. Short windows retain direct
even/odd selection with one mode branch. Groups with fewer than
four valid queries retain their original single-processor path.

A concurrent host harness compared 21382066 scores across 1120
per-shard rows, including partial and full groups, lengths from
32769 through 262143, signed zero, tied and monotone scores.
All selected sets matched a stable CPU sort. The hash over both
scores and ordered IDs was identical for one processor, two
processors and two with interleaved direct rows enabled.

### Extend compact suffix scans to the other window sizes

Estimate 0.10 h for 512 and 0.12 h for 128/256, plus 0.03 h for
cross-window order checks. Implementation took 0.03 h and 0.07 h,
respectively. CPU order checks and descriptor audits took 0.03 h.
At 32768 keys, T128 and T256 have 16 and 32 local query groups
per rank. At 256 bytes/key that is 134.2 and 268.4 MB of index
traffic, or at least 262 and 524 µs at 512 GB/s. T512 has 32 such
groups. Scoring 256 or 512 pages per worker takes at least 49 or
97 µs. T512 covers a quarter of a T2048 prompt and T256 covers
one sixteenth of T4096. These options leave T384 unchanged.

Use `--split-pair-suffix` for T512 Q4/S2 and
`--split-small-suffix` for T128 Q2/S4 or T256 Q2/S2 in
`prefill.trial`. The low-level check uses `--split-suffix` for
all supported layouts. T512 uses the same two-row assignment as
T384. The direct exchange still has three handoff steps, while the
compact exchange stops after its first notification. At Q2 only
the second row of a complete group beyond 32768 moves to NCRISC.
Each 112 KiB score row has 28672 slots, including 2048 carried
winners. One row occupies SORT and one the top 112 KiB of CUTOFF.
Each mover gets 8 KiB of histogram, 8 KiB of selected IDs and
56 KiB of temporary indices, exactly filling the remaining 144 KiB.
All sizes keep existing data buffers and semaphore counts. Q2 adds
a second consumer descriptor for the same logit tile storage.

Across the four layouts, 2736 per-shard rows with 71162792 scores
produced identical winner hashes with and without a split, and all
sets matched stable sort. A second test of the full ordered merge
used 96 shared query cases at the first and last row of each group.
Across the four layouts all ordered ID hashes matched, including
partial pages, ties and signed zeros up to length 262143.
With 4224 table entries the mocked T128/256/384/512 descriptors
used 602112/602112/757760/626688 bytes before and after the change.

### Place the last threshold before the recent samples

Estimate 0.08 h, implementation and host checks 0.05 h. In 1797608900,
`--pilot-carry` brought the P811008 replay mean from 35.32 to
29.34 µs/token across eight actual layers. The longest scan dropped
from 28.05 to 22.36 µs/token on average. Every selected ID and
attention output matched the full selection control. The HiFi4 score
floor at this prefix is 1.56 µs/token for 384 workers doing 256
cycles per 8-query, 32-key page. More sample blocks alone did not
help in 1797609020, where 12 blocks took 37.07 µs/token.

The opt-in `--pilot-tail 81920` moves checkpoint four from 131072
keys per shard to 81920. This keeps the sampled ranges disjoint from
the running histogram for more of the middle of a long prompt.
The number of checkpoint slots and the amount of storage stay fixed.
The fourth exchange is now reached at shorter contexts. Across 256
FP32 replay queries at P811008, simulated peak candidates fell from
17757 to 13770, screened bands from 6254 to 5275, and compactions
from 2.4 to 0.2 per slowest shard. That suggests a potential 1–3
µs/token gain. Near 1M, the old checkpoint can already retain all
samples, so the earlier timing merits a separate measurement.

A CPU test checked 13644709 disjointness masks, 24000 quantile
reductions, and 590064 rank schedules with and without earlier
multicast, across all six candidate timings. Page alignment and
eligibility were checked for every full-window start through
1048064. Mocked descriptors had identical storage and semaphore
counts for all timings and the original schedule.

### Avoid writing IDs before the first suffix compaction

Estimate 0.13 h, through host tests 0.08 h. Job 1797610058 passed
all 2048-row comparisons from P0 to P131072 with the split 384-row
suffix. The first full suffix window at P32768 cost 9.585 µs/token,
up from 5.134 at P30720. Each 384-row subwindow has an index-DRAM
floor of 393 µs and 49 µs of HiFi4 work per worker at this boundary.
Each data mover ingests about 16384 scores. Reading each score and
histogram counter and storing the key and counter costs at least
48.5 µs at one scalar memory instruction per cycle. RV32IM Zba/Zbb
compilation of a full eight-key loop suggests about 14 instructions
per score for direct histogramming versus 18 to append plus 8 to
build the histogram separately. At ten cycles per key saved, the
opportunity is 121 µs per window before overlap.

The optional `--implicit-first` works inside the selected split
suffix layouts. Until the first compaction every finite key beats
the initial zero floor, so its candidate position equals its local
offset. Each row uses the first 8 KiB of its unused candidate-ID
array to count keys. The first compaction or exact fallback now
writes only surviving positions after the crossing bin is known.
Later batches use explicit IDs in the same storage. No additional
CB, semaphore or launch is needed. This is specific to the two- and
four-query suffix kernels. The six-shard kernel can start with a
positive pilot threshold, and its candidates need explicit IDs
as soon as the first key is filtered.

The host harness compared both selectors and a stable CPU sort over
71162792 scores. All per-shard lists matched, as did the final ordered
ID hashes for all 96 shared edge cases across the four window sizes.
The descriptor audit covered table widths through 32768 pages with
local KV disabled above 8192 pages and preserved all CB sizes.

### Exit radix selection early on a repeated key

Estimate 0.15 h. Implementation, host measurements and checks took
0.08 h in addition to 0.06 h estimating cutoff occupancy. With
`--repeat-exit`, whenever at least 512 candidates remain after an
initial digit, compare their complete 32-bit ordered keys. A single
mismatch continues normal radix selection. If every key matches, the
remaining passes would preserve the entire candidate list in its
current order. Emit the first positions needed after the previously
selected winners. This works for the split direct selector and for
explicit candidate lists after compaction.

On the host, combine the first 384 captured L39 queries with the
first 32768 captured index keys. Compute FP32 scores with causal
windows ending at the lengths below. These are proxy measurements
of tie frequency. The query positions come from longer contexts.
The table shows queries taking the early exit and the largest
verified equal-key list among them for each capture.

| Last key count | P262144 rows | Largest | P811008 rows | Largest |
|---|---:|---:|---:|---:|
| 4096 | 377 | 3640 | 382 | 3947 |
| 8192 | 147 | 7472 | 289 | 7850 |
| 16384 | 24 | 15302 | 64 | 15533 |
| 24576 | 6 | 23060 | 18 | 23242 |
| 32768 | 0 | 0 | 8 | 31166 |

On the 31166-key row, even with the second histogram ready, the
original three remaining passes require at least 3 loads/stores for
each scatter and 4 for each of two histogram updates per key before
the final tie. Verification reads two words per candidate and copies
at most 2048 IDs. At a single scalar memory operation per cycle,
removing 12 such instructions per key represents about 277 µs at
1.35 GHz. At 55 cycles saved per key, a slow 384-row window could
recover about 1.27 ms. Most other layers rarely have these ties.

The two-processor C++ mock matched original ordered IDs over 7000
synthetic cases and 120996523 keys in each of two scatter modes.
It included single differing keys at the beginning, middle and last
two positions. All 3840 proxy rows agreed with the original order
and a stable CPU sort for the winner set. The 71162792-score suffix
suite retained identical IDs and hashes. The device option
`--compare-repeat-exit` reuses identical inputs for both selectors
and checks the full outputs and rank-local IDs against the control.

#### Fourth multicast slot for the six-shard scan (opt-in)

Estimated 0.12 h for the model and 0.10 h for implementation and host
checks. Actual ~0.05 h each. Job 1797610569 at P811008 spent 13.82 µs
per query in the critical worker's shared span, including 5.05 µs issuing
and waiting for arrivals, 0.89 µs for barrier and credit, and 5.86 µs
consuming and selecting. After the first 32768 unshared keys, one worker
consumes about 102400 shared keys. At 43.2 GB/s, the 26.2 MB of multicast
input needs at least 1.19 µs/query for one packet per payload or 3.56
for three. The HiFi4 floor for 3200 pages at 256 cycles per page and
1.35 GHz is 1.19 µs/query at T512.

A discrete event model replayed 128 proxy rows from each of eight captured
layers. It includes screening, compaction, reader skew and the credit
dependency before a loader can reuse a slot. With 1199 cycles of service
per raw page, 1800–2500 cycles to issue a pair and a 1600–3000 cycle
credit delay, the modeled mean maximum shared span fell from 11.00 to
10.83 µs/query with 16 readers, 10.74 to 10.63 with eight and 12.24
to 12.01 under heavier screening. Device timings are still needed.

`--four-slots` moves IQ into an independent 8192-byte CB. This frees
all of SUMS for four 16 KiB payloads while retaining Q at its base after
the scan. Q waits on Q_RM, which the reader publishes after the final
arrival even when a consumer detaches. SUMS has one common base on
loaders and consumers. Descriptor checks for 96 consumer cores predict
an increase from 745536 B (audit 1797603142) to 753728 B. One additional
credit word uses existing semaphore 7 on the disjoint loaders, with the
other credits at 8–10, arrival at 11 and registration at 12. No extra
launch or program semaphore is allocated. Quarter groups remain disabled.

Host schedule checks for three and four slots, eight and sixteen readers,
aligned pilot tails, streaming, no pilot and detachment passed 49172
rank/offset schedules per configuration plus all starts through 1M.
Across eight configurations they checked 9579592 published payloads,
88588024 completed reads and 153518 departures.

#### Replay recorded K/V values through BF16 storage

The optional `--expand-replay` mode requires a replay capture and excludes
`--compressed`. It isolates the cost of changing storage. It cannot measure
the accuracy benefit of full-precision incoming K/V. At T512 each chip
owns 128 queries. A full BF16 gather of 2048 keys and values per query
has a DRAM floor of 524.29 µs at 512 GB/s, or 1.024 µs/token. The split
packed path issues two reads of 256 data bytes plus a 64-byte exponent
group per row, for a 0.640 µs/token floor before conversion.

This test expands each saved pair into BF16 and verifies that repacking
recovers the original bytes. It verifies every rank's projected K/V
against the captured live rows before replacing just those columns with
the expanded values. All previous comparisons of recorded mixed outputs,
ordered IDs, references, page writes and full cache contents remain.
The host check took about 0.04 h including implementation. All eight
811008-prefix captures and 512-row extensions round-tripped exactly,
covering 6492160 rows and 3531735040 packed bytes.

#### Encode ordered direct keys during SFPU blending

Estimated 0.12 h, actual ~0.05 h for implementation and host checks.
Job 1797612290 at P32384 took 402.58 µs/window for 256 score pages.
Odd/even processors spent 320.69/316.09 µs consuming 16384 scores
apiece concurrently, about 26 cycles per key. The HiFi4 floor for
four tile products per page is 48.55 µs. Four scalar memory operations
per key at one per cycle would also cost 48.55 µs. Replacing the load
and six ordering instructions with two loads and an XOR could save
48.55 µs per T384 window at full length or ~16 ms across all eight
layers of a cold 32768-row prompt, subject to SFPU and L1 contention.

The optional `--sfpu-keys` uses the second and third head slots after
the last weighted sum of four heads. The SFPU calculates the same
integer key as the scalar processor, including mapping -0 to +0. For
key k, write a = (k & 0xfe7fffff) XOR 0x40800000 and b = k XOR a.
Bits 24–23 of a are 01 and bits 30–29 of b are 10, so both are normal
FP32 words regardless of k. Only full pairs of chronological rows in
the direct scan use a XOR b. The original score stays in the first slot
for suffix, boundary and partial processing. L1 allocation is unchanged.

An integer host model checked all 4294967296 input bit patterns for
normal payloads and exact reconstruction. The paired CPU mock matched
1904826 stored keys and all bins, including 7999 accelerated pairs.
The Blackhole compiler accepted the helper and generated identical
assembly to the original blend with this feature disabled. Clang for
RV32IM Zba/Zbb reduced the inner 16-key group from 208 instructions
to 144 before loop maintenance. For device comparison, add
`--sfpu-keys` to 1797612290 with `--check-transport`.

#### Consume multicast K directly on the score processors

Estimate 0.13 h, actual ~0.05 h to host results. At P811008 in
1797610569, issuing and waiting for shared traffic took 5.05 µs/query
on the critical worker, plus 0.89 in barrier and credit, within 13.82
µs/query for the shared interval. Copying 3200 shared 8192-byte pages
through a 43.2 GB/s NoC port costs at least 1.19 µs/query before
overlap. The HiFi4 floor on those pages is also 1.19 µs/query, and
the 1199-cycle raw score microbenchmark gives 5.55 µs/query.

The four-slot mode already reserves the full 65536-byte SUMS allocation.
`--consume-multicast` adds a BF16 view with 32 tile slots. NCRISC
publishes the two pages of each pair there, immediately after arrival.
The compute kernel consumes the pilot and the two private intervals
from IK_RM, and the central interval from this view, with the same
tilization on every page. No extra storage is allocated. A credit
follows the second page's score, proving the tilizer is done before
reuse. One pair of lookahead leaves three effective slots. Detachment
is excluded so all processors can derive the exact queue schedule
from the same launch metadata. The partial-window fallback never
publishes to the new queue.

Modeling three effective slots, no detachment and a decrease from
590 to 140 cycles of transfer overhead per pair gave a 0.45–0.81
µs/query reduction for 16 readers or 0.96–1.35 µs/query for eight,
depending on the issue and credit delays. The host schedule test
ran 49172 rank/offset combinations at each of 16 readers, eight
readers, and 16 with an earlier stream. It checked all prefix lengths
through 1M. A second simulation checked 303677121 score pages and
81025518 credits, including partial windows and every shared-range
transition. Descriptor mocks checked the common CB base and unchanged
753728 B high water. Test with the P811008 replay of 1797610569,
replacing `--detach-at 3456` with `--four-slots --consume-multicast`.
