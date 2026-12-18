Current item: Repair resumed generated history and implement large expert chunk | Started 2026-12-18T11:05:40Z | Next: Qualification of 4096-row prefill and interleaved served sessions | B1 32768 decode DRAM utilization: 65.523% forward, 65.325% with sampling (seeded KV)

# NemoChonk Nano 95B A7B on QB2

## Checkpoint at 10:59 UTC, 18 December

Validation is in progress on all four chips. These checkpoints span different commits. Each decoder block is one program. Prompt attention uses three programs per window as detailed below. Final release measurements will use one configuration.

| Outcome | Evidence to date | Open work |
|---|---|---|
| Sampled decode on seeded KV | B1 4096/32768 took 7.975/8.294 ms (66.51/65.33%) at 094299949d. B1 at 1048576 took 12.185 ms (54.89%) at 78a7ef7c41. B16 4096/32768 took 24.156/25.296 ms (64.06/64.23%) at 3e53171bcc. | Close residual gaps, particularly long attention. |
| Cold prompt through adapter | 3e53171bcc T128/4096/32768 in 0.06131/0.65928/5.62928 s (3.96/11.99/11.40% FPU). | Close the 4K and 32K TTFT gaps and measure 1M. |
| Served | f98efb14b5, 128 in and 128 out at one user, 127.67 tokens/s and TTFT 69.66 ms (COMPLETE). At 16 users 41.98 tokens/s/user and 574.92 aggregate. Zero host samples. At 9934742435 with host prefill sampling, 4096 and 32768 TTFT 0.688 and 5.848 s. | Complete sweep and API qualification. |
| FP32 comparison | At ea713c356b in the BF16 KV pool, short and 32K mean KL 0.002324 and 0.001828, top-1 agreement 98.76% for both. Agent after 33811 tokens KL 0.001987, top-1 98.83%. 5651ff8f66 in compressed KV pool passed all three. | L61 fixed and all 196 expert checks passed. Verify sessions and 1M. CPU 1M reference in progress. |
| Served evaluations | GPQA 10/10 (95% Wilson 72.25–100%), SWE Verified 2/2 (34.24–100%) on two checkpoints. [Setup and model card search](eval/notes.md). | Rerun on final defaults, GPQA 198 and SWE 100. |

The [board ledger](device_jobs.csv) links job IDs below to model commits, command lines, exit status and measured device hours. Time, cost and decisions follow in the experiment record.

## What executes on the chips

- Decode uses one MeshProgramDescriptor per layer for each physical batch 1/2/4/8/16. A layer contains its residual read, normalization, projections, recurrent or KV update where applicable, routing and expert computation where applicable, TP reduction and residual write. The shortcut reads the preceding mixer's input in parallel with the shared branch reading its output. There is no fallback graph of primitive operators.
- The trace also includes one TP embedding lookup and exchange before layer 0 and one final residual mixture, normalization and sharded vocabulary projection after layer 71. These use their own worker layouts and exchange protocols. The projection spans 262144 logits, which must be available as a result for teacher scoring and host policies. A separate token sampler reads these shards when requested, performs the global probability calculation and updates token slots and positions. This stage varies with the requested controls. A cached prompt chunk without a final token skips the head and sampler. Device input copies, result copies, and optional recurrent snapshot save/restore depend on host admission and cache ownership, so run at request boundaries.
- Each ordinary physical prompt chunk uses one fused GDP, dense or MoE program per corresponding layer. Sparse attention has three programs per window. The first contains residual mixing, normalization and projections. The second inserts cache rows, scores, selects keys and computes sparse attention. The third contains the output projection, TP reduction and residual. The sparse stage needs the projection workers and their L1 space for query and key data, candidate lists, and exchange. Co-residency would remove over a quarter of the search grid (see early design record). The standard 2048-token chunk uses one 512 and four 384 windows. The six-shard path uses four 512 windows. At T32768 eliminating two launches per standard window at the measured 5.88 µs gap would recover ~7.5 ms. Eliminating the write and read of 3328 BF16 projected and mixed elements per row per layer would remove ~3.49 GB/chip, or 6.82 ms of bandwidth at peak. Losing a quarter of the parallel workers for a 1.41 s stage is unlikely to pay for this. A 1-token prompt continuation uses the decode stack.
- For three or four independent short prompts packed into 512 rows, the dense and expert programs span all four 128-row segments. Each recurrent and attention segment uses its own complete layer calculation, positions and slot mapping, preventing state and KV mixing. Unused segments suppress cache writes. The vocabulary projection selects each segment's final valid row. All study-only omissions are excluded from validation and serving.

## Environment and decisions

- Host qb2-120-p04t08, 4 Blackhole chips on p300c, firmware 19.8.1.0. Initial available memory 226.6 GiB and local disk free 2.0 TiB. Empty device holder list. Standalone systemd job, slurmd disabled and dead, no running daemon or allocation. A stale Slurm configuration lists the host but scontrol fails loading select/graph. The watcher restarted at 01:13:08 UTC without reboot.
- Codex gpt-6.3-astra. See [frozen spec](run_spec.json) for upstream and bringup-base commits. The plugin (0.1.0 editable) installer built vLLM 0.32.0+empty from the pinned PyPI source release. Its generated _version.py has no commit field value. Verified the v0.32.0 tag [5df63a7203cdb9328d824a27b682e77c7b9928be](https://github.com/vllm-project/vllm/tree/5df63a7203cdb9328d824a27b682e77c7b9928be) by comparing its 2641 Python sources under vllm/ with the installed files byte for byte. All match. Only the generated _version.py was extra. Plugin changes are listed below.
- Source study (0.05 h planned, 0.041 h elapsed). DeepSeek V3 B1 decoder_block uses role-specialized RISCs, L1 gather, multicast and per-rank fabric setup within a MeshProgramDescriptor. Gemma4 custom_ops provides the simpler single-program descriptors. This model has 32 GDP and 8 DSA mixers, 4 dense FFNs and 28 shortcut MoEs. Each shortcut reads the pre-mixer streams and its shared expert uses post-mixer streams. The 72-sublayer pattern stores E parameters under the preceding mixer key.
- Probe (0.2 h planned). Measure 96 MiB per rank (196.608 us nominal), varying reader count and barrier interval before committing to a projection layout. Empty program replays bound dispatch cost.

## First fused dense layer design

Estimate 1.5 agent h. Each of four FFNs reads 2 × 3072² BF16 per rank, a 73.728 µs DRAM floor. TP splits the intermediate dimension. Aim to hide the input norm under W1 and W2 prefetch under activation exchange, removing at least two dispatches. Reuse GPT-OSS's bank streamer, rank-ordered multicast sender and flat tiles. One core mixes three resident residuals and applies RMSNorm (6 KiB gamma). In parallel 24 workers stream contiguous weights from 8 banks, four output columns each. They consume a 6 KiB normalized vector, apply clamped squared ReLU, exchange 256 bytes per producer with every peer in L1, run the second projection and gather to one 6 KiB partial. The sender opens in parallel. Once all ranks arrive the boundary core reduces in slot order and updates all three streams. 1×32 activation tiles with fp32 accumulation at HiFi4 need at least 12288 cycles per worker for both matmuls, before SFPU and transfers. The dense FFN tests the weight reader, TP reduction and residual machinery needed throughout the model.

Probe result (0.054 h elapsed including recovery, overlapped dense design). 8ab4afd31c failed the generic op tensor count check and triggered a board reset. b0465b86f5 used an aliased passthrough output. At 1350 MHz, 24/32/48/96 readers at depth 32 sustained 381.50/387.51/389.65/403.04 GB/s per chip across the mesh. Empty replays cost 3.383/3.842/4.170/5.881 µs respectively. The 24-reader sweep at depth 4/8/16/32 took 422.447/394.012/306.377/263.862 µs. This is interleaved bandwidth, so also measure bank-local streaming under compute.

### Dense bringup checks

- f82552ca55, 0.01 h expected / 0.005 h observed. GPT-OSS residual helper splits width across 30 cores, which fails for 3072. Kept its flat exchange and replaced the shape-specific allocator.
- d4bf5dff36, 0.01 h expected / 0.058 h observed through reset and cooldown. Hang. Triage showed CB 7 had the mixed input, CB 5 had no gamma and BRISC had one extra NoC 0 response. Both DM RISCs were on NoC 0. Moved the reader to NoC 1 and mapped receive slots directly.
- 91d7815660, 0.02 h expected / 0.0022 h device job. First token, layer 1, all ranks identical. Normalized input PCC 0.9999965, update PCC 0.9999179 but gain 0.959321, output relative L2 error 0.042396. Failed. custom_mm is LoFi only even when the descriptor requests HiFi4. Replace it with standard matmul at HiFi4, 9.1 µs useful compute floor at 1350 MHz versus 73.7 µs DRAM per layer. Estimate 0.08 h for this precision fix.
- 09a2427de96 passed dense layer checks on all ranks at positions 0, 17, 235 and 511. Output minimum PCC 0.9999938, max relative L2 0.004016, gain range 1.000028–1.001824. Traced times for layers 1, 3, 69, 71 were 94.703, 94.525, 95.240, 94.697 µs (77.85%, 78.00%, 77.41%, 77.86% DRAM, including the two projections in the numerator). The fix took 0.015 h with a 9 s device job. No full-model timing or KL is implied.

## Parallel work

- CPU fp32 [notes](reference/notes.md). 512-token goldens complete. Long reference underway.
- Stand-in 0b4275bf3c4, plugin 40de5ec0aedd42e04a43142c5f3d6008f605cce7. Live pinned vLLM TT plugin registered the adapter on P300x2. Greedy tokens matched the stand-in offline at ten staggered users, chunk 128. Seeded 60-bit repeats and unseeded variation passed. The 45 s check exited 0, but vLLM logged a forced EngineCore shutdown. The next dense check closed cleanly before this was identified. Added explicit detection for the subprocess event.
- Plugin changes outside this folder are gated by device_sampler_full_vocab. Extended decode parameter forwarding for min_p in input_batch, model_input, model_runner and async_decode, with tests and documentation. See [serving log](serving/notes.md).
- Evaluation [setup and source checks](eval/notes.md). No matching GPQA Diamond or SWE-bench Verified score found on the pinned card. Neither eval has run.

## GDP

Estimate 1.5 h for projection integration alongside the [recurrent stage](tt/gdp/notes.md). Per chip, a normalized 3072-vector feeds six heads (4632 useful output channels with gate, beta and decay), then convolution and three sequential state updates, then a 384-to-3072 projection and the same TP4 reduction as dense. Input and output projection floors are 55.584 and 4.608 µs per layer. Place the 6 recurrence workers separately and stream output weights during recurrence. Expected saving up to 4.608 µs plus two dispatches per layer. Independent dense and state checks precede full-layer validation.

773f8b6ff9 recurrence-only check took 45.695 µs including the standalone handshake at B1. f599d97db1 B16 on layers 0 and 70 took 608.689 and 607.484 µs. 3f0ea36b14 integrated the projections, state and residual into one program. At B1 all 32 mixers passed isolated checks at positions 0, 17, 235, 511. Output minimum PCC 0.9999925, max relative L2 0.003856, gain 0.997906–1.001519, all ranks equal. Update minimum PCC 0.9999759, max relative L2 0.007409. Mean replay time 120.843 µs (range 120.108–121.378), about 50.2% useful DRAM against 60.693 µs. State advances during timing with fixed inputs. This is an isolated test, with no sequential model claim. First integration through validation 0.068 h elapsed. Main gap is the sequential recurrence. Saved time from prefetch remains to be isolated.

## DSA

First full-layer attempt estimated 1 h. f599d97db1 attention-only tests passed positions 0, 17, 32, 235 and 511, and six mixed rows including one inactive slot. Uses separate projection workers and 64 attention workers. Each rank projects four Q heads and one K and V pair plus replicated indexer (512 Q, 128 K and four mixing scores). Two extra cores normalize the indexer input and key. Their work can overlap the remaining projections. BF16 input weight floor 26.16 µs, output 12.288 µs, B1 indexer key sweep 16.384 µs per layer at 32768, selected prior KV up to 4.094 µs. Aim to hide the output weights behind attention, up to 12.288 µs. Estimate based on per-rank matrix sizes.

19053e563d integrated DSA on all eight layers at 0, 17, 235 and 511. All ranks matched, minimum residual PCC 0.9999420 and 114.496–114.988 µs at 511, including the indexer projections. Integration took 0.087 h through this check. Sparse stage test 923e0f38e9 failed at 4096 (projected relative L2 0.1461). Alternating histogram buffers did not fix it. Score diagnostics isolated a missing odd-column transform. b7a51ff9b4 applied the blend to both halves. Extended synthetic cache tests (no score dump) at 2048/4096/32768 scored 2048/2047/2048 matches out of 2048 selected tokens and took 59.639/64.463/140.238 µs. Max projected relative L2 0.00479. Mixed ties including one inactive row passed. See [attention details](tt/dsa/README.md).

4ef7ba5845 fixed ddd3475377's attempt to use a runtime count as constexpr. Compact GDP standalone B1 30.256–30.498 µs, B16 user groups 58.588–58.615 µs in 19053e563d. Recheck full logits before keeping. de780ca994 passed the stand-in tests again, including clean shutdown. f71700b4f1 sampler standalone on synthetic inputs, greedy B1/B16 27.943/271.756 µs, min_p B1/B16 43.625/500.984 µs.

## Shortcut MoE design

Estimate 3.5 h first integrated layer. B1 each rank reads BF16 shared 12.583 MB, replicated router 3.146 MB and two latent projections 9.437 MB. TP4 BFP8_B expert weights 10 × 1.671 MB, including exponents. Combined floor ~81.8 µs. Use one 8 KiB rank exchange for the shared output and 768-wide expert partials, then a replicated final projection. This adds 3.54 MB (6.912 µs) compared with sharding the final projection but avoids a second dependent exchange. Test measured time before tuning. Stages on separate cores allow shared computation during routing, prefetch of the latent output weights before expert IDs exist, and pipelined per-expert activation delivery.

- 32 workers compute shared 3072→1024→3072, each owning 1 then 3 columns.
- 40 workers independently project the normalized shortcut into 512 gate logits and 768 latent values. 32 also stream routed weights for ten 768→1024 projections, with 24 consumers for the ten weighted 1024→768 products. Hold and reuse weights by DRAM bank.
- The remaining workers produce the routed output, mix and normalize each input, route and reduce. A single sender broadcasts both partials, waiting for the 32 shared and 24 routed producers. Sum at fixed rank order, RMS normalize latent, expand to 3072, then add to shared and update all three residuals.

165482412e first layer 5 at positions 0/17/235/511. The router picked 106 over 4 for slot ten at position 0. Reference scores including the load-balancing biases are 0.0955 and 0.0956. Output relative L2 was 0.002310. Keep exact-ID failure visible. All other positions passed in 24babdb8e3, cached weights, 159.162 µs (51.4% for the operands read). First result in 0.21 h. Run a sweep of all 28 layers, including a counterfactual fp32 gate on device shortcut vectors, estimated 0.15 h to check and cache all expert weights.

### Embedding, readout and sampler

The f97f64e97a unsegmented replicated embedding upload stalled. Triage blocked on the driver's power lock. Terminated our stalled device job after watchdog and reset. acbd541fd7 made diagnostic timeout handling independent of the child exiting. Changed to TP4 sharding and split transfers, saving 1.125 GiB per chip. See [endpoint tests](tt/terminal/notes.md) and [sampler](serving/sampler). B1 906 µs head and 5 µs embedding. B16 1126 and 11 µs. Feedback with real logits, device sampling and lookup passed 194 steps at both sizes.

## Full-stack decode

Plan 1.5 agent hours for traced B1 and logits on short trajectories. Expected unoptimized latency about 11 ms at short contexts from the sum of standalone layer times. B1 scratch has to fit below 1.5 MiB on the fabric core. Reuse L1 allocations between serialized layers. Emit all 72 sublayers as 72 distinct fused programs, plus token lookup, vocabulary head, and sampler. The endpoints respectively consume the sampled token, span the full vocabulary after the last residual, and depend on the vocabulary reduction and generation settings. Keep token slots, recurrent state selection, KV mapping and positions device-resident during replay.

### First full-stack results

- MoE sweep 471c22975f through 6a8dd036b4. 0.196 h elapsed with queue interleaving. 28 fused layers, mean 158.757 µs (158.145–159.507). Positions 0/17/235/511. All ranks agreed, 109/112 exactly matched the ten fp32 experts. Three swaps of the final expert at the cutoff. Mixer key and position (5,0), (14,0), (27,511) had margins 0.00008240, 0.00017336, 0.00008371 and output relative L2 0.002310, 0.009276, 0.044030. Last exceeds 0.04, minimum residual PCC 0.9990305. All 112 matched the fp32 gate on the **device** shortcut input. Rounding before gate selection can change the chosen expert, even though its effect on the output depends heavily on the token. Investigate more precise residuals before release.
- 0082d07c36 failed simultaneous endpoint binding (L1 overrun by 22,976 bytes). Shared buffers across buckets. 91b69863d6 passed 1/4/8/16 endpoint generator checks. 0e51e6b0f0 traced seven sublayers including one DSA, one MoE, three GDP and two dense FFNs. At position 23 relative residual error 0.00451, compact 0.00462.
- fd1742b381 completed 512 short positions on the B1 stack in 0.194 h from integration start. Per-token teacher forcing on input IDs with traced lookup, 72 fused sublayers and head. 482 scored, model path before vLLM. At 511 fixed position, 64 timed steps 12.2618 ms original and 12.0104 ms compact (0.2514 ms gained vs 0.4864 ms expected). Keep original for now pending long accuracy and served results. Initial weight cache 89.25 GiB, full load 35.41 s. Transfer in groups of 64 experts, cache by checkpoint and layout version.

| Variant | Positions | KL mean | KL p95 | Top-1 |
|---|---|---:|---:|---:|
| Original | 0–511 | 0.002494 | 0.005098 | 98.55% |
| Original | 0–127 | 0.005809 | 0.008847 | 98.44% |
| Original | 128–255 | 0.001948 | 0.008462 | 100.00% |
| Original | 256–383 | 0.001162 | 0.004463 | 96.69% |
| Original | 384–511 | 0.000884 | 0.002645 | 99.22% |
| Compact | 0–511 | 0.001932 | 0.004938 | 98.13% |

### First profile

Plan 0.5 h for full replay and an initial generator vs HTTP check. The layer sum is about 10.5 ms at short contexts, leaving about 1.8 ms to identify. Measure at target context using cache rows extended with seeded noise from real layer vectors while prefill integration is underway. Untimed host initialization, no host sampling. Repeat with real prefill for release. B1 32768 planned floor 5.787 ms, which counts all replicated latent expansion weights (0.194 ms more than the initial sharded assumption).

76460131a3, 0.09 h to initial speed sweep. 896,383,360 B free per bank with 128 MB trace and weights installed. 6.68 GiB free per chip. Bench uses fp32 K, V and indexer projections of the short corpus with noisy continuation, a single TP4 trace, and median of five runs of eight replays. Fixed position includes embedding through logits. Feedback includes min_p sampling on device and advancing positions. Host sampling share 0/80 feedback steps. A B1 request uses ten distinct experts at every layer. Preliminary timings pending end-to-end prefill.

| Context | DRAM floor ms | Forward ms | DRAM | With sampling ms | DRAM |
|---:|---:|---:|---:|---:|---:|
| 4096 | 5.6720 | 12.5639 | 45.15% | 12.6122 | 44.97% |
| 32768 | 5.7867 | 13.1702 | 43.94% | 13.2136 | 43.79% |

0af0159a35 direct B1 generator completed greedy 12-token continuations after 31,32,33,65,129 tokens. The vLLM plugin refused to start with the default alignment 128 and budget 32. Set explicit unaligned support. With --chunk 128, ca10b2e98d started vLLM, then allocation tracking caught four persistent allocations after prefill capture (HTTP 500). Move that capture after decode allocations and repeat with tracking on.

## Batched decode

Plan 3.0 h for projection pairs, dense FFNs and dynamic expert workers. Target tens of ms per B16 step, planning DRAM floor of 17.31 ms at 32768 from fp32 reference routes. Reserve 16 row cores for parallel wide residuals and two fabric senders. Their boundary probes passed at 2/4/8/16 on 76460131a3, B16 25.698/28.128/34.824 µs for dense/mixer/MoE including synthetic traffic. Use the same weight layout across batches, two groups of 8 for batch 16 to avoid extra reads, separate kernels for the two kinds of mixers. Expected projection cost near B1 until FPU throughput or activation movement limits performance.

0c66a4e20d cleared the allocation issue. With alignment disabled, HTTP passed the B1 direct greedy comparison for chunk 32 with eight resumptions, including page-only work. Host sampled 22 of 115 decode calls. Further split by actual generation steps below.

- 544ad2dd0d B2/B16 paired projections. GDP 166.243/381.977 µs, DSA 173.513/787.403 µs at mixed positions through 511, dense 92.572/121.014 µs at layer 1. All 16 dense checks passed, worst PCC 0.9999914, max relative L2 0.003521. Head uses 32 K tiles per window to bound CB storage. Standalone head now 881/1095 µs at B1/B16.
- c4d004799a B2/B16 MoE layer 5 207.472/947.690 µs, all ranks agree, 15/16 exactly matched the expert sets for B16. Output relative L2 0.002317. Initial batched kernels in 0.22 h. B16 re-reads selected weights across rows. Grouping requests by expert will cap this traffic at the number of unique IDs. Estimated first B16 sum 47 ms before long-cache attention. Plan 0.4 h to integrate and test batched replay including duplicate rows on separate KV pages.
- Prefill work alongside. Wide residual traffic stalled at 256 rows until the periodic barriers, worker registration and staged host upload in df0304bd38. Passed 256/512 in 389.473/776.33 µs. Terminal prompt embeddings exact through 128 in 111.544 µs, then stalled before first projection. Watchdog and reset. Stage the 9 MiB host upload here too. 3e7dc92f03 compressed KV comparison failed, DSA fabric trial segfaulted setting runtime args for disjoint cores. Testing precise rounding and exact worker lists.

- 2ed8e1238a first 7 layers B16, 24 positions pass, final residual relative error 0.004623. 8dba8a036a full 72, first 128 positions with staggered token streams and two identical users, pass. All logits identical on duplicate rows. Fixed position 127 replay 49.1712 ms including head, 0.14 h after first isolated MoE check. 25.96 s model loading with cached weights (9.45 s saved by deferring compilation of the unpack helper). B16 96.09% top-1, KL mean 0.003995 and p95 0.009297, 128 scored. Final residual relative error 0.111365 at step 17 despite correct top-1. The first row matches fd1742b381 compact B1 bit for bit on all 128 vocabulary distributions. Original B1 selected different top tokens on three. Switch model to compact in all buckets to keep the same per-user numerics and save the measured quarter ms. Recheck after prefill and under vLLM.
- Full B16 left 587328 bytes L1 per bank for static CBs before B1 scratch. Estimate 0.2 h to recover 112 KiB by sharing receive and B1 buffers, and another 224 KiB from distributed endpoint rows and aliasing the head input with GDP scratch. Verify sharded lookup and readout and full model serving.
- 8dba8a036a device-selected head passed including valid count 0 and 512. GDP dynamic traces passed 18 cold/warm and lane tests, max history/state/output relative L2 0.002438/0.004179/0.004066, guards exact. GDP static check of 127→1 row reuse failed on mismatched reference lengths. Crop the capacity buffer to the current row count. DSA BFP8_B still differed in 167 packed words with precise packer. Reproduced all ties with the LLK hardware rule (away from zero). Corrected the independent CPU packing oracle, retaining exact equality. 315204842d passed compressed batch and dynamic DSA prompt checks.

## Grouped prompt MoE

Estimate 1.5 h for expert dispatch and weighted matmuls, 1.0 h for wide, shared, and fabric integration. Target under 4 ms per MoE at 128 to leave 58 ms of 170 for the remaining layers, serving and sampler. On contiguous fp32 reference spans, 128-token chunks use 248.12 distinct experts per layer on average, 313.95 groups of at most 8 rows. One read per unique ID plus the shared, router and latent weights takes 0.859 ms at 512 GB/s. The 16/32/64/256/512 floors are 0.316/0.454/0.631/1.063/1.242 ms. Replaying B16 across 128 rows would cost 7.58 ms at the first measured layer. Route, group and pipeline 32 up and 24 down workers while 32 more workers execute shared projections. Partition contributions by token and expert to keep accumulation deterministic.

### Grouped prompt results

- 52448ca894 isolated M8 output wrong. 3fa0393ee2 exposed 2,560 of 5,120 mismatches in column zero. 3f10836a23 replaced misaligned DRAM half-row reads with aligned 64-byte staging and on-chip half-row distribution. Zero mismatches in the column. Later rows still corrupted. d9f11efa2e isolated down products consuming unfinished activation tiles. A count over all 32 workers allows a fast future burst to stand in for a missing column. 6250766328 independent producer counters fixed replay.
- 0.22 h to verified grouped projections. Layer 5, 16/128/256 rows, 114/360/426 experts, 114/386/558 M8 tiles, weight floors 372/1175/1390 µs. Measured 501/1754/2616 µs, routed error 0.00238/0.00227/0.00216. 128 rows use 3.3× fewer weight reads than eight B16 launches.
- 090cde8648 full program caught uninitialized selection padding and unused rows. 46b76b6e87 zeroed padding and added sentinel guards on all inactive buffer tails. Gate selected wrong sets on all rows despite correct shortcut. f2c516bbdd restores BF16 packing for tilization before changing to fp32 for gate output. Fused prompt MoE including both wide readers, dynamic routing and TP4, 0.13 h to first verification. 16 rows 686 µs, 128 rows 2498 µs (5.08 ms saved vs estimate from 8 × B16), residual relative L2 0.00235/0.00234, 14/16 and 124/128 matching expert sets, exact gate selection on device scores with bias. All ranks agree and trace repeats exactly.

### Serving and layer checkpoints

- 91b9472012 recovered 344,320 bytes per bank on the prefix test vs expected 344,064. No change in residual errors. 315204842d greedy HTTP passed but four concurrent seeded min-p requests diverged from solo at token six. cb880ed495 with shared compact GDP passed greedy, staggered and seeded for four users. 137 decode calls, 22 host, 98 resident, 5 page-only events.
- 52448ca894 first chat returned 400. Installed mistral-common requires force_tool_names. Added model-local adaptation to pass the required flag, preserving explicit grammar controls. e0ee886e95 streamed max reasoning with full response capture. An extra probe used an invalid effort level. Only low, high and max are available. a64c5c42ad all probes passed with exact streaming log and incremental delivery. Host steps max 0/189, plain 0/23, automatic tool 0/25, explicit schema 110/110. See [server verification](serving/validation.md).
- Batched DSA 70b9b8bb76 at 32K used 920.814 µs instead of 1391.838 µs, saving 3.77 ms over eight layers at B16. 49a1176f3e equal outputs plus B16 full prefix teacher comparison. Prompt GDP 6250766328 mode 27 measured 672/1198 µs at 128/256, 2 links. Dense FFN 315204842d 552 µs for 128. See [GDP](tt/gdp/notes.md), [DSA](tt/dsa/README.md) and [endpoints](tt/terminal/prompt_notes.md).

## Traced prompt integration

Estimate 0.5 h, expected 128 rows about 0.11 s. Reuse the device position and row count across all programs. GDP, dense FFN and MoE each run as one program. For DSA prompt rows the sparse search and attention use up to 110 workers with about 800 KiB of static CBs per core. Reserving projection workers through both phases takes away over a quarter of the search grid, and their buffers cannot coexist on the same workers. Use three programs for DSA prefill, fusing normalization and first projections, causal cache insertion and sparse attention, then output projection with TP reduction and residual. Revisit the split by timing. Single-token chunks reuse the decode sublayers.

d087d1c577 seven-sublayer prefill test passed 17, 111, 1, 127 and 128-token continuations with shuffled pages and state slot 15. 151bc28a83 full 72 with B16 bindings, 863680 L1 bytes per bank still free before static CBs. Including the one final vocabulary projection, 128 tokens took 92.533 ms, continued 128 chunks 94.648/93.174/93.906 ms. Two cold 256-token replays (128 physical rows) 185.89 and 184.36 ms for the first and second 256 tokens. 0.066 h elapsed to first full pass. 10/10 top tokens matched fp32, endpoint KL through 0.003318. End-to-end residual relative error up to 0.09862 in these runs. Exact logits at fixed boundaries in multi-trace vs individual launches. Moving the boundaries by 17 tokens changed one or more scores by up to 0.792. This merits an explicit cold vs session test on the serving policy.

## Adapter and HTTP checkpoint

Estimate 0.3 h to compare short and long teacher-forced logits, plus 0.25 h to assess concurrent HTTP throughput and determinism. Serve through the registered model with exactly the traced warmup, masks and sampling flags used in vLLM. Request host logits for teacher scoring. Keep the speed sweep separate using real SSE, async decode and device sampling. For the first checkpoint use a 2048-token scheduler budget and 128-row device chunks so 16 requests can prefill 128 tokens each in the same step.

a92665ee36 adapter, 128-token physical and scheduler chunks, teacher-forced fp32 comparison. All 482 eligible positions scored per full window. 0.045 h job including startup.

| Start | Forced decode after | Count | KL mean | KL p95 | Top-1 % |
|---|---|---:|---:|---:|---:|
| 0 | one-token prefill | 482 | 0.001932 | 0.004938 | 98.13 |
| 128 | fused prefill | 354 | 0.001196 | 0.004826 | 99.15 |
| 32768 | fused prefill | 482 | 0.002701 | 0.008011 | 98.76 |

Top-1 within a point at long context. First 128 scored at 32768 have the largest p95, 0.023158. Check this bucket on further changes and investigate high-KL outliers. Preliminary acceptance limits for 512-position runs with these masks, based on short compact and original results, are mean KL 0.003, p95 0.01 and top-1 at least 97% short or 96% long. Preserve layer checks and monitor all 128-position buckets separately.

## MoE critical path and HTTP concurrency

Plan 0.25 h for optional on-chip timestamps across shortcut routing, both expert projections, TP exchange and residual. B1 158.8 µs vs 81.8 µs leaves 77 µs per layer or 2.15 ms per token. Suspected wasted time includes waiting for all ten W1 activations before starting any W2 computation. At least 320 tiny tile products on a latent worker could overlap the W1 deliveries. Measure the dependency before changing it. Separately test accelerated prompt HTTP determinism with eight users, 0.1 h planned.

83fc3e5821, plugin 40de5ec warm server, three repeats of 128 in and 128 out. No preemptions, recompute or host sampling. 0.049 h service job.

| Users | Mean TTFT s | Step ms | tok/s/user | Aggregate decode tok/s | Including prefill tok/s | Host sampled |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.1078 | 14.545 | 68.75 | 68.76 | 65.47 | 0/381 |
| 4 | 0.3424 | 23.380 | 42.77 | 159.14 | 154.58 | 0/381 |
| 16 | 1.4836 | 51.770 | 19.32 | 256.02 | 254.09 | 0/381 |

B1 FUNCTIONAL. vLLM plugin d398268 enables asynchronous scheduling on min_p with the opt-in full vocabulary sampler. The original filter blocked overlap even though sampling stayed on device. Expect to recover up to 2.5 ms/step. 158 plugin host tests passed. Code active in 7c82de9349 eight-user job, plugin commit completed during server startup before EngineCore import. Retest after the plugin commit for speed and determinism.

7c82de9349 HTTP, 0.0395 h including JIT. Greedy, resumed, staggered and concurrent, host top-k and device min-p passed. 137 decode calls, 22 host, 98 resident, 6 page-only. 64 safe overlaps logged. Unrelated prefix unit check failed because its fixture handed a tensor to a list concatenation. Supply the four rank views.

## GPQA-10 and stage bounds

Estimated 0.55 h for GPQA-10. Run eight simultaneous requests without prefix caching. Allow 65,536 generated tokens plus prompt under a 73,728 maximum with a shared 530,432-token arena. Record any eviction. Use the published sampling settings with Max reasoning. Neither GPQA Diamond nor SWE-bench Verified scores were found in the pinned model card, release or upstream docs. See [sources and recipe differences](eval/notes.md). These short runs test the serving path, especially long generations and potential corruption. Estimate 0.4 h to extend per-stage measurements to B16 with actual device routes while it runs.

4dfed3107f GPQA-10 job launched 03:10:43 UTC, plugin d398268. Maximum effort probe passed, 0/207 host. Service reported 273.6–274.3 generated tokens/s for two early 10 s windows with eight active. Revised SWE call timeout to 1800 s, at most two attempts. The 300 s timeout was shorter than one allowed 16K response at measured B4. No change to token, step, shell or verification limits. No long evaluation started.

Batched accounting implementation in 0.085 h including warmup monitoring. Index keys are always BF16 even when the DSA KV cache is BFP8. Profile via timestamps on the boundary NCRISC within each fused sublayer. Start-to-next-start includes program transition. Last stop omits the final tail of compute. Retain untouched timing runs as the end-to-end result. Measure expert union using an untimed replay from the same recurrent reset and KV prefix, reading selections before the shared buffer is overwritten. Check final tokens.

## B1 MoE pipeline

ee088cfbc7 layer 5 position 17. Profiled 159.557 µs with alternating fabric slots, 0.0036 h job. On rank 0, shared weights ready after 46.83 µs, gate weights after 44.06. Normalized shortcut 26.39, all gate and latent products 55.00, selected IDs 71.08. W1 results begin at 77.07, last rank-0 worker-0 result at 112.51. All ten ready at 121.71. W2 compute ends 133.89, reduced latent normalized 141.28, final projection 144.56. Other ranks select IDs at 69.69–71.61.
Plan 0.2 h. Prioritize gate weight fetches over the 17.301 MB of shared and expansion weights. The gate and latent inputs alone have a 15.36 µs DRAM floor. A decision 25 µs earlier could eliminate most of the DRAM gap between shared and expert reads. Let W2 start after the first two activations, expecting to save another 8–10 µs. Sweep independently, keep the simple variant if results are close. Combined upper bound about 1 ms/token.

## B16 MoE pipeline

Estimate 0.22 h. Position 16 layer test reads 160 experts, 522.24 µs of expert traffic without reuse. The 114 unique weights on the example 16-row prompt would take 372.1 µs. Shared, router and latent weights add 49.15 µs. Compared with 947.7 µs measured, batching the per-row traffic barriers and increasing weight depth could save up to 376 µs for a 160-read implementation. A four-expert weight FIFO runs dry whenever W2 stalls for ten W1 activations. Try 12 to allow >1 row of lookahead. Separately remove the 32-producer stop after each row. Stream signals independently with eight semaphore words carrying two exact row counts each. Expect 50–120 µs combined before weight reuse or changing numerics. Confirm exact tensors against the baseline on all four ranks.

## Dispatch and index sharing probes

Estimated 0.15 h for the configuration buffer probe. Blackhole HAL reserves 69 KiB on Tensix, and worker_l1_size directly selects how much of the 1.5 MiB is usable for kernels and tensors. Derive the bound from the rest of the forward step above the 10.5 ms sum at short contexts, up to roughly 1.5 ms. Test 101 KiB to increase overlap during sublayer transitions. This spends 32 KiB of space for circular buffers, so require successful full B16 binding too.

e40d734ce7 queues optional TP4 indexing tests. Replicating the index scan costs at least 524.288 µs per DSA layer at 1M. Dividing among four ranks could save 393.216 µs in the DRAM floor per layer if the exchange of 2048 candidates and global selection are cheap enough. Separately evaluate GDP input-only BFP8, BF16 output. Projected savings up to 0.834 ms B1 DRAM floor. See [CPU sensitivity study](reference/notes.md).

## Router precision

Estimate 0.10 h for isolating rounding boundaries on the 14,336 original short golden row/layer pairs. Compare exact expert sets with rounding only the input residuals, mixed vector, shortcut, and combinations. A complete switch to FP32 residuals alone doubles residual storage, another 55,296 bytes per boundary core. Consider alternatives that keep the residual precision gain with less L1. In a92665ee36 the largest KL positions 49 and 227 measured 0.32206 and 0.10284 respectively. Five short positions contribute 54.0% of KL. All short top-token differences have fp32 logit margins below 0.15. Largest long positions 32799, 32768 and 32769 measured 0.17253, 0.14984 and 0.12280. Five contribute 42.8%. Check divergence on the same tokens for precision changes.

CPU rounding diagnosis, 0.009 h. Exact sets match 14,336/14,336 without rounding. Rounding only original residuals, only mixed residuals, only shortcut, then all three changed 143, 136, 139, 272 expert sets respectively. Each mismatch replaced one expert. Mixed rounding alone reproduced the position 511 miss on layer 27. Keeping the mix at FP32 removes 83/272 changes in aggregate when the other two terms are still BF16. Test a shortcut reader that computes both gamma-scaled activations and squares from FP32 registers. 0.15 h planned. Keep the baseline for comparison until validating every bucket.

## Validation and concurrency

Estimate 0.10 h. The 128/128 server sweep compiled 390 of 540 kernels and spent 62 s in engine warmup. Include directories participate in the hash in Kernel::compute_hash. A stable job-specific path used by only one process group at a time should eliminate most of the repeated compile time, up to 62 s per short job. The runner still exports HEAD immediately after taking the lock. No persistent source tree, no reused or overwritten temp directories. Log the plugin revision. No steady-state speed gain expected.

Measured two active GPQA rows occupy the four-lane trace and sustain about 47.1 tok/s each at 27K. Use the existing two-lane trace, which the adapter previously omitted. Estimate 3–5 ms saved per two-user step, subject to capture capacity and live tests. A single active row used its dedicated bucket and sustained 79.5 tok/s at 32K under asynchronous min-p scheduling.

## Larger prompt tiles

Plan 0.3 h. T256 observed 558 expert tiles vs 2 × 386 on T128, so a 214 × 1.671 MB / 512 GB/s = 699 µs potential saving per layer on similar routing (bound from layer 5). Projectors read 96 tiles for the gate and latent per 32 rows, and 264 shared plus expansion tiles per 64 rows. Read these once per pass, saving 7 × 7.86 MB + 3 × 17.30 MB at T256, another 209 µs DRAM. Reuse the tilization CB storage for the routed product column after all routing is complete. Cap routing prefetch at two weights per worker to fit the measured L1 allowance. Target 3.8 ms per MoE layer at 256 vs 5 ms for two 128 calls. Require accuracy on real activations and improved integrated service.

## First live GPQA-10

4dfed3107f / plugin d398268, 03:10:43–03:31:26 UTC, 0.345 h including load, probe and shutdown. Eval wall 1097.230 s, 0.305 h, 1916 prompt and 137028 generated tokens. One completion per item. No retries, preemptions, cached or recomputed tokens. No reply scan flags or missing captures. 10 stops, 0 request errors, maximum output 62104. Zero-shot Max reasoning, temperature 1, top-p 1, min-p 0.005, shuffled options with seed 20261202, strict final letter, cap 65536. See [task list](eval/tasks.json) and [setup](eval/notes.md).

| Difficulty | Correct | Score % | 95% Wilson % | Card |
|---|---:|---:|---:|---|
| All | 10/10 | 100 | 72.25–100 | unavailable |
| Easy undergraduate | 3/3 | 100 | 43.85–100 | unavailable |
| Hard undergraduate | 3/3 | 100 | 43.85–100 | unavailable |
| Hard graduate | 4/4 | 100 | 51.01–100 | unavailable |

Mean 38.212 tokens/s/user after first token, aggregate including prompt 124.885 tokens/s, mean TTFT 2.324 s. 0/62108 decode steps sampled on host (0%). 62093 resident calls, 4255 page-only events. 9 prefill calls, 1.861 s blocked. Steady 1/4/8-slot decode intervals averaged 12.672/20.983/29.703 ms in 32753/22173/7182 calls counting transitions. Reconstructed 11691 two-user steps on four-slot bucket cost about 245 s. This motivates the two-row capture for the long run. A large fraction of wall time is the last request completing alone. No decision on arithmetic from the short score.

Initial GPQA-198 wall estimate at the same generated token count per task is 198 × 13703 / 200 tokens/s = 3.77 h plus tail. Conservative plan 6 h including tail. Revise after the updated service checkpoint. Wait until measured utilization or budget threshold. Estimate 0.6 h to test queued decode, prompt and server improvements, including cold builds.

bf823b16bb striped activation movement B2/4/8/16 116.688/121.211/135.364/181.782 µs on GDP layer 0, with depth 4. Depth 12 consistently slower. B16 improved by 200.195 µs vs 381.977 baseline, about 6.4 ms projected per step. Recurrent save/restore passed all lanes and ranks in 55.155/55.720 µs. B1 schedule 0 layer 5 measured 159.150 µs. The second variant ran out of fabric semaphore IDs before launch (fabric.cpp:191), forcing reset. 8cfcdb33fe packs the disjoint 32-producer counts as bytes instead, at most 32 arrivals per byte. Reserve the original number of semaphores. Test both B1 and multiuser pipeline variants.

### Scheduling measurements, 03:31–03:40 UTC (0.14 h)

- 8cfcdb33fe B16 depth 4 MoE 948.62 to 939.23 µs from publishing early. Depth 12 went from 953.04 to 953.23. Both smaller than 50–120 µs forecast, all outputs identical. Leave baseline for now. Gate input 52.34, scores 126.74, routes for first four rows 193.62, last gate/up 818.92, down 838.15, TP reduced latent 857.47 and last expansion 904.22 µs. Expert window moves 267 MB in 630 µs (~424 GB/s). Address 194 µs startup first.
- 2ac0347ef7 B1 layer 5 schedules 0/2/3/7/11/19/23/27 measure 159.083/149.602/149.345/140.989/144.188/142.684/140.231/143.547 µs. Schedule 7 prioritizes routing ahead of latent and shared weights and publishes down matmuls in pairs. Selection 70.23 to 49.01, last routed 121 to 110 µs. Estimate 0.507 ms full-step gain. Variant 23 defers more weights for 0.75 µs incremental gain. Validate 7 first.
- 2ac0347ef7 B1 4096 forward/feedback 12.3833/12.4248 ms (45.804/45.651%), 32768 12.6847/12.7271 (45.620/45.468%). Mean start-to-start vs last event at B1 32768 in µs is GDP 163.46/99.11, DSA 185.84/147.41, dense 100.28/87.30, expert 165.41/141.43. Total 11750.2 vs 8660.25 µs. Head 897.29, embedding 6.86. GDP before DSA or E accounts for 2013 µs of 3090 µs between final events and next entry. Try adding 32 KiB dispatch buffer. Same commit B16 4096 forward 43.1821 ms (27.36%), feedback 43.7492 (36.40%), 32768 47.4268 (28.89%) and 48.0010 (37.07%). Active expert counts differ by token trajectory. B16 32K GDP/DSA/dense/expert/head 7.48/10.80/0.54/27.39/1.11 ms.
- 1797564911 grouped prefill 16/128/256 rows 0.706/2.482/3.986 ms. At 256 rows 19.69% faster per token, 4.9% over 3.8 ms forecast. 7-layer 256 vs 2 × 128 exact. Nonaligned 17+111 differs by up to 0.03194 logits, check end-to-end.
- GDP layer 70, depth 12, BF16 105.677 µs vs BFP8_B 78.601. B16 striped BFP8_B 159.05/158.31 µs on layers 0/70. Check full KL before considering.
- 1797564883 fp32 shortcut mixing reduced layer 27 position 511 relative error 0.044030 to 0.002977, removed routing misses here and layer 14 position 0. Layer 5 position 0 still swaps tenth expert (relative output error 0.00231). Keep exact set assertion open.
- Next window and prefix checks estimated 0.25 h. Target exact aligned prefix logits, reduced expert rereads as the window grows.

1797565141 at 2ac0347ef7 passes the 50% gate, 03:39:56 UTC. Worker ring reservation 69 to 101 KiB cuts 1.9436 ms of the 3.09 ms bound, leaving GDP/DSA/dense/E at 126.49/154.01/91.55/148.95 µs. 4096 forward 10.4364 ms (54.349%), feedback 10.4802 (54.121%). 32768 forward 10.7411 ms (53.875%), feedback 10.7794 (53.683%). Probe 133 KiB (0.05 h) for residual 0.88 ms GDP gaps before settling on the server value. Retain early gate selection only on positive step measurement and correctness. 1797565205 failed experimental mode 2043 GDP prompt update at 256 rows, pending CB wrap fix.

### Larger prompt chunks

1797565246 full 2ac0347ef7 128 rows mode 251 at 86.73–88.73 ms, 256 rows 147.71–148.15 ms, exact logits for both 256-row continuations vs two aligned 128-row chunks. KL < 0.0034 on all tested splits. Nonaligned 17+111 and 1+127 differ from cold by up to 0.193 and 0.792 logits respectively. Subprogram traces (ms) I/M/dense/DSA/E/head at 128 are 0.122/17.888/2.313/4.806/65.465/0.906, 256 are 0.238/27.995/4.965/8.986/110.076/0.910. Standalone captures include extra dispatch. Target expert time first. 1797565313 BFP8 prompt failed GDP assertion after mixed-format matmul, keep BF16 and recheck fixed tilize.

Plan 0.5 h. For first 512 teacher rows on layer 5, 464 distinct experts. 852, 582 or 485 weight loads for groups of 8, 16 or 32, vs ~1116 for two 256-row programs. M32 can save ~2.06 ms of weight traffic minimum but needs to transmit 4× the data per group vs M8. At 2048 rows (four copies of teacher), 852 M32 loads vs ~4464 M8 planned across eight calls, potential 11.79 ms saving. Use a credit-limited circular buffer and recycle latent and activation storage after peer reads. Compare bitwise to small groups, including repeated traces.

e5a57cea66 first upstream API suite failed all 22 tests before inference. All 79 requests got HTTP 400 on chat_template with Mistral tokenizer, including repeatability, penalties, and sampling. Identical failure on the larger-cap diagnostics. See 1797565324/api-evidence.json. Investigating API compatibility (0.25 h). No interpretation of the 22 as generation results.

2ac0347ef7 at one million compressed rows produced bitwise identical DSA updates and residuals in all modes. 1373.111 µs window, 1274.183 shared, 640.649 TP scan and 562.539 TP shared. Enable TP shared at B1 for tables covering at least 262144 tokens and 65536 keys, expected 6.485 ms step savings, divide index key traffic by 4 in this case. Also try distributing B16 index queries by rank to save 300–400 µs/layer (~2.7 ms per step) on the 1353 µs layer. Estimate 0.2 h.

1797565468, 695cc7f280, 101 KiB ring. Seeded 1048576 context, compressed KV, B1 forward 21.3564 ms (9.8346 ms floor, 46.05%), feedback 21.3983 ms (45.96%). Components in ms GDP 3.685, DSA 12.111, dense 0.366, MoE 4.169. 1797565576 2048-row GDP 5.9804 ms exact residual and state across segmentation. 1797565590 mode 2043 for 128/256/512 rows 470.44/621.52/1041.51 µs after CB fix vs 498.53/772.47/1461.31 µs at mode 507. Check integrated mode 2043 and schedule 7 next.

0a72f689b2, 1797565629 at 133 KiB (schedule 0). The extra 32 KiB cuts 0.753 ms of the projected 0.88 ms remaining gap. B1 4096 forward/feedback 9.6948/9.7227 ms, utilization 58.506/58.338%. 32768 forward/feedback 9.9883/10.0318 ms, 57.935/57.684%. Forward breakdown 3.310/1.234/0.366/4.151 ms GDP/DSA/dense/MoE, embedding/head 9.12/897.39 µs. Test resident memory with all decode buckets and prompt windows before switching the server default. Schedule 7 committed a722c222dd, test against the schedule 0 measurement. 0.2 h planned.

1797565672 fixed-route M8 1742.7 µs at T128. M16 standalone output failed relative error 1.1434 because CB16 was allocated with 96 slots but wraps by bytes at 192 slots. Use identical byte capacity to the fused path. Reuse projection weights buffer for the latent column in all fused schedules, saving 16 KiB for T256 to accommodate 133 KiB dispatch.

a722c222dd mode 2043 GDP 2048 rows 3.986 ms, down 1.994 ms. f7207c321f 1797565749 MoE T128/256/512/513/1024/2048 2.476/3.970/7.106/7.730/11.825/20.956 ms. All guards and residual checks passed including the 513 partial window. 502/512 exact routes, 512 to 2048 repeated teacher data. Saving 10.8 ms measured vs 11.79 ms weight-only estimate at T2048. Next instrument stages before reworking the limiting step (0.2 h).
a722c222dd 1797565719 B16 DSA ownership exact. 32768 1326.494 to 843.230 µs, 4096 801.271 to 701.112 µs, 511 599.162 to 631.305 µs. Enable at B16 for 4096..262144 capacity and bypass dense sequences. Recheck both including timing, budget 0.08 h.

bab05844a4 long-table B1, 1797565822. Seeded 1048576 forward 13.5212 ms (6.6889 ms floor with TP4 key reads, 49.469%), feedback 13.5868 ms (49.231%). Measured 7.8352 ms forward saving incl 7.364 ms DSA (forecast 6.485) and 0.387 ms expert. Components GDP 3.698, DSA 4.747, dense 0.366, experts 3.782 ms. Confirm on true prompt separately.

Head pilot estimate 0.2 h. BF16 one-pass floor 786 µs, observed 897 µs. First 1280 token rows per bank in BF16, three BFP8_B readers for remaining 6912 per bank give 475 µs floor. Entire BFP8_B gives 418 µs floor. Short host isolated reference KL on teacher hidden states BF16 4.43e-6, mixed 4.96e-5, BFP8_B 7.34e-5. Check actual devices and end-to-end KL before deciding. 1797565786 dense prompt sublayer T128/513/2048 553/2077/7743 µs. GDP BF8 checks at 1797565800 pass with fixed tilize.

bd4368d8bc 1797565952. Schedule 7 and 133 KiB, B1 4096 forward 9.2939 ms (61.030%), feedback 9.3370 (60.748%). 32768 forward 9.6074 (60.232%), feedback 9.6436 (60.006%). Saving 0.381 ms forward vs expected 0.507, with E 4.151 to 3.768 ms. Per-layer mean µs GDP/DSA/dense/MoE 103.53/154.47/91.82/134.56. Keep pending served check. 1797565926 fixed expert routing M8/16/32 all identical after byte count fix, T256 2600/2989/4235 µs. New pilot retains BF16 across 87.5% of value columns of GDP, the largest source of isolated BFP8_B error. Estimate ~19 µs per layer net, test budget 0.25 h.

8d4e26a0c2 first native API run at 133 KiB. 7 passed and 15 failed (1797565989), host sampling 0/327 steps before abort. The engine raised "Decode transition requires an input reload" after a 16 to 15 row transition. Delayed release of a no-longer-active row invalidated the retained input state. Treat as a serving defect. The nested API process exited by signal (-2) while the outer module returned 1. The queued prefix job had already reopened and initialized fabric before detection. Extend the runner's unclean-exit detection to nested server signals. 133 KiB selected across launch, direct and benchmark after B16 captured 32.74 MB of traces with both 128/256 prompt buckets, saving 0.75 ms vs 101 KiB. Retain explicit checks on 69/101/133.

83167bd0d7 prefix server 1797566073. First snapshot save allocated generic op cache buffer 7869 after capture, detected at the next prefill replay. The guard halted the run, and forced exit triggered reset at 03:55:38. Warm the copy operation before capture, without publishing a valid snapshot. GenericOpDeviceOperation hashes the runtime argument vector size, so a single warmup covers both directions and all slots. The API fix invalidates resident input only for a released active lane. Added 16→15 delayed release and maximum-position checks. Budget 0.2 h including server retries. No check bypasses.

Add a full cold prompt test through the adapter with real inputs, unfixed physical page order seeded at 173, active decode traces, and exact repeated logits. Estimate 0.25 h through 32768. Synchronize each sublayer only in a separate pass for the gap breakdown, checking its last logits against the uninterrupted run. 133 KiB dispatch fits all decode traces plus two prefill traces. The first prefix failure triggered reset, with over 180 GiB RAM available after the reset.

1797566279, ce6b97fbfb. T2048 median rank time from wide entry (ms) shortcut 0.765, shared input 2.033, scores ready 3.580, selection ready 5.956, plan 6.708, expert scatter done 16.672, weighted sum 17.178, first TP group 17.385, shared+routed update 20.889. Trace 20.999. T512 0.195/0.518/0.912/1.512/1.701/5.948/6.072/6.258/7.000, trace 7.082. T256 0.091/0.262/0.528/0.773/0.875/3.390/3.445/3.619/3.877, trace 3.964. Next time 56 idle expert weight readers doing selection against 16 row helpers. Potential T2048 saving 2.376 × (1−16/56) = 1.697 ms. Budget 0.2 h. 1797566256 M16/32 outputs exact at T512 in 4.288/5.281 ms. T1024 host comparison failed due to unmatched weight repetition, fixed to repeat every teacher tensor identically. DSA owner experiment forecast reducing 2 MiB per-rank KV reads to a quarter, 3–5 µs/row savings before Q/Y traffic, estimate 0.25 h.

6327a765ec, 1797566366 live APC passed. Extension hits 352, identical prompt 384, changed prompt zero, cold versus restored exact tokens. Across 19 prefill calls 2272 restored and 1679 computed tokens, 12 snapshots, none skipped. 115/161 decode steps on host in this mixed API diagnostic, including forced logits. ce6b97fbfb DSA bypass T511 610.32 µs (dual 598.06), T4096/32768 700.38/843.02 µs. 06fbfb4b66 1797566435 full B16 seeded 4096 forward 39.0005 ms (29.791%), feedback 39.597 (39.716%). 32768 forward 40.1811 (30.183%), feedback 40.7248 (39.833%). GDP, DSA, dense, experts 5.556/6.738/0.463/26.211 ms at 32768. B16 32K DSA saved 4.06 ms vs 3.87 expected, and total step dropped 7.25 ms. Main gap is still reading the same experts multiple times per batch. Estimate 0.5 h for the easy SWE smoke including verification and audit, then 1 h for hard task.

### Cold adapter checkpoint

658f48fd81, 1797566526. All B1–16 decode traces resident, physical prompt rows 128/256/512 with mode 2043. Exact last logits for both trials and synchronized per-layer profiling. T128 0.08470 s, 1511.2 tokens/s, 2.867% FPU utilization. Floors M/DSA/dense/E/head 0.830/0.134/0.127/1.335/0.003 ms vs 17.258/4.851/2.329/63.886/0.910 ms and embedding 0.130. T4096 2.12929 s, 1923.6 tokens/s, 3.711% FPU. Floors 26.564/5.683/4.067/42.706/0.003 ms vs 285.209/337.495/64.314/1516.181/0.931 ms and embedding 3.861. Select validated prompt sizes to 512 and mode 2043. Measure 2048 now that projection reuse and transfer windows fit. Allocate one 2 KiB CB page per 512 IDs for the embedding gather (4 pages at 2048) and verify on edge vocabulary IDs plus guard rows. Test blocked dense streams, target 4.8 ms per 2048 vs 7.74 ms baseline, 0.25 h.

e4e7736064 mixed output B1/4/16 553.320/588.944/785.588 µs, B1 down 344 µs (311 predicted). Exact replay and 24/24 top-1, isolated max KL 0.000302. Keep experimental until full KL and serving measured.

Experimental shortcut change (0.15 h). Of 14336 layer-positions, BF16 inputs alone change 143 sets, vs 189 adding rounded shortcut, 272 with rounded mixture as well. A scaled dot product near the cutoff has margin 0.0000824 on layer 5 position zero. Test SFPU scalar broadcast in the last norm multiplication before BF16, evaluate whether the exact-set failure moves and compare to the CPU with same rounded inputs. Earlier run changed 27/511 from a miss to a hit but had readout gain bias around 0.1%. No default change. Also check 32K state drift. Maximum isolated error 0.003674 on recurrent state, 0.004118 on updates (BF16), 0.003674/0.004126 with the protected V layout.

### In-batch reuse plan

Estimate 0.3 h for a bounded weight cache in each reader. The B16 32K forward and sampled trajectories in 1797566435 have 67.43 and 112.22 distinct experts per layer out of 160. At 13 down / 17 up weight slots per reader, reserving three exclusively for prefetch and retaining experts used within the next 64 routes, report_reuse.py predicts 91.36/79.38 DRAM loads for fixed input, 126.66/123.81 for sampled. Potential savings 6.82/3.18 ms at 512 GB/s. Pass slot offsets to UNPACK, keep accumulation order exact. Verify on all ranks vs existing schedule. Model-wide timing only after startup overhead and cache probes.

### Expert prompt pipeline

Estimate 0.2 h. At T2048 the 56-worker expert region is 9.96 ms for 852 teacher groups with M32. Weight floor 2.78 ms allowing repeated reads, 1.51 ms unique. Up and down columns each exchange ~1.34 GB per rank over NoC. Current protocol waits after every four groups and alternates sender direction. Produce several bursts ahead while down accumulates the previous group. Perfect overlap between up and down phases of similar duration would save ~5 ms per layer. The BF16 projection control measured scores ready at 3.58 ms. Try fast tilize, row blocks and 128-row panel release to cover 0.7 ms of normalization as well.

### Projection precision trials

Estimate 0.3 h. Exact useful GDP widths per rank are 4632 total, 3364 eligible for BFP8_B after protecting one stripe of V per bank. Ignoring padding, moves the floor by 833.76 µs or 605.52 µs per step for all 32 blocks. BFP8_B output saves 368.64 µs, mixed 311.04 µs. Test in isolation, measure full teacher KL and end-to-end timing before choosing any default.

### First complete API suite

1797566697-fe907cfdf4 at 04:04:57 UTC, test time 540.57 s. Server exited normally. 12 passed, 10 failed. 9327/14817 host-sampled decode steps (62.948%), including penalty and logprobs requests. No tests waived. Original stop case stopped at the string during reasoning, with null content. The independent seed 42 diagnostic stopped exactly at the string prefix. The 32-token echo missed the final period, the 512-cap response matched including punctuation at 34 tokens. Concurrent seeds had 21 empty messages capped at 50. All 21 matched the same-seed prefixes of their 512-cap replays. All ten seed 0 messages then matched, 11 varied seeds produced distinct answers. These checks assume enough visible tokens. The seven failed penalty cases were presence and frequency repeat trap and semantic repetition, and repetition penalty repeat trap, natural and semantic repetition. Each involved a response that spent the 1024-token allowance in reasoning. The same-seed 15 baselines reproduced exactly across all three trials, all 45 corresponding penalty outputs differed. Check parameter semantics with a two-token fixed-bias threshold before closing classification. See serving diagnostics and individual evidence below.

### Expert transfer trials

59d6729848 1797567341. 56-reader route passes at 256, 512 and 2048. T2048 planner ready at 4.927 vs 6.708 ms, saving 1.781 ms vs 1.70 predicted. Whole block 19.520 vs 20.999 ms. T512 6.726 ms. 1797567374 BFP8_B head alone B1 507.713 µs (floor 417.792), B4 538.885, B16 654.510, 24/24 top-1, peak KL 0.000408.

Estimate 0.14 h for column order and packet overlap. Each of 56 readers fetches K=24 or 32 source columns in the same order. Sustaining 43.2 GB/s per core for 852 groups of M32 requires at least 1.29 ms for 32 columns, vs 10.29 ms observed for the combined transfers, matmuls, weight reads and scatter. A fully serialized column costs 1.52 µs per group. Test a different starting column per reader (target 0.4–1.0 ms), and varying the synchronization interval, holding the order of each dot product fixed.

### TP4 receive overlap

SWE-easy 1797567445-59d6729848 started at 04:17:26 with 4 slots, 131072 context, 524288 KV and 16 GDP snapshots. In parallel estimate 0.20 h for the existing 16-row receive buffer to cover two or four windows. T2048 1797567341 shows 204.64 µs waiting for the first 256-row TP transfer and a total of 3.49 ms in transfer, latent projection and combination. Seven later transfers could save at most ~1.43 ms if equally costly and fully covered. Give each in-flight window independent packet counts. Every rank must release its slots before any sender reuses them. Target 0.9 ms. Preserve 256-row baseline and check odd tails and repeated transfers against goldens.

### Batch projection stripes

Estimate 0.24 h. B16 gate weights for 16 cores and latent for 24 move 7.86 MB total (15.36 µs) under the same B16 startup. Original 52.34 µs input ready to 126.74 µs gate complete. 96 K tiles × 16 rows × 2 cycles/row / 1350 ≈ 2.28 µs FPU, plus a NoC floor of 96 KiB per core / 43.2 GB/s ≈ 2.28 µs input. Share input in stripes, use two M8 tiles per 16 users rather than 16 M1 tiles, keeping each dot product in order. Allow 25 µs extra for distribution and reconfiguration. Target 40–55 µs per layer, 1.12–1.54 ms B16 step. Verify identical to M1 with and without weight reuse.

### Additional agent accuracy sample

Estimated 0.10 agent hours, 0.8 CPU wall hours on three low-priority threads given 0.241 h on eight threads at a similar length. Preserve the independent synthetic short and long checks. Add a held-out 512-token reasoning sample from the first recorded SWE-easy reply with enough generated tokens and at least 32768 input tokens. Use the original served token IDs. The sampled logits start after the last prompt token, excluding all tool response targets, without using the task score. 1797567445, chatcmpl-aa9169f65a9a97b8. Check long-prefix quantization on natural tool returns.

### First SWE agent and verifier

59d6729848 / 1797567445. psf__requests-1142 (<15 min fix), raw and audited 1/1, 100%, 95% Wilson 20.65–100, no published baseline. All 15 response IDs and captures present. Eight potential retrieval flags. Reviewed every command. Inspected the local log and commit 628e393 with git show and the bundled http.client. Tests used prepared requests, loopback sockets and a mock RecordingAdapter. No upstream fetch, install or external fix. The apply_patch utility was absent, chatcmpl-b0aa58f8873eaf10 edited requests/models.py using pathlib. The verifier accepted the resulting git diff without instance errors.

Agent 284.42 s (286.03 s including preparation), verifier 33.46 s. Full serving job 373 s wall including cold start and probe. Output 17272, all 17272 decode steps at B1 and 0 on host. Mean ITL 9.829 ms (101.74 tokens/s/user), 60.73 tokens/s aggregate including tools, mean TTFT 2.158 s. 480282 prompt tokens including 430944 cached (89.73%), 49338 computed and zero excess, 30 snapshots, zero skipped, no preemptions or capped replies. One loopback test used the command timeout. Estimated 0.5 h vs observed 0.12 h including verification and audit. Raw logs in the job directory. A further 16928 generated IDs align with subsequent prompts. Test capturing generated state every 32 tokens without a new device wait, and a final snapshot just short of the last token for page-aligned prompts. Estimate 0.3 h and up to 34.3% fewer computed tokens on this trace, about 10 s saved.

68c181d3ec unprotected BFP8_B isolated state and update error through 32768 were at most 0.003716 and 0.004129 on 0/2/70. 998ee5ef41, 1797567877 exact expert set check still fails on layer 5 position 0 and layer 27 position 511. Both match CPU top ten given the actual shortcut vector. Margins 0.00008240/0.00008371. The nominal FP32 normalization has a positive gain bias of 0.05–0.19%, including 0.116%/0.138% on those rows. Investigate the scalar reduction. No precision switch adopted.

998ee5ef41 / 1797567940. Cache gap threshold 64, teacher inputs layer 5. B4/8/16 314.56/493.57/841.97 µs vs control 314.51/518.78/949.78 µs. Threshold 96 gave 314.96/488.48/843.18 µs. Exact on all ranks. B16 per-layer saving projects to 3.02 ms across 28 layers versus 3.18 ms expected at sampled 32K. The job failed on the layer 27 control with reuse off, 3 of 4 exact sets, routed relative L2 0.072669. Test FP32 SFPU column then row sums for the RMS statistic, expected gain error under 0.01% if reduce_tile drops mantissa bits. Estimate 0.15 h.

### Full reuse and prompt schedules

Estimate 0.20 h. Compare all recorded route IDs with 1797566435 before adopting any caching. Bound 3.18 ms sampled at 32K. B16 teacher assembly must also stay exact. The 998ee5ef41 fast projection experiment saved 399 µs at T2048 (target 200–400), panels another 426 µs (target 300–500). Total 18.695 ms per layer with both. At 512 a lead of four bursts cuts the isolated M16 block from 4.334 to 2.815 ms. Evaluate the combination with fast projection and overlapping fabric.

8676e9f323 lead sweep at 2048 with the standalone route and debug scatter, M16/1456 blocks vs M32/852. M16 12.892/11.034/7.858/7.829 ms at 0/1/4/8 bursts vs M32 12.281/11.527/9.183/9.031 ms. Bit identical. M16 saves 5.063 ms at 8 vs the 5 ms estimate, try this in the full layer. 649b6c0273 L1 panel path passed 512/513/2048. Planner at 2.679 ms, saving 1.140 vs expected 0.250 ms. Whole layer 17.526. T512 shared-worker profile markers 0–5 invalid on all recent configurations, investigating separately. Do not use those markers.

### 2048 cold prefill and group transfer model

649b6c0273, 1797568138 with prompt buckets 128/512/2048, BF16 GDP, mode 2043 on the unchanged release path. Last logits match the synchronized pass exactly. T128 0.08395 s 2.893%, T4096 1.84070 s 4.293%, T32768 16.1278 s 3.980%. T32768 M/DSA/dense/E/head measured 2128.8/4147.4/504.2/9558.4/0.93 ms vs 212.5/55.1/32.5/341.6/0.003 ms. T4096 M/DSA/dense/E 265.8/335.9/63.4/1197.5 ms. T4096 saved 289 ms relative to 512. 1797568102 512 synthetic query rows at 1048064 with compressed KV failed the minimum index overlap, 2042/2048 vs required 2044 at 1048095. Exact cache checks and attention max relative error 0.00224. Investigate score rounding, preserve test.

9b83f4aadc rotation 1/7 slowed the M32 group test at T2048 by 0.46/0.13 ms instead of saving 0.4–1.0. Two groups per barrier slower by 2.38 ms. Leave both off. Estimate 0.4 h to test multicast. For M16 T2048, 1456 groups, each column travels to 32 up workers. Source traffic in one direction 1.145 GB. Multicast brings it to 35.8 MB. A saturated source worker would spend 1.104 ms on unicasts vs 0.035 ms launching multicasts at 43.2 GB/s. Try 0.7 ms savings on the measured 7.83 ms standalone path. Use a two-burst input ring, ensuring every member of the multicast group has unpacked the original before overwrite.

9b83f4aadc 1797568330. M8 projections at B4/8/16 310.77/505.37/891.95 µs on layer 5 vs 315.84/521.44/949.11. Saving at B16 57.16 µs vs estimated 40–55, output identical. Assertion again fired on the layer 27 unmodified B4 path. 1797568314 early gate B1 BF16 98.24/98.33 µs at layers 0/70. Recurrence tail 15.48 µs vs 20.90, saving 5.42 vs expected 3–5. 1797568287 overlapping 128-row TP windows passed T128,257,513,2048. T2048 with parallel routing 18.314 ms vs 19.520 ms (saving 1.206 vs predicted 0.9). 649b6c0273 / 1797568076 BF16 flush-columns B16 GDP passed at 173.057 µs. 3432118551 / 1797568382 validated M32 starting point 12.39 ms at 2048.

<!-- cost-start -->
## Time and API-equivalent cost

Snapshot at 2026-12-18 10:52:49 UTC using bringup/run_cost.py, including subagents. Item hours follow the status line at the top of the report. Work can overlap queued board tests and background CPU reference generation. See the [board log](device_jobs.csv) for all 701 completed attempts, including 92 nonzero exits. Durations in that log exclude time waiting for the lock and any reset between attempts. Paths beginning with `<model>` refer to this model folder. A blank plugin revision predates separate plugin logging.

$926.0317 API-equivalent · 1,712,298,234 tokens

9.6840 budget hours, 0.0000 paused. Agent spans overlap. Model hours sum agent spans. Cached and write tokens are included in input.

| Model | input | cached | writes | output | total | USD | hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| gpt-6.3-astra | 1706264673 | 1691864522 | 0 | 3337222 | 1709601895 | 925.4359 | 48.2019 |
| gpt-6.2-sol | 2677559 | 2603732 | 0 | 18780 | 2696339 | 0.5958 | 0.1299 |
| Total (elapsed) | 1708942232 | 1694468254 | 0 | 3356002 | 1712298234 | 926.0317 | 9.6840 |

| Agent | input | cached | writes | output | total | USD | hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| main | 602241863 | 597436625 | 0 | 938409 | 603180272 | 314.9529 | 9.6840 |
| 01a286b5-05d4-7ac3-9a03-b418459d2a4f | 336698622 | 333746048 | 0 | 738829 | 337437451 | 186.6722 | 9.6551 |
| 01a286b5-1d12-7180-af9a-7c87f1b0b057 | 383265731 | 380068942 | 0 | 792587 | 384058318 | 209.3054 | 9.6727 |
| 01a286b5-3598-7c43-a6d4-994c9b179ebd | 2677559 | 2603732 | 0 | 18780 | 2696339 | 0.5958 | 0.1299 |
| 01a286bc-b8e8-7762-b6aa-ad5fe05a7f78 | 384058457 | 380612907 | 0 | 867397 | 384925854 | 214.5054 | 9.5267 |
| 01a286b4-8929-7f20-81e3-45cb5bfdf565 | 0 | 0 | 0 | 0 | 0 | 0.0000 | 9.6633 |
| Total (elapsed) | 1708942232 | 1694468254 | 0 | 3356002 | 1712298234 | 926.0317 | 9.6840 |

| Work item | input | cached | writes | output | total | USD | hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| (before first status) | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0000 |
| host checks and fused model study | 3163997 | 2956429 | 0 | 13371 | 3177368 | 2.9484 | 0.0546 |
| QB2 bandwidth and dispatch probe | 5000232 | 4903810 | 0 | 26903 | 5027135 | 3.1085 | 0.0425 |
| dense FFN fusion | 23082562 | 22753139 | 0 | 68199 | 23150761 | 13.8071 | 0.1376 |
| GDP recurrence and fused projection | 12899504 | 12797770 | 0 | 37061 | 12936565 | 7.4154 | 0.0720 |
| DSA projections and indexer normalization | 30688009 | 30488487 | 0 | 46015 | 30734024 | 15.6322 | 0.1152 |
| shortcut MoE program | 41964707 | 41571319 | 0 | 103306 | 42068013 | 23.9079 | 0.2555 |
| full stack teacher forcing | 26298848 | 26020384 | 0 | 62342 | 26361190 | 15.1295 | 0.2088 |
| B1 decode profile and serving | 17528097 | 17402657 | 0 | 41119 | 17569216 | 9.6093 | 0.0934 |
| batched decode | 81333425 | 80727223 | 0 | 142292 | 81475717 | 42.8322 | 0.3851 |
| grouped prompt MoE | 58038449 | 57495502 | 0 | 131150 | 58169599 | 32.5878 | 0.3502 |
| traced prompt integration | 17900137 | 17758691 | 0 | 35049 | 17935186 | 9.6370 | 0.0853 |
| adapter accuracy and warm HTTP checkpoint | 12802631 | 12667533 | 0 | 26524 | 12829155 | 7.2088 | 0.0779 |
| MoE critical path profiling and HTTP concurrency | 15002877 | 14891151 | 0 | 25112 | 15027989 | 7.8547 | 0.0626 |
| GPQA-10 and measured stage bounds | 18152685 | 18030767 | 0 | 38727 | 18191412 | 9.7367 | 0.0940 |
| MoE gate traffic and projection overlap during GPQA-10 | 5801260 | 5715922 | 0 | 17668 | 5818928 | 3.6758 | 0.0493 |
| B16 MoE pipelining during GPQA-10 | 8164986 | 8026535 | 0 | 20885 | 8185871 | 5.1536 | 0.0540 |
| configuration buffer and sparse TP4 checks during GPQA-10 | 3519742 | 3483973 | 0 | 10121 | 3529863 | 2.0846 | 0.0274 |
| router precision diagnosis during GPQA-10 | 10370273 | 10276379 | 0 | 31688 | 10401961 | 6.1292 | 0.0690 |
| warm validation cache and two-user serving | 9726763 | 9655694 | 0 | 21349 | 9748112 | 5.2848 | 0.0603 |
| 256-token fused prompt expert pipeline | 9332337 | 9280812 | 0 | 17499 | 9349836 | 4.8245 | 0.0444 |
| profile decode and validate scheduling changes | 26109385 | 25883190 | 0 | 46032 | 26155417 | 14.0041 | 0.1338 |
| Check prompt windows, dispatch buffers and prefix reuse | 2902105 | 2870484 | 0 | 6023 | 2908128 | 1.6421 | 0.0136 |
| Adopt larger dispatch buffer and test timing with early MoE selection | 6022181 | 5942170 | 0 | 13363 | 6035544 | 3.5515 | 0.0370 |
| Stream expert activations for larger prompt chunks | 14169532 | 14031495 | 0 | 30387 | 14199919 | 7.9324 | 0.0914 |
| Validate 133 KiB dispatch capacity and larger prompt windows | 8507921 | 8426921 | 0 | 24525 | 8532446 | 4.9998 | 0.0614 |
| Profile expert stages and compare output head layouts | 3679596 | 3645932 | 0 | 6224 | 3685820 | 1.9766 | 0.0167 |
| Validate serving at 133 KiB and check protected value columns | 9896730 | 9793943 | 0 | 21829 | 9918559 | 5.6130 | 0.0508 |
| Repair delayed release and prefix copy initialization | 1720343 | 1706305 | 0 | 7195 | 1727538 | 1.0826 | 0.0149 |
| Measure true cold prefill and check the served adapter | 9331117 | 9276782 | 0 | 12886 | 9344003 | 4.6608 | 0.0314 |
| Reduce expert startup with parallel routing | 17698218 | 17598597 | 0 | 31367 | 17729585 | 9.0911 | 0.0846 |
| Validate larger embedding and FFN windows, prepare SWE checkpoint | 5423089 | 5347853 | 0 | 8888 | 5431977 | 3.0965 | 0.0201 |
| Isolate score rounding in near-tied routing and replay real API requests | 10147569 | 10080675 | 0 | 16130 | 10163699 | 5.2126 | 0.0391 |
| Reuse repeated expert weights within a decode batch | 8440702 | 8399523 | 0 | 14426 | 8455128 | 4.2663 | 0.0511 |
| Overlap expert tile exchange with the next group and measure projections | 4568367 | 4474088 | 0 | 10749 | 4579116 | 2.9738 | 0.0619 |
| Account for mixed precision and test protected GDP and head accuracy | 5571512 | 5490055 | 0 | 11998 | 5583510 | 3.3276 | 0.0378 |
| Desynchronize expert column reads and profile in-flight group transfers | 2457142 | 2425036 | 0 | 6425 | 2463567 | 1.4839 | 0.0151 |
| Serve SWE easy with recurrent prefix reuse and audit the run | 4532753 | 4480051 | 0 | 12604 | 4545357 | 2.7178 | 0.0310 |
| Overlap prompt MoE fabric delivery with latent expansion during SWE | 5358581 | 5297482 | 0 | 18062 | 5376643 | 3.3303 | 0.0393 |
| Pack batch MoE gate and latent inputs into row tiles | 2787413 | 2752638 | 0 | 11583 | 2798996 | 1.8426 | 0.0200 |
| Add a held-out fp32 check on model-written SWE tokens | 9110515 | 9038417 | 0 | 24631 | 9135146 | 5.1774 | 0.0463 |
| Test generated prefix reuse against cold replay and overlap GDP output | 3349611 | 3335446 | 0 | 5025 | 3354636 | 1.6485 | 0.0133 |
| Correct shortcut RMS reduction and separate cache effects from baseline route errors | 3082035 | 3062347 | 0 | 5792 | 3087827 | 1.6141 | 0.0158 |
| Trace full-model time and routing with in-batch expert reuse | 12200726 | 12100597 | 0 | 24215 | 12224941 | 6.6099 | 0.0678 |
| Multicast expert inputs and isolate the million-token index error | 11443094 | 11373328 | 0 | 22010 | 11465104 | 5.9879 | 0.0515 |
| Tie hardware attempts and costs to commits and work items | 763746 | 759178 | 0 | 2474 | 766220 | 0.4392 | 0.0057 |
| Correct the SFPU build and measure the first 2048 combined schedule | 9816014 | 9758932 | 0 | 18097 | 9834111 | 5.0841 | 0.0363 |
| Test FP32 wide residual storage on the shortcut path | 7828145 | 7791858 | 0 | 13109 | 7841254 | 3.9314 | 0.0308 |
| Verify all-layer sparse prefill ownership and short SWE hard readiness | 8677905 | 8614891 | 0 | 13754 | 8691659 | 4.5002 | 0.0503 |
| Verify CB29 repair, audit fused programs and run hard SWE | 3877880 | 3823631 | 0 | 10655 | 3888535 | 2.3896 | 0.0322 |
| Stream completed expert rows into fabric while later groups run | 6366774 | 6314889 | 0 | 12280 | 6379054 | 3.4322 | 0.0356 |
| Bound expert weight reuse and inter-core transfer savings | 6690705 | 6624133 | 0 | 17599 | 6708304 | 3.8862 | 0.0391 |
| Measure accuracy with FP32 storage in all decode residuals | 7346237 | 7301198 | 0 | 13617 | 7359854 | 3.8255 | 0.0295 |
| Reduce decode expert idle time and verify route-weight savings | 11939757 | 11805206 | 0 | 18992 | 11958749 | 6.5582 | 0.0592 |
| Pipeline expert planning with parallel selection | 9157464 | 9099444 | 0 | 14409 | 9171873 | 4.6803 | 0.0382 |
| Verify combined prompt schedules against 2048 baseline | 2692451 | 2669917 | 0 | 4861 | 2697312 | 1.4427 | 0.0107 |
| Free the fabric sender semaphore slots and verify streamed expert reduction | 6954897 | 6922314 | 0 | 12336 | 6967233 | 3.5230 | 0.0415 |
| Retain the low part of the shortcut through the gate dot product | 2998900 | 2980639 | 0 | 5814 | 3004714 | 1.5709 | 0.0180 |
| Trace 32K KL regression after larger scheduler chunks | 12853848 | 12795212 | 0 | 18388 | 12872236 | 6.3227 | 0.0631 |
| Isolate grouped MoE scatter and reordering costs during hard SWE | 5891305 | 5853463 | 0 | 10868 | 5902173 | 3.0788 | 0.0309 |
| Overlap expert output writes with next latent reorder | 5330026 | 5261370 | 0 | 14869 | 5344895 | 3.2486 | 0.0518 |
| Balance protected GDP readers and trace 32K accuracy | 5125408 | 5050608 | 0 | 11635 | 5137043 | 3.0840 | 0.0286 |
| Keep the wide mix and TP sum in FP32 through the residual update | 6514272 | 6428845 | 0 | 17638 | 6531910 | 3.9605 | 0.0512 |
| Bound router delay and diagnose cached prompt replay | 4946908 | 4895101 | 0 | 13278 | 4960186 | 2.9036 | 0.0243 |
| Extend corrected gate inputs to batched decode | 6151069 | 6107284 | 0 | 10865 | 6161934 | 3.2278 | 0.0348 |
| Locate first prefill divergence across GDP modes and chunk sizes | 4717173 | 4694492 | 0 | 5500 | 4722673 | 2.2792 | 0.0226 |
| Correct the batched gate argument list and rerun route capture | 7233027 | 7189882 | 0 | 11485 | 7244512 | 3.6805 | 0.0385 |
| Partition prompt expert groups across three sets of workers | 9794161 | 9752785 | 0 | 12779 | 9806940 | 4.7433 | 0.0541 |
| Test direct FP32 unpack on gate and residual paths | 4314510 | 4289893 | 0 | 5723 | 4320233 | 2.1418 | 0.0250 |
| Isolate 2048-row replay mismatch at the 4096-token checkpoint | 6898578 | 6810763 | 0 | 12982 | 6911560 | 3.9461 | 0.0328 |
| Protect all L1 projection panels through their last reader | 6405424 | 6366175 | 0 | 8567 | 6413991 | 3.2031 | 0.0310 |
| Share gate and expert weight space for B16 | 9903158 | 9842495 | 0 | 21570 | 9924728 | 5.2851 | 0.0562 |
| Check device penalty sampling and time suffix prefill | 8717246 | 8680468 | 0 | 11414 | 8728660 | 4.2230 | 0.0437 |
| Compare GDP modes and cross-check real suffixes after four thousand tokens | 9771087 | 9732256 | 0 | 11302 | 9782389 | 4.6556 | 0.0568 |
| Integrate three-way partitioning in the fused prompt expert layer | 8885430 | 8800242 | 0 | 14323 | 8899753 | 4.7745 | 0.0789 |
| Isolate the GDP precision change and measure full-stack prefill with 2048 physical rows | 7846493 | 7780799 | 0 | 15070 | 7861563 | 4.2407 | 0.0403 |
| Profile three-way prefill stages and price same-expert weight reuse | 8325465 | 8265177 | 0 | 17555 | 8343020 | 4.4906 | 0.0426 |
| Check generated versus prompt cache arithmetic, qualify agent accuracy and bound TTFT tail overlap | 2424001 | 2373761 | 0 | 5918 | 2429919 | 1.5881 | 0.0163 |
| Overlap expert sums and TP4 transfers with residual work on the eight prompt tilers | 7806663 | 7747124 | 0 | 15409 | 7822072 | 4.1915 | 0.0378 |
| Validate split prompt tails, ordered projection and partition timing | 9172259 | 9113753 | 0 | 19312 | 9191571 | 4.8860 | 0.0487 |
| Remove L1 overlap with all FP32 decode buckets live in prefill capture | 11910166 | 11776709 | 0 | 23389 | 11933555 | 6.7139 | 0.0679 |
| Measure full 32K prefill and reduce shared projection traffic | 9834670 | 9746606 | 0 | 21705 | 9856375 | 5.4714 | 0.0583 |
| Measure the B16 decode bottleneck by suppressing W1 and W2 work independently | 6644948 | 6596602 | 0 | 18408 | 6663356 | 3.7617 | 0.0353 |
| Qualify high precision defaults and test a second wave of B16 recurrent heads | 17234707 | 17084736 | 0 | 33052 | 17267759 | 9.3557 | 0.0863 |
| Tile the batched decoder’s post-reduction expert expansion and prefetch all three columns | 9863341 | 9789586 | 0 | 21547 | 9884888 | 5.3678 | 0.0518 |
| Fuse the exact activation and routing multiplier for a single live decode row | 19878804 | 19728073 | 0 | 31104 | 19909908 | 10.3412 | 0.0852 |
| Match prompt and decode residual precision across chunk boundaries | 6365379 | 6306864 | 0 | 15753 | 6381132 | 3.6210 | 0.0353 |
| Pipeline grouped prompt projections and scatter across adjacent expert groups | 6156993 | 6101758 | 0 | 9922 | 6166915 | 3.2795 | 0.0510 |
| Parallelize shortcut normalization and routing over all sixteen up-projection workers | 7920228 | 7856401 | 0 | 13916 | 7934144 | 4.2098 | 0.0653 |
| Stream prompt gate outputs into routing during the projection | 6181452 | 6105190 | 0 | 8181 | 6189633 | 3.3794 | 0.0422 |
| Combine faster bit-identical GDP and MoE decode schedules for a full-step comparison | 11523384 | 11427463 | 0 | 20108 | 11543492 | 6.1427 | 0.0561 |
| Pack W2 prompt outputs as one network packet per routed row and bank | 17177125 | 17055270 | 0 | 33790 | 17210915 | 9.1485 | 0.0825 |
| Measure the critical path across all sixteen prompt reduction windows | 4383968 | 4361768 | 0 | 7002 | 4390970 | 2.2024 | 0.0181 |
| Test grouped GDP precision and mixed vocabulary weights with the faster decode schedule | 10295218 | 10237583 | 0 | 15608 | 10310826 | 5.1804 | 0.0515 |
| Batch the fabric sender reads in each prompt expert layer | 4577707 | 4545551 | 0 | 7140 | 4584847 | 2.3611 | 0.0342 |
| Compare projection placements and dense prompt readers | 849830 | 825378 | 0 | 3215 | 853045 | 0.6544 | 0.0156 |
| Integrate exact decoder and prompt schedules | 4171725 | 4140941 | 0 | 7458 | 4179183 | 2.2010 | 0.0266 |
| Pipeline prompt latent normalization with the next window | 3795984 | 3766921 | 0 | 7811 | 3803795 | 2.0517 | 0.0333 |
| Measure packed prompt projections and eight-row fabric reads through vLLM | 2395067 | 2379323 | 0 | 2669 | 2397736 | 1.1844 | 0.0144 |
| Profile per-lane stalls in the fused prompt expert program | 5738628 | 5693112 | 0 | 13987 | 5752615 | 3.2009 | 0.0401 |
| Test one producer and consumer per expert group instead of eight | 11624690 | 11516919 | 0 | 24923 | 11649613 | 6.4659 | 0.0881 |
| Feed full latent rows into the paired expert kernels | 2510410 | 2492249 | 0 | 5439 | 2515849 | 1.3597 | 0.0174 |
| Balance assignment across the three prompt expert pipelines | 5201026 | 5161462 | 0 | 10559 | 5211585 | 2.8035 | 0.0374 |
| Integrate six-shard long context attention and verify full KV capacity | 6089638 | 5998559 | 0 | 14155 | 6103793 | 3.6943 | 0.0386 |
| Correct unaligned latent reads in the expert pair trial | 3503379 | 3475594 | 0 | 10711 | 3514090 | 2.0410 | 0.0172 |
| Measure short and 32K divergence using million-token KV precision | 6957395 | 6909640 | 0 | 12190 | 6969585 | 3.6335 | 0.0308 |
| Reduce per-tile overhead in the three-way prompt expert kernel | 3706256 | 3684495 | 0 | 7899 | 3714155 | 1.9638 | 0.0184 |
| Verify task-scoped SWE image evidence and inventory | 2993968 | 2978550 | 0 | 6071 | 3000039 | 1.5576 | 0.0135 |
| Quantify weight and compute stalls in the paired expert trial | 2328882 | 2305331 | 0 | 5647 | 2334529 | 1.3364 | 0.0119 |
| Repair million-context accuracy and isolate the compression penalty | 7545262 | 7490082 | 0 | 18208 | 7563470 | 4.1658 | 0.0443 |
| Test expert group widths with local bank reads | 2949472 | 2938073 | 0 | 4920 | 2954392 | 1.4632 | 0.0158 |
| Compare native sparse selection and recurrent rounding at million capacity | 7732122 | 7690127 | 0 | 11595 | 7743717 | 3.8758 | 0.0413 |
| Move 128 and 512 row expert layers onto three concurrent pipelines | 7960843 | 7913120 | 0 | 14418 | 7975261 | 4.1238 | 0.0301 |
| Attribute critical-path expert cycles to input, compute, and output waits | 7194611 | 7075517 | 0 | 16784 | 7211395 | 4.4543 | 0.0458 |
| Verify rounded GDP inputs on compact decode and prompt paths | 4062347 | 4011542 | 0 | 10936 | 4073283 | 2.4485 | 0.0256 |
| Split projection traffic between NoCs and overlap the W1 handoff | 7202300 | 7131595 | 0 | 16518 | 7218818 | 4.0790 | 0.0346 |
| Pipeline prompt residual reads and start shared projections on the first panel | 7557757 | 7517853 | 0 | 11814 | 7569571 | 3.7989 | 0.0310 |
| Qualify native early attention with long tables and four-user cold prompt packing | 4752367 | 4717729 | 0 | 11870 | 4764237 | 2.6390 | 0.0268 |
| Overlap the final shared and routed residual transfers across rows | 1574446 | 1562273 | 0 | 4198 | 1578644 | 0.8902 | 0.0129 |
| Reduce compact rounding work to active rows and measure end-to-end precision | 5409091 | 5374774 | 0 | 10489 | 5419580 | 2.8440 | 0.0266 |
| Fuse the prompt expert activation into one SFPU pass | 15152486 | 15065136 | 0 | 25022 | 15177508 | 7.7257 | 0.0664 |
| Compare selected prompt schedules across all 28 expert layers | 4054610 | 4026859 | 0 | 8623 | 4063233 | 2.1777 | 0.0224 |
| Overlap expert row assembly with first projection math | 7652037 | 7607356 | 0 | 18808 | 7670845 | 4.1527 | 0.0411 |
| Measure scan stalls and isolate long-context outliers under recurrent rounding | 10258787 | 10175741 | 0 | 16241 | 10275028 | 5.3843 | 0.0467 |
| Pipeline shortcut gathers for router and latent projection | 5607584 | 5562455 | 0 | 10341 | 5617925 | 2.9997 | 0.0209 |
| Validate tiled index-cache storage and inactive lanes in cold prompt groups | 7200895 | 7005441 | 0 | 11795 | 7212690 | 4.8376 | 0.0260 |
| Fix the 128-token layer 61 routing error with the original fp32 check | 30881680 | 30580932 | 0 | 54996 | 30936676 | 16.8382 | 0.1702 |
| Validate the expert input precision fix and measure W1/W2 read latency | 8760988 | 8704353 | 0 | 13625 | 8774613 | 4.4798 | 0.0477 |
| Reduce expert gather stalls and check precise reads across profiles | 6645280 | 6604544 | 0 | 8946 | 6654226 | 3.3255 | 0.0457 |
| Overlap shortcut normalization on the idle shared expert workers | 9355894 | 9313087 | 0 | 11521 | 9367415 | 4.5285 | 0.0631 |
| Test lossless MXFP4 expansion into BFP8_B expert tiles | 18898902 | 18797390 | 0 | 28150 | 18927052 | 9.4571 | 0.0963 |
| Adopt packed prefill after exact HTTP comparisons and profile the 384-row attention window | 3048882 | 3025302 | 0 | 5619 | 3054501 | 1.6235 | 0.0177 |
| Measure multicast and shared expert DRAM contention | 6148450 | 6116641 | 0 | 10775 | 6159225 | 3.1321 | 0.0338 |
| Validate decode and prompt floor accounting against saved traces | 6229874 | 6185873 | 0 | 8651 | 6238525 | 3.1724 | 0.0345 |
| Release precise expert reads and align validation and service memory budgets | 3079222 | 3065848 | 0 | 3865 | 3083087 | 1.4879 | 0.0141 |
| Replay every measured B16 token for profiling and time sampling separately | 4349777 | 4291875 | 0 | 4251 | 4354028 | 2.3500 | 0.0418 |
| Fix the compressed-cache agent p95 KL miss with independent normalization buffers | 6999495 | 6867183 | 0 | 23226 | 7022721 | 4.7344 | 0.1012 |
| Overlap batched expert projections at five-expert intervals while checking the precision fix | 6264200 | 6148787 | 0 | 19549 | 6283749 | 4.1648 | 0.0666 |
| Compare compressed and BF16 adapter accuracy after separating the two normalization buffers | 4148041 | 4117260 | 0 | 7444 | 4155485 | 2.1909 | 0.0347 |
| Test three-phase expert matmuls on exact MXFP4 input groups during adapter validation | 2900453 | 2876917 | 0 | 4958 | 2905411 | 1.5374 | 0.0215 |
| Isolate the B16 route replay failure and separate context inputs | 4828969 | 4789139 | 0 | 9076 | 4838045 | 2.5973 | 0.0281 |
| Verify the normalization fix across all 28 expert layers and audit both adapter profiles | 30726130 | 30527008 | 0 | 60079 | 30786209 | 16.2069 | 0.1584 |
| Parallelize single-user routing while validating split normalization and batched attention | 11187248 | 11124699 | 0 | 18395 | 11205643 | 5.6861 | 0.0522 |
| Test overlapping the next expert weight request with the current read on B16 | 15501622 | 15437264 | 0 | 21501 | 15523123 | 7.5498 | 0.0709 |
| Move prompt expert reductions to 64-row intervals and overlap them with fabric delivery | 5441691 | 5364766 | 0 | 14662 | 5456353 | 3.3478 | 0.0542 |
| Check prefix reuse across generated pages and validate revised HTTP defaults | 5878624 | 5761954 | 0 | 14933 | 5893557 | 3.8355 | 0.0517 |
| Tune expert DRAM requests under full-batch routing and check session accuracy | 6389164 | 6326914 | 0 | 13113 | 6402277 | 3.5533 | 0.0426 |
| Place expert readers on bank rows and test multicast index scans | 5861621 | 5813956 | 0 | 13326 | 5874947 | 3.2399 | 0.0518 |
| Reuse unpacked activation tiles across expert output columns | 7960278 | 7918250 | 0 | 13543 | 7973821 | 4.0452 | 0.0447 |
| Publish only prompt KV pages and repeat the generation control on one revision | 3356802 | 3338583 | 0 | 5395 | 3362197 | 1.6970 | 0.0167 |
| Align normalization and expansion to 64-row fabric deliveries | 3525604 | 3465322 | 0 | 6880 | 3532484 | 2.1436 | 0.0199 |
| Verify split multicast rectangles and exact batched cache writes | 3553650 | 3521770 | 0 | 8090 | 3561740 | 1.9873 | 0.0229 |
| Measure how grouped expert throughput scales from two to six lanes | 3479645 | 3453457 | 0 | 6638 | 3486283 | 1.8564 | 0.0236 |
| Test safe snapshot release under concurrent agent requests | 2591812 | 2570558 | 0 | 6895 | 2598707 | 1.4741 | 0.0199 |
| Fit the shared expert on 16 workers to make room for a fourth routed pipeline | 6941372 | 6903103 | 0 | 11263 | 6952635 | 3.5179 | 0.0323 |
| Time exact signed-word sampling on the faster B16 trajectory | 3311352 | 3296008 | 0 | 6210 | 3317562 | 1.6896 | 0.0229 |
| Enable short prompt windows and validate dynamic panel selection | 4068231 | 4051737 | 0 | 6524 | 4074755 | 2.0136 | 0.0205 |
| Model and test repeated weight reuse within streamed expert windows | 5584453 | 5562389 | 0 | 5777 | 5590230 | 2.6325 | 0.0206 |
| Isolate the five multicast counters from the fabric sender | 7431631 | 7391676 | 0 | 8575 | 7440206 | 3.6193 | 0.0291 |
| Run both expert residual reads concurrently using sixteen freed workers | 6354010 | 6322742 | 0 | 8272 | 6362282 | 3.1101 | 0.0350 |
| Enable paired shared columns and filtered per-chip attention at four and eight users | 10913498 | 10825101 | 0 | 14329 | 10927827 | 5.6104 | 0.0423 |
| Distribute expert weight reads across both NoCs by lane | 3902769 | 3867432 | 0 | 9437 | 3912206 | 2.2071 | 0.0209 |
| Run 16 shortcut workers alongside the 16 paired projection workers for prompts of 512 or more | 2223289 | 2201449 | 0 | 6841 | 2230130 | 1.3289 | 0.0150 |
| Check a delayed multicast and local attention refinement at compressed long positions | 4498233 | 4470130 | 0 | 7397 | 4505630 | 2.3088 | 0.0175 |
| Reduce the B1 expert reader skew and check GDP weight overlap | 3125428 | 3084287 | 0 | 6242 | 3131670 | 1.8125 | 0.0220 |
| Check dispatch stalls after the B16 projection change and the B1 depth 12 control | 2285474 | 2235138 | 0 | 6131 | 2291605 | 1.5420 | 0.0201 |
| Pair prompt workers to reduce the difference between first and last expert groups | 3786674 | 3755355 | 0 | 8295 | 3794969 | 2.0845 | 0.0178 |
| Validate two sampling workers per core and 128-logit regions in resident B16 decode | 4153799 | 4117774 | 0 | 11010 | 4164809 | 2.3757 | 0.0238 |
| Enable opt-in device sampling of first tokens with request-specific min-p | 3675712 | 3656325 | 0 | 5392 | 3681104 | 1.8333 | 0.0115 |
| Reduce attention index wait with four-reader multicast groups | 2583131 | 2563729 | 0 | 4366 | 2587497 | 1.3553 | 0.0192 |
| Check four active GDP rows and match 128-token HTTP floor to recorded expert routes | 4926992 | 4902743 | 0 | 10107 | 4937099 | 2.5594 | 0.0361 |
| Overlap expert column reads with prompt matmuls | 1645467 | 1631515 | 0 | 3807 | 1649274 | 0.9165 | 0.0152 |
| Check full BF16 prompt layout with a larger dispatch buffer | 2046898 | 2036243 | 0 | 3759 | 2050657 | 1.0501 | 0.0166 |
| Prioritize gate workers and serve their shortcut from two independent L1 copies | 2416363 | 2398193 | 0 | 5737 | 2422100 | 1.3341 | 0.0148 |
| Align sparse attention cutoffs for groups sharing index data | 3150950 | 3123427 | 0 | 5335 | 3156285 | 1.6830 | 0.0236 |
| Use all 32 idle workers for the shortcut then the shared prompt projection | 4127189 | 4107216 | 0 | 5277 | 4132466 | 2.0138 | 0.0157 |
| Measure cutoff alignment in four-reader groups and audit terminal sampling | 4356488 | 4330846 | 0 | 6991 | 4363479 | 2.2171 | 0.0174 |
| Enable dual sampler with 128-value regions and pair HTTP prefill sampling against host control | 5711896 | 5687569 | 0 | 8236 | 5720132 | 2.7991 | 0.0248 |
| Stream attention tiles from paired readers and compare row maxima | 3597336 | 3580943 | 0 | 3503 | 3600839 | 1.7036 | 0.0095 |
| Combine B1 expert placement, deferred W2 and larger dispatch ring on fixed trajectories | 3267360 | 3251612 | 0 | 5786 | 3273146 | 1.6581 | 0.0165 |
| Activate the validated 12-block GDP input buffer for single-user decode | 5255373 | 5223926 | 0 | 5901 | 5261274 | 2.5772 | 0.0231 |
| Adopt B16 paired GDP reads and the verified 149 KiB configuration ring | 3341835 | 3323903 | 0 | 5182 | 3347017 | 1.6803 | 0.0209 |
| Recheck BFP8_B vocabulary projection with precise routing and unchanged BF16 GDP | 5839345 | 5810171 | 0 | 9370 | 5848715 | 2.9323 | 0.0347 |
| Stream 24- and 48-tile sections of the gate and latent input | 3700965 | 3687500 | 0 | 4061 | 3705026 | 1.7452 | 0.0143 |
| Split sparse selection over both reader processors and verify exact top-2048 behavior | 9541838 | 9398006 | 0 | 14410 | 9556248 | 5.4863 | 0.0435 |
| Combine single-user GDP readout and residual reuse and bound expert prompt work | 521637 | 514668 | 0 | 1444 | 523081 | 0.3194 | 0.0052 |
| Time both prompt attention projections and overlap the next input | 2459819 | 2427779 | 0 | 6881 | 2466700 | 1.5027 | 0.0177 |
| Use the validated single-stream reader and deferred GDP reads and test helper waves | 3995184 | 3955136 | 0 | 10745 | 4005929 | 2.3322 | 0.0316 |
| Overlap standard attention traffic and recurrent activation reads | 2566746 | 2542543 | 0 | 5254 | 2572000 | 1.4208 | 0.0141 |
| Release MoE W1 outputs behind the next one to three input gathers | 6305511 | 6256043 | 0 | 11740 | 6317251 | 3.3678 | 0.0279 |
| Diagnose invalid retention mode 2 and exercise tied parallel selection | 6870449 | 6785280 | 0 | 10443 | 6880892 | 3.8132 | 0.0358 |
| Trial short GDP readouts for sixteen users and bound more expert reuse | 2407447 | 2338424 | 0 | 5066 | 2412513 | 1.6902 | 0.0197 |
| Retain single-user residuals, activate compact readout and test shared prompt keys | 2358050 | 2327763 | 0 | 9720 | 2367770 | 1.5622 | 0.0139 |
| Check larger expert reuse buffers on all ranks, including peak L1 | 5428834 | 5377106 | 0 | 10874 | 5439708 | 2.9996 | 0.0320 |
| Qualify the BFP8 vocabulary with compressed KV, greedy HTTP and seeded sampling | 1952186 | 1934437 | 0 | 4929 | 1957115 | 1.1129 | 0.0220 |
| Time the first complete 1048576-token admission with compressed KV | 929746 | 923852 | 0 | 3314 | 933060 | 0.5493 | 0.0116 |
| Shorten the wait between router panels and the expert plan | 6503059 | 6454700 | 0 | 11231 | 6514290 | 3.4180 | 0.0290 |
| Verify faster B16 recurrence and compare shared input tiling with direct reads | 1988041 | 1977081 | 0 | 4628 | 1992669 | 1.0636 | 0.0122 |
| Verify B16 route stability and measure decode with the revised vocabulary | 817112 | 813568 | 0 | 2361 | 819473 | 0.4482 | 0.0057 |
| Measure two-row scan updates and restrict RMS statistics to the live column | 3810660 | 3764413 | 0 | 7218 | 3817878 | 2.1645 | 0.0160 |
| Run and profile the one-million-token prompt, check filter costs on B1 | 6585409 | 6535558 | 0 | 11881 | 6597290 | 3.4883 | 0.0320 |
| Measure layer-dependent DSA scaling and overlap both B16 state gates | 2782394 | 2770473 | 0 | 4481 | 2786875 | 1.3828 | 0.0208 |
| Prototype direct W2-to-W1 latent delivery in the grouped expert program | 4503233 | 4471153 | 0 | 10798 | 4514031 | 2.4770 | 0.0410 |
| Capture real layer projections and chronological keys to reproduce slow 1M attention | 10742320 | 10669891 | 0 | 15176 | 10757496 | 5.4544 | 0.0520 |
| Compare merged index-score histograms on heterogeneous keys and captured activations | 4503294 | 4449555 | 0 | 12562 | 4515856 | 2.7122 | 0.0400 |
| Make resident first-token sampling the serving default and re-time both batches | 3478985 | 3428715 | 0 | 7735 | 3486720 | 2.0830 | 0.0231 |
| Measure asynchronous expert handoff in fused prompt layers | 7428116 | 7368473 | 0 | 14770 | 7442886 | 4.0153 | 0.0411 |
| Check B1 64-worker index selection with row and column prefix sums | 6024761 | 5995272 | 0 | 10402 | 6035163 | 3.0501 | 0.0322 |
| Compare prefill scheduling for concurrent long prompts | 2694865 | 2676240 | 0 | 5025 | 2699890 | 1.4205 | 0.0199 |
| Stream multiple expert weights concurrently for one user | 2596746 | 2583040 | 0 | 3942 | 2600688 | 1.3005 | 0.0180 |
| Apply 112-row routing to large prompt buckets and prepare eight-layer matched attention replay | 2703207 | 2693278 | 0 | 2367 | 2705574 | 1.2514 | 0.0134 |
| Measure full prompt with parallel sparse index selection and two senders | 4561169 | 4541746 | 0 | 4135 | 4565304 | 2.1375 | 0.0231 |
| Enable deeper per-worker expert reuse at B16 and check recurrent state through 1M | 3587319 | 3574074 | 0 | 3528 | 3590847 | 1.6767 | 0.0179 |
| Separate router stalls from prompt plan construction at 512 and 2048 rows | 3088930 | 3066848 | 0 | 6500 | 3095430 | 1.6634 | 0.0238 |
| Correct multicast expert bank order after failed exact-output check | 2492029 | 2442214 | 0 | 2783 | 2494812 | 1.4867 | 0.0139 |
| Validate column-only GDP updates for short and partial windows | 3704704 | 3677437 | 0 | 7345 | 3712049 | 1.9829 | 0.0216 |
| Overlap GDP projection handoff and quantify router arithmetic cost | 2110340 | 2090059 | 0 | 4463 | 2114803 | 1.1768 | 0.0212 |
| Compare exact ten-way quotient sharing on B1 expert routes | 5930111 | 5887613 | 0 | 9229 | 5939340 | 3.0642 | 0.0360 |
| Check the production 16-user arena and document program boundaries | 3666764 | 3645521 | 0 | 5164 | 3671928 | 1.8347 | 0.0177 |
| Drain all expert handoff atomics after a stalled experimental trace | 4969327 | 4945493 | 0 | 8445 | 4977772 | 2.5067 | 0.0296 |
| Test earlier shared score thresholds with the same recordings | 4815892 | 4791148 | 0 | 5478 | 4821370 | 2.3335 | 0.0244 |
| Check launch documentation against current defaults and remove unused DRAM accessor | 5647238 | 5613926 | 0 | 9079 | 5656317 | 2.8752 | 0.0225 |
| Verify the B1 prefix exchange at ties, longer tables and the 2048 boundary | 7487660 | 7419771 | 0 | 14478 | 7502138 | 4.0901 | 0.0460 |
| Qualify single-user decode combinations and profile expert prefill at 32K | 2492381 | 2464566 | 0 | 5483 | 2497864 | 1.4277 | 0.0171 |
| Recheck unequal expert assignment with current shared projection, prepare global index compaction | 6137060 | 6064418 | 0 | 14280 | 6151340 | 3.5781 | 0.0380 |
| Specialize the prompt expert activation for positive finite inputs | 2887540 | 2863915 | 0 | 6609 | 2894149 | 1.5989 | 0.0195 |
| Stress served cache eviction and explicit logprob requests | 7544479 | 7487227 | 0 | 13256 | 7557735 | 3.9831 | 0.0355 |
| Total (elapsed) | 1708942232 | 1694468254 | 0 | 3356002 | 1712298234 | 926.0317 | 9.6840 |
<!-- cost-end -->
Ledger export estimate 0.05 h, first export at 04:34:52 UTC. 3508142aac, 1797568476 precise readout did not compile. The SFPU reduction declarations require compute_kernel_api.h, added explicitly. Driver closed, job guard classified the kernel failure as unclean and reset at 04:34:46. Estimate 0.05 h. Mode 8187 vs 4091 904.90 vs 948.00 µs T512. 1797568355 all 512×16 heads and individual selected IDs matched the unpruned route with chronological ordering, 5.93/11.08/12.65/12.60 µs/token at prefixes 4096/16384/32256/32768.

### Wide residual storage trial

Estimate 0.4 h for a decode-layer experiment, then 0.8 h for integration and cross-batch tests if useful. BF16 inputs alone change 143 router sets out of 14336, including layer 5 position 17. Test FP32 storage between layers, saving only the projection inputs in BF16. Pure L1 storage changes by 54 KiB per worker for three slots with no DRAM floor change. Shortcut transfer of an additional 18 KiB by a single consumer costs at least 0.427 µs, 12 µs over all shortcuts. Inspect exact top-ten decisions at the failures and the whole output. Avoid changing the default until teacher-forced errors and service cost are known.

75907d4f36 / 1797568590 controlled greedy penalty results. Baseline switched to repeat token 29180 at a relative bias between 13.7265625 and 13.78125. At upper endpoint +0.4, applying presence 1.2, frequency 1.2 or repetition 1.5 moved the output to 3794 in each case. Raising bias to upper endpoint +1.6 restored 29180 under both additive penalties. All seven named upstream failures are visible-content assumptions with a reasoning model. See [API request IDs and evidence](serving/validation.md). No parameter disabled. The ten failed verdicts stand.

Estimate 0.15 h to verify the sparse projections and full window output when a query belongs to one rank for all four heads, against four independently computed heads on the same KV. T512 isolated result at 32K 12.629 vs 18.910 µs/token suggests up to 1.65 s saved for eight layers across 32K, likely smaller for a growing cache. Also prepare the hard SWE task with the same prefix policy and recipe as the easy task, allowing 1 h for agent and verification.

04:42 UTC. Estimated 0.2 agent-hour for correctness audit and 0.3 for hard SWE including review. The 512-row profile guard in 1797568744 found 5440 bytes of CB29 overlap with shared CB28 when allocating across merged core ranges. The profile marker is absent during inference. Split by the five exact ranges, keep the address and overwrite assertions, then check the other allocations. Hard SWE uses the same recipe as the easy case.

04:44 UTC. Estimate 0.25 h. In 1797568778 T2048 wide trailing sum, fabric and expansion took 3.124 ms after W2. At 128-row windows expect to hide up to 15/16 of the tail (~1.8 ms at the shorter window). Groups are allocated on first use. Once all down workers have written the groups allocated through row r, all ten expert results for every row through r are visible. Test asynchronous 128-row release with a separate byte per window for worker arrivals, reserving 8–11 for these notices. 1797568876 W1 multicast 20.33 ms at M16 lead 2, correct but much slower than 7.83 ms M16 lead 8, leave off. Packing order and reader locality matter.

At 8f320b5eb8, 1797569076, 1M sparse refinement restored all 2048 selected IDs at every sampled query (257.54 µs/token). TP4 exact verification against the unpruned equivalent passed on direct 512-row prompts through 32768 (1797569058). 1797569046 improved shortcut SFPU accumulation corrected the layer 5 position 0 set but not positions 17 or layer 27 position 511. On actual device inputs these all select the correct sets. CPU fp32 margins 0.000021 and 0.000084.

04:46 UTC. Estimate 0.15 h for expert throughput probes. Actual layer 5 synthetic T2048 M16 1456 groups × 2 × 768 × 1024 × 17/16 requires 4.75 ms reads with no reuse, 1.51 ms if each of 464 experts is read once. FPU critical column is 1456 × 32 tiles × 32 HiFi4 cycles at 1.35 GHz, 1.10 ms without stalls. 2.29 GB of activations cross between columns. Isolate weight loads, L1 exchange and FPU costs in a separate timing-only experiment with the original group schedule.

### Served checkpoint 0a830ad7c9

1797569121, 128 in / 128 out, three repetitions per point. B1 mean TTFT 103.361 ms, 9.2474 ms per decode, 108.138 per user and 108.143 aggregate tok/s. 5.625 ms DRAM floor (60.83%), meets complete tier. B4 308.354 ms, 15.726 ms, 63.591 per user and 234.557 aggregate. B16 1361.651 ms, 39.556 ms, 25.281 per user and 323.816 aggregate. Wall throughputs 100.165, 221.944, 320.539 tok/s. No preemptions or host sampling (0/381 each). 1797568899 warm and cold replies identical, 19616 tokens restored over four requests. The generated continuation warm elapsed 0.187 s vs 8.046 s cold, 0/776 host steps.

04:48 UTC. The layer 1 wide dense test passed in 1797569113. Integrate the FP32 residual option for teacher tests (estimated 0.8 h above). Store embedding and final residual in a single BF16 allocation per boundary because the vocabulary matmul consumes BF16 and no shortcut points back to the embedding after layer 1. Use the leader shard for intermediate B1 residuals if batching is enabled. Prefill still uses BF16, so measure long positions too.

04:50 UTC. b6d47397b8 1797569256 cache window 64 B16 with route replay verification. All 4 × 80640 recorded IDs identical. At C4096 forward 34.6347, feedback 37.8957 ms. At C32768 forward 40.1811→35.8298 ms (MoE 26.21→21.59 ms), feedback 40.7248→39.1195 (MoE 26.21→23.84 ms), 41.468% with sampling. Combine with striped gate and latent checks. At B1 1797565012 schedule 7 140.989 µs, representative expert worker finished after 94 µs while last activation reached the router at 110 µs. Estimate 0.2 h to measure all reader skew and try alternative placement. 16 µs × 28 layers bounds gain at 0.45 ms/step for that tail alone. Test exact route prompts for speed floors. Candidate 64-row GDP and packed gate savings in tt/gdp/notes.md.

b401c5b0d0 / 1797569439 guard passed all four ranks at T512 with CB28 767936, CB29 776128 and zero corrupted words in all three passes. Shared 453, 856, 937, 1134, 5492, 6020 µs. In decode use separate per-group timestamp CBs as well. Test per-role alternate NoC reads (schedule bits 6–9, shared/gate/latent/expert) and prefetch after selection but before latent completion (bit 5), saving at most the observed ~14 µs gap on schedule 23.

b66e9e5e2f 1797569454 completed the audit of static CBs in 51 layouts / 6846 descriptor inspections through 2048-row prefill and B16 decode, without detected overlap. Assumes common CB base, no persistent kernels, identical ordering and 64-byte alignment. Warmup plus capture used 48,996,352 B of trace per chip. Set launcher reserve to 64 MB for further work.

04:53 UTC. Estimate 0.12 h. Overlap first-use expert grouping with parallel selection. Profile 1797568054: 1928.5 µs through selection plus 750.68 µs to construct the group list. 56 workers each signal after four rows (~70 µs selection) so the planner can work on the ordered list with up to nine batches still to come. Expected saving at most ~600 µs on T2048 or 0.27 s on T32768.

04:56 UTC. Estimate 0.25 h. 1797569706 7a7237c3dd complete DSA program owns queries and directly reads striped key data. Update, residual and KV/index caches exact vs 512-row control. Prefix 2027 12.98→7.21 µs/row, 30720 21.53→11.69. Combined upper gain ~2.6s at 32768. Combine with GDP mode 16379 and parallel L1-panel MoE with rolling 16-row tiles, 8 bursts ahead and 128-row fabric windows. Compare last logits at every length with 1797568138.

1797569694 layer 27 multirow precise BF16 still missed one route in 4, relative routed error 0.07258 and output 0.01543. 1797569741 FP32 storage on layers 27, 5, 14 matched 11/12, including layer 5 position 17. Layer 27 position 511 exact on actual BF16 shortcut, differs from teacher and misses output threshold (0.04409). 1797569521 aligned prefix snapshots hit 32736 of 32768, same greedy IDs but maximum returned log probability difference 0.04063. 115/161 host sampled (requested logprobs). Keep generated snapshots experimental pending distribution check. Release launcher selects at most 524288 BF16 pool tokens unless context requires more, guards developer endpoints behind an opt-in flag.

04:56 UTC. 3e4b960f99 1797569755 failed during descriptor creation. L1-projection + tail attached all 16 semaphore IDs to the sender workers, leaving none for the bidirectional fabric link teardown and flow control. The job guard performed an unclean-exit reset. Use 0–3 on senders for routed arrivals. The same indices on separate helper cores receive fabric delivery notices. Keep helper 8–11 for W2 completion. Estimated correction 0.05 h.

0fb549c28e 1797569868 subtractive timing test, layer 5 T2048. Suppressing weight reads / activation gathers / both / dot products / all three after initializing both rings measured M16 7.867 / 7.566 / 6.880 / 7.911 / 5.302 ms vs 7.920 ms control. M32 9.098 / 5.516 / 5.500 / 9.218 / 4.903 ms vs 9.101 ms. Suppressed paths produce invalid outputs by design. Reusing expert weights alone at best removes 52 µs per layer, so keep the planner order. Next bound reorder and scatter pressure.

04:59 UTC. Estimate 0.2 h for the decode precision test. CPU isolating individual BF16 rounding sites over 14336 rows changes 143 sets for input, 136 for intermediate sum, 139 for the final shortcut, 272 for all three. Feed a second BF16 correction vector to the same 16 gate workers, reusing all gate weights. Expected cost 96 additional 8-row tiles at 16 HiFi4 cycles, 1.14 µs FPU per gate worker plus the pack/unpack on one router. Keep the latent path unchanged. Test all three known disagreements.

05:00 UTC. 0fb549c28e 1797569892 served adapter with 2048-token scheduler chunks and 128/256/512 physical buckets. Short 482 KL 0.001932 / 0.004938, 98.13% top1. 128-prefill 354 KL 0.001860 / 0.004857, 98.59%. Long 482 KL 0.00302129 / 0.00727049, 98.76%. Long exceeds mean limit by 0.00002129. First 128 mean 0.008279 vs 0.006574 in 1797562713. Keep original limits and trace outliers. Estimated 0.3 h diagnostic plus 1.0 h correction and re-measurement.

1797570009 f7decc1889 combined M16 lead 8 with parallel routing, L1 projections and 128-row overlap tested at 512, 513 and 2048. Measured 4.453, 4.506 and 13.636 ms. 2048 first plan 2.65, expert work 7.87, tail 2.94 ms. Gains over earlier 20.999 ms schedule include 7.363 ms on the 2048-row test.

Outlier 32799 alone contributes (0.412091-0.172534)/482 = 0.000497 of the mean difference, higher than the entire regression. All three paths have the same top-1 there. 32769 increased 0.12280→0.20180, 32768 decreased 0.14984→0.07194. Generate 32K fp32 layer references for the 512-row suffix (estimated CPU 0.5–1 h under load). SWE hard started on f7decc1889 at 05:01:53 UTC.

05:04 UTC. Estimate 0.12 h for diagnostic controls. In the 5.3 ms M16 residual when the matmul, gather and DRAM loads are suppressed, the serial planner takes ~0.75 ms and the W2 worker makes 40960 local 32-byte reads and 40960 remote 32-byte writes, with 1456 output barriers. The standalone diagnostic additionally writes activations and group metadata from slot zero. Disable that instrumentation for representative timings and bound the two 32-byte streams and their interaction.

05:06 UTC. Estimate 0.15 h. At T2048 M16 standalone, 1456 barriers at even 150 ns each cost 218 µs. Grouping output writes by four and overlapping completion with the next reorder might save ~0.2–0.4 ms. Vary the publication burst while keeping 32 groups ahead. Each burst adds one 24-by-32 and one 32-by-24 semaphore fanout. Estimate 0.1 ms from halving synchronization at 8 groups vs 4, unless backpressure or larger buffers cost more. Test against the exact up and down outputs of the original.

05:10 UTC. Estimated 0.18 h. On 6ef4e255c8 layer 5 row 235, normalized input relative error 0.002866 with gain 0.999719. The scale reduction, first mix, and TP sum presently round before use. In a broad-precision control, preserve the three-way mix and RMS statistic through normalization, and reuse CB11 to avoid rounding TP contributions twice. Expect ~0.0017 relative error with pristine input (one BF16 output), plus upstream accumulation error end to end. A 1 µs regression per sublayer costs 72 µs, 0.75% at B1. Test both buckets and keep the baseline available.

SWE-hard 1797570113 on f7decc1889. 25/25 captures, all tool calls, 19,320 output tokens, 740,704 of 801,229 inputs cached, no preemptions, 0/19,320 host steps. Agent 355.454 s, 54.35 tokens/s wall, 81.46 HTTP, 101.36 weighted decode, TTFT mean 1.7014 s. Inspected all commands. Local git log/status/diff, pathlib edit to xarray/core/dataarray.py and pytest, no external fix.

Verified pydata__xarray-3993, raw and audited 1/1 [20.65%, 100%] after a further 151.257 s of verification. Both short tasks passed, pooled 2/2 [34.24%, 100%] on separate commits. These checkpoints do not establish the 100-task result.

At 6ef4e255c8, 1797570626 streaming both planner and tail passed at 512, 513 and 2048 in 4.092, 4.149 and 11.389 ms. At 2048 first plan 2.166, last expert completion 10.773, last residual 11.272 ms. Total benefit 2.247 ms on top of the 13.636 ms result, projected 1.01 s across 32K. 1797570680 generated checkpoint at 1280 restores but fails exact cold replay, mean KL 0.002416 and 127/128 top-1. The first decode logit differs. Keep this mode off. Isolate prefill sizes and checkpoint types on the same prompts. Estimated 0.25 h.

05:13 UTC. 1797570602 B1 layer 5 profiled schedule 7 at 139.866 µs, 39/55/71/135/263/519/327/775 all slower (139.907–142.331). Router input mix ready 20, gate ready 33, selected weights ready 50, last expert output 111, shared projection 124 µs. DRAM readers finish 23–94 µs (shared) and 9–35 (gate). Estimate 0.20 h. Overlap the ten 23-bit probability divisions and activation load with expert weight fetching, upper gain 17 µs, likely ~3 µs. Also vary read request VC by bank and reader to reduce skew, target 4 µs of 12 µs gap in gate completion after input receipt. Require identical rank results and fp32 checks.

05:15 UTC. 3bb604febe 1797570872 precise shortcut mix, residuals and gate correction matched all 12 sets on layers 27, 5, 14 including the three failures. Layer 27 row 511 relative error after low correction 0.000818, margin 0.00008371, maximum sigmoid error 0.00005859. Extend to batched striped and direct readers (estimate 0.18 h). Each active gate worker reads another 6 KiB per row and reuses the same 96 tiles, adding 96 HiFi4 matmuls per M8 and no DRAM. Upper bandwidth cost on 16 independent readers is ~3.1 µs for each row at 32 GB/s per core, ~3.1 µs per B16 per core with 16-way striping before distribution. No extra latent matmuls.

1797570820 and 0837 verified exact T2048 state and residual in modes 16379 and 81915 against 128 mode 2043, 3212.429 and 2364.281 µs. 1797570856 streamed MoE tail alone passed 512, 513 and 2048 at 4.119, 4.174 and 11.668 ms.

05:17 UTC. 1797570887 3bb604febe value-protected GDP, short mean/p95 KL 0.002134/0.006261 and top1 98.34%. 128 prefilling gave 0.001034/0.004113 and 98.87%. Long mean/p95 0.003744/0.006178 and 97.93% top1 (first 128 mean 0.010972). Reject for now. The previous 128-only long baseline used GDP mode 27. Compare the same 512 teacher tokens layer by layer in mode 27 vs 2043 while holding 128 rows, then change only the physical chunk, then only the combined schedule. Estimate 0.15 h. The short score with 128 prefilled rows changed despite the same number of rows, so measure at that position too.

05:18 UTC. a6dcac1402 broke construction of multirow routes. In 1797571027 and 1797571075 the Python argument list evaluated a compile flag before it was defined. Remove this unintended expression, leave the flag on kernel descriptors. Repair estimate 0.03 h plus device tests.

05:21 UTC. 1797571125 (a6dcac1402) T2048 timing-only masks with diagnostic writes removed, units ms. M16 control 7.686, suppress reorder 7.509, scatter 6.936, both 6.774, up gather 7.481, down gather 7.447, all 3.316. M32 8.701, 8.700, 9.119, 9.298, 5.442, 5.618, 2.399. 1797571155 correct standalone burst test. At M16 and 32 groups ahead, burst 2/4/8/16 took 8.586/7.666/7.638/8.623, combined writes 9.343/8.026/7.642/9.004. No clear reason to change from burst 4. At M32 the best was 8.628. Reject combined writes. The W2 reorder alone saves at most 0.18 ms on M16, far short of the activation gather effect on M32.

Estimate 0.35 h for a new expert exchange and 0.5 h for integrating with the two projection phases if it pays. Split the ordered expert groups round-robin across three independent sets of eight up and eight down workers. A core covers all 4 up or 3 down output columns on one bank. Retain K order and one tensor per direction. W1 activation gathers at M32 T2048 fall from 852 × 32 × 24 × 2048 B to 852 × 8 × 24 × 2048 B, W2 from 852 × 24 × 32 × 2048 to 852 × 8 × 32 × 2048 B. Estimated saving 1.7–2.3 ms based on the 3.08–3.26 ms bounds above. At 1.35 GHz each worker's 284 × 96 × 64 FPU cycles cost at least 1.293 ms. Weight floor unchanged at 2.781 ms including repeated reads and 1.514 ms unique on this prompt.

ecc86174d4 1797571249 B1 short teacher with FP32 residuals and precise shortcut 482 rows mean KL 0.001639, p95 0.005466, top1 98.76%. 1797571311 exact residual mix and full TP update, layer 5 row 235 FFN normalized relative error 0.001684 vs 0.002866 before. Measured 140.648 µs vs 139.866 under profiling. Without low-order gate correction layer 27 row 511 still misses an expert despite exact local score order. Keep this failure as a regression case. 1797570872 with correction 139.60–140.60 µs over all three layers, matched all 12.

05:24 UTC. 1797571325 ecc86174d4 prompt-only cache reuse exact on all 384/384 teacher logits, restores 1152 and 4096 tokens, cold outputs agree across runs. Both 1797571418 and 1797571429 passed 512-row vs 128-row comparisons at 0/2027/4096/14100 including both caches. Keep generated-page reuse disabled. Generation with sparse attention normalizes before PV, while prefill applies reciprocal after the product. Restoring state that includes decode therefore differs from re-prefilling identical tokens.

Estimated 0.15 h. Even the corrected readout's FFN shortcut shows 0.000818 relative input error at 27/511 vs ~0.000003 expected from two rounded BF16 components. tt_metal/api/tt-metalium/base_types.hpp specifies that default Float32 unpack may narrow in source registers. Compare explicit UnpackToDestFp32 on the four copy-only buffers and the correction buffer where active. Keep scalar broadcast and FPU sources on default unpack. Target less than 0.0004 error at that row and the same top-ten gate decisions.

05:25 UTC. 1797571445 7f42bcda4a combined prompt candidate (GDP 16379, DSA own + canonical + direct, M16 ahead 8, parallel router and projection in L1) matched the old 128 logits exactly at 80.244 ms. 4096 ran once in 1.2774 s, then failed the intra-job replay check comparing synchronized per-layer replays to the original full prefill. Max absolute logit difference 1.14666. These timings cannot qualify. Estimate 0.4 h to audit the 2048 allocation, replicate with five uninterrupted replays, localize and correct.

05:27 UTC. Found a concrete lifetime hazard in the L1 projection: each of 16 tilers formerly expected 40 × N signals for N reused panels. A faster reader's second signal can cover another core's missing first signal. Instead use one byte per 128-row panel (40 arrivals) in four words, on the tilers at semaphores 12–15, separate from the readers using those indices. Also wait for the last short panel before CB27 becomes the CB16 activation store. Estimate 0.08 h, at most one extra 16-way atomic fanout per consumer per 512 rows. Use the same replay checks. 1797571540 verified 4,280,408,064 GDP bytes across layers 0, 2, 70, modes 16379/32763/81915 vs 2043, 512 vs 128 and 2048 vs 512. The additional batch gate overlap variant in 1797571516 failed at B16 rank 0, keep off.

05:29 UTC. 4f6a9134d5 1797571687 B16 layer 27 exact routing on every row, striped 771.534 vs direct 887.478 µs with correction, pipeline, reuse 64. Layer 5 B4 exact at 308.318 and 316.420 µs. Next B16 launch failed the CB guard, region ends at 996032 and live storage begins at 931712. Unclean job reset at 05:28:28. Estimate 0.13 h to share the 196608 B gate or latent projection tile buffer with the expert cache. Weight readers wait on semaphore 3 from every router after all 40 producers submitted gate and latent outputs. First-phase weights are dead at that point. Round shared allocation up by at most 8704 B per core, saving 187904–196608 B without reducing cache slots. Also release stale test inputs between layers.

Mixed head 1797571576 4f6a9134d5 gave 0.001994 / 0.004832 and 97.93% top1 short and 0.003047 / 0.007582 and 98.55% long. Mean over bound on this configuration. Keep off.

05:33 UTC. 3aa29a50cf 1797571868 B16 133 KiB stripe and reuse 64. All 80640 route IDs matched on all four comparisons to 06fbfb4b66. C4096 forward 33.0586 ms, sampled 36.3791 (43.229%). C32768 forward 34.3368, sampled 37.5471 (43.204%). Sampled improvement 3.178 ms vs 40.7248 and 1.572 ms over unstriped reuse. Q8 / 4-shard indexer at 0cee062935 passed both 524288 and 1048064 in 67.547 and 93.946 µs/token with index readback.

Estimate 0.3 h for on-device penalty sampling. Upstream API parameter run had 9148 penalty-related host steps out of 14817. At B8, 48.47 vs 22.00 ms/step, saving up to 219 s in the suite, no anticipated GPQA/SWE gain. Check all transformed logits and ids on device against the FP32 oracle. Estimate 0.18 h for suffix timing and a bound counting the actual expert union, minimum prefix index traffic, and a range for prior KV rows read.

05:35 UTC. 3aa29a50cf 1797571979 finished. Eight offset traces (0,1,12,29,30,31,32,63) reproduced all teacher logits in 1797569892 exactly. All 576 pairs of sublayer outputs, normalized inputs, and updates compared exactly when varying admission chunk alone from 128 to 2048. The long regression vs a92665ee36 therefore cannot be attributed to admission chunk at these positions. Compare the earlier kernel mode with the present implementation. 1797571958 exact hybrid attention on the 1M-capacity test and both sides of the transition.

Suffix probe uses the warm GDP state and KV pages from the profiled prompt. Restore the same lane before each suffix and check exact logits against separate route collection on the same data. Floor range counts compulsory index rows once, then the minimum to maximum union of selected earlier KV rows. New suffix rows are generated in this pass. When a suffix would exceed 1048576, use the last legal physical window and report the exact starting position.

05:38 UTC. 1797572200 08695fbec4 three-way grouped W1/W2 exact on all four ranks against original for M16 and M32 at 128 and 2048. T128 M16 1.630→1.590 ms and M32 3.459→1.751 ms. T2048 M16 7.690→7.578 and M32 8.898→5.311 ms, a larger saving than projected, 3.588 ms. Proceed with the 0.5 h integration. Preserve all 56 workers for the preamble. Use 48 in the expert stage, reuse consumed weights in CB26/1 and have pairs of rank-local peers share the latent row buffers. Need early per-window tail signals from every W2 worker before row helpers may sum. Project ~2.2 ms net saving on the 11.39 ms layer. Estimate extra handoff and gather ~0.5 ms.

1797572109 e9fccc4746 precise shortcut + FP32 residual B16 short teacher identical to B1 1797571249 including full candidate file SHA256 abd5f0a43f2a5d778dca4d0c4d676e354c0375777b0ef069efb9e0e4a12f47a2. 1797572246 08695fbec4 direct unpack with FP32 TP accumulator and gate correction passes all 12 cases, 27/511 relative error 0.00040045 vs 0.000818. Layer 27 141.68 µs vs 140.60.

05:43 UTC. 1797572260 08695fbec4 each of five full pinned replays of T2048 and T4096 reproduced the synchronized traces after the CB fixes (8816 CB checks in 51 layouts). Times 0.61188 and 1.26653 s. 1797572345 replacing the mixed head left KL mean 0.003064 / p95 0.00755 long so remains off. 1797572493 per-user device penalties (all buckets) matched 32505856 FP32 logits. Plan HTTP check before adoption. GDP BF16 rebalance projects a 3.07 µs lower up floor, estimate 0.18 h with profiling. Three-way prompt layer posted after 0.07 h, timings and audit pending.

05:44 UTC. Job 1797572507 residual comparison failed for modes 27 vs 2043, 282755793 values across 72 layers. First divergence GDP layer 0 all 512 rows, rel L2 0.001873, max 0.0078125. Same binary and mode 2043, 128-row vs 512-row chunks matched every element. 2043 vs 16379 at 512 also matched. Estimate 0.22 h for bit bisection, 0.12 h for release-path prefill measurement configuration and a new teacher. Job 1797572462 DSA dense vs sparse merge at prefix 1166 also failed (2974/4096 unequal head elements). QKV inputs, keys and index writes match. Keep investigation of PV and softmax precision separate. Job 1797572471 B4 and B16 corrected router passed including layer 27.

1797572579 1d2ad334ef hybrid native DSA, GDP 81915, MoE 16×8 with 128 windows, overlap tail and plan, parallel routing + L1 panels, T128 and T4096 bit identical to 1797568138 last logits. Median 97.30 ms (86.50–107.42) and 1060.60 ms (1056.17–1078.98). T4096 synchronization by layer type in ms vs FPU floor was GDP 162.46/26.56, DSA 199.49/5.68, E 668.89/42.71, dense 63.44/4.07. Suffix at prefix 4096, exact state restore validation, ms measured vs compulsory reads vs math floor for lengths 128, 512 and 2048 respectively 86.00/26.48/2.49, 169.66/35.76/9.96, 543.17/43.88/39.84. Probe elapsed 0.019 h + binding and planning.

Additional plugin commit ed420ec after d398268 isolates history forwarding for host penalty sampling and bad-word filtering when prefill resumes generation. Opt-in host_resume_sampling_history. Plugin ruff clean. Agent observed 105 of 108 runner tests passing, same DP failures on baseline. CPU serving subset 63/63.

05:46 UTC. 1797572200 T2048, 852 M32 groups, 464 distinct experts. On 48 cores the critical matmul chain is 284 × 96 × 64 / 1.35 GHz = 1.293 ms, asymptotically plus one final down group. Weights require 2.781 ms at 512 GB/s, 1.514 ms with perfect reuse. Measured standalone 5.311 ms. Estimate 0.13 h to measure weight, reorder, W1/W2 communication, scatter, SFPU and FPU costs by suppressing work after the rings are primed. Keep separate from validations. In parallel 1M sparse Q8/S4 sharded cutoff 83.107 µs/token, down from 93.95. Check with prefetched scores and S6.

05:48 UTC. Job 1797572743 7b49aa3a34 pure prefill matched at 1024/1152/1280 splits with poisoned-lane restores. Copy exact. First decode at position 1167 altered 9 history values in GDP layer 0 (max 0.015625), next logits max difference 0.215656 and terminal 0.9576 after 4096 tokens. Keep generated saves off. Predicted upper saving ~1.5–1.6% on two SWE trajectories. Agent continuation 1797572828 7b49aa3a34 through adapter at B4 capacity 131072 with 524288 pooled, admission 2048 and physical 128,256,512, prefilled 33811 in 19.055 s, scored 512 eligible KL 0.001842 mean / 0.009025 p95, top1 99.219%. Estimated 0.1 h for DSA normalization concurrency checks.

05:50 UTC. Job 1797570626 M16 T2048 first accumulation completion to first normalization start 210.1 µs with TP4 fabric. From first normalized write to last residual 5.741 ms over 16 panels. New three-way schedule compresses expert weights to ~5.3 ms and makes the postprocessing chain more critical. Each rank must receive up to 2048 × 8192 × 3 = 50.3 MB, ~1 ms even at 50 GB/s, plus ~0.1 ms per panel of sum, normalization and residual work. Use eight tilers, previously idle after projection, for routed sum so the next TP transfer can launch while helpers finish the preceding residual. Predict saving 0.6–1.5 ms for 2048 via a one-panel head start, 0.22 h estimated. Compare byte identity on FP32-golden inputs and final logits.

05:51 UTC. Job 1797573011 acf38e9a84 passed full three-way prompt checks 512/513/2048. 4.091/3.995/11.030 ms. Only 0.359 ms saved vs 2.2 ms predicted. T2048 plan 2.135, down completion 7.348 vs 10.773 previously, but the first 128-row sum now finishes at 5.546 and the first TP completion at 5.981. Last residual 10.909. The remaining gap supports the independent sum path. Estimate 0.2 h in parallel for grouping DSA dense queries.

05:52 UTC. Job 1797573031 acf38e9a84 failed 512 vs 128 comparison only after enabling bit 512, modes 1019 and 2043, first row, 1203 projection bytes on chip zero and 580205 residual bytes per rank. Through mode 507 exact. Ordered reduction queued. Job 1797572932 eb230df82c recorded 6683/6453/6478 routes for the prompts from the earlier B1 HTTP T128 test. Exact terminal replay. Floor with these route unions 31.6605 ms, 30.63% of wall. Q8/S4 selection with shared cutoff and score prefetch 1797573049 times 10.944/18.226/60.560 µs per query at 32K, 131K, ~1M, saving 22.55 µs at the largest. Compare 6 shards and assert baseline equality. Estimate 0.10 h on the checks. Estimate 0.08 h to keep 1–4 row APC tails on prefill arithmetic. The former decode shortcut could save ~0.18 s on 2 tasks but risks incorrect session reproducibility.

05:55 UTC. 1797573092 f19549a3ef failed during prefill capture after B16 precise decode bindings. Static CBs through address 966272, persistent allocations start at 929600, 36672 B conflict. TT_THROW, reset and cooldown per device-jobs. Eligible static footprint 751488 B with the current 133 KiB config ring. Estimate 0.18 h. The M32 three-way high water 863232 B can shrink by 131072 via reusing the now-consumed CB27. Use 64 KiB for W2 reorder, enough for ten 6144 B groups at lead eight. Take the rest for one immutable column. Shared projection workers retain independent buffers. Reduce tiler CB25 to two 8-tile blocks. Share B1 boundary endpoint with B16 as for the existing residuals.

The same queue serializes the flat projected rows and mixed rows for GDP and DSA with B1. Share this storage too for an additional 18432 B. Job 1797573284 c7f1b2b81e modes 133115 and 212987 bit identical against 27 at T512 vs T128, including all projected values, updated state and every residual. Estimate 0.13 h for matching the 2048 case and measuring 128-row K reuse.

05:59 UTC. Job 1797573442 c7195cf1c2 passed all checks. Static high water now 699392 B vs 863232. Three-way plus tiler sums T512/513/2048 4.103/3.704/9.498 ms. T2048 planner 2.172, first TP4 arrival 6.050, last W2 7.372, last residual 9.373 ms. Saved 1.533 ms vs predicted 0.6–1.5 ms. The old wide sum timestamp is invalid when the tilers sum. Elapsed through device validation 0.13 h including queue. Job 1797573416 T512 DSA normalization bitwise, 357/183/97/72 µs for 8/16/32/48 workers. 1797573293 c7f1b2b81e HTTP penalties matched vLLM in 163/163 greedy IDs for both all-device (0/66 host) and mixed (12/66) schedules. Solo >2^61 seed exactly repeatable for 34/34, seed+1 different. A logprobs neighbor changed the stream from position 2 during fallback to host RNG. Keep off while investigating. See serving/notes.md.

Bound the shared projection. Its 32 workers each read 2048 × 6144, 2048 × 2048 and 2048 × 2048 B from DRAM, over 670 MB total, 1.31 ms at peak before accounting for contention with the routed weights. First stage measured 1.79 ms. Each worker's W1 matmul critical path is 64 × 96 × 64 cycles = 291 µs, plus SFPU. The NoC read floor is also 291 µs assuming full 32 bytes/cycle on a single lane. Estimate 0.32 h to share this input and time the critical layer, projected net ~0.5 ms saving. Estimate 0.16 h for cross-mode GDP and DSA identity checks.

06:01 UTC. Job 1797573465 c7195cf1c2, split APC 1–4 rows at 1184 and 2048 exact cold, fresh and restored including every GDP state. 1797573532 instrumented standalone partition T2048 M32, control 5318 µs, no weights 4811, gather suppressed 5338, 1 of K dots retained 5152, no reorder 5318, no scatter 4770, no reorder/scatter 4777, no up gather 5315, no down gather 5364, no activation 5177, no dot chain or activation 5118, suppress weights/reorder/scatter/dots/activation 2637, also omit gathers 1390. Weight reuse alone can save at most ~0.51 ms before changing other stages. The shared workers can each fetch and tile one slice, publishing once per 64 rows. With a two-slot producer ring, all workers posting panel i implies reads of i-1 complete before slot i+1 is written. Budget 24 KiB per core, 32 KiB reclaimed in the input CB. Estimate 0.06 h for timing. Quantify the first-128 sum on the previously idle tilers.

06:03 UTC. 1797573582 f2c74ff8a8 precise corrected B16 teacher (physical 128/256/512, GDP 2043), short mean KL 0.002231, p95 0.005557, top-1 99.17%, short after first 128 0.002277 / 0.004087 and 99.15%, 32K 0.002941 / 0.005697 and 99.59%. All within bounds. 1797573561 212987 exact T2048 GDP 4423 µs vs 2364 µs for 81915, +132 ms at 4096 across 32 layers. Apply selectively if useful. Prefer bitwise exact designs. Estimate 0.18 h to bound B16 TT decode. Per expert W1 and W2 each read 835584 bytes on each chip, 160 invocations per layer, 522 µs before reuse at full bandwidth, plus up to 49 µs for shared and gate weights. At 112 distinct experts the routed floor becomes 366 µs. B16 layer 27 measured ~772 µs. Find the critical stage by holding one initialized weight stripe hot or suppressing compute for each role separately while keeping all routing, handshakes, token transfers and fabric. Timing only, never feed the output to correctness tests.

06:05 UTC. 1797573699 f2c74ff8a8 through the vLLM adapter, capacity 16, 2048 scheduler and physical 128/512/2048, GDP 212987, hybrid native DSA, M32 three-way expert groups with lead 8 and streamed tails, FP32 residuals, shortcut correction, striped reuse 64. Full static CB audit passed 6077 instances of 51 layouts. 32K prompt 9.72238 s, scored 482 eligible tokens mean KL 0.001832, p95 0.004915, top1 98.55%. Short 482 at 0.002231, 0.005557, 99.17% and short after 128 at 0.001031/0.004402, 99.15%. Use as next precision baseline. Estimated 0.22 h for qualifying combined defaults and 0.5 h in parallel for overlapping the two waves of B16 GDP, expected 20–40 µs per layer. 1797573817 B1 BF16 rebalance 92.74/92.59 µs vs 97.18/97.45. Job 1797573795 Q8/S6 14.76 µs per token at 131K and exact. Job 1797573829 dense attention query groups passed through prefix 3584, all head and index checks.

06:08 UTC. Selected the precise corrected decode at all batch sizes with striped B8/B16, reuse 64, and default scheduler chunk 2048. The 1797573699 measurement is the precision control. The new candidate adds overlapped sum, ordered mode 475131, 32 query norm workers, faster DSA input projection and dense query grouping. Keep batch and prompt layouts independent. DSA 1797573856 exact against controls including every cache and residual at physical T2048, 2.744/5.184/9.669 µs per row at prefixes 0/2048/30720. 1797573989 ordered reuse 3419.095 µs, -1004 vs 212987. Estimate 0.12 h for the new teacher measurements. Test limiting ordered accumulation to layer 0 for an upper gain of 523 ms at 32K, relying on observed disproportionate sensitivity of this layer at the residual.

25f77a7651 1797573882. Isolated three-way and tail changes at mode 81915 reproduced 1797568138 last logits bit for bit including 32K. Cold times T128 82.58 ms, 4096 923.56 ms, 32768 8.02633 s. FPU 2.94/8.56/8.00%. Over T32768 synchronized total by stage in s GDP 1.246, dense 0.510, DSA 2.233, MoE 4.207, embedding 0.030, head 0.001. At prefix 30720 subsequent 128/512/2048 rows took 97.40/184.83/538.55 ms, compulsory read floor 24.93/35.03/42.62 ms. Job 1797574006 L1 tiled sharing slightly slowed the T2048 critical layer, 9.498→9.897 ms instead of projected -0.5 ms. Shared W1 1.76→4.07 ms from operation start, first sum completed at 5.72 ms and last at 8.40. Keep that variant off.

06:10 UTC. B16 ceiling job 1797574076 485ccf55bb with profiling on. Layer 27 (87 distinct) 762.78 µs, first weights ready 155.41, W1 out 635.26, W2 partial out 668.73. Replacing W1 or W2 reads by a single hot stripe saved 53/52 µs, both together saved 59 µs. Single K in W1 saved 58 µs, W2 4 µs. Suppressing W1 activation saved 65 µs, all three compute changes saved 87 µs. Suppressing all five costs gave 369.19 µs. Layer 5 (97 distinct) measured 776.99, W1 ready 157.61 done 663.44, W2 out 677.01. Saved 74.4 with reads hot, 56.3 reducing all math, 409.7 both. The trailing 94–100 µs includes a final shared projection of three columns at K24. With M8 this takes two groups not sixteen per column, FPU floor 6 × 24 × 16 cycles or 1.71 µs per core at 1.35 GHz, 72 tiles of weights per core can arrive before W1 ends. Predict 30–50 µs saving on B16. Estimated 0.23 h. Test byte equality for every output on every rank alongside FP32 comparisons.

1797574117 DSA windows passed on new defaults. 1797574139 two-wave GDP B16 159.18/160.82 µs, not enough change vs 160.82/159.16 to prefer. 1797574165 check_alignment expected goldens in the ephemeral code snapshot, must resolve checkout-relative path instead.

06:13 UTC. 1797574204 57699002e0 new defaults passed 6077 CB checks (51 layouts) and the teacher. The 32K prefill time fell from 9.722 s to 8.147 s. KL and top1 match 1797573699 in all three aggregate windows including long mean KL 0.00183195. 1797574170 modes 212987 and 475131 exact vs mode 27 at 2048. 1797574029 Q8/S6 compressed 46.060 µs per query at 1048064. Estimate 0.16 h for one-row SFPU. Job 1797574076 mask 16 bounds the activation gain by 43–65 µs at B16. The stock FP32 tanh iterates eight register pairs of 32 elements per face across all four faces. Single-row decode needs two registers per top face, 1/8 the iterations. Apply the same FP32 function scaled by 1/16, then max with zero, square, scale by 256, multiply by the original route score. Estimate 30–48 µs/layer saving at B16, less than 3 µs at B1. Require bitwise equality.

06:15 UTC. Job 1797574407 47f1076eee high-precision B16, 5 × 8 steps at each context on seeded KV. C4096 33.667 ms forward and 37.313 ms sampled (floor 16.263, 43.59%). C32768 34.658 and 38.636 sampled (floor 16.659, 43.12%). Profiled sampled mean layer totals at C32768 GDP 5.659, DSA 6.694, E 22.845, dense 0.477, readout independently 1.114, embedding 0.015 ms. E per layer 815.88 µs incl 62.5 µs between TP4 receipt and final expansion. Expect 30–50 µs savings. DSA proposal 0.12 h. At 1M the measured Q8/S6 selection and refinement ~9.2 µs per token, parallel final selection using both data movers might save ~4 µs per query, under 34 s in an entire 1M prompt. Check against the existing selected IDs and per-query heads.

06:18 UTC. 1797574507 71a34241ab B16 eight-row final projection 777→749, 793→761, 806→770 µs at layers 27, 5 and 14 respectively. All outputs exact across all ranks and passed FP32 checks. ~15 µs gain at B8. 0.12 h through first measurement. 1797574553 ordered-layers pilot stopped in JIT on an unused typedef from the selection change. 858f394eeb guarded the declaration. Estimate 0.18 h to test precision parity before and after prompt layers. The BF16 prompt input diverges from precise decode at normalization, risking first-layer amplified drift. Reuse the exact FP32 path with +6 KiB per helper and estimated 1–4 µs/row per normalization before overlap. Compare windows and cumulative drift to decide.

06:19 UTC. CPU fp32 long_trace at 32K correct down to the last logit vs independent CPU run. Older 1797571979 T2048 trace at suffix offset 31, vs this fp32 reference, relative residual error 0.00394 after layer 0, 0.00799 by 20, 0.0128 at 23. First missing expert at 24, 0.0257. By layer 55 missing 4 and output rel 0.245, final 0.374. Trace current preset on same inputs. DSA 1797574709 splitting KV data mover work at 2048/3584 lowered sparse attention time 555/558 to 426/425 µs per 256 rows with reference checks. 1797574531 split-direct exact, index score + native selection 352+173 and 676+261 µs at 16K and 32K versus score alone 423/814. Estimate 0.12 h to combine with direct L1 qnorm handoff and verify across windows. At 2048 the latter eliminates ~100 MB of projection DRAM reads, bounded by ~200 µs on the critical path.

06:20 UTC. 1797574732 f9c44dbb30 single-row SFPU at B8 471/491/484→444/459/458 µs, B16 779/793/813→696/743/766 µs, layers 27/5/14. Exact all final outputs against standard activation across all 4 ranks and valid against fp32. Elapsed through measurement 0.10 h. Check B1 and combined tail change at full-model depth before selecting.

Prompt proposal estimated 0.16 h. At T2048, 284 sequential groups per expert lane currently serialize input gather and output publication around the matmul itself. Even with both input and weight CBs double buffered, the writer waits for the current result before gathering the next group. 1797573532 bounds 5.32 ms standalone by 4.77 ms when W2 scattering is free, 2.78 ms per chip for all compulsory and repeated weights. Two in flight with no extra memory should save 0.5–1.1 ms/layer at 2048. Keep the backpressure on W1 input release with lead >=2. W2 issues a release only after all W1s have completed the corresponding group. Test both sides independently and together.

06:23 UTC. f9c44dbb30 1797574752 16-prompt served check passed first-token FP32 argmax, continuation, staggered greedy and concurrent seeded vs solo. Host sample 46/541 decode calls (8.50%, intentionally includes host policies), 465 resident, 20 page-only. Decode buckets 1/2/4/8/16. Post-trace free DRAM 1401759744 B per chip at 526848 slots. a1dd76f021 1797574928 high precision B1 seeded C4096 9.5232/9.5822 ms, floor 5.6720 ms (59.56/59.19% forward/sampled). C32768 9.8403/9.8990 ms floor 5.7867 ms (58.81/58.46%). Sampled breakdown M 3.480, DSA 1.247, dense 0.372, E 3.811, head 0.895 ms. Keep precision pending cheaper alternatives passing all accuracy tests.

Estimate 0.26 h for B16 row-parallel shortcut. First W1 ready in 155–158 µs B16 vs 85–86 µs at B8 (1797574076). Four routing workers process four rows in series before notifying weight readers and no expert worker is active until after selection. Use the 16 W1 workers without gate columns for both shortcut RMSNorm and selection while leaving gate and latent workers untouched. Keep a coordinator on one formerly dedicated router. Aiming to remove 60–90 µs per E or 1.7–2.5 ms/step with no arithmetic change. About 120 KiB extra static CB on W1-only cores. Retain identical checks across all ranks and 3 layers.

06:25 UTC. 1797574988 a1dd76f021, only enabling the eight-row expansion. All four 179200-ID B16 route tensors replayed exactly. C4096 sampled 36.5033 vs 37.3129 ms. C32768 forward 33.7945 vs 34.658, sampled 37.8032 vs 38.6364 ms. Savings ~30 µs/E as predicted. 1797574968 GDP alignment shows the expected 0.23% relative difference in normalized values between precise decode and baseline prompt layer 70. 1797575071 dual-NoC Q8/S6 passed. Compare precise prompt and profile the router and expert overlap.

06:27 UTC. Correction for 1797575071, the Q8/S6 41.440 µs/row test used two processors for merge, not dual-NoC KV, enabling split merge after exact checks. 1797575111 split direct 5.051 and 8.361 µs per row at 2048/30720. 1797575132 at 475131 prompt precise matched B1 bitwise at normalized x, projected values and history through the two GDP tests, including correction of layer 70's 0.00233 relative normalization difference. Layer 70 still has 0.000456/0.00325/0.00154 differences in state/update/residual. B16 matched B1 at all six sites.

Estimate 0.10 h. In 1797573442 2048 prompt rows, gate workers completed at 1308 µs and the plan was ready at 2172 µs. The NOC1 readers have no task between bringing in projection weights and fetching selected experts. Have the 16 gate cores notify all 56 consumers after each 224 rows. Use separate 8-bit counters so each consumer sees all 16 instead of a sum mixing multiple groups. Plan remains ordered across panels. Ceiling 864 µs, expect to save 500–700 µs/layer or 0.22–0.31 s over a 32K prompt.

1797575146 a1dd76f021. Ordered first layer only, split K 81915 in later GDP layers. 32K 7.60086 s (-0.546 s vs expected -0.523), long KL 0.00200367/0.00721060, top1 99.79%. First 128 long 0.004722/0.017987/100%, compared with 0.00456/0.01049/98.44% ordered throughout. Short full identical to 1797574204, after 128 prefill 0.000910/0.003692/99.72%. Elapsed 0.32 h through replay incl JIT recovery and queue. Continue evaluating the trade against FP32 and served performance.

06:29 UTC. B1 single-row activation ee83f2c53b 1797575274 and 1797575288 passed exact comparisons and routing on all layers 5/27/14 × rows 0,17,235,511. Layer 5 140.905→131.585, 27 142.827→131.519, 14 141.682→131.927 µs. B1 savings ~0.28 ms rather than expected <0.084 ms. 76cbb3c929 1797575301 integrated T2048 L1 handed-off Qnorm + split KV + split direct exact residuals and caches vs T128 at prefix 0/2048/30720 in 2.411/4.338/7.558 µs per token, down 0.333/0.846/2.111 from 1797573856. Job 1797575321 stage overlap W1/W2 00,10,01,11 T513 2482/2462/2487/2467 µs, T2048 5313/5259/5338/5278 µs. All exact on 4 ranks at both sizes, best -53 µs, ~1% of grouped time. Retain the original loop default since benefit is small and cost of alternative is longer live ranges. 0.15 h elapsed through tests. Compulsory weights only 1514.496 µs, actual with repeat groups 2781.

Estimate 0.2 h to qualify integrated bit-preserving decode candidates. GDP 1797573817 rebalanced B1 byte equality all eight comparisons, 1797572906 overlap batch equality all eight from B2–16. Expect reductions of 0.5 ms B1 and 0.52 ms B16 just from GDP, plus B1 0.28 ms or B16 2.1 ms from activation and expansion. Require route equality vs 1797574407 and precision checks. Optional BFP8_B GDP plus mixed precision head would save another ~1 ms B1 but the actual change depends on pipeline overlap.

06:31 UTC. The B16 four-byte-per-counter row pipeline has been timed in layer tests but remained off in Model.bind_batch. Include it for B8 and B16 in the next opt-in run with the previously estimated 50–120 µs ceiling before reuse. Also record every batch-one expert ID in the untimed pass. The previous floor counted exactly ten experts per layer in that case, which is invariant by construction. Verify range and uniqueness directly in every case.

06:32 UTC. 76cbb3c929 1797575374 full 1048608-slot compressed KV adapter, 31989760 trace bytes, remaining DRAM 199387136 bytes per chip, largest free 23876992 B/bank. Two cold prompts each at T128/T4096 averaged 0.091299/0.964325 s, FPU 2.66/8.19%. 4634 CB audit instances in 23 layouts. 1797575446 alternating GDP 999419 exact 3516.349 µs at T2048 (+97 vs 475131). 1797575463 integrated split merge failed on 176 B excess in TT's stock 69 KiB dispatch ring. Update component tests to use the 133 KiB production ring and correspondingly smaller worker L1. No gate changes. Expected fix and test 0.05 h.

06:33 UTC. Estimate 0.12 h. T2048 W2 currently scatters 20480 rows × 8 banks × six 32-byte packets per destination. Use the hardware packer to untilize three adjacent columns together on output. This reduces 983040 packets to 163840, same 31.5 MB of data. No additional workspace. Timing mask 32 in 1797573532 bounds the gain at ~548 µs. Expect 250–400 µs at T2048, conditional on no pack stall. Verify bitwise, including padded tiles.

06:34 UTC. d74d475cc7 1797575582 ordered 475131 with FP32 boundary exact to T128 piecewise and 3412.511 µs at T2048, within 0.2% of controls. 1797575601 overlapped shortcut matched all outputs with FP32 layer checks. B8 at 27/5/14 426.69/438.89/440.03→408.85/421.80/423.15 µs, B16 656.93/699.74/725.20→608.11/639.84/667.05 µs. Layer 14 last selection 156.45→79.83 µs. 0.18 h elapsed through tests. Queue full B16 exact route test. In parallel compare 40 up workers for GDP T2048, expected 1.9–2.4 ms at 1.165 ms FPU floor (see tt/gdp/notes.md).

06:35 UTC. 1797575632 on d74d475cc7 replayed all eight sampled 32K logits from 1797574204 exactly. At offset 31 the first different expert vs FP32 moves earlier from layer 24 to 17, but final residual relative error drops from 0.3744 to 0.0918. At offset 12 first differing selection shifts 13→51 and final error 0.3338→0.0246. Largest KL now at offset 0, same top-1, 0.18895 ordered vs 0.16843 split after layer 0. Offset 0 residual error at 0/23/34/71 now 0.0031/0.0045/0.0356/0.1354, first differing selection layer 28. No evidence of a broken selector. Further precision decisions use aggregate and bucket KL, including the agent sample.

Prompt dense pipeline (~0.45 agent h) targets 2650 µs at T2048 from 7740 µs using 32 resident W1 and 32 W2 workers with 0.874 ms per side compute floor. Short DSA direct selection (~0.12 h) targets another 8–10 ms of T128 at 32K by avoiding per-shard selection. Check fused outputs vs control.

06:38 UTC. ab81faef0a 1797575735 streamed prompt scores, planner ready T2048 2172→1522 µs, down done 7009 µs, sum first/last 5224/7753, expansion 5812→8937, layer 9105 vs 9498 µs (-393, below forecast of 500–700). T512 4091.9 and T513 3634.6. Estimate 0.07 h additional timing. After the sum of rows 0–127 all 16 windows have 3.88 ms to completion despite 1.79 ms remaining expert reads. The 1.35 ms tail after all sums or ~605 ms per 32K prompt bounds the gain from increasing overlap there. Sample the 16 windows separately on representative workers to identify waits and balance.

1797575756 ab81faef0a activation plus final projection, balanced selection and projection pipeline still off. B16 all 4 × 179200 IDs exact. C4096 forward 29.2132 ms, sampled 34.5209 ms (47.11%). C32768 30.4005 ms forward, 35.8514 sampled (46.47%), vs 38.6364. E now 710.94 µs per layer vs 815.88, matching the combined expectation. 1797575698 compressed DSA 6-shard windows exact at 0/31744/131072, 2.899/10.146/15.975 µs per token. 1797575832 fbcd334795 paired GDP 2047995 exact at T2048 2832.710 µs vs 3516.349. Save 0.35 s across 32K at the measured difference or 0.30 s vs 475131.

06:41 UTC. fbcd334795 1797575885 B1 rebalanced GDP overlap and exact row activation C4096 8.9278 ms forward, 8.9157 ms sampled (5.6720 floor, 63.62% sampled), C32768 9.1923 and 9.2421 ms (5.7867 floor, 62.61% sampled). Sampled M 3.0510, DSA 1.2554, dense 0.3710, E 3.5871 ms. Full step saved 657 µs. Real expert reads recorded on 4 × 11200 ID checks. 2e438dd497 1797575939 compressed six-shard split merge exact 2.905/9.567/15.405 µs at prefixes 0/31744/131072. 1797575966 long-table B1 tp_shared 183.4/236.9/535.2 µs and tp_filter_dual 161.4/207.2/490.3 at 32768/131072/1048575. Choose filter on both NoCs, exact checks. 1797575991 M32 precise boundary T2048 9673 µs. Final 8 window releases ~147 µs apart, first four 548/499/404/169 µs while expert traffic still active. 1797576013 W2 pack exact 2480→2474 µs T513, 5311→4808 µs T2048 (95% of observed 548 µs ceiling within measurement noise). Test in fused program. Estimated 0.12 h for local B16 GDP inputs, avoiding the ~26 µs between first projections and recurrent update.

06:42 UTC. 1797576031 paired and unpaired forty-core GDP exact 2993.96/3510.08 µs, behind thirty-two paired. 1797576013 W2 pack cut 503.5 µs of 548 ceiling, ~92%. Probe the separate exposed fabric stalls in 1797575991. The first four 128-row exchanges require 1 MiB each per chip read by two cores, a 12.1 µs NoC read minimum at 43.2 GB/s per core. Each reader currently waits 64 times per panel behind expert traffic. 2048 receive timestamps progress 6094/6642/7141/7545 µs before dropping to ~147 µs each. Even allowing for later sum completions, the receiver is ~940 µs behind the last sum after 5 panels. Issue 4, 8, 16 reads per barrier with 2 batches buffered, targeting 400–700 µs lower latency. Keep all page boundaries and arrival semaphores. Check every output word against one read. Estimated 0.12 h.

At 06:44 UTC, 1797576068-2e438dd497 B16 with pipeline, row activation, exact tail tiles, parallel shortcut and overlapped GDP reached 25.583/26.803 ms forward and 31.451/32.805 ms sampled at 4096/32768 (51.707/50.783% sampled). This saves 5.831 ms at 32K from 38.636 ms. All four 179200-ID comparisons match 1797574407. Integration took about 0.20 h. Next budget 0.12 h concurrent for GDP placements (worker 24 last on 49 of 64 panels) and dual-NoC readers for dense prompt projections (single test, 2.117 ms at T2048, 0.1355 s projected at T32768).

06:45 UTC. 1797576188 without parallel shortcut at B16 C32768 sampled ~34.56 ms vs 32.805 ms with it, E stage 19.13 vs 17.38 ms per step. Candidate defaults include this change, panel routing, GDP 2047995, DSA mode 3 with split KV/direct selection, and dense prompt pipeline 1 (1797576147 L1 T128/512/2048 374/708/2117 µs, exact). Expect to remove ~0.36 s dense, 0.30 s GDP, 0.16 s MoE and ~0.4 s DSA from T32K. Allow 0.25 h including serving checks.

06:46 UTC. Estimate 0.16 h for two-window prompt tail. At 1797576170 L27 the final twelve 128-row stripes recur at 140 µs, normalization to expansion is ~50 µs, expansion to combine ~70 µs. Pipeline the next normalization during expansion and the next expansion during combine. At most 6 × 50 µs can be hidden on this tail, expect 150 µs per T2048 E with uneven arrivals (~67 ms at T32K). Preserve independent even/odd credits through every stage. No additional receive storage.

1797576269 mixed head, protected V and ordered GDP only at layer 0, 32K prefix 7.1415 s. KL mean/p95 and top-1 short 0.002202/0.004356/98.13%, long 0.002771/0.006810/98.13%, agent 0.002143/0.008375/99.41%. Near mean bound on long and ~50% above best teacher KL, keep separate from schedule defaults until isolated gain. 1797576396 at 6adbf3b054 T2048 gate panels plus row pack 8186/8235/8044 µs at L5/14/27 vs 9105/9143/8908, ~0.40 s T32K if retained.

06:48 UTC. 8fcf20e6c4 1797576493 helper pull bursts 1/4/8/16 gave 8163.0/7765.5/7601.7/7602.5 µs on T2048 L5. Identical tensors incl. T513, choose eight (699392 vs 786432 B max static CB and tied). Savings 561 µs vs ~450 µs prediction, 0.25 s projected 32K. T513 3573–3584 µs. About 0.11 h elapsed including queue. Enable packed writes on partitioned M32 and eight-row reads for T>256, measure HTTP cold latency. 1797576411 6adbf3b054 with prompt FP32 wide boundary short 0.002231/0.005557/99.17%, long 0.002764/0.008810/99.17% at 7.077 s. Testing BF16 prompt boundary on same schedule for comparison.

06:49 UTC. Probe each W2 lane (~0.05 h). On 1797576493 L5 T2048, W2 bank 0 lane 0 finishes 6290 µs in, yet the weighted output is ready at 7044 µs. 8 tilers must each read, multiply and sum 16 rows × 10 contributions × 1024 BF16 values per panel. At ~140 µs between adjacent completions a 600 µs gap may be sender imbalance. Measure the other 23 lanes to separate arrival skew and summation cost. The weight floor is 2781 µs for 852 groups.

06:52 UTC. Sustained adapter 3f87d27be9 1797576597 T32768 6.48085 s, down 1.666 s from 8.147 s vs predicted 1.22 + 0.40 + 0.25 = 1.87 s. KL mean/p95/top1 short 0.002231/0.005557/99.17%, short with 128 prefilled 0.001031/0.004402/99.15%, long 0.001832/0.004915/98.55%, agent 0.001967/0.007638/99.22%. Lower divergence than the prompt FP32 trial in 1797576411. Keep the BF16 prompt boundary. Causal ordering retained.

Estimate 0.35 h. Instead of 3 lanes each spanning 8 W1 and 8 W2 cores, run 24 independent producer and consumer pairs. Each pair processes ~36 groups with 96 tiles per bank, 8 banks per projection, staggered starting banks. Weights still 2.781 ms, plus 31.46 MB latent read and 31.46 MB scatter (0.123 ms). Each W1 does 36 × 768 × 64 cycles at 1.35 GHz = 1.31 ms before activation. One local exchange per full 65536-byte activation vs eight repeated reads. Target 3.65 ms at 78–80% DRAM vs 4.808 ms, potential ~0.52 s at 32K. Require bitwise equality to packed M32 and checks against fp32.

1797576725 paired tail passed all equivalence tests, 8171→8292 µs T2048, 3575→3605 T513. Arrival skew stalls the earlier window. Decline this option (0.10 h). 1797576520 and 1797576745 direct short DSA exact through 32768, T128 13.972 µs/token at 30720 vs 24.856 control, T256 9.551. 1797576551 exact burst Q4 scan unchanged. 1797576707 paired GDP publication 2803/2974 µs T2048, vs 2833 on 2047995. Next probe adjacent activation fetch (0.12 h, 80–200 µs ceiling).

06:55 UTC. Current live 22288b161d TTFT 4K 0.75352 s and 32K 6.46819 s, respectively ~0.154 s and 1.868 s above target. Estimate ~0.25 h for 384-row DSA trial, target 0.2–0.3 s T32768 by distributing 384 rows to 96 score workers instead of 512 rows to 64, then a 512 tail. Preserve the T128 control and compare every residual and cache entry. 16-user T4096 gives 13.44 tokens/s/user across whole interleaved interval, TTFT 6.53 s.

## Standard HTTP sweep, 1797576757 on 22288b161d

One warmed pinned vLLM server, 16 lanes, 526336 pool tokens BF16, 32896 max length, 2048 chunk, cold requests, 128 new tokens each. Elapsed device job 243.06 s incl. launch. No preemptions or recomputed prompt tokens. 63 CPU regression tests passed. Per-user rates include every interval from first to last token, including scheduling delays while other requests are in prefill. Aggregate decode spans the first through last response token across users. Wall rate includes all prompt work.

| Users | Input | Repeats | Mean TTFT s | Decode tok/s/user | Decode tok/s total | Wall tok/s total | Host steps |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 3 | 0.09225 | 119.84 | 119.84 | 111.10 | 0/381 |
| 1 | 2048 | 3 | 0.36615 | 116.89 | 116.89 | 88.11 | 0/381 |
| 1 | 4096 | 3 | 0.75352 | 116.59 | 116.59 | 69.45 | 0/381 |
| 1 | 8192 | 3 | 1.52123 | 116.15 | 116.15 | 48.95 | 0/381 |
| 1 | 32768 | 1 | 6.46819 | 111.90 | 111.90 | 16.83 | 0/127 |
| 16 | 128 | 3 | 1.14486 | 32.05 | 412.56 | 400.85 | 0/381 |
| 16 | 4096 | 1 | 6.52722 | 13.44 | 132.21 | 126.94 | 0/142 |
| 16 | 32768 | 1 | 56.53195 | 2.42 | 19.61 | 18.59 | 0/247 |

At full concurrency the scheduler dispatched B16 steps at 29.94, 30.11 and 26.94 ms mean intervals for T128, T4096 and T32768. Only 6 full-concurrency intervals at T32768. Later requests are still being admitted while earlier users decode. At 1×128 the step fell 9.248→8.344 ms with TTFT 103.36→92.25 ms. Exact expert union and tier checks queued.

06:57 UTC. Additional 0.13 h estimate. Paired W1 presently issues 48 short reads per latent row, ~983040 NoC packets at T2048. Issue just one 1536-byte read per row and tilize locally, reusing the second half of CB0. At 20 cycles per request on each of 24 W1 workers, potential saving up to 594 µs, less ~100 µs for tilizing 36 groups per core.

06:58 UTC. 1797577047 ecc1925d15 T2048, last W2 panels finish on the three pipelines at 6315/6866/7017 µs L5, 6437/7000/7116 µs L14, 6008/6634/6738 µs L27. Last L5 sum follows at 7087, only 70 µs after actual slowest. Distribute one extra group to the first lane every 6, 7 or 8 rounds, aiming for a 0.22 ms gain per E from 5.31 ms to 5.09 with inverse-latency assignment. Estimate 0.10 h. 1797577066 packed standalone 4793 µs, omitting weight reads 4790, gather 4437, math except first k 4503, reorder 4802, scatter 4793, W1 activation 4534, all 1340. 1797577000 all dense layers exact at all sizes, dual-NoC slower at T2048. Keep pipeline 1.

1797577110 16663fdf7a pair prototype fails T513 fp32 projected error 0.950 vs 0.00204 control. Add a diagnostic copy of 32 pre-W1 and 32 post-W1 elements into unused standalone-check output padding, localize first mismatch. Budget 0.10 h. No paired path active in the server.

07:00 UTC. 1797577158 16663fdf7a six-shard canonical long-table schedule with split merge, L1 norm and split direct KV exact through synthetic 131072 prefix, T2048 elapsed 2.438/8.818/13.745 µs/token at prefixes 0/31744/131072 vs 2.905/9.567/15.405 without L1 norm and split KV/direct. Use throughout long tables from 262144. Verify all traces, 128 through 32768 with million capacity, estimate 0.09 h incl. queue. 1797577133 normal table 384-row attention passed exact output and cache, 2.338/4.267/5.715/7.084/9.745 µs/token at 0/2048/16384/30720/31744. Investigate further before enabling as scheduling overhead may offset ~0.07 s gain.

07:03 UTC. 1797577311 reproduced pair error. CPU diff of 5130 expert inputs showed 82050/164160 BF16 elements wrong at W1 entry. Even rows repeated the first 16-element half over the second and odd rows selected the other half. Two 32-byte reads from a DRAM line had differing 64-byte source/destination offsets. Read 1536 bytes per routed token with matching offsets. Permute using local SRAM (trial 1) or the unpacker (trial 2). Diagnostic padding writes omitted from timing. Keep both original comparisons untouched.

1797577250 at 35c6ffc750 recorded exact traced vs layer-by-layer logits on the six 128/2048 prompts, geometry and KV match 1797576757. Single-user TTFT floors 31.702/47.865/84.694/164.436/647.631 ms (34.37/13.07/11.24/10.81/10.01%) at 128/2048/4096/8192/32768. Decode floors 5.625/5.664/5.672/5.688/5.787 ms (67.41/66.21/66.13/66.06/64.76%). 128/128 COMPLETE, 63.71% of parameter-based decode ceiling and 1.0854× the tier's TTFT reference.

07:04 UTC. 1797577323 2eb7f7dc11 million-context compact KV T128 0.08744 s, T4096 0.77183 s, T32768 7.28567 s (8.81% FPU), top tokens identical across repeated and synchronized passes. Free 202401792 B per chip after trace capture. T32K synchronized M 1.55248 s vs 0.21251 floor, DSA 2.26218 vs 0.05515, dense 0.14866 vs 0.03254, E 3.61555 vs 0.34165. Budget 0.09 h for compact-KV adapter KL on the same short and 32K corpora, before CPU 1M reference completion.

1797577408 weighted lane assignment K=0/6/7/8 exact, 7608/7603/7604/7598 µs L5, 7584/7598/7624/7592 L27. Latest W2 arrival improved by 110 µs but end-to-end was flat. Keep equal assignment. Effort ~0.10 h. The next attention trial uses two outstanding reads in index scoring during concurrent logits production. Expect at most 0.12 s at T32768 and ~40 s at T1048576 from halving key stalls (0.20 h).

07:05 UTC. 1797577446 78a7ef7c41 original, paired SRAM copies, paired unpacker. T513 2499/3893/3698 µs, T2048 4811/7423/6969 µs. The two corrected modes are exact (0.00204528 relative to fp32 at T2048) and both slower than the three-lane schedule. Activation tilization saved 454 µs versus 494 expected. ~0.21 h elapsed including queue and correction. Test Blackhole row MOP on W1/W2. 1797577066 puts upper bound for dot overhead at ~290 µs in isolation. Expect 100–150 µs, estimate 0.07 h. Preserve K order and exact outputs.

07:06 UTC. 1797577472 78a7ef7c41 B1 cache 1048576 seeded from real 512-token data with noisy extensions, compressed, 5×8 steps. 6.6889 ms DRAM floor. Forward 12.1201 ms 55.188%. Feedback 12.1852 vs 13.587 ms, 54.893%. Offline-only guard extends 40 steps past the full context. Live HTTP is capped at prompt plus output of 1048576. Sampled M 3.049 ms, DSA 4.221 ms (3.657 in attention after QKV), dense 0.372 ms, experts 3.583 ms. The full cache holds one user.

SWE build support, 0.15 h budget plus unattended local builds. 41/100 instances qualified so far. Add a separate local image tag to isolate task-specific dependency solver fixes. Require pinned dataset revision, base commit, exact scripts, image ancestry, build and import evidence. Preserve stock runs and grading. Qualified image details in [eval notes](eval/notes.md).

07:08 UTC. Estimate 0.07 h to bound the paired kernel's 6969 µs problem. With 288 bursts per core, 24.2 µs/burst vs 9.8 µs ideal. Isolate weight reads, activations, transfers and individual matrix chains by job-specific timing variants without changing the complete program.

07:08 UTC. **Open accuracy defect.** Compact KV with the million-context page table on 60c32a41f3 1797577595 gives short 0.002787/0.004817/98.76%, after 128 prefilled 0.001188/0.003410/98.87%, long 0.003207/0.008323/99.17% and agent 0.002284/0.009916/99.02%. The mean exceeds 0.003 at 32K. The first 128 long positions reach 0.007429/0.03936. 32K normal configuration still at 0.001832. Separate cache and merge-order effects. Test rounding QK and affine coefficients before FPU (~0.20 h, .001813→.000793 predicted relative gated error), and probe bitset ordering for long contexts. Keep original bounds.

07:11 UTC. 1797577747 paired T2048 6975 µs. Timing probes removing both weights 4345, W1 alone 4353, W2 alone 4467, dots 6342, activation and dots 5952, all 1242. Bank migration and traffic cost 2.63 ms vs the 2.78 ms DRAM floor that should overlap compute. Estimate 0.18 h for moving worker pairs to groups of 8/4/2/1 per expert, streaming adjacent banks and using ring credits instead of waiting at each handoff. Target <=4.55 ms. 1797577722 T2048 row MOP W1/W2/both 4753/4812/4791 vs 4808 baseline, exact, W1 saving 55 µs. 1797577698 DSA key lookahead with 384 pieces 4.200/5.540/6.808/9.572 µs per row at 2048/16384/30720/31744. 1797577772 14.074/41.100 at 131072/1048064.

07:11 UTC. Estimate 0.18 h. On short layer goldens CPU attention output error from compact KV vs BF16 ~0.00965. Hardware packs ties away from zero, amplifying the largest quantized channels. Correct ties to even at insertion (~0.00870 projected error), unchanged bytes. Require exact encoder comparison on board plus end-to-end fp32. Also probe neighboring GDP workers sharing alternating K blocks to save 0.15–0.35 ms per T2048 (~0.2 h).

07:12 UTC. 1797577807 4f6c44fa78 B1 BF16 cache with 262144 context and six-way canonical scheduling at 32K KL 0.002873/0.006391 and top1 98.96%. Only 0.000334 below compressed million capacity, 0.001041 above BF16 normal scheduling. First 128 mean 0.00778. Test native radix ordering in the million table with compressed KV on its own and test GDP rounding independently. Estimate 0.11 h. 1797577891 ordered mode 69156859 passed layer-equivalence at T2048 in 2849 µs, within 0.6% of 2047995.

07:14 UTC. 1797577912 normal scheduling at 34816 context with 600000 compressed slots, KL 0.002784/0.006634 and 98.96% at 32K. 1797577983 bitwise compact row check passed. 1797577990 rounded mode 69156859 input normalization, projection and history exact at layers 0/32/70. 1797578005 T2048 4812/5059/6267/6728/7007 µs for control then 8/4/2/1 W1 workers per group, no gain, exact.

Next estimate 0.18 h. 1797577250 at T128 averages 234 distinct experts per layer, 303.5/254.4/238.9 groups for M8/16/32. Weight floors per chip for these schedules 991/830/780 µs. T512 L5 took 4092 µs while T513 reached 3575 µs. Probe M16 and M32 with three pipelines in the T128/T512 buckets. Target 100–250 µs per layer at T128 (2.8–7 ms cold TTFT) and 0.5 ms at T512. Require identical final tensors.

07:16 UTC. 1797578037 million cache, native order exactly reproduces T32768 aggregate metrics of the 600K-slot native compact trial and takes 6.739 s vs 7.286 s in six-way mode. For expert profiling, 1797577408 L5 W2 finished ~5.45 ms after the planner. Of the 2.67 ms distance to the weight floor, the standalone probes identify ~355 µs gather, ~290 µs dots and ~260 µs activation in isolation. Add optional per-lane cycle counters to measure exposed waits, including frequency of NoC handoffs, relative to existing timestamps. Estimate 0.09 h.

07:19 UTC. 1797578108 on 910af7c796 compact tie-even gives short 0.002758/0.004846/98.34%, 32K 0.003925/0.009162/98.76%, agent 0.002241/0.010670/98.83%. Reject. 1797578269 rounded QK and affine (69156859, unchanged compressed KV with million table) gives 32K 0.002201/0.005828/99.17% and 7.265 s, within bounds here. 1797578235 neighboring GDP worker split 2392.3 µs in ordered mode 287260667 vs 2832.7. Alternative long prefill bitsets at 31744/131072 measured 8.237/13.354 µs per token, 1797578208, exact. Estimate 0.2 h for combining faster neighbors with GDP rounding and compact decode rounding, ~1.8 µs estimated per head for compact rounding. Test per-layer before adoption. Estimate 0.14 h to recover native accuracy and save up to 0.55 s at 32K on million tables by switching native subgroups at runtime. 1797578258 M16 trial hit invalid forced packed mode before execution. Restore automatic packing selection and test all controls unchanged.

07:20 UTC. 1797578332 standalone M32 W2 packed baseline at L5 4816 µs. Overlap W1 handoff with gathering the next group 4565 µs, W2 alone 4806, both 4566, block W1 alone 4756. 1797578363 measured 7606/7588 µs fused for L5/L27 T2048 with extra profiling. L5 slow lane 2 (W2 finishes at 6957 µs vs lane 0 at 6248) W1 reserve, issue incl peer waits, read, reorder, compute incl weights, release per group in µs = 0.03/4.35/1.22/0.01/12.06/1.30. W2 0.04/6.70/1.46/6.29/0.77/3.42. T2048 852×2×8×96×1088 bytes read by 48 expert workers on one network, 2.78 ms floor. Splitting W1/W2 over two networks could reach ~3.7 ms at 75% vs 4.56 ms standalone and 5.44 ms in fused. Test four assignments, estimate 0.13 h.

07:22 UTC. 1797578402 exact per-layer M8/16/32 times in µs, L5. T128 2417/2197/2360, T256 3817/2836/2782, T512 4093/3936/3555. M8 only in T128/256, T512 control uses legacy M16. 1797578382 adjacent GDP mode 354369531 exact, 2493.4 µs. 1797578438 1M early-direct recovers native 32K KL 0.002784/0.006634, top1 98.96% in 6.762 s. Time saved 0.524 s.

1797578363 T2048 at L5 first routed panel available ~3.4 ms, first receive after shared projection ~4.96 ms. The shared pass starts at ~1.87 ms after waiting for every row. First 128-row panel should arrive by 1.04 ms. Overlap on the same 32 workers, up to ~0.83 ms latency gain if routing keeps up. Also stage the next 18 KB input in parallel with normalization. Two passes of ~0.90 ms each currently block behind transfers of 100.7 MB total across 16 workers, transfer floor 197 µs, expected savings ~200 µs. Estimate 0.16 h, test all combinations with bitwise controls.

07:24 UTC. 1797578438 short 0.002787/0.004817/98.76%, after 128 0.001188/0.003410/98.87%, agent 0.002050/0.008139/98.83% on the same 1M table as 32K above. 1797578565 all five prefixes from 0 through 131072 including 31744 exact updates, residuals and caches vs sixteen 128-row controls. Enable native early attention at all capacities. This clears the 32K mean defect. 1797578602 measured 39.05 µs per token at a synthetic 1048064 prefix with 25.54 score, 6.18 ID and refinement, 5.06 attention. Probe score prefetch tags and fast refinement, aiming for 2–4 µs savings (0.25 h).

B16 T128 adapter admission serialized 1.188 seconds with the full cold launch in 5.11 s. Estimate 0.7–1.2 agent h for [four-slot packing](tt/packed.md) to save 0.27–0.47 s while preserving caches, recurrence and logits. Add strict dependency checks to local verifier image preparation, no change to grading.

07:26 UTC. Correction to 07:22, 3.32 ms for the first routed sum panel was L27. At L5 it was 4.35 ms with first receive at 4.96 ms. 1797578363 L5 combine finishes 68–79 µs after expansion for each 128-row window. 24 KiB read plus 24 KiB write per helper row, 6.29 MB / 512 GB/s per panel = 12.3 µs transfer minimum. Overlap both with computation using two slots. Target 12–18 µs × 16 ~200–290 µs per layer when the shared branch dominates. Estimate 0.10 h. Per-layer controls include final and intermediate outputs. Compact nearest source rounding 1797578644 passed state checks L0/32/70, state relative error 0.001137/0.001086/0.001453 → 0.000921/0.000956/0.001312.

07:27 UTC. 1797578671 mode 354369531, unrounded decode B16 standard. KL mean / p95 and top1. Short 0.002231/0.005557/99.17%, after 128 0.001094/0.003468/99.15%. Long 0.002520/0.007459/98.34%, agent 0.002071/0.008142/99.41%. Pass. At 32K 6.291 s vs 6.48 s and KL 0.001832 on the unrounded control. Keep comparing with rounded decode. Estimate 0.14 h to avoid work on 75% of tiles' inactive rows, up to 1.5–3 µs per GDP decoder layer. 32 GDP layers simulated, relative state RMS in prefill from 0.002502 to 0.002135, compact 0.002264 to 0.002069. See [reference notes](reference/notes.md).

07:28 UTC. 1797578791 T32768 rounded recurrence drift, L0/2/70 state relative 0.003049/0.007546/0.003655, update relative 0.003420/0.004308/0.003553, all lower than before at those layers. 1797578830 NoC 0/1/2/3 4587/4741/4760/5835 µs vs 3.7 ms estimate, exact, keep network defaults. 1797578847 fused T2048 stage 1 control 7632, earlier shared 7712, residual pipeline 7625, both 7750, all exact. Residual reads overlapped reduced time to shared entry 1894→1354 µs. However, under concurrent traffic the first expert sum now lands at 4673 µs and the combine steps lengthen. No benefit to latency on their own.

Estimate 0.12 h to combine W1 scaling, tanh, clamp, square and final scale in the same SFPU register pass, retaining FP32 and operation order on grouped and shared experts. 1797573532 and related standalone probes bound the W1 activation contribution around 260 µs. Target half or ~130 µs, 58 ms across 448 routed sublayers. Require exact tensor checks.

07:29 UTC. Estimate 0.22 h for index page sharing. Pair adjacent 8-query groups on each shard and pull alternating 8 KiB index pages over NoC. At a million tokens the measured 25.54 µs score phase has a 16.384 µs DRAM read minimum. Sharing would halve that to 8.192 µs if local traffic is hidden. Compare to ordered index reconstruction.

07:30 UTC. 1797578885, four prompts packed, [128,128,128,128] median adapter latency 299.88→188.09 ms, [127,5,33,83] 282.37→174.35 ms. Exact after reverse-prompt poisoning, including logits, all cache values and sampled first/last expert activations. Requires 61.04 MB trace with B4 and no room for B8 or B16 in the 64 MB arena. Validate through HTTP with a larger trace.

Estimate 0.06 h to rotate GDP W1 release duties, reducing panel barrier stalls worth 45–120 µs per T2048. Per-pair acknowledgements guard source reuse.

07:32 UTC. 1797578970 stage 1 with control, front pipelining, combine pipelining, both. L5 T2048 7643/7750/7479/7619 µs. Combine alone saved 165 µs of 200–290 predicted, exact at T513 and T2048. 1797579057 one SFPU pass exact. L5 T128 M16 2199→2166, M32 2326→2175, T512 M16 3919→3866, M32 3546→3428. T2048 7604→7611. 1797579013 GDP alternative layouts 2698/2623/2775 vs 2392, decline all three. 1797578868 and 1797579001 B1 shortened rounding reduced L0/70 95.903→93.089 and 96.085→92.954 µs, exact, only ~0.36 µs overhead vs original.

Estimate 0.13 h for paired comparison of expert bucket schedules on all layers. T128 try M16/M32 single pass, T512 M32 single pass, T2048 baseline plus residual transfer overlap. Check intermediates and output bitwise, routing against biased top-k, replay and layer reference. Expected ~5–8 ms saving at T128, ~70 ms at 32K from T2048. HTTP at 128 expected ~0.4 s reduction in B16 admission wall time. Estimate 0.14 h for serial/parallel seeded and greedy comparison and paired timing.

07:34 UTC. 1797579101 short table lookahead with compressed data at prefixes 0, 2027, 30720, 31744, 126976 exactly matches T128. 1797579138 synthetic 1048064 37.660 µs/token vs 39.046 using peer index exchange. 1797579191 rotating panel release 2383 µs vs 2392, exact. Estimate 0.15 h for two-slot GDP residual pipeline, ~83 µs maximum at measured MoE savings per panel adjusted to actual payload. 1797579178 compact B16 L0/70 160.618/161.378 µs with short rounding, exact vs 168.090/167.386.

W1 workers now wait 11–12 µs for results while W2 workers assemble the next latent group in ~6 µs. Transfer assembly into that W1 wait. The W1 source ring needs twice the lead to protect from different worker speeds. W2 returns credit on gathering W1. Estimate 0.23 h. Target a 2–3 µs reduction across 284 groups per lane or 0.57–0.85 ms before interference with shared work. Compare against standalone and fused controls at identical weights, activations and routes.

07:36 UTC. 1797579206, compact nearest throughout decode and 354369531 in prefill. Short 0.002523/0.004276/97.93%, after 128 0.001380/0.003215/99.44%. Long 0.003210/0.005955/98.96%, agent 0.001985/0.009295/99.61%. Long mean fails. Reject rounded decode, keep original. Paired per-position KL via reference.outliers on 1797576597/1797578671/1797579206 gives 0.010934/0.174071/0.541646 at 32799 and 0.004420/0.003303/0.122189 at 32797. The single 32799 contributes 0.001124 of total 0.003210 on its own. All positions retained in metrics. Similar near-tie sensitivity to expert routing on previous long traces. Compare using the neighbor projection alone and unchanged ordered rounding.

1797579323 fast refinement at synthetic 32768/131072/1048064 measured 7.394/12.089/38.637 µs per token. Agent h estimate 0.08 to profile recurrent waits per 128 rows and compare residual transfer overlap before redesign. Last W1 at 2.02 ms of 2.39, limiting unoverlapped tail improvement to 0.37 ms.

07:39 UTC. 1797579366 tagged index 7.488/13.000/40.959 µs per token at 32768/131072/1048064, slower. 1797579410 peer exchange exact at four BF16 prefixes but also slower than lookahead (7.018 vs 6.808 at 30720).

1797578363 T2048 shared activation movement finishes at 1258–1320 µs, planner finishes 1488. Tilers broadcast the equivalent of 40×2048×6144 bytes off 16 L1 endpoints, 728 µs minimum. Dot products for each output column cost 64 row blocks × 96 K tiles × 64 cycles / 1350 = 291 µs. Overlap the 96-tile fetch for the next 32 rows with the current dot product and pack. Target 130–240 µs earlier route plan. Estimate 0.12 h, include partial-panel and CB placement checks. Keep the first 96 tiles at the same physical address and adjust the W1 output ring for the enlarged buffer.

07:39 UTC. Also try fetching the initial 96 KiB W1 block directly on odd stripes before they cache the next block. Upper bound 3–6 µs × 16 panels ~48–96 µs. Estimate 0.09 h.

07:40 UTC. Estimate 0.4 h for tiled index pages. 1797579138 halved index DRAM reads yet score time only reduced by 0.45 µs per token. A pre-tiled index using the same 256 BF16 bytes per token could avoid ~400 cycles per page (3.16 µs/token at 1M). Require logical page parity, scattered appends, causal masking and trace replays across noncontiguous tables. [DSA notes](tt/dsa/README.md).

Estimate 0.12 h for padding a three-user cold group to four, predicted 34–48 ms savings versus ~222 ms sequential, inactive state and pages must remain untouched. Two requests stay sequential as ~148 ms is faster than the 174–188 ms measured for four rows.

07:42 UTC. Open defect. 1797579437 a8cd5dd7b4 passed through layer 59 including 25 paired T128/T512/T2048 tests and full replay with exact intermediate checks. Layer 61 control T128 failed routed output relative 0.048996, PCC 0.998798 vs <0.04 and >0.999 required, final relative 0.01114. Four rows selected a different set of experts vs fp32. This control precedes the faster candidate in the same process. Estimate 0.26 h for isolating the contribution of rounding BF16 residuals, normalized vector, scores and mix. Test FP32 mix and variance first. Keep the existing check and all rows.

07:43 UTC. L61/T128 CPU ablation. Rounding only the residual input to BF16 changed one expert set, row 106. Rounding the mixed vector and shortcut as well changed rows 82, 84, 87 and 106. At those rows the simulated contribution to relative routed error is 0.021315, below the measured 0.048996. Add diagnostics for the actual tenth and eleventh scores and per-row residual contributions without changing the gate. A qualified replacement image for a stock SWE build now also requires a digest-bound failure log.

07:43 UTC. GDP helper read/write overlap 1797579688 ~2446 µs and 2714 µs for 32 and 40 stripes, behind 2392 control. Probe caching three W1 slices per prep worker. Estimate 0.2 h, 141.6 MB fewer DRAM bytes giving 276 µs ideal saving, target 80–200 µs. Check L1 assignment, trace and exact state.

07:44 UTC. 1797579719 1M table with 354369531 and compact nearest, short 0.002123/0.006071/98.55%, after 128 0.000922/0.003779/98.59%, long 0.002820/0.006588/98.96%, agent 0.001952/0.009360/98.63%. Pass here but reject change because of standard configuration. 1797579823 moving reorder onto W1 increased standalone time from 4814 to 5186 µs or 4568 to 4614 µs with W1 overlap. Inspect remaining staged variants. For index selection estimate 0.14 h for FP32 face maxima. Only 0.2–1.2% of scores survive cutoff at 1M. Skip comparisons below the cutoff, with a raw maxima dump for validation, estimated 3–6 µs savings.

07:45 UTC. Totals on the 25 layers completed before the control failure. At T128, M16 and M32 with fused activation and two-slot readout beat legacy in 25/25 cases, summed 44.646 and 43.006 ms vs 52.959 ms. At T512 M32 won 25/25, 77.756 vs 96.512 ms. T2048 combine pipeline won 24/25, 186.105 vs 190.436 ms. None changed the control's IDs, scores, latent, normalized inputs, shared+routed projection result or final residual. For L61, add independent precise expert input control using unpack-to-destination on the statistic in CB8, the mixed vector and pre-scaled vector, preserving TP update policy. Estimate 0.12 h.

07:46 UTC. Test overlapping the rearrangement of 384 local GDP segments with convolution within each group of eight rows. Estimate 0.08 h, up to ~7 µs ×16 exposed initial stalls per T2048. 1797579688 rotating release 2393 µs with double buffers, no gain vs 2392.

07:47 UTC. Adopt T128/512 M32, single-pass activation, overlapped final transfers, ordered paired-neighbor GDP 287260667 and standard-table DSA 384-row windows with lookahead. 1797579854 on 03cc61be0b, four complete logits tensors bitwise identical by CPU torch comparison to 1797576597. T128 65.42 ms and 32K 6.1639 s (318 ms saved vs 6481). Short 0.002231/0.005557/99.17%, resumed 0.001031/0.004402/99.15%, 32K 0.001832/0.004915/98.55%, agent 0.001967/0.007638/99.22%. The expert precision defect at L61/T128 remains independently open. 1797579823 reordering in W1 with both lags is also flat, 4579 vs 4572 µs, leave off.

07:51 UTC. Job 1797580282 on 530e649f85 reproduced L61 T128 with the current M32 schedule. The fp32 margin between routes 344 and 438 at row 48 was 0.000702. Swapping that expert alone explains 0.04374 of the 0.0490 relative error by vector norm, with 0.00746 from all rows selecting the same set. Job 1797580234 held the three-stream sum, its squares, gamma-scaled sum and inverse RMS through normalization in fp32. The changed expert rows at 61 are precisely those of the CPU BF16 input plus BF16 shortcut experiment, 87/106/120. Routed output relative error 0.01730. All L61/64/66 paired checks passed, worst routed 0.03143. Diagnosis and first control ~0.16 h elapsed. Prefer a scoped expert read change if the full model passes. Estimate 0.15 h focused work on paired validation plus ~0.2 h board occupancy.

Packed HTTP job 1797580039 on b0e1f845ce failed before sampling. The original T128 M8 projection and latent storage took 788160 static bytes plus worker base 178112, ending 1856 bytes above the lowest live allocation at 964416. Recovered by job.py. T128 M32 selected at 07:47 uses 663552 static bytes, max 704512 for T2048, so test the already selected geometry. Investigation ~0.04 h.

1797580289 on 530e649f85 with W1 assembly, stages 3 took 7511 and 7311 µs L5 and L27 T2048, within reach of the existing partition without a repeatable gain. Retain assembly on W2. Estimate 0.06 h for a DRAM packet length trial on both matrices. A 104448-byte stripe per matrix per bank costs 1.632 µs of DRAM on the 64 GB/s bank, or 9.792 µs for all 6 workers on the bank. Each issues 24 reads. Using 8 requests removes 16 command writes per worker, ~0.24 µs at 20 cycles each, up to 67 µs for 284 groups on an unhidden path. Larger bursts may also influence bank utilization. Compare equal outputs, active lanes and fused latency.

07:52 UTC. 1797580322 narrowed readout with direct unpack on CB8 changed 126/128 to the correct sets but failed routed error 0.1383, including 0.13655 from rows with correct IDs. CB8 is shared with the latent sum of squares and goes through a scalar reduction via SrcA. Use the proven direct unpack list [7, 11] for the scoped readout too. Estimate 0.04 h. GDP cached W1 exact at 2419 µs in 1797580302 vs 2392, no win.

07:54 UTC. 1797580006 double-buffered expert projection input at T2048 took 7451 vs 7487 µs, T513 3451 vs 3434. The extra 192 KiB cannot fit served L1. Do not enable. 1797580335 GDP prep overlap 2371.5 µs, simultaneous batched gate 2484.8, first-block bypass 1797580361 2437.8. Keep the first for retest. 1797580375 full B1 selector with tiled index against natural layout, 0.7 µs faster at 32K but 3.3 and 1.3 µs slower at 131K and 1M. Check prefill before deciding.

Estimate 0.12 h for column-wise gather. At 1797578363 W2 takes 6.29 µs/group for three-column reorder. Each valid row issues six reads. Set the source XY and length once per column, keeping 32-byte face transactions. At 24 rows/group and 12 cycles less per read the ceiling is ~1.28 µs/group, 364 µs per T2048. Sweep independent weight VC assignment too. The same bank is shared between 3 workers per projection. Bounding removal of both weights at ~507 µs in standalone 1797573532, target 50–150 µs from reducing contention. Require identical IDs, scores and output tensors and then check in the complete layer.

07:57 UTC. The smaller M32 layout resolved the packed HTTP startup failure. 1797580439 ea7ea5703b, 128 MB trace allocation (68,853,760 bytes used), same 16-user capacity and 526336 KV tokens. At 128 in/out × 3, B1 TTFT 78.70 ms and 119.56 tok/s. B16 TTFT 752.33 ms and 32.76 tok/s/user, 447.84 aggregate decode, 442.25 including prefill at 4.631 s per run. 0/381 steps host-sampled in each, 0 recomputation and preemption. Each B16 wave split 1+15, using four batches with the last only 3/4 full. Concurrent IDs all match serial for 16 independent users × 128 tokens × greedy and seeded (4096 total). Same-build serial performance control pending. Tracing issue to HTTP confirmation took 0.13 h elapsed after first failure.

Estimate 0.22 h for parallel expert inputs at T2048. On 1797580289 shared workers wait ~1.83 ms for the second readout pass while the 16 row helpers first compute the shortcut and then shared input. Start the shortcut on the 32 idle shared workers and compute the shared input on the existing 16 helpers. Both readouts together require 100.66 MB including writes (197 µs DRAM floor). With no contention that could save 0.97 ms through shared readiness, and ~0.5 ms through the last shortcut. The 16 tilers still have a 728 µs output traffic floor. If only 0.2 ms pays through the critical path, expect ~90 ms improvement at 32768. Require exact tensor agreement and recheck capped live L1.

07:59 UTC. 1797580600 b86eeaae82 direct unpack on [7,11] only, precise MoE readout. Adapter B16 mean KL / p95 / agreement on short 0.002231 / 0.005557 / 99.17%, after 128 tokens 0.002231 / 0.004163 / 98.59%, after 32768 0.001982 / 0.006313 / 98.76%, after 33811 agent 0.002182 / 0.009836 / 98.63%. Cold 32K prefill 6.157 s. All four pass, agent close to p95 limit. Repeat with the 1M arena.

08:01 UTC. 1797580732 on b86eeaae82 verified the scoped expert precision change at L61/64/66/5/27, every paired T128, T512 and T2048 activation identical, worst routed relative error 0.03143 (L64 T128), end residual 0.00898. L61 T128 0.01730 in both old and new schedules. 1797580795 full compressed attention with tiled index matched T128 update, residual and logical caches at four prefixes including 262144.

New accuracy attempt, estimate 0.4 h. The checkpoint stores MXFP4 groups across 32 inputs. BFP8_B weights currently share exponents across 16 output channels after transposition. A CPU quantization simulation on expert zero W1/W2 at layers 5/27/61/66 found relative error up to 0.001102 (403173 changed entries in W1 at L5), zero error grouping 16 input channels instead. BFP4_B would cut weight traffic by 47% but produced 11–14% relative weight error even across inputs. The pinned LLK supports MXFP4 matmul only on Quasar. Preserve the original input grouping within each 32² BFP8_B tile and transpose during FPU unpack. No byte change, nominally no change in cycles. Goal is more accuracy margin without moving served speed. Validate actual restored weights, fused outputs and timings before changing the default. Isolate the disk cache by layout.

08:02 UTC. 1797580830 tiled B3/B4 packed groups exact 12/12, B3 202→165 ms, B4 277→159 ms. 1797580899 paired GDP controls at eb1be73f6c, prep overlap 2388.8 vs 2421.9 µs, first prep 35.4 vs 39.5. Estimate 0.18 h for 40 workers with 24 caching weight tiles, targeting panel 110 vs 123 µs. 1797580926 Q8/S6 paired unpack failed TT_FATAL, standalone config ring 70688 B vs 72720 B needed. Use production 133 KiB ring in the standalone check, as in check_windows, with correspondingly less free L1, then validate every prefix. Estimate 0.06 h.

08:05 UTC. Estimate 0.12 h for replicating the last two GDP decay rows on the prep writer during solve. The agent's CPU check matched all 1728 tiles. This avoids one softplus, two exponentials and two matrix products per prep block. At 2–4 µs per block across five groups and 16 panels, up to 160–320 µs per 2048 tokens if the extra workers avoid W1 stalls.

08:07 UTC. 1797581041 on 9050beef72 with packing disabled and the same M32 arithmetic, 128 in/out × 3. B1 84.88 ms TTFT and 118.38 tok/s, B16 1078.40 ms, 32.63 tok/s/user, 416.52 aggregate decode, 411.94 including prompt, wall 4.972 s, 0/381 host steps in both. Cross-checked the two cold JSON files against 1797580439, same 16 inputs and all serial and concurrent IDs for both policies. B16 TTFT improvement 326 ms (30.2%), throughput including prefill +7.36%. Full-occupancy decode step remained 29.916 ms. Packing does not apply to B1. Default to four lanes when the capacity is at least four, prefix snapshots and stand-in are off, and the trace reservation permits it. Use 96 MB on those launches and 64 MB otherwise. See [packed prompts](tt/packed.md) for resource overhead and effort. Recheck actual 96 MB launch with final expert precision.

Estimate 0.04 h for an isolated 384-row attention profile with standard four-way partition and live cache. Current estimate ~1.4 s of 6.16 s at T32768 is attention, leaving a further gap even at zero attention time.

08:08 UTC. 1797581201 T2048 L5 and L27. Column-wise gather with cached headers took 7493/7872 µs vs 7497/7899 µs, a small fraction of the 364 µs bound. Static weight VC pair shifts 0/1/2 produced L5 7506/7551/8188, L27 7399/7479/7903 µs with all inputs and outputs equal. Large swings on L27 merit a broader test across more banks and routes before adopting a change. Active effort 0.07 h, board duration in ledger.

Estimate 0.16 h to overlap shared FFN using a rectangular multicast. Previous all-to-all tiling 1797574006 was slower. A 64-row panel uses 192 tiles read 32 times in shared W1 and 64 tiles read 32 times in each of W2 and expansion. At T2048, 671 MB on DRAM shared with the experts falls to 21 MB with 32-way multicast, saving up to 1.27 ms per layer of serialized bandwidth. Tiled broadcast still requires 21 MB per worker at 43.2 GB/s (485 µs), with 96 all-worker handshakes for publication and retirement. Target a net gain of 150–400 µs in the full layer. Compare placement only, all-to-all and multicast with identical fp32 checks.

08:10 UTC. Estimate 0.11 h for an offline cross-check of useful bytes against actual device route files and per-stage accounting including the unassigned difference between stage and uninterrupted measurements. No timing claim from the report generator itself.

08:12 UTC. Select precise expert inputs. Job 1797581246 on 2ca9ec35bf passed all 196 checks including full tensor comparison against the scoped-read control and untimed replay. The worst relative errors were scores 0.000201 vs BF16 shortcut linear, latent 0.001689, shared 0.004102, shortcut 0.002428, FFN input 0.002395, routed 0.034024 (L57 at 128), FFN output 0.022108, residual 0.010355. T128 M32, T512 M32 and T2048 overlap won in all 28 layers each. Summed E time in ms 59.317→48.213, 108.725→87.733, 216.657→210.462 on the short teacher windows, respectively. Actual board time 0.0795 h. Use the scoped readout throughout. Also align the validation and eval wrappers with launcher KV and trace sizing defaults. Explicit KV budgets remain authoritative. 33 CPU checks passed. This avoids mistakenly allocating 1,179,648 tokens in the shared GPQA pool at B16.

08:13 UTC. CPU report_speed.py verifies saved per-layer expert unions and floor accounting for jobs 1797575885, 1797576068, 1797577323 and 1797577472. At 32K B16 sampled, 117.01 experts per layer, GDP 4.926 vs 2.151 ms floor, DSA 6.691 vs 1.356, MoE 17.379 vs 12.071. Isolated embedding and head plus those stages and dense leave 2.199 ms unattributed. Original profiles replay forward at the terminal row, with median times, whereas feedback unions use all 40 steps. Timings themselves use uninterrupted trajectories. Profile all 40 exact trajectory steps in a separate pass and quantify sampling separately to distinguish route skew from overhead. Check terminal token, position and all routes. Estimate 0.14 h, initial accounting 0.05 h. DSA profile redesign estimate 3.4 h, aiming at 2.7–3.65 ms saved per B16 step from the input/output projection paths and owner selection.

08:15 UTC. Open defect 1797581577 at 3734f961ba (opt-in precise read, 1M cache). Short 0.002787/0.004817/98.76%, after 128 tokens 0.001406/0.004443/99.15%, long at 32K 0.002245/0.007600/99.17% (6.458 s prefill), agent 0.002372/0.010199/99.02%. The p95 threshold is 0.010000. Fix before release. Estimate 0.12 h to separate the squared-input buffer used for DST reduction from that used for latent reduction via SrcA. The shortcut and shared RMS will no longer narrow the stored sum of squares before reduction. Cost is one additional FP32 tile per helper. Probe expert tests and the two adapter profiles.

1797581676 at 20968ea2e4 verified exact outputs with 32 shared workers doing the shortcut. T2048 L5 7509→7574 µs and L27 7488→7321. T513 3469→3410 and 3025→2967. The shared path started ~0.9 ms earlier, at the cost of ~0.2 ms on the planner from contention. Mixed T2048 results, leave off. Elapsed active work ~0.15 h. When pass 0 runs on the shared workers its wide timestamp slot has no producer. Exclude that slot.

08:19 UTC. Added [report_accuracy.py](report_accuracy.py) to independently recompute teacher and restored-session scores from saved logits, require a full window, compare printed values, enforce whole-window limits and tabulate 128-position subgroups. Estimate 0.04 h, actual 0.031 h. Reproduced all eight 1797580600/1577 results and specifically failed the agent cohort in 1577. Job 1797581757 was a partial 64-position prefix smoke test. It restored all 32768 positions and matched cold logits exactly, but the fp32 comparison on those first 64 tokens was 0.01115/0.04588/98.44%. Run full 512 on final profile.

1797581823, 0.0095 h device. Prompt expert packets of 4/2/6/8/12 tiles at L5 T2048 took 7498/7579/7503/7510/7548 µs and L27 took 7481/7436/7488/7513/7545 µs. Keep four. 1797581533 and 1797581717 DSA prefill T512 with 1M synthetic prefix and index readback, max-score and tiled index experiments 39.216/39.387 µs/token vs 38.637 baseline. 1797581857 tiled window test at 39.436. No benefit in this regime.

1797581899 e19b3d1c6f used the input-group layout on both expert projections at L5 and L61. Exact agreement after reading back 50,331,648 weights, experts 0, 63, 448 and 511, plus B1 golden checks. 0.0178 h board. Estimate 0.14 h board for remaining weights and 0.06 h to assess the effect on both serving profiles if the remaining layer checks pass. Flops and bytes unchanged, trial needed to check transpose overhead and accuracy.

08:20 UTC. 1797581963 GDP 2048 paired with decay removal, modes 13172162555/13174259707/13174276091 gave 2408/2681/2689 µs. All window splits exact. 1797581999 DSA T384 at position 32384 with synthetic prefix, 2315.7 µs with readback. Median scoring/ID movement/attention spans 618/595/647 µs. In parallel with the pending precision checks, probe B16 decode DSA where the mean was 836 µs. Peer reads at the input and output reuse the same hidden projection, so stripe the gathering to drop duplicate unicast traffic, and halve serial Q/K normalization with independent workers. Estimate 0.12 h, expect a combined 20–80 µs. Require exact control outputs. Also revisit batched expert timing limits with parallel read, row activation and tiled tail. Prior hot-cache bound ~59 µs on L27, current B16 5.3 ms expert gap across 28 layers. Estimate 0.05 h for the probes.

08:22 UTC. Experiment 1797582019 shared network alternatives 0/1/2/3 at L5 T2048 gave 7497/7856/8371/11595 µs. L27 took 7486/7810/8370/11583 µs. At T128 L5 best by 11 µs but L27 worse by 8, T513 slower in all cases. Retain 0. Device 0.0153 h. For B16 the exposed last row can cost 10 of 160 routes × ~490 µs = ~31 µs per E layer. Split activation release at five experts, expected ~10–16 µs per E (0.28–0.45 ms/step), unchanged FPU and DRAM floors. Estimate 0.11 h.

08:22 UTC. 41fbef7416 1797582074 surfaced a compile error in the uninstrumented batch DSA transport. The profile timestamp destination was constructed even with no buffer parameters. Guarded the accessor in b02558db09, reset and queued an identical full-trajectory timing job. The error occurred before trace capture, no usable sample.

08:24 UTC. Try nearest-bank 38-worker GDP. Current W1 ~123 µs per panel, scan with 40 workers ~101 µs per panel, leaving 22 µs/panel or at most 0.35 ms per 2048-token layer before exposing the scan. Compare adjacent BW allocation and partial weight caching. Estimate 0.15 h. Also pursuing TP4 ownership of all 16 attention heads for one quarter of a batch per chip. Estimated 1.1 h. With B16 C32768 this should lower KV per rank from 33.55 to 8.39 MB per layer, adding Q/Y exchange. Expect a 1.1–1.54 ms step improvement if attention reaches 155–210 µs per layer.

08:26 UTC. 1797582265 e3c9448a9f precise statistic passed 35 paired checks. L61 128 routed relative 0.009632 vs 0.01730. Worst routed relative 0.032380 (L57 T128), worst FFN 0.022033 and final residual 0.008955. Five E layers T2048 37.497 ms vs 38.664 without overlap. 0.0185 h board. 1797582331 host DSA checker rebound slot count to a slice while formatting a profile. Fix the variable name and require the same checks at every prefix.

08:27 UTC. 1797582389 launched on e3c9448a9f before the slot fix. L5 B16 C32768 measured 840.476 µs with the original schedule, 547.407 with striped gathers, 466.964 with concurrent normalization as well. Estimated saving was 20–80 µs. Run all positions with the checker fix, also check newly written and inactive rows and compare 16 heads on each owner to TP4. 1797582341 GDP 4584325115/6731808763/6731825147 exact at 2674.8/2536.3/2529.1 µs, slower than 32 workers. 1797582375 B4 and B16 alternative expert layouts passed. Timings B16 L5/L61 641/601 µs. Use production config ring for the B16 expert probes.

08:28 UTC. Estimate 0.14 h. Probe three-phase math for routed matmuls only, in the input-group layout where E2M1 values have no significant low mantissa bits. At T2048 L5 the W1/W2 critical math chain is 284 × 96 × 64 / 1350 = 1293 µs per stage, 969 µs for three phases. Timing probe 1797577066 removing all but one K reduced time only 290 µs. Expect ≤150 µs per layer. Require exact TP outputs. Other phases including latent and router remain unchanged.

08:29 UTC. 1797582403 matched 1797576068 C4096 sampled routes (all 179200 IDs) and 31.461 vs 31.451 ms. At C32768 fixed forward 26667/179200 IDs differed, starting at step 0, second MoE, lane 3. Prior profile replayed the final feedback token five times as forward, leaving one extra KV row at 4136 before running 32768. Estimate 0.10 h to reproduce this with only that extra row, and use descending context order by default. That isolates each prefix from writes at other positions in the sweep. The trajectory profile still compares route replay, token IDs and final positions. 1797582482 activated W2 half a row early, exact, L27/L5/L61 B16 614/651/604→609/642/601 µs (average -5.5 µs vs -10–16 forecast), B8 411/425/398→411/426/400 µs. Restrict further trials to B16. 1797582501 standard, nearest 38, repeated decay, partial cache 2410/2542/2555/2437 µs. Keep 32.

08:31 UTC. 1797582536, 74a7503d20, B1 with 1M cache. The split RMS statistic has resolved the agent p95 miss on this path, improving 0.010199→0.007490 at the same T32768 prefill (6.460 vs 6.458 s). Independent CPU rescoring agrees on all 1830 scored rows. Per-window gate results and subgroup diagnostics follow. Check all 196 layer probes and BF16 cache before adopting this configuration. Estimate 0.09 h board and 0.05 h analysis. Additional GDP rotating synchronization trial estimate 0.14 h. Entry stalls of ~10 µs × 15 panels permit at most 150 µs reduction, expect 50–100 against the 2437 µs 38-worker cached W1.

### 1797582536-74a7503d20

| Corpus | Position bucket | Scored | KL mean | KL p95 | Top 1 | Gate |
|---|---|---:|---:|---:|---:|---|
| short | all from 0 | 482 | 0.0027870 | 0.0048171 | 98.76% | pass |
| short | 0–127 | 128 | 0.0046833 | 0.0044141 | 98.44% |  |
| short | 128–255 | 105 | 0.0055844 | 0.0175953 | 99.05% |  |
| short | 256–383 | 121 | 0.0008316 | 0.0034870 | 99.17% |  |
| short | 384–511 | 128 | 0.0004444 | 0.0028464 | 98.44% |  |
| short | all from 128 | 354 | 0.0008777 | 0.0035768 | 98.87% | pass |
| short | 128–255 | 105 | 0.0011443 | 0.0057355 | 98.10% |  |
| short | 256–383 | 121 | 0.0010223 | 0.0034391 | 99.17% |  |
| short | 384–511 | 128 | 0.0005223 | 0.0023499 | 99.22% |  |
| long_32768 | all from 32768 | 482 | 0.0022687 | 0.0062925 | 99.38% | pass |
| long_32768 | 32768–32895 | 128 | 0.0044187 | 0.0150700 | 100.00% |  |
| long_32768 | 32896–33023 | 98 | 0.0032388 | 0.0127087 | 96.94% |  |
| long_32768 | 33024–33151 | 128 | 0.0009035 | 0.0044616 | 100.00% |  |
| long_32768 | 33152–33279 | 128 | 0.0007414 | 0.0031707 | 100.00% |  |
| agent_33811 | all from 33811 | 512 | 0.0019291 | 0.0074902 | 99.22% | pass |
| agent_33811 | 33792–33919 | 109 | 0.0017767 | 0.0091332 | 97.25% |  |
| agent_33811 | 33920–34047 | 128 | 0.0022344 | 0.0057270 | 100.00% |  |
| agent_33811 | 34048–34175 | 128 | 0.0017877 | 0.0067018 | 100.00% |  |
| agent_33811 | 34176–34303 | 128 | 0.0019590 | 0.0104253 | 99.22% |  |
| agent_33811 | 34304–34431 | 19 | 0.0014964 | 0.0046877 | 100.00% |  |

08:33 UTC. 1797582638 completed the exact weight layout check for L5/61 T128/512/2048. 1797582696 T128/T2048 L5 grouped at four phases 1576/4516 µs vs three phases 1578/4549 µs (bitwise). Reject three phases. 1797582678 B16 DSA schedules 0/1/2 L5 exact at C127 611/318/238, C511 612/318/238, C4096 703/411/331 and C32768 839/547/466 µs. 2.98 ms expected step saving. Extend to B2/4/8, estimate 0.16 h for a further ~40–165 µs per layer there. When all 16 heads run on the same user owner, reduce the KV floor component by 4× too. Verify B1 GDP depth 4 vs previous probe at 12 and consider 16-row GDP activation tiles to remove half the B16 FPU calls. W1 bound ~25 µs over 61.44 µs DRAM floor. Estimate 0.20 h.

08:34 UTC. 1797582713 3cbe067859 restored five terminal forward replays and matched all 716800 route IDs, reproducing 31.495/32.798 ms sampled at 4096/32768. The extra diagnostic row at position 4136 explains the mismatch. Keep descending contexts, without that row, on all release runs. Trajectory replay now shows 18.60 ms MoE vs 17.38 when repeatedly profiling the terminal step. GDP 4.93, DSA 6.70, dense 0.480, sample 0.571 ms at 32768.

Estimate 0.08 h for a standalone MoE handoff probe. Measure synchronization independently of payload by priming both activation buffers, omitting further transfers and then relaxing inter-group readiness only after ring wrap is safe. Earlier measurement removing data traffic alone saved 355 µs, exposed per-group gather issues 4–7 µs ×284 (~1.1–2.0 ms upper bound). No model program may use the timing masks.

08:37 UTC. Full 512-position adapter replay 1797582806 at 372dfc4dc3, capacity 16 with BF16 cache and split statistics. Cold prompt 32768 6.1603 s, agent 33811 6.5955 s. Independent CPU recomputation matches all saved windows.

### 1797582806-372dfc4dc3

| Corpus | Position bucket | Scored | KL mean | KL p95 | Top 1 | Gate |
|---|---|---:|---:|---:|---:|---|
| short | all from 0 | 482 | 0.0022307 | 0.0055572 | 99.17% | pass |
| short | 0–127 | 128 | 0.0022860 | 0.0066129 | 97.66% |  |
| short | 128–255 | 105 | 0.0059080 | 0.0128185 | 100.00% |  |
| short | 256–383 | 121 | 0.0009835 | 0.0040897 | 99.17% |  |
| short | 384–511 | 128 | 0.0003380 | 0.0014982 | 100.00% |  |
| short | all from 128 | 354 | 0.0011792 | 0.0042061 | 98.87% | pass |
| short | 128–255 | 105 | 0.0016666 | 0.0055496 | 98.10% |  |
| short | 256–383 | 121 | 0.0011288 | 0.0042068 | 98.35% |  |
| short | 384–511 | 128 | 0.0008271 | 0.0019119 | 100.00% |  |
| long_32768 | all from 32768 | 482 | 0.0017761 | 0.0051668 | 98.96% | pass |
| long_32768 | 32768–32895 | 128 | 0.0027767 | 0.0185698 | 99.22% |  |
| long_32768 | 32896–33023 | 98 | 0.0034473 | 0.0118958 | 96.94% |  |
| long_32768 | 33024–33151 | 128 | 0.0007393 | 0.0028922 | 99.22% |  |
| long_32768 | 33152–33279 | 128 | 0.0005327 | 0.0028613 | 100.00% |  |
| agent_33811 | all from 33811 | 512 | 0.0019492 | 0.0082254 | 98.83% | pass |
| agent_33811 | 33792–33919 | 109 | 0.0023456 | 0.0114128 | 98.17% |  |
| agent_33811 | 33920–34047 | 128 | 0.0020305 | 0.0066079 | 99.22% |  |
| agent_33811 | 34048–34175 | 128 | 0.0016658 | 0.0070178 | 100.00% |  |
| agent_33811 | 34176–34303 | 128 | 0.0020280 | 0.0084569 | 97.66% |  |
| agent_33811 | 34304–34431 | 19 | 0.0005064 | 0.0029829 | 100.00% |  |

1797582917 GDP rotating synchronization 38 W1/W2/both, 32 both 2386.94/2449.29/2419.71/2396.06 µs, exact. Only 23 µs best against the default. Keep the default. B1 GDP depth 4 rebalance verified 1797582971. Batched replica trial estimated 0.13 h. The current load of 160 GDP input tiles includes 12 duplicates and one unused. Fetch 147 as on B1, saves 2555904 B/layer per chip or 159.7 µs per step at peak. The useful minimum remains 28459008 B/layer.

1797582950 L5 B16 exact all 16 combinations. C32768 schedule 2 with user-sharded index only 465.83 µs, filtered 441.85, sharded all-head 353.95, all-head filtered 328.15. This projects to 4.09 ms saved per step against schedule 0 and original distribution, in line with 2.98 + 1.10 to 1.54 ms forecast. Probe tagged index pages (up to 24 µs between scan and its floor) and all-head B4/8 (18.4/36.9 µs new DRAM bounds for 32K keys and top-2048 KV vs 73.7/147.5 and fewer independent computations per query). Estimate 0.20 h. Check full-model route identities on the descending-context control.

08:39 UTC. Job policy incident at 08:38:16–20 UTC on dfb1082b61. I ran the weight reuse CPU calculation via Python module resolution, which executed tt/moe/__init__.py and initialized ttnn outside the lock during startup of job 1797583095. The calculation exited and no error was observed on the board. Exclude that device run from release evidence and run it again under the lock. Moved the CPU script to [report_reuse.py](report_reuse.py) outside the device package. Estimate and actual 0.01 h to isolate this script, plus 0.08 h board time to repeat the checks.

Descending-context control 1797582989 on c41417fb52, C32768 B16 sampled 32.7466 ms, 51.652%, C4096 31.4434 ms 51.720%. Saved route replay with the isolated CPU script gives 119.799 distinct, 131.50/129.38 predicted down/up reads per layer at 64. At 96 expect 131.38/126.30, only 147 µs step reduction at peak. Full reuse would save 0.972 ms of actual traffic at peak. Expert critical path remains 6.335 ms beyond the 12.326 ms ideal. B16 tile16 GDP probe 1797583076 161.4/159.3 and 160.5/161.6 µs at layers 0/70 for depths 4/12. B1 1797582971 96.47/98.20 µs at depth 4. Recheck depth 12.

08:41 UTC. Estimate 0.15 h for B1 gate selection. 1797570602 gate ready at 33 µs and result at 50, so no more than 476 µs per whole step is available. Let each worker prepare 32 Q25 scores in parallel or send a sorted local top-10 for early exit during merge. Preserve original raw sigmoid, signed bias, lower-index tie break, sum and division exactly. Use the first 2048 activation bytes, dead before expert dispatch, as mailbox. Expect 5–9 µs per layer after handoff and threshold checks, or ~0.14–0.25 ms per step. Check tensor equality, all selected IDs and mixture weights before timing.

Investigate a possible warm-cache defect in multi-turn chat. After a generated page gets recomputed as prompt, an older page at the same hash may precede the matching prompt KV block in vLLM. Test a guarded model-local prompt publication limit and compare warm and cold final-logit hashes with exact greedy histories. Estimate 0.30 h plus 0.10 h board. 36 CPU tests passed. No plugin changes in this experiment.

08:42 UTC. Compare filtered radix selection with a smaller bin pass on the B16 owner path. Prior 54 µs selection vs 87 scan. Expect 8–18 µs per layer, estimate 0.12 h. The CPU mock verified 132 full top-2048 sequences over 6.87M keys.

08:42 UTC. Probe B16 recurrent projection input distribution through tilization and broadcast before the first matrix multiply, estimate 0.11 h. W1 starts 25 µs after launch. With 8 µs entry, at most 17 µs per layer or 0.54 ms per B16 step recoverable at this point. Test peer rotation and direct writes of half-faces, with exact comparisons.

08:43 UTC. Excluded 1797583095 from validation as planned. Job 1797583364 B16 C127/4096, owners and filtered all-head, schedule 0 and 2, 11 active and five inactive. All eight cache comparisons passed on newly poisoned slots. 1797583386 B2 schedule 2 exact, C127/4096/32768 173/229/305→116/173/252 µs. Estimate 0.16 h for tagged B16 expert reads. With ~130 misses per layer and an unloaded read return on the order of 0.4 µs, at most ~52 µs of independent waits vs 59 µs old hot-stripe probe. Aim for 15–30 µs per layer (0.42–0.84 ms per step). Preserve DRAM layout, 3-credit cache and accumulation order.

08:46 UTC. 1797583433 at c254c4d8ea all-head ownership B16 with filtered selection and striped concurrent norm. Exact match of every route (716800) across contexts and modes with 1797582989. C32768 sampled 28.6378 ms, floor 16.5212 ms, 57.690%, saved 4.1088 vs expected 4.09. DSA component 6.706→2.634 ms. C4096 sampled 27.5763 ms, 57.548%, saved 3.8671. Select when KV is BF16, capacity 4096–262144 and four index groups. Compressed KV continues to use the prior attention kernel. B1 GDP depth 12 repeat 1797583423 95.16/93.39 µs and 1797583399 rebalanced B2/4/8/16 L0 102/107/119/158 µs, L70 103/108/119/157 µs.

Estimate 0.15 h to reduce the B16 573 µs sampler with signed-word extrema and skipping shards below the min-p threshold, expect 100–220 µs. Seven CPU checks pass. Estimate 0.2 h instrumentation to separate scan waits from score processing at 1M. Per endpoint 16.384 µs/token DRAM minimum for the index, vs 25.5 µs per token measured scan alone. Prior halving of bytes cut <1 µs, indicating a concurrent limit.

08:47 UTC. 1797583519 standalone T2048 L5 three-lane baseline 4506 µs vs 4489 without the gathering payload. Removing the waits with the data brings it up to 5685 µs. With waits and payload absent, also suppressing reads/dots/activation/scatter gives 4034/5124/5165/5119 µs, respectively. Keep the two-way pacing. Try reducing the final 128-row wait. 1797578363 sum spans 2.67 ms /16 panels, normalization+expansion+combine finish ~437 µs after the last sum. Release every 64 rows from W2, weighted sum and fabric read instead of 128. Body of the reduction, 128-row mesh receive windows, ordering and heartbeat unchanged. Ceiling ~84 µs with ~8% of an extra panel possible from earlier first arrival. Estimate 0.18 h. Compare exact output and intermediate tensors across partial and full panels.

08:50 UTC. Enable direct squared statistics by default. The clean 1797583541 at ac81450abd passed 196 prompt configurations on all 28 MoEs with exact paired tensors and static CB audit. Worst rel L2 for scores, latent, shared, shortcut, FFN input, routed output, FFN output and residual was 0.000201, 0.001691, 0.004142, 0.002438, 0.002410, 0.032381, 0.022033, 0.011510. With this fix production layouts take 48.18, 87.77 and 210.47 ms summed over these layers at 128, 512 and 2048 rows. Accuracy and cost of this decision are reported above.

08:51 UTC. Estimate 0.2 h to test exact reuse for three successive agent turns including generated page boundaries and verify HTTP generation after the precision and attention changes. 1M CPU layer 21 reached 802816 tokens. The next tests on GDP weight buffer depth and four-head index refinement are opt-in, see tt/gdp/notes.md and tt/dsa/README.md for budgets and expected savings.

08:54 UTC. HTTP control 1797583808 at 07b51a73df reproduced a session correctness defect. Three turns with generated actions, 1167/4171/14320 prompt tokens. Of 64 decode-origin pages published across all requests including controls, 32 hits. Turn 1 repeat, turn 2, turn 2 repeat reused 8/8/16 stale pages, disagreed on the last logit hash and diverged at zero-based output offsets 125/115/97. The first two clean requests agreed with their cold controls. Same token history can yield slightly different keys in decode and prompt kernels. Publishing decode pages for a prompt-state snapshot mixes those computations. Prompt-only publication under test.

1797583936 B1 MoE schedule 7 vs 4103/8199 exact. L5 131.91 vs 133.69/134.99, L27 131.61 vs 133.55/135.01, L14 131.87 vs 134.85/134.19 µs. Retain 7. 1797583954 GDP L0 B16 gather 0/1/2/3 160.22/157.08/158.64/157.38 µs. Repeat 0/1 with direct tiled readout. 1797583990 DSA B4 schedule 2 passes, 32768 407.08→296.15 and 4096 271.38→166.16 µs. 1797584003 B16 32768 heads_filter/tag/pair 329.53/332.54/332.82, retain filter.

1797583968 fused B16 weight ablations. L27 87 experts takes 594.30 µs. Suppressing W1/W2/both after first stripe gives 413.66/441.40/352.29. L5 97 experts 627.08 vs 423.38/459.56/352.59. With both weights present, suppressing W1 and W2 matmuls except first K only saves 23/13 µs. 1797583433 feedback at B16 C32768 has 119.80 distinct of 160, reuse 64 simulates 129.38/131.50 loads, expert DRAM 425.76 µs vs perfect 391.02. At 130.44 misses × 6 or 8 transactions per stripe, cutting the number of packets in half at 12 cycles saved per transaction could save 4.06 µs in issues alone. More important, 7 consumers per bank use default VC assignment. Try static virtual channels to reduce contention. Estimate 0.13 h. Aim at 15–30 µs per layer.

08:56 UTC. 1797584020, B4 pool, exact warm vs cold on every logit row after restoring 128, 32768 and 33792 tokens. Independent rescore follows. These controls exercise the adapter directly, with no scheduler sharing generated pages. Agent trajectory resumes from token 33811 after a 19-token suffix.

### 1797584020-03cd66f2e6

| Corpus | Position bucket | Scored | KL mean | KL p95 | Top 1 | Gate |
|---|---|---:|---:|---:|---:|---|
| short | all from 128 | 354 | 0.0013864 | 0.0053872 | 98.59% | pass |
| short | 128–255 | 105 | 0.0029552 | 0.0146634 | 99.05% |  |
| short | 256–383 | 121 | 0.0010233 | 0.0048792 | 97.52% |  |
| short | 384–511 | 128 | 0.0004428 | 0.0024748 | 99.22% |  |
| long_32768 | all from 32768 | 482 | 0.0019703 | 0.0066734 | 98.76% | pass |
| long_32768 | 32768–32895 | 128 | 0.0045840 | 0.0148642 | 98.44% |  |
| long_32768 | 32896–33023 | 98 | 0.0015174 | 0.0048012 | 97.96% |  |
| long_32768 | 33024–33151 | 128 | 0.0007942 | 0.0035776 | 99.22% |  |
| long_32768 | 33152–33279 | 128 | 0.0008793 | 0.0026814 | 99.22% |  |
| agent_33811 | all from 33811 | 512 | 0.0020071 | 0.0083382 | 99.22% | pass |
| agent_33811 | 33792–33919 | 109 | 0.0024651 | 0.0113095 | 97.25% |  |
| agent_33811 | 33920–34047 | 128 | 0.0020410 | 0.0064172 | 99.22% |  |
| agent_33811 | 34048–34175 | 128 | 0.0019844 | 0.0066617 | 100.00% |  |
| agent_33811 | 34176–34303 | 128 | 0.0018005 | 0.0077015 | 100.00% |  |
| agent_33811 | 34304–34431 | 19 | 0.0006953 | 0.0035615 | 100.00% |  |

1797584152, B16 control vs one-transaction lookahead on W1/W2/both. L27 613.72 vs 615.34/622.62/615.23 µs, L5 645.20 vs 648.42/653.99/654.01, L61 604.61 vs 616.22/611.50/616.28. Exact outputs. Keep untagged.

Estimate 0.2 h to reserve the fastest NoC0 DRAM reader positions for heavy stripes. Prior placement assigns some east-bank consumers to columns 3–5 despite a common right-bank optimum in column 7. See gpt_oss stream.bank_workers and row_placement. Target 8–15% of the expert weight stalls, 20–40 µs B16 or 0.56–1.12 ms per decode. At prefill L5, 1797578363 lane spread 0.71 ms. Aim at 0.25–0.5 ms per T2048 E. Try one placement preferring east and one preferring the bank row. Multicast index trial estimate 0.85 h including simulation. 16 users of each BF16 page can meet at a single issuer per shard, 16.38→1.02 µs/token DRAM floor and ~2 µs/token source NoC lower bound. Test synthetic full and partial prefixes against unicast first.

08:58 UTC. 1797584233 at 8f70e786b4, 64-row vs 128-row tail exact in both E layers at 128, 513 and 2048 rows including all derived tensors on four chips. L5 2151→2074, 3473→3381, 7526→7499 µs. L27 1540→1484, 3027→2946, 7496→7497 µs. Predicted ~84 µs. Promote for smaller prompts after further checks. L1 audit passed. 1797584173 six index shards, Q8, compressed KV with prefix 131072/262144/524288/1048064 measured 12.37/18.44/27.29/38.70 µs per token including index readback. At C524288 selection consumed 9.58 of 13.65 µs scan. Test joint max-score rejection with multicast after independent controls.

08:59 UTC. 1797584266 dc818e7a3f HTTP, B16 at 32896 context. 16/16 first tokens matched fp32 on prompts of 31–469 tokens. 384/384 concurrent greedy and 384/384 seeded outputs identical to solo. 46/541 host-sampled calls (8.50%) including deliberate host-path probes. Prefix publication qualification pending.

Estimate 0.16 h. The base Blackhole LLK supports setting a strided in1 column step without changing the weight layout. Use four columns of W1 or three of W2 in one block, so each group unpacks 24 or 32 activation tiles instead of 96. At 64 B/cycle and 1.35 GHz, save up to 1.71/1.52 µs L1 per group per worker before overlap. FPU floor remains 4.55 µs per worker-group. 1797577066 removing most dots exposed 290 µs/layer, target 100–200 µs. Require identical routed contributions and final outputs in addition to the teacher checks.

09:02 UTC. 1797584368 2bdaa9aaf2 published and reused zero generated pages. All five warm requests agreed with cold on 262144-logit hashes and every one of their 256 generated tokens. Enable only prefill page publication with prefix snapshots. Guard the negative control with development and audit flags. Retest using one frozen build (0.08 h estimate). No change to stateless serving.

B16 filter vs bins DSA 1797584476, 329.50→312.65 µs at 32768, 224.81→213.56 at 4096, 197.47→192.12 at 2048. Estimated C32768 whole step gain 135 µs. 1797584484 B8 dual schedule 0→2 713→512 µs at C32768. 1797584498 B4 dual vs filter 296→170. 1797584510 B16 tiled readout + rotated gather L0/L70 156.06/155.90. 1797584525 batched expert reads at B16 L27/5/61, baseline 608.22/634.20/591.12 vs 595.21/620.73/581.81 µs with 8-tile reads. Static VC 3 588.47/626.34/590.17. Prefer larger requests with dynamic VC if the improvement repeats on real trajectories (~0.33 ms/step).

09:03 UTC. 1797584552 correctly stopped at multicast target geometry before dispatch, since harvested physical rows do not fill a single rectangle. Preserve the assertion for each resulting subrectangle and split at gaps. B16 1797584561 east-biased alternating order 5 best on L27/5/61 with identical outputs, 608.36/655.04/604.40→576.79/618.63/576.57 µs. Expect ~0.90 ms at B16 and test together with the 8-tile read, direct index bins and batched rebalance. 1797584541 prospective faster card sampler passed all policies, card B1/2/4/8/16 27.40/44.21/85.94/156.16/283.54 µs, saved 289 µs at B16 vs expected 100–220.

For the 64-row trial, 1797578363 expansion+combine end ~437 µs after the last sum. Current mesh receive windows of 128 rows delay normalization until both 64-row halves arrive. Halve these windows with the same number of fabric heartbeats and 16 receiver slots per helper, separate ready counters on four semaphores instead of two. At T128 expect up to 90–150 µs overlap against the second half of the sum, potentially none at T2048 if twice as many fanouts expose expansion. Estimate 0.08 h.

09:04 UTC. 1797584576 strided W1/W2/both exact. L5 7500.2/7503.2/7497.4/7496.7 and L27 7488.8/7491.3/7487.4/7496.7 µs at T2048. Reject, no measurable gain vs expected 100–200. 1797584625 B8 filter vs dual C32768 261.37 vs 511.71, C4096 200.78 vs 249.58. Estimate 0.07 h extra for cache edge checks. 1797584638 penalty sampler passes, B1/2/4/8/16 30.4/57.5/83.6/327.4/517.5 µs. Split every multicast region at NoC holes, retaining exact coverage verification for individual encoded rectangles and the set union of all destinations. Compare paired GDP transfer against single broadcast (see tt/gdp/notes.md).

09:06 UTC. 1797584648 original vs best decode placement at prefill, 7501 vs 7513 µs L5, 7500 vs 7454 L27, all other placements 7572–8388 µs. Keep original. Estimate 0.16 h for fixed-route expert scaling probe and 0.8 h for a four-lane fused implementation if warranted. L5 852 groups on 3 lanes take 4506 µs standalone including 2781 µs weight floor. Ideal four lanes 3380, five 2704 (below DRAM), six 2253 (also below). Measure two through six with outputs exactly checked back to matching M32. The 110-worker chip could fit 64 expert workers + 16 shared handling twice as many columns, 16 helpers, 8 weighted sums, planner and 2 links. One added lane would cost 16 workers, raising the shared 3-pass projection FPU floor by ~0.8 ms. A 0.75 ms improvement per expert layer would save 336 ms at 32K before overlap losses.

09:07 UTC. Estimate 0.15 h for opt-in retirement of unique prefix snapshot readers immediately after the CQ0 copy has been submitted. At B16 on a 16-slot simulated replay, saving the current turn while its predecessor remains pinned skips 3712 saves and restores 16128 tokens/user. With a unique reader releasing its pin after restore, expected 430944 restored and no skips if KV is sufficient. This is a CPU pressure test, not a measured HTTP speedup. 40 CPU checks pass. Leave enabled only by explicit option until the 12–16 user path is proven.

09:08 UTC. Paired HTTP generation control on f869095f26 job 1797584694. With obsolete publication, 64 generated pages published, 32 reused, and three greedy divergences starting at indices 80/87/87. Default 0 published, 0 reused. All five 262144-logit hashes and 1280/1280 IDs exact against cold. Both servers exited cleanly. With prefix caching off there is no change. In SWE snapshots may share only prefilled pages.

Estimate 0.27 h of the four-lane budget for a paired shared worker. Each of 16 cores handles two logical columns instead of one. Buffer 192 BF16 weight tiles, 96 activation tiles, 32 staging and 4 outputs, 663552 B, under the 751488 B budget. 2048 rows × 3072 × 2 bytes × 16 is 201 MB W1 activations instead of 403 MB. W2 and expansion read 134 MB instead of 268 MB, saving 655 µs DRAM floor in total. At 264 tiles per logical worker × 64 row tiles × 64 cycles, paired FPU floor 1.602 ms. Measure this first on the unmodified three routed lanes. Require bit identity across placements.

09:10 UTC. 1797584903 ddce315311 with B16 east-biased alternating expert placement, 8-tile packets, binned attention and rebalanced GDP. All 716800 route IDs identical to 1797582989. Enable this configuration. Sampled 25.7893 ms (61.536%) at 4096 and 26.7596 (61.739%) at 32768. Saved 1.79/1.88 ms vs 27.576/28.638. Combined estimate 1.43–1.59 ms. C32768 breakdown from report_speed follows. Enable signed word sampler after isolated validation and check the full trajectory, estimate 0.08 h including analysis. Correction to 09:03, the comparable B16 card baseline was 500.98 µs for the isolated sampler and 671 µs for the B16 harness sampler, so the isolated saving is 217.44 µs. Production baseline controls remain available via sampler.trial --legacy.
### feedback B16 C32768, 119.80 experts per layer

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014630 | +0.014438 | 1.31% |
| GDP | 2.150642 | 4.777567 | +2.626925 | 45.02% |
| DSA | 0.963176 | 2.497578 | +1.534402 | 38.56% |
| Dense | 0.294960 | 0.477812 | +0.182852 | 61.73% |
| MoE | 12.325804 | 17.035910 | +4.710106 | 72.35% |
| Head | 0.786444 | 1.114842 | +0.328398 | 70.54% |
| Isolated sampling | 0.000000 | 0.671215 | +0.671215 | — |
| Unassigned difference | 0.000000 | 0.170045 | +0.170045 | — |
| Uninterrupted | 16.521218 | 26.759600 | +10.238382 | 61.74% |

09:12 UTC. 1797585041 at 9cb91a80d6, panel control, 64-row reduction alone, then 64-row reduction and 64-row expansion. All pairs bit-identical across ranks and all measured fields, static CB audit passed. At T128 L5 2186.8/2069.8/2039.4 and L27 1543.7/1472.3/1421.1 µs. T512 L5 3426.8/3373.6/3335.9, L27 2990.5/2919.9/2883.9. T513 L5 3465.1/3389.5/3356.6, L27 3079.9/2948.7/2906.4. T2048 L5 7506.5/7499.7/7562.3, L27 7489.3/7486.2/7561.0. Use 64 rows only in the 128/512 buckets (estimated T128 3.78 ms gain) and keep 128 at T2048. Estimate 0.05 h to exercise all new physical bucket selections. 1797585098 GDP L0 B16 tiled + rotated gather at 157.14, paired gather at 153.46 and paired + direct tile 152.19 µs. 1797584988 exact four-row index screen at C1M 37.99 vs 38.70 µs/token, score consumption 18.39→6.88 but key wait 0.36→10.37. Test together with multicast.

09:12 UTC. 1797585111 8c1e4d53b1 output exact at 2/3/4/5/6 lanes with identical routes, 5990/4511/4816/4888/5345 µs. All moves beyond 3 regress, so no four-lane conversion on this layout. Saved the 0.8 h integration estimate. Continue the 16-worker shared experiment separately because of its lower memory traffic.

09:13 UTC. 1797585134 exact B4 with 3 active, including all cache bytes C0/1/31/32/2047/2048/4095/32768. 32768 dual 280.61 vs filtered 170.12 µs. Signed scan follow-up estimate 0.15 h (serving/notes.md). Aim 75–125 µs using two processors. For prompt experts, bound repeated W1/W2 weight reuse before prototyping it. 852 groups over 464 experts leave 388 extra full 1.671 MB weight transfers, 1266 µs per L5 T2048 above the compulsory floor. Complete suppression previously saved only ~507 µs when all other traffic and computation remained. Estimate 0.12 h to quantify how many transfers could be removed while preserving the panel delivery schedule.

09:14 UTC. CPU expert reuse bound on 28 fixed routes of 512 rows repeated to 2048. Group IDs follow first occurrence of each new 32-route tile. The 827.2 tiles per layer have 365.4 distinct experts. Within 128/256/512/1024/2048-row windows, at most 24/67/134/285/462 reloads saved by grouping subsequent tiles with their expert, ~15/42/84/177/284 µs if proportional to the exposed 507 µs total weight cost. Waiting for each enlarged window to finish before streaming its rows would cost 0/163/498/1177/2537 µs in a serial model at 5.7 µs/group and 170 µs per sum panel. Avoid simple window sorting. Consider only schemes retaining the panel schedule.

09:14 UTC. Static review found the multicast prototype's extra five semaphores on the two-direction fabric sender, leaving insufficient unreserved IDs. Canceled my queued unlaunched multicast job at the lock and restricted those counters to their actual local workers. Sender now has 8 IDs available. Estimate 0.05 h including validation setup.

09:16 UTC. 1797585159 at 8c1e4d53b1, 4 pins released on B16-capacity HTTP replay, 0 published or reused generated pages and exact cold controls. A single trajectory cannot prove contention performance. The option remains experimental. 1797585276, 46c836bc85, static CB audit, all outputs bit-identical across 128/513/2048 and both layers. L5 2046.82/3470.80/7503.75→2001.98/3300.38/6967.67 µs. L27 1424.28/3024.05/7494.61→1390.74/2854.38/6951.72. Gain ~540 µs per T2048 vs 655 µs theoretical serialized DRAM reduction. L5 shared projections W1/W2 complete at 3547/4470 µs, down from 4090/4971. Test using the 16 freed workers to run the first wide pass concurrently. L5 1952 µs for two serial residuals, 1040 for the first. Max earlier shared start ~1 ms, potential saving 200–450 µs if expert weight transfers contend. Estimated 0.16 h. Sampler local filter experiment 0.08 h anticipated 25–45 µs B16.

09:17 UTC. 1797585318 on ca9759e33a, signed scan and selected B16 schedule, all 716800 IDs matched 1797582989. 4096 sampled 25.4512 ms, 62.353%, 32768 26.4116 ms, 62.553%. Gained 338/348 µs. Forward 20.9691/21.8345 vs 20.9528/21.8404. Keep the faster sampling default. Host-side TTFT audit of 1797576757, 6468.2 ms client vs 6457.3 ms prefill at 32768, under 27 ms host-side ceiling counting step submission. Prioritize device prefill.

09:18 UTC. 1797585401 B8 5 live, exact cache, residuals and updates at 0,1,31,32,2047,2048,4095,32768. At 32768 479.15→257.77 µs. Use filtered 16-head assignment on BF16 B4/8 in the validated range 4096–262144. B8 with full batches at 32768 expected step reduction ~2 ms. Enable the 16-worker paired shared path for physical partitioned prompts after the exact checks in 1797585276. Additional precision and HTTP retests ahead. Estimate 0.07 h for full B16 paired GDP exchange with direct W2 delivery, expected ~4 µs × 32 layers (0.13 ms).

09:21 UTC. Per-lane NoC sweep, estimated 0.08 h. At 852 groups the W1/W2 isolated lower bound is 2.78 ms vs 4.51 measured. Direct one or two of the three streams on each bank to the reverse network, preserving all tensor ownership and barriers. Recovering half of this excess would save ~860 µs isolated. The full program exposes only part of this cost. 1797585619, e8023f1e7d passed all live B8 cache bytes.

09:22 UTC. 1797585656 e8023f1e7d all 18 configurations passed static CB checks and exact same-layer comparisons. With a separate set of 16 shortcut workers at 2048 rows, L5 6973→6779 and L27 6954→6520 µs. At 512 rows 3163→3110 and 2718→2683. At 128 rows 2003→2038 and 1396→1414. Enable for physical rows ≥512. At 32768 estimate ~140 ms saved from shortcut workers and ~240 ms from paired projections. Budget 0.10 h to measure all standard cold HTTP cases and 0.07 h for B1 GDP depth 12 and route controls (estimated 2–3 µs × 32).

09:23 UTC. 1797585506 exact C32768/131073/1048064. Unscreened index multicast regressed to 41.41 µs per token even with a smaller 452 µs worker read wait. 1797585554 e8023f1e7d four-head local refinement alone exact 262144/524288/1048064, 27.29→25.08 µs per token at 524288. At 1048064, 37.98 µs. Try delaying multicast until 32768 and use row screening, potential benefit up to 2654 µs per worker query when read stalls are fully exposed. Estimate 0.12 h. Dual sampler 1797585494 B1/2/3/4/8/16 26.92/28.80/45.95/55.56/95.76/161.07 µs, B16 gain 122 µs, passed penalty test 1797585714, test narrower 128 region.

09:24 UTC. 1797585727 d05e7a326a B16 tiled readout with gather mode 5 matched 716800 IDs. Sampled 25.645 ms at 4096 and 26.598 at 32768. Around 0.19 ms slower at both positions vs 1797585318, retain the existing defaults. B1 GDP tests, estimate 0.16 h. W1 took 64 µs vs 58.37 µs bank floor, W2 requires 4.61 µs vs recurrence ~14.5 µs. Delay W2, trying to save 2–3 µs per layer, and compute retention products early to save 1.5–3.5 µs. B1 expert analysis of 1797572327 schedule 7, four ranks. Bank 3 W1 worker 3 sees its second expert at 80 µs vs 58–63 µs on peers. It completes at 103 vs 74–84 µs. Latent readers similarly vary by up to 22 µs. Reorder assignment by bank and traffic, target 8–14 µs per layer. Estimate 0.15 h.

09:25 UTC. 1797585727 review found three of eight GDP→attention transitions adding ~325 µs, while GDP→E improved 148.93→143.75 and GDP→dense 149.49→143.99 µs. The smaller kernel time is worth ~167 µs if the dispatch delay can be avoided. Probe a 149 KiB ring instead of 133 KiB on B16, estimate 0.05 h. 1797585819 multicast plus screening passed exact at 524288 and 1048064, 28.08/39.10 µs per token, no improvement vs four-head local refinement.

09:26 UTC. 1797585869 ff23955e3c B1 4096/32768 forward 8.8812/9.2022 ms, feedback 8.9154/9.2572 ms. 1797585927 6c3ad6bf57 standalone L5 T2048 per-lane NoC masks 0/1/2/4/3/5/6/7 exact 4513/5081/4943/4906/5412/5572/5552/6001 µs. All reversals slower. Test W2 permutations and alternate-bank exchanges in the full layer, preserving ownership per bank. L5 1797585656 W2 ends 5598/6180/6274 µs. If the work balances perfectly with no increase in traffic, exposed gap 257 µs. Expect 50–150 µs. Estimate 0.08 h.

09:27 UTC. 1797585951 9934742435 dual scan with 128-value regional maxima, B1/4/8/16 card policy 19.59/34.49/60.05/106.11 µs. All tokens and positions exact for greedy, min-p, mixed and unbounded. Additional 54.96 µs improvement at B16, greedy variation +4.13 µs. Run the full trajectory against 1797582989. Expected gain ≤177 µs with full logits, estimate 0.05 h.

09:29 UTC. Preliminary cold HTTP 1797585963 B1 128/4096/32768 TTFT 76.95/687.97/5847.90 ms, saving ~66 and 620 ms on the longer points vs 1797576757. TTFT now 14.7% and 27.1% over the respective targets. Estimate 0.25 h for on-device sampling of first tokens with eligible min-p. Current GPQA/SWE first token is sampled on host with the stock MinPLogitsProcessor and subsequent eligible steps use device min-p. Expected 8–12 ms saved per request at 128. Preserve host behavior with unsupported controls. Model changes are local to this model. The companion plugin capability is opt-in only and applies min-p to the actual prefill request rows.

09:30 UTC. New probe of multicast groups of four. With compressed KV at C1048064, a 16-way broadcast and screening consumed ~12.7 µs per token on source wait and cutoff. Four-way broadcast increases the index DRAM floor from ~1.0 to ~4.1 µs/token, permitting a net gain below ~9.6. Estimate 0.15 h. CPU verification for 2000 layouts and 98,340 schedules.

### Cold server sweep at 09:30 UTC

1797585963, 9934742435 with plugin ed420ec. All cold 128-output points on one warmed vLLM server with 16 users available, 32896 context and 526336 BF16 token slots. No preemptions. Mean per-user rates include prefill admission delays. Aggregate decode is measured from first to last generated token, aggregate wall includes prefill. At 128/128 the parameter convention gives COMPLETE at about 63.3% of decode ceiling and 0.91× TTFT ceiling. Recompute physical TTFT floor from this configuration's exact expert unions, estimate 0.04 h.

| Users | Input | TTFT s | Tokens/s/user | Decode total/s | Wall total/s | Host steps |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 0.07695 | 118.99 | 119.02 | 111.89 | 0/381 |
| 1 | 2048 | 0.33394 | 116.58 | 116.59 | 89.93 | 0/381 |
| 1 | 4096 | 0.68797 | 113.41 | 113.46 | 70.82 | 0/381 |
| 1 | 8192 | 1.38160 | 115.48 | 115.48 | 51.57 | 0/381 |
| 1 | 32768 | 5.84790 | 109.81 | 109.81 | 18.27 | 0/127 |
| 16 | 128 | 0.7288 | 39.97 | 532.86 | 523.61 | 0/381 |
| 16 | 4096 | 5.9267 | 15.37 | 149.08 | 143.02 | 0/142 |
| 16 | 32768 | 51.105 | 2.70 | 21.79 | 20.66 | 0/247 |

New external plugin commit e57671b after the sweep. Expose min-p to models opting into full-vocabulary device prefill and device_prefill_min_p. Reorder thresholds in step with temperatures and seeds. Preserve default host sampling for unsupported controls. Tests and files listed in serving/notes.md. GDP trial estimate 0.1 h. Seventeen operations on four live rows currently work on 32. Saving 476 vectors at 3–5 clocks each projects 1.1–1.8 µs per layer and delaying the state mask another 0.4 µs.

09:33 UTC. 1797586221 at cb9017e98c delayed multicast + four-head local refinement with screening. Exact comparisons to full selection, 17.36/23.41/33.93 µs per token at synthetic prefixes 262144/524288/1048064. 1797586277 B1 L5 pos 235 all 20 placements bitwise, 0/15/27/31 = 131.39/125.18/124.36/124.64 µs. W1 slowest worker 101.60→94.08 µs for layout 27. Verify L5/14/27/61 at four positions each before a trajectory comparison. 1797585963 16-user 32K 51.105 s mean TTFT included 44.991 s queue and 6.020 s engine prefill, 120 interleaved decodes followed by 127 consecutive. The release latency limit remains prompt processing.

Prompt expert column streams, estimate 0.14 h. Waiting for all 96 BF8 tiles before initiating the first FPU operation adds up to 3.41 µs per group vs early publication at tile 24 in HiFi4 (72 tiles × 64 cycles at 1350 MHz), or ≤0.97 ms per 284 groups. Partial overlap already in effect with double buffering. A previous weight suppression probe indicates only ~0.5 ms fully exposed. Test publishing one column per transaction, with and without overlapping transaction IDs, aiming for 0.1–0.3 ms.

09:34 UTC. 1797586289 cb9017e98c at 149 KiB kernel ring removed the GDP dispatch stalls. At 32768 sampled GDP 154.16→144.01 µs, 26.5975→26.2688 ms full sampled step (62.893%, same routes). 4096 sampled 25.3819 ms (62.524%). Net gain 143/69 µs vs 1797585318 with original gather. 716800 IDs match. Loading took 94.34 s during a CPU reference state update. Check the larger reservation with full standard prompt geometry, including static CB layout and exact final logits between prompt and synchronized substeps. Estimate 0.055 h.

09:35 UTC. The projection core sends a 12288-byte shortcut to the TP boundary and previously released 24 latent readers (147456 bytes in total) before the 16 gate readers (196608 bytes, including correction). Earliest avoided gate delay from serving latent bytes first ~3.41 µs at 43.2 GB/s. The existing router CB10 can serve 8 or 16 of the consumers directly while live. Test gate-first, then separate or split sources. Estimate 0.12 h, target 2–4 µs per layer.

09:36 UTC. 1797586436 b1aedd6285 dual sampler 128 regions passed penalty verification. 1797586452, 9aa3746191 W2 permutations all exact on both layers. L5 baseline 6789, best 6771, L27 baseline 6514, best alternate 6516. Retain original. W1 #2 waits 10.48 µs for computation vs W2 #2 waiting 6.17 µs on issue including peer readiness, 5.43 for row assembly and 0.85 for its computation.

At C1048064 in 1797586221 ~7.03 µs/token spent on cutoff. Align the final update among readers while consuming the same score pages, reserving up to 14 raw pages, targeting 2–4 µs/token. CPU replay over 18041344 words and 81568 schedules passed, estimate 0.1 h.

09:37 UTC. 1797586508, 9aa3746191 dual sampling with regional maxima compared to 1797585318. B16 4096/32768 25.353/26.267 ms vs 25.451/26.412, saving 98/145 µs. 716800 route IDs identical. Test using 32 cores to compute the pre-mixer residual first, then all 32 for post-mixer. Previously 16 for each, ~960 µs latency for both. Bound ~480 µs earlier first pass completion. Expect less because projections consume panels incrementally and readout competes for DRAM. Estimate 0.15 h, compare including a partial panel at T513.

09:38 UTC. 1797586590 four-reader multicast with local refinement, exact 21.466/34.64 µs per token at 524288/1048064. Fast at the intermediate length, 0.71 µs slower at the longer one than delayed sixteen-way multicast. Slowest worker 6947 µs vs median 4641 µs, of which cutoff 3348 vs 1250. Probe aligned cutoffs for this fanout. Expected gain below 7.64 µs/token. Estimate 0.05 h.

09:39 UTC. 1797586634 at 7538cf2d4d with plugin e57671b passed. Every greedy first token matches FP32 across 16 lengths 31–469. Resumed prompt, host top-k, repeated min-p, concurrent greedy and staggered seeded probes all match controls. Observed 541 decode steps across 1/2/4/8/16 buckets. Trace reserve 96010240 B with 68263936 occupied and 1370302464 free DRAM per chip. Enable dual signed sampler with 128-logit regions on all eligible device steps after standalone, penalty and full-model controls. Compare HTTP prefill with and without on-device first token. Expected 8–12 ms B1 plus a possible gain on 16 users. Estimate 0.09 h.

09:41 UTC. 1797586634 served path counts were 46/541 decode steps on host (top-k probes), 2 host first tokens and 52 on device. 1797586752 46ef4ce29c integrated exact on 20 compressed windows, including cache bytes and updates at 30720/262144/524288/1047552. Synthetic full attention times 8.58/18.05/23.92/35.37 µs/token. Trapezoidal approximation 194 s for the eight DSA layers on one million tokens. Try converting shared index rows into tiles once per multicast source. Earlier estimate bounds this at 1.65 µs per token in the million-token suffix. Estimate 0.30 h with tighter row screening and the aligned cutoff, measured against exact direct-reader results.

09:41 UTC. B1 layout 31 across L5/14/27/61 at 0/17/235/511 on 1797586824, bitwise down to the mixture coefficients. 131.72/131.85/132.10/132.44→125.43/125.17/124.13/124.70 µs. GDP jobs 1797586265→1797586808 layer 0/70 93.58/93.78→91.08/91.10 µs by delaying W2. Combined projected saving ~0.284 ms vs the depth 12 control. Estimate 0.05 h.

1797586840 standalone grouped E L5 T2048 exact. Column releases 0/1/2/3/5/6/7 4513/4995/4677/4495/4596/4548/4413 µs. Mask 7 (both projections, two transaction IDs) saves 100 µs. Try in L5/27 with partial panels and physical short bucket. Expected at most 45 ms saved per 32768 prompt, estimate 0.05 h.

09:42 UTC. B1 1797586867 6078df93b1 with depth 12 and dual sampling compared with 1797585869. All 44800 route IDs exact. At 4096/32768 forward 8.784/9.100 vs 8.881/9.202 ms, feedback 8.803/9.135 vs 8.915/9.257. 32K GDP time 92.22 µs per layer. Enable depth 12 for single-user GDP. The isolated GDP check explicitly assigns the requested depth for standalone controls. Batched depth remains 4. Estimate 0.03 h.

09:44 UTC. 1797586920, 0203fa296e 149 KiB with B16 decode resident and sliced prefill. CB audit passed, highest 749568 B. Exact repeat and per-stage logits. Cold T128/4096/32768 0.05991/0.67909/5.87085 s. Adopt 149 KiB and the paired, tiled B16 GDP path after 1797586289. Keep explicit 133 KiB and 69/101 checks and validate both default and explicit 149 KiB budgets of 1378400 B. Estimate 0.07 h. The 1.410 s DSA cost at 32K vs 55 ms FPU warrants a separate BF16 window study. Estimate 0.10 h.

## 1797586920-0203fa296e

FPU floors use useful matmul work. Synchronized stage timings include host waits absent from uninterrupted prompt measurements.

### Cold prompt 128

| Stage | Floor (s) | Measured (s) | Gap (s) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000000 | 0.000207 | +0.000207 | — |
| GDP | 0.000830 | 0.018260 | +0.017430 | 4.55% |
| DSA | 0.000134 | 0.003380 | +0.003246 | 3.97% |
| Dense | 0.000127 | 0.001947 | +0.001820 | 6.53% |
| MoE | 0.001335 | 0.044846 | +0.043512 | 2.98% |
| Head | 0.000003 | 0.000939 | +0.000936 | 0.28% |
| Unassigned difference | 0.000000 | -0.009666 | -0.009666 | — |
| Uninterrupted | 0.002429 | 0.059914 | +0.057485 | 4.05% |

### Cold prompt 4096

| Stage | Floor (s) | Measured (s) | Gap (s) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000000 | 0.003777 | +0.003777 | — |
| GDP | 0.026564 | 0.164648 | +0.138084 | 16.13% |
| DSA | 0.005683 | 0.112614 | +0.106932 | 5.05% |
| Dense | 0.004067 | 0.023513 | +0.019446 | 17.30% |
| MoE | 0.042706 | 0.411498 | +0.368793 | 10.38% |
| Head | 0.000003 | 0.000937 | +0.000934 | 0.28% |
| Unassigned difference | 0.000000 | -0.037898 | -0.037898 | — |
| Uninterrupted | 0.079022 | 0.679090 | +0.600068 | 11.64% |

### Cold prompt 32768

| Stage | Floor (s) | Measured (s) | Gap (s) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000000 | 0.031609 | +0.031609 | — |
| GDP | 0.212511 | 1.285211 | +1.072700 | 16.54% |
| DSA | 0.055148 | 1.409831 | +1.354683 | 3.91% |
| Dense | 0.032538 | 0.144355 | +0.111817 | 22.54% |
| MoE | 0.341645 | 3.289903 | +2.948258 | 10.38% |
| Head | 0.000003 | 0.000962 | +0.000959 | 0.28% |
| Unassigned difference | 0.000000 | -0.291023 | -0.291023 | — |
| Uninterrupted | 0.641845 | 5.870847 | +5.229003 | 10.93% |

09:45 UTC. 1797587001 at 64ff306bff. Gate input delivery 0/1/2/3 at L5 with layout 27 124.61/125.22/124.68/124.39 µs, L27 124.19/124.30/124.93/124.33. No measurable gain. Alternate layout 15 also flat. Reject. 1797587021 exact aligned cutoff and delayed multicast C786432/917504/1048064 28.38/30.76/33.22 µs per token, last point 0.71 µs saved.

Earlier CPU projections on reference hidden states estimated 0.000073 KL for the full BFP8_B head compared to BF16. Recheck the device head alone with corrected routing and precision. Earlier reductions bundled GDP or used a less accurate router. BF16 floor 786 µs, BFP8_B 418. Predicted gain from isolated B1 timings 389 µs, ~4%. Do not enable unless it passes short and long accuracy and serving controls. Estimate 0.12 h with BF16 and compact KV.

09:47 UTC. 1797587093, ca12c2cab1 exact all 18 finite and partial prompt checks. Shortcut finished in 602 µs but planner was 1584 vs 1610. L5/27 at 2048 rows 6793/6516→6809/6534, 128 rows 2005/1390→2009/1396. Retain previous defaults. Probe 24/48-tile releases of the input gather. Per block of 32 prompt rows, the 96-tile gather and matching HiFi4 math both have minima near 4.55 µs per worker. Perfect overlap over 64 blocks saves ≤291 µs per 2048 tokens assuming those rates. Two and four pieces trade reduced overlap against fewer barriers, with and without fetching ahead of the prior score write. Estimate 0.14 h.

09:48 UTC. 1797587147, 1194b7075f aligned four-way multicast 21.63/34.09 µs per token (524288/1048064). Keep the delayed 16-way candidate for full million-token timing pending the fused aligned-cutoff validation. Verify this in integrated windows against prior IDs and values. Estimate 0.05 h. For standard context, current selection consumes 1.08 µs/token at C16384 and 1.55 at C32384. Test two-processor exact final selection after 87647985 CPU keys, including 32768 ties. Target 0.5–0.8 µs or 130–210 ms at 32K. Estimate 0.20 h.

09:51 UTC. 1797587358 at 64b933eec9 combined 31 single-token readers, depth 12, W2 deferral and 149 KiB dispatch. Feedback 8.4980/8.8193 ms at 4096/32768, improving ~0.31 ms over 1797586867. At 4K the expert programs took 3.356 ms vs 3.590 in 1797585869 with the same routes. 1797587282 retaining wide residual mode 1 and 1797587293 GDP readout 3 separately had TP tail −1.07 and recurrence −3.24 µs. Bound further improvement on 32 blocks ~138 µs. Check combined, estimate 0.05 h.

T2048 MoE took ~6.8 ms, active expert work ~4.5 ms with ~2.78 ms physical weight floor on the repeated short positions. Estimate 0.12 h to remeasure the ceilings by suppressing one part at a time. Invalid outputs for probe timings only.

09:51 UTC. 1797587408 at 64b933eec9 matched standard-window cache bytes and results. 4096-row attention at prefixes 0/2048/12288/28672 measured 3.404/4.330/5.403/6.895 µs/token. Estimate 0.25 h to overlap activation reads and double the output panel, target 0.15–0.30 µs/token saved of ~2.0 (0.62 floor), details in tt/dsa/README.md.

09:52 UTC. 1797587358 matched all 44800 route entries. Adopt 31 (single-token reader placement mode, not reader count) and W2 deferral. GDP prompt helper test 128 rows with stateful writes. Estimate 0.10 h, predicted 130–250 µs per T2048 GDP block, details in tt/gdp/notes.md. Cross-check B16 against saved routes when all B1 defaults are in place.

09:54 UTC. 1797587442 at ea713c356b BFP8_B head only, B16 BF16 cache. Short from 0 and after 128 KL mean/p95 and top-1 .002324/.005184/98.76%, .001235/.004553/98.59%. 32768 .001828/.005323/98.76%, agent .001987/.008524/98.83%. Pass. Await compact KV. 1797587538 ffc2eccb7f all 30 comparisons passed. Splitting the gathered input into 4 parts lowered T2048 L5/27 from 6785/6519 to 6581/6306 µs vs 291 µs bound. Two parts saved 101/88 µs. At most 95 ms saved per 32768 prompt. Try in combination.

Trial independent sender links for alternating query owners (0.20 h, target 0.10–0.20 µs/token) and start first GDP activation read during the previous panel's last dot products (0.08 h, target 75–150 µs per T2048). Schedules and bounds in tt/dsa/README.md and tt/gdp/notes.md.

09:54 UTC. Four projection pieces in 1797587538 also improved 128 rows 1996/1385→1984/1376 µs and 513 3243/2806→3208/2758. Use by default. Retest W1 lookahead at 0, 1, 2 and 3 expert groups with these pieces. W1 spends ~5 µs gathering on top of ~10.5 waiting for math and weights under the 16.5 µs cadence. The next gather can hide at most 5 µs × 284 groups per lane if the other projection stays ahead. W2 presently spends 6.1 µs/group waiting for publication, issuing and waiting on peers. Standalone one-group gain 251 µs in 1797578332, seek 100–300 here. Estimate 0.13 h. W1 has a 24-group output ring. W2 releases the next latent after gathering all eight producers. The initial eight latent groups leave room for the longest three-group lag.

09:56 UTC. 1797587615 at 0210587ae0 used the device for first token sampling and B1 reader change, 128 in/out, B1 TTFT 71.3 ms, 119.64 tok/s, 112.97 including prefill. B16 TTFT 641.9 ms, 40.38/user, 550.16 aggregate (540.34 incl. prefill). Both 0/381 host decode steps. Host first token 1797587191 75.3/690.2 ms, 121.81/40.49 per user, 114.48/534.85 including prefill. Favor device for the normal launcher pending API, prefix replay and GPQA tests. Seeded RNG source changes on first sampling. 1797587725 9d8d10ddb3 selection on both processors exact with synthetic keys, 0.61/0.88 vs 1.08/1.55 µs at C16384/32384. Include all ties in follow-up.

1797587715 at 9d8d10ddb3 opt-in residual mode 2 failed layer 0. Normalization PCC 0.999999, update 0.828175, residual 0.107893. 2001 and 19423 changed bytes per rank. DST0..6 require seven FP32 tiles. The default half buffer holds four. Set full destination sync for that mode alone and rerun, estimate 0.07 h. Residual tail now 6.12 µs with mode 1, theoretical savings bounded by that. Leave mode 2 off unless it is bitwise exact and faster.

09:58 UTC. 1797587815 at 20b947917f column release modes 0/3/7 for T2048 6579/6686/6686 µs L5, 6306/6442/6433 L27 in the four-piece layer. Reject despite prior standalone savings. 1797587742 at 9d8d10ddb3 three replayed prompts of each size reached exact logits, T128 unions of 6676/6467/6480 (31.670 ms TTFT floor with BF16 head), T2048 11440/11450/11532. Mean T2048 per-layer tile count 881.7, of which 479.6 complete. A 32-row expert group reads 1.671 MB on one chip, physical floor 2.878 ms per layer. A single full-tile gather stream from each bank must fit within 9.8 µs for three lanes to hit that bandwidth.

Estimate 0.09 h to test B16 short GDP rows and late masking (target 6 µs per layer from B1 single-row result ×2). Also bound gains from extra B16 expert cache entries on 716800 saved route choices, estimate 0.05 h.

09:59 UTC. 1797587870 at 20b947917f single-user depth 12, mode 31 readers, W2 deferral, retention 1, readout 3. All 44800 routes matched 1797585869. Forward 8.3164/8.6444 ms and feedback 8.3453/8.6628 ms at 4096/32768, saving 153/157 µs vs 138 expected. Enable retention 1 and readout 3 for pipelined single-user GDP. Retention applies to all non-MoE single-user residuals. 1797587931 standard T384 prefix 32384 7.230 µs/token. Input/output isolated 1.096/0.996, attention 5.580. Trial 8-way key sharing. 32K bandwidth floor reduced from 1.024 µs to 0.128 per token if perfectly shared. Estimate 0.15 h, see tt/dsa/README.md.

10:00 UTC. B16 CPU replay of the four 1797582989 route tensors. Feedback C32768, default depth 13/17 (W2/W1) with horizon 64 predicts 131.498/129.385 reads per layer, or 11.9213 ms at peak. Depth 16/22 at horizons 64/96/128 gives 11.8207/11.4763/11.4140 ms. C4096 11.8246→11.3096 ms at 128. W1 gate workers also keep 192 activation tiles per eight users so cap those at depth 18. Estimate 0.16 h and 0.25–0.5 ms target. No changes to read order, accumulation or credit count. Keep the readout-mode assertion independently active by setting mode 3 on overlapping Model instances only.

10:01 UTC. Add optional independent state and history comparisons in the teacher test. 1M CPU probe recomputes GDP alone from the layer 21 FP32 checkpoint and tokens for the first layer. Estimate 0.2 h code and ~1.3 h CPU recovery at low priority. Confirm one 32768-token checkpoint first.

10:02 UTC. 1797587945 on 5651ff8f66 BFP8_B vocabulary only, B1 compact KV. Short .002872/.005422/98.55%, after 128 .000950/.004314/99.15%, 32K .002310/.006786/99.17%, agent .001952/.007579/99.22%. All pass against fp32 on this corpus. Select provisionally for HTTP validation. Preserve the whole vocabulary and record the head format in the sweep itself, with earlier records retaining their BF16 cost. First token assertions across 16 lengths, solo/batched and greedy/seeded comparisons, estimate 0.09 h. 1797588042 GDP helper 2397/2394/2475/2402 µs, all exact, no gain worth adopting.

10:04 UTC. 1797588161 at bdfca05339, all 15 aligned compressed-window checks passed with exact cache contents, update and residual. Prefix 30720/917504/1047552 at 1024 rows took 8.569/31.683/34.364 µs/token. Use ordered score bits, local repair on four heads, screening and aligned cutoff on long tables. Multicast beyond 32768 pages. Measure a cold 1048576-token prefill, expected 330–380 s vs 27.7266 s FPU floor (7.4041 s for indexer scores). Estimate 0.14 h. Record progress every 16384 tokens and finite last logits, no 1M fp32 claim until the CPU reference completes. The long-run gate was met earlier at the specified batch and context.

1797588100 6bfd8fb30a W1 lag 0/1/2/3 identical with CB audit. L5 T2048 6580/6565/6558/6563 µs and L27 6306/6296/6307/6291. Reject given ≤22 µs measured vs 100–300 estimated. 1797588081 exact two sender links at 2027/2048/16384/32384. Next try combining the coarse scatter and next histogram in this schedule (estimate 0.13 h). Timing bound and CPU checks in tt/dsa/README.md.

10:04 UTC. 1797588209 at cc2177e7a6 confirms full FP32 destination sync fixes retention 2, all checks exact. L0/L70 90.212/90.152 µs, slower than retention 1. Retain mode 1. 1797588221 at the same commit standalone T2048 full 4504 µs. Omitting weights 4374, gather 4485, math 4499, all three 2742. W2 scatter omission 4382, activation 4535. No isolated improvement on any of those arithmetic paths can give the ~1 ms sought at this point. Target the serial projection and plan instead. 1797588100, T2048, first router panel 275 µs, all W1 projection writes through 1155, planner 1394. Halve the 224-row gate publication interval to 112 or reduce to 168. The first 112 rows and their routes could advance ~105 µs with similar gains available at the tail. Estimate 0.16 h. Require exact outputs with partial panels including two final publications on the last tile.

10:06 UTC. 1797588249 cc2177e7a6 active GDP readout rows at B16 exact. 152.699/153.044→145.424/146.802 µs on L0/L70, mode 3 146.229/147.046. Select mode 1 only for B16 with overlapped GDP, expect ~0.21 ms. 1797588273 at 6c330805b7 prompt parallel selection and projection prefetch passed, T384 at prefixes 0/2048/16384/32384 2.132/3.983/5.190/6.536 vs 2.181/4.339/5.723/7.230 µs/token. Larger output panel unchanged within 0.01. 1797588289 shared keys unchanged, drop. Verify in T4096 windows with two sender links. Separately try shared input tiling (~0.1–0.2 µs/token, 0.2 h). 1797588307 T2048 GDP 2410/2351/2392 µs vs 2397 control. Best cadence 121 µs W1 vs scan 123. Test grouped gate with first activation preload and shorter waves, estimate 0.07 h, aiming for 20 µs per 128 rows on scan if not limited by W1.

10:07 UTC. 1797588331 ae91e3b229 B16 per-role cache expansion. 27/27 exact and passed static allocation checks. Peak 746880 B. L5/27/61, baseline 612/568/575 µs, depth level 2 horizon 64 599/563/562 µs, horizon 96 597/559/577, horizon 128 600/563/613. The CPU replay of 1797582989 feedback C32768 at horizon 96 predicts 127.25/125.51/123.89 reads for depths 16/18/22 vs 129.64/129.23/129.05 at 64. An oracle evicting the furthest future use among slots older than the three-entry credit ring gives 125.28/123.45/120.91, ~0.20 ms more saved at most before slot-management costs. Evaluate level 2 horizon 96 through complete B16 traces. First keep the previous BF16 vocabulary for bitwise checks including mode 1 GDP. Then measure BFP8_B at both batches and re-record routes. Estimate 0.10 h.

10:07 UTC. GDP scan estimate 0.12 h. Group two row updates, and apply SFPU reciprocal square root only to the statistic faces that reach the column broadcast. Each 128-row scan interval costs ~123 µs, just above ~121 µs on W1. Up to 50–150 µs improvement if the scan is limiting. Compare each change independently and combined to the same fixed 128-row replays.

10:08 UTC. 1797588378 ae91e3b229 BFP8_B head, device prefill, 16-user HTTP check passed all exact first tokens at 31/32/33/65/129/183/193/240/257/301/330/369/400/411/445/469. Greedy continuation, solo vs batch and seeded repeats passed. Host decode 46/541 (8.50%, parameter probes), resident 465/541. Keep the quicker head subject to latest served timing. The 1M prompt job is now running. B1 DSA 32K compare unfiltered dual vs TP4 filtering with all cache bytes checked, estimate 0.06 h. Previous 161.4 µs with filtering on the much larger compressed table, current standard geometry ~157 µs per layer. Bound indexer memory 16.38 µs for 32768×256 B, 4.10 µs when sharded.

10:10 UTC. Million prefix run 1797588487 through 131072 in 34.037 s. First 16384 tokens 2.907 s, latest interval 5.301 s. Assuming ~135 µs/token non-DSA, the latest interval implies 23.6 µs/token per attention layer, higher than early synthetic tests. Check L48/64, where CPU probes at 32768 keys per shard give some nonpositive cutoffs that prevent early row rejection. Estimate 0.10 h. B16 independent trial of overlapping recurrence gates for two users per worker. Moving 1.57 MB into the W1 interval adds 3.07 µs of DRAM floor, may hide 4–6 µs of decay. Target 2–5 µs per GDP layer, estimated 0.12 h.

10:11 UTC. 1797588221 T2048 joint suppression of weights and gathers reduced 4504 to 3976 µs. Try removing the eight-peer read part of the W1 gather without changing any math or waiting protocol. At 49152 bytes × 284 groups, 43.2 GB/s gives 323 µs of receiver-port traffic. Each W2 producer could multicast the same 6144-byte input to eight destinations in 40 µs total at the same per-link rate, saving seven reads per producer, ~283 µs even if all recipients are ready. Compare direct unicast writes on unchanged placement, eight-worker vertical multicast at three locations, and matched pull controls. Producer releases are fenced after data. Receiving W1 output g guarantees every W1 consumed latent slot g before its reuse. Estimate 0.24 h to test standalone. Only integrate if faster.

10:13 UTC. 1797588487, 491520 tokens in 240.427 s. Last 16384 took ~15 s, 7–8× slower than expected from L5 synthetic at the same positions after accounting for other layers. The 950 s watchdog may be reached at this rate. Reproduce promptly at prefix 262144. Save the real projected queries, normalized index keys and attention outputs at all eight layers, plus rank-zero compressed KV gathered in chronological order. Estimate 0.16 h. The non-timed capture uses committed .work output only and a separate window exactly 512 tokens long.

10:17 UTC. Through 704512 in 454.59 s, latest 16K 18.64 s. Host score replay found 93/88% of blocks surviving a very loose minimum over shard cutoffs at L48/64, vs 16/18% at a shared threshold. Test merging 2048-bin histograms every time the six shards update cutoffs. Four 48 KiB reads at 43.2 GB/s per reducer ≈4.55 µs/checkpoint group. Keep 96-candidate repair allowance and check against full selection. Target ≥20 µs/token per DSA in the last half, estimate 0.35 h. See tt/dsa/README.md for CPU evidence.

10:19 UTC. 1797587615 reduced 128-in latency from 76.95 to 71.33 ms at B1, and reached 550.16 aggregate tokens/s at B16, sampling 52/52 first tokens and 381/381 decode steps on device. Make this the default when compatible (stand-in, optional device penalties and page audit retain their existing path). Re-time under BFP8_B with identical prompts. Explicit seeded host policy and opt-outs remain available. CPU argument/metrics/dispatch checks 34/34 passed. 1797588378 15/16 greedy continuations agreed with the old BF16 build, first difference at token index 10 of the 32-token prompt, all first tokens correct. Same-build greedy results were invariant. Estimate 0.1 h.

10:21 UTC. T2048 expert release 1.30 µs × 284 groups per lane on W1 at 1797578363. Each worker waits for eight remote atomic increments to complete, but every destination already waits for its private count on that source before pulling the payload. A final drain suffices. Also try posted increments when each credit has exactly one consumer, and recipients consume all credits before exit. Bound 369 µs, expect 50–150 µs if hidden by W2 stalls. Estimate 0.13 h. Keep this separate from multicast placement and projection trials.

10:23 UTC. Estimate 0.12 h for B1 local filter and row-prefix device comparisons. Reduce 192 scalar NoC operations per index worker to ~34 by factoring 64 peers into eight rows and eight columns. Combined target ~8–14 µs per layer, ~64–112 µs per B1 step at 32K. 6.87M host scores, 132 cases, all ordered IDs agree. Also recorded TTFT checkpoints and planned admission trial. In 1797585963 B16 T32768 wall 99.14 s, 92.81 s from 16 times single-request prefill, 4.76 s predicted decode plus 1.47 s. First client waited 90.92 s after first token vs last 2.51 s. For 4 decodes every two prompt chunks, expect 6.04 vs 2.70 tok/s/user and mean completion 74.23 vs 98.14 s at cost of 3.02 s wall on the same workload. Estimate 0.18 h including CPU scheduler modeling. Preserve concurrency and measure aggregate.

10:25 UTC. The initial 1M trial 1797588487 at d4abe0283d crossed the 950 s job watchdog at 10:23:57. Last logged progress 1032192 tokens in 867.95 s after ~64 s of loading and trace capture. Exit -9 at 10:24:21 with automatic reset. No full timing or output credited. At 131072-token intervals through 917504, elapsed differences 34.04/50.26/77.32/105.87/130.82/148.37/164.59 s vs incremental FPU floors 2.656/2.887/3.119/3.350/3.582/3.813/4.044 s. Last complete 16384-token interval 23.82 s vs 0.544 s floor, 2.28%. Next trial allow 2000 s for one run including initialization, same stall protection. Full prompt FPU floor 27.7266 s.

Admission trial. Added opt-in --interleave PREFILL DECODE to forward existing plugin controls. CPU tests 35/35 including malformed steps. 2/4 estimated 6.04 tok/s/user at 16×32K and 1/4 estimated 10.58 vs 2.70, with longer elapsed (2/4 +3 s, 1/4 +9 s). Measure both on the same checkpoint as default before selecting.

10:26 UTC. B1 expert DRAM approach. 1797587870 at 4096 MoE took 3.355 ms vs 2.291 floor or 38 µs gap per layer. Each reader blocks between ten expert stripes from the same bank. Each of the nine intermediate waits can expose some of the ~0.6–1.0 µs transfer time for 26 or 35 KiB through a single NoC port. Reuse the existing ten-stripe allocation, issue 2–4 expert requests ahead on separate transaction IDs and publish each one in order. Compare 4352 and 8704 byte packets. Estimate 0.14 h, goal 3–6 µs per layer (84–168 µs/step) if not masked by shared output. Include independent W1/W2 controls, verify exact logits on subsequent trajectories for promising schedules.

10:27 UTC. Automatic reset complete, next job started at 10:26:05. 1797589565 on e8fb79fba3 passed CB audit, FP32 and exact output comparisons. Gate panel 224→168→112 at 2048 rows saved 38/34 µs per layer (L5 6584/6563/6546, L27 6320/6295/6286). T513 3202/3177/3152 and 2755/2736/2709. T128 1986/1986/1991 and 1378/1383/1378. Default to 112 for large prompts, retain 224 for T128. Expect ~16 ms per T32768. Verify T512 and repeat the other two production buckets, estimated 0.04 h. 56-row panels cannot represent 2048 rows on four 5-field semaphores and would duplicate more arrivals for a projected ≤18 µs/layer (~8 ms at 32K). 1797589617 isolated L23 C32768 state/history/update relative errors 0.003067/0.001884/0.005693. Add matched multi-file replay for the 262144 key recordings, estimated 0.07 h. Repeat both cutoff calculations with identical shuffled pages per capture.

10:28 UTC. 1797589627, e4496b3e09 with parallel selection, two fabric senders and projection prefetch at T4096. All updates and residuals exactly matched. At prefixes 0/2048/12288/28672 cost in µs/token 2.999/3.803/4.734/6.011 vs 3.404/4.330/5.403/6.895 in 1797587408. Enable these three changes for table capacities from 32768 to below 262144. Interpolate over T32768 to estimate 179 ms saved, 13.3 ms at 4096. Compare adapter timing, stage profiles and suffixes at T128/512/2048. Estimated 0.09 h.

10:29 UTC. B16 1797589666 at e4496b3e09, matched all 716800 expert IDs across both contexts and both paths to 1797582989. On BF16 head, GDP readout mode 1 and expert cache level 2 horizon 96, forward 20.3816/21.3496 ms at 4K/32K, sampled 24.5724/25.5042 ms (64.583/64.778%). Savings 780/763 µs from 1797586508 including GDP and expert changes. Enable these larger caches only for 16 slots. Use the prior lookback of 64 at eight slots. Also check six recurrent-state checkpoints for layer 23 after 32768/262144/524288/1046528/1048064/1048576, estimated 0.05 h. CPU reference run for that isolated layer took 1955.71 s.

10:30 UTC. 1797589769 GDP 2048 all exact, modes 1799878557691/2899390185467/3998901813243 at 2369.2/2316.0/2324.0 µs vs about 2397. At T32768, saving 81 µs × 512 = 41.5 ms. Verify gain with other prompt changes. 1797589804 L5 pos32768 unfiltered vs TP-filtered 162.87→156.39 µs. Await single-rank prefix variant and compare below 32K too.

Planner profiling, estimate 0.13 h. L5 T2048 router in 1797589565 receives first 112 ready scores at ~240 µs, finishes plan at ~1360 µs. Last projection ends ~1130 µs, bounding exposed latency by 230 µs if computation and handshakes afterward are unchanged. 20480 IDs, ~74 cycles per ID between these two events. If 10 inner-loop cycles/ID could be removed the planner would save 152 µs. Instrument all six stages, then unroll and encode halfword offsets in the per-expert state table. Verify all published fields bitwise.

10:32 UTC. 1797589819 L48 isolated synthetic 131072/524288/1048064 prefill 11.96/22.30/32.83 µs/token, matched full selection. 1797589878 d82583cfaf failed standalone relative error check on opt-in latent multicast mode 2 (1.31403 vs limit 0.02). Baseline/unicast mode 1 both 0.002045 and 2249/2247 µs at T513. The W2 argument list sorted to find multicast corners doubles as a W1 read list in original bank order. Sorting changes activation positions and allows W2 to wait on the wrong counter for a given W1. Keep original order and compute endpoints once on W2 without moving any bank or signal. Recheck all modes, estimate 0.07 h. No release configuration uses the failed path.

10:33 UTC. GDP 1797589769 W1 cadence 117.87 µs vs 91.02 FPU, scan 7.95+106.30 at 2899390185467 with TP tail 61 µs. Prefer this column-only mode, validate 128 and 512 partial and empty windows before enabling. Estimate 0.06 h. Also run all accuracy windows with GPQA geometry (16 users, 73728 context, 589312 requested tokens plus 512 physical guards for BF16). Include packed trace headroom of 96 MB. Estimated 0.08 h. No expert or attention approximation trade made here.

10:34 UTC. Capture job 1797589892 repeated the first 262144 tokens in 84.179 s vs 84.296 in 1797588487. Isolated synchronized full DSA programs on the next 512 rows (including dispatch and projections) measured 62.04/40.92/39.58/42.71/40.04/54.02/39.92/47.21 µs/token for L5/12/21/30/39/48/57/64 respectively. Saved all eight captures with index and KV rows in actual page order restored to chronological order. Compare the two selection paths on each. GDP projection trial bit 42, next K0/K1 panel preparation upfront to overlap output write, maximum 136.5 µs and target 70–110 µs for 2048. See tt/gdp/notes.md for dependency analysis, estimate 0.08 h.

Router quotient bound. B1 previously about 17 µs for selecting ten of 512 and calculating probabilities. The 10×23 restoring division iterations at about 8–12 instructions per bit would cost 1.36–2.04 µs at one clock per instruction, 38–57 µs per step. Amortize one reciprocal across the ten scores with integer correction for exact equality. Estimate 0.14 h including host differential and B1 timing. No active precision change.

10:35 UTC. 1797590044 global cutoff at L48 across heterogeneous synthetic key regions, 23.35/38.93/71.81 µs/token at 262144/524288/1048064, exact selected rows. Captured 64-query CPU checks over all 8 layers (134.18M scores) preserved all IDs and reduced examined tiles from 3.24M to 1.29M. Await matched timings. The CPU reciprocal test reference/check_quotient.cpp verified 335544320 remainders across every one of 83886080 reachable nonzero denominators, including zero, half and highest remainders. Compare schedule 7 and 2097159. Retain original restoring division unless faster.

10:37 UTC. HTTP 1797590112 f98efb14b5 plugin e57671b, BFP8_B head and deeper B16 expert reuse. Three repetitions each of 128 in/128 out. One user 69.664 ms TTFT, 7.8325 ms/token (5.2563 ms loaded-weight floor, 67.11%), 127.673 tok/s, 120.235 including prompt. COMPLETE at 67.88% of 188.095 tok/s and 0.820× 84.993 ms TTFT tier baselines. This targeted sweep did not capture route unions, TTFT floor interval 10.50–56.38 ms. At 16 users mean TTFT 616.82 ms, 41.979 tok/s/user and 574.92 aggregate (561.28 with prompt). Both 0/381 host decode steps, all 3 and 48 first tokens on device. No preemptions or recompute. Gains vs 1797587615 +8.03/+1.60 tok/s/user and −1.67/−25.1 ms TTFT. Retain BFP8_B. Recheck all 512-row windows in the larger 73728-token serving context.

10:39 UTC. 1797590239 on c8bd152c42 L5 T128 modes 0/1/2/3 passed at 1986/1993/1988/1994 µs. Mode 7 passed the first output check but stopped logging at 10:37:42 in the trace timing section. Found the Blackhole-specific implementation of noc_fast_atomic_increment in tt_metal/hw/inc/internal/tt-1xx/blackhole/noc_nonblocking_api.h explicitly forces posted=false to prevent a hardware deadlock. That removed the distinction in transfer type between modes 3 and 7 but the latter omitted the final atomic drain. Drop the unsupported posted variant. Assert a final acknowledgment barrier for every tested mode. Recheck each of the two independently deferred handoffs and the combination on all target sizes and both layers. Leave production unchanged. Estimate 0.07 h.

10:40 UTC. CPU test invocation from the checkout root initially included the separate SWE script as a module, which could not resolve swe_images. Reran 87/87 CPU adapter/serving/dispatch/generator tests with device imports blocked in python_env, and 7/7 eval/test_swe_images.py with the isolated SWE interpreter. The watchdog triggered at 10:40:22 on 1797590239 after 160 s of inactivity. This was the experimental posted mode.

Earlier global histogram checkpoints, estimate 0.10 h. Move updates at 8192/32768/131072 to 6144/18432/61440 keys per shard. With synthetic page repetition to 524288, overflowing local lists drop 187→83, full sorts 26→13. About 30 µs/token exposed by fourth-checkpoint skew at 1M. Keep original K=2048, scoring tolerance, repair and TP topology. Compare bytes and profile under both schedules. See tt/dsa/README.md for host stress counts.

10:42 UTC. 1797590239 exit -9, reset initiated at 10:40:32. Updated the README to match the 149 KiB configuration ring and selected vocabulary format. On the L1-only prompt projection, the unused input DRAM accessor produced 6 compiler warnings in 1797590112. Construct it only on the two branches using it. Estimate 0.03 h, no intended timing change. Run subsequent compiled prefill checks with the same thresholds.

10:43 UTC. Board resumed cleanly at 10:42:16. 1797590536 at 22dc2ed73e all 15 fused attention checks including KV bytes passed. B1 C32768 dual/filter/prefix 162.435/152.618/148.496 µs, C4096 123.999/123.056/119.740 µs, C2048 113.865/114.102/108.931. Differences under 0.7 µs at 0 and 511. Project −111.5 µs at C32768 and −34.1 at C4096. Check exact ties, the cutoff boundary and user capacities 65536/73728/131072 before adopting for long tables, estimate 0.07 h. 1797590552 on 0caf13bace M384 short prefill fast scatter 1.932/2.527/3.619/5.167 µs/token at 0/2027/16384/32384 vs 2.201/2.631/7.030/5.102 in 1797588081 with a likely outlier at 16384. Exact selected indices and heads. Test in 4096-row windows before adopting, estimate 0.04 h.

10:46 UTC. 1797590599 shared strips gave 2.230/4.135/5.277/6.568 vs 2.132/3.983/5.190/6.536 µs/token. Drop. 1797590576 single-user L5/27/61 position 17/235 exact controls, mean µs for schedule 7 baseline 124.493, W1 ahead one 120.506, W2 ahead one 123.829, both 124.154, two-deep 127.006, three-deep 129.711, eight tiles 124.512, eight tiles W1 ahead one 120.260, W2 125.242, both 123.838, deeper 126.18. Prefer 1114119. Expect −118 µs/step plus −112 from index selection, benchmark together on fixed trajectories with actual sampled head, estimate 0.06 h.

1797590650 B16-capacity prefill 128/4096/32768 trials 62.30+60.33 ms, 0.65225+0.66632 s, 5.6396+5.6190 s. At 32K synchronized experts 3.188, GDP 1.284, DSA 1.260, wide 0.141, embedding 0.031 s. Incremental 128/512/2048 rows after 4096 take 65.3/124.3/339.6 ms, after 32768 take 79.0/166.1/493.7 ms. The primary remaining short-prompt target is expert prefill.

10:47 UTC. 1797590615 streamed routing 224→112, pairs at 128 1987/1990 and 1379/1378, at 512 3064/3015 and 2625/2572, at 2048 6588/6547 and 6312/6276. Keep 112 from T512. Revisit 1797577408 with streamed tails and four concurrent projection pieces. Earlier projected max gain 220 µs was hidden by projection time. L5 T2048 lane 0 W2 finish at 5185 vs weighted output at 5909 now, 0.07 h estimate. Long attention adaptive compaction upper bound 1.23 µs/token L5 at 262144, average 0.20. Test L5 only first, estimate 0.04 h. Host byte equality and distributions in tt/dsa/README.md.

10:49 UTC. 1797590741 at 3e53171bcc B16 4096 and 32768 forward 19.9569/20.8459 ms at 51.949/52.455%, sampled 24.1555/25.2962 ms at 64.055/64.230%. BF16 head reference 24.5724/25.5042, sampled paths diverge in routes as expected with head precision change. 1797590837 GDP layer 23 isolated fp32 carry at 1M relative L2 0.003272 max head 0.004153, history 0.002017, update 0.006124. No drift in the six checkpoints.

1797590865 planner 0/1/2 at 512 rows L5 3020/3013/3004 L27 2579/2573/2567, 2048 rows L5 6545/6547/6542 L27 6279/6274/6268. Earlier release hid most of the build phase. Adopt 2 subject to 128/513 validation. Attempt positive-domain tanh for prompt routed and shared activation, estimate 0.16 h. Matmul consumes at least 4.55 µs for 96 products per W1 worker per group. 1797590865 observed 10.56 µs waiting for its output at lane 2. Simplify tanh(x)² for finite inputs by clamping x/16 into [0,16] before the existing range reduction (tanh(16) rounds to 1 in FP32), eliminating sign, saturation and infinity handling from the reduction. At 128 vectors/group and ~10 instructions saved, expect ≤0.95 µs/group or 269 µs per layer before overlap, require byte-identical output.

10:50 UTC. 1797590902 at 78b6a7eb7c L64 synthetic 131072/524288/1048064 index readback 12.807/31.131/43.045 µs per token. 1797590962 at the same commit corrected the multicast ordering defect (T2048 relative 0.002045). T513 lead 2 pull/unicast/3 multicast placements 2248/2250/3324/2562/2875 µs. T2048 4458/4539/6315/5028/5603. Placement controls without data pushes on the new grids 6314/5074/5552, so layout costs outweigh the savings. Drop all.

Preemption probe estimate 0.12 h, duration 2–5 minutes on the board. Force two staggered admissions into 1024 slots, with recurrent snapshots. Require a genuine preemption, cache restore, deterministic rerun, exact generated token histories and the correct host/device split. Separately check selected-ID scores against ordinary top logprob controls. Selected-ID support in the plugin is uncertain, while the standard probes used only top-N. The independent latter job keeps errors distinct. See serving/notes.md.

10:52 UTC. 1797591047 at 0bc0e55df1 on eight real 262144-key captures retained all IDs, cache and attention output, with index readback on. Global cutoff mean 43.976→19.840 µs/token. Layers 5/12/21/30/39/48/57/64 before 60.26/40.21/36.96/38.72/38.10/52.05/38.91/46.61, after 30.90/17.89/19.46/17.46/19.15/19.05/17.51/17.30. Apply to 262144+ tables, expect −193 µs/token at a 262144 prefix. 1797591029 GDP windows exact at T128/512 incl. partial and empty. Full 512 908.214→889.910 µs. Use 2899390185467 throughout. T2048 1797591097 extra upfront preparation 2324/2320/2361 vs 2316 prior, drop.

Plan 0.20 h. Currently all 40 gate and latent input streams read on NoC1 from 16 tilers (503 MB, 728 µs floor at 43.2 GB/s per source, >1100 µs observed for T2048). Move 16 gate readers to NoC0 after projection weights load, using the other RISC for top-k. Keep the network used for the main expert weights and activations unchanged. Floor becomes 437 µs for the remaining 24 streams, expect 100–200 µs savings including synchronization and gate selection. Each gate slice still has all 16 output writes acknowledged before any consumer uses it.

10:54 UTC. 1797591135 L48 heterogeneous synthetic keys with original screening 37.56/73.31/134.26 µs/token vs 23.35/38.93/71.81 global at prefixes 262144/524288/1048064, exact. 1797591198 schedule 7→2097159, L5 126.955→122.792 µs, L27 125.277→123.757, L61 125.001→123.197. Exact probability calculation by one reciprocal worth about 70 µs/step in this run. Combine with 1114119 (schedule 3211271).

Estimate 0.16 h on staged KV. 128 KiB reserved on each of 96 workers, enough to stage 12288 keys and values per rank once in 0.064 µs/token. At 1.2 µs/token per query spent gathering 2048 keys and values with 1.024 µs/token bandwidth minimum, offloading at least half the reads to the mesh could save 0.3–0.5 µs/token in short contexts. Cross-check selected rows and head values on a range including both sides of the 2048-key boundary. No change to released table layout during the test.

10:55 UTC. At ~17 µs unoptimized gate-to-IDs and ~2 µs benefit from the common denominator, estimate 512 scalar steps with 3 issue cycles for the loop and minimum reload per step, roughly 1.1 µs. Also remove bounds and address computation from the shifts of the 10-element sorted array. Keep strict replacement to preserve lower-ID tie priority. Aim 1–2 µs per layer on top of schedule 3211271, 0.10 h estimate.

10:56 UTC. 1797591213 at 0d2945f264, 73728 context B16 and 589824 physical KV slots, BF16. Captured through B16 with 916047872 bytes free per chip. Short/after-128/long/agent aggregate KL mean 0.002324/0.001235/0.001828/0.001987, p95 0.005184/0.004553/0.005323/0.008524, top1 98.76/98.59/98.76/98.83%, identical to 1797587442. 32K prefill 5.570 s, agent 5.963. The descriptive 32896–33023 subwindow (98 scored) has mean/p95/top1 0.003529/0.011592/95.92%, higher error than its full evaluation window. Agent 33792–33919 (109 scored) p95 0.010734. Compare the lossless MXFP4 weight layout including per-slice errors, estimate 0.25 h with conversion. Queue a short GPQA checkpoint under this geometry, estimate 0.26 h.

10:58 UTC. 1797591330 W1/W2 notification drains, modes 0/1/2/3 at T2048 L5 6539/6552/6541/6552 L27 6278/6287/6279/6280 µs, all exact. No improvement, keep both acknowledgements synchronous. 1797591404 B1 prefix ties C32768 pass. GDP 1797591415 38-core variants 2341/2395/2365 µs vs 2316, drop. New short-attention half-height unpacker probe, estimate 0.14 h. At T384 97 µs in score and up to 97 in QK/PV could be saved by unpacking the 16 useful rows only. Keep dense path unchanged.

B16 expert queues, 0.17 h estimate. In 1797588331 L61 with depth 2 configuration, first two-row W2 packet finishes at 224 µs vs 153 µs on gate W1, last 534 vs 458. Use more of the W2 L1 for lookahead, bound 76 µs if W2 met W1. At 1797590741 actual 32K feedback, W2 credits 2/3/4/5/6/8/10 in 16 slots imply 127.60/128.41/129.48/130.85/132.42/136.43/141.28 stripe loads at horizon 96 per layer. Price for six vs three is 6.55 µs at peak. Reducing W1 lookahead to two costs no bandwidth and could help W2. Test both.

10:59 UTC. 1797591447 with direct short-table scatter exact in 4096-row groups. 2.995/3.773/4.552/5.721 vs 2.999/3.803/4.734/6.011 µs/token at 0/2048/12288/28672. Enable for 32768–262143 with the existing dual sender. Estimate 42 ms benefit at 32K.

10:59 UTC. 1797591487 with the BFP8_B head and standard table, B1 C4096 7.9487 ms (66.720%), sampled 7.9745 ms (66.505%). C32768 8.2690 ms (65.523%), sampled 8.2940 ms (65.325%). Savings 371 and 369 µs sampled. The denominator also dropped 369 µs as the head reads fewer bytes. At 32768 measured vs floor GDP 2739 vs 1943 µs, DSA 1258 vs 472, dense 368 vs 295 and experts 3354 vs 2291. Profile B1 with and without prefetch and reciprocal, estimate 0.04 h, to determine the largest remaining serial wait.

11:01 UTC. 1797591547 current fused prompt with a primary lane that handles one extra group every K rounds. K=disabled/5/7/9/12 T2048 L5 6551/6489/6522/6540/6537, L27 6282/6239/6261/6261/6262. T512 L5 3011/3031/2986/2970/2986, L27 2571/2571/2559/2561/2564. All exact. Select K=5 at 2048, K=9 at 512, original equal allocation elsewhere. Aim ~23 ms at 32K. For GDP W1, drop intermediate DRAM traffic ~45 MB/chip/layer except for the final history. Potential 5–10 µs × 16 panels at T2048, 0.25 h estimate. Evaluate 4096-row chunk storage and routing efficiency before further prefill design, estimate 0.12 h.

11:03 UTC. 1797591616 on real 262144-key captures, global vs earlier spacing 20.13→21.77 µs/token. L5 32.30→49.65. 1797591659 adaptive fallback at earlier spacing L5 43.53→40.33. Both retained original ordering. Keep default spacing, reconsider fallback at that spacing only. At 1048064 synthetic L48, 30.4 of 47.36 µs scan waiting for cutoff, probe 4-reader groups and delayed multicast with global cutoff. At most 2.5–9 µs/token extra DRAM cost. Estimate 0.07 h. B16 1797591675 concurrent GDP gates exact L0/L70, 143.320/143.492 vs 145.424/146.802 µs, adopt on overlap only with separate test switch. 1797591739 full GDP 128 and 512 exact 468.7→454.6 and 916.2→902.1 µs with current 2899390185467 configuration.

1797591692 positive-only activation all 18 exact, including L61. At T2048 L5/27/61 time 6546/6287/6370→6533/6267/6358, but L27 T513 2705→2749. Small isolated benefit. Keep standard signed tanh to avoid assuming finite inputs. Planner 2 passed all buckets. Adopt for T512 and above.

Real 512-token fp32 route sets repeated to compare group occupancy, 28 layers at 32K and short. M32 groups per 2048 rows under 512/1024/2048/4096/8192 buckets 1637.6/1068.4/824.1/714.0/664.1 and 1665.7/1077.7/827.2/715.6/664.0. Raising the physical maximum 2048→4096 saves 110–112 groups, 360 µs of weight time at peak or ~585 µs extrapolated from the grouped kernel. Potential 0.26 s at 32K. Need new gate barriers, latent storage, L1 limits, fabric counts and final residual checks. Estimate 1.1 h development and 0.3 h device tests, preserving 2048 as the scheduler choice pending full qualification.

11:05 UTC. Defect 1797591760 at a9f6fbc337. Forced preemption occurred once in all six mixed, greedy and seeded trials at B2 with 1024 KV, four snapshot slots and a 512-row scheduler. First deviation from cold on preempted row zero at generated token 175 in both greedy and both mixed repeats. Seeded and uninterrupted rows match. Resume at [352,513) restored 31 prompt plus 130 generated tokens with prompt math, 45 tokens before the mismatch. Test the original prompt boundary from the plugin and replay generated suffixes with the same decode trace that built the initial state, estimate 0.24 h and ~1.04 s overhead for 130 forced rows here. Zero additional work when no preemption occurs. Keep the existing rejection checks unchanged.

11:07 UTC. Experimental gate network split 1797591908 stalled at T128 mode 1 after the mode 0 control passed. The shared projection had 16 workers. The gate input reader computed its tiler and signal offsets using 32. Incorrect recipients cannot acknowledge or reach the ready count. Provide the shared worker count to the reader, keeping the projection weight count at one column for non-shared workers. The paired column count only applies to the shared FFN. Estimate 0.09 h to recheck after watchdog recovery. Default remains the original single-network layout.
