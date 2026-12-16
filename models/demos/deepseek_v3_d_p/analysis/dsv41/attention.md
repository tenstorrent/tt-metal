# What limits sparse attention on the Galaxy?

Packed score grows with the key range, even after the keys have arrived. Sparse SDPA instead gathers up to 512 compressed rows per query regardless of history length. **Changing TP can multiply those gathers** while leaving index scoring on the original whole-row owners. These mechanisms have different evidence and scaling risks.

## Matched calls

All sources below are at DJ snapshot `554541d6bae`. Paths under `models/demos/deepseek_v41_flash_d_p` use `tt/` or [ledger results](https://github.com/tenstorrent/tt-metal/tree/554541d6bae/models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/results). Kernel paths start at `ttnn/ttnn/bringup/ds41`. See [profile provenance](residuals.md) for WD.4 revisions, chip selection and aggregation. Use the ordinary steady 4×2048 keys in RA.1 and RA.3 rows, average field 6 (ms) over calls ending in the indicated op name, excluding L0–1 window-only calls. These are device intervals on one chip, with 18 sparse and three score calls per chunk. Repeats predate the SP.2 and IX probes.

Microseconds per call, rounded. DJ uses the specific op formulas in `RA.1_roofline.py` with 110 cores. The broader indexer group in its report includes other work. FPU and DRAM here use [ops.py](ops.py) on the late chip at 120 cores. Percentages divide those partial times by RA.1. Max gives the local roofline. Neither packed call has internal fabric demand under the pre-gather assumption.

| Op | Prefix | DJ | FPU | DRAM | RA.1 | RA.3 | RA.1 above DJ | Scenario off / on |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sparse_sdpa | 131072 | 150 | 65 (12%) | 68 (13%) | 530 | 531 | 380 | 568 / 441 |
| sparse_sdpa | 1024000 | 150 | 65 (13%) | 68 (14%) | 501 | 491 | 351 | 568 / 544 |
| ring_indexer_score | 131072 | 226 | 210 (26%) | 85 (10%) | 822 | 831 | 596 | 854 |
| ring_indexer_score | 1024000 | 1765 | 1621 (31%) | 667 (13%) | 5232 | 5149 | 3466 | 5238 |

## SDPA and locality

DJ charges 256 × 512 × 320 B compressed reads, 1408 BF16 window rows and Q plus output. The logical model allows reuse down to 512 unique records. At no reuse even across window queries, 256 × (128 × 1024 + 512 × 320 + 2 × 64 × 1024 + 640 × 4) B takes 214 µs at 512 GB/s, still well below either observation. The implementation also copies record exponents and values locally and converts tiles, masks two tails, computes softmax with sink and accumulates PV. Those costs and bank stalls cannot be separated from these intervals.

See `sparse_sdpa/device/sparse_sdpa_program_factory.cpp:325–340`, `kernels/dataflow/sparse_sdpa_reader.cpp:388–568` under that device directory and SP.1 / SP.2 reports. Whole tokens on 110 workers put three on the busiest worker versus 2.33 on average. Split-K is excluded. SP.2 adds staged 1024-row blocks in L1. On synthetic packed lanes the slowest chip goes from 409 µs off to 430 / 445 on over 20 calls. On actual L2 picks inside a chunk (three runs per side) it goes from 568 / 567 to 441 / 544. The emulated median hit shares are both near 50%, yet the long case ranges from 12 to 75% across chips. DJ attributes the reversal to clustered owner-strided reads stressing banks. The A/B establishes a locality-sensitive effect. Bank counters and per-chip critical paths are missing. Test that explanation by replaying identical picks with remapped physical banks and checking output identity, hit shares and slowest-chip stalls.

## Score and gate reduction

DJ uses prefix/2 keys, LoFi QK and one BFP8 key read. The logical model includes causal current pairs and BF16 output. The packed schedule uses rounded (prefix + 8192)/2 up to half the slot extent (round prefix + per-lane tokens up to a whole packed chunk as in layouts.scenario), giving 69632 / 516096 keys despite the 524288-row operand. See `tt/packed_glued.py:1047–1123`, `tt/indexer.py:74–100`, and IX.5. For 256 queries, two 128-row groups independently stream keys with multicast disabled. At long history that is 140 MB plus 264 MB logits and about 8 MB block maxima, roughly 806 µs at peak before Q, gates or scratch. A 32×32 score tile needs 32 heads × four depth tiles × 16 LoFi cycles = 2048 cycles at peak. The measured plain standalone call averages 5141 cycles per tile at 1.35 GHz and 110 workers.

In `indexer_score/device/kernels/compute_indexer_score.cpp` the transposed dot product uses BFP4 Q and BFP8 K with LoFi, FP32 destination, ReLU packs in groups of four heads and a separate weighted reduction. IX.5 (random inputs, two warm calls, seven calls, slowest-chip median) gives 4467 µs plain at long history, 4168 halving depth, 4281 halving key precision, 4553 with ring, 4800 forcing maxima. These deltas overlap. IX.6 ring zones found 3227 math cycles for matmul passes and 1314 for gate MAC at 1M. Blocking the gate alone saved just 111 µs steady and 70 resumed in the gathered probe, contradicting IX.5's initial 2.4–4.7 ms chunk opportunity. The paired schedule slowed 262k. Measure two key columns per unit next with unpack waits and writer tails at both histories, checking score and top-k identity. No gain is assumed.

## Using the sensitivity

Call `attention.times_ns(2048, 131072, lanes=4)` with the same geometry as [layouts](layouts.md). Replace each matching call's duration once at L2–19 for SDPA and L2/8/14 for score, keeping gathers and top-k separate. Preserve overlap by rescheduling. Each duration takes the maximum of competing estimates including the logical floor.

* SDPA uses SP.2 synthetic window time plus a linear share of the four compressed chunks scaled by whole-token waves and padded 32-head tiles. It competes with the no-reuse byte stress above and the effective real L2 off time scaled by valid picks, including replicated readers. This last term scales the **entire** call as if pick throughput dominated, pessimistic when fewer heads reduce compute. Optional `staged=True` interpolates L2 on times between probes, holding endpoints outside. It retains the byte stress as a conservative sensitivity. DJ defaults staging on. No staging planner, hit-rate prediction or L1 fit is implied.
* Score uses IX.5's WD.6 in-chunk fit of 170 µs plus 9.82 ns per key per 256 rows, scaling only the variable part with padded query tiles. It absorbs the observed epilogue mix. No separate maxima or ring penalty is added. Single-request ring ingress remains a competing lower bound. At 160 queries the single path chooses Q chunk 32, and packed shapes away from 256 also switch to 32. Core utilization, rereads and ring exposure can change. Transferring the same tile rate is speculative.
* At 5120 tokens after 131072, TP1 projects 355 / 588 µs SDPA / score, TP2 710 / 588, and two stages TP1 710 / 1006. For an older single-request cross-check at prefix 145408, X.7 (`b4e05edc584`, `X.7_ops.json.gz`, mean recorded ms over L2–19 SDPA and three score rows) gives 344 / 660 µs against 355 / 632. That run used an older HiFi2 score. It cannot validate resumed execution or another distribution. IX.5's resumed standalone packed score was within 40 µs of steady. Cache restore, handoff and host costs remain outside these terms.
