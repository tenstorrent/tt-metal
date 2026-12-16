# Routed experts and combine

**Uneven routing explains much of the low average utilization.** In DJ's MI.1 probe a median chip spent 631 µs on local experts. The slowest took 926 µs and the fused program took 1,006 µs. Even a chip with little local work needs results from other chips to finish its own tokens. The 80 µs difference estimates exposed combine cost. It cannot measure all fabric or accumulation time because these overlap compute and standalone experts write a different output.

## Follow one packed call

Source pin `554541d6bae`. Paths below use the model root `models/demos/deepseek_v41_flash_d_p`, its ledger `bringup/ledgers/galaxy_8x4-full/results`, and kernel root `ttnn/ttnn/bringup/ds41/moe_block`. The boundary in `tt/moe_block_v2_adapter.py` starts after sparse dispatch and ends before the shared-expert tail. Count it once in each of L0–19.

* Four 2,048-token lanes give 256 home tokens per Blackhole chip and 49,152 assignments across EP32. A balanced chip has 12 experts × 128 rows. In `flat_routed_expert/device/kernels/expert_schedule.hpp` each expert's nonempty final tile costs a full 32-row tile. MI.1 found 54 tiles on average versus 48 perfectly packed, and 87–137 on the busiest chip across layers. That chip was slowest in 16/20 layers.
* The flat README, `gate_up_compute.cpp` and `down_compute.cpp` give distinct worker pools. For H = 5,120 and I = 2,304, the gate and up projections together require 4 × 32 × H × I FLOP per tile on 48 cores. Down requires half as many on 32 cores. At [LoFi peak](ops.py) these take 5.69 and 4.27 µs respectively under ideal issue, with pipelining across tiles. Gate/up reuses weight blocks between row passes. MI.1 measured about 6.7 µs per extra tile for one busy expert, consistent with a gate/up limit. With 12 experts the marginal cost fell to about 2.3 µs as work overlapped the weight stream. Neither slope is universal.
* Three BFP4 matrices per active expert require 3 × 160 × 72 × 576 = 19,906,560 B for one read. Twelve cost 466.56 µs at 512 GB/s. Relays feed X along two gate/up rectangles. The model omits NoC contention, reloads, table reads and separate SFPU pricing for clamped SiLU.
* Down writers hand rows to combine in L1. A remote BF16 row uses two 5,120 B pieces at 6,208 B payload with a 32 B trailer on the last piece. At uniform routing that gives 1,488 remote returns, 2,976 packets and 15,284,736 B per chip before headers. The home chip combines six contributions for each of 256 tokens, writing 2,621,440 B. See `routed_experts_combine/device/kernels/{dataflow/combine_port_writer,compute/accumulator_compute}.cpp`. The SFPU rounds weighted values to counts of 2⁻¹⁵ per adapter, with int32 packer accumulation. Any change in reduction order must preserve that contract.

## What the probes establish

`MI.1_report.md`, `MI.1_probe.json` and `tests/perf/test_moe_combine_probe.py` cover agentic_cc at 131,072 history after its previous chunk. Real-time per-program profiling replays the fused op four times and drops the first. Standalone flat uses the same routing with DRAM output. Synthetic flat with one tile each on 12 experts takes 545 µs (438 GB/s in weights), empty takes 8 µs. DJ's decomposition across 20 layers in ms is 9.33 peak weight time + 1.57 to reach synthetic flat + 1.72 to reach median flat + 5.90 to reach slowest flat + 1.60 to reach **20.13 ms** fused (rounding). These are differences between controls, without kernel-internal timestamps. At 11.7 active experts DJ reports 45% of peak in weight bytes and 24% of 80-core peak in useful average-chip FLOP. Counting the 2,210 busiest-chip padded tiles instead gives 56% of that matrix peak. No single chip necessarily runs all those tiles.

[experts.py](experts.py) uses the independent `MB.1_report.md` fit from `tests/perf/test_moe_balance_probe.py`, 96 rotating layer samples × 32 chips over two histories and three packings. The records give flat µs = 64.8 + 30.7 × active experts + 4.22 × tiles (R² 0.902), plus median exposed 86.5 µs. The intercept is a regression coefficient. MB.1 reports p10–p90 slowest flat errors of −101 to +33 µs. That interval does not cover uncertainty from predicting routes.

For a scenario call `routed_ns(tokens * lanes // devices, devices, traffic_skew(lanes, prefix))` in place of the routed call's ideal time. Dense TP leaves EP unchanged. MB.1 read counts for 320 layer-chunks per cell. Use median busiest/mean assignment ratios from the nearest packing and history, or pass an explicit multiplier. At 131,072 the ratios for 1, 4 and 8 lanes are 2.26, 2.11 and 2.05. The four-lane p10–p90 range alone is 1.82–2.60. Assume all experts active up to the number of assignments and half a tile of slack per active expert, bounded by one tile minimum per expert and one maximum per assignment. Thus unit skew balances chip loads with fragmentation. MB.1 observed 11.5–11.7 active on average. Tiny or sparse batches may violate both assumptions.

Guard the flat estimate with the maximum of gate/up peak time, one weight stream and remote returns at a two-link 50 GB/s cut ([ops.py](ops.py)). Assume uniform home destinations, full overlap until a constant exposed tail, no extra hop charge. This is a sensitivity model. It omits link imbalance, packet overhead and changes in exposed time. At 8,192 tokens and skew 2.11 the 20 calls cost 19.45 ms on EP32 or 35.87 ms on EP16. At 5,120 with skew 2.26 they cost 16.62 or 30.22 ms. EP16 doubles experts and rows per rank. Neither the mapping of hot experts, the 24-expert plan's fit nor timing transfer is validated there. For a split, charge each stage only its own layers.

## Compare the device records

Sum the 20 ordinary steady rows ending in `routed_experts_combine` in each [RA extract](residuals.md). Each is a median on the chip selected by full ladder duration. This differs from summing per-layer maxima or replays. Values below are device ms per packed chunk, excluding head, dispatch and tail.

| History | RA.1 | RA.3 | DJ theory | Local ideal | Estimate | Estimate minus RA.1 / RA.3 |
|---|---:|---:|---:|---:|---:|---:|
| 131,072 | 19.127 | 19.165 | 10.560 | 10.032 | 19.448 | +0.321 / +0.283 |
| 1,024,000 | 17.917 | 18.041 | 10.560 | 10.032 | 19.570 | +1.653 / +1.529 |

`RA.1_roofline.py` caps the 116 recorded cores at 110, assumes balanced work and charges two assignment buffers. Per layer its matrix, DRAM and link times are 178.73, 528.00 and 304.74 µs. The [layout](layouts.py) ideal uses 120 cores, dispatched inputs plus minimum local reads, home outputs and trailers, giving 163.84, 501.60 and 305.69 µs. Against RA.1 short the latter ratios are 17%, 52% and 32%, respectively. The measured excess over DJ theory ranges from 7.36 to 8.60 ms. MI.1 gives a plausible mechanism for much of this gap. The history trend remains unexplained. MB.1 predicts slightly *more* skew at long history (2.14) while both RA records run faster. Matched per-layer routing counts and flat/fused controls on the RA inputs would separate route changes from timing shifts.

## Historical check at 5,120 new tokens

`X.9_census_t*.json`, November 19, four chunks starting at 145,408 per text × 20 layers. Arithmetic means of per-layer maxima below use 30,720 assignments per layer. Last column applies the newer MB.1 model using observed mean maximum rows divided by 960. This checks scale conditional on routes, without testing route prediction.

| Text | Max rows | Max tiles | Program max µs | X.9 fit µs | New estimate µs |
|---|---:|---:|---:|---:|---:|
| agentic | 2606 | 87.5 | 918 | 797 | 889 |
| code | 2766 | 92.6 | 955 | 832 | 910 |
| math | 2887 | 96.5 | 949 | 858 | 926 |
| multilingual | 3633 | 120.0 | 1048 | 1017 | 1024 |
| prose | 3971 | 130.4 | 1126 | 1088 | 1069 |

X.9's balanced reference is 30 tiles and 408.1 µs fitted, versus roughly 36 mean tiles after fragmentation. Its measured maximum implies 18.35–22.52 ms per 20 calls, exceeding the 16.62 ms nearest-packing projection. Treat 2.71–4.14 skew as additional stress cases for resumed traffic. X.9 predates `MO.1_report.md` (row passes, weight and port changes, saving 0.78–0.90 ms fused at 8,192) and `MO.2_report.md` (head changes, routed plan unchanged). Neither that gain nor the older timing is a correction factor for current 5,120 execution.
