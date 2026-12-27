# Decode design: one resident program per chip, embed to sampled token

Status: design. Numbers marked (m) are measured on this host, the rest are computed or taken from the kit's hardware
notes and are to be replaced by probe results.

## Floors (tools/roofline.py, 512 GB/s per chip, TP4, dense bfp8, experts bfp4)
| Layer | Floor | Largest parts |
|---|---|---|
| SWA + MoE (30) | ~116 us | gate 26, o_proj 26, experts 31, MoE static 13 |
| DSA + MoE (11) | ~84 us | experts 31, gate 13, o_proj 13, MoE static 13 |
| DSA + dense (layer 0) | ~106 us | MLP 66 |

The spec's target is utilization 0.5 at batch 1, 32K. The measured read rate reaches the nominal one (below).
Replicated matrices are not counted in the floor.

## Matmul cost (m): cycles per 32x32 weight tile, weights in L1, one core (tools/bench/mm_bench.py)
| Rows | bfp4 LoFi | bfp4 HiFi2 | bfp8 LoFi | bfp8 HiFi2 | bfp8 HiFi4 |
|---|---|---|---|---|---|
| 1 | 18.8 (custom_mm 10.5) | 23.5 | 18.5 (custom_mm 10.9) | 23.7 | 47.6 |
| 16 | 19.0 | not measured | 18.9 | 26.1 | not measured |

At 510 GB/s over 32 cores and 1.35 GHz a core receives a bfp4 tile every ~49 cycles and a bfp8 tile every ~92.
So 32 weight cores stay DRAM-bound at HiFi2, and for bfp8 at HiFi4; custom_mm (LoFi only) is not needed.
Relative error against torch on random data (m): bfp8 LoFi 1.8e-2, HiFi2 4e-3, HiFi4 3e-4; bfp4 4e-3 at LoFi and HiFi2.

Expert down projection: a bank holds 48 of the 384 intermediates, so its weight tiles are 16x32. The LLK rejects a
1x16 activation tile with them (wrong values), 16x16 is supported and correct (m): 40 cycles per half tile at HiFi2.
One expert on one core: ~9.1k cycles of matmul against ~10.6k of reads. DRAM-bound, with little margin.

## DRAM and NoC (m, tools/probes, device clock, all four chips)
- 32 readers, per bank 3 on NoC0 and 1 on NoC1: 510 GB/s, data checked. 2+2: ~495. 4 on NoC0: 467. 4 on NoC1: 252.
  24 readers as 2+1: 510. The split of readers over the NoCs matters more than their number.
- Multicast of 6 KB from one core to the full 11x10 grid: 0.39 us; as 20 row runs that hit only the reader cores:
  2.1 us. So activations go to an address reserved on every core, and the whole grid receives them.
- Barrier over 110 cores as a row tree: 0.55 us; flat over 50 cores 0.78 us. Gather of 31 pieces of 256 B: 0.65 us.

## W stream (m, tests/test_w_stream.py): real weights, DRAM to ring to matmul in place, all chips, no other traffic
| Layer | Static bytes per chip | Reads at 512 GB/s | Measured, HiFi4 | Matmul error |
|---|---|---|---|---|
| 2 (SWA + MoE) | 47.0 MB | 91.8 us | 93.6 us | <= 6e-4 (HiFi2 ~5e-3) |
| 5 (DSA + MoE) | 30.5 MB | 59.6 us | 61.7 us | <= 6e-4 |
| 0 (DSA + dense) | 58.9 MB | 115.1 us | 118.1 us | <= 6e-4 |

Dense weights use HiFi4: it costs under 1% here. (HiFi2 against HiFi4 on layer 2 with 3+1 readers: 93.2 and
93.8 us.) Layers 2 and 5 are 2+2 readers, layer 0 was measured with 3+1.
Readers per bank: 2+2. With 3+1 the total is the same, but a bank splits its rate evenly between the NoCs, so the lone
NoC1 reader runs at twice the others' rate: the slowest core ends the gate stage at ~35 us against 26 us with 2+2 (even
split 24.3). Stages end with their slowest core, so that lag would be on the critical path.
Routed experts (dynamic addresses) are not in this measurement.

## Exchanges between chips (m, tools/probes/RESULTS.md)
All-reduce of one hidden vector (3072 bf16) 2.31 us; 16 vectors 7.4-8.0 us, 2-2.6 of them adds on two cores, to be spread
over more cores. All-gather of up to 1 KB per chip 1.76 us. The ring is 0-1-2-3-0 in mesh columns; fabric_config must be
FABRIC_1D_RING (the plugin's default is FABRIC_1D).

## Roles
- **W, 32 cores, 4 per DRAM bank (2 read on NoC0, 2 on NoC1).** One data-movement RISC streams weights in a fixed order into an L1 ring, ahead of the stage that
  uses them; TRISC multiplies in place; the other RISC moves activations. Expert weights are the only ones that wait for data
  (the router's top-16).
- **Owners.** Hold the four residual streams in fp32 L1. One reduce and one broadcast cover post-norm, stream update,
  the next hyper-connection mix and the next input norm.
- **K cores.** Attention on the KV: scores split by tokens, output split by latent columns.
- **Root.** Router top-16, scalar math of the norms and mixes, sampling.
A per-layer argument table drives a loop over the 42 layers, so there is no program launch inside a step.

## Sharding over the 4 chips
- Heads, expert and MLP intermediates, and the vocabulary are split. q_a and kv_a are replicated at first (+~0.3 ms of
  reads per step); splitting them costs an extra exchange, to be decided by the measured exchange time.
- Input-expanding matrices are split by output, contracting ones (o_proj, down) by input on the same cores, so nothing
  is gathered between them; partial sums are reduced at the owners in a fixed chip order, so replicas stay identical.
- Experts: 384 of the 1536 intermediate per chip, each expert striped over the 8 banks; the 4 readers of a bank take
  different experts; outputs are summed per core and reduced once.
- DSA latents and pooled index keys are split by sequence (group g on chip g % 4). SWA latents are a ring per user,
  held whole on each chip.

## Activations
Tile height is the batch bucket (1 or 16), one row per user: a 1-row tile costs no more than an 8-row one (m).

## Open until measured
The read rate while other cores use the NoC (the probe had it to itself); time of one
reduce/broadcast round; precision table from the fp32 reference (bfp4 experts are an assumption until then).

## Checked on the CPU against the goldens (tests/sim_boundary.py; layers 0, 1, 2, 5, 11, two texts)
- One reduce and one broadcast per layer boundary suffice: from 38 summed scalars (<o,o>, <a,a>, <s_i,a>, F_ki.a) and the
  carried Gram matrix and mix sums, the root gets the norm, the stream update, the next mix weights and the next input
  norm. Error of the next layer input: ~1e-6, max 1.7e-5.
- Attention needs no max-subtraction before exp: largest log-denominator 15.4, fp32 overflows at 88.

## Blocks and interfaces of the fused layer (first version; b = users in the bucket, 1 or 16)
All activations: one user per row, tiles of b rows; fp32 between SFPU stages, bf16 as matmul input (SrcB).
Cores: 32 W (tt/cores.py), 48 owners (64 consecutive hidden values each), 24 K, 1 root, 2-4 fabric lanes.
Every block is a set of kernels that runs inside the ONE resident program: no program-level setup inside a layer, CB and
L1 needs stated, inputs announced by a semaphore count, buffers reused by stage lifetime.

| Block | In | Out |
|---|---|---|
| W stream | layer input x [b, 3072] bf16 on every W core, then the segments' own inputs | segment products, per core |
| K (SWA attention) | per head: qv [b, 512] = q_plain . K^T and roped q_rot [b, 64], from the head's two W cores; the user's latent ring in DRAM | o [b, 512] per head = softmax(S / 16 with sink) . latents, on the head's two W cores |
| Experts (on W cores) | latent x [b, 1536] on every W core; per user 16 expert ids and weights | partial sums [b, 1536] fp32 per W core; the sum over cores and chips is moe_sum |
| Boundary (owners, root) | partial sums of o_proj or of the MoE outputs from the W cores | updated streams on the owners; next layer input x on every W core |

## The gap to the floor, one user: where a step's time goes
Rules, written down on 2026-12-27 at 09:14Z before the first run (`tests/test_gap.py`):
- Build: the commit in the log, fitted experts (the default). Text: 131,072 tokens of the 1M text read by prefill; 1,048,576 repeats these blocks 8 times. Then the cut among the groups is always a tie, so 131,072 is run a second time
  from 8 copies of 16,384 tokens, to see what ties cost.
- Measured step: median of 3 times 200 free steps on the host's clock. An item lasts from the last item's output sent by the root to its own output sent; the head ends with the token chosen; "between steps" goes on to the next step's
  start, "start" (embedding) to its first input sent. All on the root's clock of chip 0; items from steps cut behind every layer, between steps from two traces back to back.
- Correction, 09:35Z, after the first complete run (78ad3dfeef9, 1227_092042_spec): the items from steps cut behind every layer add up to 6.5 % (4,096) and 7.5 % (32,768) less than the measured step, so that table is not used. A cut step
  has nothing to read ahead at its end, and its last layer runs faster than in a whole step. Besides, START was ended at its input sent, though it goes through the owners like any other item. Now: the root logs the end of every item of
  whole free steps (DEC_LOG, only in this test), and the item times are the median of three such steps. Cut steps serve only for the stages, and only by their items before the last layer. The limit of 1 % stays.
- 09:45Z, after 1227_093758_spec (14496330f11): items of whole steps, still 2.5 to 3.6 % short, more at short contexts. Both logs turn ticks into us with 1,350 MHz. To be tested: the chips' clock is lower under this load. If it is, the mean
  step in ticks (root's times of 200 steps' starts) has to equal the sum of the last step's items within 1 %, and the clock from ticks and host has to agree with what the driver reports; then all times here are divided by that clock. If not,
  the last step is not like the others, and that is looked for.
- Bits, `tests/test_one_ab.py`: the builds in one process, 48 free steps from the same L1 at each context, all tokens and all 120,832 logits against the build without the change; then 3 rounds of 200 steps in turn.
- 09:58Z, after 1227_094539_spec (f5d825f7d0f): the clock is 1,349.5 MHz by ticks against the host and 1,349-1,350 by the driver: that explanation is **refuted**. The last step of the 200 is 3 % shorter than the mean step, because a step's
  time goes with its position: constant over 16 positions, then another value, with period 8 x 16, between 6.02 and 6.69 ms at 4,096 and with the same pattern at every context: it is the DRAM bank of the token's own group (group % 8) in the sparse
  layers. Cause, from the code: the core that writes the new token's latents to that bank then waits for all its writes before it sends its histogram, and the hub waits for that histogram. To be shown by a build in which they are
  written behind it (HY41_STEP1=late). So a table needs steps from all 16 stretches: now 16 steps, one per stretch, against the mean of 240.
- In the same run every other build failed on bits at 32,768 and 1,048,576, the same code with the log included, so that comparison was wrong, not the builds: it began inside a group of 4 tokens, whose first two had been left by the build before, and
  at 1,048,576 the steps overwrote blocks that stand for eight places. Now every place that steps write has its own block and they begin at a block's start. None of the builds counts as equal before that has run.
- The items and what lies between steps have to add up to the measured step within 1 % at every context; if not, the table is not used and the difference is looked for first.
- Floor: `tools/roofline.py` at 512 GB/s with 16 experts, item by item (every dense matrix once over the 4 chips).
- Changes made from it: only with the same bits; behind a switch that is off until all of this has passed: same logits (every bit) over a text, step time at the four contexts, garbage and repeat tests, soak. Kept from 0.05 ms a step on,
  measured at 32,768 as the median of 3 runs against 3 runs of the build before in the same job; not kept if any context gets slower by more than 0.02 ms. What has not passed by 17:30Z does not ship.

### The candidate: ring 56 + 8, faster choice of groups, latents written late. What has to be shown
Written 2026-12-27 before any of these runs except those named above. All three are off until everything here has passed; any miss takes its part out of the candidate. Limits are not changed afterwards.
1. **late: order.** The barrier for the DRAM writes is still there, at the end of the same item on the same RISC. Who reads token n's latents or its window row from DRAM, and what makes them wait:
   (a) the next step's sparse layer, own group: it reads after the hub's list, the hub needs that item's histogram of every core, and HOME sends its histogram only after the barrier of its item before; (b) the window's row in the next step: read by the same RISC,
   behind its own barrier; (c) prefill, 16 users, a snapshot: other programs, and a launch ends only when every kernel has passed its last barrier (all K kernels end in one). Within the step nobody needs the row from DRAM: the new token's row comes by multicast
   and is laid over what was read. Below 512 groups (no choice, so no histogram to wait for) the old order stays. An acknowledged write counts as done for a later read of the same address, as everywhere else in this program: this is the one assumption, and it is not new.
   **Run.** The writes held back by 20 us and by 200 us (KV_HOLD, only in the test), 256 steps from a block's start, so that every bank and every place in a group occurs: all tokens and logits equal to the build of today, or a stop; and directly behind the last held-back step a snapshot
   and a prefill of 2,048 tokens on the same slot, whose results equal those behind the build of today.
2. **Ring 56 + 8.** Same L1: 64 bursts of 16 KB and the same 8 KB behind them. An expert is 8 bursts, so its ring holds exactly one. A burst is given back when the unpacker has been told to read it, not when it has: that is so today in both rings whenever they are full; shown by the bits.
   16 users have their own setting in tt/decode16/program.py: their program's descriptors have to be the same with and without it.
3. **dsa: choice.** tests/test_dsa.py against the exact choice from the device's own scores, lower id among equal scores, at 4,096, 32,768, 131,072 and 1,048,576 tokens, each with five kinds of keys: usual, many equal scores, the cut above the first window, below it, and a gap at the cut.
   Every path is counted: second window, equal scores, above, below, whole bucket, candidates, a batch passed over, a last batch with places without a group. A count of 0 over all runs is a failure. The code of today runs the same cases first.
4. **Whole steps.** tests/test_one_ab.py: today's build against itself first (if that differs, the comparison is wrong and nothing counts), then the candidate: all tokens and logits of 256 steps at 4,096, 32,768 and 131,072; at 1,048,576 on a pool of a million tokens in blocks of their
   own if the DRAM allows it, else on repeated blocks, and then that is said. Garbage first (L1 filled with garbage before the image is loaded) and the same steps three times.
5. **Time.** Mean over all 16 stretches of 16 positions and the range over them, at the four contexts, 3 rounds against today's build in the same process. Kept from 0.05 ms on; no context slower by more than 0.02 ms.
6. **Soak** with the final build by 17:30Z, together with the guessed experts if those are ready by 15:30Z.
Correction 10:05Z, before the first run of the corrected comparison: it did not put back the windows of the last 1,024 positions, which every variant's steps write, so a second variant would have started from other latents than the first. Its queued run (6a556d096dd) is withdrawn; each variant now starts from a snapshot of them. Point 3 counts the paths with the code of
tt/kernels/d_b1.hpp, which is d_b.hpp with the switches; without a switch the kernels compile to the instructions of before (compared as assembly for both programs).

### Not done for one user: bounds on paper, no kernels written
Written 2026-12-27 10:10Z from the logs of f5d825f7d0f (3 steps of 4 chips per context) and tools/roofline.py. Bounds are what the item could lose at most; the hours are estimates.
1. **Engram projections before their item.** The four engram items take 0.18 to 0.19 ms of a step (medians 41 to 51 us each) for 12.2 us of weights each. The five projections depend on the token's table rows only, not on the hidden state, so the lanes could make them while they wait in the items before. Bound 0.14 ms: the items without
   their latency, the weights still read. The exchange and the products with the hidden state stay, so less; how much less is not known, because the item has no stage stamps on the lanes. The host's rows are hardly the cause: layer 1, whose rows have the least time to arrive, takes 5 to 9 us more than layer 11 and no more than that.
   Missing: stamps inside the item; the weights' place in the readers' order moved in front of an earlier item (wpack and the item table); a wait for the rows that cannot stop the lanes in front of work the host's rows depend on; the output buffer OEG kept free over the items between. About 3 h.
2. **q_a and kv_a split over the chips.** Each chip reads both whole; split, 0.32 ms of bytes less per step (4.79 against 5.11 ms at 4,096 tokens), 7.6 us per layer. Against it stands one more exchange between the chips in every layer, in front of everything the attention does. The exchange of o_proj's sums takes about 7 us (38.3 to 45.3 us in a window layer at 32,768 tokens),
   and this one would carry less but come at a place where nothing else can run. So the gain is between nothing and 0.2 ms, and the measurement that decides it is an exchange of 1,600 values alone. Missing: that measurement, a second packing of the weights, new item stages on lanes and owners, packets' generations for one more exchange per layer. 4 to 5 h.
3. **A larger ring.** The ring's 64 bursts of 16 KB end where the engram rows and the packets begin (EVR). That region holds 295,168 bytes and one user needs 209,152 (8 generations of packets, 4 layers' rows), so at most 5 bursts more. The gain is not bounded by a measurement: 0.05 to 0.08 ms is a guess from the split 56 + 8. A run with 60 bursts instead of 64 would give the slope without any new code.
   Missing: that run; the host's addresses for the engram rows, which the 16-user program shares. 1.5 h.
4. **Experts of the step before as guesses.** Of the 16 experts of a layer, 5.8 (own texts, layers 1 to 41), 3.4 (generated, layers 1 to 11) and 2.9 (golden, four layers) were also chosen for the token before. At most about 0.1 ms, so not planned for one user.
5. **Four steps per launch.** Measured 0.057 ms at every context. Left: up to three steps too many at a stop token, an abort or a waiting prompt, and changes in the backend.
Changes to point 4 and 5 at 10:59Z, before any comparison has been printed (the first run stopped at the garbage's shape; it had shown that greedy text runs into a loop, 7 different tokens in 256 steps at 4,096): the 256 compared steps go on the text's own next tokens; a second pass of 256 free steps has the sampler at T = 1,
whose noise goes by the position, and compares all its tokens; the times are of free steps at T = 1, with one greedy variant beside them. The numbers of different tokens are printed.
Limits for keeping, set 11:06Z by the coordinator while the first comparison runs and before I have read any line of it: each change by itself at least 0.05 ms at 32,768 or 0.3 ms at 1,048,576, on sampled steps (T = 1); `late` at least 0.1 ms at 32,768. The older rule stays beside them: no context slower by more than 0.02 ms. For 16 users the same late write gave
-0.010 ms at 32,768 and +0.017 at 4,096 with equal bits. If `late` misses its limit, the step time by bank has another cause among what goes with the bank (the open group's rows, latents of the token's own group, keys): then the log has to show which core waits longest in the slow stretches against the fast ones.

### Results of the comparison of 11:06Z (c231179fc0e, work/logs/1227_105850_spec.log), and the parts of a step of the build before
Base against base equal; every variant equal in all bits at four contexts (256 steps on the text, 256 free ones, 8 behind a prefill and 8 on a snapshot; garbage in L1 first), with the late writes held back by 20 and 200 us too. At 1,048,576 the text's blocks repeat. Step in ms on sampled free steps, 3 rounds of 240, the difference to base:

| | 4,096 | 32,768 | 131,072 | 1,048,576 | |
|---|---|---|---|---|---|
| base | 6.241 | 6.324 | 6.720 | 8.339 | |
| ring | -0.097 | -0.152 | -0.157 | -0.158 | kept |
| dsa | +0.002 | 0.000 | -0.066 | -1.189 | kept; how much of it is due to the repeated blocks' equal scores: the run on real pages |
| late | +0.006 | +0.009 | +0.006 | +0.003 | out: the write was not what the step waited for |
| lists | -0.012 | -0.020 | -0.007 | +0.016 | out |
| late + dsa + ring | -0.096 | -0.157 | -0.224 | -1.349 | |

Parts of the base, ms, mean of 16 steps, one in every 16 positions, chip 0. An item ends when the next layer's input is there; weights are read ahead, so a floor can lie above its item's time.

| Part | 4,096: measured | floor | gap | 32,768: measured | floor | gap | 131,072: measured | floor | gap | 1,048,576: measured | floor | gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| window attention, 30 | 1.872 | 2.167 | -0.295 | 1.945 | 2.167 | -0.223 | 2.065 | 2.167 | -0.103 | 2.079 | 2.167 | -0.088 |
| sparse attention, 12 | 0.926 | 0.473 | 0.453 | 0.941 | 0.484 | 0.457 | 1.235 | 0.521 | 0.714 | 2.842 | 0.865 | 1.977 |
| experts, 41 | 2.994 | 1.840 | 1.154 | 2.996 | 1.840 | 1.156 | 2.982 | 1.840 | 1.142 | 2.982 | 1.840 | 1.142 |
| dense, 1 | 0.047 | 0.066 | -0.019 | 0.047 | 0.066 | -0.019 | 0.047 | 0.066 | -0.019 | 0.047 | 0.066 | -0.020 |
| start with the embedding, 1 | 0.011 | 0.000 | 0.011 | 0.011 | 0.000 | 0.011 | 0.011 | 0.000 | 0.011 | 0.011 | 0.000 | 0.011 |
| engram, 4 | 0.192 | 0.049 | 0.143 | 0.188 | 0.049 | 0.139 | 0.189 | 0.049 | 0.140 | 0.191 | 0.049 | 0.142 |
| head and sampler, 1 | 0.161 | 0.193 | -0.032 | 0.161 | 0.193 | -0.032 | 0.161 | 0.193 | -0.032 | 0.161 | 0.193 | -0.032 |
| between steps, 1 | 0.070 | 0.000 | 0.070 | 0.070 | 0.000 | 0.070 | 0.070 | 0.000 | 0.070 | 0.070 | 0.000 | 0.070 |
| sum | 6.274 | 4.788 | 1.486 | 6.358 | 4.799 | 1.559 | 6.759 | 4.836 | 1.923 | 8.383 | 5.180 | 3.203 |
| the step on the host's clock | 6.251 (+0.36 %) | as built 5.109 |  | 6.336 (+0.35 %) | as built 5.120 |  | 6.729 (+0.44 %) | as built 5.157 |  | 8.350 (+0.39 %) | as built 5.501 |  |

**Why the step goes with the position: the reads of the window's current page.** Not the write and not the bank as such. In the starts of 240 steps (base, 32,768) the time is constant over 16 positions and drops at every position that is a multiple of 32: mean 6.084 ms there, 6.242 at 1 to 16 behind it, 6.439 at 17 to 31. The whole difference is in the window layers' attention. At a multiple of 32 merge_unit in k_a.cpp has nothing to do; at 1 to 16 it reads
40 small pieces of the current page, at 17 to 31 it reads 80, all from one DRAM bank. Explanation, not yet shown: each of these small reads waits in that bank's queue behind the readers' bursts of 16 KB. In units 8 and 12 (banks 0 and 4) it costs the most, 6.57 to 6.87 ms in unit 12. Bound for the build with ring and dsa: from 6.169 to 5.993 ms at 32,768, 0.18 ms; 0.20 at 4,096, 0.16 at 131,072, 0.17 at 1,048,576.
**Change `page` (KV_PAGE):** the core of the unit reads the whole current page, 40 KB, together with the older one, and takes the rows from this copy in its own L1. 40 KB of L1 behind the K cores' block, 40 KB more from DRAM per layer. Rules before its run: all bits equal at contexts whose steps cover all 16 units and all 32 rows, positions 0 to 511 without an older page included (256, 768, 33,024, 32,768, 1,048,576); garbage in L1 first; kept from 0.05 ms at 32,768 on, no context slower by more than 0.02 ms.
Rules for `page` fixed with the coordinator, 11:19Z, before its run: all bits equal at contexts that cover the 32 rows and the 16 units, also for a snapshot, a prefill and a step right behind (1,048,576: a step only, there is no room behind it); at least 0.05 ms at 32,768 on top of ring + dsa; no context slower by more than 0.02 ms.
**L1:** 40 KB at 0x29340 to 0x33340 of the program's block on the 16 K cores (x 2 to 5, y 6 to 9), between the end of the window's unit and the token's row at 0x40000. Free there in every layer kind, from the maps: the sparse layers' part on these cores starts at 0x42000, the root's multicasts to all cores end below 0x5600 and those of packets and engram rows start at 0x112000;
lanes and owners use the same addresses, but only on their own cores. Shown by the run: the image holds zeros there, and behind all steps of a build without `page` (every layer kind) every word has to be 0 still. **Order:** both pages' reads, then the full read barrier, then the copies inside L1, then a second read barrier, then the token's row and its write barrier, then the mark that the window is complete.
The current page's rows were written by this same RISC in earlier items, each of which ended with a write barrier; rows of the page that are not there yet are read, but not copied.
**First run of point 3, 12:30Z and 12:32Z, and what was wrong with the test** (12:36Z; work/logs/1227_100349_spec.log today's code, 1227_111514_spec.log with DSA_FAST). In all 20 cases both builds chose exactly the 511 groups that the device's own scores ask for, every path was taken, and all printed numbers of the two runs are the same. Both ended as failed:
(a) `key` in four cases at 4,096: the case replaces the keys in DRAM, and the test compared the key that the kernel pools for the token's own group with the replaced one. It has to be the golden's, as in the case without replaced keys.
(b) `o` over 3e-2 on the worst head in ten cases from 32,768 on, 1.4e-1 to 2.0e-1 at 1,048,576. The inputs there are 4,096 tokens put behind each other. The kernel is told the token's real position and rotates the new row for it; the test's reference took the row of the source token, rotated for position 4,095. Computed on the host in fp64 with bf16 inputs, the right row against the wrong reference gives 1.4e-1, 1.8e-1, 1.9e-1, 1.9e-1 and 2.0e-1 in the five cases
at 1,048,576: the device's numbers, case by case, also at 131,072 and 32,768. Against a reference with the right row the same computation gives at most 1.9e-2 there and 3.0e-2 over all. So the error of the kernel at 1,048,576 is not shown to grow; the run with the corrected reference has to show it. The test had left the check of the written row out above 4,096 tokens for the same reason; it is in for all lengths now.
Limits as before (3e-2 for `o`). The new run takes both builds in one process, each case one behind the other, and compares sums, divisors, latents, keys and chosen groups bit for bit.

### ring + dsa on real pages, 12:34Z (work/logs/1227_111516_spec.log, ca3a8301fe2)
1,046,528 tokens of one text read, every block its own. Base against base equal; ring + dsa equal in all tokens and logits at four contexts (256 steps on the text, 256 free, 8 behind a prefill and 8 on a snapshot; at the longest context the steps only). Sampled free steps, ms, 3 rounds of 240, mean over the positions (the range over stretches of 16 positions):

| | 4,096 | 32,768 | 131,072 | 1,046,528 |
|---|---|---|---|---|
| before | 6.243 | 6.329 | 6.753 | 8.540 |
| ring + dsa | 6.143 (5.94-6.63) | 6.165 (6.00-6.65) | 6.519 (6.35-7.01) | 6.946 (6.78-7.44) |
| difference | -0.101 | -0.164 | -0.234 | -1.594 |

The 7.81 and 8.34 ms measured before at 1,048,576 were on repeated blocks; 8.54 is the number for a text of its own. dsa alone was not run on real pages; ring alone gives -0.16 on repeated ones, so about 1.4 ms of the 1.59 are dsa's.
Parts with ring + dsa, ms, mean of 16 steps, one in every 16 positions, chip 0; weights are read ahead, so a floor can lie above its item's time:

| Part | 4,096: measured | floor | gap | 32,768: measured | floor | gap | 131,072: measured | floor | gap | 1,046,528: measured | floor | gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| window attention, 30 | 1.705 | 2.167 | -0.462 | 1.707 | 2.167 | -0.460 | 1.785 | 2.167 | -0.382 | 1.809 | 2.167 | -0.358 |
| sparse attention, 12 | 0.945 | 0.473 | 0.472 | 0.959 | 0.484 | 0.476 | 1.188 | 0.521 | 0.667 | 1.606 | 0.864 | 0.742 |
| experts, 41 | 3.058 | 1.840 | 1.218 | 3.057 | 1.840 | 1.217 | 3.107 | 1.840 | 1.267 | 3.090 | 1.840 | 1.250 |
| dense, 1 | 0.047 | 0.066 | -0.019 | 0.046 | 0.066 | -0.020 | 0.046 | 0.066 | -0.020 | 0.047 | 0.066 | -0.020 |
| start with the embedding, 1 | 0.011 | 0.000 | 0.011 | 0.011 | 0.000 | 0.011 | 0.011 | 0.000 | 0.011 | 0.011 | 0.000 | 0.011 |
| engram, 4 | 0.187 | 0.049 | 0.138 | 0.187 | 0.049 | 0.138 | 0.184 | 0.049 | 0.135 | 0.181 | 0.049 | 0.132 |
| head and sampler, 1 | 0.151 | 0.193 | -0.041 | 0.152 | 0.193 | -0.041 | 0.152 | 0.193 | -0.040 | 0.152 | 0.193 | -0.041 |
| between steps, 1 | 0.070 | 0.000 | 0.070 | 0.070 | 0.000 | 0.070 | 0.070 | 0.000 | 0.070 | 0.069 | 0.000 | 0.069 |
| sum | 6.175 | 4.788 | 1.387 | 6.189 | 4.799 | 1.390 | 6.542 | 4.836 | 1.706 | 6.965 | 5.179 | 1.786 |
| the step on the host's clock | 6.152 (+0.37 %) | as built 5.109 |  | 6.173 (+0.26 %) | as built 5.120 |  | 6.527 (+0.24 %) | as built 5.157 |  | 6.958 (+0.11 %) | as built 5.500 |  |

**The choice of groups with the corrected test, 12:46Z (95ad4f692c5, work/logs/1227_123609_spec.log):** all 40 cases pass, today's code and DSA_FAST one behind the other: exact choice from the device's scores, every path taken, and sums, divisors, latents, keys and chosen groups equal in every bit. `o` on the worst head at 1,048,576: 1.1e-2 to 1.7e-2 (limit 3e-2; largest over all lengths 2.9e-2), so its error does not grow with the position. The rows written: 0 values off at every length.
ring and dsa are on by default from here on (HY41_STEP1= without a name turns them off). The soak of the build is still to come.

### The experts' gap on paper, 32,768 tokens, with ring + dsa
Measured 74.6 us per item (3.057 ms / 41), floor 44.9 (router and shared expert 13.8, 16 experts 31.1). Times inside the item are medians over the 41 layers from the build before (78ad3dfeef9, whose items were as long to 2 %), since the input was sent:

| | us | what it is |
|---|---|---|
| input to ids at the readers | 13.7 | shared expert and scores 6.1, choice of the 16 on the top-k core 5.5, their weights 1.2, two sends 0.9. Router and shared expert were read ahead, so these 13.7 us carry no reading for this layer |
| ids to the first expert's start | 2.3 to 4.5 | first read, by core |
| experts | 30.6 at the median core, 34.1 at the last | 31.1 us of bytes: the banks run at their rate |
| last core behind the median | 3.5 | balance over banks and cores |
| last expert to the next input | 24.9 | sums to the owners and between the chips, up projection, second exchange, norms and scalars at the root |

**Which of it costs time.** The 24.9 us behind the last byte mostly do not: the readers go on with the next layer's weights, which is why the window items lie 0.46 ms below their floor. What a step loses are the readers' idle times, 1.02 ms of 6.17: experts 0.50, sparse attention 0.34, engram 0.12, window 0.06; with them the bytes as built, 5.12 ms, make up the step to 0.03 ms.
The experts' 0.50 ms are 12.3 us per item, about the time until the ids are there, when the ring of the other weights is full.
**What would shorten it.** (a) The choice on four RISCs instead of two (the two data-movement ones today, 256 scores each), and the ids sent ahead of the weights: at most about 2.1 + 1.2 us per item, 0.135 ms per step, if every us counts; I expect 0.07 to 0.11. About 1.5 h, a run of all bits with equal scores forced, and a soak of its own. First a run that sends the ids 2 us later: it shows whether 1 us there is 1 us of the step.
(b) Five more bursts of ring (above): eight gave 0.16 ms, so about 0.1 at the same slope, 1.5 h, and the 16-user program shares the addresses. (c) Guessed experts: 2.9 to 5.8 of 16 right, and with 56 + 8 their ring has room for one expert.
No single step here is sure to give 0.1 ms, and none is built today: they are not done.

**Rules for (a), with the coordinator, 12:49Z, before any run of it.** Step 1: the ids 1, 2 and 4 us later (IDS_HOLD, only in the test) on ring + dsa, times at 32,768 and 131,072. It ends there if the step grows by less than 0.7 of delay x 41 at 2 us, or if the bound at 32,768, the measured growth per us times the 3.3 us that could be saved, is below 0.08 ms.
Step 2, off by default: every logit equal to today's at four contexts, behind a prefill and on a snapshot, garbage first; the choice of the 16 exact with equal scores forced too, every new path counted and none at zero; at least 0.05 ms at 32,768, no context slower by more than 0.02 ms; the 16-user kernels compile as before. Merged by 17:30Z or not at all; its soak is the final build's.
**Correction of the bound, 12:53Z, before the delay run has started.** 3.3 us was too much. The 16 ids go out in the order of the heap (dec_best.hpp), and this order decides which reader and which core gets an expert and in which order the experts' sums are added in bf16; with equal scores at the limit it also decides which of them are chosen. Equal logits therefore need the same heap,
so every score that enters it, also one that falls out again, has to be put in in the order of today. Four RISCs with a list each would give another order. What can be taken off with the same order: other RISCs look through the later scores beforehand and hand on, in order, those above a limit that the heap has already passed; that saves the loads, not the insertions. By count of loads (128 of 256 scores, 8 to 10 cycles each)
about 0.8 us, an estimate, not measured. With the ids sent ahead of the weights (1.2 us measured) the most is 2.0 us per item, 0.082 ms per step if every us counts in full. The rule's bound is taken with 2.0 us, not 3.3: below 0.08 ms it ends there.

**`page`, run 1227_111908 of c7da6642602: passed, on by default from here on** (HY41_STEP1 without a name: none; default dsa,ring,page). Every logit equal at 256, 768, 33,024, 4,096, 32,768, 131,072 and 1,048,576 tokens (256 steps on the text and 256 free ones each; behind a prefill and on a snapshot 8 steps, at 1,048,576 one). The 40 KB stay 0 in every build without `page` and are filled with it.
On this test's blocks, ms per step (middle of three):

| context | none | dsa + ring | dsa + ring + page | `page` alone |
|---|---|---|---|---|
| 256 | 6.306 | 6.175 | 6.103 | -0.072 |
| 768 | 6.590 | 6.434 | 6.338 | -0.096 |
| 4,096 | 6.240 | 6.142 | 5.947 | -0.195 |
| 32,768 | 6.325 | 6.164 | 5.985 | -0.179 |
| 33,024 | 6.264 | 6.076 | 5.990 | -0.086 |
| 131,072 | 6.733 | 6.499 | 6.320 | -0.179 |
| 1,048,576 | 8.445 | 7.015 | 6.837 | -0.178 |

The limits were 0.05 ms at 32,768 and no context slower by more than 0.02. These are not the real pages of the table above; that table is still ring + dsa. The soak of the build is still to come.

**Result for (a), run 1227_124957 of 865dc0f8481 (ring + dsa, without `page`): it ends here, not built.** ms per step, middle of three rounds, and the growth as a share of delay x 41 items:

| ids later by | 32,768 | growth | share | 131,072 | growth | share |
|---|---|---|---|---|---|---|
| 0 | 6.164 | | | 6.491 | | |
| 1 us | 6.194 | 0.030 | 0.73 | 6.519 | 0.028 | 0.68 |
| 2 us | 6.225 | 0.061 | 0.74 | 6.547 | 0.056 | 0.68 |
| 4 us | 6.284 | 0.121 | 0.74 | 6.601 | 0.110 | 0.67 |

The bound at 32,768 is 0.030 ms per us x 2.0 us = 0.061 ms, below 0.08. The 2.0 us decide this: with the first figure, 3.3 us, it would be 0.10 ms and the rule would have said build. 3.3 us cannot be had with today's order of the 16 (above, written before the run); of the 2.0 us, 1.2 are measured and 0.8 are an estimate.
At 131,072 the share at 2 us is also below the rule's 0.7. The bound takes it that sooner ids save per us what later ones cost, which this run does not show.

16-user kernels, compiled on the host from d1f450664e9 (last build compared) and from 02914c3a3f8 (with `page`): 15 kernels, 32 binaries, all equal by SHA-256.

### Where one user stands, 27 December: ring + dsa + `page`
Parts of the step from run 1227_111908 (c7da6642602; the program that is the default since 02914c3a3f8), ms, mean of 16 steps, one in every 16 positions, chip 0. The text's blocks repeat at 1,048,576. On real pages the final build is measured by `work/gap/final_real.sh COMMIT`.

| Part | 4,096: measured | floor | gap | 32,768: measured | floor | gap | 131,072: measured | floor | gap | 1,048,576: measured | floor | gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| window attention, 30 | 1.542 | 2.167 | -0.625 | 1.584 | 2.167 | -0.583 | 1.677 | 2.167 | -0.490 | 1.695 | 2.167 | -0.473 |
| sparse attention, 12 | 0.954 | 0.473 | 0.481 | 0.952 | 0.484 | 0.468 | 1.172 | 0.521 | 0.651 | 1.669 | 0.865 | 0.804 |
| experts, 41 | 2.985 | 1.840 | 1.144 | 2.981 | 1.840 | 1.141 | 3.011 | 1.840 | 1.171 | 3.004 | 1.840 | 1.164 |
| dense, 1 | 0.047 | 0.066 | -0.019 | 0.047 | 0.066 | -0.020 | 0.047 | 0.066 | -0.019 | 0.047 | 0.066 | -0.019 |
| start with the embedding, 1 | 0.011 | 0.000 | 0.011 | 0.011 | 0.000 | 0.011 | 0.011 | 0.000 | 0.011 | 0.011 | 0.000 | 0.011 |
| engram, 4 | 0.187 | 0.049 | 0.138 | 0.193 | 0.049 | 0.144 | 0.189 | 0.049 | 0.140 | 0.190 | 0.049 | 0.141 |
| head and sampler, 1 | 0.153 | 0.193 | -0.040 | 0.152 | 0.193 | -0.040 | 0.153 | 0.193 | -0.040 | 0.152 | 0.193 | -0.041 |
| between steps, 1 | 0.070 | 0.000 | 0.070 | 0.070 | 0.000 | 0.070 | 0.070 | 0.000 | 0.070 | 0.069 | 0.000 | 0.069 |
| sum | 5.948 | 4.788 | 1.159 | 5.990 | 4.799 | 1.191 | 6.329 | 4.836 | 1.493 | 6.837 | 5.180 | 1.657 |
| the step on the host's clock | 5.952 (-0.08 %) | as built 5.109 |  | 5.990 (-0.00 %) | as built 5.120 |  | 6.326 (+0.05 %) | as built 5.157 |  | 6.842 (-0.07 %) | as built 5.501 |  |

What `page` took away is what the explanation above said: the window items are 0.11 to 0.16 ms shorter than on the real pages with ring + dsa, and the step hardly goes with the position any more (32,768 tokens: 5.97 to 6.01 ms over the stretches; with ring + dsa on real pages 6.00 to 6.65). Other data in the two runs, so this is not a comparison to the last hundredth.
Not done, largest open bound first: q_a and kv_a split over the chips (0 to 0.2 ms, needs a measured exchange first), engram projections earlier (at most 0.14), five more bursts of ring (about 0.1 by the slope of ring 56 + 8), sooner ids (at most 0.061 by the run above), four steps per launch (0.057 measured, up to three steps too many at a stop). Guessed experts: at most about 0.1, not planned.
Tried and out: late writes, lists. The step at 32,768 tokens is 5.99 ms against 4.80 of the floor and 5.12 of the bytes as they are laid out.

**Soak of ring + dsa + `page`: passed, 13:35Z** (1227_125723 of 02914c3a3f8, HY41_SPEC=0; the commit contains prefill wave 1 and the adapter's fix). tests/test_soak.py, 30 minutes, unchanged: 71,283 steps of 16 users, 8,566 of one user, 824 stretches, 1,663 prompts, 101 long prompts read whole with 1,327 steps between their calls; 0 wrong, longest wait 29 ms, no wait given up in the 16-user program, which was the one loaded at the end.
Its prompts have 130 to 38,000 tokens, so longer contexts stand on the bit comparison above, not on the soak. The commits after it up to this one change DESIGN.md only, as far as the one-user program goes. This closes the notes "the soak is still to come" above.

### Second round for one user: engram projections earlier, and what a split of q_a would cost. Rules, 13:42Z, before any run
Both off by default; the build without them compiles to the same 37 binaries as before (host, SHA-256). Everything is compared to ring + dsa + `page`.
**Engram projections earlier (HY41_STEP1=eng).** The projections need the token's table rows, not the hidden state. The root now sends an engram layer's rows to the W cores in the item before, as soon as the host's flag shows them, and the W cores make the projections directly behind their part of that item, while owners, lanes and root sum it up (24.9 us from the last expert to the next input).
If the rows are late, they go in the layer's own item as before. Order: the projections go to buffers of their own (OEG on the W cores, EI on the owners) with a counter of their own (S_EI), and the owners take them only in the engram item. The weights are taken from the ring in the order of before. The lanes' exchange numbers and the 8 generations of packets are as before:
a chip can send the engram layer's five only when it has the packets of the item before from all chips, and no chip sends those before it has read the ones in front. The header is read behind an L1 cache invalidation, which the wait for the input did before.
Probe first: `engfake` makes them early without waiting for the rows (numbers of another step, times only). If its gain at 32,768 is below 0.08 ms, it ends there. Kept if: all logits equal at 4,096, 32,768, 131,072 and 1,048,576, behind a prefill and on a snapshot, garbage first; the same with every other step's rows sent the late way (`englate`), both ways counted by the root, none at zero;
at least 0.05 ms at 32,768; no context slower by more than 0.02 ms; the 16-user binaries unchanged; merged by 18:00Z.
**q_a split over the chips.** Every bit has to stay, so a chip can make whole output tiles only: 8 of q_a's 32, of 96 input tiles each. That saves 3/4 of its bytes, 4.90 us per layer, 0.206 ms per step at most. kv_a is made of 32 partial sums over the input, added up on one core; with the same bits a chip would send 8 of these, 18 KB per chip, so its 0.116 ms are not counted.
Measured is the exchange itself inside the real step (`qx`): every chip still makes all of q_a, but the root takes three quarters of it from the other chips, 1 KB per chip over lane 0; all bits must be equal. Bound = 0.206 ms minus what the step grows by. Built only from 0.1 ms on and if it can be tested by 17:30Z; it also needs another packing of the weights of 42 layers.
Expected from old stamps: an exchange of 1 KB per chip takes about 3.3 us (the hub's histograms, 78ad3dfeef9), 0.14 ms per step if all of it counts; then the bound would be 0.07 ms.
**First run (1227_134238, 14:41Z) does not count.** All four builds, the first variant included, gave one token 256 times, so its "all logits equal" compared a broken state with itself; tokens and logits were not printed. It also ended on a slip in the test before any time was printed. The rule from now on: fewer than 20 different tokens in 256 steps of the first variant, or logits that are not finite, fail the run (test_one_ab, test_soak).
**The probe (1227_145051, 16:04Z, 1524f7d37ca; ended by its limit of 500 s).** Prefill, the default build, `eng` and `englate` each leave a sound state: 21 or 22 different tokens of 24 at two places, all logits finite. It stopped in the first steps behind `qx`'s compile step.
Likely cause, to be shown by the next run: the kernels keep their running counts in L1, `qx` signals the root 4 times per attention item (S_QIN) and every other build 32 times, and the test ran one step of each build without loading the L1 image in between. The builds behind `qx` then wait for signals that never come, give up after 0.22 s and go on with old data; their rows went to the slot that all variants read. The server never does this: one build per process, and the image is loaded whenever the program changes.
`qx` is out; the q split stays "not done" with its bound on paper (0.206 ms less an exchange of about 0.14 ms). Next run, rules as above: `eng` alone, a new image before every build's step, compile steps in a slot of their own, the state checked behind each; at its end one step of `qx` and one of the default build in the same L1, to see which waits give up.

**Result (1227_161552, 16:33Z, kernels 1524f7d37ca, test 1b0361aca64; PASS): `eng` is right in every bit and saves 0.01 to 0.02 ms. It is out: the switch stays, off.** The baseline gives 113 to 149 different tokens on the text and 92 to 138 in the free steps, all logits finite.

| ms per step (median of 3 x 240) | 4,096 | 32,768 | 131,072 | 1,048,576 |
|---|---|---|---|---|
| ring + dsa + `page` | 5.946 | 5.985 | 6.307 | 6.809 |
| `engfake`: without waiting for the rows (bound) | -0.013 | -0.014 | -0.019 | -0.020 |
| `eng` | -0.010 | -0.012 | -0.017 | -0.020 |
| `englate`: every other step the late way | -0.005 | -0.006 | -0.008 | -0.010 |

Limits: 0.08 ms for `engfake` and 0.05 ms for `eng`, both at 32,768. Tokens, all logits of 256 steps, 256 free tokens, and the steps behind a prefill and on a snapshot are equal at all four contexts, for `eng` (all rows early) and `englate` (half of them late). The paper bound of 0.14 ms counted the projections as if the step waited for all of their time; it does not.

**What broke 1227_134238.** Shown at the end of the same run: `qx` on a new L1 image is right (0 waits given up, logits equal). The default build stepped behind it in the same L1 gives up 832 waits, its logits are not all finite, and its window rows are wrong in 29 of 30 layers; on a new image it is right again. So it is the running counts in L1, as supposed. The first waits listed (by core, not by time) are the W cores' on S_OL, the lanes' exchanges, which `qx` counts differently too; S_QIN, named above, is not confirmed as the first. In 1227_134238 `engfake` and `eng+log` were compiled behind `qx` in this way, in the slot that all variants read. That run itself was not repeated.
Earlier comparisons (1227_105850, 1227_111516, 1227_111908) also ran one step per build without a new image. They stand: their baselines gave 110 to 169 different tokens on the text, and every compared step ran on a new image.

### Do the soak's own tokens vary? Rules (decided by the coordinator), 14:58Z, before the run
The 30-minute soak of 02914c3a3f8 compared the build with itself and never counted its tokens, so it does not count until shown. A short soak on the head comes first (3 minutes, seed 7 and prompts as in the long one: by the same choices on a stand-in for the boards all 16 slots of the 16-user program hold 256 tokens after stretch 35, the first of the one-user program after stretch 62).
- Every slot has at least 20 different tokens in its first 256: the soak stays as it is.
- A slot has fewer: first it is shown whether the state is sound without looking at the loop: the same prompt on the CPU reference or an earlier output of the served model, else the same prompt sampled at T = 1. A loop that only greedy decoding shows, with finite logits, is the text's own. Then the input changes and not the limit: all slots with the seeded sampler at T = 1, 20 stays, and the 30 minutes run in that form; which test then covers greedy decoding is written here.
- The run that failed stays listed as failed, with its reason.

### 16 users: `page` is a small gain and stays off, 14:58Z (work/logs/1227_130223_step16.log, 1227_143248_step16.log)
The change that is on for one user, in the 16-user program (HY41_STEP16=page). Limit, set before the runs: 0.1 ms at 32,768 with the users spread over the page. ms per step at 32,768, the same step 96 times, mean of 5 plain loads and 4 with `page`:

| Users' places in a page of 32 | plain | page | gain |
|---|---|---|---|
| **spread (the case that decides)** | 20.720 | 20.632 | **0.088** |
| all at 24 | 21.584 | 21.359 | 0.225 |
| all at 8 | 21.275 | 21.232 | 0.043 |
| all at 0 (nothing to read there) | 21.407 | 21.399 | 0.009 |

At 4,096, 131,072 and 1,048,576, one load each, spread: 0.065, 0.098 and 0.098; no context slower at any place. Rows cannot be compared with each other: other tokens, other experts. Details and what was not tested: DECODE16.md, "Page".

**The short soak failed (1227_145733, d5bdf59038f, 16:19Z): slot 2 of the one-user program has 14 different tokens in its first 256.** Everything else passed: no token differed between runs in 7,114 steps of 16 users and 897 of one, logits behind 6 whole prompts are finite, and in the 16-user program the 16 slots have 28 to 114 different tokens, slot 2 (the same prompt, 300 tokens) 30. Other one-user slots did not reach 256 tokens and were not counted.
Loop of the text or broken state: tests/test_loop.py, rule before its run. It reads the soak's prompts the same way and takes 256 tokens behind each, by both programs, greedy and at T = 1. The slot's greedy reply is then put through the fp32 reference. It is the text's own loop if all logits are finite and fp32 || boards has KL of at most 0.020 and top-1 of at least 95 % on that reply. Then the soak decodes all slots at T = 1, if every slot has at least 20 different tokens there in both programs.

**Result: no defect in the soak's state; the soak samples now.** The short soak stays listed as failed, with this reason:

| test_loop, slot 2, greedy | begins | different in 256, one user / 16 users |
|---|---|---|
| the soak's build d5bdf59038f (1227_170309) | one user 26089, 13809, ..; 16 users 2122, 565, .. | 14 / 30 |
| with prefill's item 8, 3e0ba5e9657 (1227_165308) | both 2122, 565, .. | 30 / 30 |

- A freshly read prompt on the soak's build gives the soak's reply, its first 12 tokens and the 14 different ones. By the soak's seed its first one-user stretch of slot 2 ran straight behind the fresh prompt, so nothing was left over from other stretches.
- The two builds differ in the order in which prefill adds the experts' sums (chunks of 512 and 2,048). On the soak's build the first choice is a near tie (26089 at 14.43, 2122 at 14.39); with item 8 it is 14.02 against 14.68. 26089 leads straight into a cycle of 14 tokens.
- fp32 on the reply of the item 8 build, slot 2: KL 0.0070, top-1 98.8 % greedy; 0.0037 and 99.2 % at T = 1. The soak's own reply (14 tokens, on the old order of the sums) was **not** put through fp32: the host could not give the 100 GB asked for that pass (89 when idle), the soak no longer decodes greedily, and the final build's reply is judged. So the rule above was applied to the item 8 reply only.
- At T = 1 every slot has at least 36 different tokens in both programs on both builds; all logits of the one-user steps are finite.

**The soak's form from f9296ff232a on:** all slots sampled at T = 1 with a seed each, the limit of 20 unchanged. Before the first stretch every slot gives 32 tokens by either program behind freshly read prompts, and every later stretch has to begin with them: until then the soak took its first stretch as the reference and could not see a state that was wrong from the start. On a stand-in backend with such a fault planted the new form fails and the old one passes.
Greedy decoding is no longer in the soak. It is covered by tests/test_step16.py state (16 users' 4,096 greedy tokens repeated behind other steps, three users against the one-user program, 1227_162224) and on the server by serve/checks/determinism.py (half of its requests), stress.py and repeat_busy.py. None of these runs greedily for 30 minutes.

**The final build's soak in this form: passed** (1227_171537_soak, b65827b9127, arguments 30 5): 75,039 steps of 16 users, 7,237 of one, 772 stretches, 1,639 prompts, 97 long prompts read whole, 0 wrong, 32 fresh references. Different tokens in 256: 10 of the 16 one-user slots were counted (41 to 102), all 16 of the 16-user program (20 to 93; slot 1 has 20, exactly the limit).

### Not done: 8-bit routed experts in a few layers (on paper, 14:21Z; decided by the coordinator)
Asked because own_131k_b misses its top-1 bar by one position and the 4-bit experts make most of the formats' KL. The 16-user and prefill columns come from the agents of those programs.

| per layer | down projection only in bfp8 | all in bfp8 |
|---|---|---|
| an expert in one bank (124,416 B, 8 bursts now) | 161,280 B, 10 bursts | 235,008 B, 15 bursts |
| one user, 32,768 | +0.009 ms | +0.028 ms (bytes at 512 GB/s) |
| 16 users, 32,768, 134 different experts | +0.08 ms | +0.23 ms |
| prefill, chunk of 2,048 | +0.3 to 0.6 ms, 2 slots of L1 instead of 3 | +1.2 to 1.7 ms, only 1 slot fits |
| DRAM per chip | +151 MB: 16 layers in the 3,047 MB that are free less 500 | +453 MB: 5 layers |
| hours (90th percentile) | images 1 (2.5), one user 3 (7), 16 users 4 (9), prefill 5 (11), joint checks 2 (3) | prefill: not to be started |

Bound: with equal shares of the layers about 0.0012 of KL for either column, 4 to 8 of 154 misses, against a standard error of about 12 positions. So the bar stays missed. Down only takes 30 % of the experts' KL for 33 % of the bytes (older simulation, plain rounding), so it is not cheaper per gain.

### Older rows or arithmetic: the 30 misses that the formats do not explain. Rules, 14:23Z, before the run
On own_131k_b's reply (3,071 positions from 128,000) the simulation with all formats gives KL 0.01098 and 124 misses, the boards 0.01381 and 154. The simulation starts from fp32's rows of the first 128,000 tokens, only rounded; the boards from their own prefill. tests/test_rows.py runs the one-user program behind both: fp32's rows (rows_128000) in the boards' formats and memory, and the boards' own prefill, in one job.
Checks first: the loaded state is read back and has to be fp32's rows in bf16 / bfp8 bit for bit; the boards' own rows have to be near them in every layer (another angle or position would show as an error near 1). Then, in pairs over the same positions with the interval over blocks of 64:
- "older rows": KL behind fp32's rows is at most 0.0124, the middle, and the difference boards - fp32's rows is above zero by its interval.
- "arithmetic of decode": KL behind fp32's rows is above 0.0124 and its difference to the simulation is above zero by its interval. Then stage by stage against the simulation.
- anything else: not decided by this text, and said so. The misses are given beside it but do not decide: one run's misses move by about as many as are asked about.
The run from 128,000 by prefill is new too (before: 127,744 by prefill, then decode), so its difference to 1227_100104 shows how much such a change alone moves the numbers. Both states are kept: the simulation can go on behind the boards' rows on the host.

**Result (1227_142349, 57f8f17e203; both states checked in all 42 layers): older rows.** Mean over the 3,071 positions, +- as ref/on_state.py gives it over blocks of 64:

| fp32 against | KL | misses |
|---|---|---|
| the boards' decode behind fp32's rows | 0.01102 +- 0.00207 | 124 |
| the boards' decode behind their own prefill of 128,000 | 0.01420 +- 0.00202 | 142 |
| the same, earlier run (prefill to 127,744) | 0.01381 +- 0.00197 | 154 |
| simulation, all formats | 0.01098 +- 0.00202 | 124 |

Own rows less fp32's rows: +0.00318 +- 0.00101. Decode behind fp32's rows less the simulation: +0.00004 +- 0.00044, so decode's arithmetic adds nothing that this text shows, and nothing is to be fixed there. The misses move by 12 between two runs that differ only in where the prefill ends (KL +0.00039 +- 0.00038). The text's verdict stays as it is: failed.
The boards' own rows are off from fp32's by 0.2 to 0.8 % in layer 0 and by up to 14 % (latents, layer 33) further up. This run does not say which part of the prefill's error (its formats, its arithmetic) makes them.
