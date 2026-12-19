# Latent shortcut MoE (tt/moe)

Math: ARCH.md §5. TP=4 split: DESIGN.md. Results and open items are at the end of this file.

## Expert weight layout (decode and prefill share it)

Each chip holds its 1/4 hidden slice of every routed expert: hidden units `chip*1024 .. +1024`, which is 32 hidden
tiles `h`. A **unit** (e, h) is 48 contiguous tiles:

- 24 w1 tiles: `W1_e[h rows, k=0..23]`, shape [N=hidden, K=latent];
- then 24 w2 tiles: `W2_e[n=0..23, h cols]`, shape [N=latent, K=hidden].

Tiles are stored [N, K], in checkpoint orientation, and used with in1 transpose. The format is bfp8_b (1088 B per
tile). bfp8_b holds MXFP4 e2m1 values exactly, which was verified on the host. bfp4_b is also supported but is
lossy, with about 8.6% relative error per tile.

Bank `b` (0..7) holds hidden tiles 4b..4b+3, so its 4 units are contiguous. Expert e is at
`base + e*expert_stride + j*unit_bytes` in bank b:

- `unit_bytes` = 52,224 B;
- `expert_stride` = 4 × 52,224 = 208,896 B for bfp8;
- one layer is 855.6 MB per chip.

The device tensor is a ROW_MAJOR uint32 tensor `[512*8, expert_stride/4]` per chip, with row `r = e*8 + b`. In an
interleaved DRAM buffer, page r sits in bank r%8, so its row r//8 = e is at `e*expert_stride` in bank b. Streamer
jobs therefore address expert e as `base + e*stride` in the bank they read.

Host conversion uses `tt/moe/layout.py` and `tt/moe/bfp.py`. `bfp.py` is a vectorized port of tt-metal's
`row_scalar` packer: RNE, a shared exponent per 16-element face row. Its output matches the C++ packer bit for bit
(`tests/test_moe_bfp_host.py`).

- Run it with `python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.moe.layout --blocks all --threads 6`.
- It writes `cache/moe_experts_bfp8/bNN_c{chip}.bin`.
- It is resumable per block: each file is written to `.tmp` and renamed when complete.
- One block takes 86 s at 8 threads with 6 GB RSS. All 28 MoE blocks took about 1 h with 2 processes.
- `prepare_moe_weights` converts a missing block on demand.

## Decode stage interfaces (reusable headers, explicit CB ids and runtime args)

### `kernels/expert_stage.hpp`: routed experts

- **NCRISC** `nemo_moe::expert_reader<cb_w, tile_bytes, pkt_tiles, cb_w_tiles, U>(bank, w_base, unit_off, expert_stride, ids, ne)`
  - Streams the worker's U units of each selected expert from its bank.
  - Keeps 2 experts in flight, using NoC transaction ids 1 and 2.
  - Uses one-packet-with-state reads of pkt_tiles×tile_bytes (≤ 16 KB).
  - `ids` is an L1 pointer to the route record.
- **TRISC** `nemo_moe::expert_compute<cb_x, cb_w, cb_route, cb_a, cb_y, U>(ne)`
  - For each expert, per unit:
    - `a = w_e * relu(16 tanh(x W1_h^T / 16))^2` (custom_mm, Compact DEST layout, SFPU activation, routing weight folded in);
    - then `y += a W2_h^T`.
  - y is a [1,768] fp32 partial in 24 [1,32] tiles. DEST accumulates over the U units; the packer L1-accumulates over experts.
  - `cb_x` holds 24 bf16 [1,32] tiles and is not popped. `cb_route` holds 1 page and is not popped. `cb_y` is pushed once.
  - Define `NEMO_MOE_ACT_RND` to round `a` to 6 explicit mantissa bits before LoFi (see Accuracy).
- **Route record** (128 B, L1): uint32 `ids[16]`, then fp32 `wts[16]`.
- **Workers:** 8 banks × W workers. Worker (b, j) owns hidden tiles `4b + jU .. 4b + jU + U - 1`, with U = 4/W.
  `expert_op.worker_cores(mesh, noc, W)` picks the bank's optimal core and its nearest free neighbours.

### `kernels/router_stage.hpp`: router

- **TRISC** `router_scores<cb_logit, cb_bias, cb_p, cb_key>(n_tiles)`:
  - takes fp32 logits (unpack-to-dest fp32);
  - computes sigmoid (exact SFPU) and `key = p + bias`;
  - packs fp32 `p` and `key`.
- **DM, integer only** (the RISC-V cores have no FPU):
  - `router_local_topk(keys, p, n, id_base, cand)` writes a candidate record: top-10 by order-preserving key bits,
    ties to the lower id, NaN treated as +inf. The record is 48 words: `ord[16] | id[16] | pbits[16]`.
  - `router_finalize(cands, n_rec, route)` takes the top-10 over the candidate records and writes the route record
    with weights `p/sum*3.16` (softfloat).
- **TP use:** each chip scores its 128 experts (gate column split) and makes one candidate record. The records
  (192 B each) are all-gathered, and every chip runs `router_finalize` on the 4 records. This is exactly the global
  top-10. The multicast of the route record to the expert workers belongs to the fused program.

### `kernels/combine_stage.hpp`: combine

- **TRISC** `combine_local<cb_part, cb_out>(n)`: sums n worker partials. The [768] vector is viewed as one 32x32
  fp32 tile, with face 4 zero.
- **TRISC** `combine_chips_norm<cb_chips, cb_r, cb_sq, cb_s, cb_scaler, cb_g, cb_rn>(n_chips)`:
  - sums the 4 chip partials in chip order (so every chip gets the same bits);
  - applies RMSNorm (eps 1e-5) × routed_expert_norm weight;
  - outputs bf16 `rn` [768]: the up-proj input (192 per chip after the row split).

The fused framework moves the partials between chips. The test stands in for that with a reader that assembles
`cb_chips`.

## DRAM per chip (decode + prefill together, one copy)
Prefill v2 reads the decode-stage expert layout directly: `MoEWeights.experts` (from `prepare_moe_weights`) is THE
expert tensor, and the decode expert stage takes the same tensor (`w_base` = its buffer address). Do not call
`upload_experts` a second time for decode. Nothing in tt/moe is duplicated between decode and prefill.

Bytes per MoE block per chip, as `prepare_moe_weights` allocates them:

| tensor | shape per chip | dtype | bytes |
|---|---|---|---|
| experts (w1+w2, this chip's 1024 hidden) | 512 x 32 hidden tiles x 48 tiles | bfp8_b (1088 B/tile) | 855,638,016 |
| gate_t (output-column split: chip c = experts 128c..128c+127) | [3072, 128] | bf16 | 786,432 |
| down_t (output-column split: chip c = latent 192c..192c+191) | [3072, 192] | bf16 | 1,179,648 |
| up_t (N-sharded) | [192, 3072] | bf16 | 1,179,648 |
| shared w1 (N-sharded) | [3072, 1024] | bfp8_b | 3,342,336 |
| shared w2 (K-sharded) | [1024, 3072] | bfp8_b | 3,342,336 |
| routed_expert_norm, router bias rows | 768 / [32, 512] | bf16 / fp32 | 67,072 |
| **total** | | | **865,535,488** |

x 28 MoE blocks = 24.24 GB per chip (experts alone 23.96 GB) of the 34.26 GB (31.9 GiB) a chip has.
Note: the routed experts at bfp8 are ~24 GB/chip, not ~12 GB: 28 x 512 x 2 x 4096 x 768 / 4 chips = 22.5 G
parameters per chip, at 1.0625 B each. ~12 GB would need a 4-bit format; bfp4_b is lossy for e2m1 values under one
shared exponent (it keeps 3 mantissa bits relative to the block max: 0.5 and 1.5 next to 6 are lost), so it is not
the default. An exact 4.25-bit format would need a custom unpack (MXFP4 -> bf16 in the reader or on the SFPU).

Gate and down-proj are split by output column (lead's decision, shared with the fused decode layer): decode reads
1.97 MB instead of 7.86 MB per MoE block per chip, expected ~11.5 us per block at 512 GB/s (~0.32 ms per step over
28 blocks), paid for by an in-program all-gather of 512 logits and 768 latent values. Prefill computes its 128
logits / 192 latent columns per chip and all-gathers them (`router_logits`, `latent_x` in prefill.py); the test
prints the prefill time of both variants (measured: see Results).

## Integration notes for the fused decode layer
- Build every core set with `tt/fused/program.py` `crs()` (merged rectangles): launch cost scales with the number of
  CoreRanges (32 single-core ranges ~13.6 us per program, 8 rectangles ~1.5 us). All programs here do.
- The route record (128 B) and x (1.5 KB bf16) reach the expert workers best as ONE multicast from the router core
  (it already holds both after finalize); many small multicasts from many producers serialise at ~1.5 us each.
- Expert workers: 2 per bank on NOC0 (U=2), see Results.
- The router (~6.4 us on one DM core per chip: local top-10 of 128 + finalize) should run while the shared expert
  and the other dense MoE weights stream; it then costs nothing on the DRAM timeline.

## Decode role for the fused block (`tt/moe/role.py`, kernels `moe_{router,expert,combine,red}_role.cpp`)

Written against `tt/fused/program.py` (like `tt/gdp/role.py`); the framework (tt/fused/moe_ffn.py) wires it.
Inputs come from the framework's streamers, the output leaves as the chip's normed latent slice.

Data flow per chip (B tokens, [R,32] tiles, R/RT from `hub.rows_for(B)`):
1. J_gate (framework streamer) -> fp32 logits landing on the B ROUTER cores (`res.logits_off(n, rt)`, + `moe.sem_logits`).
   J_down -> bf16 x (1+6 rounded) on the RED core (`res.x_off(rank, n, rt)`, + `moe.sem_x`).
2. ROUTER t: sigmoid + bias (one SFPU pass for 4 tiles), local top-10 of the chip's EPC keys -> 192 B candidate record ->
   red core; red line-all-gathers the TP records over the fabric and multicasts the [TP][B] table to the routers (one
   multicast); each router k-way merges its token's TP records -> route record {ids, n, weights * 3.16 / sum} -> the
   lead combine core, which multicasts all B records to the experts (ONE multicast over the experts' bounding box).
   Inactive tokens (pos < 0, optional pos tensor) get n = 0 and a zero output row.
3. Red relays x (all-gathered over the fabric) to the experts: one multicast.
4. EXPERT workers (2 or 4 per DRAM bank, `dram_bank_cores`): union U of the routes; NCRISC streams each expert's
   units (2 x 48 or 1 x 48 bfp8 tiles) with two reads in flight; TRISC: h = x W1^T (custom_mm), a = round_srcb(relu(16
   tanh(h/16))^2 * w) in one SFPU pass, y += a W2^T (custom_mm, packer L1 accumulation, fp32); BRISC prepares the
   per-expert weight tiles (ring zeroed once, 3 rows per token written) and finally sends y's column slices to the
   combine cores.
5. COMBINE (NC = 8 / 12 / 24 cores, 24/NC latent tiles each): sums the NW fp32 partials (one SFPU pass per 8 DEST
   tiles) -> the red core's acc slot (own chip slice) or send buffer (other chips' slices).
6. RED: reduce-scatter of the latent over the fabric (each chip keeps its S = 24/TP tiles), s = sum, round(s^2) row
   sums by a LoFi ones-matmul (exact), stats all-gather, rs = rsqrt(mean + eps), rn = round_srcb(s * rs * gamma) ->
   `up_act_dest(chip)` (the framework's relay into the W_up job), bf16.

Constants (router bias, gamma) are one per-chip DRAM page per block, pre-expanded to [R,32] tiles on the host
(`MoEDecodeWeights.consts(R)`). Precision: the experts are mxfp4 in the checkpoint, so bfp8 weights carry at most 1+4
mantissa bits and LoFi is exact for them: HiFi2 (`hifi=True`, phase-major custom_mm_hifi2.h) gave bit-identical
results and cost +12 us at B=16, so LoFi is the default. Activations into every matmul are rounded to 1+6 bits.

Standalone test `tests/test_moe_role.py` (real block-3 weights, real u captured from the fp32 reference, logits and x
written to the landings, a sink Dest for rn; checks routes, pre-norm acc and rn against fp64, inactive rows):

| run | B | routes | acc rel / gain | rn rel / gain | span chip 0 (us) | expert phase (us) | expert DRAM floor (us) |
|---|---|---|---|---|---|---|---|
| TP=2 first version (moe_role1) | 1 | exact | - | 3.79e-3 / 0.9996 | 108 | 30 -> 71 | 32.6 |
| TP=2 first version | 16 | 15/15 exact | - | 3.84e-3 / 0.99995 | 956 | 104 -> 896 | 391.7 |
| TP=2, NC=24 (moe_role4) | 1 | exact | 3.30e-3 / 0.9967 | 3.79e-3 / 0.9996 | 72.9 | 18.5 -> 55.2 | 32.6 |
| TP=2, NC=24 | 16 | 15/15 exact | 3.17e-3 / 1.0018 | 3.84e-3 / 0.99995 | 515.5 | 22.3 -> 481.7 | 391.7 |
| TP=4, NC=24 (moe_role4tp4) | 1 | exact | 3.30e-3 / 0.9967 | 3.45e-3 / 0.99994 | 73.1 | 13.5 -> 51.5 | 32.6 |
| TP=4, NC=24 | 16 | 15/15 exact | 2.97e-3 / 1.0015 | 3.79e-3 / 0.99995 | 549.9 | 16.3 -> 481.9 | 391.7 |
| TP=4, NC=24, changed-rows weight fill, 2 workers/bank (moe_role7pb2) | 16 | 15/15 exact | 2.97e-3 / 1.0015 | 3.79e-3 / 0.99995 | 568.0 | 16.3 -> 454.9 | 391.7 |
| TP=4, NC=24, 4 workers/bank (moe_role7) | 1 | exact | 3.30e-3 / 0.9967 | 3.45e-3 / 0.99994 | 70.0 | 13.2 -> 47.0 | 32.6 |
| TP=4, NC=24, 4 workers/bank | 16 | 15/15 exact | 2.97e-3 / 1.0015 | 3.79e-3 / 0.99995 | 502.8 | 16.1 -> 443.4 | 391.7 |

Recommended: 4 expert workers per bank (`dram_bank_cores(mesh, 4)`, 32 cores): the expert phase is then DRAM-paced
(B=1: 33.8 us = 96% of the floor; B=16: 427 us = 92%, compute waits for weights 208 us) instead of unpack-paced
(2 per bank at B=16: 439 us, the reader waits 327 us for ring room). Chip spans include launch skew between chips
(the red core's wait for the other chips' partials), which the fused block does not have.

What changed between the first and current version: route records relayed by one core (one multicast instead of B),
one bbox multicast for x, SFPU work fused into single passes (full-sync DEST), host-expanded constants (the router
NCRISC spent ~12 us expanding the bias), the expert BRISC weight-tile fill (it zeroed 4 KB per expert and searched all
B x 10 route slots: at B=16 it, not DRAM, paced the workers: expert phase 780 -> 460 us), 24 combine cores.

Where the time goes (TP=4, current):
- B=1: head (routes at the experts) 13.5 us, overlappable with the mixer (the routed path depends only on u);
  experts 38 us vs a 32.6 us DRAM floor; tail (combine, reduce-scatter, norm) 21.6 us, which includes the
  cross-chip waits of a standalone launch (chip launch skew: the red core waits 8 us for the other chips' partials).
- B=16: experts 466 us vs 392 us: the expert TRISC is the bound (the reader waits for ring room 420 us): with R=8,
  RT=2 every weight tile is unpacked twice (custom_mm takes at most 8 activation rows), ~1.9 us per expert per row
  tile per worker. 4 workers per bank halve each worker's tiles: 427 us (table above).
  The tail at B=16 includes ~40 us of launch skew between the chips in the standalone test.

Open items: the tail's red-core norm (~8-10 us at B=16) could run on the combine cores (each owns its tiles) with
only the row-sum stats through the red core; the 1-µs-scale semaphore hops between roles remain.

## Prefill API (`tt/moe/prefill.py`, v2: everything on device, no host round trip)

```python
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import moe
w = moe.prepare_moe_weights(mesh, block)   # fmt="bfp8", expert fidelity "hifi2"; cached on disk (layout files +
                                           # common.cached); converts the block's experts first if missing
z = moe.moe_prefill(w, g, u)  # g, u replicated bf16 [1,1,T,3072], T % 32 == 0
                              # -> per-chip partial [1,1,T,3072] bf16 = routed + shared, before the block's all-reduce
```

The routed-latent all-reduce happens inside `moe_prefill`. Steps (stage names as in the test's profile):

1. `latent_x`: x = u W_down^T, each chip its 192 columns (HiFi4), all-gather -> [T, 768], row-major.
2. `router_logits`: fp32 logits, each chip its 128 experts (HiFi4), all-gather -> [T, 512].
3. `router_topk_bucket` (`kernels/prefill_router_{reader,compute,writer}.cpp`, one generic_op, token tile rows split
   over the cores): sigmoid + bias in fp32 on the SFPU; per token top-10 (ties to the lower index) and weights
   p/sum*3.16 on the DM core (router_stage.hpp TopK); route records and per-expert token buckets in DRAM (counts per
   router core and expert group, lists of (t*16+slot, weight)).
4. `experts` (`kernels/prefill_moe_{reader,compute,writer}.cpp`, one generic_op on all 110 cores): core g owns
   experts [512g/110, 512(g+1)/110); reads the buckets, the decode-layout weights (bfp8) and x rows; per chunk of
   <= 6 row tiles: tilize, H = relu(16 tanh(X W1^T/16))^2, Y = (H W2^T) * routing weight (HiFi2, fp32 DEST),
   untilized and scattered as bf16 rows to ys[slot*T + t].
5. `slot_sum` (`kernels/prefill_slotsum_*.cpp`): acc[t] = sum of the 10 slot rows, fp32 tiles.
6. `all_reduce_latent` (fp32), `norm_up`: RMSNorm (routed_expert_norm), mesh_partition to 192 latent per chip,
   times the row-split W_up.
7. `shared`: W1s column-split, relu(16tanh)^2, W2s row-split, bfp8 weights at HiFi4 (HiFi2 biased the output by
   -0.65%, and no norm follows).

`moe_prefill_v1` (host routing plan, ttnn gather/combine) is kept for comparison only (`--impl v1` in the test).

## Tools

Offline kernel compile check (no device, seconds; a device-side compile error is a TT_THROW that makes devjob.sh reset
the boards): `python $M/tt/moe/kcheck.py {compute|ncrisc|brisc} KERNEL.cpp --ct CT,ARGS [--define NAME=VAL]`
(an interleaved-DRAM TensorAccessorArgs is the two words `2,PAGE_BYTES`; compute checks all 3 TRISCs).
Named compile-time args (fused-program kernels): `--named moe_R=8,moe_RT=2,...,trace_addr=0`.

## Results

### Decode expert stage
Block 3, 10 random experts, real weights, standalone generic_op on a 1x2 card, trace of 200 ops. "host" = trace time
per op (includes ~3-6 us of program launch that a fused layer does not pay); "device" = wall-clock span of the
slowest chip from the first kernel start to the last write (AICLK 1.35 GHz); read stream = median per-worker time
from first to last weight packet. Floor = 16.71 MB/chip / 512 GB/s = 32.6 us.

| variant | host us | device span us (chip0/chip1) | reads done med/max us | read rate (all workers) |
|---|---|---|---|---|
| NOC0, 4 workers/bank (U=1) | 46.4 | 40.5 / 44.5 | 33.6 / 38.9 (chip0) | 435 / 397 GB/s |
| NOC0, 2 workers/bank (U=2) | 44.0 | 43.5 / 37.0 | 32.8 / 34.5 (chip1) | 411 / 490 GB/s |
| NOC0, 1 worker/bank (U=4) | 42.8 | 41.7 / 41.6 | 33.5 / 34.0 | 498 / 499 GB/s |
| NOC1, 2 workers/bank | 59.4 | 58.7 / 54.1 | 41.6 / 56.2 | 300 / 327 GB/s |
| NOC0 4/bank, ne=5 | 26.9 | 22.3 / 25.4 | | floor 16.3 us |
| NOC0 4/bank, ne=1 | 15.0 | 10.0 / 9.8 | | floor 3.3 us |
| NOC0 4/bank, standard [E,N,K] tensor access (timing only, earlier run) | 56.7 | | | |

Where the gap goes (device span vs 32.6 us floor):
- The weight stream itself is at the floor with one reader per bank: 33.0 us = 498 GB/s (97% of 512).
- Compute tail after the last packet: one worker per bank computes 192 tiles per expert at ~26 cycles/tile, a bit
  slower than its bank streams, so it ends 7.4 us after the reads (cb_w holds 2 experts). Two workers per bank halve
  the compute (tail ~2.5 us); four workers lose more to imbalance between workers of a bank (one slow worker sets the
  span: reads max 38.9 vs median 33.6 us).
- Prologue: every worker reads the route record and x from bank 0 (0.5-4.4 us). In the fused layer these come by
  multicast from the router core, so this goes away.
- Fixed cost: ne=1 still takes ~10 us of span (prologue + one expert's latency + tail).
- Recommendation for the fused layer: 2 workers per bank on NOC0 (U=2): read stream ~33 us + tail ~2.5 us.
  NOC1 is clearly slower for these bank-local reads.

Accuracy vs fp64 golden of the same bf16 x (sum over 32 workers and 2 chips of a card): per-core PCC 0.99999,
routed latent PCC 0.999994, rel 9.3e-3, gain 0.991 (identical for all worker splits; custom_mm is LoFi only). The
gain bias comes from LoFi truncation of the activations; it is a near-uniform scale of the routed sum, which the
routed_expert_norm RMSNorm divides out, so the direction error left is ~3.5e-3 (bf16 level). Rounding the activation
to 6 mantissa bits (NEMO_MOE_ACT_RND) gives rel 6.3e-3 at gain 1.0055, i.e. the same direction error: kept off.

### Router stage
16 random seeds against fp32 torch: selected ids exact and equal to fp32 top-10 in all seeds (smallest 10th/11th
margin 2e-4), p rel err 2e-7, weights rel err <= 2.6e-7. DM wall clock (AICLK ticks): local top-10 over 4 x 128
keys 22-26K (one chip's 128: ~4.3 us), finalize over 40 candidates 2.9K (~2.1 us; k-way merge of the sorted
records, was 4.0-5.0K with insertion; most of the rest is the softfloat weight normalisation), one-level 512 +
finalize 13.4-16K. -O3 and -Os give the same time. The scan is bound by L1 loads (~20 cycles per rejected key) and by
insertions; in the fused layer the router runs while the shared expert streams (~13 us of DRAM time), so it is
hidden as long as it stays under that.

### Combine stage
rn rel err ~1.9e-3 (bf16 level), gain 1.0000-1.0008. Local sum of 32 partials ~770 ticks; chips -> rn ~2750 ticks.

### moe_ffn in the whole decode step (B=1): critical path and fixes

Traced step at 2774ddf (tests/diag_moe_step.py: NEMO_STEP_TRACE=1 plus every program's per-core marks), medians over
28 programs x 4 chips, us from the program's first mark, slowest core of each role. Program 95.6 us vs a 49.7 us
DRAM floor (17.1 streamed + 32.6 for 10 experts).

| phase | milestone | us | step |
|---|---|---|---|
| head | u relayed / at the streamers | 6.0 / 7.2 | hub pre-read + relay |
| | J_gate logits at the router | 9.4 | 2.2 |
| | sigmoid + bias (router TRISC, 4 tiles) | 13.0 | 3.6 |
| | local top-10 of 128 keys (router BRISC) | 17.6 | 4.6 |
| | all chips' candidates back (red fabric all-gather, slowest chip) | 21.8 (17.7-25.7) | 4.2 |
| | merge + route sent / relayed by the lead combine core | 24.8 / 26.4 | 3.0 + 1.6 |
| experts | experts start -> reads done | 26.5 -> 68.6 | 42.1 (floor 32.6) |
| | partials sent | 72.8 | 4.2 |
| tail | combine / acc reduce-scatter | 75.5 / 79.0 | 2.7 / 3.5 |
| | red s, sq, row-sum stats / stats all-gather / rs + norm | 82.6 / 85.3 / 87.8 | 3.6 / 2.7 / 2.5 |
| | rn -> relay -> act2 at the streamers / W2s,W_up done / z / CCL | 90.2 / 93.1 / 94.3 / 95.6 | 2.4 / 2.9 / 1.2 / 1.3 |

All streamer weights (gate, down, W1s, W2s|W_up) are read by 18.2 us: the shared/gate DRAM work is inside the head,
and expert DRAM is idle for 26 us. Experts: the readers wait for ring room 24.9 us, compute waits for weights 9.5 us:
per expert per worker compute (~3.25 us, 96 bfp8 tiles unpack-bound) equals the per-expert DRAM time (3.26 us), so
the two do not overlap cleanly. A 65 us program needs: head <= the 17 us of streaming it overlaps, experts
DRAM-paced (~34-36), tail <= ~14.

Fixes (expected per program; measured below):
1. 4 expert workers per bank (`NEMO_MOE_EPB=4`, `moe_bank_cores`: streamers then on the free cores nearest their
   bank): halves compute per worker, expected experts 46 -> ~36 us. Layout: fits at B=1 with the fused-MQA rows;
   at B=16 no 12-core hub rectangle remains (bank rows hold 4 experts + 4 GDP streamers; rows 2/5/8 are MQA's), so
   B=16 keeps 2 per bank.
2. Router K-split (`router_split`: 4 sub-routers per token at B <= 2, 2 at B <= 4): sigmoid and scan on 32 experts
   each, sub-router 0 merges the TP x NSUB records. Expected head -5.5 us.
3. Red TRISC (sq as an fp32 CB: one pack format, inits hoisted), combine inits hoisted, route record multicast
   straight to the experts at B=1. Expected -3 to -4 us.
4. Program landings + entry handshake for logits/x/cand/routes/acc/stats (L1 contract: -102 KB of residents at B=16).

Measured (test_moe_ffn, real block 3, TP=4; us/program; A/B inside one job, since B=16 moves by ~15 us between jobs):

| change | expected | measured | accuracy | state |
|---|---|---|---|---|
| fixes 2+3 (router K-split at B=1, red/combine trims) | head -5.5, tail -3 | in-step 96.1 -> 93.0 (head 26.5 -> 23.4) | unchanged | default |
| EPB=4 | experts -10 | experts -3.3, head +3.1 (gate streamers off the bank rows), program +1.7 | unchanged | opt-in |
| SFPU passes over the occupied rows only (`NEMO_MOE_SFPU_ROWS`) | experts -8..-10 (B=1) | B=1 93.1 -> 89.4 (moe_rows2; first version FAIL, see below); B=16 445.9 -> 433.1 (moe_rows) | identical | default (314a60d) |
| tail as one all-gather at B=1 (`NEMO_MOE_TAIL_AG`) | -3 | 93.1 -> 90.5 (moe_tailag); with SFPU rows 87.9 (moe_rows2) | identical (z rel 1.01e-3, gain 1.00001) | default (ad4a3a8) |
| weight ring depth (`NEMO_MOE_WRING`, experts of 96 tiles) | B=1 experts -5..-7 | B=1 ring 2/3/4: 87.94 / 83.96 / 83.70; B=16 ring 2/3: 441.0 / 434.4 (moe_wring) | identical | default 3 (16e3ebf); buckets 1,16 at ring 3 run clean (moe_wringbk3 at 7166de6): step B=1 5.218 -> 5.104, B=16 16.223 -> 16.097 ms/step vs ring 2, switching KL identical (mean 4.09e-4, max 5.64e-3, top1 36/36) |

### B=1 gap by part at the current defaults (moe_b1head trace b1h.pt, re-read; medians over 28 programs x 4 chips)

In-step span 80.9 us (83.8-84.1 us/program with the launch gap) against a 49.7 us DRAM floor (17.1 streamed + 32.6
experts). The 31 us gap, by where DRAM is idle or slow:

| part | span (us) | us | floor (est.) | note |
|---|---|---|---|---|
| streamers' reads (8.77 MB) | 0.3 -> 16.3..20.8 | 20.5 | 17.1 | in the head, overlapped by the route chain |
| head after the streamers | 20.8 -> experts go 23.1 | 2.3 | 0 | DRAM idle: route chain still running |
| experts (10, 2 workers/bank) | 23.1 -> reads done 60.9 | 37.8 | 32.6 | 442 GB/s; reader ring-room wait 7.1, unpacker weight wait 10.6 (both wait: alternating) |
| tail | 60.9 -> CCL done 81.2 | 20.3 | ~9 | DRAM idle |

Head chain (per-core mark differences): logits at the routers 10.5, sigmoid 0.9, local top-10 of 32 keys 2.1, candidate
all-gather 4.3 (includes cross-chip skew), merge of 16 records + softfloat weights 3.6, route multicast 1.4 (seen by
the experts ~1.1 after). Tail chain: last expert compute 1.7, y slices to 24 combine cores 1.9 (48 NoC commands),
combine 1.9, RED all-gather 3.4, RED TRISC (sum, squares, row sums, rs, norm) 4.3, rn to the streamers 1.7, w2up 2.9,
z + CCL 2.5. No single part is above ~4 us; every MoE-owned one is 1.5-3 us above its floor.

Packer "W2 prologue" (moe_pk, 384be44): at B=1 the packer's W2 time is 24.5 us per expert core, of which the y pack
loop is 6.3 and the epilogue 0.1, so ~18 us falls in the prologue (pack reconfig to cb_y, init_short, l1_acc on). That
equals math's W1 time (19.1 us = the unpacker's weight wait 9.6 + its W1 10.3): the packer RISC issues its W1 packs
(tile_regs_wait is a Tensix SEMWAIT, not a RISC stall) and blocks at the first RISC-visible sync after them, the
reconfig's STALLWAIT, until math's W1 has committed. So the prologue time is the packer waiting for W1, not packer work,
and is not a separate gap. Confirmed by moe_pk2 (run inside job moe_final2): of the packer's 24.5 us in W2, pack_reconfig_data_format takes 16.2, init_short 0.1, l1_acc 0.1, against math's W1 18.7 us.

Router finalize (`NEMO_MOE_FINAL2=1`, fb5c4590618; job moe_final2): the largest bounded MoE-owned item on a chain
while DRAM is idle. Tournament merge of the TP x NSUB records (merge_tree.hpp: log2(16) = 4 node replays per pick
instead of 16 head compares; same picks, host check tests/host_merge_tree.cpp, 500K random cases) and, at B=1, a
two-phase route record: ids + n multicast first (the expert readers need only those), the softfloat weight
normalisation after, in a second write that only the expert BRISC waits for (its weight tiles are needed after the
first expert's weights arrive). Expected: experts go -1.9 us (merge -0.6, softfloat off the path -1.3), program
-1.9 us, -0.05 ms/step at B=1; bit-identical (routes, z, logits). Measured (moe_final2, fb5c4590618):
- bit-identical: z sha1 equal at B=1 and B=16, whole-step logits sha equal (f19478f37d90802d, 16 steps);
- router: merge 3.58 -> 2.00 us (tree merge, now without the softfloat); ids sent 0.71 us later; softfloat weights 1.65 us,
  off the path; expert readers start 23.0 -> 21.6 us;
- but the expert TRISC started later (23.1 -> 24.0 us): the expert BRISC pushes ctl {|U|} only after its route wait,
  which now waited for the weights. Compute paces the experts phase (span 36.5 us for 10 experts), so reads done went
  60.9 -> 62.3 and the program got slower in-step (span 80.9 -> 81.6); whole step 5.296 -> 5.304 ms (noise level);
  test_moe_ffn B=1 83.92 -> 84.76, B=16 425.4 -> 419.8 us (replays differ).
- Fix (28d8c845986): the expert BRISC builds the union and pushes ctl and x on the ids and waits for the weights only
  before the weight tiles. Expected: compute start ~22.1 (-1.0 vs default), program -1..-1.4 us.
- Measured with the fix (moe_final3, 28d8c845986): bit-identical again (z sha1 b2461feddc191ae6, logits sha
  f19478f37d90802d). Expert readers start 22.6 -> 21.1 us and the TRISCs 23.1 -> 21.6 (-1.5), against b1t0 (default,
  moe_tail1). But reads done is 61.0 -> 61.5 and the program end 81.2 -> 81.4. The readers' ring-room wait grows
  7.1 -> 8.9 us and the unpacker's weight wait stays 10.6 us. The experts phase does not shorten when it starts
  earlier: the 3-expert ring and the per-expert compute pace it, not its start. Whole step, two alternating pairs:
  5.294 / 5.295 default vs 5.299 / 5.301 FINAL2 (+0.005 ms, noise). test_moe_ffn B=1 84.31 us. Not flipped: no gain.
  The tree merge alone (-1.6 us on the router) stays opt-in under the flag.

NCF_W2UP_STAGE=1 (framework flag, measured here): whole step B=1 5.304 -> 5.251 ms (-0.053 ms, ~-1.9 us/program;
expected -1.8 from moe_w2gate4), logits sha identical.


moe_tail1 (14e53b5e94f, B=1, us/program from test_moe_ffn's timed replays; whole step = test_decode_step 1 16):

| run | stage us/program | z sha1 | whole step ms | logits sha |
|---|---|---|---|---|
| default | 83.73 | b2461feddc191ae6 | 5.295 | f19478f37d90802d |
| NEMO_MOE_RED2=1 | 82.77 | same | 5.276 | same |
| NEMO_MOE_NC1=12 | 84.19 | same | 5.301 | same |
| NEMO_MOE_NC1=8 | 84.76 | same | - | - |

In-step trace (b1t0 default vs b1t1 RED2 + NC1=12; medians over 28 programs x 4 chips): RED TRISC start -> rn DEST
start 4.9 -> 4.2 us (stats 2.8 -> 2.3, norm 1.5 -> 1.3). NC1=12 puts the combine 0.6 us later (combine BRISC done
66.5 -> 67.1), which offsets most of it in that run. RED2 is bit-identical: the kt=24 K-block keeps the 24 kt=1
calls' accumulation order, and rs in the norm passes gives the same fp32 values as the rs pack round trip. Its
whole-step gain (-0.019 ms, -0.7 us/program) is at the low end of the -0.8..-1.5 expected, because the rs pass it
removes cost only ~0.2 us and the single kt=24 matmul saves ~0.5 us of the stats. A.2 by fewer combine cores fails: per-core combine work
grows faster than the send shrinks.

Tail options at B=1 (20.3 us with DRAM idle, chain floor ~9 us; x 28 programs = ~0.3 ms/step), bounded before building:

| option | hop: measured -> floor | expected per program | hours (est.) | state |
|---|---|---|---|---|
| A.5 RED TRISC: row sum as one kt=24 matmul, rs inside the norm passes (`NEMO_MOE_RED2=1`) | 4.3 -> ~1.5 | -0.8..-1.5 us | 1.5 | measured (moe_tail1): -0.96 us/program (stage), -0.019 ms/step, bit-identical (z and logits sha); default on (NEMO_MOE_RED2=0 restores) |
| A.2 y slices: fewer combine cores at B=1 (`NEMO_MOE_NC1` 12 / 8) | send 1.9 + combine 1.9 -> ~1.6 | -0.3 (send -0.7, combine +0.4) | 0.2 | measured (moe_tail1): +0.46 (12) / +1.03 (8) us/program, step +0.006 ms (12): rejected, default stays 24 |
| A.2 stateful NoC commands for the y slices | send 1.9 -> ~1.4 | -0.3..-0.5 (the coordinate changes per write, the two barriers stay) | 0.5 | not built (revised down from -1.0) |
| A.1 weights pushed per unit (last expert's compute overlaps its second unit's read; `NEMO_MOE_UPUSH=1`) | 1.7 -> ~1.0 | -0.3..-0.5 | 0.5 | measured (moe_upush): drain 1.7 -> 1.3, program end -0.3 in-step, stage -0.65 us, whole step -0.010 ms (2 pairs); bit-identical B=1/16; default on (NEMO_MOE_UPUSH=0 restores) |
| A.6 rn to the streamers (rn sent per 3-tile norm pass, the first half overlapping the second pass) | 0.5-0.8 -> ~0.4 | -0.2 (-0.006 ms/step) | 1 | not done (bound too small for 1 h; lead's call): re-bounded below |
| A.7 NCF_W2UP_STAGE=1 (framework flag, W2s before rn) | w2up 2.9 -> ~1.1 | -1.8 (moe_w2gate4 standalone) | 0 | measured B=1 -0.053 ms/step (moe_final2); B=16 three alternating pairs +0.057 / -0.173 / -0.058 ms (moe_w2up16, moe_w2up16b); logits sha equal at both; default on (=0 restores) |
| norm after up: z = rs * W_up(gamma * s), W_up in parallel with the stats | ~2 off the chain | -2 | 2 framework + 0.5 | not built (needs a streamer epilogue scale; not bit-identical) |
| B: next GDP mixer's first blocks prefetched by the MoE readers into GDP's ring during the tail | DRAM idle 20 us | <= -9.8 us per GDP after a MoE (12 blocks x 32 cores x 13 KB), <= -0.27 ms/step, realistic ~-0.18 | 6-8 + a shared resident arena (~6) | not done: the 156 KB/core resident ring does not fit the L1 contract next to bucket 16 (30.6 KB static-CB margin at 1M); pf_moe placed nothing because the GDP streamer cores are the MoE's own expert and streamer cores |

The chain items together (A.1, A.2, A.5, A.6, A.7) bound at ~-5..-6.5 us/program, -0.14..-0.18 ms/step.

moe_upush (0daed6433e0): `NEMO_MOE_UPUSH=1` is bit-identical (z sha1 B=1 b2461feddc191ae6, B=16 ae1c42068ae9f314,
logits sha f19478f37d90802d). test_moe_ffn B=1 83.82 -> 83.17 us; B=16 421.44 (U = 1 at B=16: one unit per expert,
the same pushes). Whole step B=1, two alternating pairs: 5.295 / 5.295 -> 5.285 / 5.286 ms (-0.010 ms, ~-0.35
us/program). In-step (b1u1 vs b1t0): reads done 61.0 -> 61.1, expert compute done 62.7 -> 62.4 (drain 1.7 -> 1.3),
program end 81.2 -> 80.9; the unpacker's weight wait 10.6 -> 10.2 us.

A.6 re-bounded (moe_final2 trace, B=1 FINAL2): the "rn -> streamers 1.7 us" hop is mostly the RED TRISC's norm passes.
The TRISCs' 0x304 mark (rn pushed, 75.0 us) is taken when the RISCs have issued the passes, not when the Tensix has
finished them (the packer RISC does not block on tile_regs_wait). The RED BRISC starts its rn DEST at 75.7 us. The
streamers' w2up writer sees the semaphore at 76.2 (first core) to 76.5 (last core). The send itself is 0.5-0.8 us:
12 KB multicast to the streamer box, write barrier, semaphore multicast and the streamers' poll. Sending the first
3-tile pass while the second is computed hides only the first half's write (~0.2 us). The barrier and the semaphore
stay. -0.2 us/program x 28 = -0.006 ms/step for ~1 h (new RED op, per-pass cb_rn pushes): not built.

### B=1 by part with every flip on (moe_allf at b0de47e5a37; RED2, UPUSH, NCF_W2UP_STAGE default on)

Whole step B=1, two alternating pairs: all flips on 5.208 / 5.208 ms vs all off (`NEMO_MOE_RED2=0 NEMO_MOE_UPUSH=0
NCF_W2UP_STAGE=0`) 5.296 / 5.295 ms: -0.088 ms/step (-3.1 us/program). Logits sha equal (f19478f37d90802d).
test_moe_ffn B=1: 80.71 us/program (83.7-83.9 before), z sha1 unchanged. B=16: z sha1 unchanged; whole step 17.581 ms,
logits sha 6b60437d3ee43827. 1M build (decode_build_ctx 16 1048576, fused B=16 + qlnx): PASS. Bucket-16 static-CB
margin 30.6 KB (mqa_mixer.p1 sets it, not the MoE); bucket-1 margin 200.4 KB.

In-step trace (b1all vs b1off; medians over 28 programs x 4 chips): span 81.2 -> 78.6 us against the 49.7 us DRAM
floor (17.1 streamed + 32.6 experts).

| part | span (us, all on) | us | floor | gap | all off | what is left |
|---|---|---|---|---|---|---|
| streamers' reads (8.77 MB) | 0.3 -> 16.3..20.8 | 20.5 | 17.1 | 3.4 | 20.5 | framework streamers (route chain overlaps it) |
| head after the streamers (route) | 20.8 -> experts go 23.2 | 2.4 | 0 | 2.4 | 2.6 | starting the experts earlier does not shorten them (FINAL2, moe_final3) |
| experts (10, 2 workers/bank) | 23.2 -> reads done 61.2 | 38.0 | 32.6 | 5.4 | 37.9 | reader ring-room wait 7.0, unpacker weight wait 10.2: ring 3 + per-expert compute pace it |
| tail: last expert compute | 61.2 -> 62.4 | 1.2 | ~0.8 | 0.4 | 1.5 | UPUSH done |
| tail: y slices + combine | 62.4 -> 66.3 | 3.9 | ~1.6 | 2.3 | 4.1 | stateful NoC -0.3..-0.5 |
| tail: RED all-gather | 66.3 -> 69.6 | 3.3 | ~2 | 1.3 | 2.9 | fabric latency + chip skew |
| tail: RED TRISC + rn DEST start | 69.6 -> 74.0 | 4.4 | ~1.5 | 2.9 | 4.9 | RED2 done; norm-after-up -2 (not bit-identical) |
| tail: rn to the streamers | 74.0 -> 75.0 | 1.0 | ~0.4 | 0.6 | 1.1 | A.6 -0.2 |
| tail: w2up after rn | 75.0 -> 75.6 | 0.6 | ~0.3 | 0.3 | 2.9 | W2UP_STAGE done |
| tail: z + CCL | 75.6 -> 78.6 | 3.0 | ~2 | 1.0 | 2.5 | framework CCL |

The largest remaining gap is the tail: 17.4 us with DRAM idle against a ~9 us chain floor (8.4 us gap). Within it no
hop is above 2.9 us over its floor. Next is the experts phase: 5.4 us over the DRAM floor.

Remaining B=1 options, bounded and not done (the owner's direction: time goes to card-scored evals unless an item is
bounded above ~0.1 ms/step):

| option | bound per program | ms/step (x 28) | hours (est.) | why not done |
|---|---|---|---|---|
| norm after up: z = rs * W_up(gamma * s), W_up in parallel with the stats | -2 us | -0.056 | 2.5 | below 0.1 ms/step; not bit-identical |
| ring 4 at B=1 (ring 2 -> 3 gave -0.114 ms/step) | -1..-2 us | -0.03..-0.06 | 0.5 + 1M L1 check | below 0.1 ms/step; +104 KB of cb_w per expert core |
| A.2 stateful NoC commands for the y slices | -0.3..-0.5 us | -0.01 | 0.5 | below 0.1 ms/step |
| A.6 rn sent per norm pass | -0.2 us | -0.006 | 1 | below 0.1 ms/step |
| FINAL2 (router tree merge + two-phase route) | measured +0.005 ms/step | 0 | built | no gain: the experts phase is not start-bound (stays opt-in) |
| B: next GDP mixer's first blocks prefetched during the tail | <= -9.8 us per GDP after a MoE | <= -0.27, realistic ~-0.18 | 6-8 + shared resident arena ~6 | blocked by L1: bucket-1 residents 318.2 of 320 KB, bucket-16 static-CB margin 30.6 KB at 1M vs a 156 KB/core ring |

### B=16 in the whole step: compute-bound experts (moe_b16tr, moe_b16tr2)

In-step trace (tests/diag_moe_step.py 16 4, ctx~21; a67cb07 adds a BRISC value record per expert core: experts read
and (expert, row tile) touches). Ring 3, medians over 28 programs x 4 chips, us from the program's first mark: u at the
streamers 28.2, logits 42.1, local top-k 50.6, all candidates 63.4, route relayed 67.6, experts go 70.5, reads done
316.1, program 406 (moe_b16tr2; 390.6 in moe_b16tr: ~15 us between jobs). Expert compute never waits for weights
(0.1 us); the reader waits 108 us for ring room (200 at ring 2): the experts phase is compute-bound in every layer.
Correction (moe_prof16): the 0.1 us was the math thread's record; only the unpacker (TRISC0) waits in cb_wait_front.
Its weight wait, re-read from the same traces: 9.8 us at ring 3 (24.6 at ring 2, 6.0 at ring 4) of a 227 us compute
span, so EPB=2 stays compute-bound. At EPB=4 it is 58-72 us of 204-215 (next section).

Compute per touch (one worker, EPB=2: 96 bfp8 tiles, each unpacked once per row tile it serves): 3.35 us (fit
3.58 x touches - 18), i.e. ~47 cycles per tile: unpack-bound. The FPU alone (LoFi, R=8: ~4 cycles per tile) would be
0.28 us. The test's replayed tokens touch fewer experts (union 65.2, touches 85.6 per layer) than the served routes
of decode_routes (union 116.1, touches 136.8).

At the decode_routes routes (B=16, per step, experts only) the hardware floor is DRAM, 10.60 ms (union x 3.26 us);
the FPU term (touches x 0.28 us) is 1.09 ms and does not bind. The unpacker pace of the current kernel layout (3.35 us
per touch on 16 workers) is a gap, not a floor: 12.83 ms at EPB=2 (28/28 layers above DRAM), 10.60 ms at EPB=4
(touches x 1.68 us < DRAM in every layer), so EPB=4 at B=16 is the fix for it. Bounds: EPB=4 at B=16 -79.8 us/program (-2.24 ms/step); a faster head
merge <= 19.9 us/program (local top-k -> experts go; the candidate all-gather is 12.8 of it), <= 0.56 ms/step.

Ring 4 vs 3 (moe_b16tr2, one job): MoE 406.4 -> 398.3 us/program, step 20.655 -> 20.465 ms. L1 on paper at B=16:
~931 KB of CBs on an expert core (landings 334, part 96, ring 408, rest 93) vs ~1005 KB below the lowest resident;
does not fit with EPB=4 (part 192 KB) nor with the routes-dump landing (526 KB). Buckets 1,16 at ring 4 PASS
(moe_b16tr, KL mean 2.71e-4, max 6.0e-3).

### B=16 with 4 expert workers per bank (`NEMO_MOE_EPB16=4`, default since a654a42; moe_epb16 at 8a4390d)

Layout: the MoE streamers no longer fit on the bank rows, so `moe_fixed_cores` lets the hub avoid only the expert
cores (= the dense/GDP streamer cores) and `moe_layout` reserves the router rectangle (2x8) before placing the 24
streamers around hub and routers; 12 combine cores (CT=2). Every other layout (B=1..8, B=16 EPB=2) is unchanged
(host probe with a stub ttnn). Static CB end 1059776 B (moe_ffn.p1, core (6,0)): margin 157.1 KB to top - 320 KB
(253.1 at EPB=2).

| run | EPB=2 | EPB=4 | accuracy |
|---|---|---|---|
| test_moe_ffn --batch 16 (us/program) | 427.20 | 381.34 (-45.9) | bit-identical (z gain 1.00022, routes 15/15) |
| in-step MoE (diag_moe_step 16, us/program, mean of 28) | 404.9 | 372.9 (-32.0) | step-1 KL 1.61e-4 both, greedy 4/4, inactive rows ok |
| in-step decode step (ms) | 20.637 | 19.551 (-1.086) | |
| test_decode_buckets 1,16 at EPB16=4 | | B=16 15.223, B=1 5.083 ms/step | switching KL mean 3.15e-4, max 6.0e-3, top1 36/36 PASS |

Expected -74 us/program (touches x 1.68 us); measured -32 in the step. Compute per touch went 3.35 -> 2.87 us, not
-> 1.68: the fit over the 28 layers is 3.56 x touches - 15.6 (EPB=2) and 3.29 x touches - 33.5 (EPB=4), so about
0.48 us per touch scales with the weight tiles (48 per unit) and ~2.4 us per (expert, row tile) does not (per expert
and row tile: 24 L1-accumulating packs of y, the activation SFPU pass, unpacker/packer re-inits). The reader's
ring-room wait fell 110.7 -> 23.3 us and compute still never waits for weights (0.1 us). At the decode_routes routes
this gives touches x 2.87 = 393 us/layer vs 378.5 DRAM (EPB=2: 458): -65 us/program, about -1.8 ms/step. The next
gap is that per-touch fixed cost. Head: experts go 71.3 -> 64.7 us (router rectangle moved next to the streamers).

The standalone run at EPB=4 looked below its floor (381.3 vs 418.6 us, as if 562 GB/s): the byte count was wrong,
not the DRAM. test_moe_ffn's floor counted the experts of the checked run (123), but its us/program is the mean over
200 timed replays on an evolving residual state (each run's partial feeds the next run's u), whose routes differ: the
last replay's device span was 413.0 us against ~447-470 us for the checked run at the same layout. The test now also
prints the last replay's experts (BRISC value record), span and floor (like for like); the in-step numbers above take
experts and span from the same replay and are all above DRAM.

### B=16 experts phase at EPB=4 vs the DRAM floor (moe_prof16 at 02fba54, `NEMO_MOE_PHASE_PROF=1`)

In-step trace, medians over 28 programs x 4 chips; the floor is the most experts any core of the chip reads x 3.26 us:

| trace | reads phase (first go -> last reads done) | floor | ratio | unpacker weight wait | reader ring-room wait |
|---|---|---|---|---|---|
| EPB=2 (moe_epb16) | 238.2 us | 195.6 us | 1.285 | 10.4 us | 110.7 us |
| EPB=4 (moe_epb16) | 227.1 us | 200.5 us | 1.130 | 71.8 us | 23.3 us |
| EPB=4 + phase records (moe_prof16) | 213.7 us | 187.4 us | 1.138 | 58.3 us | 24.2 us |

At EPB=4 the experts phase is within 13% of DRAM, and both sides wait some of the time: phases alternate between
weight-bound and compute-bound, with a 3-expert ring. The remaining MoE gap at B=16 is mostly head + tail (~126 us of
~350, previous section). test_moe_ffn B=16 last replay: 82 experts, span 412.3 us vs floor 284.8 (1.448).

Per-thread phase records (us per expert core, median; the compute span is 204.1, 77.5 touches):

| thread | weight wait | W1 + act + pack a | W2 (y += a W2) | tile_regs_acquire | tile_regs_wait |
|---|---|---|---|---|---|
| unpack (TRISC0) | 58.3 | 76.4 | 27.4 | - | - |
| math (TRISC1) | - | 136.3 | 16.0 | 1.0 | - |
| pack (TRISC2) | - | 41.2 | 127.1 | - | 2.0 |

Math's W1 time includes the unpacker's weight wait, because math stalls on its source operands. Neither DEST
handoff waits (1-2 us). The decode path runs LoFi (hifi=False), so in W2 tile_regs_wait is instrumented and the
packer's 127 us there is busy time: 24 L1-accumulating packs of [8,32] fp32 y tiles per touch, about 1.64 us per
touch (~92 cycles per pack_tile). The packer is the busiest thread (168 of 204 us), and its delay reaches the others
through cb_a. a(k+1) is packed only after y(k), so the unpacker waits at the end of its W1 (inside its 76 us), and
math waits on the unpacker. The bound for a faster y pack (for example one block pack per DEST half instead of 12
pack_tile calls) is the reads phase over its floor: <= 26 us/program (213.7 vs 187.4), <= ~0.7 ms/step at B=16.

Block y pack (`NEMO_MOE_YBLOCK=1`, d3b41e2fc30; job moe_yblock): bit-identical (z bits sha1 equal at B=16 and B=1),
but about no gain, so it stays off. The bound above assumed the packer's W2 time was per-call pack overhead; it was
not. Measured:
- packer W2 127.1 -> 119.4 us and W1 41.2 -> 46.8 us (the pack MOP restore);
- compute span 204.1 -> 204.0 us, reads phase 213.7 -> 213.4 us;
- MoE in-step 350.7 -> 349.2 us/program; test_moe_ffn B=16 TIME 374.0 -> 371.0 us, B=1 83.9 -> 83.7 us.

The packer's W2 time is not instruction issue. Per-call overhead is about 8 us of it; the rest is the L1-accumulating
pack itself or waiting, which this probe does not separate. The compute span does not move, so the experts phase at
EPB=4 is set by the weight stream (unpacker weight wait ~60 us) and the compute ordering, not by pack issue.

### B=16 head and tail by part (moe_epb16 in-step trace, EPB=4, ring 3; medians, us)

Off the DRAM path the program spends ~65 us before the experts start and ~61 us after the last expert read; the DRAM
work there is only the 8.77 MB of streamed weights (17 us at 512 GB/s), already issued in the head. Floors are
estimates (latency or compute of the part alone).

| part | milestone span | us | floor (est.) | owner / what could change |
|---|---|---|---|---|
| hub head: previous partial in, read + norm, relay u | 0 -> u relayed | 23.5 | ~6 (B=1 value) | framework (hub_red2) |
| u to streamers, J_gate, logits to routers | -> logits | 14.2 | ~3 (0.42 MB gate, 16-row GEMV) | framework (J_gate) / layout |
| router sigmoid + bias | -> sigmoid | 3.6 | ~1 | MoE |
| local top-10 of 128 keys | -> local top-k | 5.2 | ~4.3 (L1-load-bound scan) | MoE |
| candidate all-gather (fabric, 4 chips) | -> all cands | 10.1 | ~3-4 (3 hops) | MoE |
| merge, route to the lead combine core, relay, union | -> experts go | 8.1 | ~3 | MoE |
| compute drain after the last read | reads done -> partials sent | 9.1 | ~3-6 (ring of 3) | MoE (compute-bound) |
| combine (12 cores x 32 partials x 4 tiles) | -> combined | 15.6 | ~3 | MoE: 4.8 at EPB=2 (24 cores x 16 x 2) |
| acc reduce-scatter | -> acc RS | 6.7 | ~3 | MoE |
| stats, stats all-gather, rs + norm | -> rn | 14.9 | ~5 | MoE |
| rn relay, W2s / W_up, z, CCL | -> end | 15-20 | ~6 | framework (W2s could run during the experts) |

Early in-order combine (`NEMO_MOE_COMB_EARLY=1`, 873e2ab; job moe_comb at 39225384b18): measured slower, so it
stays off. The combine NCRISC releases each worker's partial to the TRISC in worker order as its flag word arrives.
Expected -5 to -10 us/program. Measured:
- in-step B=16: partials sent -> combined 15.6 -> 18.6 us, MoE 351.1 -> 356.2 us/program, timeline 18.90 -> 19.08 ms;
- test_moe_ffn B=16: TIME 383.8 -> 388.6 us;
- z lines identical, PASS at B=16 and B=1.

The per-worker handoff (flag poll and invalidate, one CB wait and pop per worker, 32 handoffs) costs more than the
overlap it buys. Only a lower handoff count can help, for example the 4 workers of a bank pre-summing their partials
(32 -> 8 at the combine) or more combine cores.

Route records straight from the routers (`NEMO_MOE_ROUTE_DIRECT=1`, a9c4162cf16; job moe_rdirect): measured much
slower, so it stays off. At B>1 each of the 16 merge routers multicasts its 128 B record over the experts' bounding box,
and the experts wait for 16 records. Expected -2 to -3 us/program; measured:
- in-step B=16: local top-k -> route sent 13.2 -> 68.9 us (all cands 55.2 -> route sent 115.4); MoE 351.1 -> 415.6
  us/program; timeline 18.90 -> 20.69 ms;
- test_moe_ffn B=16: TIME 377.5 -> 429.5 us. B=16 and B=4 PASS.

Sixteen concurrent bounding-box multicasts, each followed by a semaphore multicast, take ~60 us to drain. A single
relayed multicast of the 2 KB table (the default) costs 2.3 us.

Candidate all-gather at B=16 (RED op marks, in-step traces). The middle chips (1, 2) reach all candidates ~13 us after
their own send, the end chips (0, 3) ~5 us after. Probe `NEMO_MOE_RED_XAFTER=1` (ebca8f6b450; job moe_xafter) sends
the forward x only after the candidates are in. It changes nothing: the middle chips are at 64.9/65.1 -> 66.0/65.2 us,
z bits are equal, and MoE in-step is 345.2 -> 343.1 us/program.

The per-program candidate GWAIT varies from 0.1 to 26 us on every chip, and the x all-gather right after takes only
1.7-2.6 us on the middle chips. So the wait is cross-chip skew: each chip's times count from its own program start,
the middle chips enter the program earlier, and they wait for the end chips' candidates. The fabric's own share is
the end chips' ~4-5 us against a ~3-4 us floor, a bound of about 1-2 us/program, so this item is dropped. The skew
comes from the programs before the MoE.

Whole step (moe_stepab, test_decode_step at b404fa1, both flags vs off): B=1 5.469 -> 5.309 ms/step (-0.16 ms, about
28 x 5.7 us); B=16 20.92 -> 20.94 ms/step, so the standalone -12.7 us/program gives nothing in the step. KL and top-1
were identical on every row (B=1 KL max 2.18e-3; B=16 KL mean 1.09e-3, max 9.28e-3, top-1 248/256).

SFPU lane geometry (moe_rows): one SFPU load covers 4 DEST rows of the even or of the odd columns, so an
iteration pair covers 4 rows. For R = 1 the pass needs 2 iterations per face, not 1. With 1, the odd columns were never
touched: router keys and the expert activations were wrong (z gain 0.58). R = 8 (B = 16) was right from the start.

All-gather tail (B = 1): the combine cores write the chip's whole 24-tile partial into plane [rank] of the RED acc
landing, and RED line-multicasts the 3 KB plane in both directions: one fabric round instead of a reduce-scatter
plus a stats all-gather. RED sums the TP planes in 3 SFPU passes over [8,32] views of the 24 [1,32] tiles
(`ViewsCB`: one L1 allocation with an [8,32] id for the pack and a [1,32] id for the readers). It takes the
row sum of squares itself (24 [1,32] sq tiles @ J, exact at LoFi) and norms its own slice (s tiles rank*S..).

### Prefill (v2), block 3, real weights, random u/g, QB2 1x4
Accuracy against an fp32 torch MoE (same bf16 inputs; "device routing" = the golden uses the device's ids and
weights, which isolates the arithmetic; "fp32 routing" includes tokens whose top-10 differs from fp32):

| T | router logits rel | token id sets equal to fp32 | routed rel / gain (device routing) | z rel (fp32 routing) | z rel, same-id tokens |
|---|---|---|---|---|---|
| 128 | 3.2e-4 | 128/128 | 5.3e-3 / 0.9993 | 6.8e-3 | 6.8e-3 |
| 1024 | 3.2e-4 | 1018/1024 | 5.3e-3 / 0.9993 | 1.10e-2 | 6.9e-3 |
| 8192 | 3.2e-4 | 8144/8192 | 5.3e-3 / 0.9993 | 1.21e-2 | 6.9e-3 |

(The 0.6% of tokens whose 10th/11th expert swap against fp32 are near-ties in the router; the shared expert at
HiFi4 has gain 1.0016, rel 6.7e-3 with bfp8 weights, 4.9e-3 with bf16 weights.)

Time per MoE layer (host, synced per stage; ms; moe_prefill9, commit b96091f1b09):

| stage | T=128 | T=1024 | T=8192 |
|---|---|---|---|
| latent_x (down, split + all-gather) | 0.14 | 0.19 | 0.56 |
| router_logits (gate, split + all-gather) | 0.12 | 0.16 | 0.50 |
| router_topk_bucket (rows split over cores, top-k split over both DM cores) | 0.32 | 0.51 | 1.28 |
| experts (touched experts balanced over the cores) | 3.29 | 4.00 | 7.36 |
| slot_sum | 0.22 | 0.28 | 0.93 |
| all_reduce_latent | 0.10 | 0.15 | 0.50 |
| norm_up | 0.14 | 0.16 | 0.57 |
| shared (HiFi4, packer L1 accumulation) | 0.27 | 0.33 | 1.73 |
| add | 0.05 | 0.09 | 0.41 |
| moe_prefill end to end (unsynced) | 3.44 | 4.74 | 11.87 |

History at T=8192: 13.93 ms (first v2) -> 13.47 (router rows split + balanced experts: router 1.78 -> 1.31 ms) ->
11.87 (packer L1 accumulation in the gate / latent / up / shared linears: shared 3.29 -> 1.73 ms, same accuracy:
rel 6.73e-3, gain 1.0016 either way). Tried and rejected: experts at LoFi (routed rel 1.06e-2 instead of 5.3e-3, no
speedup: 3.07 / 7.25 ms); shared expert with bf16 DEST accumulation (rel 2.2e-2, gain 1.006, no speedup).

### Prefill with bucket-padded chunks (model.prefill_pad, NEMOCHONK_PREFILL_BUCKETS=1)
- No compile per routing: the routing, buckets and load-balanced plan are device data. The generic_op program hash
  takes runtime-arg counts, not values, and every count here is fixed, so there is one compile per bucket T.
- Padding rows get no experts (`moe_prefill(..., n_valid)`, default on: `NEMO_MOE_PAD_SKIP=1`). The router writer
  gives rows >= n_valid no bucket entries, so they cost no expert reads or compute, and the slot sum writes zeros for
  them, so their routed output is 0 and finite.
- Job moe_padskip (7a1a576, `test_moe_prefill --pad`), with padding off: valid rows are bit-identical between the
  padded and the unpadded chunk at every stage (logits, ids, weights, rn, routed, z; T 1280 vs 1120 with 1100 valid,
  8192 vs 6176 with 6145 valid). With pad skip on they are bit-identical as well.
- Speed with pad skip, T=8192 with 2047 padded rows: moe_prefill 10.85 -> 10.27 ms.
- Inner padding (batched prefill rows, requested by the fused framework): per-token valid mask (d3359c4101a; default
  on since 378fe6e3e77, `NEMO_MOE_VALID_MASK=0` turns it off). Call `moe_prefill(..., valid=valid_mask(mesh, v))`, where the mask is a
  uint32 [T/32, 32] device tensor built once per pass. Rows with v=0 get the same treatment as rows >= n_valid: no
  bucket entries and zero routed output. It adds one kernel variant (PF_VALID) and no compile per mask. Device check
  moe_vmask (`test_moe_prefill --mask`) PASS. At T=1024 (919 valid) and T=8192 (8087 valid), with inner pads
  [T/3, +37) and [2T/3+5, +65) plus n_valid = T-3: valid rows are bit-identical to the all-rows run (routed, z, ids,
  wts), masked routed rows are 0 and z is finite. Time, 5 reps: 4.67 -> 4.81 ms and 10.91 -> 11.22 ms (masked slower
  with 1.3-10% of rows masked; interleaved re-time in moe_vmaskt).

- Row invariance (`NEMOCHONK_PREFILL_ROWINV=1`, framework flag, honoured since c420fe0d218): every MoE matmul uses
  a pinned config at every T, and the split gate/down path runs at every T. In job moe_rowinv, the first rows of a
  T-token chunk are bit-identical to the same rows run alone at every stage (logits, ids, wts, rn, routed, z): T 1024 vs
  128, T 8192 vs 128 and T 8192 vs 7104 all have 0 rows differing. With the flag off, T 1024 vs 128 differs on every
  row: logits by 2.9e-6, z by up to 2.9e-3 relative to the row max; the ids are equal but the weights are not.

### Prefill floors per part at T=8192, per chip

Per chip: 110 Tensix cores at 950 MHz (measured AICLK under full-grid matmul), 32x32x32 tile-matmul = 16 / 32 / 64
cycles at LoFi / HiFi2 / HiFi4; DRAM 512 GB/s. Floor = max(FPU, DRAM) of the part's own work; "whole model" is the
synchronized per-stage time inside the bench (`NEMO_MOE_PROF=sync`, `tests/bench_prefill 8192`, random token ids, mean
over the 28 MoE blocks), "standalone" is `tests/test_moe_prefill.py` (random u, g).

| part | work per chip | FPU floor | DRAM floor | floor | standalone | whole model |
|---|---|---|---|---|---|---|
| gate logits (3072 -> 128, HiFi4) + all-gather | 98k tiles; u 50 MB | 0.060 | 0.098 | 0.10 | 0.50 | 0.49 |
| latent x (3072 -> 192, HiFi4) + all-gather | 147k tiles; u 50 MB | 0.090 | 0.098 | 0.10 | 0.56 | 0.52 |
| top-k + buckets | sigmoid + top-10 of 512 per token; logits 17 MB | - | 0.03 | ~0.05 | 1.28 | 1.24 |
| routed experts (HiFi2; LoFi exact with 1+6-rounded activations) | 3.9M tiles (+ padding); weights 503 x 1.67 MB = 0.84 GB; x gather + y scatter 0.25 GB | 1.21 (LoFi 0.60) | 2.13 | 2.13 | 7.36 | 17.63 |
| slot sum | read 126 MB, write 25 MB | - | 0.29 | 0.29 | 0.93 | 0.82 |
| all-reduce latent (fp32, 25 MB) | fabric | - | - | (fabric) | 0.50 | 0.48 |
| norm + up (192 -> 3072, HiFi4) | 147k tiles; acc 25 MB + out 50 MB | 0.090 | 0.15 | 0.15 | 0.57 | 0.55 |
| shared expert (3072 -> 1024 -> 3072, HiFi4) | 1.57M tiles; g 50 MB | 0.96 | 0.15 | 0.96 | 1.73 | 1.71 |
| add | 3 x 50 MB | - | 0.29 | 0.29 | 0.41 | 0.40 |
| total | | | | ~4.1 + fabric | 11.87 | 23.85 |

The whole-model MoE is slower than the standalone one only in the routed experts (17.6 vs 7.4 ms; every other part
matches within 0.1 ms): real hidden states route unevenly, and the experts kernel gives each core a fixed range of
experts and re-reads an expert's weights for every chunk of <= 6 row tiles, so hot experts cost both a long core and
extra weight traffic. The fixes below target that (load-balanced work items, fewer weight re-reads, block matmuls).
Gate and down read u twice and all-gather separately: one fused linear (3072 -> 320 per chip) would save one u read.

### Prefill experts: load balance, L1 contract, precision (T=8192, real u/g of block 3 from the whole model)

| change | expected | measured |
|---|---|---|
| load-balanced work items: core 0 splits every expert into ceil(rows/MT) even items from the global counts and assigns them largest-first to the least-loaded core (binary heap), item tables to every core, all inside the experts program | experts 17.6 -> ~7 ms per block | real u: 17.7 -> 7.3 ms standalone; whole model (lead, bench_prefill3): MoE 0.616 -> 0.318 s over 28 blocks, prefill 8192 1.98 -> 0.97 s |
| block matmuls (matmul_block_k) in the expert compute | compute-side gain if compute-bound | 7.36 -> 7.29 ms (noise): not compute-bound |
| next item's list gathered on the W2 read barriers (state machine) | list phase (0.9 ms median per core) hidden | list 919 -> 98 us median, experts 7.23 -> 7.26 ms: the time moved to other waits |
| W1 units 0/1 issued before the chunk's x gather | ~50 us per chunk | not separable (measured during the L1 bug, see below) |
| L1 contract (doc/DESIGN.md): W2 n-blocks of 2 latent tiles (writer pieces 128 B), list window per item instead of the whole expert list, 8 landing slots, single routing-weight CB, plan table sized by T, x-rows CB 1 page when 2 do not fit | small loss | CBs 1.28 -> 1.03 MB per core (budget 1.04 MB, +64 KB kernel-config ring); experts 7.18 -> 7.41 ms, moe_prefill 11.70 -> 11.68 ms with the decode L1 reserved |

Every MoE prefill generic_op asserts its static CBs against `l1_cb_budget(mesh)` (`check_cbs`), and
`test_moe_prefill.py` runs with `reserve_decode_l1(mesh)` (the decode residents' top 320 KB taken), ttnn ops included.

A tick bug cost a round of measurements: compute-side phase ticks stored by the UNPACK thread through
`get_local_cb_interface(cb).fifo_wr_ptr`, which only the pack thread maintains, wrote 32 B to a wrong L1 address
on every core; the following ttnn ops in the same process ran up to 1.75x slower (shared expert 1.71 -> 3.0 ms).
Removed at 2042b624afe.

Precision: LoFi experts with x and H rounded to 1+6 bits (`--fidelity lofi`: latent x in fp32 rounded by a small
SFPU program, H rounded in the activation) measured routed rel 1.23e-2 vs 7.2e-3 for HiFi2 (gain equal), more than
the host emulation of the rounding predicts (latent acc rel 4.5e-3 vs 2.3e-3 for bf16 operands): HiFi2 stays the
prefill default and LoFi off until that is understood. The experts' activation uses `_sfpu_tanh_polynomial_`
(~1e-3 relative error, signs alternating over the range): host emulation puts its effect on the routed output at
rel 5.7e-4 after the norm (gain 1.0000), small next to the 7e-3 total.

Shared expert bias (gain 1.0017 vs fp32, outside |gain-1| < 1e-3): host emulation with the device's own bfp8 s1/s2
(tt-metal's conversion) gives gain 1.00003 (weights unbiased); the ttnn chain multiply/tanh/multiply/relu/square in
bf16 uses the bf16 tanh, i.e. the 6-term polynomial (c1 = 0.999, rel. error up to 1e-3), and the activation squares
it: emulated gain 1.00156 from the polynomial alone (+0.0003 from the bf16 roundings of h). Fix: h in fp32 from the
s1 matmul and the activation in one SFPU pass with `_sfpu_tanh_fp32_accurate_` (the decode shared expert already
uses it, z gain 1.00003), bf16 out.

Floors per chip: routed expert weights of the touched experts (379 / 480 / 503 of 512) at 512 GB/s = 1.24 / 1.57 /
1.64 ms; FPU at T=8192 (HiFi2 experts 258 GFLOP + HiFi4 shared 103 GFLOP) ~1.6 ms. Before the slot-sum kernel the
ttnn slot sum (to_layout + typecast + sum) cost 12.8 ms at T=8192.

Gate/down split (measured in prefill, T=128/1024/8192): split + all-gather 0.16 / 0.24 / 0.92 ms vs replicated
0.16 / 0.36 / 1.46 ms, so prefill gains as well; the decode gain (~11.5 us per block expected) is the lead's to
measure in the fused layer.

Experts reader phase ticks (max over cores, T=8192, ms): list gather 1.1, x gather + weight tiles 1.6, waiting for
compute room 1.4 (W1) + 0.4 (W2), W1 reads 1.9, W2 reads 1.7; at T=128 the W1 + W2 reads (1.5 + 1.3 ms) dominate:
each core streams ~2.9 GB/s, ~320 GB/s over 110 cores, and the busiest core had 5 experts against a mean of 3.45.
