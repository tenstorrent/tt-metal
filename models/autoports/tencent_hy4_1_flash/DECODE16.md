# Decode, bucket 16: design

Same items, table, DRAM image and step interface as the one-user program (`tt/kernels/dec*`); own kernels `tt/kernels/u_*`,
own host side `tt/decode16`. Math in rows: an activation tile is [16 users x 32], bf16 or fp32, users in rows.

## Floors (per chip, 512 GB/s nominal)
| Item | DRAM | Note |
|---|---|---|
| MoE half-layer | 13 us static + 1.94 us per distinct expert; 180-194 distinct for 16 unrelated texts (layers 1, 2, 5, 11) = 350-376 us | 80% of the step |
| SWA attention half-layer | 79 us | |
| Mix matrices and norm weights streamed (18 KB x 32 cores per item) | 1.2 us | see below |
| Matmul at 16 rows | static weights ~24 cycles per bfp8 tile = 26 us per SWA layer; experts HiFi2 | below the read time everywhere |

The read-ahead ring covers what is not reading: 38 slots of 16 KB per core = 39 us of the bank's rate (26 before the host's engram
rows moved to one core). Latencies between
stages cost nothing while they fit in it: X -> experts' ids (~20 us) and the boundary (~25 us) are designed for that, not for
the one-user program's ~17 us.

## What 16 times the data changes against the one-user program
| One user | 16 users | Why |
|---|---|---|
| 48 owners of 64 hidden values, mix matrix F resident (8 KB per item) | 32 owners of 96; F and the norm weights streamed from DRAM one item ahead | cores are needed for the user cores; 12.8 KB x 84 items = 1.07 MB would not leave room for 192 KB of partial sums |
| one root: sums, scalars, top-k beside it | 16 user cores, one per user: top-k, routing weights, HC scalars, engram gates | 16 x 9.4 us of top-k on one RISC; 896 scalars from every owner into one core |
| products of 12 rows per user | tiles of 8 users x 4 streams; matmuls compute all pairs, the SFPU keeps each user's own block | one call does 8 users |
| lanes receive and hand out | lanes only send; packets land in the core that uses them on the remote chip | 96 KB through two cores twice |
| experts' sum all-gathered | each quarter goes only to the chip that uses it | 12 KB instead of 48 KB per peer |
| expert k of a user -> reader k % 4 | the union of all users' experts in ascending order, rank k -> reader k % 4 | equal work. A user's experts are then grouped differently with every set of neighbours, so sums must be exact: see below |

## Cores (110)
32 W (readers + matmuls), 32 owners, 16 user cores, 1 hub (the only multicast sender, rotary values; the same core as
the one-user program's root, because the host's engram loop writes to it), 2 lanes,
16 K cores (window attention, one user each: ring slot in DRAM, scores, exponentials, o), 11 spare (sparse attention).

## Sums that do not depend on the neighbours
Which reader adds up which of a user's experts depends on the union, that is on the other users. Every expert's output is therefore
rounded to multiples of 2^(m-23) by `(x + c) - c`, c = 1.5 x 2^m (T_BIG, 6.0: grid 4.8e-7, range +-2; largest sum in the goldens, layers 1, 2, 5, 11: 0.85,
smallest rms of a layer 0.002). fp32 sums of such numbers are exact in any order as long as no partial sum reaches 2^(m+1), 8 for 6.0. **Shown on the boards for layers 1, 2, 5 and 11 only. By
calculation it does not hold for layer 8** (found 2026-12-26 by the prefill side; work/logs/experts_order8.txt, experts_contributions_layers.txt): over 768 tokens each of code, reason and agentic a whole expert
output reaches 2 or more in layers 7, 8, 9, 16, 29, 34, 37, 39, 40 and 41, in layer 8 up to 7.0, and layer 8's whole sums reach 9.5. With 24 random groupings of its 160 largest tokens 7 of 983,040 sums depended on
the grouping. That count rounds a chip's whole part of an output and adds in fp32 to the end; this program does
not (next paragraph). Builds up to d5da20123ad have 6.0 in all layers.
Outside the range nothing stops or overflows. With 6.0 (checked on 100,000 random values each): from +2 on a value is rounded twice as coarsely, which still lies on the grid; from -4 downwards fp32 itself is no
finer than the grid; only between -4 and -2 does a value keep half a grid step, and then a sum can be rounded in its last bit, depending on the order. The same happens to any partial sum from 8 on.

What can reach a user: every one of a chip's 8 banks' parts is rounded by itself, a chip's 32 cores are added in fp32, and the owners hand that sum on as **bf16**; the four chips' sums then always come in
the same order. So the neighbours can change the last fp32 bit of a chip's sum at most, and bf16 drops 16 of those bits. By calculation (work/grid/sim.py, packed weights, layer 8's 48 riskiest tokens, each in 200
sets of neighbours, 58.7M values of a chip's sum compared; largest part 6.16, a chip's sums up to 6.22):

| Constant (range of a part) | differ in fp32 | differ in bf16 | rounding error of a chip's sum, rms (the sum's own 0.74) |
|---|---|---|---|
| 6 (+-2) | 824, by one bit, in 7 tokens | 0 | 1.6e-6 |
| 12 (+-4) | 0 | 0 | 3.1e-6 |
| 24 (+-8) | 0 | 0 | 6.2e-6 |
| 48 (+-16) | 0 | 0 | 1.2e-5 |
| 96 (+-32) | 0 | 0 | 2.5e-5 |

So with 6.0 the sums do depend on the neighbours, but no value that a user gets did. That it never happens is not shown: a sum may lie next to a rounding edge of bf16, about one of those 824 differences in 65,000 would.
**Build after round 1** (not in d5da20123ad): a constant per layer, tt/weights/sums.py, used by tt/decode16 and tt/spec; one word per item in the table, no kernel changes, no bytes from DRAM. Its range
is at least 4 times the largest value that any partial sum of a chip can take in that layer, never below 6.0; 4 is the margin the item checks already ask for. Count over all layers (work/grid/parts.txt, fp32
reference with the checkpoint's own values, not 4-bit ones, 9,656 tokens of four texts; largest partial sum of a chip in any order):

| Constant (range) | layers | largest |
|---|---|---|
| 6 (+-2) | 1-4, 11, 14, 15 | 0.37 |
| 12 (+-4) | 5, 6, 10, 13, 17, 20, 22, 23, 25, 27 | 0.96 |
| 24 (+-8) | 12, 18, 19, 21, 24, 26, 28, 33, 37, 38 | 1.99 |
| 48 (+-16) | 7, 9, 16, 29, 30, 32, 34, 35, 36, 39, 40, 41 | 3.64 |
| 96 (+-32) | 8, 31 | 6.35 |

Layers 30, 31, 32 and 35 pass 2 as well; the first count (768 tokens a text) had not seen them. The largest value comes from a tail, so more tokens can bring a larger one; 4 times is the room for it, and beyond the range nothing
worse happens than today's last bit. One large constant for all would cost layer 1, whose sums have an rms of 0.002, 0.6 %.
With the fitted 4-bit values (HY41_EXPERTS=gptq2; work/grid/parts_gptq2.jsonl, same tokens) the largest partial sum of a chip is 6.23 in layer 8 (6.35 with the checkpoint's), 5.29 in layer 31 (4.94) and 3.60 in
layer 39 (3.64): 5.1, 6.0 and 4.4 times below the range, so the constants serve both. The other layers were not counted again. (The comment in tt/weights/sums.py says "packed weights"; it is the checkpoint's values.)
Test on the boards: tests/test_dec16_grid.py 8 6 96, layer 8, fitted experts, 9c9cdc187cb (1227_051432_dec16_grid, rc 0): 158 tokens, 226 comparisons between sets of neighbours.

| Constant | cores' sums not on the grid | fp32 sums of a chip that differ | streams, next input (what a user gets) that differ |
|---|---|---|---|
| 6 | 11,979 | 13 values, in 2 tokens | 0 |
| 96 | 0 | 0 | 0 |

The fault is there on the boards as calculated, the constant removes it, and as calculated no user's value had shown it. Largest sum of a chip 6.18 (limit 128).
Layer 5's item with the fitted experts (1227_051432_dec16, `5 mlp`): **fails**, as before, on latent (moe_in) alone: 1.0e-2, limit 5e-3, the bfp8 weights (table of limits below), the same figures as on 2026-12-26
(1226_164824). Everything else holds; no check changed sides. The experts' sum is nearer to fp32: worst user 0.15 -> 0.11, median 0.11 -> 0.072 (limit 0.2); row 7 of 16 and the user alone bit for bit equal.
Four texts, 16 users, present weights, 9c9cdc187cb with the new constants against 0c4763cf7d0 with 6.0 (1227_022725_step16, rc 0): KL 0.01690, top-1 95.74; in pairs -0.00006, 95 % -0.00031 to
+0.00019 (bar: mean at most +0.0003, upper end at most +0.0008). The constants stay; as expected they bring no measurable accuracy, only sums that do not depend on neighbours.

The rounding runs on the pack thread's SFPU beside the
matmuls and costs no time. Starting the accumulation from c instead, without rounding each term, is not enough: the packer rounds
ties to even, so a tie depends on the sum so far (24956 values differed; mean error +25 +- 14 grid steps, truncation would give -64).

## Engram rows
The host writes flag and rows to the hub only (`EVR + g EVS`); its own multicasts have no path reservation and can deadlock with the
dispatcher's. The hub waits for the feed number (all bits set: the host's loop has ended) and sends the 48 KB of the layer at hand to
all cores at `EVB`, a different address than its own copy. For 16 users the host writes half tiles (engram.cpp, height 16), so a W core
copies its chip's quarter in one piece.

## Sparse attention for 16 users (12 layers; two versions)
DRAM state is the one-user program's, unchanged (`d_map.h`): group g on chip g % 4, latents and keys in pool pages through the slot's
page table, unfinished groups' token keys per slot, slot and position from the header. An inactive row (position -1) runs no job.

Floor per chip and layer, 16 users with more than 2048 tokens each:

| | us | |
|---|---|---|
| static weights | 39 | roofline.py: gate and o_proj 13.1 each, q_b 4.4, kv_b 3.8, q_a 1.6, indexer 1.3, kv_a 0.9 |
| chosen latents | 18.4 | 16 x 512 tokens x 1152 B |
| keys, bfp8 | 1.1 / 8.7 / 35 at 4K / 32K / 128K tokens per user | 17/32 of roofline.py's figure, which counts bf16 |
| sum | 58 / 66 / 92 | |

**First version, deleted** (`HY41_SPARSE=1`; last in 4d95dc01f84): users one after the other on the one-user kernels `d_*`, about 530 us per item, 6.4 ms per step. Deleted because
- its flags had a hole (d_c.hpp:438: the tags of the tiles P lie where the window's data lies, so data could pass for a tag; found by reading, never seen to happen);
- its kv_a check (rope part, limit 1e-2) failed with 3.9 to 9.9 when it was dropped in 44f7ec7247d. The cause was never found. That check is not one the version below passes: it has none
  of that name, but checks what comes of it, the token's latent and rotary part (limit 1e-2);
- it was never served, and nothing needs it. Any value of `HY41_SPARSE` but 2 raises an error.

**Second version: all users at once** (`u_dsa.hpp`, `u_att_*.hpp`; the only one now). Selection is the block
`v_*` (below). Behind it user core u attends for user u: the list is made there, and in a sparse item the core has 900 KB of L1 to spare. What goes round
between the chips, every packet with the item's number as its last word, so nobody counts and no lane RISC has to hand things out:

| | per user and chip | |
|---|---|---|
| index query, 4 of 16 heads | 1 packet of 1 KB, to all | |
| query on the latents, 8 of 32 heads | 3 packets of 3 KB, to all | |
| sums of the 32 heads, 8 for each chip, and divisors | 2 packets of 4.3 KB to each | 209 KB per lane: about 13 us if all users send at once |

- latents: a group (4 tokens, 36 pieces of 128 B in a row) is one read of 4.6 KB into a staging slot; writes inside the core put the pieces into the
  tiles. 8 groups are a unit, 7 units a batch; two batches and four staging slots of 4 groups fill 590 KB. Both RISCs read, from the two ends of a
  batch: one starts when the list is there, the other fills its waits for the query with it;
- products at HiFi3, up to 7 units at once: 18 tiles per unit for the scores, 17 for the sums and the divisor, 14.5 us per full batch (measured);
- more than 112 groups on a chip (from 2048 tokens on always, 146 the most seen in the goldens): a third batch, read while the second is computed;
- the owner chip's user core adds the four chips' sums in order, divides, and writes the user's row to the W cores. Their tail is that of a window layer;
- order of all sums: the user's list, then the chips. Rows and neighbours cannot matter.

Measured, layer 5 alone, items chained, last core, us after the item's input (tests/test_dec16.py 5 attn 5 [mixed4k], commit 3de1564990d):

| | 600-2000 tokens, nothing to select | 600-4096 tokens |
|---|---|---|
| own query at the user cores | 28 | 27 |
| query of all chips | 40 | 40 |
| list complete | 3 | 47 |
| first batch computed | 58 | 82 |
| last batch computed | 77 | 105 |
| o at the W cores | 92 | 120 |
| next item's input sent | 142 | 172 |
| **time per item** (mean of three chained) | **164** | **183** |
| first form: 36 reads of 128 B per group, half of them only behind the query | 296 | 281 |

What small reads cost: a read of 128 B took 28 ns and more instead of the 10 ns of its issue, because each waits in the bank's queue behind 16 KB reads of
the weights, and they held up the W cores' writes too (query of the chip at the user cores 75 us instead of 28). Rule: next to the weights' stream ask a
bank for few large pieces.

Two errors on the way. (1) The two RISCs of a user core could disagree about the last batch if a list ended exactly with one: the core then hung. Now both
look at the next batch's first group; 60,000 random cases of a host model agree. (2) The selection's K-core kernel ran over its stack into its own notes: a
data-movement RISC has 8 KB for firmware, static data and stack. `work/stk.sh` compares room and frames of the binaries after a build.

Dropped: two cores per user for the attention (about 15 us per item, 0.2 ms per step); still open.

Code space of the W cores: 63.8 of 70.7 KB with the sparse kind, since all plain products share one function (`mm_any`, 12.7 KB less;
it needs `noclone`, else the compiler makes a copy per shape). L1 of the first 16 K cores: the sparse block keeps the one-user map's
places, the window latents (640 KB) are split around its constants (KL, KL2 in u.hpp).

| Step | Estimated h |
|---|---|
| First version: edges, order, W tail, test of a whole layer 5 against goldens | 2 |
| Layer 0 (sparse + dense), layer 1 (engram + sparse + experts) | 0.5 |
| Second version: selection for 16 users as a block of its own | 3 |
| Second version: attention on the user cores, integration | 2 |

## State and constants
Constants: weight images and boundary constants in DRAM; tables, biases, query norms, sinks in L1 (reloaded with the program; arena
image "sixteen"). The window rings are state and live in DRAM, in the one-user program's buffer (`ring=`), 16 slots per layer: nothing in
L1 has to survive a bucket switch. Kept in L1 between steps: running counters and the step header, both zeroed on a reload.

## Hours
| Item | Estimated h | Actual h | Expected gain | Measured |
|---|---|---|---|---|
| Design, L1 map, kernels of all item kinds, host side, test | 6 | 0.7 | runs at DRAM rate + latencies | START, ENG, DENSE, MOE, HEAD, SWA (latents from the host) pass against the goldens on 4 chips, bit for bit the same in other rows, beside other users and alone beside NaN rows |
| Packets with a last word instead of an atomic each | 0.2 | 0.15 | output exchange 14 -> 6 us | 5.5 us (first form 14.3) |
| Ids grouped by reader, top-16 on two RISCs, products of the streams ahead | 0.3 | 0.15 | 15 us per MoE item | 296 -> 281 us at 104 experts (DRAM 215); weight table 12 -> 5.7 us |
| K cores in the program: rings in DRAM, latents through owners and user cores | 2 | 0.4 | - | SWA item without stand-in, o within 6.5e-3 of the reference, rings exact, 120 us |
| Whole layers (SWA + experts) chained in the test | 0.3 | 0.1 | - | layers 2-4 pass, 528 us per layer at 157 experts (DRAM about 420) |
| Experts dealt by rank in the union, exact sums, reads start before the weights | 0.7 | 0.6 | 37 us per MoE item (1.5 ms per step): spread of the readers' ends 53-105 us, head 6 us | spread 1.5 us, head 30 -> 23.7 us, 1.96 us per expert (DRAM 1.944) |
| Window attention: query norm as a factor of the scores' exponent, results streamed to the owners, four units scored at once | 0.5 | 0.6 | about 29 us per item | 120 -> 98-102 us alone; layers 2-4 chained 528 -> 492 us per layer at 156 experts (DRAM 316 of it) |
| Sparse attention, first version: jobs on the one-user kernels, W and lane edges, class SixteenUsers, test of whole steps | 2.5 | 1.5 | 530 us per item | whole step passes on 42 layers: 4105 steps, 12559 of 12559 compared rows bit for bit equal in other rows and slots; KL as with one user (3931465b735). 24.0 ms per step to 600 tokens, 26.4 ms to 4096, but with only 4 different texts |
| Sparse attention, second version: attention on the user cores, exchanges, integration of the selection | 2 | 2.5, a good half of it waiting for the boards | 530 -> 155-250 us per item, 4.5 ms per step at 4K | layer 5: 164 us without, 183 us with selection at 4K; first form 296 / 281 us. 42 layers over 600 positions pass with the first form: 24.0 -> 21.7 ms per step (copies of 4 texts). Whole step with the final form, 16 different texts: 21.75 ms at 32K, 23.36 at 4K, 33.07 at 1M (first version 29.63, 30.46, 117.5) |
| Window read at another time | 0.3 | 0.3 | 0.4-0.6 ms per step | 0.02 ms on layers 0-9 behind the last expert, not kept (table below) |
| Guesses: hits of 8 and 16 on more routes, causes of the two stops (no boards) | 0.5 | 0.1 | 8: 0.60 ms, 16: 1.0 ms per step | one stop shown from its dump, one not shown |
| Guesses for the final build: old stop explained, kernels' counters, test, 8 guesses on the boards (2026-12-27) | 2.5 | about 0.7 so far, without waiting; boards 13 min, shared with the next row | 8: 0.60, 16: 1.0 ms at 32K | stop explained (host's row late, the same without guesses); 8: bits equal, 0.20 ms: dropped, 16 not timed |
| Page: the window's current page read whole (HY41_STEP16=page) | 0.5, logits test 0.5 | about 0.6, without waiting; boards 17 min | 0.15 ms at 32K, users spread | 0.088 over 9 loads, limit 0.1: off |
| Late writes (HY41_STEP16=late) | 1.0 | about 0.2, without waiting | 0.1 ms at 32K, bound 0.75 | bits equal, 0.01 ms: out |
| HY41_SUM=1, HY41_ROT=4, ring splits: time per step of each, then of both together | - | not kept apart | SUM=1 0.37 ms, ROT=4 costs 0.05; both, router exact 0.28 at 32K | alone -0.40 and +0.05; together -0.20 at 32K (-0.15 / -0.22 / -0.32 at 4K / 128K / 1M); ring splits none |
| HY41_SUM=2 | - | not kept apart | 0.31 ms | 0.11, removed |
| Selection: bound of every list by reading; count of groups in the whole program | not estimated | 0.1 so far, boards not included | none: a check | by reading no list can overflow; whole program and item tests pass, the two forced ways too |
| Accuracy at 131,072 with 16 users and one (tests/test_long16.py) | 0.3 | 0.4, one attempt lost to a header missing in the snapshot | none: a check | passes, top-1 with no token to spare (section at the end) |
| Experts' sums and neighbours: range of all layers, constant per layer, board test | not estimated | 0.9, and 1.3 min of the boards | none: equal bits beside other users | shown on the boards in layer 8 (13 fp32 sums differ with 6.0, none with 96); by calculation 6.0 lets a chip's fp32 sum depend on them in layer 8, bf16 hides it in all 58.7M values |
| Speed run's return code; is its hand-made 32K state sound (test_step16 `state`) | not estimated | about 0.15 (16:19-16:22Z, 16:44-16:46Z), and 4.4 min of the boards | none: a check | every bad verdict now ends with rc 1; the state is sound by the rule |
| Step times on real contexts, 4K to 1M (tests/test_real16.py) | not estimated; boards 7 min for 4K and 32K, 15 min for all four | about 0.1 (16:22-16:24Z and the write-up), parts of the step 0.15 more (16:52Z on, host only); boards 4.9 min for 4K and 32K | none: right figures | 24.27 and 24.29 ms, utilization 0.75; 128K and 1M wait for the final build |
| Withdrawn 2026-12-26 20:25Z, never run: `repeat 0` and `speed` on the selection's kernels before and after the tag fix (ef2b1f534ed, ea1be335812, 77d1174d073, c076bbe0dcc), `list` on both (52f6d3183dd, 9ce1b20a885) | - | - | - | those builds are gone; `repeat` 0 and 2 passed on the final setting. So it is not shown that `repeat` and `list` would have caught the old fault; `miss`, `copy` and `slow` did |

## Where the time goes (one item of its kind at a time, us after the input reaches the W cores)
The experts are read and multiplied at 2.02 us each (DRAM 1.94), so what counts is the time from the last expert of a layer to the
first of the next: the banks have only 92 us of static weights to read in it. Now: MoE tail 45, attention 95 without the K cores'
stage, MoE head 28. Everything above 92 us costs 1:1, about 0.04 ms per step for each us.

## Whole step, 42 layers, 16 different texts
`tests/test_step16.py 0-41 speed ram`: 16 parts of one long text, 3840 tokens each, then 100 free-running steps per context. Contexts above 4K
repeat a user's own blocks in its page table: all keys are read and scored, the text is not a real long one. Second sparse version at ec9c1931a0c
(log 1226_065558_step16), first at 3931465b735.

| Tokens per user | 4K | 32K | 128K | 1M |
|---|---|---|---|---|
| ms per step, first sparse version | 30.46 | 29.63 | 32.88 | 117.5 |
| **ms per step, second** | **23.36** | **21.75** | **22.53** | **33.07** |
| tokens/s, 16 users | 685 | 736 | 710 | 484 |
| distinct experts per layer in the last step, mean of 41 layers | 159.3 | 132.8 | 126.6 | 130.3 |
| floor with these experts (roofline.py's bytes, layer by layer) | 16.96 | 15.02 | 15.11 | 20.91 |
| floor / measured | 0.73 | 0.69 | 0.67 | 0.63 |

Experts are counted in one step, the times are means of 100. 32K is faster than 4K because its text needs fewer experts. Copies of a text in several rows
need fewer experts still: the accuracy runs' times are not speeds.

**Accuracy and repeatability of the second version**, 42 layers, 16 different texts, no wait gave up. One user in brackets; its figures behind position
2048 come from before 88d229b476c.

| Text | Positions | KL mean | Top-1 |
|---|---|---|---|
| own_chem / own_quantum / own_phys / own_bio (the served model's replies) | 4046 / 3908 / 2023 / 1211 | 0.0144 / 0.0178 / 0.0123 / 0.0301 | 95.55 / 95.39 / 96.89 / 95.13 |
| the four together; bounds 0.020 and 95.0 | 11188 | 0.0169 (0.0168) | 95.69 (95.6) |
| the four below position 2048 / from 2048 on | 6764 / 4424 | | 95.86 / 95.43: -0.43 points, 95% interval -1.20 to +0.35 |
| long32k at 32768-33150, the first 32768 by the one-user step | 383 | 0.0183 (0.019) | 95.56 (95.6) |
| mixed4k | 186 | 0.0352 | 94.09 |

Log 1226_084527_step16 (`texts long ram`, 8dac547f319). The same steps again and again (`repeat 16 ram`, ab2c16bd21f, log 1226_084254_step16): every
logit of every row equal to the first round, 12800 of 12800 rows at positions 1000-1199, 51200 of 51200 at 2060-2259 and at 3700-3899.

**The build to be served, 6ccbcdf5d03** (multicasts linked, faster choice of the 16 best): repeat as above, 115200 of 115200 rows (log 1226_100028_step16);
texts, every figure of the table above in all printed digits, 32K not run again (log 1226_100033_step16); speed (log 1226_100037_step16):

| Context | Free run, ms per step | tokens/s, all / per user | One fixed step, ms | Its experts per layer (min-max) | Floor, ms | DRAM utilization |
|---|---|---|---|---|---|---|
| 4096 | 23.34 | 686 / 42.9 | 23.53 | 161.8 (115-195) | 17.16 | 72.9 % |
| 32768 | 21.72 | 737 / 46.1 | 21.64 | 134.9 (97-185) | 15.19 | 70.2 % |
| 131072 | 22.53 | 710 / 44.4 | 22.32 | 132.4 (96-179) | 15.58 | 69.8 % |
| 1048576 | 32.85 | 487 / 30.4 | 33.68 | 136.5 (108-166) | 21.41 | 63.6 % |

The fixed step (same tokens and positions 96 times) is the one whose experts are counted: floor and utilization belong to it. Its checksums, free tokens /
logits: 707a15a8 / 99c753c2, 30412235 / a2160565, a6ce4880 / 48a3a709, 406f5434 / a206532b. Contexts beyond 4096 repeat each row's own 3840 tokens. Only the first pair can be compared between builds:
beyond 4096 the block a step wrote stood at older places of its own context too (corrected in the test after this run).

**With the selection's fixes** (37c1df92390, kernels of 9ce1b20a885): texts, every figure in all printed digits as above (log 1226_120927_step16); free run 23.33 / 21.64 / 22.39 /
32.89 ms, one fixed step 23.58 / 21.66 / 22.36 / 33.76 ms (log 1226_120931_step16): no difference beyond the runs' own. Checksums at 4096 equal, beyond not
comparable (see above).

**The final setting** (25b8830d868: tt/decode16 and kernels of 0c4763cf7d0; ROT=4, SUM=1 outside the router, no guesses; log 1226_204136_step16, one run, no wait gave up):

| Context | Free run, ms per step | tokens/s, all / per user | One fixed step, ms | Its experts per layer (min-max) | Floor, ms | DRAM utilization |
|---|---|---|---|---|---|---|
| 4096 | 23.12 | 692 / 43.3 | 23.42 | 161.7 (119-193) | 17.15 | 73.2 % |
| 32768 | 21.69 | 738 / 46.1 | 21.48 | 134.6 (110-176) | 15.16 | 70.6 % |
| 131072 | 22.62 | 707 / 44.2 | 22.30 | 133.1 (96-179) | 15.63 | 70.1 % |
| 1048576 | 32.56 | 491 / 30.7 | 32.74 | 132.3 (97-163) | 21.07 | 64.4 % |

Checksums, free tokens / logits: 1ac9fe36 / c6962859, 1599ebbf / 0a60e791, 35a132dc / 07eafaaa, 11278e1c / de43c394.

Gap of the fixed step by part, ms (items' times on the hub less roofline.py's bytes at 512 GB/s):

| | experts | sparse | window | start, head, between steps | engram | dense | all |
|---|---|---|---|---|---|---|---|
| 4096 | 2.58 | 1.47 | 1.51 | 0.41 | 0.29 | 0.01 | 6.3 |
| 32768 | 2.56 | 1.77 | 1.26 | 0.42 | 0.29 | 0.01 | 6.3 |
| 131072 | 2.55 | 2.13 | 1.25 | 0.42 | 0.29 | 0.01 | 6.7 |
| 1048576 | 2.54 | 7.08 | 1.25 | 0.49 | 0.29 | 0.01 | 11.7 |

What ROT=4 and SUM=1 are worth together: "HY41_ROT, HY41_SUM and the ring split" below.

## The gap to the floor, part by part (32K, ms per step; items timed on the hub, output sent to output sent)
| Items | Measured | Floor | Gap | us per item |
|---|---|---|---|---|
| experts, 41 | 13.83 | 11.15 | 2.68 | 1.92 per distinct expert + 83 |
| sparse attention, 12 | 2.69 | 0.88 | 1.82 | 224 |
| window attention, 30 | 4.19 | 2.69 | 1.51 | 140 (118 before a sparse layer, 151 before a window layer) |
| engram, 4 | 0.34 | 0.05 | 0.29 | 85 |
| dense, 1 | 0.08 | 0.07 | 0.02 | 84 |
| start, head, between steps | 0.62 | 0.19 | 0.43 | |

**The experts' fixed part.** The router and shared weights are read ahead (13 us of the banks' time); the rest is latency. In the head the banks
refill the static rings (38 bursts per reader, about 39 us), so they are not idle there; they are behind the last expert:

| Stage, us (layers 2-4 chained, last item, log 1226_023239_dec16) | Takes | Ends at |
|---|---|---|
| router and shared input products | 3.5 | 3.5 |
| latents and scores summed on the chip, then over the chips | 9.1 | 12.6 |
| multicast of both; 16 best of 512 on two RISCs per user | 8.3 | 20.9 |
| union, multicast of the set, readers' lists, first burst | 3.5 | 24.4 |
| *experts: 1.94 each* | | |
| last sums to the owners, over the chips, back to all W cores | 12 | |
| up projection, sums on the chip and over the chips | 13 | |
| connection products, 14 scalars per user, next input, multicast | 20 | 45 behind the last expert |

What can overlap: nothing in the tail with the same layer's experts (it needs the last of them), and the head needs the tail before. Bounds per layer and step:
- experts read before their ids are known, before the static rings are refilled: see below, limited by ring space
  (8 experts today = 15.5 us = 0.64 ms per step at best) and by the matmuls (9.1k of the reads' 10.6k cycles per expert: 14 % of the experts' time);
- every us off the latency chain: 0.041 ms per step. Halving the 16-best stage: 0.17 ms. Halving both exchanges of the tail: about 0.3 ms.

Guessing, on real routes (16 users = 4 places in each of the 4 golden texts, 260 steps, the ranking learned while running: s = s - s / 16 + users that chose it):

| Needed among the first | 8 | 16 | 24 |
|---|---|---|---|
| layers 1 / 2 / 5 / 11 | 0.77 / 0.92 / 0.96 / 0.84 | 0.70 / 0.85 / 0.90 / 0.81 | 0.67 / 0.79 / 0.87 / 0.78 |

More routes (tools/guess_hits.py, 2026-12-26 19:15Z, without boards; the hub's ranking in its own integers, started from zeros; the first table above is
reproduced within 0.05). own_swe32k's routes were not kept (only residuals of its last 640 positions), so the long agent texts of the calibration stand
for it. Layers 11-41 are known for the first row only, where they hit more often than layers 1-10 (7.9 against 7.8 of 8).

| 16 users | layers | experts read | needed of 8 | needed of 16 | same, first 16 steps after a load of the image | ms per step, 8 / 16 |
|---|---|---|---|---|---|---|
| 16 places in 10 texts the model wrote | 1-41 | 151 | 7.90 | 15.5 | 7.4 / 14.4 | 0.63 / 1.23 |
| 16 different long replies, all subjects | 1-10 | 185 | 7.54 | 14.4 | 6.9 / 13.0 | 0.60 / 1.14 |
| 16 places in 4 agent texts of 10K-12K | 1-10 | 175 | 7.59 | 14.6 | 6.9 / 13.2 | 0.60 / 1.16 |
| 4 places in each of the 4 golden texts | 1, 2, 5, 11 | 188 | 7.09 | 13.5 | 6.5 / 12.3 | 0.56 / 1.07 |

Time: 1.94 us per needed expert x 41 layers. 16 guesses also need rings of 22,32, which cost 0.16 ms (measured without guesses): about 1.0 ms net.
**Forecast: 8 guesses 0.60 ms (0.56-0.63), 16 guesses 1.0 ms.** A measurement with the same step again and again guesses right every time (8 of 8)
and shows up to 0.04 ms (8) or 0.12 ms (16) more than texts do: correct it by the hits counted with 16 different texts.

**Open, off in the build the evals run on** (decided 2026-12-26 20:40Z: the rest of the list below needs about 100 minutes of boards, which other work needs more).
To turn guesses on (HY41_GUESS=8, default 0), in this order:
1. Stop 2 below explained: work/hang/runcold.sh (3 to 25 minutes). It ends right after more than 150 s of silence: explained, go on. It stands: there is a
   dump, find the cause first. It ends right but faster: not explained, stay off.
2. 10 x 3840 steps on the current commit with the dump armed: work/hang/guess_rep.sh (15 minutes, 75 GB of host memory).
3. Step time, 42 layers, at 4K and 32K with and without guesses, same commit (2 x 5 minutes). Keep only from 0.4 ms at 32K, after the correction for real hits.
4. All logits equal bit for bit to those without guesses, 16 different texts: `test_step16.py 0-41 texts ram` with HY41_BITS_OUT, then with HY41_GUESS=8 and
   HY41_BITS_REF. The second run also counts the hits with 16 texts (2 x 10 minutes or more).
5. `repeat 2` with guesses (7 minutes), a soak of 30 minutes with them as the default, and a run through changes of program (the ranking starts from zeros then).
16 guesses only if 8 keep their forecast: they need rings of 22,32 slots (HY41_SLOTS), which are not the default, and all of 2 to 5 again.
Not measured at all so far: any step time with guesses. What passed with them: layers 1-3 for 40 steps (1226_081903_step16, bits of copies in other rows included).

**Taken up again for the final build (2026-12-27 09:10Z), off until switched on by the coordinator. Rules, written before any of these runs; they replace the list above:**
1. The stop of 1226_074220 needs a cause by 11:30Z, else guesses stay off and nothing below is run. That run left no dump, so which core waited for what is not known and cannot be read any more.
   What is known of it: silence, nothing else. The candidate is the cause of the other stop: the host's row of the lookup tables later than the 222 ms after which waits in tests give up (tables read
   from the disk). Test: the same commit and arguments with the tables pushed out of the page cache, once with 8 guesses and once with none (work/hang/cold2.sh), each with a dump.
   **Explained** if both runs either stand with the host's row as the first wait given up on every chip's hub and all other cores' first waits for that step or later, or are alive (pages still being read)
   after more than 150 s of silence. Anything else, also a stand with another first wait in only one of the two: not explained, dropped.
   Besides: the guessing code read against every defect found since (tags met by data, values returned by atomics, loopback multicasts, arrival flags, multicasts in no order).
2. 8 guesses, today's code, fitted experts: 16 different texts at 4K and real routes at 32K: every logit equal to the build without; share of guesses needed; fixed and free step; and four paths, each
   counted, each forced, each above 0: guess right, guess wrong, ring full, nothing to guess.
3. 16 guesses only if 8 pass, the same tests. The setting is kept only from **0.3 ms per step at 32K** on (fixed step, corrected to the share needed with 16 different texts), and only if it is not slower than
   without by more than 0.05 ms at 4K, 128K and 1M.
4. A soak of 30 minutes with it: 0 wrong, no stop. All through by 17:30Z, otherwise it does not ship.
Estimate: 2.5 h, half of it waiting for the boards; gain 0.60 ms (8) or 1.0 ms (16) of 21.4 at 32K.

**Rule 1, result (10:01Z): explained, and it is not the guessing.** The commit and arguments of 1226_074220 (1120bb6bed0, HY41_SPARSE=2, `0-9 speed`), tables pushed out of the page cache:

| Run | Guesses | What happened |
|---|---|---|
| 1227_091442_cold8 | 8 | stands in the 4th step, silent for 84 s, no page fault for 60 s, dumped, ended |
| 1227_094838_cold0 | none | the same: silent for 86 s, no page fault for 60 s |

The first waits given up are the same in both dumps, core by core and value by value (work/hang/cold8.an, cold0.an). On all four chips the hub's is the host's row of the lookup tables: wanted feed 7, had 6.
Every other core that gave up waits for something of the 4th step. The row came after all (the flag stands at 9 in both dumps), but later than the 222 ms, and the process had taken 2,065 pages from the disk by then.
A wait that gives up lets the step go on with what is there; after that the step never ends, and the host waits for its token without a word: that is the silence.
It is also the picture of 1226_112107_g8. Not proven: that the page cache was cold at 07:42 on that day; the disk's record of that hour (430,000 more pages read than usual) says so.
Consequences: only tests can stop like this, as served builds wait without a limit; tests of whole layers read the tables from RAM (`ram`), and test_guess.py does too.
The code of the guesses, read against the defects found since: no value returned by an atomic is used, no new arrival flag, one loopback multicast onto words that the hub also writes: the
guesses go out with the present set, in two places of which each is written every second MoE layer. Landing a whole layer late it would bring back older guesses, before they are sent: other guesses, the same on all cores,
so time and no bits. (The set itself goes the same way in every build.) The tag of the lists that old
data could equal (fixed in ae79d5b618d) was in that build, with and without guesses.

Built, off (HY41_GUESS=8, commit 1120bb6bed0). Two runs stopped:
- 1226_112107_g8: **shown from its dump** (work/hang/g8.1.npz). On all four chips the hub's first wait that gave up is the one for the host's engram
  rows of the 4th step (item 72 since the start): wanted feed 7, had 6, and the step's header says 7. Every other core's first wait is for that item or a
  later one: W the 4th engram rows and the 74th header, user cores the owners' 73rd exchange (had 72), lanes and owners the 74th item, K0-15 the 19th window
  layer, K17-19 of chip 0 the new keys of sparse items 14, 15, 16 (layers 1, 5, 9 of this step; K16 has layer 0's, the 13th, which comes before the engram).
  The flag stood at 9 when the dump was read: the host had written feeds 7, 8, 9 by then, without any progress on the device. So the host was late, by more
  than the 222 ms after which waits give up in tests; served builds wait without a limit.
  Why it was late: the test read the lookup tables from the disk. The rows of just these steps read again past the page cache: 125-223 ms a
  feed over 48 steps, the 6th 223 (238 measured on the day).
- 1226_074220_step16: **not shown on that day, explained on 2026-12-27 by the same run with a cold page cache (rule 1 above)**. As it was known then: Same test, same guesses, tables also from the disk, no dump. The queue's watchdog ended it after 150 s without a line
  (last kernel compiled 08:13:14, killed 08:15:46). It is not certain that it stood: that version of the test printed nothing during its 3840 steps. On an empty
  page cache these touch 986,000 different pages of the tables: 153 s at the 0.155 ms a page measured today, about 30 s on an idle disk, and the steps
  themselves take 31 s. So about 185 s of silence are possible, and 85 s were seen that hour without guesses (1226_073823). A run of the same commit and arguments with
  the tables pushed out of the page cache and longer limits would decide it (work/hang/runcold.sh; not run).
Until 3e6128d0a11 the hub's scores of the experts lay partly outside the image that a change of program restores, so after a prefill they began as
foreign data.

When the K cores read the next layer's window (9.4 MB per chip, 18.4 us of the banks' time), layers 0-9, the same step forced 96 times, 32K tokens:

| Window read | ms per step | experts' item, us | window item before a window layer, us | log |
|---|---|---|---|---|
| behind the window item before (as built) | 5.561 | 360.0 | 142.8 | 1226_073823_step16 |
| when the experts' item starts | 5.633 | 377.5 | 123.2 | 1226_073827_step16 |
| 35 us later | 6.117 | 433.1 | 122.5 | 1226_073831_step16 |
| behind the last expert (HY41_KWHEN=1) | 5.540 | 368.1 | 122.5 | 1226_075849_step16 |

The window item gains 20 us either way, the experts lose 18 or 73: reads by others while the readers are busy cost their own time and up to four times
that. Behind the last
expert it costs the experts' item 8 of the 20 us, so 0.02 ms are left at 32K (0.035 at 4K, none at 128K, 0.10 at 1M, one run each).
Not the default: it would take the same bank time as the guesses, and they are worth more.

### Late writes (HY41_STEP16=late, off; rules of 2026-12-27 10:08Z, before the first run)

The new token's rows go to L1 and to DRAM; until now one barrier waited for both before the mark that others wait for. With the switch the L1 copies, the barrier and the mark come first, then the DRAM copies.

| Write | Who waits for the barrier behind it | With the switch |
|---|---|---|
| window layers: latent and rotary row, ring (u_k_a.cpp), 30 layers | the compute kernel (S_KWIN), so o | behind the mark |
| sparse layers: the same row, open group in the pool (`own_row`, u_att_dm.hpp), 12 layers | the compute kernel: the user's last batch, so o | behind the mark |
| sparse layers: the token's key, with a group's 4th token the pooled key (v_kb.hpp) | nobody in the chain: the K core itself, behind the selection, until the next sparse layer | unchanged |
| head: logits (u_w_io.cpp) | nobody: the best tokens leave before | unchanged |

Why nobody reads a row before it is there. (1) Both rows are read again only by the RISC that wrote them, in the next step: the ring by u_k_a, the open group by the user core's RISC 0.
(2) A step is a program; its kernels end behind noc_async_full_barrier, and the next step, a prefill, a one-user step or a snapshot is the next program in the same queue, which starts when this one has ended.
(3) The row's place in L1 is written again for the next attention layer; that layer needs this one's output, and the output's last part leaves only after the writes have left L1 (noc_async_writes_flushed).

Expected: **0.1 ms per step at 32K** (4 us in a sparse layer: the bank's queue is up to 32 groups of 4.6 KB of the 16 users' reads, 2.3 us, and the way there and back; 1.5 us in a window layer). Bound 0.75: 12 x 55 us, the worst
bank of the one-user step, and 30 x 3. More with guesses, whose reads stand in the same banks. No times by bank of this program exist; the fixed step has all users at the same position, so on one bank.
Test (tests/test_guess.py `late`): 16 texts, 4K and 32K, every row's logits equal to the build without; right behind a step, without a pause: a snapshot of each row loaded into it again, one-user steps, a prefill chunk; once more with
every such write held back 0.4 ms (4K): the same bits, and the step slower by that time.
Kept from 0.1 ms on at 32K, and not more than 0.05 ms slower at 4K, 128K and 1M. Hours: 1.0 estimated.

**First board test of guesses and late writes (72b80e760d2, log 1227_100717_guess, rc 0, no wait gave up).** 16 different texts by prefill, then 400 steps of their own next tokens, forced; ms per step:

| Setting | 4K | 32K | rows' logits equal to the build without |
|---|---|---|---|
| none | 23.773 | 23.559 | |
| 8 guesses | 23.599 (-0.174) | 23.355 (-0.204) | 4120 of 4120, 4120 of 4120 |
| late writes | 23.791 (+0.017) | 23.549 (-0.010) | the same |
| both | 23.587 (-0.186) | 23.359 (-0.200) | the same |
| 8 wrong guesses, 128 steps | 23.918 | | 1800 of 1800 |
| 16 guesses in the ring for 8, 128 steps | 23.875 | | 1800 of 1800 |
| late, every such write held back 540,000 cycles | 39.017 (490,000 cycles a layer) | | 4120 of 4120 |

The two runs of 128 steps have no run without guesses over the same steps beside them: only their bits count. Paths, times taken: guess needed 603,091, not needed 55,861, nothing to guess 410 items, ring full for a guess 1,283,361.
Snapshots, one-user steps and a prefill chunk right behind a step are in every row's 4120.

- **Late writes: out** (limit 0.1 ms at 32K, measured 0.010; forecast 0.1). HY41_STEP16=late stays in the code, off: with it off all 32 kernel binaries are what they were (d1f450664e9 against 8d8e349f487). Hours: table "Hours".
- **8 guesses: right, but a third of the forecast** (0.60), with 7.67 of 8 needed. All guesses were in before the set was known (2,015,232 of 2,015,232 readers' items), so they do not come too late.
  Not the matmuls, on paper: with two experts less to read, a reader still has 31.6 x 7.85 us of reads against 33.6 x 6.74 us of products. It found its ring full 3.4 times per item of about 32 experts, so for most it did not wait for the products.
  Suspected: the same banks. The 15.5 us of guesses now fall into the attention item, whose own reads (next window, output projection) already lose 20 us to each other (table of the window read above).
  Not shown: no run has item times with guesses. If it is right, the experts' items are about 14 us shorter with them and the attention items about 10 us longer.
- **Decided 2026-12-27 12:38Z (coordinator): no guesses in the final build.** 0.20 ms at 32K is below the bar of 0.3, and there is no time for the test of 16. They stay in the code, off (HY41_GUESS=0). 16 guesses were never timed in their
  own rings; expected about 0.2 ms, if they scale like 8 and the rings cost 0.16. The fixed step of the speed run, which rule 3 names, was not measured with guesses either.

### Page: the window's current page read whole (HY41_STEP16=page, off; rules of 2026-12-27 13:05Z, before the first run)

A window is 16 units of 32 positions. The unit of position p comes from two pages of the user's ring: rows from p % 32 on out of the page of 512 positions ago, the rows before them out of the current page.
Until now the K core reads the older page whole, waits, then reads the current page's rows over it: 40 small reads at p % 32 from 1 to 16, 80 from 17 on, none at 0, all from one bank and behind the readers' 16 KB bursts of weights.
With the switch it reads the current page whole (40 KB, one read from that bank) together with the 16 older ones, and copies the rows inside its L1. For one user this gave 0.07 to 0.20 ms per step, 0.18 at 32K, bits equal (DESIGN.md).

- **Place**: KPAGE = 0xE7C00 on the 16 window K cores, 40,960 B between the selection's block and KL2; a constant of u.hpp, a part in tests/test_flags16.py, an assertion in tt/decode16/program.py.
- **Which rows**: only those before p % 32. The rest of the current page is 1,024 positions old, or from the user who had the slot before; it comes into L1, but is never copied. The wrong build (HY41_KV_STALE=1, tests only) copies all 32 rows: the logits test must report it.
- **Off**: the 32 kernel binaries are what they are without the change (eb3f38477b8 against 4482a1fa669, tools/stack_build.py). On, one differs: u_k_a. L1 check (tests/test_flags16.py): nothing found; KPAGE moved into the selection's block is reported.

Expected: 0.15 ms per step at 32K with the users spread over the page. Bound: what the plain build loses there against p % 32 = 0; the speed run measures it in the same job. All speed figures so far are at p % 32 = 0, so they do not show this loss, and page gains nothing there.

1. Speed: `test_step16.py speed` with T16_TURNS, plain and page in turns, both at 0, 8, 24 and spread (user u at 7u + 3 further), four contexts; the plain build loaded once more at the end for 32K, for the spread between loads. Every checksum equal between the builds.
2. Kept if it gains 0.1 ms or more at 32K, spread, and no context is slower. Slower means by more than the two plain loads differ at 32K. Otherwise it stays off.
3. Logits (tests/test_page16.py), only if 2 holds: every row's logits equal to the plain build's, bit for bit. Covered, and counted: each of the 32 places in a page, the first and the last too, and the step from one page to the next; users at different places in one step;
   a user who joins behind a prefill, and one behind a snapshot; a user who leaves, and another who takes the slot. The K cores count the items with 0, 1-15, 16 and 17-31 rows of the current page. A path with 0 fails. The wrong build has to differ.

Hours: 0.5 estimated for the build and rule 1, 0.5 for the logits test.

**First speed run (eb3f38477b8, log 1227_130223_step16, rc 0, no wait gave up).** Three loads in one process; the same step 96 times, ms. All 36 pairs of checksums equal. "0, 8, 24": all users at this place of a page; "spread": user u at 7u + 3.

| Context | build | 0 | 8 | 24 | spread | free steps, all users at one place, moving on |
|---|---|---|---|---|---|---|
| 32K | plain | 21.426 | 21.298 | 21.603 | 20.796 | 21.716 |
| 32K | page | 21.426 | 21.233 | 21.384 | **20.648** | 21.580 |
| 32K | plain, loaded again | 21.460 | 21.317 | 21.625 | 20.724 | 21.715 |
| 4K | plain / page | 23.360 / 23.355 | 22.089 / 21.943 | 20.976 / 20.707 | 20.773 / 20.708 | 23.657 / 22.912 |
| 128K | plain / page | 22.308 / 22.290 | 21.896 / 21.845 | 22.422 / 22.205 | 21.814 / 21.716 | 22.610 / 22.434 |
| 1M | plain / page | 32.631 / 32.605 | 31.899 / 31.878 | 32.429 / 32.208 | 31.420 / 31.322 | 32.460 / 32.368 |

- **No context is slower at any place. At 32K, spread, the gain is 0.148 ms against the first plain load and 0.076 against the second, 0.112 against their mean**: the two loads differ by 0.072. The limit is 0.1, so this run does not settle it.
  The window items, one step each, say 0.075 (127.9 us in both plain loads, 125.4 with page, x 30). With all users at 24 the gain is 0.22 to 0.24, there the items say the same.
- The columns are not comparable with each other: other tokens, other experts (32K: 134.5, 131.7, 133.4, 127.4 per layer). At equal experts (0.080 ms per expert) users spread are not slower than at place 0, plain build: 4K 23.26 against 23.36, 32K 21.33 against 21.44, 128K 21.98 against 22.31, 1M 31.92 against 32.63.
  So the 16-user times published at position % 32 = 0 are not too good for users spread. With all 16 at place 24 they are: +0.26 at 32K. The bound in the rules above (loss of spread against place 0) was therefore the wrong one: spread users lose nothing against place 0, page gains there all the same.
- Items at 32K, place 0 (us x number): experts 337.9 x 41 (1.93 per expert + 78.6), window 131.7 x 30, sparse 220.1 x 12, engram 85.0 x 4, dense 78.3. As in 1227_051432, so the ranking below ("What is left at 32K") stays as it is.

**Rule for the repeat, 2026-12-27 14:32Z, before it runs:** three more loads of each build in turns, plain first, 32K only. The gain is the mean of all plain loads less the mean of all page loads at "spread", the three loads above included. Kept from 0.1 ms on, as before; below it `page` stays off, with no third run.

**Repeat (621139c8c43, log 1227_143248_step16, rc 0): `page` stays off, 27 December 14:58Z.** 32K, the same step 96 times, ms; plain and page in turns, one process:

| Place | plain, 3 loads | page, 3 loads | gain, these 6 loads | gain, all 9 loads (plain 5, page 4) |
|---|---|---|---|---|
| **spread** | 20.690, 20.687, 20.703 | 20.609, 20.609, 20.660 | 0.067 | **0.088** (20.720 against 20.632; limit 0.1) |
| 0 | 21.378, 21.393, 21.378 | 21.350, 21.433, 21.385 | -0.006 | 0.009 |
| 8 | 21.249, 21.255, 21.256 | 21.306, 21.194, 21.195 | 0.022 | 0.043 |
| 24 | 21.566, 21.563, 21.564 | 21.361, 21.356, 21.334 | 0.214 | 0.225 |

By the rule above that is the end of it: no third run. HY41_STEP16=page stays in the code, off, and does not change the default binaries. The window items agree: 0.09 ms at spread (128.1 against 125.1 us, x 30), 0.22 at place 24.
It is a gain, only a small one: 100 free steps with all 16 users at the same, moving place take 0.13 ms less (21.71, 21.71, 21.81 against 21.58 three times). That is users who came in the same step.
The logits test (tests/test_page16.py) was stopped while it loaded the weights (14:58Z): nothing depends on it. So whether `page` is right in all its cases is not shown; its checksums were equal in 28 of 28 comparisons with the plain build.
Those comparisons do not yet meet the rule of 2026-12-27 14:50Z (the first build must give at least 20 different tokens per user in 256 steps): the plain build runs once more with the count (a4cc1f68425, queued).

### own_131k_b with 16 users (rule of 2026-12-27 14:33Z, before the run)
The second text at 131,072 (REPORT.md), 3,072 of the model's own tokens behind 127,999, in rows 2 and 11 beside 14 other texts: `LONG16=own_131k_b tests/test_long16.py without`. The bounds are those of the text: KL mean at most 0.020, top-1 at least 95.0 over all 3,072 positions; row 11 bit for bit as row 2.
One run, whatever it gives. The one-user program missed top-1 on this text by one position and stays failed; it is not run again here.

**Result: PASS, with one position to spare** (9f9d937ed60, fitted experts, log 1227_143339_long16, rc 0, 366 s). Positions 127,999 to 131,070, all 3,072: KL mean 0.01394 +- 0.00180 (at most 0.020), median 0.0032, 95th percentile 0.057, largest 0.77; top-1 95.05 +- 0.95 % (2,920; the bound needs 2,919).
Row 11, another slot, its own read of the prompt, five steps later: 3,072 of 3,072 rows of logits bit for bit those of row 2. Logits are numbers in 3,077 of 3,077 steps, no wait gave up.
That it passes where one user fails (2,918, 1227_100104_spec, KL 0.0138) is two positions of 3,072, far inside the interval: the two programs are equally accurate here, and the text's top-1 lies at the bound for both.

### The synthetic state of the speed runs (27 December, rules of 16:25Z before the run)
`test_step16 speed` makes every context above 4K by hand: 3,840 real tokens per user again and again through the page table, positions set forward, and window rows in the ring whose rotary part belongs to their old positions. **At 32K its users fall into loops**: in 256 free greedy steps
46, 8, 13, 15, 12, 27, 3, 14, 14, 1, 16, 25, 47, 25, 44, 5 different tokens (1227_145516_step16, a4cc1f68425); by the rule of 20 the comparisons at 32K FAILED. 4K (20 to 82), 128K (23 to 77) and 1M (36 to 103) meet it. All 16 checksums are those of 1227_130223.
- **Times.** Such text needs fewer experts than real text. 16 real texts, read by prefill, 400 forced steps (1227_100717_guess, plain build): 23.56 ms at 32K, not 21.4 to 21.7; 23.77 at 4K. So every 16-user time above 4K in this file that comes from `speed` is a time on a synthetic state and probably too short. tests/test_real16.py gives the figures to report.
- **Decisions that rested on it.** Page (off) was decided on this state alone: 0.088 ms at 32K against a limit of 0.1. So were the times at 32K, 128K and 1M for HY41_SUM=1, ROT=4 and the ring splits; at 4K the state is a real text. Guesses and late writes (both out) were decided on real texts by prefill (test_guess), only the forecast used this state.
  Two builds were always compared in the same state, on the same tokens and the same experts, so their differences hold for that state. How they carry over to real text, with about 27 experts more per layer, is not measured.
- **Return code.** The verdict line over the checksums was printed but did not end the run with rc 1, from eb3f38477b8 to a4cc1f68425, neither for a mismatch nor for a poor base. Three runs have that line, and none says DIFFER: 1227_130223, 1227_143248, 1227_145516. The last one says FAIL and ended with rc 0. Before eb3f38477b8 checksums were only printed and compared by eye. Now both go through check().

Is the state itself sound, or does a kernel fault make the loops? `test_step16 state` (limits by the coordinator, before the run):
(a) from the same state the one-user program says the same 256 greedy tokens for users 6, 9 and 15 as the 16-user program, or their first difference lies where the first two logits are less than 0.1 apart in either program;
(b) all 16 users with the sampler at temperature 1: at least 20 different tokens each in 256 steps; (c) the text that users 6, 9 and 15 read last and say first is printed. If (a) and (b) hold, the comparisons at 32K count, and the count uses the sampler from then on. If one fails, the final build stops.

**Result: PASS (1227_162224_step16, 2b1e5d33458, 264 s of boards).** The state is that of the speed runs (8bf2da8a).
- (a) Users 6, 9 and 15: 256 of 256 greedy tokens the same with one user as with 16. No near tie was needed: the first two logits are never closer than 0.93, 0.87 and 0.25 (16 users).
- (b) At temperature 1 the 16 users have 110, 83, 41, 71, 72, 110, 97, 107, 39, 42, 39, 116, 127, 50, 54, 122 different tokens. The greedy round repeated afterwards gives the same 4,096 of 4,096 tokens.
- (c) They are loops: user 6 "E[x]E[x]E[x]", user 9 "196196196", user 15 "tt-run`tt-run`", each behind ordinary text of documents and sources.
- By the rule the comparisons of 1227_130223 and 1227_143248 count at 32K too. 1227_145516 stays recorded as failed at 32K: it was judged by greedy text.
- What it does not show: both programs read the same state, weights and tables, and the 16-user program wrote that state. A fault that both share would pass (a). That such faults are absent rests on the comparisons with fp32 on real text (long16 today at 131K, the texts above), not on this test. fp32 has not been run on this state, so that the state itself makes the loops is likely, not shown.
- From now on `speed` counts the tokens of 256 steps at temperature 1, limit 20 as before. They run before the greedy steps, so the checksums should stay as they are; not run on the boards yet.

### Step times on real contexts: tests/test_real16.py (these become the reported 16-user figures)
Prompts are read by prefill at their true positions; the steps begin at their ends, with the users at 16 different places of a page.
- 4K and 32K: 16 different texts, four or five of their own, the others windows of own_131k and own_131k_b in turns. 4K reads 60,280 tokens, 32K 519,032.
- 128K and 1M: one common prefix (the first 126,976 or 1,044,480 tokens of long1m), read once and shared through the page tables; behind it 16 tails of their own of 3,717 to 3,839 tokens. 1M needs 4,337 blocks = 1,110,272 tokens of the pool of 1,572,864.
- Three timed rounds of 256 steps from the same state, timed from step 16 on: greedy, sampler at temperature 1 (at least 20 different tokens per user, or FAIL), and the texts' own tokens, forced. Then an untimed round that reads the experts per layer in 8 steps: the DRAM bytes per step and the utilization follow from those.
- Greedy counts below 20 are printed and do not fail: the speed is then that of a loop, and the round with the sampler is the one to quote.
- Limits of what this shows: at 128K and 1M all users have the same prefix, so a page of keys that several choose is the same DRAM page; 16 different contexts of 1M do not fit in the pool. Forced steps contain the host's reload.
- The preparation is proven on the host (`dry`): a block for every position and none twice, the prefix the same blocks, every tail its own, no table over 4,096 columns, 16 different texts in front of the steps. The first version had 4,097 columns at 1M and would have broken off there.
- Time, estimated: 4K and 32K 7 minutes (loading 4, reading 1.5). All four 15 minutes: loading 4, reading 32K 1.4, 128K 0.7, 1M 5.1 (the prefix alone 283 s, REPORT.md), rounds and counting 3.

**Result at 4K and 32K: PASS (1227_162330_real16, b0012edd6df, one run, 291 s of boards; estimated 7 minutes).** Milliseconds per step over 240 steps:

| Context | Greedy | tokens/s, all / per user | Temperature 1 | tokens/s, all / per user | Forced, own text | Experts per layer (min-max) | Floor, ms | DRAM utilization | The table before (synthetic above 4K): fixed step, experts |
|---|---|---|---|---|---|---|---|---|---|
| 4096 | 24.12 | 663 / 41.5 | 24.24 | 660 / 41.2 | 24.27 | 174.1 (125-211) | 18.14 | 0.748 | 23.42, 161.7 |
| 32768 | 23.64 | 677 / 42.3 | 23.78 | 673 / 42.1 | 24.29 | 172.1 (123-205) | 18.15 | 0.747 | 21.48, 134.6 |

- Experts, floor and utilization belong to the forced round: means of 8 of its 256 steps (standard error 1.5 and 1.2 experts), floor from tools/roofline.py, which gives the floors published before to the last digit with their experts.
- **At 32K the reported 738 tokens/s become 677 (greedy) and 673 (temperature 1), 8 to 9 % less; at 4K 692 become 663, 4 % less.** At 4K the old state was real text too: there the difference is other texts and places in a page, not a wrong state.
- The step is no slower than known, it reads more: the old fixed steps plus 0.080 ms per further expert give 24.41 and 24.48 ms, measured 24.27 and 24.29. So real text at 32K needs 37 experts per layer more than the loops, and utilization is higher than published (0.71), not lower.
- Different tokens per user at temperature 1: 30 to 134 at 4K, 44 to 156 at 32K. Greedy: 27 to 134 and 19 to 142; at 32K one user (row 2) has 19, so the round at temperature 1 is the one to quote there.
- Not known: the spread between runs of this test, and experts of the free rounds (not counted). 128K and 1M wait for the final build's run; until then their published times are of the synthetic state and probably too short by about as much.

**The step part by part, in the same test (from the final build's run on; not run on the boards yet).** In the untimed forced round, at 8 places of the text the same step runs 32 times by the host's clock; behind it the hub's item clocks and experts of the last one are read. So the parts, their floors, their sum and
the step belong to the same step. The kernels always write these clocks, in the served build too, so reading them changes nothing.
- Printed at each context: us per item by kind and layer; a table of window, sparse, experts, dense, engram, head, and start with the time between steps, each with its floor from tools/roofline.py (the counted experts, layer by layer) and its gap; the parts' floors have to add up to the whole floor.
- The head ends when the hub has published the tokens. Start and the time between steps have one row: no clock separates them, and one more would mean new kernels.
- Check: 0.3 to 1.0 ms of each step are left for start, head and between steps. The older speed runs give 0.49 to 0.73 (1226_204136, 1227_130223, 1227_143248).
- Tried on the host. `log` on 1226_204136 gives the gap table above again (largest difference 0.01 ms), and on 1227_143248 and 1227_130223 every place passes. The whole test at all four contexts with a stand-in for the boards (work/hang/fake_real16.py) finds the parts that were put in; a step 2 ms longer than its parts ends with rc 1; without the head's clock the
  three small parts share a row. The raw numbers go to work/long/real16_*.npz before they are evaluated, and an error in the evaluation fails the run without ending it: `test_real16.py parts FILE` repeats it without the boards.
- Added time on the boards: about 0.5 minutes for all four contexts.

**The stop of 1227_165714_real16 (4K, temperature 1), read from the code and older dumps; written 17:15Z, before the rerun.** Greedy round 24.969 ms (24.123 at 16:45Z), then silence for 300 s, ended by the queue's watchdog, no dump. The kernels of the decode steps are those of the good run: between b0012edd6df and b54cc2d04c0 only
p_x_work.cpp and tt/prefill/frame.py changed under tt/.
- **Not every wait has a limit.** HY41_BAIL covers the waits for counts and tags. Two kinds have none: the reader's loop for the experts' ids (u_read.cpp:57, `S_ID`) and the handshakes through circular buffers (`take`, u_dm.hpp:93). In 1227_094838_cold0 (host's row late) exactly these stand: of the 32 W cores of all four chips 128 readers in
  that loop and 128 kernels in `take`; all others had finished the step (items 92, the W cores 69). So after one limit has run out a step can stand for good.
- **But the greedy round was probably not such a case.** In all three known stops (1226_112107_g8, 1227_091442_cold8, 1227_094838_cold0) the very step whose wait gave up never ended; this round ended, with 256 tokens per user and logits that are numbers. And 0.846 ms x 240 = 0.203 s is less than the limit of 0.222 s: a full limit needs an undisturbed step of
  at most 24.04 ms. More likely: a host late by less than the limit (one time or several), which costs time and no bits; then in the next round one later than the limit. That a round can end after a wait gave up is not excluded by the code. The test did not look, so it is not known.
- **Between the two rounds** nothing waits for the host's rows. `tokens` ends after 10 s with an error; `force` has no wait for the host (reload raises when its 64 places are full; the arena loads nothing, the image is the same). Without a limit are synchronize_device, reading the logits, and starting the snapshot copies or a step when the command queue is full: they wait for
  the device, and so are where the test is silent when a program stands. The host's thread has no limit either: it answers feed n only while the device's line shows n; if it sleeps while the device goes on by two feeds, it never answers again. In builds without HY41_BAIL the device waits for it, so that cannot happen there.
- **A dump if the host was late:** on all four chips the hub's DM0 (core (5,5)) has as its wait that gave up a flag of the host's rows (0x112000 + 0xC040 x 0 to 3), wanted n, had less, the header's feed is n; every other core's noted wait is for that item or a later one; the 32 W cores of each chip lack items, their readers in u_read.cpp's loop. The flag may stand at n or
  above by then (the row came late) or below (the host's thread still sleeps, or has lost its place).
- **A dump if it is the program:** anything else. No noted wait at all and yet a standing step; or a noted wait for an item before the engram's; or the hub's first is another counter; or only some chips' hubs have the host's flag; or the flag had n when the hub gave up.
- **Call stacks alone do not tell the two apart**, the W cores stand alike; the noted waits in L1 are needed. DJOB_TRIAGE=1 saves call stacks and no L1. work/hang/watch.sh saves both; it needs the line "RES L1 base", which the test prints from 61f94aba6e0 on. Read with work/hang/an2.py.
- **From 61f94aba6e0 on** the noted waits are read behind every round, before its time is printed; one that gave up ends the test without a time. Beside every time: the host's feeds of 0.2 ms and more, page faults from disk or swap, pages swapped. So a round that was only slow, as this one perhaps, can be told as well.

### What is left at 32K on the final setting (paper, 2026-12-26 19:10Z; nothing here is built)
Times: the fixed step of 3d77ca4766d with SUM=1 (1226_151549), 133.5 experts per layer. The final setting adds ROT=4 (+0.05 measured) and the router's exact sums (at most 1.8 us x 41 = 0.07, estimated): about
21.4 ms; measured since: 21.48 at 134.6 experts, 21.43 at 134 (1226_204136). The table is still that of 3d77ca4766d. Floor: tools/roofline.py's bytes at 512 GB/s with the same experts, 15.07 ms.

| Part | Measured, ms | Floor, ms | Gap, ms | Where the gap is |
|---|---|---|---|---|
| experts, 41 | 13.73 | 11.21 | 2.52 | 62 us per item: head 25, tail about 40 behind the last expert; the experts themselves run at the banks' rate (1.94 us each) |
| sparse attention, 12 | 2.63 | 0.88 | 1.75 | 146 us per item: query round the chips to 40, list of groups, 58 for the attention on the user cores, 50 of tail |
| window attention, 30 | 3.95 | 2.69 | 1.26 | 42 us per item: tail 32 behind o_proj; 7.7 of bytes read four times (q_a, kv_a); 116 us before a sparse layer, about 140 before a window layer |
| start, head, between steps | 0.55 | 0.19 | 0.35 | not split up |
| engram, 4 | 0.34 | 0.05 | 0.29 | an item's tail for 12 us of weights |
| dense, 1 | 0.08 | 0.07 | 0.01 | |
| sum | 21.28 | 15.07 | 6.2 | |

The tail is in 84 items: 1 us of it is 0.084 ms per step. Now, us, behind o_proj's last product (one window item alone, cc512c24067, 1226_161524, slowest chip):

| last parts at the owners | chip's sum | chips' exchange | products of the connections | scalars over the user cores and the hub | next input | multicast | all |
|---|---|---|---|---|---|---|---|
| 7.3 | 1.6 | 2.8 | 6.1 | 5.5 | 5.8 | 3.0 | 32 |

Ranked. "Bound" is what the step can lose at most by it, "expected" what I would plan with. The bounds do not add up: they share the same tail and the same banks.

| | What | Bound, ms | Expected, ms | Hours | Bits | Main risk |
|---|---|---|---|---|---|---|
| 1 | 16 guessed experts per layer (built for 8, off). 14.4 of 16 are needed on real routes = 28 us x 41 = 1.14; rings 22,32 cost 0.16 (measured without guesses). 8 guesses: 0.60, no change of rings | 1.5 (from there on the matmuls are the limit: 1.67 us an expert) | 1.0 | 1-1.5 | equal by construction (sums are exact), to be shown | two runs with it stopped, one of them not explained (see "Guessing"); needs its own soak |
| 2 | next input and products of the connections on the owners (11.9 us x 84) | 0.5 if halved | 0.2 | 1 to count cycles, then 3 | equal only if the order of operations stays | whether half is possible is not known; count first |
| 3 | o_proj's outputs from another start on each core, so that not all 32 send to the same 4 owners at once. SUM=2 halved the same data and gave 0.11 | 0.21 (5 us x 42) | 0.15 | 2-3 | equal | the reader has to start inside a segment that is not cut at bursts |
| 4 | selection: counting on both data-movement RISCs (written once, e4a7f346506). List after 45 us at 32K, paper 15.7 | 0.35 | 0.07 (39 measured in place of 45) | 1 | equal (whole numbers) | 4 KB of code; at 128K it was 6 us slower |
| 5 | scalars: shorter way over user cores and hub (5.5 us x 84) | 0.2 | 0.1 | 2 | equal | |
| 6 | sparse attention on two cores per user | 0.24 (20 us x 12) | 0.18 | 5 | **change** (another order of sums): all accuracy runs again | only 3 cores are free; K cores would have to help |
| 7 | experts' exact sums, 5.6 us, several chains at a time | 0.11 | 0.1 | 2 | equal (exact) | |
| 8 | 16 best of 512 on more RISCs, 5.8 us | 0.12 | 0.09 | 1.5 | equal | kernel config buffer of the user cores: 784 B left |
| 9 | start, head, between steps: measure first | 0.35 | ? | 0.5 to measure | - | |
| 10 | router's exact sums on 8 owners in place of 4 | 0.07 | 0.04 | 0.5-1 | equal | |

Not worth it: summing q_a and kv_a over the chips in place of reading them whole (0.32 ms of bytes, but one more exchange in the chain of 42 items); bf16 parts (measured 0.11, dropped); the K cores' window read at
another time (0.02); other rings by themselves.
Order proposed: 1 alone first (8 guesses, hits, bits, soak; then 16), it is as much as all others together. Then 3 and 10, then count cycles for 2. With 1, 3 and 10: about 20.3 ms, utilization 0.70 -> 0.74.

**The latency chain: where its time goes, and what is built for it** (times: log 1226_023239_dec16; HY41_SUM=1 is the default since cc512c24067, measured below).
The exchanges between the chips are not what is slow in the tail, the owners' sums are. An owner adds 32 half tiles per half tile of result (10 for the
up projection) in fp32 on the SFPU: 4 KB to DEST, then a chain of dependent additions, about 105 cycles per half tile, one after the other.

| Part | Now, us | Expected | How |
|---|---|---|---|
| owners' sums of an attention item: 96 half tiles | 7.5 | about 2 | FPU, two at a time, read as TF32 into an fp32 sum (HY41_SUM=1) |
| the same for latents and scores (32) and the up projection (30) of an experts' item | 2.5 + 2.3 | 0.7 + 0.7 | the same |
| experts' sums (64) | 5.6 | 5.6 | must be exact on the grid of OEX: 24 bits, the FPU reads 11 |
| o's parts from the W cores: the last one arrives so long after the last product | 10.5 | about 3 | all 32 cores send to the same 4 owners at a time, 196 KB into each at 64 B per cycle = 2.3 us per group, and the matmul needs 2.0: in bf16 half of that (HY41_SUM=2) |
| 16 best of 512 | 7.1 | 5.8 | the heap built with -O2 (counted instructions, with a model that gives 7.2 for the form before) |

Estimate per step, if they add up on the critical path: HY41_SUM=1 42 x 5.5 + 41 x 3.4 us = 0.37 ms, HY41_SUM=2 42 x 7.5 us = 0.31 ms more, the heap 0.05 ms.
Accuracy on the host (reason, layers 2 / 5, 16 rows, o over the four chips against fp32): now 1.26e-3 / 1.61e-3, TF32 1.26e-3 / 1.62e-3, bf16 parts 1.61e-3 / 2.16e-3.
Dropped before building: a threshold for the 16 best from the step before (golden scores: missed in 4-36 % of the steps, and 110-340 of 512 scores
pass it), and collecting with rare cuts instead of a heap (exact, but about twice the heap's time).

## Item checks (`tests/test_dec16.py`) whose limits had been raised or that had been dropped
The first limits stand again (fa0e875ce8f and the commit of this list). Values are the worst user's relative error in the last run that measured it, all of 2026-12-26 and
most from before the build now served; the sparse items' are from kernels equal to the served ones (dfbbf310fb3, 3923cf275a1). "Fails" is what that value means against the limit, and it counts as failed.

| Check | First limit | Raised to, in | Last value (log) | At the first limit |
|---|---|---|---|---|
| sparse, divisors against the reference | 1e-2 | dropped, dcc138826f9 | 1.9e-2 reason (1226_132749), 1.2e-2 mixed4k (1226_132754) | **fails** |
| sparse, sums over all chips, per head | 1e-2 (first version's check) | 3e-2 when written, a086dfa15b8 | 2.6e-2, 2.5e-2 (the same two) | **fails** |
| sparse, sums from the device's query, per head | 1e-2 (new, dfbbf310fb3) | - | layer 5: 5.9e-3 reason, 1.8e-2 mixed4k (the same two); layer 1: 2.6e-2 mixed4k (1226_135514) | **fails** |
| sparse, sums from the device's query, per user | 1e-2 | - | layer 5: 2.7e-3, 7.6e-3 (the same two); layer 1: 1.0e-2 (1226_135514) | **fails** on layer 1 |
| first sparse version, last job: sums per head | 1e-2 | 3e-2, a086dfa15b8 | 1.6e-2 (1226_035003) | **fails** |
| experts, latent (moe_in) | 5e-3 | 2e-2, taken over from test_dec.py (9b1ae11c845) | 9.5e-3 (1226_014753) | **fails** |
| experts, shared expert | 1e-2 | 3e-2, taken over from test_dec.py (9b1ae11c845) | 9.0e-3 (1226_014753) | holds |
| streams after an item that is not the experts' | 5e-3 | 1e-2, taken over from test_dec.py (0f1b31f0331) | 4.2e-3 (1226_033130) at most | holds |
| sparse item alone: streams after it, next input, copies of it | 5e-3, 1e-2, equal bits | not run: `compare` returned before them for the second version, a086dfa15b8; they run again since a2d7cad1571 | streams 3.4e-3, 4.4e-3, layer 1 1.9e-3; next input 3.9e-3, 5.5e-3; bits equal | holds |
| streams after chained layers | 0.1 (test_dec.py) | 0.15 when written, 8ffe5a7682d | 4.6e-2 (1226_023239) | holds |
| first sparse version, kv_a, rope part | 1e-2 | dropped, 44f7ec7247d | 9.9 (1226_025335) | **failed** when it was dropped |
| copies in other rows (test_step16) | equal bits | equal values, 87d05a3505c: +0 and -0 passed as equal | all rows equal at every run of `repeat`, which compares values too | not known for the sign of a zero |

Causes, as far as known:
- divisors and sums: exp(score / 16) enlarges the errors of what goes in, the query (6.7e-3 to 7.0e-3 off on the latents) and the latents in bf16. The formats alone (input, queries, latents
  and keys bf16, weights bfp8, everything else fp64; `format_share` in test_spec_item.py; on the host, the same 16 positions) give for the worst row:

  | | sums per head: formats alone | measured | divisors: formats alone | measured |
  |---|---|---|---|---|
  | reason, 709-1980 | 2.7e-2 | 2.6e-2 | 1.3e-2 | 1.9e-2 |
  | mixed4k, 711-3888 | 3.9e-2 | 2.5e-2 | 1.7e-2 | 1.2e-2 |

  So with these formats no kernel can keep the two limits, and both checks stay as failed. What the kernels add themselves: against fp64 on the device's own query the divisors are off by
  1.4e-3 and 2.2e-3, the sums by 2.7e-3 and 7.6e-3 per user. o, the quotient, is within its limit (5.9e-3, 7.6e-3 of 1e-2).
- sums from the device's query, per head: two causes in the check's inputs and one in the arithmetic. Worst of 32 rows x 32 heads, mixed4k, fp64 on what the user cores hold
  (`HY41_DUMP`, 1226_135510 and 1226_135514):

  | | layer 5 | layer 1 |
  |---|---|---|
  | the reference's groups, its own new row (the check) | 2.7e-2 | 2.6e-2 |
  | the new token's row as the device wrote it | 2.7e-2 | 2.6e-2 |
  | the groups the device chose | 1.1e-2 | 1.4e-2 |
  | both: the kernels' own part | 4.3e-3 | 1.2e-2, 2 of 1024 heads over 1e-2 |

  Past position 2048 the device chooses 0 to 4 of the 511 groups differently, all of them near the cut (24 in 12 rows on either layer). The formats alone (query and head weights bf16,
  keys bfp8, scores fp64) miss 19 on layer 5 and 23 on layer 1 at the same positions, fp64 without rounding none. The check stays and counts as failed; d6f610bd69e puts the
  one with the device's groups and row beside it, at the same limit, b9851e5ca33 for both sets of 16 positions: on layer 1 it fails with the kernels as they are (1.2e-2; the first
  set alone would pass with 9.8e-3). What layer 1 has left is the next section.
- moe_in: the bfp8 weights, by the one-user test's check on the same weights (2.3e-3 and 1.8e-3 of 4e-3, 1226_012858_dsadec); this test has no such check of its own.
- kv_a: not established. Nothing was written down when the check went. Only the first version was concerned, which is deleted; the one left checks the token's rotary part.

## The error of the sparse attention's scores: the FPU's lanes
Source: tt-isa-documentation, TensixTile/TensixCoprocessor/MatrixUnitArithmetic.md (exact model, Blackhole). MVMUL adds products in lanes of 8. In each fidelity phase a lane takes its largest
product's exponent, shifts the others to it and **rounds each to 10 fractional bits** before it adds them. A small product beside a large one loses its low bits there; DEST as fp32 comes too late
to help. The rotary part of q . l (64 places, tiles 16 and 17) has products of some hundreds that cancel, the latent part has not.

Evidence, layer 1, mixed4k (1226_135514), the model computed on the host from the tiles the user cores held:

| | measured | the model |
|---|---|---|
| score, back from the exponential, 57,590 scores of 5 heads: rms, largest error | 0.051, 0.26 | 0.044, 0.25; correlation with the measured 0.85 |
| what is left without the model's part | 0.0267 | the bf16 rounding of the exponential alone: 0.0265 |
| of it from the 16 latent tiles / the 2 rotary ones | - | 0.0006 / 0.044 |
| sums, 32 rows x 32 heads: worst, over 1e-2, over 5e-3 | 1.2e-2, 2, 18 | 1.2e-2, 2, 18 |
| the same with HiFi4: worst, over 1e-2, over 5e-3 (trial, 1226_140946) | 1.2e-2, 3, 22 | no gain: rms 0.044 with HiFi3 and with HiFi4 |

An error of 0.16 in a score is 1 % in its exponential, so it shows where one token carries most of a head's sum (position 1891, head 16: 80 %). In o it mostly cancels (3.9e-3 there), as
sum and divisor carry the same factor.

`HY41_ROT=4` (u_att_c.hpp, the default since cc512c24067; 1 is as before): the rotary tiles in 4 passes, pass p with the query's places p, p + 4, .. and zeros elsewhere, so 2 products share a lane instead of 8. Other
orders by the model, rms of the score on layer 1: 2 passes 0.032, 4 passes 0.020, 8 passes 0.011; the two sources swapped 0.044; the places sorted by size 0.033.

Measured from 3bb4a6dbce4, mixed4k, 32 rows x 32 heads, against fp64 on the device's own query, groups and row:

| | worst head | over 1e-2 | over 5e-3 | divisors | o, their quotient | log |
|---|---|---|---|---|---|---|
| layer 1, 1 pass | 1.2e-2 | 2 | 18 | 1.0e-2 | 5.1e-3 | 1226_144106 |
| layer 1, 2 passes | 7.7e-3 | 0 | 14 | 7.4e-3 | 5.0e-3 | 1226_144109 |
| layer 1, 4 passes | 7.7e-3 | 0 | 6 | 6.9e-3 | 3.6e-3 | 1226_144101 |
| layer 5, 1 pass | 4.3e-3 | 0 | 0 | 3.2e-3 | 2.5e-3 | 1226_135510 |
| layer 5, 4 passes | 4.2e-3 | 0 | 0 | 2.8e-3 | 2.5e-3 | 1226_144104 |

Against the fp32 reference o does not get better (layer 1 7.8e-3 to 8.2e-3, layer 5 7.6e-3 to 7.7e-3): the rounding of the inputs is larger than this effect. The split query has no L1 of its own: it stands in UOB, which the same kernel fills after the last score. The default's
code changed too in 3bb4a6dbce4 (shared functions, for room in the kernel config buffer); all its words of query, exponentials, sums and parts on layer 1 are equal to those before.

### HY41_ROT, HY41_SUM and the ring split: time per step and decision
`test_step16.py 0-41 speed` from 3d77ca4766d, the same step 96 times, ms, difference from the default of that commit (ROT=1, SUM=0, rings 38,16):

| | 4K | 32K | 128K | 1M | log | decision |
|---|---|---|---|---|---|---|
| default then | 23.565 | 21.679 | 22.519 | 33.060 | 1226_151540 | |
| HY41_ROT=4 | +0.020 | +0.049 | +0.020 | +0.139 | 1226_151545 | default, **over its limit at 1M** |
| HY41_SUM=1 | -0.281 | -0.403 | -0.311 | -0.437 | 1226_151549 | default (asked for: 0.15); measured with the router's scores summed that way too, see below |
| HY41_SUM=2 | -0.393 | -0.508 | -0.539 | -0.582 | 1226_151553 | removed: 0.11, 0.11, 0.23, 0.15 beyond SUM=1, asked for: 0.2 |
| rings 30,24 | +0.017 | +0.004 | +0.016 | -0.005 | 1226_151556 | no gain; equal checksums, so this is also how far two runs differ |
| rings 22,32 | +0.115 | +0.159 | +0.105 | +0.077 | 1226_151600 | slower; 38,16 stays |

HY41_ROT=4 costs more than its limit of 0.1 ms per step at 1M (0.139). The limit named no length, so it is not kept there. The main session accepted that knowingly on 2026-12-26: 16
users at 1M at once do not fit in the pool, ROT=4 and SUM=1 together were expected to be faster than before at 1M too (they are, by 0.32, next table),
and it brings layer 1's failing check under its limit.

**Both together, router exact, as they stay** (2026-12-26 22:49Z). Fixed step, ms: same tokens at the same positions, read in as given tokens before, same `speed` test in both builds. Between 3d77ca4766d and
25b8830d868 the 16-user program changed only in these settings and in the router's sums, which are SUM=0's again:

| | 4K | 32K | 128K | 1M |
|---|---|---|---|---|
| old settings, 3d77ca4766d (1226_151540) | 23.565 | 21.679 | 22.519 | 33.060 |
| new settings, 25b8830d868 (1226_204136) | 23.420 | 21.482 | 22.295 | 32.742 |
| difference | -0.145 | -0.197 | -0.224 | -0.318 |
| the same at equal numbers of experts (0.080 ms per step for one more per layer) | -0.137 | -0.229 | -0.208 | -0.342 |
| sum of the two single rows above | -0.261 | -0.354 | -0.291 | -0.298 |
| later: constants per layer and fitted experts, 9c9cdc187cb (1227_051432_step16, `speed`) | 23.340 | 21.390 | 22.228 | 32.513 |

Spread: two runs with equal checksums (rings 38,16 and 30,24) differ by 0.004 to 0.017; the four runs of the old settings at 4K with equal checksums, from three builds, lie within 0.053. The new settings ran once. So a gain is shown at all four
lengths, at 4K about three times that spread, but smaller than the single rows promised at 4K to 128K. The router's exact sums were estimated at 0.07 of it; the rest is not explained. The state differs in last bits
between the settings, so the experts do too (by 0.1 to 0.4 per layer).
Free runs in the same two logs: 23.34 / 22.11 / 23.09 / 33.06 -> 23.12 / 21.69 / 22.62 / 32.56; their texts part, so they show less. Runs before 77d1174d073 (13:00Z, among them 21.64 / 22.39 / 32.89) had another page table
behind 4096 and are no comparison there.
ROT=4 is not there for speed: it costs 0.02 to 0.14 and brings the worst error of layer 1's heads from 1.2e-2 to 7.7e-3 (limit 1e-2). SUM=1 more than pays for it.

### Where HY41_SUM=1 is allowed, and the bar for it
SUM=1 reads the partial sums as TF32 (11 significant bits). Sums that feed a choice were looked at one by one, SUM=0 -> SUM=1:

| Sums | error | choice | decision |
|---|---|---|---|
| routing scores, layers 2, 5, 11, reason and mixed4k (11185c7971b) | median 4.7e-5 -> 7.6e-5, rms 8.0e-5 -> 1.07e-4, larger in all six cases | experts as fp32 for 179 -> 178 of 186 users; layer 2's check at 15 of 16 failed | exact again in e0426d59f44: scores and sets equal SUM=0 bit for bit |
| sparse attention, the token's head weights, layers 1 and 5, mixed4k | median 7.36e-4 -> 7.34e-4, 1.48e-3 -> 1.49e-3 | groups missed 24 -> 23, 24 -> 24 of 6132 | SUM=1 |
| sparse attention, the token's own row, layers 1 and 5, both texts | its score's rms 9.8e-3 -> 1.05e-2; mean square +1.3e-5 +- 1.6e-5 (95 %), larger for 73 of 124 positions: not shown, not excluded | none | SUM=1, if the texts agree |

Against it: on layer 1 of reason the sums from the device's query get worse, rms 4.83e-3 -> 5.95e-3, worst 1.8e-2 -> 2.3e-2 (over the limit of 1e-2 with both settings; 1226_173640, 1226_173645).
The other three cases stay as they were (rms within 2 %).

The bar was set by the main session on 2026-12-26, 18:05Z, before any of the paired numbers existed. New settings (ROT=4, SUM=1 outside the router) less old ones (ROT=1, SUM=0), over the four own_*
texts and over own_swe32k: SUM=1 stays if in both sets the mean KL difference is at most +0.0003 and the upper end of its 95 % interval at most +0.0008. Otherwise it goes out everywhere and the
build is qualified again. Both runs from 0c4763cf7d0, compared with tools/paired_kl.py.
If SUM=1 fails, ROT=4 alone (SUM=0) is run on both sets and has to meet the same bar against the old settings; if it fails too, both defaults go back to ROT=1, SUM=0 and repeat 0 is run on
that build (set by the main session at 18:13Z, also before any paired number). Top-1 in pairs is shown beside it and has no bar of its own.

Result (19:05Z): inside the bar in both sets, **ROT=4 and SUM=1 outside the router stay**. New less old settings by position, 95 % interval over blocks of 64:

| Texts | positions | KL old -> new | difference | top-1 old -> new | first token right with new / old alone | logs old, new |
|---|---|---|---|---|---|---|
| four own_* | 11,188 | 0.01691 -> 0.01696 | +0.00005 (-0.00022 to +0.00033) | 95.69 -> 95.51, -0.18 (-0.37 to +0.01) | 54 / 74 | 1226_181328, 1226_173654 |
| own_swe32k | 17,509 | 0.00831 -> 0.00821 | -0.00010 (-0.00028 to +0.00008) | 97.30 -> 97.35, +0.05 (-0.10 to +0.19) | 87 / 79 | 1226_181141, 1226_173701 |
| own_* from 2048 on (no bar) | 4,424 | 0.01537 -> 0.01580 | +0.00043 (-0.00013 to +0.00099) | 95.43 -> 95.34, -0.09 (-0.36 to +0.18) | 20 / 24 | |
| mixed4k (no bar) | 186 | 0.0352 -> 0.0392 | +0.0040 (-0.0013 to +0.0093) | 94.09 -> 92.47 | 1 / 4 | |

Against it: as a set of its own, own_* from 2048 on would miss the bar, and top-1 is lower on all five short texts. own_swe32k, nearly all of it behind 8K, shows neither.
own_swe32k with 16 users against one user (fd5149841c9), by position: KL +0.00002 (-0.00018 to +0.00023), top-1 -0.03 (-0.17 to +0.11); its two rows, 37 steps apart, are bit for bit equal at all
17,509 positions, with the new and with the old settings.
Repeat 0 of 0c4763cf7d0 (1226_173657): 6,400 of 6,400 rows at 1000-1199 and 3,840 of 3,840 in the long pairs. It compares nothing at 2060-2259 and 3700-3899; that is what repeat 2 is for.

## Selection for 16 users (`tt/kernels/v_*`, tests/test_v_sel.py)
A chip's batches (4 key blocks of one user: 64 groups, 1024 tokens of context) stand in one list, and each of the 24 K cores takes an equal contiguous
part of it. So a user lies on 1-3 cores, only they get its query (unicast) and send a histogram, and no multicast is needed. User core u
sums and cuts for user u; one packet per user and chip for the histogram (504 buckets of 1/32, counts in 16 bits: 1 KB), one for the candidates
of the cut's bucket. Messages end with a word made of the item's number, so there are no counters to keep. More than 2304 batches on a chip (2.36M
tokens over all users): passes, in row order.

Floor per chip in us, 16 users of the same length (paper):

| Tokens per user | 4K | 32K | 128K |
|---|---|---|---|
| keys from DRAM (136 B per group, 512 GB/s) | 1.1 | 8.7 | 34.8 |
| scores: 16 half-tile products at HiFi4 (256 cycles) + relu, weights, buckets on the SFPU (~200 cycles) per batch; 3 / 22 / 86 batches on the fullest core | 1.0 | 7.4 | 29 |
| query to the cores 0.4, histograms to the user core and summed 0.5, exchange 1.8, sum and cut 0.5, cut to the cores 0.2, lists back 1.0 | 4.4 | 4.4 | 4.4 |
| = list of the certain groups (latents can be read from here on) | 5.5 | 13.1 | 39 |
| candidates: exchange 1.8, choice 0.8 | 2.6 | 2.6 | 2.6 |
| = final list | 8.1 | 15.7 | 42 |

Scores: the FPU waits for the unpacker most of the time (a key tile is used for 16 rows only: 16 cycles of products, about 47 of unpacking,
measured), so the FPU term of the floor above is too low by that factor. Relu, weights and buckets run on the SFPU after a batch's products.
Tried and dropped: running them between the products of the next batch, in the other half of DEST. Slower: scored after 71.8 instead of 62.5 us at
128K tokens, 18.3 instead of 16.0 at 32K.

Counting (v_b.hpp): data movement B counts every score. For a user with more than 5 batches on the core, scores from a rising threshold on (170 of
the core's scores from there on; a chip's share of the best 511 is about 128) are noted in the RISC's own memory with their bucket. If the first cut
is the last one, as it nearly always is, the list comes straight from the notes: the bucket says what is certain, and only scores in the cut's
bucket are looked up. For more rounds and among equal scores the notes become entries (score, group) in L1 first. If the cut lies below the
threshold or the notes did not fit, all scores are read again.
Stack: histogram and notes are 3.8 KB of B's 8 KB of local memory and leave 1.1 KB for the stack, of which item() and lists() need about 0.8 KB. An
overflow does not stop anything, it overwrites the last notes (seen on the boards as wrong groups; the host simulation cannot show it). So no
arrays on B's stack, and any other static data in its kernel comes off NPICK.
Not taken, open: counting and lists on both data-movement RISCs (even batches on B, odd ones on A; commit e4a7f346506). At 32K tokens the final list
comes after 39 instead of 45 us (both with the interleaved scorer), mostly because each RISC makes half of the lists; at 4K nothing changes, and
at 128K it takes 100 instead of 94 us, as A counts instead of asking for key pages. It would pay between those, for about 4 KB more code.

### Defect: a tag met by data (found 2026-12-26, in all builds with this selection up to 6ccbcdf5d03)
Messages end in a tag, `item << 6 | round or place`. On a user core the K cores' lists (SEL, 15 places of 3088 B) and their histograms (HIN, 24 of
1024 B) share the same memory: the histograms are summed before the lists come. The header of list r (r <= 6) lies in the histogram of the user's K core 3 (r + 1), and the
word that carries the list's tag is a pair of its counts, buckets 8 r + 7 (upper half) and 8 r + 6. The item number counts the sparse layers since the program's image was loaded, so item 1024 (step 86, layer
9) has the tags 0x10000, 0x10001, ...: "one score in the upper bucket, r in the lower". The user core then takes the histogram for the list:
- the counts before it are small: a few groups from anywhere instead of up to 511: wrong tokens;
- the first pair has a count in its upper half: 65,536 or more words are copied over the core's L1: the program stops.
Items 1024 k + s have the tags of counts (k, 64 s + r), so it is not only item 1024. It needs a user on at least four K cores: few rows, long ones. 16 rows of the same length never
have that, so none of the tests did. The other way round is possible too, a word of a list that equals a histogram's tag.

Seen: the soak of 11:34Z on 6ccbcdf5d03, 9 rows with wrong tokens (another 10 were the test's own, see below) and then a stop in step 86 after a load (L1 of all cores in
work/logs/soak1.triage.1.npz: one core at item 1024 with more than 142,000 words copied). tests/test_v_sel.py `miss`, `copy` and `list` choose rows for it on the host.
Every accuracy figure of this program past position 2048 from builds before the fix may contain a few wrongly chosen groups.

Fixed by: the list's tag has its top bit set, which a count (at most 96 x 64 on one core) never has; the histograms' tag words are cleared before
the query goes out. They cannot be chosen freely instead, a list's order value can be any number. Nothing late lands behind the clearing: all lists
of the row's item before have been waited for, each is one packet, its header last; and a histogram is made from the query. Rows below 2048 and rows not in use take no part.

**Second hole**: a K core without batches in an item did not wait for its compute threads, and the table's tag could be overwritten by the next item before a
thread saw it, which then waited for ever. Seen in a run that stood for another reason (1226_112107_g8). Number of segments, "last pass" and
item are one word now, and a thread that finds a later one knows that there was nothing for it. Test: `slow`, a compute thread that comes late to such an item.

Tags that are waited for, what else can lie there, and why the next one cannot come first:

| Word | Who waits | Other data there | The next writer |
|---|---|---|---|
| HIN, last word | user core | lists: any value, so cleared first | needs the query |
| SEL, header | user core | histogram counts: top bit | needs the query |
| SEGH + 8 | the K core's compute threads | none | does not wait: later numbers are accepted |
| SEGH + 12 | K core, B | none | waits for BUSY = 0, which B writes |
| Q, QTAG; V_IN | K core; user core | none | the next item's query needs this item's result |
| CUT; CMD | K core; user core's compute | none | needs the next histogram; its answer |
| HX, AX | user core | none | needs this core's packet of the same round, sent after the read |
| LDESC, LSLOT, LCAND; LIQ, LQV, LOC | lane | none | needs the other chips' packets, which need these |
| C_L1, C_L2, URDY, UBD, UCL | user core's other threads | none | needs the thread's own work |
| UIP, UQST, UCH | user core | none | needs this chip's part of the same item |
| S_KWIN, KQ | window K core | none | needs the item's output |
| KIN (a new token's key) | K cores 16-23 | none | **by time only**: the same core's turn comes at the earliest 4 sparse layers later (layers 33, 37, 41 and then 1, 5, 9 of the next step): 10 layers, about 5 ms at 0.5 ms each, against 10-20 us of work |

KIN is checked in builds with wait limits: a key that was replaced while it was in use is noted like a wait that gave up.

On the boards with the fixes: test_v_sel `miss`, `copy`, `slow` pass (they stop without), a soak of 76,339 steps without a wrong token (9ce1b20a885, 12:35Z), and two long
rows alone on the chips, `test_step16 few` (1226_120919): long32k behind 32768 KL 0.0183, top-1 95.56, as beside 15 others, and 384 of 384 steps bit for bit equal with the image
loaded at another step. `list` passed on the old kernels too, so the direction "a word of a list taken for a histogram's tag" is by reading only.
A row that reads a block nobody wrote gives infinities, and they stay in its window ring and in what it writes: a test that jumps to a position
must write everything first (1226_115157 failed for that reason, not because of the program).

### How full can each list get, with and without equal scores (by reading, 2026-12-26 23:05Z; kernels of d5da20123ad)
The cut: rounds of histograms narrow the bucket that holds the 511th best score until at most CAP = 128 scores lie in it. If it is one single score and still more than 128 have it, the rounds go on over
the groups' numbers (first 4096 numbers a bucket, then 16, so at most 16 candidates). A group's number is its place in the context, not in the pool, so a block that stands in the page table 255 times has 255
different ones. What lies above the cut is at most 511 over all chips, because it is taken from the summed histogram.

| Buffer | Filled per | Room | Fullest case | Bound by |
|---|---|---|---|---|
| LO, a K core's list for a user | core and user, one after the other | 511 certain + 128 candidates + header | all 511 on one core | the cut; assert in v_map.h |
| LOK, its candidates | core | 128 | all candidates on one core | the cut: a bucket is final with at most 128 |
| SEL, places for lists on the user core | user, 15 places | 511 + 128 + header each | one user on 24 K cores | cores beyond 15 get their cut when a place is free |
| LST, the user's list on a chip | chip | 512 | all 511 on one chip and the own group | the cut; assert |
| AX, candidates of a chip; v[] | chip; user | 128; 128 | all on one chip | the cut; both loops also stop at 128 |
| HIN, histograms | user | 24 of 1 KB | one user on 24 cores | number of cores; assert |
| counts of 16 bits | bucket | 65,535 | every score of 1M tokens in one bucket: 96 cores x 680 = 65,280 | from 16,384 groups a chip on a core's counts are cut at 680 (more than 511 is all that is asked) |
| pick, notes in local memory | core, its users one after the other | 640 + 64 | many equal scores: all of them are above the threshold | checked before every batch: thrown away if fewer than 64 places are left, then all scores are read again |
| SHORT, notes as entries | core | 640 + 3 x 16 | 640 notes, 16 users | the notes |
| NTMP | batch | 64 | a whole batch from the cut on | a batch has 64 groups |
| SCORES, SEG, PT | core and pass | 96 batches; 16 users; 3 KB | 2304 batches on a chip in a pass; 16 users with unaligned table parts: 2784 B | passes |

So no list grows with the number of equal scores, per core or per chip. Equal scores do take paths that ordinary text does not: rounds over group numbers, notes thrown away, all scores read again. The item test
`test_v_sel ties` (40 different keys) compares every list with the exact choice. (Corrected 2026-12-27: it said here that this had last run before these paths were rewritten. It had passed behind the rewrite too, 1226_053834 and 1226_060153, but before the tag fix ae79d5b618d.)
On today's kernels (4482a1fa669) it passes at 32K and 256K: 1227_123927 and 1227_123930, all 24 users' lists exact, rc 0. But in both no core threw its notes away and none read all scores again: 40 keys are too many for that. The second way (cut below the threshold)
was taken 22 times by `clump` in 1226_060153, before the tag fix. The first (more equal scores on a core than places for notes) by no logged run. For it there is now `same` (2 different keys), and `same` and `clump` fail if no core took their way (2f9fec55276).
**Both pass at 32K on today's kernels** (d88e55b497a, 1227_144809 and 1227_144811, rc 0): `same`, no notes in 24 of 32 (user, core) pairs; `clump`, cut below the threshold in 22 of 32; all lists exact. The price of `same`: final list after 215 us in place of 75 with 40 keys, a text with 2 different keys only.
A first run of `same` (1227_141611) broke off by a wrong name in the test before its verdict.
The whole program: `test_step16 ties` (169e49bc445), rows whose context is 15 blocks 170 or 273 times beside ordinary rows: 511 groups and the own one in every list of all 12 sparse layers, counted by the user
cores (HY41_COUNT=1; without it all 32 binaries of the 16-user program are byte for byte those of d5da20123ad), and the ordinary rows' logits bit for bit as without them. **PASS** on the default weights (gptq2) and 4482a1fa669, log 1227_123933_step16: 12,288 of 12,288 lists in each of the runs hold 511 groups and the own one; of the four long rows' 3,072 lists 3,002 are cut among more equal scores
than are kept, of the one long row's 768 all; up to 512 groups on one chip; ordinary rows beside four long ones 768 of 768 and beside one 960 of 960 rows of logits bit for bit as without; the long row alone and with three others 64 of 64.

Seen on the way, speed only: the claims by which the two RISCs of a user core share the reading of the latents carry 27 bits of the item's number and stop matching at item 2^21, 174,763 steps after a load of the image
(about an hour of 16 users without a prefill in between). From there on each of them reads every part; the result stays the same. Not measured, not changed.

Do companions matter? No. A user's list has the order of its batches wherever the split between K cores falls, and the cuts come from summed histograms. In the
soak's log 91 of 91 comparisons between different sets of rows are equal, for slots past 2048 restarted with their own state and without item 1024 k in between.
Restarting a slot needs its state: the keys of an unfinished group of 4 tokens lie once per slot, layer and chip and are overwritten 4 groups later. The
server restarts only at multiples of 256 and from snapshots.

Measured (commit 45bf14fdbc9), slowest of 16 users of about the same length, us from the start of the item (list of the certain groups / final
list): 4K 15.6 / 17.5, 32K 41.9 / 44.5, 128K 83.6 / 86.5, 256K in two passes 163.8 / 168.0. Many equal scores at 32K 70.9 / 73.4, scores outside
the histogram at 4K 43.1 / 44.6.

New tokens' keys (v_kb.hpp, v_kc.hpp): K core 16 + layer % 8 of the owner chip of a user's group norms the token's key, writes it to the slot's
list, and with a group's last token pools the four and writes the pooled key into the index page, after the selection of the same layer.

## Accuracy at 131,072 with 16 users (2026-12-27)
`tests/test_long16.py` on the first eval round's build (d5da20123ad, log 1227_000603_long16, rc 0, 355 s). own_131k: prompt of 130,431 tokens read by prefill in calls
of 2048 as served, then the 640 tokens the model wrote, forced. 16 users: this text in rows 2 and 11 (slots 13 and 3, a prompt read each, row 11 five steps later) beside
14 other texts at 0 to 36,000 tokens. Limits set before the run: KL mean 0.020, top-1 95.0. The +- are 95 % over blocks of 64 positions.

| | KL mean | median | p95 | largest | top-1 |
|---|---|---|---|---|---|
| 16 users, row 2 | 0.01335 +-0.00224 | 0.00217 | 0.05618 | 0.3205 | 95.00 +-1.50 (608 of 640) |
| one user | 0.01354 +-0.00220 | 0.00267 | 0.05705 | 0.3788 | 95.00 +-1.00 (608 of 640) |
| 16 users - one user, in pairs | -0.00019 +-0.00034 | | | | 0.00 +-0.79 (5 against 5 tokens) |

- Row 11 has row 2's logits bit for bit in 640 of 640 rows; no wait gave up; logits are finite in all 645 steps.
- KL holds with room. Top-1 passes exactly at its limit: one token fewer would have failed, and the interval reaches to 93.5. On 513 positions of the same text the
  one-user test failed by one token (REPORT.md). So "top-1 is at least 95 at 131,072" is not shown beyond this text; that 16 users are not measurably worse than one is.
- The 32 misses: in 28 the device takes the reference's second choice; the reference's gap between its first two is 0.18 nats in the median and above 0.5 in 4. KL per
  128 positions 0.0125, 0.0115, 0.0181, 0.0134, 0.0113: no growth along the 640. 5 % of the positions carry 38 % of the sum.
- The reference's control runs cover its first 2,048 positions; the 640 scored here have no second fp32 run.

### The same with the fitted experts (default since 4faf297e457)
Build 9c9cdc187cb, HY41_EXPERTS=gptq2, log 1227_052439_long16, rc 0, 375 s; the same positions and limits. The pairs are against the run above, so they contain the experts' new
constants too.

| | KL mean | median | p95 | largest | top-1 | in pairs with the plain weights |
|---|---|---|---|---|---|---|
| 16 users, row 2 | 0.00836 +-0.00160 | 0.00165 | 0.03737 | 0.1078 | 96.25 +-0.82 (616 of 640) | KL -0.00500 (-0.00588 to -0.00411), top-1 +1.25 (-0.38 to +2.88) |
| one user | 0.00850 +-0.00170 | 0.00168 | 0.03956 | 0.1049 | 96.09 +-1.46 (615 of 640) | KL -0.00504 (-0.00604 to -0.00404), top-1 +1.09 (-0.62 to +2.80) |

16 users - one user in pairs: KL -0.00014 +-0.00037, top-1 +0.16 +-0.96. Row 11 equals row 2 in 640 of 640 rows, no wait gave up. The gain in KL is shown; the one in top-1 is not, on this text alone.

The one-user check that had failed by one position with the plain weights (`tests/test_long.py controls own_131k`: behind 130,304 tokens, 513 positions, 534f6f4ea2d, 487 right, 488 needed), once more with the build's
default, HY41_EXPERTS not set (4faf297e457, 1227_053840_long, rc 0): **passes**, KL 0.00923 +-0.00186, top-1 96.88 +-0.82 (497 of 513). In pairs with the failed run, which had older kernels too: KL -0.00362 +-0.00148,
top-1 +1.95 +-1.61. The positions are mostly those of the table, so this is not a second text. The failed result stays as it is; states and scores: work/long (plain), work/long_gptq2.

## Checks of the soak build with the fitted experts (9c9cdc187cb, 2026-12-27 06:05-06:12Z)
- `copies` (1227_051432_step16, 600 steps, 15 rows): 3,135 of 3,135 rows of logits bit for bit equal in other rows and slots; no wait gave up; the unused row has no token; one-user and
  16-user programs give the same next token after changes of bucket.
- `speed`: ms per step in the table of settings above. Distinct experts of that step 161.2 / 134.5 / 132.3 / 131.3 a layer against 161.7 / 134.6 / 133.1 / 132.3 before. At
  equal numbers of experts (0.080 ms each) the difference to 25b8830d868 is -0.04 / -0.08 / 0.00 / -0.15 ms, one run each: the build is not slower, and no gain was expected. Running free: 23.13 / 21.71 / 22.58 / 32.47 ms.
