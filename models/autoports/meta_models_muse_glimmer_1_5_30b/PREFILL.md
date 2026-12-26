# Prefill

Status: all 52 layers run from token ids with KV in DRAM, buckets of 128, 256 and 512 tokens. Not done: LM head on the
device (the final norm and head below ran on the host in fp32), traces, speed work, prompts above 32768 tokens. Numbers
are marked measured or computed.

## Full model (measured, `tests/test_prefill_model.py`, commit 0ae70cef2ca)

Seconds are host wall time of the warmed-up program without trace, 1 user, no LM head, 512-token chunks (128 for the
first line).

| tokens | measured | floor (computed) | ratio |
|---|---|---|---|
| 128 | 0.037-0.038 | 0.0132 | 2.8 |
| 4096 | 0.764 | 0.175 | 4.4 |
| 8192 | 1.56 | | |
| 16384 | 3.20 | | |
| 32768 | 6.76 | 1.49 | 4.5 |

Accuracy against the fp32 reference, bfp8 weights and KV. "CPU control" is the fp32 reference with nothing changed but
bfp8 matmul weights and bfp8 KV, on the same text.

| text | positions scored | | KL mean | KL p95 | KL max | top-1 | last hidden rel. error |
|---|---|---|---|---|---|---|---|
| short (256 tokens) | 256 | device (commit c8d0fb80495) | 4.6e-4 | 2.2e-3 | 1.2e-2 | 0.996 | 2.6e-2 |
| long (3008 tokens) | last 512 | device | 0.183 | 1.02 | 6.8 | 0.895 | 0.178 |
| long (3008 tokens) | last 512 | CPU control | 0.158 | 0.78 | 5.3 | 0.918 | 0.160 |

The long text amplifies small errors at a few tokens (1432, 1510, 1799, 2389: from layer 14-20 on), on the device and in
the control alike. Every layer checked alone from the reference's input (0-3, 7-27, 51) is within 4.2e-3 to 6.9e-3 with
no outlier token (worst 1.8e-2). One text, so the gap between device and control is not attributed. The LM head was fp32
in both.

Checks: buckets R = 1, 2, 4 give the same bits (final x, KV of layers 0, 3, 51), so chunking and resuming change nothing;
two rows of different length and start in one call equal the same rows alone (R = 2 and 4); 300 repeated chunks per
bucket: no hang, no differing bit.

## Hang on multicasts (fixed)

The first version hung with full chunks (R = 4 within 6 chunks, once R = 2): multicast writes never acknowledged on NoC1.
Cause: several unlinked multicasts in flight from one sender (64 KB = 4 packets, then the second rectangle, then the
flags); cq_dispatch.cpp has a barrier against the same path-reservation hang. Fix: data and flag as one linked chain per
rectangle, a write barrier before each chain (activations, norms, KV broadcaster). Letting only one core of a team send
at a time did not cure it alone; it is still in. R = 4 went from 135 to 93 ms per chunk. Unexplained: in the first of the
three hangs the triage tool also reported 14 differing bytes in one core's kernel text; not seen in the other two.

## Floors (computed, `tt/prefill_floor.py`)

Per chip, 52 layers, bfp8 weights, HiFi2 (32 cycles per tile matmul), 110 cores at 1.35 GHz, 510 GB/s (measured rate),
weights read once per 512-token chunk (128-token chunk for the first line). ms.

| tokens | FPU weights matmuls | FPU attention | weight reads | KV reads | floor = max(FPU, DRAM) |
|---|---|---|---|---|---|
| 128 | 5.3 | 0.0 | 13.2 | 0.0 | 13.2 |
| 4096 | 170.6 | 4.8 | 105.6 | 0.3 | 175.4 |
| 32768 | 1365.2 | 128.4 | 844.7 | 9.8 | 1493.6 |
| 131072 | 5460.7 | 1644.9 | 3378.8 | 126.7 | 7105.6 |
| 1048576 | 43685.4 | 97389.2 | 27030.3 | 7528.1 | 141074.6 |

LoFi halves the FPU columns and HiFi4 doubles them. The exp of the attention weights (8 tiles per query row and KV tile
row) is not in the table. The program has 104 matmul cores, so its own FPU bound is 110/104 = 1.06x the floor.

## Design

One program per chip loops over all layers for a chunk of 128 R tokens (R tile rows per core; buckets R = 1, 2, 4).

- 104 matmul cores = 4 teams x 26 weight streams. A stream's tiles are read from DRAM once, by the first core of a chain
  of four (one core per team), and forwarded core to core. Same DRAM tensors as decode, no second copy.
- A team holds R tile rows; core s holds 8 of the 208 residual columns (fp32). Each matmul is a SUMMA: the owner of a
  K block multicasts it to its team, every core multiplies it with its own weight columns.
- Norms: per-core sums of squares, reduced and multicast within the team.
- Attention: core s < 24 has head s / 3 and the KV blocks with logical position % 3 == s % 3. All KV, the chunk's own
  included, is written to DRAM first and comes back through one broadcaster core, so a resumed prefill runs the same
  arithmetic as a full one.
- All-reduce over the ring: bf16 reduce-scatter + all-gather through 4 fabric cores (2 links x 2 directions).
- Remaining cores: 4 fabric, 1 KV broadcaster, 1 unused.

| stage (per layer) | cores | tile matmuls per tile row | bytes from DRAM (bfp8) |
|---|---|---|---|
| q, k, v, gate columns | 96 | 14976 | 16.3 MB |
| attention | 96 (+ 1 broadcaster) | 64 per visible KV tile row | 34816 B per KV block |
| o_proj | 104 | 6656 | 7.2 MB |
| gate + up | 104 | 64896 | 70.6 MB |
| down | 104 | 32448 | 35.3 MB |
| 2 all-reduces | 4 fabric cores | - | - |

## Ethernet link (measured, `tests/test_prefill_link.py`)

GB/s per direction and link, one worker core per direction.

| packet | write only | write + atomic, flush=0 | write + atomic, flush=1 |
|---|---|---|---|
| 8 KB | 21.5-22.7 | 22.4 | 14.7 |
| 4 KB | ~18 | 15.5 | 9.1 |

One worker driving both directions gets ~18 GB/s each. Multicasting whole partials costs 3 units of traffic per link
against 1.75 for reduce-scatter + all-gather, hence the choice above.

## Accuracy of one layer (measured, `tests/test_prefill_layer.py`)

bfp8 weights and KV, HiFi2 matmuls, fp32 residual, bf16 activations, input = the reference's layer input. The four chips
return identical bits. "Update" is output minus input. K and V are read back from DRAM, worst of chips 0 and 2.

| layer | tokens | R | output rel. error | gain - 1 | update rel. error | K | V |
|---|---|---|---|---|---|---|---|
| 0 (sliding) | 256 | 2 | 5.6e-3 | -6e-4 | 5.4e-3 | 1.0e-2 | 9.9e-3 |
| 1 (sliding) | 256 | 2 | 5.7e-3 | -7e-4 | 8.1e-3 | 8.2e-3 | 1.1e-2 |
| 3 (global) | 256 | 2 | 4.9e-3 | -6e-4 | 8.4e-3 | 8.4e-3 | 1.1e-2 |
| 7 (global) | 256 | 2 | 4.4e-3 | -4e-4 | 6.6e-3 | 9.9e-3 | 1.2e-2 |
| 27 (global) | 256 | 2 | 5.7e-3 | +2e-4 | 1.5e-2 | 1.2e-2 | 1.1e-2 |
| 51 (global) | 256 | 2 | 6.0e-3 | +5e-4 | 1.2e-2 | 1.1e-2 | 1.6e-2 |
| 0 (sliding) | 3008 in 6 chunks | 4 | 5.3e-3 | -7e-4 | 5.7e-3 | 9.7e-3 | 9.7e-3 |
| 3 (global) | 3008 in 6 chunks | 4 | 4.6e-3 | -4e-4 | 8.6e-3 | 8.9e-3 | 1.2e-2 |

Not separated yet: how much of this comes from bfp8 weights and how much from HiFi2 and bf16.

## Stage times, before the multicast fix (measured, layer 0, median over the cores, us)

R = 4: last chunk of 3008 tokens. R = 1: second chunk of 256 tokens. FPU = the stage's tile matmuls per core x 32 cycles.

| stage | R = 4 | FPU, R = 4 | R = 1 | FPU, R = 1 |
|---|---|---|---|---|
| pre-attention norm | 16 | - | 8 | - |
| q, k, v, gate columns | 457 | 59 | 109 | 15 |
| scatter to the attention cores | 14 | - | 4 | - |
| attention, KV write and read | 157 | | 114 | |
| o_proj | 128 | 24 | 44 | 6 |
| all-reduce | 116 | - | 72 | - |
| post + pre norm | 45 | - | 11 | - |
| gate | 491 | 118 | 162 | 30 |
| up | 472 | 118 | 221 | 30 |
| down | 451 | 118 | 187 | 30 |
| all-reduce | 215 | - | 73 | - |
| post norm + output write | 57 | - | 14 | - |
| layer | about 2620 | | about 1019 | |

## Serving interface (measured, `tests/test_prefill_serve.py`, commit 46f6126acc7, multicast version)

`Prefill.warmup(trace)`, `submit(rows, last_row)`. Traced and untraced runs give the same bits, chunks of 128 and 512
tokens too, and two rows in one call equal each row alone. Logits of decode's head-only program on the hidden row:

| prompt | KL against the reference | top-1 |
|---|---|---|
| short, 100 tokens | 4.5e-4 | right |
| short, 256 tokens | 6.4e-5 | right |
| long, 2777 tokens | 6.3e-5 | right |
| long, 3008 tokens | 8.6e-4 | right |

Wall time from tokens to the hidden row on the device, traced, no head: 128 tokens 35.3 ms, 256: 48.5, 512: 88.5,
4096: 746, 32768: 6563. K of layer 0 at positions 1048064 to 1048575: rel. error 9.7e-3 (logits near 1M not checked).
The rope table for 1M positions takes 268 MB of DRAM per chip.

## Stage times after the multicast fix (measured, layer 0, last chunk of the long text, median over the cores, us)

| stage | R = 4 | FPU | R = 2 | FPU |
|---|---|---|---|---|
| pre-attention norm | 16 | - | 11 | - |
| q, k, v, gate columns | 207 | 59 | 124 | 30 |
| scatter | 39 | - | 6 | - |
| attention, KV write and read | 142 | | 91 | |
| o_proj | 73 | 24 | 48 | 12 |
| all-reduce | 174 | - | 78 | - |
| post + pre norm | 44 | - | 16 | - |
| gate | 244 | 118 | 163 | 59 |
| up | 280 | 118 | 160 | 59 |
| down | 250 | 118 | 163 | 59 |
| all-reduce | 239 | - | 73 | - |
| post norm + output write | 64 | - | 26 | - |

## Attempts

| what | expected | measured |
|---|---|---|
| compute kernel at O2 instead of O3 | fits the 69 KB kernel-config ring (O3: 80 KB program) | fits; speed at O3 unknown |
| linked multicasts behind a barrier | no hang | no hang; R = 4: 135 -> 93 ms, R = 2: 79 -> 51, R = 1: 56 -> 37 per chunk |
| ring of unicasts instead of multicasts, gate and up in one pass, two half-chunks in flight (R = 2 x 2) | 512 tokens: about 770 us per layer | layer 0: 1184 us per 512 tokens (from about 1780 at R = 4), same accuracy |
| two ring blocks per DEST section (fewer fp32 packs) | down from 133 to about 90 us | 121-128 us: the pack is not the limit |
| exp of the attention on the pack thread, 21-bit exp | attention from 57 to about 35 us | 46-49 us |
| 10-instruction exp (quadratic, 2.1e-3 rms after bf16) | less | 42-43 us, output error unchanged (5.27e-3) |
| bound: no products, no weights | - | q, k, v, gate columns still 80 us: the ring's hops are the limit. Eight flows (two hops of each team) shared one NoC row |
| bound: no products | - | the feed-forward half still 294 us: the weight stream runs at about 360 GB/s there, not 510 |
