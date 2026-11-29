# MoE head vs roofline: issue list

Updated: 2026-11-28. Mesh: 4x4 [RING, RING] carve (`xy4-sp1`), Blackhole Galaxy, traced. Op: `moe_head` (router +
shared expert + latent).

Code state:
- Merged: #67433 (planner), #67454 (head kernels), #67445 (K3 carve cases).
- Open: #67650 (branch `pjosipovic/moe-head-port-polls`): K3 carve sends the router logits ahead of the x gather
  (issue 5) + the port sender polls once a packet group (issue 4): vs today's main K3 5k 862 -> 744 us (-14%), 10k
  1790 -> 1511 (-16%). Accuracy + determinism pass (18).
- Local experiments: branch `pjosipovic/moe-head-roofline-wip` (do-not-merge WIP commit, `LOCAL` lines); see `RESUME.md`.

## Where we are

Roofline = speed of light (SOL) from Marko's MoE Block Timeline artifact
(https://claude.ai/artifact/SUd8Qc9yLurYyH2Dji2v1W), defaults: 512 GB/s DRAM, 2 links x 25 GB/s a direction, 120 cores
at 1.35 GHz, router HiFi3, shared expert / latent HiFi2.

| Case | Chunks | main (2026-11-27) | With #67650 | SOL | x SOL now | SOL bound |
|---|---|---|---|---|---|---|
| GLM-5.3 2.5k | 1 | 192 us | 192 us | 124 us | 1.55 | fabric (TP ring) |
| GLM-5.3 5k | 2 | 347 us | 347 us | 248 us | 1.40 | fabric |
| GLM-5.3 10k | 2 blocks x 2 | 700 us | 700 us | 496 us | 1.41 | fabric |
| Kimi-K3.1 2.5k | 1 | 397 us | 395 us | 197 us | 2.01 | fabric ~ math |
| Kimi-K3 5k packed | 2 | 862 us | 744 us | 394 us | 1.89 | fabric ~ math |
| Kimi-K3 10k packed | 2 blocks x 2 | 1790 us | 1511 us | 788 us | 1.92 | fabric ~ math |

(main = today's main with #67454, local; main's BLOCK_US K3 rows, 1070 / 2168 us, predate #67454.)

K3 5k now, one core (us from head start, local profile with #67650):

| Phase | Time |
|---|---|
| Router logits matmul (before gate / up) | 2 -> 85 |
| Gate / up chunk 0 | 85 -> ~300 (on the slowest cores) |
| Down + reduce-scatter chunk 0 | -> ~390 |
| Gate / up chunk 1 | ~393 -> 606 (213 us) |
| Down passes chunk 1 | 607 -> 694 (16 passes) |
| Last finishes (reduce-scatter arrival waits) | 695 -> 724 |

## The K3 head is a latency chain, not a resource bottleneck (2026-11-28)

Probes on K3 5k (fast harness, below), each one resource removed (results wrong, timing only), moe_head us:

| Probe | Effect |
|---|---|
| Port polls once a packet group (the fix in #67650) | -34 (block test) |
| No x gather payload (only the arrival counts) | -15 |
| No gate / up matmul | -41 |
| HiFi2 -> LoFi | 0 |
| Fabric payload 7232 -> 12352 / 14400 B (fewer, bigger x packets) | 0 |
| 2 x slots a family (`xin` 4 steps) | -12 |
| Readiness acked a round ahead (x multicast) | 0 |
| Half-size x multicasts | -10 |
| No down matmul | -5 |
| No W DRAM reads | -36 |
| One-tile W column multicasts | -29 |
| All of the above at once ("skeleton") | -155 (753 -> 598) |

The skeleton (no math, no W bytes, no x payload) still takes 598 us:

| Skeleton phase | Time | Paced by |
|---|---|---|
| Router logits stage | 2 -> 85 | W_r^T loads (`SE-RTRLD` 28 + 26 us), x relay |
| Gate / up chunk 0 | 85 -> 207 | x row-multicast rounds: 128 a chunk (4 passes x 32 steps), ~1 us fixed each |
| Down + reduce-scatter chunk 0 | 200 -> 322 | reduce-scatter hand-offs (`SE-HAND` 107 us); gate / up 1 waits for them |
| Gate / up chunk 1 | 322 -> 459 | x rounds |
| Down + reduce-scatter chunk 1 | 460 -> 566, end ~595 | hand-offs, tail |

So the structure (router stage, x round cadence, chunk 0's reduce-scatter between the gate / ups) is ~80% of K3's head.

## Matmuls vs SOL (2026-11-29, b06u08, `moe_head_scratch/sol.py`, one profiled run a case)

SOL is Marko's model: 120 cores × 4096 FLOP a cycle at LoFi × 1.35 GHz, HiFi2 2 passes, HiFi3 3. The x all-gather
(AG) SOL is 1.5 shards a direction over 2 × 25 GB/s. Gate/up includes K3's latent down, which our gate/up passes run.
The column "Rate" is busy cycles a 32x32x32 tile multiply (HiFi2 peak is 32). Waits are medians over the slowest
chip's 110 matmul cores. K3 10k caught only 3 of its 4 chunks (profile buffer), so its SOL is scaled to 3/4.

| Case | Gate/up span | Math SOL | x AG SOL | × binding SOL | Rate | x wait | W wait | Down span | Down SOL | Down rate |
|---|---|---|---|---|---|---|---|---|---|---|
| K3 2.5k | 214 | 110 | 69 | 1.95 | 39.7 | 46 | 26 | 76 | 42 | 31.5 |
| K3 5k | 444 | 219 | 138 | 2.02 | 35.9 | 160 | 23 | 158 | 85 | 32.6 |
| K3 10k (3 chunks) | 690 | 329 | 206 | 2.10 | 35.9 | 258 | 38 | 229 | 128 | 31.7 |
| GLM 2.5k | 81 | 24 | 59 | 1.37 (AG) | 38.2 | 42 | 15 | 25 | 12 | 32.6 |
| GLM 5k | 176 | 49 | 118 | 1.49 (AG) | 38.0 | 62 | 18 | 60 | 24 | 31.5 |
| GLM 10k | 342 | 97 | 236 | 1.45 (AG) | 38.0 | 118 | 37 | 117 | 49 | 31.2 |

- The matmul runs near peak whenever it runs: 36-40 cycles a tile on gate/up and 31-33 on down, against 32.
- K3's gate/up is math-bound in SOL terms, and at 5k it is 2.0x of that SOL. The multiplier stacks up as:
  - 110 matmul cores instead of 120: ×1.09.
  - Column imbalance, 13 vs a mean of 11.3 tiles a column (pairs 5/4, latent 3/2): ×1.15.
  - Per-tile rate, 36 vs 32 cycles: ×1.12. Together these give busy max 324 us.
  - The remaining ~120 us is waits on the heaviest columns: the lockstep x row rounds, 128 a chunk.
- GLM's gate/up is x all-gather bound: the AG SOL is 2.4x the math SOL. The cores are busy only 44 of 176 us at 5k.
  The gap to SOL is fabric delivery (ports, issue 4), not the matmul.
- Down runs at peak rate. The span is W waits plus, on GLM, the reduce-scatter's link time.
- Router: 4.4x math SOL on K3 and about 9x on GLM, but doubling its math adds only +9 us (issue 2). It is bound by
  delivering x and W_r^T.

## Issues

### Matmul cycles a tile: the LLK (2026-11-29)

Marginal cost of a gate/up `matmul_block` call: each call issued twice (LOCAL bit 4194304), then (2x busy - 1x busy) /
tiles. This removes the waits, spills, pack and activation; it keeps the unpack, which re-runs for the duplicate call.

| Fidelity, MOP | Ideal | K3 5k | GLM 5k, 2-wide / 4-wide passes |
|---|---|---|---|
| LoFi, default | 16 | 15.5-17.0 | 16.1 / 17.9 |
| HiFi2, default (ours) | 32 | 35.7-37.6 | 34.6 / 35.5 |
| HiFi2, row MOP (bit 2048) | 32 | 34.9-36.5 | 34.0 / 34.2 |
| HiFi4, default | 64 | 66.8-67.2 | 66.4 / 67.9 |

- LoFi runs at peak. Every multi-phase fidelity costs about +3-4 cycles a tile, roughly constant rather than growing
  with the phase count. So the cost is in the LLK's HiFi path (`llk_math_matmul.h`), not in our kernel.
- In the default MOP each tile ends with a separate `SETRWC` that clears the source and resets the counters. The row
  MOP folds that into the last `MVMUL` and wins only about 1 cycle; about 2-3 cycles a tile remain in the
  fidelity-phase loop.
- The loop around the call (the 1x rate minus the marginal rate) adds about 0 on K3 and about 3.5 cycles on GLM's
  2-wide passes, which have fewer multiplies a call.
- Row MOP plus `matmul_block_k` (bits 3072): 1x rate K3 35.9 -> 34.2, GLM 2-wide 38.1 -> 36.8. Wall time changed by
  only -3.5 us earlier (issue 3), because the x waits hide the compute.
- Standalone (tt-llk `perf_math_matmul.py`, MATH_ISOLATE, rt 2, kt 4, HiFi2): default MOP 34.3-34.5, row MOP
  32.5-32.9 cycles a tile, the same for bf16 and bf8 inputs. The LLK's row MOP is already at peak, so no LLK change is
  needed. Our kernel runs about 1.5-3 cycles above standalone, from unpack and math sharing the pipeline: a 2-wide
  pass's unpack needs about 30 cycles a tile. The firmware throttle read in the public `matmul_block` costs nothing
  (calling the LLK directly, LOCAL bit 8388608, gives the same rates).
- Wall time, 3 rounds each, variants: base / row MOP (2048) / row MOP + `matmul_block_k` (3072):
  - K3 2.5k / 5k / 10k: -0.7 / -1.0 / +9.7 and -0.9 / -4.9 / -2.7 us.
  - GLM 2.5k / 5k / 10k: -0.3 / +0.5 / +1.9 and -2.3 / -1.0 / +0.9 us.
  All are within noise. The cores wait on x and W about 40% of the time, so a faster matmul doesn't reach wall time
  until the waits shrink. Not committed.
- (old) Next: confirm standalone with tt-llk `tests/python_tests/perf_math_matmul.py` (HiFi2, bf16 x bf8, rt 2 x ct 2/4,
  kt 7) and hand the case to the LLK owners.

### Gate/up pass count: mixed gate/up + latent passes (2026-11-29, b06u08) - FOUND

- Per-(shard, pass) waits (LOCAL `SE-SPW` / `SE-SPT` stamps, `moe_head_scratch/spw.py`): the x waits are spread evenly
  over every (shard, pass), at about 1.3-1.7 us a round. They are not at shard or pass boundaries.
- The lockstep explains it. A round lasts as long as the slowest column's math for that pass, or the round latency of
  about 1.4 us if that is longer. With widths [4, 4, 2, 3] a K step costs about 1.5 + 1.5 + 1.4 + 1.4 us. So the pass
  count sets the round count: 4 passes × 32 K steps = 128 rounds a chunk.
- Upper bound: drop the latent pass (`MOE_HEAD_DROP_LAT`): K3 2.5k -5, 5k -56, 10k -122 us.
- The design: a pass may mix gate/up pairs and latent tiles.
  - The latent is split so that no column exceeds 12 tiles (each latent tile goes to the column with the fewest).
  - Each column's pairs fill its passes first, then its latent tiles. This gives 3 passes: [4, 4, 4] or [4, 4, 3].
  - The kernels get each pass as `width | latent << 8`.
  - Compute: activation and h pack on the pairs only, then the latent tiles packed to `latent_cb`.
  - Weights: a pass's W block holds the pair columns, then the latent columns.
- Results, 2 processes × 2 rounds:
  - K3 5k: 752-764 -> 717-721 us (about -38, -5%).
  - K3 10k: 1490-1501 -> 1406-1414 us (about -85, -5.7%).
  - Accuracy: K3 2.5k, 5k packed and 10k packed, and K3.1 2.5k pass (10k packed PCC 0.9962). Determinism at 5k
    packed passes.
- One chunk (K3 2.5k, K 14): +17 us. The engines end about 14 us sooner, but the routing chain is the tail there.
  The logits' last arrival moved 159 -> 171 us (link contention), and the planner ended 390 -> 413 us. So mixing is
  enabled only with several row chunks. 2.5k and GLM are unchanged.

### GLM: link-bound x gather, then RS (2026-11-29, b06u08)

- GLM 2.5k timeline: router about 22 us, gate/up 22 -> 102 us (x all-gather bound, SOL 59), down + RS 102 -> 201 us
  (RS link SOL 59). Down math is about 12 us. At 5k the last chunk's RS is the tail (263 -> 346 us).
- RS port units (LOCAL `SE-RSU*` stamps in `reduce_scatter_send`, chip 15, 4 ports, payload 12352 B):
  - Start pieces (unit 0): about 84 -> 135 us, about 55 packets. Paced by gate/up ending (about 99 us), then the down
    passes (until 124 us), then the link.
  - Relay (unit 1): about 135 -> 186 us, about 84 packets (about 1 MB). It spends 21-27 us waiting for fabric
    slots, which works out to about 20 GB/s, about 85% of a link.
  - The last finish is at 198 us.
  - Per link direction: about 1.7 MB, which is 68 us at 25 GB/s, against about 87 us measured from the start of the
    down passes to the last send (about 78%).
- Conclusion: GLM's head is the router stage plus two link-bound phases back to back (the x gather, then the RS),
  each at about 70-85% link efficiency. Overlapping the RS with the next chunk's gather (5k) cannot help, since both
  need the same links. What's left is fabric efficiency, about 15-25 us a chunk at best (port / router work), not
  op structure.

### K3 with mixed passes: x slots, the LLK variants, the W stream (2026-11-29, b06u08)

- Gate/up at 5k: 407 us against 219 SOL (1.86x). The busiest core is busy 301 us (74%). The factors: cores x1.09,
  imbalance x1.06, matmul rate x1.14 (36.6 cycles a tile), plus about 105 us of waits. Down: 182 us against 85 SOL.
- x slots (`MOE_HEAD_XIN_SLOTS`), 2 processes x 2 rounds:
  - 5k: 2 -> 4 -> 6 slots: 716-719 -> 708-711 -> 705-707 us.
  - 10k: 1414-1417 -> 1397-1402 -> 1406 us.
  - Row MOP + `matmul_block_k` (bits 3072) on top: within noise, best 10k 1391-1394 us.
  - Early ack (bit 32) without extra slots: +92 / +188 us.
- With 6 x slots the steady-state gate/up cells are compute-bound: 11-12.6 us a (shard, pass), x wait about 0.1 us.
  The waits move to W: 36-47 us a chunk, mostly chunk 1's first pass (40.6 us with 22 us of W wait). The last
  shard's passes take 22-29 us (partial reload, activation, h pack).
- The W stream in the down phase (LOCAL `SE-WSEND` / `SE-WPUSH` / `SE-WCRED` up to chunk 1's first rounds, plus
  `SE-LP*` loop stamps; `moe_head_scratch/wbound.py`):
  - A round is sent about 1.1-1.5 us after its slot's last credit. The owner NCRISC spins about 10 of its 15 us
    between its own sends waiting for that credit (arrivals 3.5 us, finals 0.9, prep 0.5).
  - The down W rounds come about 1.6 us apart, against about 0.8 us of math a down K step. Down is latency-bound
    on the 3-slot loop: send, land (0.5-1.5 us), math (0.8 us a round), credit, send.
- W receive slots 3 -> 4 (`kWSlots`, a rebuild; 5 exceeds the 16 semaphores): 5k 710-714 vs 708-711 us (x slots 4),
  so no gain. With 6 x slots, 4 W slots do not fit in L1 at K 7 (the planner drops to K 4: about 800 us). Reverted.
- Open: what co-limits the down W loop at 4 slots (the credit -> send hop, or the slowest row's math).

### K3 down: W lockstep with the RS relay finishes (2026-11-29, b06u08)

- Down K step cap (LOCAL `MOE_HEAD_DOWN_K`, default 8), K3 5k:
  - 12: -5 us (x slots 2: 720 -> 714; x slots 4: 709 -> 705).
  - 16 / 24: L1 makes the planner drop to K 2 / 1 chunk: 722-979 us.
- Down breakdown (down K 12, x slots 4, per core, 2 chunks, medians): passes 164 us = math about 87 + W wait 57 +
  h wait 19.5. Finishes 12 (max 61).
- W probes on down's W wait:
  - 1-tile W multicasts (bit 512): 58 -> 64, so not multicast bandwidth.
  - No W DRAM reads (bit 256): -> 41.
  - Both (768): -> 44.
  - About 40 us is the stream's lockstep: a slot frees only once all 10 rows of the column have used it, and a row
    whose relay finish waits for an arrival (11-23 us, issue 1) stops crediting, which stalls the column's W.
- Relay finishes deferred past the next gate/up (`MOE_HEAD_DEFER_RELAYS`): still worse. 5k 705 -> 752 us, 10k
  1397 -> 1501 us. The relays are on the RS ring's hop chain.
- Next idea: a relay finish that is not ready yet (its arrival has not landed) lets the next down pass run first.
  That keeps the hop chain but stops a waiting row from stalling the column's W. The order of the hand-offs within
  each direction stays the same.

### Down follow-ups: lazy relay finishes, parallel h exchange, x slots + down K (2026-11-29, b06u08)

- (a) Lazy relay finishes (LOCAL `MOE_HEAD_LAZY_RELAY`):
  - A relay finish whose arrivals have not landed queues behind the following down passes. UNPACK decides and tells
    MATH / PACK through the mailbox. The host extends the relay's held-partial live range until the next op that is
    not a pass.
  - 5k: 702 -> 705 us. Down's W wait is unchanged (51 -> 52 us median); finish waits med 2 -> 6, max 59 -> 69.
  - Relay finishes are not what holds the column's W stream: the old 11-23 us stall predates the mixed passes.
    Negative.
- (b) The h exchange:
  - The rotating per-column h exchange takes 13-18 us a chunk (11 hand-offs at about 1.3 us).
  - Every core multicasting at once (LOCAL `MOE_HEAD_H_ALL`: ready / arrived counts in ewords 176 / 192) takes
    35-60 us a chunk: 5k +65, 10k +128 us. Eleven simultaneous 20 KB row multicasts serialize badly. Negative.
- (c) 4 x slots + down K 12, 3 rounds:
  - K3 5k 721 -> 709, 10k 1416 -> 1404, 2.5k unchanged.
  - GLM 5k / 10k: the L1 drops the planner's K step 12 -> 6, +3 / +7 us.
  - Only worth it as "use if it fits at the planned K step". Not done.

### Down W loop: root cause and fix - FOUND (2026-11-29, b06u08)

- Per-round chain (LOCAL stamps: owner `SE-WSC` condition / `SE-WSEND` sent, receivers `SE-WPUSH` / `SE-WCRED`,
  compute `SE-DK0` / `SE-DK1` per down K step; `moe_head_scratch/wchain.py`, K3 5k chunk 0, column x=1, medians):
  - Credit -> owner condition: 0.25 us.
  - Owner's send: 1.04 us.
  - Sent -> landed on the last row: 0.82-0.93 us (p90 1.6-2.3).
  - Landed -> math start: about 0.
  - Math: 1.06-1.15 us.
  - Math end -> credit: 0.5 us.
  - The round period is 1.74 us against 1.15 us of math, so the W loop's overhead is the limit.
- The owner's send flushed twice: after the 26 KB data multicast (before the valid word's multicast), then after the
  valid word.
- The fix (LOCAL `MOE_HEAD_W_FAST`, bits):
  - 1: the data multicast linked to the valid word's (no flush between).
  - 4: the final flush made lazy: done before the valid word is rewritten (4 rounds later) and before a DRAM read
    reuses the owner's ring slot.
  - (2: W push / credit serviced between the NCRISC loop's other jobs; 8: the send checked there too.)
- Chain with all four bits (15): send 1.04 -> 0.41 us, credit -> condition 0.14, round period 1.74 -> 1.32 us
  (math 1.17).
- Wall time, 2 processes x 2 rounds:
  - Bits 1 + 4 (5): K3 5k 720-725 -> 705-709 (about -16), 10k 1417-1424 -> 1393-1399 (about -23).
  - K3 2.5k and GLM 2.5k / 5k / 10k: within noise.
  - Bit 2 costs GLM about +12 us (the extra servicing slows the RS arrivals in the same loop), and 13 / 15 add
    nothing on K3.
- Accuracy + determinism with bits 1 + 4: 16 tests pass (K3 2.5k / 5k packed / 10k packed / 10k, K3.1 2.5k, GLM
  2.5k / 5k packed / 10k packed). PCCs are identical.

### 1. Chunk 0's down + reduce-scatter sits between the two gate / ups - the reduce-scatter's link bandwidth

- Re-profiled 2026-11-28 (K3 5k, today's code): the gap is chunk 0's 8 down passes, 320 -> 393 us (~9 us a pass);
  the relay finishes take < 1 us (no reduce-scatter arrival wait any more - the old description is stale).
- The down is neither compute nor W: skip the down matmul +1.6 us; no W DRAM reads and 1-tile W multicasts: still
  75 us (passes ~6 us, one 24 us stall); the BRISC sits in the reduce-scatter hand-off (`SE-HAND`) 60 us.
- CORRECTION (same day): the down passes pack into `hold` / `finb` (the whole chunk) and never wait on the ports -
  not link-bound. Inside a down pass (6 K steps): W wait ~2.5 us, h wait 0 (6.8 us on the first), the matmul ~6.5 us.
  The down is compute + W rounds in lockstep, like gate / up.
- Additive probes, K3 5k (757 us): no matmuls (16|128) -39; no W DRAM reads (256) -33; both -72; + 1-tile W
  multicasts (912) -119 -> 634 us; + no x payload (skeleton) ~598. Every chain alone is hidden by the others; the
  head is ~80% round hand-off latency (x rounds, W rounds) - the lever is fewer / cheaper rounds on all chains at once.
- W stall in the down (2026-11-29, `SE-WCRED` slot-credit stamps, K3 5k): W rounds 166 -> 167 (down pass 7 of 8)
  stall 9-19 us on chips 8-12 / 14 (the slowest set the op). Cause: after down pass 6 every core runs a relay
  finish whose arrival wait (`SE-FW`) blocks the compute 11-23 us; its W slot credit stops, the column's W rounds
  stop. Not schedule slack: finishes later is worse - all after the last pass (`MOE_HEAD_FINALS_LAST`) 5k +14,
  2.5k +11 us; two entries later (LOCAL `MOE_HEAD_FIN_LAG=2`) 5k +15, 2.5k +10 us. The relay finishes are on the
  reduce-scatter ring's hop chain (pass -> hand-off -> fabric -> next chip's finish), which is the critical path;
  a non-blocking finish would only move the wait, not shorten the chain.
- Upper bounds (2026-11-29, K3 5k ~755 us): no x payload -16; no W DRAM reads + 1-tile W multicasts -58; both -96;
  no gate / up matmul -47. Time split at 5k: router 74 (10%), gate / up 453 (60%), down 169 (23%), RS tail ~45.
- Tried earlier (2026-11-27): finishes after all down passes: no gain. Reduce-scatter ahead of the next gather
  (`LOCAL_RS_FIRST`): worse. Relay finishes deferred past the next gate / up: GLM -5, K3 +60 / +120 (issue 7).

### 2. Router logits stage before gate / up - cost confirmed

- K3: 83 us (2 iterations) before any gate / up math; GLM ~18-29 us. Bound by the NCRISC's W_r^T loads (`SE-RTRLD`)
  and the row x relay (`SE-RTRX`), not the matmul. Repeats per row block.
- Tried (2026-11-27): first gate / up W window prefetched under the router (`LOCAL_W_EARLY`): no gain.
- Next idea: overlap the router with gate / up on the own shard; faster W_r^T loads (more readers per column).
- Round hand-off (2026-11-28, K3 5k, `RX-*` / `XL-*` / `RW-*` stamps): 8 rounds (4 a router iteration), ~6-8 us
  each. A receiver acked round r (round r - 2 popped) only at round r's reserve, i.e. after round r - 1 landed, so
  the x / W leads never read round r + 1 under round r's multicast (why the W read-ahead probe, bit 65536, never
  fired). Early ack (LOCAL bit 131072: ack once the CBs show r - 1 popped, while waiting for r) + W read-ahead: the
  stage ends ~6 us sooner (last round lands 86.7 -> ~78-81 us); moe_head 5k -3 / +0.4, 2.5k +4 / +1: noise. Many
  cores still ack late - the router matmul pops round r - 1 about when round r lands (~3 us a round), so the stage
  is co-limited by the router compute; and it is not on the 5k critical path. Not committed.
- Sensitivity probes (2026-11-29, b06u08, K3 5k, 3 rounds, base 752-757 us, which matches b07u08):
  - Router math 2x, extra copy discarded (LOCAL bit 1048576): +9.4 us. The router matmul is mostly off the critical
    path, so folding it into the gate/up x-wait gaps buys at most about 10 us. Dropped.
  - W_r^T reads 2x, same data (LOCAL bit 2097152): +22 us, about 2.8 us a round. Faster reads don't pay, though:
    early ack plus read-ahead ended the stage about 6 us sooner, with `moe_head` unchanged. The stage is co-limited.
  - Skipping the router math (bit 524288) is not a valid probe. Garbage logits skew the routing picks: +127 us.
- Between iterations: `SE-RTROUT` ~6-8 us (the partial logits wait for the compute's last round + pack).
- K3 10k with the planner split (2026-11-28): 1502 us (1498-1506, 3 rounds) vs 1511 before - noise, as expected.

### 2b. K3 2.5k (one row chunk): the routing chain is the op's tail (2026-11-28)

- Timeline (K3 2.5k, 417 us untraced): router logits in at ~142 us -> scores pass 143-198 -> top-K 198-252 -> planner
  (`SE-RPLAN`) 243-401/413 = the op's end; the matmul cores end at 357. With no math / no W (912) the matmul cores end
  at 245 but the op only -10 us: the planner sets it. (At 5k the planner ends at 604, the engines at ~750: off the
  critical path.)
- Planner phases (5 instances, one a router core; ~510 entries an instance): steps 1-2 6 us; step 3 (sort into
  packets) 20; step 4 10; step 5 wait for the chips' packets 21; step 6 72 = headers 11 + count 16 (~41 cycles an
  entry) + prefix 8 + place 31 (~82 cycles an entry) + padding / writes 4.
- Scores pass (router compute, 28 expert tiles a core): sqrt-softplus ~1600 cycles a tile, bias + key ~700, per-tile
  inits / pack ~470 = 55 us.
- Levers, each ~10-20 us and only where the routing chain is the tail (one-chunk cases): the planner's count / place
  loops; more planner instances (the router core's NCRISC slot exists but is off - NoC 0 reads of fabric-written DRAM
  can be stale); the scores pass's per-tile inits. Approximate SFPU modes would touch the routing picks (not done).
- Step 6 is L1-load bound (2026-11-28): the BRISC's L1 loads do not overlap (~25-30 cycles each; a 4-wide unrolled
  load: no change). Count ~33 cycles an entry (1 L1 load), place ~82 (2). K3's counters (11 experts x 160 tokens =
  1760) overflow the 1024 local uint16s into L1; byte counts in local memory (a count <= num_chips): -5 us.
- FOUND (LOCAL bit 32768): split step 6 (count / prefix / place) by expert range with the router core's NCRISC (idle
  from ~273 us; L1 work only - the BRISC did every NoC read, so no stale-read hazard). Hand-off: a block in the
  staging area (free after step 5), its address through router done word 128; a writer without an instance posts 1.
  Spin loops must invalidate the L1 data cache (the planner runs with it on - the first try hung). K3 2.5k moe_head
  420.8 -> 395.3 us (-25.4, 3 rounds); accuracy + determinism pass (K3 2.5k / 5k packed / 10k packed, K3.1 2.5k).
  Committed e2ccfd44494 (host flag per router core, no sentinel; byte counts the default fallback): K3 2.5k 398 us,
  24 accuracy / determinism tests pass (K3, K3.1, GLM). After it (profile): the planner ends at max ~380 us, the
  slowest chip's engines at ~388 - the engines are the 2.5k tail again; further planner work buys little.
- Review fix-up a84895b6554 (staging reserve kStep6BlockBytes, fold-aware byte-count gate as a host named arg,
  template for routing_planner_none); pushed to #67650 with e2ccfd44494. Codex noted two pre-existing gaps for the
  fold > 1 test proxy only (packet / row sizing assumes one pick an expert a token; packed 16-bit expert totals) -
  production models use fold 1; not fixed.
- GLM 2.5k (profile): the planner ends with the engines (median 144.8 vs ~142 us) - co-limited, so the split shows
  no gain there.

### 3. K3 gate / up: x row-multicast round cadence - confirmed (2026-11-28)

- Gate / up is paced by the x row multicast: 128 rounds a chunk (4 passes x 32 K steps of 7 tiles x 2 row tiles,
  28 KB), each ~1-1.7 us, serial along the row (owners rotate; a round per family in flight). Not bytes (half-size
  multicasts -10 us), not the readiness handshake (acked ahead: 0), not the matmul (-41), not W (-36 / -29).
- The x waits the compute shows (~80-90 us a chunk) are this cadence, plus the gather for chunk 0's x.
- L1 (2026-11-28, `MOE_HEAD_L1_DUMP`): K 7 with a 5-slot W ring = 1274 of 1344 KB a core; K 14 needs 1673 KB at
  best (329 KB over: xown 224 -> 448 KB because only 2 + 2 of 11 columns own x steps at K 14; uneven ownership saves
  ~224 KB, still short). K 7 stays.
- A round's cost (2026-11-28, `SenderPipe::send` timed, K3 5k, ~1.3-1.5 us a send): readiness acks 0.50-0.65 us,
  multicast issue + signal 0.08 us, fence 0.70 us (the loopback write barrier: all 11 row cores ack the 28 KB).
- Two limits of the same size: the compute's ~1.7 us a step (LoFi changes nothing, so likely unpack-bound - to
  confirm) and the x round chain's ~1.3-1.5 us a round, 128 of each a chunk. Removing either exposes the other - why
  each probe alone gives 10-40 us. A gate / up win needs both cheaper.
- With no matmul, acks a round ahead cut a send 1.5 -> 1.1 us (acks 0.6 -> 0.3) but gate / up chunk 1 stays ~175 us:
  owners wait ~0 for the gather (0.2 us med), every core waits ~140-220 us a chunk in `receive()`. The pace follows
  the round count (128 a chunk, serial along the row), not a round's bytes, acks or math.
- Per-round timestamps (K3 5k chunk 1, rounds 32-63, one row): period ~1.4 us (0.95-2.5): the last core's data-in of
  round r-1 -> the last core reserved + acked round r ~0.3 us -> first data-in of r ~0.75 us (multicast + data-ready
  signal) -> skew to the last of 11 cores ~0.4-0.5 us. The next owner needs every core's ack, so a round waits for the
  previous round's slowest core: latency, not bandwidth.
- Tried (2026-11-28): 2 K steps a family's x round (`MOE_HEAD_X_GROUP=2`: owners rotate a pair at a time, `send2` =
  one ack wait / two data multicasts / one signal / one fence; receivers ack the pair's owner and wait once). Works
  (no hang), no gain - K3 5k moe_head, 1 vs 2 steps a round: x in 4 slots 740 vs 761 us, 5 slots 742 vs 749, 6 slots
  744 vs 746. Halving the x rounds alone does nothing.
- Conclusion: gate / up is co-limited by three chains in lockstep - the x row rounds, the W column rounds (also one a
  pass x K step, 128 a chunk, slot credits from all 10 rows) and the compute's per-step work. Each probe removing one
  gives 0-40 us. The lever that cuts all three is a larger K step (K 14: half the x rounds, half the W rounds, half
  the matmul calls) - L1-blocked on K3 (+329 KB a core, above). The planner's 'unlimited L1' K 14 estimate (-50 us)
  does not model the round latencies; the real gain is likely larger. Parked.
- K 14 measured (2026-11-28): K3 2.5k runs K 14 with the same 640-row chunk as a K3 5k chunk - gate / up 213 us, the
  same as K 7's 213 us. The x rounds halve (64, 2.2 us a send) but the compute then paces it (the row dataflow waits
  65 us for x slots). No L1 work for K 14: it buys nothing.
- The compute rate (corrected 2026-11-28): the earlier ~57 cycles a tile multiply was wall time / multiplies. Profiled
  K3 5k (K 7): the unpack thread's gate / up span 234 / 217 us a chunk, of it waiting for x 90 / 79 us and for W
  15 / 9 us (medians) - busy ~130 us a chunk = ~35 cycles a 32x32x32 tile multiply, near HiFi2's 32 (16 a fidelity
  phase). The matmul is not slow; at K 7 it waits on x ~40% of the time. The FW matmul throttle word reads 0 (no
  throttle). LoFi = 0 because x paces; bf4 W -7% is the W chain.
- Matmul LLK variants (Marko's #67451: `matmul_block_k`, compile-time dims; BH `row_mop`), harness K3 5k: block_k
  +0.4, row_mop -7.1, both -3.5 us of 757 - noise. Not a lever while x paces.
- Not a lever: `row_tiles_per_core` 1. The pass width is 8 / row_tiles_per_core (fp32 DEST, 8 tiles), so 1 row tile
  a core gives 2 passes but twice the chunks a block - rounds (passes x chunks) stay 256 a block.
- Column imbalance (2026-11-28, `MOE_HEAD_L1_DUMP` + per-core busy): K3 gate / up tiles a column 13 / 11 / 10
  (pairs 5 x 4 + 4 x 7, latent 3 x 6 + 2 x 5 - `column_split` puts both remainders on the first columns): unpack busy
  175 / 145 / 131 us (2.5k). Latent remainder on the last columns (LOCAL `MOE_HEAD_LAT_REV`, 12 / 11 / 10 tiles):
  busy max 161 -> 149 us a chunk (5k), but the gate / up spans stay 232 / 212 us - x paces, not the heavy columns.
  moe_head -3 (2.5k) / -6 us (5k) over 4 processes each: within what the spans allow, not committed.
- Fence skip (bit 4096, no loopback write barrier a send): +1.6 (5k) / +0.7 us (2.5k) - not the fence.
- Options: (a) 2 K steps a round (56 KB, one round's fixed cost for two; `xin` 4 slots fits, +56 KB) - needs the x
  ownership remapped so one owner holds 2 consecutive steps of a family (sizing `owned_slots`, x gather destination
  tables, row dataflow); (b) cheaper rounds - the sender's `send()` pays a loopback write barrier (all 11 row cores
  ack the 28 KB) plus a counter multicast and its atomic barrier every round: measure that split before (a).

### 4. Port send pipeline - partly fixed (#67650)

- Found (2026-11-28, port counters): the sender polled the interleaved sends (logits, credits) and router done before
  every x packet: ~400 empty polls a chunk a port on K3. Fixed in #67650 (once a packet group): K3 5k 778 -> 744 us,
  10k 1562 -> 1511; GLM flat.
- Ruled out: CB 0 depth (2 -> 4 / 8 packet groups: <= 1%); byte-sized logits packets (98 -> 56 packets: 0); bigger
  fabric payload (12352 / 14400 B: 0 on the head, so no model payload change - K3's 7232 B fits one latent token,
  the dispatch / combine packet).
- GLM: per chunk a port ~70 us (120 x packets, ~20 us logits / polls, ~15 us slot waits) - still fabric-bound.

### 5. K3 routing chain ends last - fixed (#67650)

- Logits ahead of the x gather for a latent model on a ring with several router iterations: K3 5k 862 -> 778 us,
  10k 1790 -> 1562 (K3.1, one iteration: x first stays). In #67650.
- Planner tail vs shared expert end (2026-11-28): GLM 5k planner ends 259 us, shared expert 340; K3 10k 1529 vs 1545.
  Moving the planner into dispatch would save nothing.

### 6. Row blocks run back to back at 10k - structural

- Each block redoes the router stage and the ports start again; nothing of block 1 overlaps block 0's tail (~100 us).
- Cost: GLM ~60 us, K3 ~150 us at 10k.
- K3 10k profile (2026-11-28, slowest chip, 1480 us untraced; the profile buffer drops block 1's last chunk):
  block 0 router 11-84 -> gate / up 84-323 -> down 322-398 -> gate / up 390-610 -> down 607-739; block 1 x load
  749-763, router 754-822, gate / up from 822. The block boundary costs ~83 us of engine time (x load + router
  stage) and block 1's routing chain (top-K, planner 1106-1384) runs at the op's end beside the last chunk.
- The router stage is engine work (SE-RTRMM ~38 us an iteration a core, HiFi3, 2 iterations a block), so moving it
  earlier only hides its delivery latency (~half), not the matmul. The real win is block 1's routing chain off the
  end: compute block 1's logits during block 0 (x from DRAM, more router iterations in block 0) so its top-K /
  planner / dispatch overlap block 0's gate / up. Structural: router iterations across blocks, L1 for the extra RX,
  the routing cores' per-block state. Needs a design decision before code.

### 7. GLM: second chunk's gate / up ~2x the first - closed

- The chunk 1 stall is chunk 0's reduce-scatter showing through (issue 1). Relay deferral moves the time (GLM -5 us,
  K3 worse); backed out (opt-in `MOE_HEAD_DEFER_RELAYS`).

### 8. Marko's `xown` 2-chunk peer ring - closed (2026-11-28)

- Saves L1 only at 3+ chunks a block. Measured upper bound (aliased x chunks, no credit): GLM 10k 1 x 4 with the ring
  706-709 us vs today's 2 x 2 at 697-699; GLM's 4-chunk layout is not L1-limited (K 6 is the cost model's pick). K3
  keeps 2 chunks. Answered on #67454.

## Priority

| # | Issue | Models | Est. saving | Status |
|---|---|---|---|---|
| 1 | Chunk 0's reduce-scatter between the gate / ups | K3, GLM multi-chunk | K3 ~80-120 us a block | next design |
| 3 | Gate / up: lockstep chains; x paces at K 7 (compute ~35 cycles a tile, ~HiFi2 peak) | K3 | K 14: none; matmul LLK variants: none | parked |
| 2 | Router stage before gate / up | both | K3 ~60-80, GLM ~20 us a block | idea |
| 6 | Row blocks serial | both, 10k | GLM ~60, K3 ~150 us | structural |
| 4 | Port send pipeline | both | done in #67650 (K3) | PR open |
| 5 | K3 routing chain | K3 | done in #67650 | PR open |
| 7, 8 | GLM chunk 1; xown ring | - | - | closed |

## Next steps

1. Issue 1: the down phase is the reduce-scatter's link time (~70 us a chunk boundary on K3 5k); overlap it with
   the next gate / up. Design first: why deferring the relay finishes was worse for K3 (issue 7).
2. Issue 3: closed for now - the matmul runs near HiFi2 peak; gate / up is the x chain at K 7. Open: K 14's
   'compute paces' reading contradicts this (re-profile K3 2.5k waits if issue 3 is reopened).
3. #67650: watch CI, address review.

## Reproducing

- Fast harness (one mesh bring-up, variants in-process, ~25-45 s an A/B):
  `models/demos/deepseek_v3_d_p/tests/moe_block/test_zz_head_exp_scratch.py` (not committed) - moe_head alone
  (shared expert + router weights, no routed experts), traced device time; runner `moe_head_scratch/hx.sh LOG
  "kimi_k3|glm53" HEAD_EXP_VARIANTS=0,1 ...`. `MOE_HEAD_EXP` bits reach every head kernel as the named arg `local_exp`
  (a program-cache clear rebuilds per variant). Probe bits (local): 8 no x payload, 16 no gate / up matmul, 32 x acks
  a round ahead (with `MOE_HEAD_XIN_SLOTS=4`), 64 half x multicasts, 128 no down matmul, 256 no W DRAM reads, 512
  one-tile W multicasts. Env: `HEAD_EXP_TOKENS`, `HEAD_EXP_PAYLOADS` (a mesh open each), `HEAD_EXP_FIDELITY`,
  `HEAD_EXP_PROFILE=1` + `TT_METAL_DEVICE_PROFILER=1` (one profile run, ~45 s).
- Block-level payload sweep: `test_zz_payload_scratch.py` (not committed).
- Scripts (`moe_head_scratch/`): `portw.py` / `stagew.py` (port sender / stager waits), `xr.py` (x multicast
  rounds), `gap.py` (one core's zones in a window), `chain.py`, `waits2.py`, `marks.py`, `down.py`, `prof.sh`.
- Profiler caveat: timers inside a hot loop inflate what they measure (the poll wrapper's timing doubled an empty
  poll's cost: harness -66 us vs -34 us in the clean block test).
