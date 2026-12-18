# Decode tail: final mixer + LM head + device sampler (one program per chip)

Files:
- `kernels/lmhead.hpp` (namespace `q4::lm`): top-32 heaps, list merges and the integer sampler.
- `kernels/test_lmhead.cpp`: the program (one `.cpp` for NCRISC, BRISC and TRISC).
- `tt/fused/lmhead.py`: placement, program build, `LmHead` class, params helpers, host sampler model.
- `tests/test_fused_lmhead.py`: accuracy, distribution, perf and API tests.

The stage includes `kernels/hc_mix.hpp` for the final hyper-connection mixer and does not change it.

## What it computes (per chip c of the p300, TP=2)

1. **Final mixer.** `hs = hc_mix("hyper_connection_mixer.", h, with_inject=False)`, where `h` is the final hyper state
   [B, 8192] fp32 (the decode hyper state is fp32; the mixer squares/normalizes it on the FPU, tf32 inputs), same on
   both chips. This is the same 64-core HC dataflow as in the layers
   (`test_hc_mix.cpp`). The `Wd` inject columns are zero for the final mixer; the hub ignores the inject output.
2. **LM head.** `logits_c = hs @ lm_head[:, 124160c : 124160(c+1)]`.
   - Weight: bfp8 [2048, 124160] per chip, from `WeightLoader.put("lm_head", ...)`, the same cache entry as
     `tt/weights.py load_head`.
   - Math: fp32 accumulation, HiFi4. Logits are packed as fp32 tiles into a small L1 ring. They never go to DRAM,
     except in the debug-logits variant.
3. **Top-32 per row, per chip.** Each LM core scans its logit tiles as they are produced into one 32-entry heap per
   user row (key = monotone int of the fp32 bits, ties to the lower vocab id). One merger core per row then merges
   the 64 per-core lists.
4. **Cross-chip exchange.**
   - The 32 rows' lists are gathered on one exchange core (`xc`). They are sent to the other chip's `xc` over the
     fabric, inside the kernel, in packets of at most 2 KB (8 rows), with a fused atomic increment of a global
     semaphore. The receiver resets the semaphore.
   - Each merger merges its own list with the remote list using a total order (logit desc, id asc). Both chips
     therefore hold the identical global top-32 and sample the same token.
5. **Sampling** on the merger core, per row, in integer math only. It is bit-identical on both chips and on the host
   model `host_sample` in the test.
   - Filters: temperature → top_k (≤ 32) → top_p → min_p. Greedy when the flag is set.
   - Fixed-point formats: logits Q20, 1/T Q16, weights `exp(-x)` in Q24 (64-entry exp2 table plus a quadratic),
     top_p Q30, min_p Q24.
   - Random number: `u = splitmix64(seed64 + (counter+1) * 0x9E3779B97F4A7C15) >> 32`.
   - Draw: the first index whose cumulative weight exceeds `u * S / 2^32`.
   - The per-row `counter` is incremented on device and written back. So a fixed seed reproduces the sequence, any
     64-bit seed works, and there is no frozen RNG state.
6. **Output.** The token ids (int32) of all rows go to one persistent DRAM page. Debug outputs:
   - `DBGTOPK`: the final top-32 per row (fp32 logit bits and ids).
   - Compile-time `dbg_logits`: the full fp32 logits of the chip's half of the vocab.

## Cores (11x10 worker grid per chip)

| role | count | where | work |
|---|---|---|---|
| LM reader/compute/scan | 64 (8 per DRAM bank) | One worker row per bank, 8 cores nearest the bank's optimal worker column. Bank rows (chip-symmetric): banks 1,2,3,5,6,7 on their optimal rows; bank 0 moved to row 2, bank 4 to row 5. | NCRISC streams the core's 60-61 bank-local column tiles × 64 k-tiles. TRISC: matmul. BRISC: scan, lists. |
| HC (mixer) | 64 | The 8 group leaders are spare cores; the other 56 are 11 spare cores plus 45 LM cores (the mixer finishes before the LM matmul needs the cores' math). | `hc_mix.hpp` sumsq / normalize / down partial / up-gate |
| hub | 1 | (10,9) | mixer reduce + norm + down; multicasts `hs` (B×2048 bf16, 64 tiles) to all cores |
| mergers | 32 (one per row) | `lm[(r*64)//32]`, i.e. every second LM core | merges 64 lists, then 2-chip merge + sample |
| xc | 1 | last spare core | gathers 32 lists, fabric send/recv, writes the token page |

**Weight layout trick.** 3880 column tiles / 8 banks: column tile n is entirely in bank n%8. Bank-local column j at
k-tile k sits at `(k*485 + j)*1088` in that bank. So a reader fetches `W=4` adjacent columns of one k-row with a single
4352-byte read, and all of its reads stay in its own bank.

**Read scheduling.**
- Reads go in chunks of `KC=8` k-rows × W columns with transaction ids, with at most `DFL=4` chunks in flight.
- The weight ring is `NBUF=2` blocks of 64×W tiles.
- Gate: LM reads start only after all 64 HC cores have their mixer inputs, which takes ~24 µs. Without the gate the
  mixer input reads queue behind 64 deep DRAM streams and the mixer takes ~157 µs instead of ~85 µs.
- Bank 0 readers use NOC1 (`RNB=0:1`), all others NOC0. On both chips, bank 0 (whose row is shared with the NOC0
  bank-4 worker column) streamed ~70 µs slower than the others on NOC0. On NOC1 it matches them. Bank 4 on NOC1 is
  slower again, so only bank 0 is moved.

## CBs / L1 per LM core (B any; same addresses on all cores)

| group | CBs | KB |
|---|---|---|
| shared (remote-write targets, all cores) | hs 64×bf16 (128), mrg 8 (16, 64 lists × 256 B), xg 4, xr 8 (two parity halves), tok, meta, ts 2, r 4, h 8, ssr 8×fp32 (32) | 232 |
| mixer (HC cores and hub; an address hole on the LM cores) | cst, x, nw, wd 36×bfp8, wu 32×bfp8, sq, ss, xn, dp, g, bin, tmp | 194 |
| LM | w 2×64×4 bfp8 (557), lg 16 fp32 (64), cand 4 (B lists), scr 1 | 618 |
| total | | **1044 KB** (of ~1.43 MB usable) |

The sampler, heaps and merges use RISC-local stack arrays, not L1 CBs.

## Flow per launch

1. HC cores and the hub read the mixer inputs (NCRISC). Each increments the hub's `SEM_LD`; when it reaches 64 the hub
   multicasts `SEM_GO`, which opens the LM weight streams.
2. Mixer (BRISC/TRISC, same as `test_hc_mix`): ss → leaders → hub (r); dp → leaders → hub (h); bin → hub. The hub
   multicasts `hs` and signals `SEM_HS2` on all LM cores (~85 µs).
3. LM cores:
   - TRISC matmuls `hs` × each W-column block (64 k-tiles) and packs W fp32 logit tiles into `lg`.
   - BRISC scans each tile into B row-heaps (max-of-16 prefilter against the heap root). It also writes the tile to
     DRAM in the debug-logits variant.
   - At the end, rows are heap-sorted if B ≤ 8, and each row's list is written to its merger's `mrg` slot `li`, with an
     increment of `SEM_MRG`.
4. Merger r (r < B):
   - Waits for 64 lists, then merges them on the stack. Sorted lists (B ≤ 8) use a heap of the 64 list heads and
     32 pops. Heap-ordered lists use threshold selection.
   - Sends its sorted list to the xc's `xg` slot r.
5. The xc waits for B lists, sends them to the other chip's `xr + parity`, waits for the remote packets, resets the
   global semaphore and increments `SEM_XR` on all mergers.
6. Each merger merges local + remote (two-pointer), samples, writes its token into the xc's `tok` page, advances its
   params counter in DRAM and optionally writes the debug top-32.
7. The xc waits for B tokens and writes the 128-byte token page to DRAM.

## Floor

- LM head per chip: 2048 × 124160 bfp8 = 64 × 3880 tiles × 1088 B = 270.2 MB.
- At 512 GB/s that is **527.7 µs** (562.9 µs at a practical 480 GB/s). The mixer adds 4.7 MB (~9 µs).

## Measured (p300, both chips, 1.35 GHz ticks, `ts_tensor` per-core stamps; `MODE=api`, `logs/lmhead/bound5.log`)

| B | chip | mixer `hs` at LM cores | weight stream done (min / med / max) | eff. BW | last scan | merge done | remote recv | **token in DRAM** | vs 527.7 µs floor |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 90.9 | 259.4 / 551.3 / 578.3 | 467 GB/s | 591.0 | 598.7 | 602.9 | **604.9 µs** | **1.146x** |
| 1 | 1 | 100.7 | 270.3 / 567.8 / 583.8 | 463 GB/s | 593.5 | 602.6 | 604.2 | **606.5 µs** | 1.149x |
| 16 | 0 | 87.0 | 365.1 / 555.0 / 576.3 | 469 GB/s | 595.3 | 628.1 | 629.9 | **632.5 µs** | 1.199x |
| 32 | 0 | 96.3 | 484.6 / 609.4 / 653.8 | 413 GB/s | 724.0 | 757.0 | 759.2 | **762.3 µs** | 1.445x |
| 32 | 1 | 101.3 | 492.6 / 640.7 / 657.2 | 411 GB/s | 679.2 | 709.7 | 748.3 | **751.7 µs** | 1.425x |

All with 32 (B) real hyper-state rows and fp32 hin. B=32 was **~1.70 ms** before the top-32 pruning below
(`logs/ple/faces.log`); the earlier 704 µs B=32 figure (`logs/lmhead/final.log`) was measured in a process started
with `B=1`, so rows 1..31 of h were zero, which makes the scan nearly free. Pruning steps at B=32 (chip 0):
1.69 ms → 1.01 ms (bound board, `bound1.log`) → 0.80 ms (+ SFPU row maxima, `bound2.log`) → 0.76 ms (board on two
RISCs, `bound3.log`). B=1 is unchanged (604.9 / 606.5 µs; it was 606.8 / 609.6).

Untraced wall time per launch, including dispatch: ~720 µs (B=1) and ~875 µs (B=32).

**B=1 breakdown (chip 0).**
- 0–24 µs: mixer input reads, then the gate. The mixer runs to 85 µs, hidden under the weight stream, which buffers
  2 blocks per core.
- 24–577 µs: weight stream. Per bank the max is 560–577 µs; all 8 banks are within 18 µs of each other.
- +16 µs: the last block's matmul and scan.
- +8 µs: 64-list merge.
- +2 µs: fabric exchange.
- +4 µs: sample and token write.
- Summary: stream ≈ 553 µs, mixer/gate ≈ 24 µs, tail ≈ 30 µs.

**B=32 top-32 pruning** (exact: the final top-32 lists are bit-identical to the unpruned program; `MODE=api` checks
this at B=32, 16 and 1 by running both programs on the same input).
- **Bound board** (core (0,8), the NCRISC serves rows 0..15 and the BRISC rows 16..31 after their mixer work). Each
  LM core posts, per row, the best key it has inserted so far (128 B NOC write after any scan that raised one) into
  its slot of a 64 × 32 board. Any 32 slots are 32 distinct vocab entries, so the **32nd largest posted key** of row r
  is a lower bound on row r's final 32nd-best key. The board recomputes it (quickselect over 64) and multicasts the
  32 bounds to the LM rows when one grows (~13 multicasts per RISC per launch). The scan skips values `< bound`
  (ties are kept, so the id tie-break is unchanged), and the merger starts its threshold at the bound. Posts only
  grow; a lost or late post only weakens the bound; both sides clear their buffers before use.
- **Row maxima on the TRISC** (B > 8): the logits tile is also packed to a private CB, unpacked straight to DEST
  (`UnpackToDestFp32`), reduced with `sfpu_reduce<MAX, Float32, REDUCE_ROW>` (exact fp32), and packed to `cb_rm`.
  The BRISC skips a row with one load when its max is ≤ the threshold. Off for B ≤ 8 (it cost B=1 ~6 µs of TRISC
  time; the small-B scan is cheap anyway).
- What is left at B=32 (chip 0): the stream ends at 610 / 654 µs (median / max; it is still held back on some cores,
  mostly during the first ~100 µs before the first bound arrives: the heaps fill with early values), the slowest scan
  ends at 724 µs, the merge of 64 unsorted lists takes ~30 µs, and chip 0 then waits for chip 1 (or the reverse).

**History** (B=1): 979 µs (first version) → 896 (gate) → 712 (bank rows) → 696 (chunked reads) → 669 (stack merge,
bank 0/4 rows) → 607 (bank 0 on NOC1).

## Accuracy (`MODE=acc`, real final hyper states from `short.pt`, rows 122..153; `MODE=dist`)

**B=32** (`logs/lmhead/acc32.log`): PASS.
- Logits PCC 0.999966 vs the fp32 mixer + lm_head on the same bf16 input (chip0 0.999972, chip1 0.999952). Max abs
  error 0.090, mean 0.011, golden std 1.69.
- Device top-32 equals the top-32 of the device's own full logits in every row, with identical values.
- Vs fp32: 8 swapped pairs over 32 rows, all within the 0.05 near-tie tolerance.
- Greedy equals the fp32 argmax in 31/32 rows. The miss (row 0) has an fp32 top-1/top-2 gap of 0.009, a near-tie.
- The same tokens on both chips.
- Sampling, 4 cases × 3 steps, all bit-exact vs the host model, equal on both chips, counter advanced, 3 distinct
  draws each:
  - T1.0 k20 p0.95.
  - T0.6 k20 p0.95 with seeds > 2^40.
  - T1.0 k32 min_p 0.05 with seed 2^63−1.
  - Unseeded (fresh random 63-bit seeds).

**B=1** (`acc1.log`): PASS, with the same checks. PCC 0.999971; the greedy near-tie is the same row.

**Distribution** (`dist2.log`): PASS. 200 launches × 32 rows of one broad row (row 9), k20 p0.95, chi-square against
the fp32 softmax of the device top-32:

| T | draws | tokens in support | chi2 | p | draws outside support |
|---|---|---|---|---|---|
| 1.0 | 6400 | 18 | 12.2 | 0.79 | 0 |
| 0.6 | 6400 | 16 | 20.8 | 0.14 | 0 |

## Limits / known gaps

- **B=32: ~155 µs over B=1** (762 vs 605 µs).
  - Early insertions before the first bound arrives (~100–150 µs into the stream). A faster first bound (post after
    the first tile, board on more cores, or a host/previous-step seed is not valid: it must come from this step's
    values) would cut most of the remaining scan lag.
  - The merge of 64 unsorted 32-entry lists takes ~30 µs. Sorting the lists on the scan cores was tried and is much
    slower (the heaps are full: ~300 µs). A two-level merge (8 lists per bank first) is the next step.
- **Mixer cost before full-rate streaming.** ~24 µs of the B=1 time is the mixer input read plus the gate. Lifting it
  would need the mixer weights already in L1 or the LM reads to run at a lower NOC priority.
- **Bank imbalance is placement-sensitive.** Bank 0 uses NOC1 by measurement (`RNB`), not by a model. A different
  harvesting or grid could need another override (`BANKROWS`, `RB`, `RNB` env knobs in the test).
- **top_k.** top_k > 32 or ≤ 0 is treated as 32 (`max_device_top_k = 32`). Requests that need more must be sampled on
  the host from the debug logits.
- **Repetition, frequency and presence penalties and logit bias** are not implemented. They would apply to the logits
  before the scan.
- **Filter precision.** The sampler's filters use Q-format integers, so top_p and min_p cut-offs can differ from an
  fp32 implementation at the last ulp. The device and the host model agree bit-exactly.
- **Exchange buffers.** The program builds 2 parity variants (receive buffer half and global semaphore) so that
  back-to-back launches of the tail alone are safe. In the real decode one variant suffices: the next step's layer
  all-reduces order the chips, so a chip cannot send step n+1 lists before the other has consumed step n's.

## Integration API

Python API: `tt/fused/lmhead.py`.

```python
from tt.fused.gdn_layer import GdnShared
from tt.fused.lmhead import LmHead, make_params, params_tensor, tokens_tensor, write_params

shared = GdnShared(md)                       # cst, ts
t_par, t_tok = params_tensor(md), tokens_tensor(md)
head = LmHead(shared, L, B, hin, t_par, t_tok, dbg_topk=False, dbg_logits=False)   # L: WeightLoader
write_params(t_par, make_params(B, temperature=0.6, top_k=20, top_p=0.95, seeds=[...]), md)   # on batch change
head.run()                                   # per step, inside the decode trace
```

`hin` is the final hyper state as the layers write it: [32, 8192] fp32 TILE per chip (sharded [64, 8192] with
identical halves, or replicated). `LmHead` makes its own fabric global semaphores (on the xc core), and its `dbg` / `lg`
debug tensors. `Plan` / `build` (placement and program descriptors) live in the same module. The defaults are the
measured best: DFL=4, GATE=1, KC=8, BANKROWS 0:2,4:5, RNB 0:1 (env overrides for experiments).
`tests/test_fused_lmhead.py MODE=api` runs this path.

Tensors (all persistent, replicated unless noted; I/O list order for `ttnn.generic_op`):

| # | tensor | shape / layout | notes |
|---|---|---|---|
| 0 | `x` final hyper state | [32, 8192] fp32 TILE, DRAM | rows ≥ B ignored; the last layer writes it |
| 1 | `cst` | const tiles (`const_tiles()`) bf16 | shared with the HC stages |
| 2-4 | `nw`, `Wd`, `Wu` | `load_hc(L, "hyper_connection_mixer.", "final_hc", with_inject=False)` | |
| 5 | `lm_head` | [2048, 124160] bfp8 per chip (sharded), interleaved DRAM | `WeightLoader.load_head()` |
| 6 | `params` | [32, 16] int32 ROW_MAJOR, 64-B page per row | see below; the device writes `counter` back |
| 7 | `out` tokens | [1, 32] int32 ROW_MAJOR | token of row r at [0, r]; equal on both chips |
| 8 | `dbg` top-32 | [32, 64] int32 ROW_MAJOR | 32 fp32-bit logits (best first) + 32 vocab ids |
| 9 | `lg` logits | fp32 TILE [32, 124160] per chip (`dbg_logits`), else [32, 32] dummy | chip c = vocab half c |
| 10 | `ts` | `ts_tensor(md)` | timestamps; can be a dummy |

Params row (int32 words, `q4::lm::Param`):

| word | field | encoding |
|---|---|---|
| 0 | flags | bit0 = greedy (set for temperature 0) |
| 1 | top_k | 1..32; ≤0 or >32 means 32 |
| 2 | invT | round(65536 / T) |
| 3 | top_p | round(p × 2^30); 2^30 = off |
| 4 | min_p | round(min_p × 2^24); 0 = off |
| 5, 6 | seed lo, hi | 64-bit seed; the host draws a fresh random seed for unseeded requests |
| 7 | counter | draw index; set to 0 when a request starts, then advanced by the device each step |

`make_params(...)` in the test builds these rows.

Per decode step (traceable):
1. The tail program is launched right after the last decoder layer, inside the same trace. It has no host inputs: `x`,
   `params` and `out` are fixed device tensors.
2. When the batch changes (a request joins or leaves, or its sampling parameters change), the generator writes the
   affected params rows with `ttnn.copy_host_to_device_tensor` (or a 64-byte page write) outside the trace, then
   replays. The counter lives on device, so replays need no host update.
3. The next step's embedding reads `out` directly on device. The host reads `out` (128 B) asynchronously for
   streaming.
4. Use one parity variant in the decode trace (see Limits). Use both alternately only if the tail is launched
   back-to-back without anything that orders the chips in between.
5. Return-logits debug path: build with `dbg_logits=True`. This adds ~124160×32×4 B = 15.9 MB of DRAM writes per chip.
6. Greedy: flags bit0. The debug top-32 per row is in `dbg` when `DBGTOPK=1`; set it to 0 in production to skip the
   page write.

## Reproduce

Run from the tt-metal root, after `source python_env/bin/activate`:

```
M=models/autoports/qwen_qwen4_35b_a3b
$M/tools/devjob.sh 900 240 $M/logs/lmhead/acc32.log -- env MODE=acc B=32 python $M/tests/test_fused_lmhead.py
$M/tools/devjob.sh 900 240 $M/logs/lmhead/dist2.log -- env MODE=dist B=32 NREP=200 python $M/tests/test_fused_lmhead.py
$M/tools/devjob.sh 900 240 $M/logs/lmhead/final.log -- env MODE=perf B=1 NREP=20 CONFIGS=8:4:2:0,8:4:2:0:4:1:8:32 python $M/tests/test_fused_lmhead.py
```

`CONFIGS` entries are `R:W:NBUF:RNOC[:DFL:GATE:KC[:B]][/ENV=val;val...]`.
