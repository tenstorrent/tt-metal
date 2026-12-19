# TP4 attention

Each rank owns six query heads and two key/value heads. The first 70 workers of a 9 by 8 logical rectangle each produce one FP32 projection tile in CB16. A projection row contains the following 32-column tiles in order.

| Tiles | Content |
|---|---|
| 0–23 | Six queries |
| 24–47 | Six output gate vectors |
| 48–50 | Six 16-column relative queries |
| 51 | Six sink logits in columns 0–5 |
| 52–59 | Two keys |
| 60 | Four dynamic taps per key in columns 0–7, ignored for local attention |
| 61–68 | Two values |
| 69 | Four dynamic taps per value in columns 0–7, ignored for local attention |

## Device boundary

Use the `attention_buffers` allocation in addition to CB16 and CB3 for decode. Call `prologue_{read,compute,write}` then `sdpa_{read,compute,write}` on the corresponding processors. This consumes CB16 and pushes 24 BF16 gated context tiles into CB3 on all 72 cores. Enable TRISC2 RVV and FP32 destination accumulation. `Grid{worker, coordinate_offset, arrival_id, release_id}` uses 72 packed translated NoC coordinates in logical row order. The low byte is x and the next byte is y. Both semaphore values must start at zero. Barrier five clears the counter on worker 71 before release, then each worker clears its local release flag.

For contiguous prefill call `tt.attention.prefill.run(mesh, x, coeff, raw, pages, kv, profiles, out, start=start, valid_rows=n, full=full)`. Each rank supplies tiled FP32 projections of shape [round_up(n, 32), 2240] and receives a tiled BF16 output of shape [round_up(n, 32), 768]. The call updates raw and kv in place and returns out. Input row zero is at absolute position start. Any padding through the last output tile is zeroed. A single launch processes groups of 16 rows in causal order, so the next group can use the previous group's history.

| Argument | Layout per rank |
|---|---|
| coeff | Row-major BF16 [64, 128] from `packing.coefficients` |
| raw | Row-major BF16 [physical_pages × 12, 128] |
| pages | Row-major int32 [sequences, padded_page_count], 8-entry alignment and one row for contiguous prefill |
| kv | Tiled BF16 [physical_pages × 4, 128, 128] |
| profiles | Tiled BF16 [1056, 32, 32] from `packing.relative_bank` |
| full | True on global visits, false for a 1024-token window |

Decode takes an additional row-major int32 [1, 16] absolute positions tensor. A value of −1 disables a row. Each physical page holds K0, K1, V0, V1 in that order. Within each raw group the last three unconvolved rows occupy ring slots `(position % 128) % 3`. At a resumed prefix the page table must retain each of those three absolute positions, potentially spanning two pages. A partial page with newer writes needs its ring restored before replay. For a local layer, keep every page in the active window and schedule any page recycling after its final use.

## Checks and costs

Run the `probe` module with `--sdpa`, `--chunk`, or `--timing` through the job runner. It injects checkpoint projections from the CPU layer snapshots, tests the state ring, K and V, and compares every worker's gated context with the FP32 result. The timing inputs share synthetic repeated short prefixes at position 32768. Timing includes projection injection, excludes debug stores, and uses the median of three trace measurements after warmup. The `check_prefill` module exercises a single contiguous call and validates every output row, cache write and surviving ring entry. For lengths beyond the original chat it repeats only the normalized layer inputs and recomputes a causal FP32 attention reference.

| Attempt | Estimated h | Actual h | Result |
|---|---:|---:|---|
| Decode and 16-row prefill | 2.5 | 0.36 | Initial page reads had a DRAM/L1 alignment mismatch. Matched addresses modulo 64 and passed 10 decode and 20 contiguous cases across visits 0, 5, 18, 23 and 47. Relative gated-context error below 0.0035. |
| Isolated timing at position 32768 | 0.03 | 0.02 | B1 local/global 63.47/171.90 µs. B16 local/global 224.95/2022.66 µs. Useful KV lower bounds at 512 GB/s were 2.05/65.54 and 32.74/1048.58 µs. |
| Multi-tile prefill baseline | 0.25 | 0.15 | Ten launches on visits 0 and 5, including 47 rows at 125 and 512 rows at 1015. Maximum row error 0.009532, maximum gain error 0.000197. Local/global 1076/1222 µs at 128, 4593/5165 µs at 512 and 22701/26441 µs at 2048. |
| Multicast and masked KV tail | 0.10 | 0.09 | At 32768 the same timing cases took 54.93/163.75 µs at B1 and 217.68/2011.74 µs at B16. KV pages were initialized to NaN outside the prefix. |
| Batch and inactive-row checks | 0.10 | 0.10 | `probe --coverage` passed 40 cases on visits 0 and 5. Every batch size from 1 to 16 was exercised, plus masks with holes and all rows inactive. Maximum relative context error was 0.003723. Inactive rows returned zero and did not modify the ring or KV. |

To multicast barrier releases and gated context in decode, set the writer's `grid.rectangles` to the runtime argument index holding the rectangle count. Packed little-endian x0, y0, x1, y1 bounds must immediately follow. This is `routes + 6` with `front_routes`. Leave this field at zero for the unicast path.

## Parallel prefill

The optional `wide=True` path runs its cache and attention phases in one program across 96 workers. Initially each worker owns an eight-row group from one K or V head. The first four workers snapshot prior raw rows before any ring update. A later group reads its three preceding projected rows from x, including when a group crosses a page. After the second barrier, each worker handles a 32-row query block for one head and streams 128-key pages in order. Each page is shared across 32 queries. Only the pages overlapping the 1024-position relative range require a projected bias. Aligned scratch rows shift this bias to the correct absolute key position for every query. The score, row peak, denominator and context accumulator are FP32. A final RVV step includes the sink before applying the gate.

During a wide call, keep all pages occupied by the input chunk distinct. The local layer also needs all 1023 preceding tokens that exist, with no recycling until the call finishes. A 25-page local pool suffices for an unaligned 2048-row call. The global layer retains its complete prefix.

For extended per-layer tests, run the CPU-only `long_fixture` module with the checkpoint snapshot path. It recomputes 34816 positions using repeated normalized inputs to visits 0 and 5. Run `check_prefill --wide --long` on the device to measure a 4096-token prompt and 2048-token continuations after 4096 and 32768 positions. These tests isolate attention and do not measure model-level KL.

## Ordered evaluation and trace replay

Set `INKLING_FIXED_SPLITS=1` on reader, writer and compute and use `attention_buffers(cores, fixed=True)`. Each sequence has at most 32 active logical stripes. Stripe zero starts with the query page. Each stripe visits pages 32 apart in descending order. A worker handles one or more stripes depending on batch size and produces independent FP32 max, mass and value sums. The reducer processes active stripes in increasing order and adds the sink once. The schedule matters because the QK probabilities are rounded to BF16 for PV after the current stripe maximum is applied. Changing stripe count with batch size first changed our output at position 256.

For matching contiguous prefill, pass `fixed=True` on both 16-row and 32-row versions. The wide path holds one set of 32 stripes per query row in CB24. Unlike the streaming implementation, each page visits the same stripe in the same order as in decode. The optional `grouped=True` reader lets three heads share one KV page via NoC. The default reads the page independently on each worker.

To capture attention for a fixed row capacity, set `wide=True, fixed=True, dynamic=True, grouped=False`. Pass `start=0` and `valid_rows=capacity` with capacity a multiple of 32. Allocate 16 more int32 entries after the 8-entry aligned page table. Before each replay, write the actual start and valid row count to `pages[0,-2:]`. The actual count must be in `(capacity - 32, capacity]`. The caller validates the prefix extent and capacity. Invalid bounds also stop all three kernels before cache writes, leaving output untouched. The page table itself can still cover 8192 logical pages, or 1048576 tokens.

Pass `--determinism` to the probe to compare solo and batched outputs, and `--wide --fixed --orders` to check_prefill to compare the wide output against the 16-row implementation. Both require exact equality. The latter also accepts `--dynamic`, `--long` and `--profile`. A profile writes pack wall-clock deltas to an extra set of output tiles. The first long fixture used repeated normalized inputs from the chat, so the measurements describe one layer and do not forecast model-level generation quality.

| Attempt | Estimated h | Actual h | Result |
|---|---:|---:|---|
| Parallel prefill and cache fence | 0.5 | 0.20 | The initial version released a KV projection buffer while pack was still reading it. Acknowledging pack completion fixed the race. Streaming 128, 512 and 2048 rows took 231/244, 506/542 and 2273/2620 µs local/global. |
| Shared reads and profiling | 0.25 | 0.20 | Sharing the same KV page across a triple of query heads matched independent reads exactly. A 2048-row continuation at 32768 took 15.88 ms on the global layer, down from 24.75 ms. Streaming has different rounding from solo decode. |
| Fixed logical stripes | 0.25 | 0.19 | Baseline solo vs B16 differed at 28112 output elements. Ordered B1, B3 and B16 matched solo exactly at 127, 128, 255, 256, 257, 384, 578, 1024, 4096 and 32768 on visits 0 and 5. Also matched all other batch sizes at 578. B1 local/global 45.15/163.71 µs, B16 277/2224 µs. |
| Ordered wide prefill | 0.25 | 0.11 | Sixteen short and extended cases matched ordered 16-row prefill exactly. Local/global 4096 rows took 10.14/22.50 ms. A 2048-row suffix at position 32768 took 5.18/93.30 ms. The ordered RVV softmax dominates global cost. |
| Overlap lookup and broadcast | 0.10 | 0.05 | `probe --determinism --fast` preserved all equalities. B1 local/global 43.89/159.64 µs, B16 257.49/2159.62 µs. Uses `INKLING_FAST_DECODE` on the three kernels. |
| Dynamic prefill | 0.10 | 0.05 | Ten cases matched the serial schedule exactly, including 47 valid rows after 125 and 512 after 1015. Replaying a captured 128-row launch with 113 valid rows retained every live output and zeroed the other 15 rows. |

### Boundary checks

From the attention directory, build `check_schedule_test.cpp` using `g++ -std=c++17 -O3 -I. check_schedule_test.cpp -o <scratch-path>`. It checks the reducer assignments, every position from 0 to 1048575 including inactive rows, and wide query blocks across all page offsets. This is CPU-only.

The device probe `check_prefill --wide --fixed --dynamic --edge` supplies a full 8192-entry page table followed by metadata and requests the last valid position. It aliases 8191 read-only logical pages to one repeated KV page and keeps the final page distinct. The FP32 calculation in `edge.py` represents identical older keys by adding the logarithm of the repetition count to their scores. The entire relative range remains explicit. This isolates indexing, the sequence-length scale and the maximum page count. It does not exercise a full 1048576-token model forward.

The CPU calculation was compared at 10, 75 and 149 pages against expanded K and V. A strided softmax over keys accumulated enough FP32 error to exceed the initial 5e−6 comparison at 75 pages. Using a contiguous key dimension in both implementations brought maximum relative error to 2.02e−6. Compared with an expanded FP64 softmax and value sum, the maximum relative error was 2.06e−7.

### Optional WO input residual

For narrow layers set `INKLING_LOW_WO=1` on compute and writer. The high half of the BF16 output is unchanged. For token u in rows 0 through 15, row u + 16 contains the BF16 remainder after subtracting the rounded high value from the FP32 gated context. Both halves of inactive pairs are zero. Multiply the full tile by the output weights, then add the two projected rows in FP32 before using the result. When using fixed prefill, pass a second matching tiled BF16 output as `low_wo` to `prefill.run` and multiply both tensors by the same WO weights. The wide kernel reserves four additional BF16 tiles on each worker.

The CPU-only diagnostic `tt.attention.attribution` accepts the checkpoint snapshot and a short reference directory containing layer tensors. It compares independent BF16 perturbations against saved FP32 logits. The `qkv` term rounds the three normalized inputs before projection. The `ctrl` term rounds both controller GEMM inputs, `out` rounds the gated context, `kv` rounds normalized cache values and `qrel` rounds normalized queries and relative vectors. The `prob` term rounds each page's unnormalized exponentials for the numerator while keeping FP32 denominators. The `gate` term rounds the sigmoid output. A plus sign combines terms. Experts run in FP32 across independent rows. The experiment includes an unrounded control to expose numerical drift from the change in GEMM dimensions. This isolates activation casts and does not simulate the full TT pipeline.

### Decode optimization experiments

The optional `INKLING_TEAM_REDUCE` distributes pairs of users among the KV workers after page attention. Their disjoint rows are assembled on six publishers before multicast. Pass batch as a second argument to `sdpa_write`. With `INKLING_PIPELINED_QK`, math can start the next global page's QK while pack computes softmax. With `INKLING_DUAL_KV`, call `sdpa_values(grid, batch, full, kv)` on the writer after the prologue and before `sdpa_write`. The writer fetches V over its own NoC and shares CB20 metadata with unpack. With `INKLING_PROLOGUE_GROUPS`, four groups of workers split K/V convolution and gate evaluation over decode users. A contiguous chunk still has one owner per head to preserve each tap's dependency on earlier rows. Enable these switches consistently across the three decode kernels with fixed splits.

| Attempt | Estimated h | Actual h | Result |
|---|---:|---:|---|
| Paired exponential | 0.15 | 0.10 | The degree-five polynomial had maximum relative error 2.78e−7 in a CPU simulation of two million FP32 inputs on [−80,0]. All decode and ordered prefill comparisons passed. Wide 2048-row local/global times improved to 4.56/5.93 ms. Use `INKLING_POLY_EXP` and `poly_exp=True` together. |
| Parallel reduction and pipelined QK | 0.20 | 0.11 | Paired with fast decode and the polynomial, the fixed schedule preserved exact outputs at all tested positions and batches. B1 local/global 41.74/154.64 µs, B16 193.65/1928.87 µs. |
| Dual NoC KV | 0.10 | 0.05 | The same timing test at position 32768 with an independent writer V stream gave B1 local/global 42.78/134.50 µs and B16 196.55/1486.88 µs. Global useful KV traffic reached 48.73% and 70.52% of 512 GB/s respectively. |
| Final position and schedule checks | 0.15 | 0.10 | The synthetic 8192-page case matched B1, B16 and dynamic wide output bitwise for both visits. CPU schedule checks passed. |

### Casting attribution and gate precision

The default CPU sweep processed the 553 scored rows from the 579-token fixture. Every row in the table uses the same checkpoint and IDs. Each isolated case rounds just the listed activations. The last case rounds all seven. A small local error can change downstream expert selection, so the isolated KL values cannot be added together.

| BF16 perturbation | Mean KL | p95 KL | Top-1 agreement | Mean KL for 0–127 |
|---|---:|---:|---:|---:|
| Unrounded control | 1.55e−12 | 5.61e−12 | 100.00% | 3.57e−12 |
| QKV projection inputs | 0.01392 | 0.03950 | 96.20% | 0.03872 |
| WO input | 0.01863 | 0.03755 | 96.38% | 0.06577 |
| Controller down and up inputs | 0.00473 | 0.01278 | 98.55% | 0.01518 |
| Normalized K and V | 0.01972 | 0.03292 | 96.93% | 0.07169 |
| Probability before PV | 0.00610 | 0.02300 | 98.01% | 0.01568 |
| Normalized Q and relative query | 0.01173 | 0.02720 | 96.75% | 0.03057 |
| Sigmoid gate | 0.01345 | 0.03091 | 96.75% | 0.04214 |
| All seven | 0.01611 | 0.04289 | 96.56% | 0.05121 |

In fixed decode, `INKLING_LOW_GATE` on all kernels preserves the gate as two BF16 terms using the gate owner's unused history slot and one 256-byte DMA per user and head. Fixed decode requires no additional L1. Use `low_gate=True` for fixed prefill. The diagnostic comparing variable-stripe batch schedules requires an eighth tile in CB30 for this option.

Additional `--variants` terms for the CPU diagnostic include `kcache` and `vcache` for a single normalized cache cast, `raw` for BF16 lagged K/V convolution history and the folded first tap, and `qo`, `gate2`, `k2`, `v2` for two-term BF16 representations. With scaled expert weights, `S` rounds the MLP input and routed activation to BF16 and `XA` retains a BF16 remainder for each. These estimates use one FP32 product on the reconstructed inputs. They do not simulate hardware reduction order or SFPU approximations.

| Attempt | Estimated h | Actual h | Result |
|---|---:|---:|---|
| Activation attribution | 0.35 | 0.34 | Nine independent branches shared one checkpoint stream. Elapsed time was 1114.86 s on a single CPU thread. |
| Narrow WO correction | 0.12 | 0.03 | All 40 coverage cases passed, including inactive rows. Maximum relative context error was 0.003223. |
| Wide WO correction | 0.12 | 0.04 | Ten dynamic wide cases matched the serial outputs exactly including both BF16 terms. Both trace replay checks passed. |
| Grouped decode prologue, with WO correction | 0.15 | 0.09 | At position 32768, all B1 and B16 results matched. Local 41.93 and 153.84 µs. Global 134.10 and 1421.72 µs. |
| Gate correction | 0.18 | 0.13 | Forty coverage cases passed on the full decode schedule. Ten wide checks were identical to serial prefill. Both replay checks passed. |
| FP16-A source fidelity | 0.10 | 0.14 | The unmodified e5m10 diagnostic failed at the least significant fraction bit of the right operand. All subnormal identity cases produced zero. Normal random GEMM relative error was 0.00060 against FP32 products of FP16 inputs, versus 0.00237 after BF16 rounding. |

### Optional scaled FP16-A attention

Use `INKLING_FP16_KV=1` on decode and `fp16_kv=True` for fixed prefill. All programs sharing the cache must agree. This mode keeps the same opaque 16-bit K and V tensors, page counts and allocation sizes. The raw lagged history, gate, profile bank and relative-query computation stay BF16. Neither the profile GEMM nor its packed weights require changes. Both attention products use HiFi4 and FP32 destinations.

On Blackhole, `data_format_derive.h` rejects mixed 5-bit and 8-bit exponent inputs. The 2.0 `reconfig_data_format_srca` and `reconfig_data_format_srcb` calls in `half.hpp` select FP16-A for both source registers before QK and PV. The fidelity masks in `tt_metal/tt-llk/tests/python_tests/helpers/golden_generators.py` show that SrcA consumes only nine explicit fraction bits, while SrcB consumes ten. Matmul loads K or V into SrcA. The RVV conversion therefore rounds K and V directly to nine bits, retaining all ten bits for Q and P. The `half_probe` command checks IEEE e5m10 identity behavior and is expected to report the SrcA difference. Run `half_probe --rounded-rhs` for the nine-bit right operand with the same assertions.

Q, K and V use an exact factor of 512. Up to position 1048575, L2 clipping and the absolute query scale bound a Q component below 34 and a K component below 23. RMS normalization bounds a V component below 12. P is at most one and uses a factor of 16384. These values stay within normal half range except near zero. The converter maps magnitudes below 2⁻²³ for Q/K/V and 2⁻²⁸ for P to zero. Rescale QK in the score gain and PV in the final reciprocal. Causal zeros are unchanged. CPU probes reinterpret cached words as raw FP16-A before checking values.

| Attempt | Estimated h | Actual h | Result |
|---|---:|---:|---|
| Combined CPU attribution | 0.35 | 0.33 | Eight independent variants over 579 tokens in 1197.8 seconds. FP32 control mean KL 1.89e−12 and top-1 100%. |
| Half precision, rounded RHS | 0.20 | 0.17 | Exact normal identity including transposed RHS, subnormals flushed to zero. Random GEMM relative error reached 0.000345, exceeding the 0.0001 diagnostic threshold. |
| Half precision on device | 0.20 | 0.12 | Forty decode coverage cases and ten serial vs wide cases passed. Mean and worst relative errors of the 38 active decode cases were 0.000970 and 0.001172 with scaled half, versus 0.002113 and 0.002904 for the matching BF16 branch. All 20 batch determinism checks passed. The repeated-prefix maximum-position test matched B1, B16 and wide prefill exactly. |

With both low terms, the polynomial exponential, grouped prologue, team reduction, pipelined QK and dual K/V reads, the 32768-token local B1/B16 timings were 44.37/151.91 µs and global B1/B16 timings were 140.78/1434.30 µs. Starting at zero, 2048-token fixed dynamic prefill took 4861 µs local and 6240 µs global.

The CPU combined sweep used `S+qo+ctrl+gate+raw+qrel+kv+prob` and `XA+qo+ctrl+gate2+raw+qrel+kv+prob`. The last three rows keep the same XA recipe and add a second BF16 term for the indicated cache tensors. These perturbations can change expert selections, so results from individual changes do not add linearly.

| Perturbation | KL mean | KL p95 | Top-1 |
|---|---:|---:|---:|
| K alone | .009765 | .031407 | .97649 |
| V alone | .010254 | .025759 | .97468 |
| S | .022895 | .047232 | .96745 |
| XA | .013903 | .030925 | .96745 |
| XA plus K | .012629 | .028216 | .97107 |
| XA plus V | .019045 | .038581 | .95479 |
| XA plus K and V | .009164 | .032302 | .96745 |

### Fully visible pages in long prefill

The optional `dense=True` path is available with `wide=True`, `fixed=True`, `poly_exp=True` and `fp16_kv=True`. A fully visible global page at least 32 pages behind a full 32-row block has neither a learned relative term nor a causal mask. When all rows use the same stripe, the positive QK scale commutes with the maximum. Scale each score once when computing the exponential. Vectorize the rescaling terms over the 32 query rows and keep the same ordered FMAs for each output. Other pages retain the general implementation.

`check_prefill --long --profile --dense --wide --fixed --dynamic --poly-exp --low-wo --low-gate --fp16-kv` compares the live outputs to an otherwise identical launch without the dense path. With 2048 new tokens the global layer took 15.85 ms after 4096 tokens and 74.25 ms after 32768, down from 16.58 ms and 87.12 ms. Both comparisons were bitwise identical. The long case spent 82.99 million cycles in softmax, down from 99.20 million of 117.59 million total. Estimated effort 0.10 h, actual 0.05 h plus 0.11 h of queue time.

With `sfpu_exp=True` in addition to `dense=True`, the pack RISC prepares shifted FP32 logits. The SFPU evaluates the same degree-five polynomial in FP32, then the pack RISC performs the ordered denominator sum and probability conversion. This adds four FP32 tiles on CB19. Add `--sfpu-exp` to the long command to compare against the original ordered schedule. At 4096 and 32768 tokens of prior context, one global layer took 14.73 and 53.85 ms per 2048-token block. The entire output including the WO remainder matched bitwise in both cases. Estimated 0.15 h, actual 0.10 h plus 0.04 h in queue.

### Relative query precision

The narrow and wide standalone probes both accept `--low-rel`. Upload `relative_bank(proj, paired=True)` for this mode and set `INK_LOW_REL` for decode or `low_rel=True` for prefill. Each relative head has sixteen channels. The existing second half of its tile carries the BF16 remainder against the same profile weights. Decode tests inspect both halves and require relative error below 0.0001 for the reconstructed vector. The original high-term checks still run.

The CPU diagnostic accepts `rel` and `rel2` for a one- or two-term relative query, `ctrl2` for controller correction, `hist` for nine-bit fractional history with an unfolded first tap, and `halfq`, `halfk`, `halfv`, `halfp` to model half-precision operand rounding. Its projection wrapper preserves the reference's optional cache argument.

With the FP32 input tensors from all 48 visits to the 579-token fixture, their rowwise mean projection error was 0.001331 for a single BF16 relative query and 0.00000196 with the remainder. Recomputing attention with that single perturbation changed the context by 0.000406 and 0.000000619 respectively. Rounding Q, K and V to their scaled half formats together gave 0.000316. These are independent input-cast estimates. They exclude hardware GEMM error and downstream routing changes. Estimated 0.1 h, actual 0.05 h.

### Paired QK and PV experiment

With `INK_PAIRED_ATTN` on both DMA processors and compute, every physical page stores K0, K1, V0 and V1 followed by their four BF16 remainders. Allocate a tiled BF16 cache of shape `[num_pages * 8, 128, 128]` per chip for the participating visits. A regular page costs 128 KiB, and a paired page costs 256 KiB. The table, raw ring and all non-attention activations are unchanged. All users of a physical pool must agree on this format. Use `attention_buffers(..., paired=True)` for narrow programs and `prefill.run(..., paired=True)` for prefill. Keep the fixed and FP16-KV scheduling flags on. The paired program overrides scaled half storage for its own Q, K, V and probabilities. The scaled SFPU shift and cast are incompatible. SFPU exponentiation can still be enabled.

Each of the products keeps an FP32 destination across three BF16 products in order, high by high, low by high and high by low. K and V travel in two 16-tile groups to preserve 32- and 48-page circular buffers. The narrow query, probability and prologue output buffers together grow by 20 KiB per core. For the wide kernel the extra query and probability tiles and two alternating prologue outputs require 24 KiB. The probability numerator is zero outside the live key interval.

The probes accept `--paired` alongside `--fixed --fp16-kv --poly-exp`. Both inspect remainder sizes and the reconstructed K/V values. The CPU attribution experiment used `XA+qo+ctrl2+gate2+hist+halfq+halfk+halfv+halfp` as the common recipe. It took 0.13 h against 0.15 h estimated. Results below represent all visits and exclude hardware GEMM errors. The FP32 cache row is a sensitivity test, so it does not predict the impact of selecting only one or two six-visit groups.

| Terms | KL mean | KL p95 | Top-1 |
|---|---:|---:|---:|
| Single relative term alone | .008993 | .028400 | .96564 |
| Common recipe and single relative | .009587 | .027526 | .96926 |
| Common recipe and paired relative | .006956 | .020669 | .98192 |
| Paired relative with FP32 K/V | .002065 | .007806 | .99096 |
| Paired relative with FP32 history | .007112 | .028063 | .97830 |
| Paired relative with FP32 probabilities | .008252 | .027185 | .97468 |

### Solo local decode timing

Run `probe --latency` to compare three schedules with identical input rows and require bitwise equality of the prologue and the gated context. The first uses one reader per KV pair and three query heads, with the writer handling V. The second adds `INK_PREFETCH_LOCAL` to read K, V and bias on the reader starting at barrier 1. No transfer includes the currently written token. Barrier 2 protects copying that row directly from the owner. This path targets fixed single-user local attention with a single 16-bit cache word per element. The third also uses `INK_HALF_RNE` to perform ties-to-even narrowing with vnclipu after exponent adjustment. The threshold and zero masks are unchanged.

The timing harness measures traced uninstrumented calls first, then runs a separate `INK_ATTN_CLOCKS` program. The pack and writer RISCs record shared wall clock values. At B1 each active local worker computes one page. The values show critical worker and reducer stamps relative to writer 0 entering the prologue. A pack stamp before a GEMM includes subsequent waiting for its input dependencies in the next interval. Check 128 and 32768 tokens, followed by unaligned starts and boundaries.

| Attempt | Estimated h | Actual h | Result |
|---|---:|---:|---|
| Paired standalone implementation | 0.80 | 0.10 | Compiled DMA and compute variants offline, including 16 baseline and paired RVV spill checks. Board checks pending. |
| Solo prefetch, narrowing and timestamps | 0.20 | 0.10 | Five offline variants compiled with no RVV spills. Board checks pending. |

### SFPU score shifts and conversion

On fixed, unpaired, half-precision wide visits, add `INK_WIDE_SFCAST` and `INK_WIDE_SFSHIFT` to `INK_DENSE_PAGES` and `INK_WIDE_SFEXP`. The standalone equivalents are `--sfpu-cast` and `--sfpu-shift`. The SFPU scales QK scores before subtracting the row maximum, takes the exponential, accumulates probability sums in face order, then converts positive probabilities to scaled binary16. RVV keeps the horizontal reduction. Full destination synchronization reserves space for the sum and broadcast maximum. At least nine pages of distance ensures every key is outside the learned relative range.

At 10fe7a902e7, 2048 global rows after 4096 and 32768 preceding tokens took 9.267 ms and 30.824 ms respectively. The original fixed implementation took 16.596 ms and 87.138 ms in the same run. Both compared bitwise equal, including the WO residual. The 32K softmax stage fell from 99.76M to 24.29M pack clock ticks. Estimate 0.15 h, actual 0.13 h and 0.013 device h.

Additional diagnostics are `INK_WIDE_SFACCUM` (`--sfpu-accum`, requires SFPU score shifting) and `INK_WIDE_SFMASK` (`--sfpu-masked`, requires SFPU exponentiation). The former updates four tiled PV accumulators at a time. The latter applies the SFPU exponential to causal, relative and boundary pages too. Paired visits deliberately retain the original RVV probability conversion and score scaling.

### Raw history comparison

The three-entry history contains the four projected K/V heads. With `INK_FLOAT_RING`, use a row-major FP32 tensor of shape `[12 * num_pages, 128]`. Narrow programs should pass `float_ring=True` to `attention_buffers`. Both prefill schedules infer the mode from the raw tensor's dtype. The separate `INK_PRECISE_HISTORY` option retains its unfolded first tap. The gate remainder stays BF16 even when history is FP32.

Use `--precise-history` on both standalone probes for the unfolded tap with E6M9 history. Add `--float-ring` to keep those raw projections exactly. In addition to the existing reference error check, each surviving FP32 history row must equal the original projection read by its publishing kernel. The FP32 option adds 3072 bytes per physical page on each chip. Narrow scratch grows by 16 KiB per worker and wide scratch by 36 KiB.

| Attempt | Estimated h | Actual h | Result |
|---|---:|---:|---|
| Paired decode coverage at 711fbfcd81b | 0.02 | 0.008 device | Passed 40 cases including inactive slots. Mean relative context error .000565 and max .000635 over the 38 active cases with folded taps. |
| Paired prefill comparison at 711fbfcd81b | 0.02 | 0.003 device | Host trace assertion indexed a reused temporary. 701bd7cad49 gives the KV remainder its own variable, preserving the WO comparison. |
| FP32 history implementation | 0.30 | 0.05 | Offline DMA and compute checks passed, including paired and unpaired variants. |
| Paired prefill comparison at 701bd7cad49 | 0.02 | 0.013 device | All ten E6M9 cases matched 16-row prefill bitwise, including residuals and dynamic replay. For 2048 tokens local/global took 5.829/7.594 ms with relative gated errors .000488/.000437. |

### Long global attention experiments

Use `--resident` with `check_prefill --wide --long --dynamic --fixed --poly-exp --fp16-kv --low-wo --low-gate --low-rel --dense --sfpu-exp --sfpu-cast --sfpu-shift --sfpu-accum --profile`. For old global pages the four score tiles stay in destination registers through scaling, row maximum, exponential and scaled FP16 conversion. The maximum travels to RVV in the unused face next to the 16 partial sums. Stripe storage follows page traversal order and rotates back to logical order for final reduction when a 32-row query straddles two pages. The 32 most recent pages of every row still use the masked or dense routines.

Add `--shared-pages` for one KV reader per group of three heads. The reader waits for credits before filling the other two workers' slots and releases them only after write completion. The control row occupies one extra reader argument before the three peer addresses. This fixed, dynamic, unpaired variant keeps the original page layout. The two features correspond to the optional `resident` and `shared_pages` arguments of `prefill.run`. Each test also compares against the independent original path, including an unaligned 2039-row suffix at 32765.

| Per-chip floor for 2048 queries in one full visit | After 32768 tokens | Ending at 1048576 |
|---|---:|---:|
| 96 readers, DRAM | 13.106 ms | 402.396 ms |
| 32 readers sharing KV, DRAM | 4.439 ms | 134.206 ms |
| 96 workers, HiFi4 FPU | 1.611 ms | 49.671 ms |

These estimates use `work.costs`, 512 GB/s and a 1350 MHz clock. Shared reads move 68.657 GB through DRAM for the final chunk, then copy the same payload to each of two peers. NoC transfer, SFPU operations, pack/unpack and reductions can make the measured wall time considerably longer.

Use `probe --long-latency` to compare the baseline, `INK_DENSE_DECODE` with `INK_HALF_RNE`, and an additional `INK_ROTATE_KV` variant on global solo decode. The second keeps older logits unchanged in L1 and scales only the maximum and the inputs to the exponential. The third changes the K and V bank traversal while preserving the tile order in L1. A full layer needs 1024 KV bytes per prior token per chip, giving 65.536 µs for 32768 and 2096.896 µs for 1048448 tokens.

The last decode position in this timing test and the final 512-token prefill selected with `--tail` in place of `--long` traverse all 8192 logical pages. Both repeat a single immutable physical page before the suffix. The CPU comparison collapses identical past keys outside the relative bank into a log multiplicity. These fixtures measure kernel work and address handling. A real 1M prompt has different DRAM locality.

| Attempt | Estimated h | Actual h | Result |
|---|---:|---:|---|
| Resident scores, ragged row mapping and shared KV | 0.35 | 0.10 | Offline compilation and the expanded schedule test passed. Board checks pending. |
| Dense B1 and bank order | 0.10 | 0.04 | The initial zero vector spilled. Materializing the zero before the reduction eliminated spills in all seven offline configurations. |
| Aliased prefix references and timing | 0.10 | 0.04 | CPU comparisons with explicit repeats passed, maximum relative error below 3e-7. |

### Reducing KV requests and global accumulation work

The optional `INK_BURST_KV` mode on narrow global visits fetches two 2048-byte tiles from each of eight DRAM banks in one request. K arrives by channel block with key blocks ordered 0, 2, 1, 3. Packing QK restores the usual column order. For complete past V pages the matmul unpacker advances columns by two tiles, reading each row from offsets 0, 8, 1 and 9 in turn. The current V page retains its partial reads and zero fill. This changes neither the DRAM layout nor the L1 allocation. Use `--burst-kv` on the standalone coverage or timing probes. The global latency comparison includes both burst bank orders.

Three additional wide options are independent experiments.

- `--fused-exp` with resident scores combines scaling, subtraction and exponential on the SFPU. A sign copy keeps the product rounding separate from subtraction. Three polynomial constants stay in programmable registers.
- `--native-pack` with SFPU probability casting aligns normal FP16 words with the SFPU's BF16 rounding instruction. It still explicitly zeroes values below the scaled normal threshold.
- `--stable-pv` with SFPU accumulation requests a packer L1 add only if all 32 scale factors are exactly one. It otherwise uses the full rescaling path. An FP32 sample of six heads at visit 5 in the repeated 34816-token fixture had unchanged maxima on 33.9% of second and subsequent pages in stripes 9 through 31. Repeated-page tests at 1M heavily favor this case. Neither rate predicts a production prompt.

| Attempt | Estimated h | Actual h | Result |
|---|---:|---:|---|
| Burst reads and strided PV | 0.15 | 0.05 | Offline compute and DMA variants passed. The CPU schedule test checks all 16 restored K and V tile positions. |
| Fused exponential and native rounding | 0.15 | 0.04 | Compiled offline. CPU integer rounding agreed on all 234881025 normal-range FP32 bit patterns through 1. Hardware ties still need testing. |
| Stable PV path | 0.10 | 0.04 | Offline SFPU and RVV checks passed. Bitwise hardware checks pending for all three experiments. |

The first combined probe at 1d8ca2bc80e failed on 4096 local tokens before reaching the long global cases, with relative error .778. The measurement took .006 device h against .02 h estimated. The standalone `tt.attention.stages` diagnostic runs independent shared read, masked SFPU, accumulation and resident score comparisons. It reports each failed assertion and fails the run if any occurred. Estimate .08 h, implementation .04 h.

At b98140b7419 all ten 159-row isolated comparisons passed bitwise in .011 device h. Only the first wave of 96 workers was used. With tiled PV, unpack could release the gate and sink as soon as the PV writes were visible, even while pack was reading them during final reduction. A second fence now protects these inputs across query waves. The isolation test uses 671 rows so some workers must process two blocks.

The initial global B1 comparison at 1d8ca2bc80e took .008 device h. At position 32768 the baseline took 132.72 µs and the variant with dense decode and vnclipu took 134.99 µs. The strict comparison reported 17 differing gated values out of 3072, max absolute difference 9.54e-7. The extended comparison includes each variant independently. It retains each exact assertion and reports any failures together after both prefix lengths. Isolation and fence estimate .10 h, actual .05 h plus queue time.

### Fenced wide attention

The 96-worker fixed-order check at b98136ade14 passed all eight comparisons bitwise against the original fixed path. Both visits also passed at unaligned start 32765 with 2039 valid rows. At start 32768 the global output had mean relative error .000566 and maximum .001097 against the FP32 reference. The probe took .027 device h, estimated .04 h.

| Start and rows | Local fixed, ms | Local resident and shared, ms | Global fixed, ms | Global resident and shared, ms |
|---|---:|---:|---:|---:|
| 0 + 4096 | 9.751 | 7.083 | 20.408 | 10.753 |
| 4096 + 2048 | 5.001 | 3.649 | 16.661 | 6.977 |
| 32768 + 2048 | 4.998 | 3.639 | 87.223 | 18.494 |

The 32768 global test used 17.60 million pack wall-clock ticks through softmax, 2.58 million through PV, and 3.18 million for the final reduction and output. Extrapolating the 4096 to 32768 slope gives about 426 ms for the final 2048-token global visit at 1M, compared with a 134 ms DRAM floor. This is a projection, pending hardware measurements at that length.

To reproduce the standalone probe, pass the following command to the serialized device runner.

```
python -m models.autoports.thinkingmachines_inkling_2_mini.tt.attention.check_prefill --long --dense --sfpu-exp --sfpu-cast --sfpu-shift --profile --wide --fixed --dynamic --poly-exp --low-wo --low-gate --fp16-kv --sfpu-accum --sfpu-masked --low-rel --precise-history --resident --shared-pages
```

The corresponding wide graph diagnostics are opt-in. Use `dynamic=True`, `exact=True`, `grouped=False` and these flags.

```
INKLING_FIXED_SPLITS INKLING_FP16_KV INKLING_POLY_EXP INK_DENSE_PAGES
INK_WIDE_SFEXP INK_WIDE_SFCAST INK_WIDE_SFSHIFT INK_WIDE_SFACCUM INK_WIDE_SFMASK
INK_RESIDENT_ATTN INK_SHARED_PAGES
INK_LOW_REL INK_PRECISE_HISTORY INKLING_LOW_WO INKLING_LOW_GATE
```

Resident scores need SFPU casting, shifting and accumulation. Shared reads need dynamic metadata. Static graph validation keeps the existing read schedule. Paired visits skip both options. The measured run used E6M9 history, unpaired FP16-A cache and two-term gate, relative profile and context. The graph integration estimate was .04 h and actual .02 h.

The b98140b7419 solo local probe took .013 device h against .02 h estimated. At 128 tokens the baseline, prefetch and prefetch plus `INK_HALF_RNE` timings were 37.25, 38.31 and 35.99 µs. At 32768 they were 41.74, 40.26 and 39.24 µs. Position 0 differed in one of 8960 prologue values. A CPU replay found exactly one halfway tie among Q values, rank 3 column 277, with FP32 bits 0x3e2f9000. The explicit conversion produced 87.75 after scaling, while the difference observed on hardware corresponds to 87.8125 despite `csrwi vxrm,1` in the disassembly. Keep this optional narrowing experiment out of the exact path.

### Fewer SFPU passes on old global pages

Two standalone options target the 17.2 thousand cycles per 128-key page implied by the measured 4096 to 32768 slope. `--row-softmax` requires `--fused-exp`. The SFPU keeps one peak for each four-row group and sums eight faces in the original order as each set of probabilities is encoded. Even and odd columns stay separate until the existing RVV horizontal sum. The `--twin-pv` option requires `--sfpu-accum`. It stages two prior FP32 tiles at a time, sharing a broadcast correction and an unpack setup across both. Neither option adds L1 buffers.

The `tt.attention.stages --timing` diagnostic uses one 512-row wave with 32768 preceding tokens from the long visit-5 fixture. It compares each change separately against the original fixed schedule, reports all exact differences and raises if any failed. Test `--tail` independently with the winning settings to measure the 8192-page loop. Repeated pages strongly favor `--stable-pv`, so omit that option from the tail timing.

| Attempt | Estimated h | Actual h | Result |
|---|---:|---:|---|
| Fused row softmax | 0.12 | 0.04 | Holding three extra constants overflowed LRegs with explicit RNE. Holding two passed all offline builds. The native conversion still fits three. |
| Two-tile PV updates and isolated timing | 0.10 | 0.04 | Offline unpack, math, RVV pack and DMA builds passed with both probability encodings. Device checks pending. |

### Isolating TRISC2 narrowing

`tt.attention.rounding` compares the two words from `store_context` against CPU BF16 high and residual values, once with explicit rounding and once with `INK_CONTEXT_RNE`. Each chip runs 72 tiles. The input covers all 65536 low words as well as signed ties and their immediate neighbors on every worker. There are 144 even high-word ties and 990 even residual ties per chip. The separate `--half` test compares `half_store` for both source register formats, with 148 Q and 146 KV even ties. Each mismatch report includes the original FP32 bits and the expected and observed 16-bit words.

A CPU counterfactual on the short visit-5 context and gate found that changing both BF16 casts to ties-up would affect 13 high words and 24193 low words of 1778688. On a high tie the residual can exactly restore the combined value. Residual ties still changed 24180 combined values with a relative norm of 5.58e-7. Comparing the individual words also tests the representation used by the two WO projections.

Estimate .06 h, actual .04 h for the diagnostic. CPU encoding round-trips and offline TRISC compilation passed. Hardware checks pending.

The optional `--wide-four` fold reuses each stripe's correction factor across four independent vectors. It uses the existing bias scratch after the last page. It requires `--sfpu-accum`. The resident-only `--wide-block-k` variant sends the four K steps of QK and PV to the row MOP together with `matmul_block_k`. Firmware retains its dynamic throttle control. Both participate in the isolated `stages --timing` probe. Estimate .08 h, actual .04 h. Offline compute and DMA builds passed. Strict CPU compilation found unused arguments in the conditional head-worker selector. Marking those arguments as potentially unused fixed the warning, and the full schedule test passed under `-Wall -Wextra -Werror`.

In `INK_PACK_PROMPTS` the writer skips each independent prompt's padded KV rows. The reader must clear the matching rows of both K and V before matmul because a zero probability times a stale NaN produces a NaN. The reader now uses each packed page's own endpoint. Estimate .03 h, actual .02 h. Offline DMA compilation passed in four configurations. A CPU check covered every face of every page index 0 through 15 and every valid length 1 through 128.

### Traversing a 1M cache on chip

The standalone probes accept `--physical-kv` with `probe --long-latency`, `probe --stream-latency` or `check_prefill --tail`. They allocate distinct addresses for all 8192 pages. A device-side copy replicates the immutable prefix page into 1 GiB of storage per chip before timing. The suffix and its predecessor retain their original page IDs so the raw convolution ring can stay compact. FP32 goldens still use the exact multiplicity of each distinct page value. Add `--tail-rows 128`, `512` or `2048` for prefill. The repeated contents still favor paths that skip a PV rescaling, so leave `--stable-pv` disabled.

The `--stream-latency` comparison targets one global decode token. Each stripe's first page retains the original RVV path for masking and relative bias. For its later pages `INK_STREAM_QK` holds the maximum in SFPU LReg7 across QK and PV matmuls. On each page it updates that maximum over 128 keys and writes probability words directly to the packer. Unused rows of the first tile return FP32 denominator terms and the new maximum to the RVV recurrence. This removes a full score round trip through L1. The DRAM floors for one TP shard at 512 GB/s are 65.8 µs for 257 pages and 2097.2 µs for 8192 pages.

The wide `--split-pages` diagnostic requires `--shared-pages`. Separate owners read K and V and send their half of the page to the other two workers. Semaphore 2 counts remote reservations. Semaphore 3 counts completed transfers. This halves the maximum bytes each source must inject on the NoC while keeping total traffic constant.

| Attempt | Estimated h | Actual h | Result |
|---|---:|---:|---|
| Separate K and V owners | .08 | .04 | DMA builds passed. A CPU simulation covered 273 asynchronous states across six epochs. |
| Stream B1 scores through SFPU | .15 | .07 | Offline unpack, math and pack builds passed for both DRAM layouts. |
| Allocate unique addresses for the full cache | .10 | .04 | DMA build passed. A CPU check matched 32 physical page permutations to the aliased fixture. |

### Initial stripes and read overlap

The `--fresh` switch extends resident row softmax to initial pages that need no prior peak, mass or accumulated value. It works on complete 32-row blocks contained in one 128-token page. Add `--bias-tiles` to include the most recent nine pages and local visits. Before the first page the pack RISC retile operation shifts each row of the profile by its absolute query offset. A guard of 128 values on each side supplies the causal mask and the local window. Global pages use zero bias left of the learned range. Output stripes 22 through 31 are available for staging until step 22. The final bias read occurs on step 8. No extra L1 allocation is needed.

The `probe --tagged-latency --physical-kv` diagnostic compares the normal B1 decode schedule against three read orders with overlapping DMA. On each NoC the first page keeps its original masking and relative handling. After that, reserve room for two 32 KiB slots, issue the next set of requests with a second transaction ID and wait on the first ID before publishing the current page. Alternate IDs until the final drain. Add `--stream-latency` for the combined SFPU and DMA experiment.

| Attempt | Estimated h | Actual h | Result |
|---|---:|---:|---|
| Two outstanding DMA pages | .10 | .04 | Eight offline DMA builds passed. A CPU simulation checked ordinary and burst tile orders, both rotation choices, 64 workers, either starting slot and every length from 2 to 256 pages per worker. |
| Initial and relative stripes | .15 | .08 | CPU simulation of the C++ retile matched 71,516,160 mask and bias positions. Offline unpack, math and RVV pack builds passed, including packed prompts and FP32 history. |

### Paired half precision control

Only use `INK_FLOAT_ATTN` or `float_attn=True` on paired visits. Narrow and wide calls sharing a cache must use the same encoding. The control requires the following settings in standalone probes and keeps SFPU exponentiation off.

```
--fixed --fp16-kv --paired --float-attn --precise-history --float-ring --low-rel --low-gate --low-wo --poly-exp
```

This uses the original paired allocation. Encode high and signed residuals using E5M10 on Q and probabilities, E5M9 on K and V. The four products accumulate in a single FP32 destination before release. Input scaling and subnormal cutoffs are the same as in the one-term scaled half format. Carry the complete FP32 gate through the two existing 16-bit transfers. RVV computes the softmax with a degree-eight exponential and corrects the low part of ln(2) in the residual. Both gate and convolution normalization remain FP32. The paired relative query and final two BF16 WO terms keep their existing format.

The independent `half_probe --rounded-rhs --blocks` diagnostic compares products with K equal to 8 and 32 against FP32 on exactly the uploaded values. It reports ordinary and transposed products for each of the four operand pairs. Original identity and subnormal checks still run.

| Attempt | Estimated h | Actual h | Result |
|---|---:|---:|---|
| Precision control and per-eight probe | .25 | .08 | Offline compute and DMA builds passed including RVV spill checks. CPU paired cache reconstruction had 1.56e-7 to 1.63e-7 relative error on short visits 0, 5 and 22. Dual BF16 output rounding alone contributed 2.44e-6 to 2.46e-6. Hardware measurements pending. |
| BF16 context narrowing, cf0381d4da4 | .01 | .003 | Every high and low word matched CPU BF16 on all four chips across 73,728 signed values each for the explicit conversion and `INK_CONTEXT_RNE`. |

Ordinary matrix products can lose precision inside each group of eight channels even when the source words are exact. The precision control splits the first product into eight planes. Each plane retains one of the eight K channels in every group. The resulting partial products accumulate directly into FP32. Relative projection uses the same schedule. The three smaller products keep the ordinary grouping. The `INK_UNSPLIT_QK` diagnostic restores ordinary grouping for all products. In decode, CB59 aliases the four FP32 output tiles at CB27. The last masked activation has retired before the corresponding PV tiles are packed. Wide prefill reserves 16 KiB separately.

`tt.attention.precision` runs the ordinary half GEMM checks, compares both attention products against FP32 on visits 0 and 5, and checks serial vs wide, B1 vs B16 and the shared first position. Any assertion failures are reported at the end so an ordinary GEMM discrepancy cannot hide later attention measurements. Estimate .12 h, actual .05 h. Offline TRISC, RVV spill and DMA checks passed.

On cf0381d4da4, `rounding --half` found exactly 148 Q and 146 K/V differences per chip for `INK_HALF_RNE`. Every even tie in the probe rounded away from zero. For example 0x3e2f9000 gave 0x557d instead of 0x557c. Explicit software rounding was exact. Keep the native half shortcut off. The separate `rounding --half --aligned` trial moves the significant bits to the same position as the passing BF16 instruction, then always uses a shift by 16.

`half_probe --rounded-rhs --blocks --planes --verify-aligned` measures the masked products against the original FP32 goldens and runs the aligned shift test. The ordinary half microprobe still uses its original random GEMM threshold.

| Attempt | Estimated h | Actual h | Result |
|---|---:|---:|---|
| Native half narrowing | .01 | .003 | Failed only the optional native tie cases on all four chips. |
| Combined schedule and accuracy check | .04 | .03 | Matched host projection GEMM shapes after CPU comparison found 1992 and 2004 differing FP32 words on visits 0 and 5 between GEMV and GEMM. |
| Aligned half shift and masked microprobe | .06 | .03 | CPU verified 520,077,312 integer shifts. Offline TRISC disassembly uses shift 16 for both operands. |

The a4228656915 hardware check ran for 27.5 s (.008 h vs .02 estimated). The ordinary unmasked GEMM failed the original threshold. Using the same rounded source words, four groups of random data gave relative errors of .000316 and .000323 for the two eight-channel products, comparable to .000316 and .000318 for 32 channels. All paired attention comparisons passed with eight planes. The aggregate test exited 1 for the unmasked GEMM alone.

| Visit | Gated mean at 128 | Gated mean at 125 + 47 | Gated mean at 512 | Ordinary BF16 pair at 512 | Gated B16 |
|---|---:|---:|---:|---:|---:|
| 0 | 3.005e-6 | 3.106e-6 | 3.022e-6 | 4.678e-4 | 3.109e-6 |
| 5 | 2.774e-6 | 2.856e-6 | 2.904e-6 | 4.041e-4 | 2.923e-6 |

Serial and wide matched exactly in all six cases. B1 and B16 matched at 0, 127, 128, 256 and 511 on both visits. The first row matched across all schedules.

CPU evaluation with the 579-row short goldens over 48 visits measured 3.11e-7 mean relative gated error from paired half Q, K, V and probabilities. Adding the paired BF16 relative query raised this to 8.07e-7. The two BF16 context terms raised the total to 2.59e-6 with p95 2.94e-6. The output terms alone caused 2.44e-6 mean. This estimate excludes hardware multiplication errors. Estimate .04 h, actual .02 h.

### Isolating QK and PV accumulation

The standalone `tt.attention.slope` test records the FP32 context before gating and WO rounding on the final 32 queries of 1 through 256 physical pages of the visit-5 long fixture. Its RVV control reconstructs the scaled values of both signed half terms and takes FP32 dot products directly. The 8-plane and RVV comparisons use the same encoded inputs. Switching one operation at a time isolates QK and PV errors against the common reference. Only the recorded path allocates a 16 KiB output buffer per worker. Estimate .20 h, actual .10 h for the direct-product kernels and capture. All four RVV variants passed offline compilation and spill checks.

The d21bd758d99 slope run passed on all 36 cases (.017 h vs .04 estimated). The table shows mean relative errors before gating, in parts per million, with the original Q15 position scale. For each product the contribution compares the eight-plane output with the same inputs and that product alone replaced by direct RVV. The first and last columns of data compare against the CPU FP32 fixture.

| Pages | Both eight-plane | PV contribution | QK contribution | Both direct |
|---:|---:|---:|---:|---:|
| 1 | 1.222 | .718 | .780 | .693 |
| 2 | 1.380 | .697 | .924 | .767 |
| 4 | 1.494 | .731 | 1.143 | .862 |
| 8 | 1.426 | .647 | 1.014 | .730 |
| 16 | 1.433 | .680 | 1.096 | .742 |
| 32 | 1.334 | .707 | .927 | .701 |
| 64 | 1.363 | .711 | .928 | .716 |
| 128 | 4.821 | .677 | .948 | 4.861 |
| 256 | 4.611 | .640 | 1.055 | 4.692 |

Product error stayed roughly constant as the number of pages grew. Error rose above 8192 tokens even with direct products. At that threshold long-context scaling starts. The standalone `precise_tau=True` option for prefill and `INK_PRECISE_TAU` for both kernels evaluate the log scale using Q28 atanh through degree 15. A C++ host sweep against FP64 on all 1,048,576 lengths gave maximum absolute error 6.145e-8, within one FP32 ulp. Estimate .04 h, actual .02 h.

### Profiling the paired control

The ce7f0611bd7 `half_probe --rounded-rhs --blocks --planes --verify-aligned` run passed (.003 h vs .01 estimated). The eight-plane high products gave relative errors of 6.18e-8 and 6.06e-8 at K=8, and 1.72e-7 and 1.71e-7 at K=32. Shifting half operands to align the rounding point with a BF16 conversion made the native hardware rounding match the explicit bit logic on all tested halfway cases.

Run `tt.attention.control_speed` through the job runner for paired comparisons on 512 rows starting at 32768, or add `--short` for 512 rows at zero. The long run also measures the position scaling change on the 64, 128 and 256-page suffixes. All other options must reproduce the original output exactly with the same scaling. Set `float_options` on the dense wide control path only. No options are enabled by default.

| Option | Change |
|---|---|
| cache | Expand high Q planes in CB58 once per query tile. Costs 64 KiB of L1. |
| store | Pack the first 32 PV products directly into CB24, provided the queries share a page. |
| aligned | Align to a 16-bit shift before rounding FP16 operands. |
| exp8 | Use the degree-eight polynomial on SFPU for all pages. |
| cast | Requires exp8. Store two signed probability words per FP32 slot and reduce mass on SFPU in the original order. |

The host cast check agreed on all 243,269,633 FP32 words from 2^-29 to 1 inclusive. Offline compute builds for separate and combined options cleared the RVV spill check. Estimate .15 h, actual .09 h for the wide variants, plus .08 h estimated and .03 h actual for the paired casts.

Use `tt.attention.control_speed --pipeline` to compare pipeline options individually with cached, aligned, directly packed activations. Add `exp8 cast` after `--pipeline` for SFPU probabilities. Traced comparisons use eight replays per measurement. The initial five-replay setting in 9133f0bb0e7 is incompatible with the trace helper. Use the updated script. Estimate .08 h, actual .05 h for the pipeline controls and traffic accounting.

| Option | Change |
|---|---|
| mop | Issue grouped K steps with a row MOP for both high planes and cross-products. |
| double | Pipeline the TRISC2 generation of PV planes with the previous matrix product. Costs 16 KiB. |
| rel | Cache the eight relative-query planes while projecting the relative bank, before caching Q. Requires cache. |
| ahead | Reuse KV input storage for cached planes and allocate another two-term V page. The reader may request both terms of the next page as soon as QK consumes K. Requires cache. |

The `work.costs` model now counts the requested representation. For 512 queries after 32768 tokens, the paired control requires 8,759,808 tile matmuls on the global visit (4.326 ms on 96 workers at 1.35 GHz) and 3,252,682,752 bytes of KV reads (6.382 ms at 512 GB/s including remaining traffic and profiling). The same 512 local queries have a 162 µs tiled FPU floor and 250 µs traffic floor. These idealized floors exclude overlap loss, pack, softmax and final reduction.

The 9133f0bb0e7 position-scale measurements completed before the timing script exited on its five-replay setting. Actual device time .007 h vs .04 estimated. Q28 lowered the 16K gated error from 6.429 to 2.983 ppm and 32K from 6.496 to 3.242 ppm. Error in the FP32 context before gating dropped from 4.821 to 1.539 ppm and 4.611 to 1.982 ppm respectively. There was no change at 8192. The 512-query baseline after the 32K prefix spent 39.22 of 58.48 million ticks computing probabilities.

For the paired control, `float_options` also accepts `tile`, `bias` and `fold`. The first keeps the four QK or PV results in destination registers until exponentiation or rescaling. It requires `cache`, `store` and `exp8`, and a full 32-query block contained in one 128-token page. Other queries use the existing masked path. The second requires `tile` and retiles the relative bias so the first nine pages also use that path. The last interleaves four independent output folds while retaining the original FMA order. Try `tt.attention.control_speed --tiles cast rel mop double ahead` to time each change. Estimate .12 h, actual .07 h for kernel development. Offline builds include the no-cast fallback and check TRISC2 vector spills.

The `tt.attention.check_tau` comparison injects identical CPU GEMV results at positions 8191, 8319, 16383, 32767 and 1048575 on the global visit. Each case uses repeated immutable prefix pages and a distinct live page per user. It compares all 16 decoded contexts against solo and wide exactly while retaining the QKV, history, profile and cache checks. Optional `--float-options` also compares the masked fallback with the original wide result. A CPU check compared the aligned tables for five lengths and one to seven unique suffix pages, including equality to the original 8192-entry map. Estimate .04 h, actual .03 h for this probe.

To share a device allocation, pass the same `--tiles` list to `tt.attention.check_tau` as to `control_speed`. Pass `--resumed --float-options ...` to compare two waves of queries at absolute start 32765 with 2039 live rows and 32768 with 2048 live rows. Each run uses a fresh page table, KV and raw history, and checks exact equality against the original paired control at the same position scale. The harness reports independent assertion failures before raising the full set at exit. Estimate .02 h, actual .01 h to combine the checks.

The 895c4e8b9bc run passed all 18 exact timing comparisons. Each row uses 512 queries starting at 32768, Q28 position scaling, 96 workers and a second group of output tiles for profile counters. Device time .039 h vs .05 estimated. The global visit's mean error against CPU FP32 was 3.420 ppm and the local visit's was 3.049 ppm.

| Wide control options | Global ms | Local ms |
|---|---:|---:|
| Original | 43.366 | 2.300 |
| cache | 38.059 | 2.136 |
| store | 43.273 | 2.262 |
| aligned | 42.548 | 2.253 |
| exp8 | 34.760 | 1.962 |
| cache store aligned | 37.217 | 2.106 |
| cache store aligned exp8 | 28.711 | 1.789 |
| cache store aligned exp8 cast | 17.660 | 1.396 |
| cache store aligned mop double rel ahead | 36.547 | 2.049 |
| cache store aligned exp8 cast mop double rel ahead | 16.968 | 1.348 |

In the final configuration the global softmax still used 11.57 million wall-clock ticks and PV took 6.87 million. The `control_speed --inner` experiment compares the paired tiled implementation with two ways to widen the plane expansion loop and one way to keep the row's exponentials and sums in SFPU registers. Set `merge32` or `merge64` to process 32 or 64 FP16 words per iteration. Each merge mask selects a pair of adjacent words and the final AND separates the halves. The `row` option requires `tile` and `cast`. The TRISC1 instruction words in the existing degree-five exponent and cast builds were identical before and after extracting the shared polynomial. The first eight-mask RVV implementation spilled one mask and was set aside before hardware tests. Four paired masks cleared the spill checks, including vector mask loads and stores. Estimate .08 h, actual .06 h for these experiments.

The first ecf3a420b14 run found a discrepancy in the optional wide schedule on single-row suffixes at and beyond 8192. Keep the accelerated options off until the cause and coverage are verified. `check_tau --isolate` now tests the 65-page suffix against each combination independently and performs B1 and B16 comparisons before checking options, so an option failure cannot prevent the comparison with the basic implementation.

For narrow decode use `tt.attention.decode_speed`. The `INK_HEAD_PLANES` variant splits only the three query rows in each matrix. The two live faces still use their original stride, and only those three rows are read by RVV. `INK_HEAD_VECTOR` instead generates the three rows of each face in one 24-word group. `INK_TYPED_PLANES` selects the grouped K steps. No additional CB is needed. The optional `--inner` sweep also runs the wide timing comparison. Estimate .10 h, actual .05 h. The first unrolled three-row implementation spilled two LMUL8 vectors. Retaining the two-iteration face loop cleared offline pack RVV spill checks both with and without profiling.

Paired wide timing with ecf3a420b14 completed in .048 h of a .08 h estimate. With 512 aligned rows from 32768 the original global and local cases took 43.37 and 2.300 ms. Caching, direct stores, aligned casts, degree-eight SFPU exp, paired word conversion, grouped K steps, double buffering, reuse for the relative operands and two V slots gave 16.94 and 1.340 ms. Adding tiled probabilities, bias tiling and four-way fold gave 13.77 and 1.082 ms. Both matched the original aligned contexts. The twelve options failed single-row suffixes and resumed chunks starting at 32765. These are not safe to enable yet.

Optional `tt.attention.decode_speed --tiny` compares each precision control against the original in a standalone program. `INK_TINY_HEADS` requires `INK_HEAD_PLANES` and `tiny_heads=True` in `attention_buffers`. It gives the query, probability and eight left-term masks 8×32 BF16 storage pages, and the score and product output 8×32 FP32 pages. The prologue, KV, relative bank and reduce stages use standard pages. QK and PV reconfigure the two operand formats independently. Only the left tile uses the small geometry. The program starts up directly on 18/21/24. Any integrated kernel would also have to reconfigure input and pack geometry on entering and leaving SDPA. This geometry cuts the theoretical matrix arithmetic by 4× relative to full tiles, with no change to KV traffic. The local estimate is .12 h for implementation and offline validation. Actual .05 h through four compute configurations and both DMA compiles, excluding queue time.

The 74228b32e23 precise-tau check found bitwise equality for B1, B16, ordinary wide and wide with the first nine optimizations at positions 8191, 8319, 16383, 32767 and 1048575. Relative error against CPU was 2.89–3.13 ppm at 8–32K, and 5.05 ppm on the repeated-page 1M suffix. This does not establish end-to-end trajectory accuracy.

The separate `cross` option requires `tile bias`. It keeps all queries tiled, including single-row tails and blocks that cross a page boundary. For a crossing block the older rows start at stripe 1, and their leading masked page drops out of the combine. Page 32 replaces the dummy contribution by clearing its mass and scale before updating stripe 0. The relative guard grows by 32 tokens, using a tenth temporary stripe for the extra page. The fully tiled implementation keeps the same allocation and skips the mixed fallback. Offline arithmetic checks over 1,892,352 visible query slots covered all offsets 0–127 and lengths 1–32 around both the relative window and the stripe rollover. Three TRISC2 configurations passed spill checks. Build estimate .10 h, actual .05 h. Use `check_tau --resumed --corners --float-options cache store aligned exp8 cast mop double rel ahead tile bias fold cross` to compare against the original schedule on suffixes, long chunks and short crossings.

The 74228b32e23 isolation completed in .052 device h against .08 estimated. All nine options together matched the original exactly on the two resumed cases in both visits, in addition to the single-row cases above. At 8319, adding `fold` alone or `tile` alone passed bitwise. Adding `tile bias` with or without `fold` failed with .961365 relative error. This is the partial fallback of the mixed bias program. Do not use the mixed bias schedule.

Optional `decode_speed --tiny --transfers --large` compares standalone paired page transfers including both B1 and B16, timing at 32K and the first token of the last page of the 1M table. The extended table has 8192 distinct page IDs. Each physical page holds a copy of the same immutable high and low prefix except for the live page. The payload floor is 131.072 µs at 32768 and 4.194 ms at 1048448. The test still requires exact agreement of all variants with the original. All additional optimizations remain diagnostic.

* `INK_HEAD_CACHE` uses `cache_heads=True, tiny_heads=True` and holds 40 small BF16 tiles in CB58, the eight masks for each of the four query tiles and the relative tile. This adds 20 KiB, available from the smaller query and product buffers.
* `INK_DENSE_HEADS` applies the direct max reduction and recomputes scaled scores on full pages with no relative term. The arithmetic order stays unchanged.
* `INK_BURST_PAIR` with `INK_BURST_KV` and `INK_TYPED_PLANES` fetches K and V in 4096-byte packets for both terms, using separate 2+2 grouped K steps to restore the V order. The current V page still receives the ordinary partial reads and zero fill.
* `INK_TAGGED_KV` on that path overlaps the two 32 KiB halves per NoC with alternating transaction IDs. `INK_ROTATE_KV` changes bank order. The two streams always publish high first.

Estimate .12 h for paired transfers and cache work, actual .08 h through six offline compute variants and the DMA builds.

### Signed correction bytes

Use `INK_BYTE_KV` on narrow kernels and `byte_kv=True` on wide or serial prefill, only with the existing paired precision control. For each physical page supply six [128,128] BF16 matrices. The first four are the usual opaque E5M9 high words, with K0, K1, V0 and V1 still in the same order. The last two store 64 signed-byte tiles, two consecutive tiles per physical BF16 tile. Within a correction tile the face order matches its high tile. Correction stores use aligned 16-byte writes. The raw history, page table and L1 sizes stay unchanged. An 8192-page visit now needs 1.5 GiB per chip for KV plus its raw history, saving 512 MiB. Use ordinary DMA for this mode. Do not enable `INK_BURST_PAIR` or `INK_TAGGED_KV`.

For a high word with biased exponent e, one signed unit is 2^(e-41) in unscaled KV coordinates. The encoder rounds the scaled FP32 error to nearest even, clips +128 to 127 and writes code 0 if the high part is zero. On read, each 1024-byte correction occupies the first half of an existing 2048-byte low tile. PACK traverses it backwards, constructs the scaled FP16 normal bits from e and the code, and flushes underflow to zero. A CB59 handoff protects the high word until PACK is done with its exponent. The usual paired GEMMs consume the reconstructed low tile.

`tt.attention.test_byte_kv` uses no device imports. Its 7936 code and exponent cases, host tiling, poisoned-page round trip and random errors passed. `tt.attention.check_bytes --timing` is a board test. It compares all cache words and contexts to a control that computes FP16 corrections directly from the signed codes during the write and uses a normal two-term read. Local, global, ragged batch, page crossings and the repeated-page suffix are separate cases. The first version is optional and unverified on the board. Estimate .25 h, actual .16 h through CPU and offline compile checks. Four narrow and three wide configurations passed including RVV spill checks.

The b5f804934fe hardware sweep took .052 h, estimated .08 h. B1 global at 32768 with full-sized operands took 553 µs originally and 431 µs with `INK_HEAD_PLANES INK_HEAD_VECTOR INK_TYPED_PLANES INK_HALF_RNE INK_ALIGNED_HALF_RNE`. Local 2048 took 93.2 and 67.2 µs. Both grouped cases matched bitwise. B1 using only `INK_HEAD_PLANES INK_TINY_HEADS` matched at both positions and gave 309 µs global. Its local trace measured 236 µs but the instrumented worker ended after 59 µs, so repeat before using this timing. The combination of all five flags plus `INK_TINY_HEADS` failed every comparison. Keep tiny out of integrated kernels. In the same run, adding row SFPU processing to the aligned wide schedule of twelve options preserved all bits. It reduced the 32768+512 time from 13.79 to 13.44 ms global and from 1.088 to 1.077 ms local. The two wider RVV plane loops did not further improve both cases.

The independent `half_probe --rounded-rhs --rhs-lsb` probe toggles the least significant bit of all 30720 signed normalized E5M9 words and compares QK and PV with identity or dense left operands, with and without high planes. Use `--rhs-lsb` on `check_tau` to share the allocation with suffix checks. CPU-only simulation on short visits 0, 1, 5, 6, 11, 17, 23 and 47 gave a mean relative context error of .258 ppm for the full paired cache, 1.362 ppm at eight signed correction bits, .748 ppm at nine and .454 ppm at ten. This comparison varies only K/V rounding, with all remaining stages at CPU FP32.

The `byte_speed` experiment compares ordinary expansion, `INK_WIDE_BYTES` on 32 lanes, and `INK_PIPE_BYTES` to overlap conversion with the high-plane products. On wide calls set `byte_options=("wide","pipe")`. In the absence of precomputed planes, expand four low tiles immediately after producing the corresponding high-plane masks. With a cached query the whole correction page can still overlap the QK matmul. For separate small-tile controls use `--narrow --small --plain`. The narrow measurement retains batch 16 and B1 checks. Total estimate .15 h, actual .10 h for the optional variants, CPU attribution, bit probe and offline builds.

An optional ninth correction bit uses exactly the same allocation. The unit becomes 2^(e-42) and the signed range becomes −256 to +255. The arithmetic right shift by one goes into the usual signed byte. Bit zero of the scaled high word stores the remaining bit. This requires hardware that drops the final bit of the RHS on both QK and PV products. Test that first with `check_tau --rhs-lsb`, then `check_bytes --ninth-bit --timing` and `byte_speed --ninth-bit`. Use `INK_NINTH_BIT` in addition to `INK_BYTE_KV` for decode, and `ninth_bit=True, byte_kv=True` for prefill. Keep the option consistent across every read and write of a particular KV allocation. The control compares raw high words with the debug output before stripping the payload bit for all numerical checks. CPU tests exhaust all 512 correction codes across biased exponents 0 to 30 and simulate a three-page noncontiguous table. Estimate .10 h, actual .09 h for implementation, CPU checks and offline builds.

The initial e57f541557a compact check stopped before dispatch. A ttnn shape permits indexing but has no slice operator. Convert its dimensions to a tuple before checking the last two. The same probe can now measure both correction precisions sequentially using `check_bytes --compare-bits --timing`. Estimate .02 h, actual .002 h for the failed run and .01 h for the host correction.

### Predictable residual exponents

To make the compact-cache reader cheaper, `INK_OFFSET_KV` (wide `offset_kv=True`) selects a different physical encoding at the same six matrices per page. It requires the compact cache or the expanded reference and optionally accepts the ninth bit. The writer chooses the first E5M9 magnitude at least as large as the input, then advances by one more unit. It skips the first word of a new exponent range if the advance would land there. In units of the **stored** high term, the residual then has magnitude in [1,2), even across a power of two. Its sign opposes the high term and its exponent is nine smaller. This leaves only eight or nine unsigned fraction bits to store. Tiny values where that exponent would be subnormal use a rounded high with no low term. The reader adds 23 modulo 64 to the six high bits to obtain the new sign and biased exponent, zeroes underflows and inserts the fraction using only integer RVV operations.

Test `check_bytes --offset-kv --compare-bits --timing` and `byte_speed --offset-kv --ninth-bit`. Keep the format fixed per allocation. CPU short-context measurements varying only the K/V representation yielded 1.366 ppm mean relative context error with eight fraction bits and .749 ppm with nine, close to the signed code. The CPU tests exercise both signs around rounding boundaries and powers of two, underflow and zero, and placement in a three-page cache. Narrow and wide compute compiled offline without vector spills. Estimate .13 h, actual .08 h for design, implementation and offline checks.

### Physical pages and cost bounds

Add `--physical` to `byte_speed` to include standalone paired attention with 8192 distinct page addresses. The prefixes repeat one read-only page's contents. B1 measures the first query on the final page and wide measures the final 512 queries, both against the expanded control. This exercises page addressing, real DRAM payload volume and scaling. It does not measure end-to-end model accuracy or the whole model's memory footprint.

The table gives idealized times in µs for the paired precision control at 1.35 GHz and 512 GB/s per chip. For decode use the critical physical stripe and the full-page read volume with relative vectors. For wide use all 96 workers at perfect balance and count the profile output. KV reads assume an independent read for each wide GQA head and one shared read per three decode heads. The bounds exclude synchronization, softmax, vector conversion and reduction tails.

| Query | FPU | DRAM expanded | DRAM compact |
|---|---:|---:|---:|
| B1 local at 2048 | 18.20 | 4.90 | 3.74 |
| B1 global at 32768 | 151.70 | 131.87 | 98.98 |
| B1 global at 1048448 | 4273.49 | 4194.59 | 3146.02 |
| Local 512 at 2048 | 162.32 | 250.15 | 194.34 |
| Global 512 at 32768 | 4325.83 | 6382.39 | 4793.66 |
| Global 512 at 1048064 | 136690.35 | 201325.17 | 151002.23 |

The decode count uses 352 tile products per 128-key page plus 32 for every page overlapping the learned bias. Python enumeration of the schedule agreed on each batch 1–16, both attention scopes, 11 absolute positions, including boundaries and the final page. This bound applies to 32-row operands. The 8-row option uses a different issue schedule. Estimate .07 h, actual .05 h for physical expansion, accounting, CPU sanity checks and offline compilation.

0a1c1d43ddc passed `check_tau --resumed --corners --float-options cache store aligned exp8 cast mop double rel ahead tile bias fold cross --rhs-lsb` in .023 h against .05 h estimated. Toggling the spare bit on all 30,720 signed finite normal E5M9 RHS words gave zero mismatches across identity and dense, ordinary and eight planes, QK and PV, and all four devices. The complete tiled control matched B1 and B16 at 8191, 8319, 16383, 32767 and 1048575. Its wide outputs matched the basic paired kernel at 0+1, 97+32, 127+2, 1151+31, 3967+32, 4095+32, 4193+32, 32765+2039 and 32768+2048 on both scopes. At 32768+2048 the global trace fell from 178.654 to 55.869 ms, and local from 8.695 to 3.908 ms.

The row MOP documented in `api/compute/matmul.h` requires both inputs to use full 32-row tiles. Keep `INK_TYPED_PLANES` off on tiny decode. This explains why the earlier combination was invalid.

The `control_speed --stages` probe compares three more options, each disabled by default. The `native` option aligns each probability magnitude to the SFPU's BF16 rounding point, recovers the rounded high for subtraction and rounds its residual via the same transform. The integer host simulation `probability_rounding` agreed with explicit rounding on all 234,881,025 FP32 words from 2^-28 through one. The `staged` option keeps SFPU's packed words until the corresponding high-plane masks start. PACK splits the two terms into the original probability buffer while also constructing the high-plane masks, and publishes both terms before the cross products. The `defer` option updates stripe statistics while the PV product retires. Both scheduling changes require `cross` and `cast`. Use `check_tau --stages` to share the timing run with resumed and single-row comparisons. Estimate .12 h, actual .08 h for implementation, CPU simulation, and offline compiler checks.

The 40ccc1a3e16 signed check matched all eight-bit global cache and output words at position 8319 on wide, B1 and B16, the mixed batch with an inactive user, 0+128, 125+47, and B1 at 32768. In this first non-overlapped implementation B1 at 32768 slowed from 351 to 1838 µs and the cold 128 from 426 to 569 µs. The run stopped at the wide timing measurement because the probe requested four trace repetitions. The trace harness requires a positive multiple of eight. All correction measurements now use at least eight replays. For one shared allocation covering signed eight, signed nine and offset nine with the wider pipelined reader, use `check_bytes --compare-bits --also-offset --streamed --timing --cross`. Estimate .08 h, actual .013 h for the interrupted measurement and .01 h for the probe changes.

### Temporary low terms during global prefill

Pass a separate `byte_workspace` to `prefill.run` on compact-cache calls. Allocate one BF16 TILE [1024,128,128] in DRAM (32 MiB per chip) and reuse it between serialized visits. Only dynamic global `cross` calls with complete 512-row worker waves and up to 16384 padded rows select the new path. Other compact calls still expand at each matmul.

The six physical KV planes never change format. For each 512-row wave, 96 workers collectively expand every key and value correction once per logical page, with 256-page windows starting from the newest visible page. Each worker contributes blocks of eight tiles. A barrier after the preceding reads protects scratch reuse and another releases all readers after every expanded write has completed. Each query head then consumes the original high and the temporary low using the same ordinary paired GEMM, softmax, stripe and reduction order. Traffic accounting includes reading the compact pages, writing the expanded correction planes and reading both full operands. The traffic bound at 32768+512 becomes 6.548 ms, compared with 6.382 ms for the expanded control.

Run `window_speed` for nine-bit offset controls, or add `--signed` and optionally `--eight`. The same workspace serves a cold 512, 32768+512, 32765+2039 and 32768+2048. Use `--physical` to add the final 512 queries of a 1M context on 8192 distinct addresses. The probe checks both cache and output against the full expanded terms. The DMA and TRISC kernels built offline for standalone and combined modes. Enumeration confirmed equal window counts across the wave for partial tails, aligned and crossing queries, and the maximum position. Estimate .14 h, actual .08 h through offline checks.

For `packed=True` the same optional workspace handles both independent cold prompts and ordinary absolute suffixes in one trace. The cold path has at most 16 logical pages and enters a single expansion round per wave. Each head still masks its page range and clears both the temporary low rows and original high rows after its own prompt end. The dynamic reader checks that a nonzero start mask describes a cold whole-page batch no larger than 2048 with bit zero set and no starts past the final page. A zero start mask selects ordinary absolute positions. Run `window_speed --packed --physical` to compare 16 independently padded requests with poisoned tails against a single 128-row reference and then perform all absolute suffix checks using the same option. Estimate .05 h, actual .03 h for adding packed handling and the isolated comparison.

The streamed mixed batch in f265ef4537f exposed a problem in the returned probe diagnostics. With the inactive slot at row 6, the debug comparison selected the first 15 rows, including the inactive user and missing live row 15. Only live rows had had metadata extracted from K/V high words. The resulting nine-bit debug difference was exactly one BF16 LSB at inactive user 6, despite the physical cache comparison passing. Compare the complete 16-row debug matrices, including inactive slots after metadata extraction, and return every live row via its actual index. Keep the exact comparison of live raw words before extraction, all expanded cache words, all live outputs and the zero and poison checks on inactive users. Use `window_speed --controls` to repeat the six short correction controls before the temporary workspace experiments. Estimate .03 h, actual .02 h for diagnosis and the probe changes.

The f265ef4537f standalone trace elapsed .061 h against .08 h estimated. All physical cache comparisons and all gated outputs passed. The four mixed-batch nine-bit diagnostic failures above still require another run. Here are the preliminary timings and context errors for the three formats, all compared with expanded low terms for the same rounding. Local B1 starts at 2048. Global B1 and both 512-query waves start at 32768.

| KV format | B1 global µs | B1 local µs | 512 global ms | 512 local ms | 512 global relative error ppm | 512 local relative error ppm |
|---|---:|---:|---:|---:|---:|---:|
| Expanded offset nine | 355 | 67 | 13.706 | 1.075 | 3.571 | 3.222 |
| Signed eight streamed | 1425 | 188.6 | 45.029 | 2.164 | 3.810 | 3.340 |
| Signed nine streamed | 2049 | 261.1 | 62.980 | 2.789 | 3.509 | 3.126 |
| Offset nine streamed | 653 | 100.4 | 22.575 | 1.385 | 3.571 | 3.222 |

### Dense page scheduling

Three further options are available only in the wide precision control. The `scaled` option bypasses the four scaling passes after the first 32 pages. Scale the row peak and each score in the row SFPU loop. Copy the sign from the raw score to preserve separate FP32 rounds at multiplication and subtraction. The `coeff` option holds the three exponential range reduction coefficients in programmable SFPU registers. Both require `row` and `cross`. The `keep` option requires `defer` and requests packer L1 accumulation only when all 32 rescale factors in the stripe are exactly one. It needs a separate bitwise comparison as L1 addition could differ from SFPU. Repeating a single page is likely to overestimate its benefit.

Add `--exp8 staged defer native` to `check_tau` to time combinations, optionally dropping one or two of those three terms. The fully combined and explicit conversion configurations passed offline compute and vector spill checks. Estimate .09 h, actual .05 h for implementation and offline checks. No hardware results yet.

The diagnostic option `clocks` requires `profile=True` and `defer`. Use `check_tau --exp8 staged defer native clocks` to measure all three compute RISCs over 512-query waves. Twelve counters total the time between software issue points in the tiled page loop. PACK collects them once per query block and stores them in columns 4–15 of the existing timing tile. No new buffers or counters are live outside these diagnostics. Hardware can continue earlier operations past an issue point, so use the different wait times to identify where overlapped work actually finishes. Build estimate .06 h, actual .04 h through ten offline compute configurations and vector spill checks.

The packed standalone call in 658106425c1 passed the comparator's explicit `float_ring` keyword to the operator, which already selects that format from the actual buffer. Select the declared operator arguments and verify the buffer dtype. A host-side binding check for all packed keywords passed without importing ttnn. Use `window_speed --packed --physical --sweep` to follow the window checks with the complete `control_speed --stages` sweep in the same allocation. Estimate .02 h, actual .02 h for the argument correction, binding check and shared probe mode.

658106425c1 passed 33 full comparisons of the expanded terms and compact cache, plus nine exact B1/B16 versus wide checks across all three formats. No mixed-batch inactive discrepancy remained. The operator argument stopped the separate packed call before launch. Estimate .08 device h, actual .028 h through the six controls.

4397da10af6 passed all 16 packed lengths and the four absolute suffix comparisons with the same packed option. At 32768+512, construction of the temporary low terms increased the expanded timing from 13.701 to 14.077 ms, compared with 22.575 ms streamed. DRAM utilization is 46.5% against a 6.548 ms bound, with 30.7% matrix utilization against the 4.326 ms bound. At 32768+2048, the expanded terms took 55.836 ms and temporary expansion took 57.796 ms. The device run stopped at .018 h against .10 h estimated because the separate physical suffix oracle requested missing relative projections. Rebuilding the needed 128+512 rows via the FP32 CPU layer reproduced Q, K, V, gate and context exactly at both 128 and 512 suffix rows, and host packing and the 8192-entry physical permutation passed for each chip. Estimate .03 h, actual .02 h for fixing and checking the fixture.

The 9fe21180ace follow-up was cancelled on the job lock before board acquisition. Inspection of the optional `defer` branch found a PACK-only call to the three-TRISC address exchange. Use the already exchanged base of the five probability and statistics tiles instead. All five tiles stay in the same reservation until the end of the value product.

With `ahead_pv`, wide PACK obtains the base probability address once and produces four groups of high planes without waiting for three more mailbox exchanges. The optional mode requires `cross cast double`. The two eight-tile groups alternate in CB59. Use `window_speed --packed --physical --sweep` for the original window comparisons followed by the stage experiments including this variant.

For the 8-row decode diagnostics, add `INK_PREFETCH_HEAD_PLANES` and set `prefetch_heads=True` in `attention_buffers`. This doubles the shared CB27/59 allocation from 4 to 8 KiB. It reduces mailbox exchanges during both QK and PV, except that a cached query retains its existing path. The separate `probe` allocator derives this switch from the flag. Build estimate .09 h, actual .06 h for the handshake changes and offline builds.

### Compact paired cache results

On a1a38dfb1d5, `window_speed --packed --physical --sweep` passed packed cold, 0+512, 32768+512, 32765+2039, 32768+2048 and 1048064+512 with exact equality for the cache and output. The physical suffix used 8192 distinct addresses. The 512-query suffix took 403.545 ms with full storage and 417.353 ms using a 32 MiB window and the six-plane cache. For temporary expansion this gives 49.5% of the ideal 512 GB/s DRAM rate and 32.8% of the 96-core matrix floor. Relative gated context error was 5.60 ppm mean and 11.90 ppm maximum against FP32. These timings use identical immutable prefix page contents.

With 512 chunks of 2048 rows, eight global visits and a linear latency model in key length, the latter measurement projects roughly 57 minutes for global attention over 1048576 prompt tokens. It excludes local attention, all other model stages and host dispatch. This estimate assumes the high precision schedule at every global visit.

The expanded sweep compared each variant against the original paired control. Times in ms cover 512 rows starting at 32768. The first 13 options through `cross` are common to the rows below. Only the `native` variants failed the exact check, with 17,057 different output elements globally and 29,803 locally out of 1,572,864 in each case. Do not use `native`. Device estimate .10 h, actual .057 h including the failing cases.

| Further wide options | Global | Local | Exact |
|---|---:|---:|---|
| None | 13.721 | 1.083 | yes |
| row | 13.460 | 1.069 | yes |
| row native | 13.245 | 1.084 | no |
| row staged | 13.589 | 1.100 | yes |
| row defer | 12.730 | 1.060 | yes |
| row staged defer | 12.864 | 1.054 | yes |
| row staged defer native | 12.652 | 1.081 | no |
| row ahead_pv | 12.802 | 1.048 | yes |
| row staged defer ahead_pv | 12.215 | 1.056 | yes |
| row staged defer native ahead_pv | 11.996 | 1.045 | no |

The difference between the `row` and `row staged` QK times is 1.73 ms. Moving this work under the PV loop does not recover that time. The `word4` and `word8` variants attempt to overlap several independent PACK vector loads before separating high and low fields. They process 64 FP32 words at a time using four 16-lane loads or two 32-lane loads. The `lane4` variant constructs the high-plane masks directly at 16-bit lane width with 32 words per iteration. Eight hoisted predicates and a 64-word version both generated vector stack spills. Keep only the 32-word version with a local lane selector. Test with `check_tau --words clocks`. These options require `ahead_pv` and the separate conversion path. Estimate .09 h, actual .09 h for design and offline checks of the four combinations.

A separate a1a38dfb1d5 probe confirmed bitwise agreement of B1, B16, ordinary wide and `row defer ahead_pv` at 8191, 8319, 16383, 32767 and 1048575. The first instrumented wave recorded 2,346,418 ticks on PACK splitting the two probability words and 4,560,939 ticks generating and issuing the value product. A name collision in the profile diagnostic then replaced the host handle of the convolution ring with the decoded clocks, interrupting verification. Keep those values under separate names and repeat the checks. Estimate .08 h, actual .013 h through the interruption and .01 h for the correction.

### Wide work in the projection loop

The 85d66a09af4 clock sweep tested the first 13 options through `cross` plus `row defer ahead_pv`. Each row below adds only the listed switches. Traces cover 32768+512 in ms, including clock capture. All speed cases used the same packed outputs as their ordinary control. A full page per query block requires 128 high tile products and 48 correction tile products for each of QK and PV. Across 96 workers the 4.326 ms FPU floor is below the expanded KV read floor of 6.382 ms. Adding `word8` alone sustained 54.9% of peak DRAM bandwidth.

| Extra options | Global | Local |
|---|---:|---:|
| None | 12.076 | 1.035 |
| scaled | 12.081 | 1.032 |
| coeff | 11.989 | 1.056 |
| scaled coeff | 11.988 | 1.040 |
| keep | 12.007 | 1.041 |
| scaled coeff keep | 11.959 | 1.034 |
| None, second trace | 12.091 | 1.029 |
| word4 | 11.710 | 1.052 |
| word8 | 11.633 | 1.016 |
| lane4 | 13.036 | 1.066 |
| merge64 | 12.066 | 1.053 |
| word4 lane4 | 12.646 | 1.051 |
| word8 lane4 | 12.560 | 1.081 |

On PACK the `word8` path reduced splitting time from 2,346,140 to about 1,733,000 ticks. The `lane4` mask changed the value product from 4.56 to 5.86 million ticks. The `coeff` change cut the MATH exponential stage from 3.00 to 2.87 million ticks. The `keep` path saved 46,000 MATH update ticks on the sampled worker. A CPU timing model found all 32 peaks unchanged for about 40% of page updates on layer 5, measured over all 24 heads of those 512 queries and the 23 stripes outside the relative horizon. Estimate .01 h, actual .004 h for the CPU sample.

The first 16 options also matched the expanded B1, B16, and wide controls for single-row suffixes ending at 8191, 8319, 16383, 32767 and 1048575. All nine resumed comparisons passed for global and local visits, including 127+2, 4095+32, 32765+2039 and 32768+2048. Use `check_tau --resumed --corners --float-options cache store aligned exp8 cast mop double rel ahead tile bias fold cross row defer ahead_pv --exp8 defer ahead_pv clocks --words clocks`. Estimate .08 h, actual .059 h of device time.

### Sparse value product

In the wide paired value product one high probability occupies one of eight planes. Clear those two eight-tile slots in CB59 once per launch. Every page writes 4096 live words separated by a stride of 1025 halfwords inside each group of eight, with no other writers to the zero positions. The old loop rewrote all 32768 words. This saves 56 KiB per worker per page if strided stores are efficient enough to offset the address calculation. Use `stride` for ordinary separation before masking and `staged stride` to fuse both operations. Both require `cache rel ahead_pv` and their existing prerequisites.

Test using `window_speed --packed --physical --stages row defer ahead_pv word8 --sparse --verify-stages` for standalone strided timings after the window checks. Only the final standalone profiles exercise the strided variants. A host simulation of 8192 successive tile updates matched dense masks exactly and the three-TRISC builds completed for strided, fused, and combined window modes with no vector stack spill. Estimate .08 h, actual .058 h for design, implementation, and host checks.

The `three` experiment frees three quarters of the split loop. Once SFPU has read each band's old peak from DST5 it can use the same space for the first low tile. The next two low tiles use DST6 and DST7. Emit the first three pairs through lossless BF16 packing, retain the last pair in a single FP32 tile, and apply the regular splitting routine to just those 1024 words. Test in the same `--sparse` job. Add `--verify-stages` to the window checks to require equality of every cached word and output against the 13-option expanded schedule as well as the matching compact configuration. Estimate .04 h, actual .022 h for the direct packing implementation, test plumbing and offline builds.

The cdbda1243d0 window check passed all 16 packed lengths, three full 512-row cases including the 8192-page suffix, 32765+2039, and 32768+2048. It used `row defer ahead_pv word8` after the 13 original options through `cross`. Every suffix retained all cache and output words versus both the 13-option expanded schedule and the matched compact control. Traces below are in ms. The 1M fixture expands a repeated immutable prefix into distinct physical addresses. Its final compact wave sustained 59.0% of peak DRAM bandwidth and 39.0% of the FPU rate across 96 workers including the correction products. At this slope, global attention across eight visits would take roughly 48 minutes for 1M prompt tokens. This extrapolation excludes other layers, host work and serving.

| Start + rows | 13 options expanded | 17 options expanded | 17 options compact |
|---|---:|---:|---:|
| 0 + 512 | 0.778 | 0.754 | 0.795 |
| 32768 + 512 | 13.713 | 11.621 | 12.010 |
| 32768 + 2048 | 55.853 | 47.269 | 49.155 |
| 1048064 + 512 | 403.599 | 337.912 | 350.359 |

The standalone checks all matched the original expanded paired control. At 32768+512 with page clocks enabled the 17 options took 11.632 ms global and 1.018 ms local. Adding `stride` slowed those to 12.368 and 1.047 ms. Replacing `word8` with `staged stride` gave 12.208 and 1.033 ms. Adding `three` to the 17 options gave 10.903 and 0.991 ms. On the instrumented global worker 1.73 million PACK ticks for splitting became 0.45 million at the expense of 0.22 million extra MATH ticks. Device estimate .07 h, actual .043 h.

### Hardware high-plane masks

The tiled prefill path holds the high probability words in DST0 through DST2 while packing them into the ordinary probability queue. With `three edge`, apply the packer's column mask 0x0101 shifted by 0 to 7 before issuing each additional set of three tiles. Reset the mask to 0xFFFF before packing the remaining FP32 tiles. The 24 masked tiles and eight unused slots form one 32-tile reservation. CB27 uses the 128 KiB of CB7 after the learned bias has been tiled and the last RVV read fenced. No other allocation changes. The final eight masks still use CB59 and the regular conversion path.

Adding `edge4` generates all 32 masked tiles with the packer. The fourth tile has to carry both high and low words in 32 bits while allowing BF16 packing to extract its high word exactly. Store a 15-bit low field with sign in bit 14. Corrections have magnitude at most 4 after scaling, or 0x4400 in binary16. Move magnitudes 0x4000 through 0x4400 into codes 1 through 0x401. Those magnitudes can occur only with a large high word. At high values of at least 2048 (0x6800), a nonzero correction is at least one FP32 step of 2^-13. Its ordinary binary16 magnitude is at least 0x0800. This leaves the chosen codes free. Decode the upper magnitudes only when both conditions match. The stored fields preserve both signed zeros.

The CPU script `python tt/attention/probability_words.py` from the model directory checks the full range from 2^-28 to 1, inclusive. All 234,881,025 FP32 inputs preserved both halves and kept the residual below a BF16 rounding carry. A separate scalar C++ check reproduced the same result. A host test validated the 8192 mask tiles of 256 synthetic pages. The three- and four-tile builds passed offline checks for all three TRISCs with ordinary storage, compact words and the expanded window. No RVV spills appeared. Estimate .12 h, actual .116 h for design, implementation and tests. A first invocation of the pure array check using the repository test runner also loaded ttnn during automatic setup. It requested no device fixture. The standalone script has no such setup.

On 140a5929732 the exact checks passed for all eight variant/visit pairs at 32768+512. Adding `three edge edge4` to `row defer ahead_pv word8` passed all 18 resumed global and local cases and all five B1, B16 and wide single-row checks. Use `check_tau --resumed --corners --float-options cache store aligned exp8 cast mop double rel ahead tile bias fold cross row defer ahead_pv word8 three edge edge4 --edge clocks`. Device estimate .06 h, actual .036 h. Independent compact cache checks are still needed.

| Added options | Global ms | Local ms |
|---|---:|---:|
| None | 11.613 | 1.009 |
| three | 10.868 | .982 |
| three edge | 11.443 | .956 |
| three edge edge4 | 9.501 | .946 |

All four masks on the packer were faster than three. On the global worker the measured PACK time inside PV fell from 4.56 million ticks to 46 thousand, and the split took .945 million ticks. The MATH path now spends 3.36 million ticks in the exponential and 1.84 million in the update. Some waiting occurs in the previous-stage timer. The traffic floor at this shape is 6.382 ms.

### Local windows and full-width waves

The cdbda1243d0 32768+512 local trace measured 1.343 million PACK ticks. Cache preparation, waiting for the input and output combination took 166,445, 144,641 and 258,908 ticks respectively. Together these account for 42.4% on that worker. The following independent wide options target those stages, keeping the two-term operands and reduction order.

* `early_gate` evaluates four rows of sigmoid gates while MATH completes each softmax. Remaining rows after the last visible page follow the original path.
* `mass` stores one peak and denominator per row consecutively for each stripe. Each vector lane then follows its own ordered stripe reduction. The rotated stripe at a page crossing is put back before this reduction. Tail entries receive their sink and zero mass.
* `early_query` starts reading queries and the profile table before publication of the last cache writes. The first actual KV request still waits for every writer.
* `cache_rows` arranges computed K/V words in face order for multirow DMA. End transfers at the next face or the first padded position. The separate three-row convolution history remains in the original layout.
* `cache_triples` divides a 32-row tile into six tasks per K/V head for short prompts up to 128 rows. For lengths ending in the final 64 rows of each 256-row group it uses three tasks, producing groups of 10, 11 and 11. Other lengths retain the previous groups of eight. All group boundaries respect the 128-row packed segments.

Host enumeration verified stripe indexing and neutral denominators on 13,824 block shapes, transfer addresses on 39,424 cases across compact and expanded formats, and cache task counts for all widths from 1 through 16384. Offline reader, writer and three-TRISC builds covered ordinary, compact and scratch configurations. No RVV spills appeared. Estimate .17 h, actual .15 h including the independent host checks. Add `--finish` to the standalone controls with the selected float options to compare each phase against the original control. The same switch on `window_speed` runs these timings after packed and physical checks.

### Prompt time and traffic for mixed cache schedules

Run `python -m tt.attention.context_cost` from the model directory. These projections cover 2048-row TP4 chunks on one stream. They exclude host dispatch, serving, queueing and first-time compilation. All TB figures use decimal units, per chip. K/V reads include compact expansion and its scratch reads. The DRAM bound uses 512 GB/s, includes scratch writes and the other attention traffic and assumes one reader per three late query heads. The FPU bound counts all tiled products in the active schedule on 96 workers at 1.35 GHz. Each layer's lower bound is the larger of these two times. The table sums them over serialized visits. Marker, synchronization, NoC, SFPU and RVV time can all raise the observed time above this floor.

| Schedule | Expanded global | Compact global | Late global | Expanded local | Compact local | Late local |
|---|---:|---:|---:|---:|---:|---:|
| mixed12 | 2 | 4 | 2 | 10 | 20 | 10 |
| mixed18 | 3 | 2 | 3 | 15 | 10 | 15 |

The first two columns below come from `python -m tools.bank_report .local/1ba3bf043c-*.log --length 32768`. Each global mean averages 16 full chunks from the 32K mixed12 trace. Each local mean also averages five visits per bank. The physical suffixes read 8192 distinct pages with repeated immutable prefix contents. They are isolated stage measurements on 512 rows from cdbda1243d0 (WORD8) and a39e15b78f (resident). In particular, the shared unpaired suffix reads 17.177 GB per chip versus 51.530 GB for the independent reader. The corresponding outputs passed the exact comparison. The resident checks on 7890db3d4f took 18.307 ms per 32768+2048 global call and 3.486 ms locally.

| Storage | Local 2048 ms | Global 2048 ms | Global 1048064+512 ms |
|---|---:|---:|---:|
| Expanded | 3.589018 | 24.354020 | 337.911976 |
| Compact with 32 MiB global workspace | 4.922224 | 25.058444 | 350.358636 |
| Late resident | 3.456548 | 11.141450 | 105.417162 |

Interpolate global time as a linear function of the chunk midpoint. Use four times the physical suffix as the second anchor, since one 2048-row chunk has four 512-row waves. Hold local times constant. Hold all costs outside attention at 1299.037986 ms per chunk to isolate schedule differences. This includes 362.065397 ms of unassigned time over the full trace. In the 32K replay, attention took 5441.997722 ms out of 26226.605500 ms, so that row is a calibration point. The 4K replay measured 3.024 s. The longest integrated run used here is 32K.

| Schedule | Tokens | KV TB | DRAM s | FPU s | Floor s | Attention s | Prompt s | Last 2K s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mixed12 | 4096 | 0.032 | 0.073 | 0.050 | 0.073 | 0.431 | 3.029 | 1.523 |
| mixed12 | 32768 | 0.852 | 1.760 | 1.170 | 1.760 | 5.442 | 26.227 | 1.773 |
| mixed12 | 131072 | 11.330 | 22.612 | 14.835 | 22.612 | 49.146 | 132.284 | 2.628 |
| mixed12 | 262144 | 43.761 | 86.706 | 56.716 | 86.706 | 171.300 | 337.576 | 3.769 |
| mixed12 | 524288 | 171.912 | 339.321 | 221.607 | 339.321 | 634.630 | 967.184 | 6.051 |
| mixed12 | 1048576 | 681.376 | 1342.259 | 875.897 | 1342.259 | 2437.384 | 3102.491 | 10.614 |
| mixed18 | 4096 | 0.029 | 0.068 | 0.042 | 0.068 | 0.402 | 3.000 | 1.508 |
| mixed18 | 32768 | 0.751 | 1.558 | 0.998 | 1.558 | 4.984 | 25.769 | 1.729 |
| mixed18 | 131072 | 9.854 | 19.661 | 12.654 | 19.661 | 44.221 | 127.359 | 2.488 |
| mixed18 | 262144 | 37.956 | 75.099 | 48.377 | 75.099 | 153.199 | 319.475 | 3.500 |
| mixed18 | 524288 | 148.895 | 293.289 | 189.021 | 293.289 | 565.427 | 897.980 | 5.523 |
| mixed18 | 1048576 | 589.713 | 1158.926 | 747.095 | 1158.926 | 2166.971 | 2832.078 | 9.571 |

The 1M estimate is 51.71 minutes for mixed12 and 47.20 minutes for mixed18. `--base-ms 1211.074349` models one additional late bank at 95.286 ms in place of a 183.249 ms middle bank, decreasing mixed18 by about 45 s at 1M. This sensitivity test assumes equal non-attention costs within each bank type. Total prefill times can change with routing, model schedule, host overhead and trace widths. Model estimate .10 h, actual .08 h including replay analysis.

### Delayed value updates

In 140a5929732, global accumulation of each new PV product into a previous FP32 stripe occupied 1.840 million of 11.414 million MATH ticks at 32768+512. The opt-in `vector_update` routes the four new FP32 tiles to the idle CB18 after the first 32 pages. PACK combines them in RVV during the next score pass. The final update runs before stripe reduction. Only the scale and the existing four-tile buffer remain live across the page boundary. This requires `defer cross store` and excludes `keep`. With `check_tau --update`, each visit tests the ordinary, unchanged-scale and vector update options with and without `coeff`. Use `--resumed --corners` to retain suffix checks. A host check validated all 4096 tile offsets and all 8192 stopping points of the delayed schedule. Offline builds passed for ordinary, compact and scratch storage on all three TRISCs without RVV spills. Hardware still needs to confirm exact FP32 arithmetic. Estimate .10 h, actual .07 h.

### Sliding compact windows

For compact local attention in mixed12 the 1ba3bf043c profile measured 4.922 ms per 2048, compared with 3.589 ms in expanded layers. Matching that cost would save 26.7 ms per 2048 across the 20 compact local visits. The new `once` option extends the same 32 MiB workspace to local calls with a whole number of 512-row waves. Its first wave expands only the union of the visible local pages. Subsequent waves read that same expansion. All 96 workers enter the first round, even for short tails. With this option, global calls ending at or before 32768 also need only one expansion. Longer global calls retain the window queue and publication fences on each wave.

This trades some additional DRAM traffic for fewer vector conversions. Local attention at 32768+2048 would read 457.70 MB in place of 339.74 MB per chip, increasing the traffic bound from 776 to 1013 µs. A global visit ending exactly at 32768 would read 12557.75 MB instead of 12708.74 MB and save 492 µs of DRAM time including writes. All figures exclude profile output.

A standalone C++ host check covered 851,968 scheduling cases, including every combination of packed starts across sixteen pages, 512–16384 row capacities, all valid tail sizes and every starting offset around the 32K and 1M boundaries. The maximum local span was 137 pages. The checks included both reader and writer schedules, modulo addressing and reservation count. Offline reader, writer and three-TRISC builds passed for the original and single-expansion modes, including the vector update path. Estimate .10 h, actual .07 h. To enable the additional comparisons in `window_speed`, pass `--sliding --packed --verify-stages` and include `once` in `--stages`.

At 1622569a969 the original TILED control, the expanded control and the compact call all matched bitwise. The sixteen packed prompts ranged from 1 to 128 tokens and left unwritten rows poisoned. All five solo cases passed, including 32765+2039. Use `window_speed --packed --physical --finish --verify-stages --stages row defer ahead_pv word8 three edge edge4 mass early_gate early_query cache_rows cache_triples`. The first section took .033 device h against .05 h estimated, excluding the subsequent isolated stage trials.

| Global start and rows | Original TILED ms | Expanded ms | Compact ms |
|---|---:|---:|---:|
| 0+512 | .779 | .619 | .699 |
| 32768+512 | 13.718 | 9.494 | 9.693 |
| 32768+2048 | 55.841 | 38.363 | 39.667 |
| 1048064+512 | 403.456 | 284.878 | 294.087 |

The suffix reads from 8192 physical pages. At this shape the expanded and compact traffic floors were 201.325 ms and 206.568 ms. This gives 70.7% and 70.2% of the assumed DRAM rate, respectively. Both use 184,531,968 tiled HiFi4 cycles at perfect balance, or 136.690 ms. The maximum relative gated context error was 11.90 ppm against the repeated-prefix FP32 fixture.

### Reading the paired operands once per three query heads

The optional `share` stage groups each triple of adjacent GQA heads. One reader gets K and V for the triple, then publishes the same tiles to its two peers. With a workspace, keep semaphore 2 for expansion and place reader credits on 3. The extra workspace address precedes the peer list. The last expansion round can leave a different number of 16-tile reservations on each reader. Workers missing the last reservation advance the K queue once without issuing any read or consuming any data. The next actual page then has the same L1 offset at all three peers. No change in cache format, precision, or allocated circular buffers.

Run `python -m tt.attention.context_cost --share` for the projected K/V traffic and attention bounds, including `once` on compact sliding and short global calls. At 1M, mixed12 drops from 681.38 to 255.68 TB read per chip and mixed18 from 589.71 to 234.56 TB. Their lower bounds would be 920.31 and 813.71 s. These estimates omit NoC contention and reservation latency. Actual speed still needs a device trial.

A host check exercised 851,968 scheduling cases and verified the same page range on every peer. For all 1–256 page counts, the K queue consumed an equal number of slots per reader and exactly eight real tasks per logical page. Offline checks covered DMA, all three compute cores, the direct and expanded forms and 12 Python call signatures. No RVV spills appeared. Estimate .14 h, actual .10 h. In `window_speed`, `--resumed` runs all single-row and resumed corner cases and `--update` includes the six clocked update variants for each visit. The combinations share one device allocation.

### Graph selectors for the paired trials

After `INK_WIDE_FLOAT_WORD8`, enable individual stages with the `INK_WIDE_FLOAT_` prefix. The probability paths form a chain of `THREE`, then `EDGE`, then `EDGE4`. Select `MASS`, `EARLY_GATE`, `EARLY_QUERY` and `CACHE_ROWS` independently. `ONCE` needs `INK_BYTE_WINDOW` and stays on compact visits only. `VECTOR_UPDATE` and `SHARE` are separate experiments. Use dynamic prefill for shared reads. None of these selectors changes the cache geometry or applies to unpaired visits. The mixed12 host cases cover both boundaries with the switches alone and in combination. Estimate .04 h, actual .03 h for the selectors and tests.

At 1622569a969 all 18 isolated trials matched the original. The 32768+512 wave with `three edge edge4` cost 9.514 ms global and .941 ms local. Adding `mass early_gate early_query cache_rows` reduced this to 9.313 and .773 ms. Adding `cache_triples` increased it to 9.489 and .805 ms. Adding `coeff keep` on top took 10.875 and .823 ms. Stage isolation took .028 device h against .05 h estimated.

### Independent and shared reader measurements

At 48fd816b242 use `window_speed --packed --physical --verify-stages --resumed --sliding --update --stages row defer ahead_pv word8 three edge edge4 mass early_gate early_query cache_rows once vector_update`. The independent readers passed all 12 timing cases, 5 B1 and B16 position comparisons, 18 resumed global and local cases and both poisoned packed fixtures. All four sliding and seven global calls matched TILED and compact storage bitwise, including both 32765+2039 resumptions. Estimate .13 device h, actual .088 h.

| Added to the seven stages and once | Global ms | Local ms |
|---|---:|---:|
| None | 9.375 | .812 |
| keep | 9.450 | .790 |
| vector_update | 9.220 | .779 |
| coeff | 9.228 | .775 |
| coeff keep | 10.346 | .774 |
| coeff vector_update | 10.690 | .799 |

Each timing covers 32768+512 with clock capture. In the vector case, the MATH update fell from 1.839 million to 66 thousand ticks. Waiting on other processors limited the improvement. The full 1M suffix took 308.997 ms expanded and 297.664 ms compact, compared with 284.878 and 294.087 ms at 1622569a969. The local case never reaches 32 pages and therefore never uses a delayed vector update. The expanded local case took 2.841 ms and the compact local case 3.002 ms for 32768+2048. Compact storage benefited from expanding the low term just once.

| Visit and interval | TILED ms | Expanded ms | Compact ms |
|---|---:|---:|---:|
| Local 0+512 | .751 | .557 | .620 |
| Local 0+2048 | 3.860 | 2.846 | 2.933 |
| Local 32768+2048 | 3.902 | 2.841 | 3.002 |
| Global 0+512 | .780 | .585 | .650 |
| Global 0+2048 | 4.834 | 3.480 | 3.570 |
| Global 30720+2048 | 52.673 | 36.122 | 38.188 |
| Global 32768+512 | 13.702 | 9.167 | 9.492 |
| Global 32768+2048 | 55.816 | 39.154 | 39.438 |
| Global 1048064+512 | 403.509 | 308.997 | 297.664 |

With `python -m tt.attention.context_cost --edge4`, use the isolated 32768+2048 local measurements above and the 32768+2048 and 1048064+512 global measurements from 1622569a969. Keep the same late resident timing and 1299.038 ms outside attention. This composite projection estimates 2737.56 s for mixed12 and 2536.33 s for mixed18 at 1M. These are planning scenarios combining two diagnostics. Neither is a measured full-prompt latency. Model update estimate .03 h, actual .02 h.

### Shared paired results

On 48fd816b242 run `window_speed --packed --physical --verify-stages --resumed --sliding --stages row defer ahead_pv word8 three edge edge4 mass early_gate early_query cache_rows once share`. All five single-row checks, 18 resumed comparisons, both poisoned packed prompts with 16 independent lengths and all 11 compact cases passed bitwise. The suffix used 8192 physical pages with repeated immutable prefix contents. Estimate .10 device h, actual .065 h.

| Visit and interval | TILED ms | Shared expanded ms | Shared compact ms |
|---|---:|---:|---:|
| Local 0+512 | .745 | .562 | .593 |
| Local 0+2048 | 3.854 | 2.789 | 2.866 |
| Local 32768+2048 | 3.886 | 2.810 | 2.962 |
| Global 0+512 | .782 | .583 | .604 |
| Global 0+2048 | 4.818 | 3.447 | 3.494 |
| Global 30720+2048 | 52.658 | 35.388 | 35.649 |
| Global 32768+512 | 13.711 | 9.137 | 9.440 |
| Global 32768+2048 | 55.831 | 37.492 | 38.863 |
| Global 1048064+512 | 403.488 | 276.968 | 281.203 |

At the 1M endpoint the expected reads were 34.353 and 35.964 GB per chip, giving traffic bounds of 67.132 and 72.374 ms including other reads and writes. The tiled matrix floor of 136.690 ms represents 49.4% and 48.6% of the observed times. Sharing reduces redundant reads but still incurs NoC transfers, receiver synchronization, softmax, activation encoding and stripe updates. The measured global endpoint times are 2.8% and 4.4% below the corresponding values from 1622569a969. The two runs also differ in cache task granularity. The shared run uses the standard eight-row tasks.

The graph-level equivalent after `INK_WIDE_FLOAT_WORD8` is below. Use dynamic prefill with `INK_BYTE_WINDOW` for the compact visits.

```text
INK_WIDE_FLOAT_THREE INK_WIDE_FLOAT_EDGE INK_WIDE_FLOAT_EDGE4
INK_WIDE_FLOAT_MASS INK_WIDE_FLOAT_EARLY_GATE INK_WIDE_FLOAT_EARLY_QUERY
INK_WIDE_FLOAT_CACHE_ROWS INK_WIDE_FLOAT_ONCE INK_WIDE_FLOAT_SHARE
```

For projections run `python -m tt.attention.context_cost --edge4 --share`. This applies the same linear model as above with the shared 32768+2048 and 1048064+512 measurements. It keeps the resident late costs and 1299.038 ms outside attention. Validation covered 36 modeled rows across schedules and stage choices. These timings estimate model prefill only. Estimate .03 h for the modeling check and notes, actual .02 h.

| Schedule | Tokens | KV TB | DRAM s | FPU s | Floor s | Attention s | Prompt s | Last 2K s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mixed12 | 4096 | 0.013 | 0.037 | 0.050 | 0.055 | 0.321 | 2.919 | 1.467 |
| mixed12 | 32768 | 0.328 | 0.731 | 1.170 | 1.247 | 4.214 | 24.998 | 1.673 |
| mixed12 | 131072 | 4.295 | 8.872 | 14.835 | 15.651 | 39.464 | 122.603 | 2.379 |
| mixed12 | 262144 | 16.498 | 33.469 | 56.716 | 59.702 | 139.221 | 305.498 | 3.321 |
| mixed12 | 524288 | 64.614 | 129.780 | 221.607 | 232.989 | 519.608 | 852.162 | 5.206 |
| mixed12 | 1048576 | 255.678 | 510.873 | 875.897 | 920.305 | 2003.885 | 2668.992 | 8.974 |
| mixed18 | 4096 | 0.012 | 0.035 | 0.042 | 0.050 | 0.323 | 2.921 | 1.467 |
| mixed18 | 32768 | 0.303 | 0.680 | 0.998 | 1.114 | 4.078 | 24.863 | 1.654 |
| mixed18 | 131072 | 3.943 | 8.116 | 12.654 | 13.878 | 36.758 | 119.896 | 2.293 |
| mixed18 | 262144 | 15.139 | 30.538 | 48.377 | 52.856 | 128.036 | 294.313 | 3.145 |
| mixed18 | 524288 | 59.281 | 118.274 | 189.021 | 206.094 | 474.157 | 806.710 | 4.848 |
| mixed18 | 1048576 | 234.564 | 465.303 | 747.095 | 813.707 | 1820.650 | 2485.758 | 8.256 |
