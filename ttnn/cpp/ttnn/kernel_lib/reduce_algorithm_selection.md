# Choosing a `compute_kernel_lib::reduce()` algorithm

`reduce()` has two datapaths, selected with the `algorithm` template parameter (`ReduceAlgorithm` in
`reduce_types.hpp`). The default is `Native`, which is what every existing call site uses. Nothing selects
`TileSum` automatically: the kernel author picks it, and configures the dataflow kernel that produces the
auxiliary tiles to match.

| Algorithm | How it reduces | Supports |
|---|---|---|
| `Native` (default) | `reduce_tile` per input tile (the FPU matmul-with-ones / GMPOOL datapath), or the SFPU fold for Int32, UInt32, bf16 MIN and Accurate fp32 | every pool type, reduce dim, input policy and data format |
| `TileSum` | pairwise `add_tiles` of the reduce-dim tiles into one DEST register per output, then one within-tile collapse on the SFPU and one multiply by `scale_bits` | float SUM/AVG only; see [Restrictions](#tilesum-restrictions) |

`Native` pays the reduce datapath once per input tile. `TileSum` pays a cheap add per input tile plus a fixed
SFPU finalization per output tile, so it wins once enough tiles are reduced into each output. Its cost does not
depend on math fidelity, while `Native` gets slower with every fidelity step.

The runnable example is `tests/ttnn/unit_tests/kernel_lib/reduce/test_reduce_algorithm_example.py` with the
`example_reduce_{reader,compute,writer}.cpp` kernels next to it.

## Decision procedure

1. Use `Native` unless all of these hold; otherwise `TileSum` cannot express the reduction:
   - the pool type is SUM or AVG (MAX and MIN are not additive);
   - the input is a float format, and Float32 input uses `ReduceFp32Mode::Fast` (Int32, UInt32 and Accurate
     Float32 run on the SFPU path, which only `Native` implements);
   - `ReduceWithinTile::Collapse` input uses 32x32 tiles;
   - `REDUCE_SCALAR` has no partial edge (neither algorithm masks a 2-D partial corner; pad with zeros instead);
   - a streamed (`WaitAndPopPerTile`) input CB holds at least two tiles, and a streamed `REDUCE_COL` passes
     `output_group = 1`.
2. Count the reduced tiles per output tile, `R`: `Wt` for `REDUCE_ROW`, `Ht` for `REDUCE_COL`, `Ht * Wt` for
   `REDUCE_SCALAR`. For a reduction split across accumulated `reduce()` calls, sum `R` over all calls of the
   sequence: `TileSum` finalizes once, on the `Accumulate::at_last` call.
3. Look up the cutoff for the architecture, the compute kernel's `math_fidelity` and the reduce dim in
   [Cutoffs](#cutoffs). Use `TileSum` when `R >= cutoff`, otherwise `Native`. On an architecture without a
   table, use `TileSum` for `R >= 4` (row) or `R >= 8` (column, scalar).
   - The Wormhole cutoffs were measured with one output tile. For a block with several outputs, measure both.
   - Quasar has no measurements. `Native` cannot take a partial edge there (its LLK applies face 0 of the scaler
     to every face), so a non-tile-aligned `REDUCE_ROW`/`REDUCE_COL` on Quasar must use `TileSum` with
     `has_partial`. `TileSum` on Quasar does not support `WaitAndPopPerTile` or `CopySeedSfpuAdd`.
   - On Blackhole, `Native` `MAX` + `REDUCE_ROW` also applies face 0 of the scaler to every face (tt-metal
     #60736), so a partial scaler cannot mask padded face columns. `reduce()` rejects `has_partial` for that
     combination.
4. Accuracy can override the cutoff in favour of `TileSum`:
   - `REDUCE_SCALAR` AVG: `Native` applies `1/sqrt(N)` twice, `TileSum` applies `1/N` once on an fp32 sum. In
     fp32 DEST the max error drops from ~1.5e-3 to ~8e-6 (see [Accuracy](#accuracy)).
   - bf16 DEST (`fp32_dest_acc_en = false`) with wide reductions: `Native` accumulates the running sum in bf16
     DEST and its error grows with `R` (5.8 ULP at 32 tiles for rows); `TileSum` stays below 1 ULP.
   - Low fidelity: with FP32 DEST, `Native` reaches 1.1e-2 max error on columns and 2.6e-2 on scalars at LoFi,
     and 2.0e-3 on rows and 7.3e-3 on scalars at HiFi2; `TileSum` is fidelity-independent.
5. Every call of one accumulated sequence must use the same algorithm: a `Native` accumulator holds finished
   outputs, a `TileSum` accumulator holds the raw sum.

These cutoffs come from single-core, compute-bound microbenchmarks with the input resident in L1. A reduction
whose time is dominated by data movement will not show the compute difference; `TileSum` is then only worth it
for the accuracy reasons in step 4 or to avoid the `REDUCE_COL` DEST grouping limit (`TileSum` holds one DEST
register per output column).

## Configuring the kernels

The compute kernel and the kernel that produces the auxiliary tiles (reader or writer) must agree on the
algorithm, the pool type, the reduce dim and the partial edge. Pass the same values to both as compile-time
arguments.

```cpp
// Dataflow kernel (reader or writer). scale is 1.0 for SUM, 1/N for AVG over N valid elements.
DataflowBuffer auxiliary(cb_auxiliary);
dataflow_kernel_lib::prepare_reduce_auxiliary_tiles<cb_auxiliary, algorithm, pool_type, reduce_dim, partial_elements>(
    auxiliary, scale);

// Compute kernel.
constexpr bool has_partial = partial_elements != 0;
compute_kernel_lib::reduce<pool_type, reduce_dim, cb_input, cb_auxiliary, cb_output, input_policy,
                           ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT, ReduceFp32Mode::Fast, algorithm,
                           ReduceWithinTile::Collapse, scale_bits>(
    input, auxiliary, output, ReduceInputBlockShape::of(Ht, Wt, batches), ReduceInputMemoryLayout::contiguous(),
    NoAccumulation{}, NoOp{}, has_partial);
auxiliary.pop_front(compute_kernel_lib::reduce_auxiliary_tile_count(has_partial));
```

`partial_elements` is the number of valid elements in the last reduce-dim tile (1-31), or 0 when the reduce dim
is tile-aligned. `prepare_reduce_auxiliary_tiles` pushes `reduce_auxiliary_tile_count(has_partial)` tiles:

| Algorithm | `has_partial` | Auxiliary tiles, in CB order | Where the scale goes |
|---|---|---|---|
| `Native` | false | full scaler | scaler tile (`sqrt(scale)` for `REDUCE_SCALAR`); `scale_bits` = 1.0 |
| `Native` | true | full scaler, partial scaler | same |
| `TileSum` | false | zero tile | `scale_bits` template argument of `reduce()` |
| `TileSum` | true | 0/1 mask, zero tile | same |

- Size the auxiliary CB for the tiles of every `reduce()` call that shares it. Calls place their tiles back to
  back and select them with `auxiliary_tile_offset`. `reduce()` waits for the tiles but never pops them; the
  compute kernel pops them after the last call that reads them.
- A Float16_b auxiliary CB is enough for both algorithms. `Native` stores its scale in that format, so a bf16
  `1/N` carries bf16 rounding; `TileSum`'s `scale_bits` is applied in fp32.
- `Native` on an SFPU path (Int32, UInt32, bf16 MIN, Accurate fp32) reads no auxiliary tile. Such a call can pass
  `REDUCE_NO_AUXILIARY_CB` as the auxiliary CB id and the input buffer in its slot; its scale goes in
  `scale_bits`.
- The auxiliary tiles can come from the reader or the writer. The writer is idle until the first output tile, so
  producing them there keeps the fill off the reader's input-streaming path; the reader works the same way.
- For `REDUCE_COL` with `BulkWaitBulkPop`, the input arrives in blocks of `Ht x output_group` tiles, row-major
  within the block; the example reader shows the order. `reduce()` reads a block by index and indexed reads do
  not wrap the CB ring, so make the input CB a multiple of `Ht x output_group` and `Wt` a multiple of
  `output_group`. With a shorter tail group, `TileSum` needs the CB to be a multiple of `Ht x Wt`.

### Accumulating across calls

```cpp
for (uint32_t i = 0; i < num_chunks; ++i) {
    const bool last = i + 1 == num_chunks;
    const auto acc = last ? Accumulate::at_last(accumulator, i) : Accumulate::at(accumulator, i);
    // TileSum: the at_last call collapses, applies scale_bits and runs post_reduce_op; earlier calls store the raw
    // sum. Native: every call finalizes and runs post_reduce_op, as before this interface was extended.
    reduce<..., algorithm, ReduceWithinTile::Collapse, scale_bits>(..., acc.with_reload(reload_mode), post_op, ...);
}
```

For AVG over an accumulated `TileSum` sequence, `scale_bits` is `1/N` over the whole sequence. `reload_mode`
(`AccumulateReloadMode`) only affects `TileSum`:

| Reload mode | Cost | Use when |
|---|---|---|
| `CopySeedPairs` (default) | `copy_tile` reload, then pairwise adds; an odd tile is paired with the auxiliary zero | any accumulator CB |
| `FoldViaAdd` | fastest: the accumulator is an `add_tiles` operand | the accumulator CB is not `UnpackToDestFp32` |
| `CopySeedSfpuAdd` | one extra `copy_tile` and SFPU add per output | the most accurate fold is needed; not on Quasar |

### Already-reduced inputs

`ReduceWithinTile::Skip` (TileSum, SUM/AVG, no partial edge) sums tiles that are already collapsed along the
reduce dim, such as per-core `REDUCE_ROW` partials gathered on one core, without running the within-tile
collapse again.

### TileSum restrictions

Compile-time or debug-assert errors cover these:

- SUM and AVG only; float formats only (no Int32/UInt32), and Float32 only with `ReduceFp32Mode::Fast` and an input
  CB that is not `UnpackToDestFp32`.
- `ReduceWithinTile::Collapse`: 32x32 tiles only, and 5-bit exponent input (such as Float16) needs
  `fp32_dest_acc_en`.
- `Accumulate`: the accumulator `dst_index` must be 0.
- `REDUCE_SCALAR`: no partial edge, contiguous rows.
- `ReduceWithinTile::Skip`: no partial edge.
- `WaitAndPopPerTile`: the input CB holds at least two tiles, rows are contiguous, `REDUCE_COL` needs
  `output_group = 1` unless `Wt` is 1, and Quasar is not supported.
- `BulkWaitBulkPop`: rows and batches are contiguous (`row_stride`/`batch_stride` need a no-pop policy), and
  `REDUCE_COL` consumes column groups of at most `output_group` tiles, each group row-major.
- `FoldViaAdd` needs an accumulator CB that is not `UnpackToDestFp32`; `CopySeedSfpuAdd` is not on Quasar.
- An auxiliary CB is required (it holds the zero tile).

## Cutoffs

`TileSum` is chosen when the reduced tiles per output `R` is at least the cutoff. Row is `REDUCE_ROW`
(reduce W), column is `REDUCE_COL` (reduce H), scalar is `REDUCE_SCALAR` (reduce HW).

**Blackhole** (P300c, one chip, 2026-12-23; includes Blackhole fast reduce, #60736)

| Math fidelity | Row | Column | Scalar |
|---|---:|---:|---:|
| LoFi | 30 | 26 | 16 |
| HiFi2 | 26 | 14 | 8 |
| HiFi3 | 14 | 6 | 5 |
| HiFi4 | 10 | 4 | 4 |

**Wormhole B0** (N300, 2026-09-24, commit `05ddaab1f25`)

| Math fidelity | Row | Column | Scalar |
|---|---:|---:|---:|
| LoFi | 14 | 52 | 14 |
| HiFi2 | 14 | 52 | 8 |
| HiFi3 | 14 | 12 | 6 |
| HiFi4 | 14 | 7 | 5 |

Method: the library `TileSum` path against the library `Native` path, one core, BF16 input resident in L1,
FP32 output, both BF16 and FP32 DEST accumulation, 200 reductions per kernel launch, device kernel duration
divided by 200. A cutoff is the smallest `R` at which `TileSum` wins by more than 1% at that width and at every
larger tested width, in both DEST modes.

- Blackhole: median of five trials after warmup, input `WaitUpfrontNoPop`, AVG. Powers of two over 1-64 tiles, then
  every width around the crossover. Row and column were measured with one and with four output tiles; the table
  holds the larger cutoff. They differ only for HiFi4 row (8 with one output, 10 with four), HiFi2 column (14 and
  12) and LoFi column (26 and 16).
- Wormhole: coarse and dense sweeps with five trials per variant, boundary confirmation with fifteen. A cutoff
  requires the >1% win in every run median at the cutoff and above. Sweep 1-64 tiles.
- The Wormhole sweep reduces one output tile, so its cutoffs are not validated for multi-output blocks.

The Wormhole measurements below are earlier sweeps. Use them for the shape of the trade-off; the tables above are
what to select by.

## Measurements

Names in the source reports: `Native` was `ReduceTile`, `reduce_tile`, `helper` or `reduce_fold`; `TileSum` was
`AccumulateViaAdd`, `acc_via_add`, or `fast` (a hand-written kernel of the same algorithm). All runs are single
core with the input resident in L1, BF16 input and FP32 output. `x` is `Native ns / TileSum ns`; above 1
`TileSum` is faster.

### Speed by fidelity (Blackhole, library paths)

FP32 DEST, median of 5, 200 reductions per launch. ns per reduction of one output tile, `Native / TileSum (x)`.

| Dim | R | LoFi | HiFi2 | HiFi3 | HiFi4 |
|---|---:|---|---|---|---|
| row | 2 | 211 / 397 (0.53) | 224 / 397 (0.56) | 239 / 397 (0.60) | 258 / 397 (0.65) |
| row | 8 | 321 / 455 (0.70) | 334 / 455 (0.73) | 400 / 455 (0.88) | 473 / 455 (1.04) |
| row | 16 | 457 / 526 (0.87) | 475 / 526 (0.90) | 615 / 526 (1.17) | 757 / 526 (1.44) |
| row | 32 | 730 / 668 (1.09) | 756 / 668 (1.13) | 1038 / 668 (1.55) | 1325 / 668 (1.98) |
| row | 64 | 1273 / 953 (1.34) | 1328 / 953 (1.39) | 1892 / 953 (1.99) | 2464 / 953 (2.59) |
| col | 2 | 205 / 357 (0.57) | 225 / 357 (0.63) | 260 / 357 (0.73) | 297 / 357 (0.83) |
| col | 8 | 312 / 415 (0.75) | 361 / 415 (0.87) | 500 / 415 (1.20) | 641 / 415 (1.54) |
| col | 16 | 447 / 486 (0.92) | 537 / 486 (1.10) | 816 / 486 (1.68) | 1101 / 486 (2.26) |
| col | 32 | 723 / 628 (1.15) | 887 / 628 (1.41) | 1457 / 628 (2.32) | 2026 / 628 (3.22) |
| col | 64 | 1267 / 913 (1.39) | 1603 / 913 (1.76) | 2737 / 913 (3.00) | 3874 / 913 (4.24) |
| scalar | 2 | 244 / 470 (0.52) | 284 / 470 (0.60) | 330 / 470 (0.70) | 374 / 470 (0.80) |
| scalar | 8 | 414 / 528 (0.78) | 583 / 528 (1.10) | 759 / 528 (1.44) | 938 / 528 (1.77) |
| scalar | 16 | 636 / 600 (1.06) | 980 / 600 (1.63) | 1332 / 600 (2.22) | 1690 / 600 (2.82) |
| scalar | 32 | 1086 / 742 (1.46) | 1773 / 742 (2.39) | 2483 / 742 (3.35) | 3191 / 742 (4.30) |
| scalar | 64 | 1989 / 1026 (1.94) | 3362 / 1026 (3.28) | 4783 / 1026 (4.66) | 6202 / 1026 (6.04) |

### Multi-output blocks (Blackhole)

Four output tiles, whole-block ns, `Native / TileSum (x)`; other settings as above. `R` is the reduced tiles per output.

| Dim | R | LoFi | HiFi2 | HiFi3 | HiFi4 |
|---|---:|---|---|---|---|
| row | 2 | 385 / 1158 (0.33) | 388 / 1158 (0.34) | 437 / 1158 (0.38) | 511 / 1158 (0.44) |
| row | 4 | 496 / 1219 (0.41) | 511 / 1219 (0.42) | 652 / 1219 (0.53) | 792 / 1219 (0.65) |
| row | 8 | 769 / 1340 (0.57) | 798 / 1340 (0.60) | 1078 / 1340 (0.81) | 1362 / 1340 (1.02) |
| row | 16 | 1314 / 1590 (0.83) | 1366 / 1590 (0.86) | 1930 / 1590 (1.21) | 2496 / 1590 (1.57) |
| row | 32 | 2404 / 2169 (1.11) | 2501 / 2169 (1.15) | 3634 / 2169 (1.68) | 4773 / 2169 (2.20) |
| row | 64 | 4585 / 3310 (1.39) | 4776 / 3310 (1.44) | 7047 / 3310 (2.13) | 9329 / 3309 (2.82) |
| col | 2 | 466 / 1002 (0.46) | 503 / 1002 (0.50) | 644 / 1003 (0.64) | 785 / 1002 (0.78) |
| col | 4 | 622 / 1058 (0.59) | 682 / 1058 (0.64) | 965 / 1058 (0.91) | 1251 / 1058 (1.18) |
| col | 8 | 933 / 1184 (0.79) | 1037 / 1184 (0.88) | 1605 / 1184 (1.36) | 2174 / 1184 (1.84) |
| col | 16 | 1556 / 1432 (1.09) | 1747 / 1434 (1.22) | 2885 / 1434 (2.01) | 4024 / 1432 (2.81) |
| col | 32 | 2800 / 2011 (1.39) | 3171 / 2011 (1.58) | 5445 / 2011 (2.71) | 7720 / 2011 (3.84) |
| col | 64 | 5289 / 3149 (1.68) | 6013 / 3149 (1.91) | 10565 / 3149 (3.35) | 15117 / 3149 (4.80) |

### Speed by fidelity and DEST mode (Wormhole B0)

Hand-written `TileSum` kernel (`fast`) against the library `Native` path, median of 5, 200 reductions per
launch. ns per reduction of one output tile; `x` in parentheses.

| Dim, DEST | Fidelity | 1 | 2 | 4 | 8 | 16 | 32 tiles |
|---|---|---|---|---|---|---|---|
| row, fp32 | LoFi | 405 / 907 (0.45) | 514 / 925 (0.56) | 724 / 938 (0.77) | 1127 / 1071 (1.05) | 1929 / 1335 (1.45) | 3560 / 1856 (1.92) |
| row, fp32 | HiFi4 | 489 / 905 (0.54) | 649 / 908 (0.71) | 967 / 943 (1.03) | 1581 / 1073 (1.47) | 2834 / 1344 (2.11) | 5335 / 1857 (2.87) |
| row, bf16 | LoFi | 351 / 894 (0.39) | 422 / 905 (0.47) | 555 / 921 (0.60) | 818 / 1062 (0.77) | 1339 / 1319 (1.02) | 2380 / 1842 (1.29) |
| row, bf16 | HiFi4 | 450 / 894 (0.50) | 613 / 908 (0.68) | 935 / 924 (1.01) | 1560 / 1060 (1.47) | 2806 / 1320 (2.13) | 5302 / 1840 (2.88) |
| col, fp32 | LoFi | 326 / 774 (0.42) | 376 / 792 (0.47) | 460 / 813 (0.57) | 633 / 942 (0.67) | 940 / 1201 (0.78) | 1581 / 1724 (0.92) |
| col, fp32 | HiFi3 | 358 / 774 (0.46) | 427 / 788 (0.54) | 542 / 818 (0.66) | 779 / 949 (0.82) | 1256 / 1200 (1.05) | 2200 / 1735 (1.27) |
| col, fp32 | HiFi4 | 383 / 774 (0.49) | 470 / 789 (0.60) | 644 / 807 (0.80) | 977 / 949 (1.03) | 1632 / 1201 (1.36) | 2969 / 1727 (1.72) |
| scalar, fp32 | LoFi | 375 / 1048 (0.36) | 462 / 1048 (0.44) | 629 / 1070 (0.59) | 957 / 1212 (0.79) | 1591 / 1470 (1.08) | 2872 / 1992 (1.44) |
| scalar, fp32 | HiFi2 | 399 / 1028 (0.39) | 532 / 1056 (0.50) | 761 / 1074 (0.71) | 1215 / 1215 (1.00) | 2119 / 1474 (1.44) | 3929 / 1990 (1.98) |
| scalar, fp32 | HiFi4 | 474 / 1037 (0.46) | 652 / 1060 (0.62) | 1005 / 1073 (0.94) | 1696 / 1214 (1.40) | 3069 / 1465 (2.10) | 5850 / 1990 (2.94) |

HiFi4 / LoFi time at 32 tiles, FP32 DEST: `Native` 1.50x (row), 1.88x (col), 2.04x (scalar); `TileSum` 1.00x.
`Native` row and column cost the same at LoFi and HiFi2 (32 tiles: row 3560 / 3570 ns, column 1581 / 1595 ns),
which matches the equal LoFi and HiFi2 cutoffs.

### Accuracy

Max absolute error against an fp64 reference, `max_abs | max ULP_bf16`, Wormhole B0, mean of the reduced values.
`TileSum` is identical across fidelities.

| Dim, DEST | Native LoFi @ 1 / 32 tiles | Native HiFi4 @ 1 / 32 tiles | TileSum @ 1 / 32 tiles |
|---|---|---|---|
| row, fp32 | 2.0e-3 \| 0.8 / 1.4e-3 \| 0.7 | 3.2e-4 \| 0.2 / 5.9e-5 \| 0.0 | 3.2e-4 \| 0.2 / 5.9e-5 \| 0.0 |
| row, bf16 | 3.8e-3 \| 1.2 / 1.1e-2 \| 5.8 | 2.3e-3 \| 0.9 / 1.1e-2 \| 5.8 | 3.7e-3 \| 1.0 / 2.0e-3 \| 0.8 |
| col, fp32 | 1.1e-2 \| 5.3 / 9.5e-3 \| 4.8 | 4.7e-4 \| 0.1 / 6.1e-5 \| 0.0 | 4.7e-4 \| 0.1 / 6.4e-5 \| 0.0 |
| col, bf16 | 1.3e-2 \| 5.0 / 1.1e-2 \| 5.4 | 3.2e-3 \| 1.0 / 8.6e-3 \| 4.4 | 3.4e-3 \| 1.0 / 2.6e-3 \| 0.8 |
| scalar, fp32 | 2.1e-2 \| 5.4 / 2.6e-2 \| 6.6 | 1.4e-3 \| 0.4 / 1.5e-3 \| 0.4 | 7.7e-6 \| 0.0 / 8.3e-6 \| 0.0 |
| scalar, bf16 | 1.7e-2 \| 4.4 / 1.4e-2 \| 3.6 | 4.3e-3 \| 1.1 / 2.4e-3 \| 0.6 | 3.5e-3 \| 0.9 / 4.4e-4 \| 0.1 |

On Wormhole, `Native` row loses accuracy at LoFi and HiFi2, column at LoFi only, and scalar at LoFi and HiFi2
(HiFi2 scalar: up to 7.3e-3). The Blackhole sweep shows the same pattern (LoFi column 1.1e-2, scalar 2.4e-2;
`TileSum` 2.4e-4 and 1.5e-5).

### Cross-tile accumulation methods (Wormhole B0, row mean, HiFi4)

Ways to sum `W` tiles of a row before the within-tile collapse; `dest_accum_pairs_sfpu` is the `TileSum`
datapath, `reduce_fold` is `Native`. ns per row mean, BF16 input; accuracy for BF16 DEST at 32 tiles on three
input distributions (`signal`: per-row linspace plus noise; `uniform`: [-1, 1); `positive`: [0, 1)).

| Method | ns @ 1 tile | ns @ 32 tiles (x vs Native) | signal | uniform | positive |
|---|---:|---:|---|---|---|
| `reduce_fold` (Native) | 466 | 5311 | 2.1e-1 \| 13 | 7.1e-4 \| 40 | 1.1e-2 \| 6 |
| `l1_accum` (packer L1 accumulate) | 810 | 5150 (1.03) | 3.7e-3 \| 0 | 2.1e-4 \| 12 | 8.6e-4 \| 0 |
| `dest_accum` (one tile per add) | 846 | 2868 (1.85) | 3.3e-2 \| 2 | 6.3e-4 \| 328 | 5.7e-3 \| 3 |
| `dest_accum_pairs` (two tiles per add, FPU collapse) | 821 | 1806 (2.94) | 2.1e-2 \| 1 | 3.7e-4 \| 112 | 4.5e-3 \| 2 |
| `dest_accum_sfpu` | 918 | 2923 (1.82) | 2.4e-2 \| 2 | 5.4e-4 \| 319 | 4.0e-3 \| 2 |
| `dest_accum_pairs_sfpu` (TileSum) | 904 | 1856 (2.86) | 8.2e-3 \| 1 | 2.8e-4 \| 132 | 2.0e-3 \| 1 |

- With FP32 DEST every method keeps the max error below ~3e-3; DEST precision, not the method, dominates.
- Adding two tiles per `add_tiles` halves the add count and the BF16 rounding steps; it is the fastest wide
  method.
- The SFPU collapse is not faster than the FPU collapse but is more accurate in BF16 DEST: it collapses the
  32 lanes in fp32 before one rounding.
- On zero-mean data (`uniform`) the absolute error is small for every method; the large ULP values come from
  dividing by a near-zero mean.
- Pairing an odd tile count (`dest_accum_pairs`, BF16 DEST, positive data): adding the odd tile to a zero tile
  took 815, 944, 1207, 1726 ns at 3, 7, 15, 31 tiles; seeding DEST with `copy_tile` of it took 798, 931, 1191,
  1715 ns. The library's `TileSum` adds the odd tile to the auxiliary zero tile.
- FP32 input roughly halves the `TileSum` gain (it unpacks twice the bytes); `Native`'s cost does not depend on
  the input format.

## Reproducing

The Wormhole measurements came from the `reduce_block`, `reduce_accumulate` and `row_reduce_accumulate` benchmark examples
on the `malimpic/migrate-to-host-reduce-helpers` branch (`ttnn/ttnn/operations/examples/` and
`tests/ttnn/unit_tests/operations/examples/fidelity_sweep/`). To re-measure a cutoff, time a
`compute_kernel_lib::reduce()` call with each algorithm on one core over `R = 1..64` tiles, with the input in L1
and many reductions per launch, at the target fidelity and DEST mode, and take the smallest `R` above which
`TileSum` is consistently more than 1% faster.
