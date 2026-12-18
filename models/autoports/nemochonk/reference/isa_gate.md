# Blackhole decode gate replay

On B16 layer 5 at position 64, expert 357 loses the tenth slot to expert 78.
The CPU emulator reproduces **8,192 of 8,192 raw gate logits bit for bit** from
job 1797637430 (f16bff50c4). The logit errors for those two experts are
−0.000202656 and +0.000317931. The largest difference between the device
sigmoid and a CPU sigmoid of the captured logits is 5.96e−8. The selected set
agrees with the device's biased scores.

| Input and calculation | Biased score of 357 minus 78 |
| --- | ---: |
| Full fp32 reference | +0.000060350 |
| Captured shortcut, fp32 matrix product | +0.000053287 |
| Emulated HiFi4, CPU sigmoid | −0.000022098 |
| Captured HiFi4 and device sigmoid | −0.000022114 |

## Reproduce

Run from the model directory with the repository Python environment. The two
commands use only CPU and require no model download. The second needs the
local capture from the striped `tt.moe.check_multi --diagnose-routing --capture-gate`
run with one gate accumulator. Its independent fp32 routing assertion failed
after it saved the capture. Use the file from the same job for these numbers.

```sh
../../../python_env/bin/python -m reference.test_isa_gate
../../../python_env/bin/python -m reference.isa_gate .work/1797637430-*/gate_5_b16.pt --compare
```

The capture contains the two actual BF16 projection streams stored as fp32
in `x`, the gate matrix, raw logit and sigmoid tensors, full fp32 reference
shortcut, bias and positions. The script rejects even a one-bit difference
in the raw logits. Omit `--compare` for just the captured program. This
models one fp32 destination, normal finite BF16 inputs or zero and 32-wide
K tiles. Nonzero operands are limited to magnitudes from 2^-40 through 2^40,
keeping all intermediate scales away from underflow and overflow here.
The tests exhaust BF16 significand pairs with both signs for single
products, then check every pair against independent integer alignment for
shifts 0–15 across all four phases.

## Why the projections differ

The arithmetic follows Tenstorrent's [Matrix Unit model for Blackhole](https://github.com/tenstorrent/tt-isa-documentation/blob/main/TensixTile/TensixCoprocessor/MatrixUnitArithmetic.md).
For each K tile the gate executes four phases, each processing the first and
second 16-element halves in order. Within a half, two independent groups of
eight each align the phase products using the largest sum of operand
exponents in that group. The alignment has only ten fractional bits.
The group sums and previous destination are then aligned at fp32 precision.
The emulator rounds at these boundaries and at the destination write.

Even with a full fp32 destination, small terms next to outliers can lose
precision before they reach the running sum. Jobs 1797636799 and 1797636808
split the destination four and two ways respectively and both retained the
incorrect set. Altering how each group of eight reaches the multipliers can
reduce that earlier error.

## Alternatives on the saved inputs

All errors and margins below are in units of 10⁻⁶. RMS compares logits with
the fp32 matrix product of the original captured high plus low. Mean and
maximum compare CPU sigmoids against that same baseline. The margin is for
357 minus 78 at position 64 after bias. Every alternative matched all 16
fp32 expert sets with the CPU sigmoid and fp32 bias. These are CPU predictions
on this batch. They do not establish device accuracy, serving parity or
timing. The hardware selector uses fixed-point scores.

| Streams | Passes | RMS | Mean | Max | Margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| captured | 2 | 221.80 | 6.86 | 151.40 | −22.10 |
| round2 | 2 | 150.29 | 4.60 | 85.06 | +21.19 |
| round3 | 2 | 159.96 | 4.89 | 95.90 | +32.19 |
| round4 | 2 | 173.22 | 5.34 | 105.20 | +32.92 |
| round5 | 2 | 195.43 | 6.04 | 96.86 | +41.23 |
| trunc3 | 2 | 158.26 | 4.85 | 56.30 | +36.21 |
| stride2 | 3 | 145.14 | 4.50 | 99.93 | +15.18 |
| stride4 | 5 | 83.15 | 2.60 | 54.54 | +49.44 |
| peak | 3 | 95.41 | 3.01 | 45.54 | +59.10 |
| exchange | 2 | 160.69 | 5.12 | 104.93 | +41.10 |

* `roundN` rounds the reconstructed shortcut to N explicit fractional bits,
  breaking ties away from zero. `trunc3` clears the bottom four bits of the
  original BF16 high significand. Both recompute a BF16 residual. A shorter
  high significand leaves more trailing zeros when products align but can
  lose precision in the residual. The gate-only experiment must preserve
  the original latent input. A device implementation splitting the original
  fp32 shortcut before BF16 packing may differ from this reconstruction.
* `stride2` splits even and odd high components into separate passes.
  `stride4` partitions by K modulo four. `peak` separates every high component
  whose exponent equals the maximum among its eight neighbors, including
  ties. Each partition uses zero elsewhere and the original low pass follows.
* `exchange` uses the same peak mask to swap high and low at complementary
  locations. The two streams still sum to the original input. Across the
  masked variants, each extra pass costs 96 more gate tile products per
  group of eight users plus mask preparation and data movement.

For a device trial, replay the newly captured gate streams first. Compare
all scored buckets, rank and batch invariance, and end-to-end timing before
selecting a change. This study does not change the serving configuration.
