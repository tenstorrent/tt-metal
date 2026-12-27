
# Where million-token key error enters the trajectory

This diagnostic uses a fixed, deliberately difficult set of
12 rows. It cannot estimate the mean or p95 over all scored
rows. I ranked the original 351 scored positions by
KL(FP32 || adapter) in float64 on 8e6d1a0e208, 20261227-095318,
`max-early.pt`, before the new observation. The selected rows
are 1048191, 1048312, 1048366, 1048337, 1048224, 1048218,
1048375, 1048225, 1048432, 1048474, 1048343 and 1048473.
Their original KL scores range from 0.07981 to 0.25855.
This 12-row analysis ran offline on at most three
threads with nice 17. No token, layer or benchmark score
was changed.

## Recover the teacher and separate query from cache

`reference.max_key_drift` (27890a00a66) uses all 1,048,576
teacher rows after layers 4 and 11 and the original weights.
It reuses the saved FP32 layer 5 K and V matrices, regenerates
layer 12 K and V and applies an explicit right-aligned causal
mask to the selected queries. Comparing the layer 5 FP32
attention branch with the previously saved FP32 output minus
the input gave a relative L2 difference of 4.95e-8.
The subsequent attribution evaluates the two GQA groups
separately. It uses blocked reductions, reconstructs the cache
in logical order via the device block table and adds any saved
low components of K and V.

Only prefill retained Q and mixed activations. At decode rows
I projected queries in FP32 from the observed input. To estimate
the effect of a cache change I recomputed attention twice,
before and after that change, and applied the difference to the
observed branch. This keeps device errors outside the changed
operation fixed. It is a conditional estimate. Keys and values
can interact through softmax, so effects do not sum to the total.
I measured head contributions after the output weights, relative
to the complete 32-head branch. A contribution along the
observed error is the inner product with that error divided by
its squared norm.

A dry run on 8df9c01ca0f showed that replacing only earlier
K in the layer 12 branch reduced error from 29,770 to 8,485
ppm. This motivated a closer look at layer 12 heads 17, 22,
23 and 24. On the FP32 teacher these four heads reached logits
as high as 13,688 and focused almost entirely on the first
32,768 keys. The two largest competing sources were positions
20,972 and 26,182. At query 1,048,225 on head 24, the two
scores were separated by only about 0.046 despite both
exceeding 4,806.

## Follow the earliest sources forward

For the new 269cf256a5a observation, `reference.max_key_prefix`
(84c0bb214f6) regenerated rows 0–32,767 at layers 6–10 by
continuing from the full saved output of layer 5. Continuing
through layer 11 differed by 2.64e-7 relative L2 from the
original layer 11 CPU output. The latter remains the endpoint
of the comparison. This analysis uses the entire first 32K,
including both sources. It distributes each key logit change
among the successive residual increments using the exact RMS
denominator difference. If the RMS denominators of x and y
are s and t, then t−s = mean((y+x)(y−x))/(s+t). Splitting
y−x by branch also splits this denominator term. A separate
control recomputes one block at a time on the observed inputs
at the highest-mass source rows. Those local errors can be
smaller than the accumulated error at that block.

Holding Q, V, later keys and all other heads at the FP32
teacher while projecting just the first 32K layer 12 keys
from device layer 11 output changed the entire attention
branch by 3,541 ppm. Minimum first-32K probability across
the 48 selected head/query combinations was 0.9999999996.
The gap between the two competing keys at head 24, row
1,048,225, changed from +0.046 to −0.194. The layer 11
branch contributed an RMS shift of 0.619 to the head 22
score gap, but its local operation on observed inputs
contributed only 0.043. Conditional layer 11 correction
alone increased the estimated branch error to 3,786 ppm.
The discrepancy came largely from earlier layers.

`reference.max_key_source` (b9cf33a38fd) projects each of
Q, K and V separately on layer 5 inputs. Both queries here
are earlier source positions that matter to layer 12. These
are branch errors in ppm relative L2 against FP32.

| Query | Layer 5 device | Inherited Q | Inherited K | Inherited V | Inherited K and V | Restore K and V at 13 layer 1 outliers | Restore all K and V |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 20972 | 104.1 | 16.1 | 48.4 | 74.8 | 94.1 | 68.4 | 46.5 |
| 26182 | 457.6 | 30.3 | 356.0 | 266.2 | 449.6 | 190.2 | 64.1 |

For 26,182 the dominant earlier source was 22,246, accounting
for 74.3% along the observed branch error. At 20,972 the
largest contribution was 49.4% from 8,636. The source
decomposition uses the exact probability change times
centered teacher V, plus actual probabilities times the V
change. Centering removes the common denominator term.
At 22,246 the row-relative error jumped from 0.0000384
after layer 0 to 0.194063 after layer 1. At 8,636 it jumped
from 0.0000315 to 0.055246. All 13 layer 1 outliers above
0.005 were consistent with the original or a single swapped
sixth and seventh expert when replayed on the observed input.
At 22,246, exchanging expert 109 for 92 reduced the observed
output discrepancy from 194,058 to 4.82 ppm. At 8,636, replacing
22 with 111 reduced 55,245 to 2.41 ppm. These are inferences
from the residuals, since this capture had no router decisions.

As a trajectory control I started from the observed first
32K residuals after layer 5 or after layer 9, then ran all
remaining layers to 11 in FP32. On the four heads above,
conditioning on the first 32K keys, branch shifts were 3,650
and 3,639 ppm respectively against 3,541 ppm with the observed
layer 11 input to the key projection. Thus the layer 5 boundary
already contains enough error to explain this difference.

## Gate decisions

The screen in `reference.max_key_source` projects all 32,768
rows on the observed inputs. For rows whose sixth and seventh
bias-adjusted router scores lie within 0.0001, it recomputes
each score within 0.0001 of sixth place using the estimated
K8 alignment effects from `face_alignment`. The low phase
shifts remain inferred. Peak changes in these scores with
six high activation bits and four high weight bits were 28.7,
15.2 and 27.3 ppm at layers 1, 3 and 6. Capping the rounded
high weight at 31 signed steps and carrying the remainder
in the low component reduced these to 3.8, 2.9 and 4.8 ppm.
The high input was clipped in both cases. All 13 layer 1
device outliers were predicted by the original model.

Counts below are disagreements in the chosen six experts
against FP32, restricted to the screened rows. The local
comparison applies the FP32 gate to the same observed inputs.
The teacher comparison uses the original reference inputs.
Both include the full correction bias. Q24 selects with the
unrounded fixed-point sum and resolves ties toward lower IDs.
Rounding to nearest before the fixed-point sum instead of
truncating changed none of the counts. The last column rounds
the summed score to FP32 before comparing, with the same
lower-ID tie preference. This can introduce new ties. The
original CPU top-k does not guarantee lower-ID ordering.

| Layer | Rows | Input bits | Weight clip | Local Q24 | Teacher Q24 | Teacher rounded sum |
|---:|---:|---:|:---:|---:|---:|---:|
| 1 | 339 | 6 | No | 10 | 13 | 15 |
| 1 | 339 | 6 | Yes | 8 | 11 | 14 |
| 1 | 339 | 5 | Yes | 8 | 11 | 11 |
| 3 | 309 | 6 | No | 8 | 13 | 16 |
| 3 | 309 | 6 | Yes | 5 | 14 | 15 |
| 3 | 309 | 5 | Yes | 3 | 14 | 16 |
| 6 | 281 | 6 | No | 9 | 38 | 35 |
| 6 | 281 | 6 | Yes | 2 | 33 | 34 |
| 6 | 281 | 5 | Yes | 3 | 34 | 33 |

At position 22,246 the layer 1 score margin for expert 109
over 92 was 19.07 ppm with the original FP32 sum, 7.63 ppm
with the observed layer input and FP32 gate, −9.66 ppm
with estimated original gate alignment and 6.35 ppm after
clipping. The latter two margins retain the extra precision
of the unrounded sum. Layer 1 biases range from 57.214 to
57.227. At position 8,636 the two FP32 scores are exactly
tied after addition of these biases. Both fixed-point
estimates pick 111 while the teacher chooses 22.

I tested the bound on additional layer 0 work in 73f74feb45b.
For each fraction of observed layer 0 residual error I held
the top-six expert sets predicted by the clipped weight
screen, then forced the changed sets on the corresponding
original inputs. All other operations use FP32. The ppm
error uses the whole 32K output norm as denominator and
counts only the changed sets in the screen.

| Fraction of original layer 0 error | Q24 mismatches | Q24 error ppm | Rounded sum mismatches | Rounded error ppm |
|---:|---:|---:|---:|---:|
| 1.00 | 11 | 1645 | 14 | 1705 |
| 0.50 | 8 | 1595 | 9 | 708 |
| 0.25 | 8 | 1595 | 10 | 715 |
| 0.00 | 6 | 1525 | 8 | 703 |

Even replacing the entire layer 0 output with the FP32
teacher reduces this Q24 error by only 7.3%. On the observed
input, a third activation residual gave 1,604 ppm. Three
clipped planes of both operands and all nine products also
gave 1,604 ppm. Combining the latter with FP32-rounded
scores gave 860 ppm but increased mismatches to 13. The
additional five products cost 420 more tile multiplies per
128-row group on each router worker. At 64 cycles and 1.35 GHz
that is 163 ms of FPU time over 8,192 groups for one layer.
The extra weight plane in the existing 16-reader schedule
adds 22.55 GB per chip, 44 ms at 512 GB/s. Overlap determines
actual latency. I recommended the four-bit weight clip with
the existing six-bit activation and Q24 ranking. It has no
extra device traffic and the broadest consistent reduction
in local gate error here. These are CPU bounds and cannot
establish any end-to-end gate result.

## Complete cache check on 269cf256a5a

The 20261227-105449 capture matched the original observed
logits exactly. The following conditional effects use the
same 12 selected rows, all keys and both K and V components
of the device cache. Each entry is relative L2 in ppm across
the entire branch output. Prior denotes rows 0 through
1,047,551. The suffix contains 1,024 rows. The one-source
control corrects one earlier high-leverage position per KV
group. The teacher replay compares the independent blocked
reduction with the CPU flash-attention reference.

| Quantity | Layer 5 | Layer 12 |
|---|---:|---:|
| Teacher replay discrepancy | 3.49 | 2.76 |
| Observed input relative to teacher | 286.72 | 10375.63 |
| Observed attention branch | 393.57 | 4330.95 |
| Observed post-residual | 304.43 | 9318.70 |
| Replace query input only | 375.19 | 3661.75 |
| Replace prior K | 392.40 | 2329.36 |
| Replace prior V | 390.88 | 4348.50 |
| Replace prior K and V | 389.39 | 2326.17 |
| Replace suffix K and V | 393.56 | 4330.96 |
| Reproject only suffix K and V on observed inputs | 393.57 | 4330.96 |
| Correct one prior position per group | 392.27 | 2405.30 |
| Replay observed inputs and actual cache with FP32 math | 131.47 | 4315.46 |
| Remaining local math error alone | 371.59 | 339.45 |

The per-group cache metrics below use the full tensors in
logical order. Local K and V compare observed activations on
the last 1,024 rows with the FP32 projections of the same
observed hidden inputs. Query input effects use just the
selected rows.

| Layer | Group | Prior K | Prior V | Suffix K | Suffix V | Local K | Local V | Inherited Q |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0 | 241.58 | 1248.55 | 119.77 | 815.95 | 28.45 | 93.25 | 288.80 |
| 5 | 1 | 251.97 | 1577.15 | 126.78 | 913.12 | 30.68 | 107.28 | 239.92 |
| 12 | 0 | 425.36 | 7872.36 | 287.84 | 5254.89 | 31.08 | 150.89 | 8246.60 |
| 12 | 1 | 218.06 | 1710.97 | 138.98 | 1177.98 | 27.44 | 53.71 | 3387.41 |

Despite its smaller K relative error, layer 12 group 1 had
the largest effect. For the two groups, the projected
key-only corrections had norms of 66 and 3,663 ppm. Head 22
accounted for 69.9% along the measured layer 12 branch
error. Maximum prefix attention total variation on this head
was 0.17735 at query 1,048,375 with the largest probability
change on source 26,182. The two positions selected for the
one-source control were 597,913 and 26,182.

The full capture let me distinguish inherited keys from
the projection on the device. I kept the entire observed V
and tail K and projected the observed hidden inputs to Q.
With just the first 32K keys of heads 17, 22, 23 and 24
corrected, layer 12 branch error fell from 4,331 to 2,337
ppm. Correcting only local key projection reduced this to
4,226 ppm. Correcting only the input to that projection gave
2,340 ppm. The inherited effect accounts for 96.67% along
the joint correction. The four heads placed at least
0.99999999958 of their probability on this region. The RMS
head-22 gap shift between the two competing sources was
0.54411, with 0.52292 from inherited inputs and 0.02122
from key projection. The controls explain the main source
of attention error here. They cannot establish that this
same cause explains every large logit discrepancy.

On the one prefill row, 1,048,191, layer 5 branch error
was 90.17 ppm and layer 12 error 1,767.33 ppm. Compared to
the CPU result on the same inputs, the individual query,
attention and output projection effects were respectively
573.41, 577.96 and 9.46 ppm at layer 5 and 1,096.60, 1,105.92
and 8.85 ppm at layer 12. Large query and attention terms
oppose one another on this row. The local arithmetic result
on the 12 late layer 5 queries is different from layer 5
on the two earlier source positions, where the prior keys
and values account for most of the discrepancy.

For completeness I estimated the isolated impact of each
local computation on the four sensitive heads, using the 64
highest-mass sources plus the two competing sources if absent.
The selected set covers at least 0.9999991 of the first-32K
mass on either history. I propagated each local arithmetic
change through the final RMS denominator and K projection
while holding the remaining branch increments fixed. This
does not include changes at other sources or subsequent
route changes. The maximum absolute score discrepancy after
recombining all residual increments was 5.60e-11.

| Block | Local residual ppm at 20,972 | Local residual ppm at 26,182 | Head 22 local RMS margin shift | Conditional layer 12 branch ppm |
|---:|---:|---:|---:|---:|
| 0 | 9.52 | 10.02 | 0.00011 | 4331.9 |
| 1 | 7.46 | 6.18 | 0.00038 | 4329.0 |
| 2 | 20.16 | 18.29 | 0.00228 | 4316.6 |
| 3 | 5.14 | 4.55 | 0.00083 | 4335.4 |
| 4 | 19.24 | 20.42 | 0.00292 | 4347.9 |
| 5 | 24.43 | 33.62 | 0.03943 | 4554.9 |
| 6 | 5.22 | 7.05 | 0.00103 | 4338.0 |
| 7 | 8.79 | 8.84 | 0.01041 | 4385.2 |
| 8 | 2.76 | 2.22 | 0.00026 | 4332.8 |
| 9 | 36.21 | 16.83 | 0.04674 | 4104.9 |
| 10 | 47.92 | 47.36 | 0.04409 | 4544.0 |
| 11 | 21.06 | 21.20 | 0.04321 | 4539.0 |

## Reproduction and effort

Use the original snapshot as `W`. Here `U` contains the
`exact` and `middle` outputs of `max_layers` and `max_middle`,
and its parent contains the original `max.pt`. Use a fresh
cache directory, since preparation refuses to overwrite the
evidence. The observed directory must contain the residuals,
all KV components and the first 32K inputs captured with
`tt.max_suffix --count 1024 --early 32768`. These commands
run only offline analysis from the checkout root.

```bash
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
R=models.autoports.nemotron_cascade.reference
U=/tmp/cascade-reference/max-diag
J=/tmp/nemotron-cascade-qb2
X=$J/20261227-095318-8e6d1a0e208/max-early.pt
Y=$J/20261227-105449-269cf256a5a
P=$(mktemp -d "$U/check.XXXXXXXX")
nice -n 17 python -m "$R.max_key_drift" "$W" "$U" "$X" "$P"
nice -n 17 python -m "$R.max_key_prefix" "$W" "$U" "$P"
nice -n 17 python -m "$R.max_key_drift" "$W" "$U" "$X" "$P" --layers 12 5 --observed "$Y"
for flag in --early-only ""; do
    nice -n 17 python -m "$R.max_key_prefix" "$W" "$U" "$P" --observed "$Y" $flag --local 0 1 3 6 8 10 5 11 9 7 2 4
done
nice -n 17 python -m "$R.max_key_source" "$W" "$U" "$P" "$Y"
nice -n 17 python -m "$R.max_key_source" "$W" "$U" "$P" "$Y" --resume 9 5
nice -n 17 python -m "$R.max_key_source" "$W" "$U" "$P" "$Y" --sensitivity
```

All measurements here are December 27 UTC. Peak process
memory was 15,530 MiB. Two temporary CPU probes for the
source rows were consolidated into `max_key_source`. A first
alignment estimate used a native accumulation loop, and
the reproducible PyTorch estimate uses a sum by phase.
They make the same 13 route predictions. This changes the
estimated score difference at position 22,246 by 0.09 ppm.
The following times exclude interpreter startup and are
nested in the task elapsed time.

| Attempt | Estimate h | Measured s | Measured h |
|---|---:|---:|---:|
| Two selected teacher projections | .03 | 43.98 | .0122 |
| Controlled replay on earlier capture | .05 | 30.62 | .0085 |
| Regenerate early layers 6–11 | .06 | 192.19 | .0534 |
| Synthetic score decomposition check | .03 | 50.51 | .0140 |
| Inheritance only, including direct block replays | .05 | 142.39 | .0396 |
| Initial earlier-source attribution | .01 | 6.62 | .0018 |
| FP32 continuation from layers 9 and 5 | .075 | 288.70 | .0802 |
| Three-layer gate screen and source rerun | .02 | 13.51 | .0038 |
| Initial sensitivity screen | .01 | 6.50 | .0018 |
| Include additional residual and three-plane grid | .01 | 8.25 | .0023 |
| Complete cache at layers 12 and 5 | .02 | 60.23 | .0167 |
| Complete prefix decomposition and all local replays | .05 | 211.71 | .0588 |

From 10:43 through 11:20 UTC this item took 0.62 agent-hours
against the initial 0.65 h estimate, including implementation,
checks, waiting for the captured suffix and documentation.
The CPU work was concurrent with the device jobs in the
main report. There was no separate device allocation.

## Correcting the same early segment at every attention layer

The previous source analysis selected large KL rows. This
control evaluates all 351 scored rows of the million-token
trajectory. Its purpose is to test whether the earliest cache
errors alone explain the long-context discrepancy.

I used the 269cf256a5a capture and the same 1,024-row host
reconstruction as the earlier controls. At each of layers
5, 12, 19, 26, 33 and 42 I substituted only logical K and V
positions 0–32,767. Layer 5 uses the original K and V saved by
`max_layers`. Layer 12 uses `teacher-12.pt`. Reprojecting the
first 32,768 hidden rows from `middle/full11.pt` matched both
layer 12 tensors exactly. From that checkpoint I ran the first
32,768 rows of layers 12 through 41 in FP32 and projected each
later K and V from its own input. Causality makes this leading
segment independent of subsequent positions.

`reference.max_initial_kv` at a7798234e7b checks each of the
12 substitutions and verifies the 1,014,784 positions from
32,768 through 1,047,551 bit for bit against the logical
high-plus-low device cache before invoking the existing
`max_reconstruct.attention` implementation. Mamba history
and recurrent state at position 1,047,552 are exactly the
same observed tensors as in the unchanged-prefix control.
Every suffix operation, including projection of Q, K and V
for the final 1,024 tokens, runs on CPU in FP32. The original
golden, score mask and earlier checkpoint files are unchanged.
This is a conditional diagnostic. It does not model correcting
intermediate activations at every later position or rerunning
the long device prefill.

Before any substitution the relative errors for all five
suffix blocks through layer 4 exactly match the previous
two-layer replay. The K and V errors below are relative L2
for the original device cache using the FP32 leading segment
as denominator. The last column compares the observed device
residual with the new reconstruction after each attention
layer, using the latter as denominator.

| Layer | Leading K error | Leading V error | Suffix relative error versus captured TT residual |
| --- | --- | --- | --- |
| 5 | 0.0009183 | 0.0018658 | 0.0007177 |
| 12 | 0.0004028 | 0.0061059 | 0.0034128 |
| 19 | 0.0019583 | 0.0216866 | 0.0167374 |
| 26 | 0.0093379 | 0.0476885 | 0.0342003 |
| 33 | 0.0059585 | 0.0506080 | 0.0250909 |
| 42 | 0.0162050 | 0.0693090 | 0.0376590 |

The KL values use FP32 teacher probabilities and float64
reductions in nats over the original score mask. The shared
count is the intersection of rows exceeding .020 in both
the indicated run and the six-layer intervention. The 128-position
buckets have 112, 128, 110 and 1 scored positions. The second
has the largest p95 in the six-layer run.

| Path | Top 1 matches / 351 | Mean KL | p95 KL | Worst 128-position bucket p95 | Rows above .020 | Shared with six-layer arm | Top 1 differences from six-layer arm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| First 32,768 positions, all six layers | 339 | 0.0101287 | 0.0487816 | 0.0833790 | 32 | 32 | 0 |
| TT capture | 341 | 0.0090466 | 0.0451060 | 0.0565371 | 36 | 24 | 10 |
| FP32 suffix, earlier KV unchanged | 339 | 0.0087843 | 0.0440040 | 0.0433400 | 36 | 23 | 11 |
| All earlier positions, layers 5 and 12 | 340 | 0.0095703 | 0.0480517 | 0.0821826 | 31 | 29 | 1 |

Comparing each post-layer-42 residual directly to the original
million-row teacher checkpoint gives the following errors.

| Path | Relative L2 post42, 1,024 rows | Last 385 rows |
| --- | --- | --- |
| First 32,768 positions, all six layers | 0.0372556 | 0.0359718 |
| TT capture | 0.0415687 | 0.0407569 |
| FP32 suffix, earlier KV unchanged | 0.0413808 | 0.0392438 |
| All earlier positions, layers 5 and 12 | 0.0378802 | 0.0360960 |

The six-layer intervention lowers hidden-state error by
10% across 1,024 rows, yet mean KL and p95 both increase
relative to the unchanged-prefix CPU reconstruction. Thirteen
of the 36 rows above .020 fall below it and nine new rows
exceed it. The total number of top-1 matches is unchanged
despite changes in 11 top choices. The earlier full-history
intervention at layers 5 and 12 alone yields a similar p95
and shares 350 of 351 top choices with the six-layer run.
The two interventions differ in both depth and length, so
their difference cannot isolate layers 19–42.

I would keep the same leading-cache policy. This measurement
does not support spending additional compute on a prefix-only
cache correction. An improvement to early layer arithmetic
could also affect later cache rows and Mamba state, which
this substitution explicitly leaves fixed. This is a diagnostic
on captured data and contributes no new gate result.

Reproduction from the checkout root uses the original local
weights snapshot as `W`. The two commands run in sequence with
five CPU threads and nice 16. The output directory must be
fresh. The run above used `/tmp/cascade-reference/early57`.
The preparation step started while the CLI was being assembled
and used the same `prepare` implementation as the committed file.

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1
R=models.autoports.nemotron_cascade.reference
D=/tmp/cascade-reference
Y=/tmp/nemotron-cascade-qb2/20261227-105449-269cf256a5a
P=$(mktemp -d "$D/early.XXXXXXXX")
nice -n 16 python -m "$R.max_initial_kv" "$W" "$D/max-diag" "$P" > "$P/prepare.log"
nice -n 16 python -m "$R.max_initial_kv" "$W" "$D/max-diag" "$P" \
  --captures "$Y" --boundaries "$D/recompute52" --oracle "$D/oracle56" > "$P/replay.log"
```

| Item | Estimated h | Actual s | Actual h | Peak RSS, MiB |
| --- | --- | --- | --- | --- |
| Regenerate leading K and V | 0.20 | 712.15 | 0.1978 | 10632 |
| Suffix and controls | 0.14 | 456.52 | 0.1268 | 11774 |

I estimated 0.45 agent-hours including implementation and
analysis. This took 0.35 hours from 11:34 to 11:55 UTC on
2026-12-27, overlapping the serving work. The table gives
the wall time inside each CPU program. No device time was
requested for this diagnostic.
