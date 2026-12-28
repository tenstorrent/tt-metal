# Where inherited context affects the maximum trajectory

I separated errors in the incoming residual from errors stored
during earlier tokens. This study uses the 1,048,576-token FP32
teacher, the same 351 scored next-token distributions and TT
capture 269cf256a5a from 2026-12-27 at 10:54:49 UTC. Later builds
without the necessary hidden-state capture cannot be scored by
these substitutions.

The largest isolated effect is from earlier layer 12 keys.
Their substitution alone yields p95 KL .04306, compared
with 1.50e-8 when all earlier contexts come from the teacher.
Separate layer 14, 19 and 26 changes also exceed .020. The
first tested depth at which the remaining device contexts
yielded p95 below .020 was after layer 26. These results
are CPU diagnostics.

## Teacher reconstruction and checks

The original CPU checkpoint retained the residual after
layer 42. The middle recovery 14f0682a647 preserved the
post-18 residual, following the original causal FP32 path. From that checkpoint I ran layers 19
through 41 using the original `streamed_block` implementation.
I collected K and V from passive forward hooks in each attention
layer. These saved 8,192-row projections require two GiB of data
per layer for the entire timeline. Layer 42 uses the same FP32
projections on post-41 but reuses the original post-42 result.
Layers 5 and 12 use earlier FP32 K and V checkpoints.
Only the final 2,048 residual rows per new layer were saved.

For recurrent mixers I captured the state and convolution history
after the penultimate 2,048-token block. I ran a separate 1,024-token
continuation to compute the boundary used for the final 1,024-token
intervention, then another 1,024 tokens and checked both halves
against the unchanged 2,048-row result. All Mamba and expert blocks
in the full trajectory retained their original 2,048 and 32,768-row
schedules respectively. A one-thread fixture at layer 21 using
4,096 rows confirmed that state observation leaves the reference
result identical. The split check differed by 9.37e-9 relative L2.
The projection hook at layer 42 matched independent projections
exactly on 16,384 fixture rows.

The first attempt to recover states at layers 14, 16 and 18
used four CPU threads and started on the retained post-12
trajectory. A check at layer 18 failed. The relative error
of the last 16,384 residuals reached 3.95e-6 versus the
reference, above the built-in 1e-6 limit. I retained those
files for diagnosis, stopped the pending layer 12 arm and
regenerated from the same source with the original eight CPU
threads. The check is unchanged. At eight threads the 16,384-row
checks at every layer from 13 through 18 and 6 through 11
showed zero difference. Layers 0, 2 and 4 were separately
recovered at four threads from their own original input
blocks and also agreed exactly. I used the verified files
for all trajectories needing early FP32 boundaries.
The largest half-block split discrepancy on the states I
recovered was at most 9.34e-9 relative L2.

## Single-layer controls

Each row of this diagnostic starts on the FP32 residual immediately
before its block. I evaluate relative L2 on the same 351 scored rows,
using the original FP32 post-block residual as denominator unless
noted. The Mamba measurement changes only the recurrent state
and three convolution-history samples supplied before the last 1,024
tokens. For GQA, only the indicated K or V rows from earlier positions
0 through 1,047,551 come from the TT capture. At each physical page
I reconstruct the stored value in FP32 from all available planes,
addressed through the logical-to-physical table. Every query and
all suffix K and V remain FP32. I use the original attention scale
and a causal mask right-aligned to the selected absolute positions.
The teacher check uses both earlier K and V from the FP32 trajectory.
These are conditional branch sensitivities. A large discrepancy
can include upstream contributions recorded in those states.

| Layer | Teacher | Device K | Device V | Both | Both, branch | Both, row p95 | Largest relative head error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 0 | 0.0000123 | 0.0000170 | 0.0000200 | 0.0000413 | 0.0000294 | 0.0002482 at head 28 |
| 12 | 0 | 0.0028591 | 0.0000856 | 0.0028422 | 0.0040154 | 0.0049270 | 0.0123804 at head 22 |
| 19 | 0 | 0.0011908 | 0.0010042 | 0.0014178 | 0.0030284 | 0.0018509 | 0.0047905 at head 0 |
| 26 | 0 | 0.0064422 | 0.0033035 | 0.0071751 | 0.0137539 | 0.0108032 | 0.0171584 at head 7 |
| 33 | 0 | 0.0005408 | 0.0007263 | 0.0007985 | 0.0038601 | 0.0009968 | 0.0053631 at head 20 |
| 42 | 0 | 0.0079207 | 0.0038213 | 0.0074426 | 0.0064355 | 0.0138267 | 0.0709914 at head 5 |

The largest relative errors on the residual are at layers 42
and 26. For layer 42 the signs of the K and V effects partially
cancel. At layer 12 the K error dominates. The independent
layer 42 teacher continuation matches even though the saved
reference result came from the original rolling checkpoint.

The state controls below use the captured device recurrence
and convolution history. Their row percentiles and worst positions
are over the scored mask. The peak conditional error is layer 48.
It has only three subsequent blocks, so its local effect alone
does not establish a large logit effect.

| Layer | Residual | Branch | Row p95 | Worst row | Position |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.0000024 | 0.0000029 | 0.0000033 | 0.0000053 | 1048500 |
| 2 | 0.0000074 | 0.0000121 | 0.0000145 | 0.0000206 | 1048390 |
| 4 | 0.0000078 | 0.0000099 | 0.0000096 | 0.0000149 | 1048415 |
| 7 | 0.0000571 | 0.0000880 | 0.0001254 | 0.0002477 | 1048382 |
| 9 | 0.0000235 | 0.0000264 | 0.0000306 | 0.0000401 | 1048321 |
| 11 | 0.0000360 | 0.0000547 | 0.0000420 | 0.0000482 | 1048297 |
| 14 | 0.0017026 | 0.0038986 | 0.0021841 | 0.0030397 | 1048297 |
| 16 | 0.0010216 | 0.0018691 | 0.0013129 | 0.0018237 | 1048297 |
| 18 | 0.0005715 | 0.0012434 | 0.0007219 | 0.0013403 | 1048370 |
| 21 | 0.0018187 | 0.0056428 | 0.0027321 | 0.0056305 | 1048312 |
| 23 | 0.0005141 | 0.0012471 | 0.0008875 | 0.0015538 | 1048370 |
| 25 | 0.0006711 | 0.0013668 | 0.0008623 | 0.0011797 | 1048380 |
| 28 | 0.0013456 | 0.0037291 | 0.0018000 | 0.0022873 | 1048213 |
| 30 | 0.0011444 | 0.0015341 | 0.0017626 | 0.0050751 | 1048436 |
| 32 | 0.0011562 | 0.0025614 | 0.0014117 | 0.0017088 | 1048436 |
| 35 | 0.0006777 | 0.0018397 | 0.0009267 | 0.0014025 | 1048436 |
| 37 | 0.0004254 | 0.0016513 | 0.0005151 | 0.0005686 | 1048470 |
| 39 | 0.0005705 | 0.0014710 | 0.0008251 | 0.0012273 | 1048286 |
| 41 | 0.0005524 | 0.0012981 | 0.0008092 | 0.0010759 | 1048297 |
| 44 | 0.0011193 | 0.0017699 | 0.0015060 | 0.0018277 | 1048290 |
| 46 | 0.0015605 | 0.0055003 | 0.0023050 | 0.0026327 | 1048500 |
| 48 | 0.0028415 | 0.0064489 | 0.0036798 | 0.0043682 | 1048218 |
| 50 | 0.0006835 | 0.0016991 | 0.0009294 | 0.0013012 | 1048410 |

## Why the largest heads differ

I took the largest relative attention-head error when using
both earlier TT K and V at each of layers 26, 33 and 42.
For fixed FP32 query rows and values V, let P be the reference
probabilities, D the probabilities after substituting earlier
TT keys, W the values after substituting earlier TT values,
and Z the reference head output. I decomposed the head-output
difference into source rows j, using the identity

```text
D W - P V = sum_j (D_j - P_j) (V_j - Z) + sum_j D_j (W_j - V_j).
```

The centering is valid because both distributions sum to one.
For every earlier position I projected each term onto the
observed head difference across the 351 queries and divided
by the total squared head error. This gives signed contributions,
which can cancel. They measure alignment with this difference.
Logit KL requires a separate suffix replay. The K term includes
softmax renormalization at unchanged positions. I ranked the
earlier positions only, restored their joint FP32 scores and values
for this head and recomputed the softmax denominator. I checked
the 128-source case by recomputing the full softmax on 32 queries.
The largest relative difference was 2.13e-7. The ranking was
made after observing the data and is only an attribution diagnostic.

| Layer, head | K contribution | V contribution | Error left after restoring 1 | 8 | 128 |
| --- | --- | --- | --- | --- | --- |
| 26, 7 | 72.33% | 27.67% | 92.76% | 87.65% | 72.19% |
| 33, 20 | 22.46% | 77.54% | 99.95% | 99.42% | 96.39% |
| 42, 5 | 88.19% | 11.81% | 71.81% | 43.60% | 85.92% |

For layer 42 head 5, positions 917,504–950,271 account for
64.0% of the signed contribution. The largest individual scores
are at positions 947,307, 943,739 and 943,218. There the relative
errors in K were 5.81%, 1.93% and 1.14%, in V 53.80%, 32.99% and
21.79%. The ranking changes as entries are restored. Correcting
128 rows can therefore help less than correcting eight. In
contrast, even at the highest-contributing position for layer 33
head 20, the contribution is only 0.096%. Across these three
heads the independent blocked softmax matches the local SDPA
head errors to within 2.4e-7 absolute.

## Propagating full suffix controls

Each experiment starts on the same true embedding or exact
post-block residual at position 1,047,552 and runs all subsequent
layers on the last 1,024 rows. The histories being varied are at
positions earlier than 1,047,552. All subsequent queries, keys,
values, recurrent updates and expert choices are recomputed in
FP32. I score the same 351 rows of the final 385 using the existing
float64 reductions in `reference.compare`. The high count is the
number of rows with KL strictly above 0.020 nats.

An entry marked “only” uses the indicated TT history at that
single layer with all other histories FP32. For those arms I
start from the FP32 residual immediately before that layer.
“High shared” counts positions above .020 in both that arm
and the unchanged CPU suffix. The TT and unchanged rows are
the controls documented in [MAX_KEY_DRIFT.md](MAX_KEY_DRIFT.md).

| Path | Top 1 / 351 | Mean KL | p95 KL | High | High shared with unchanged |
| --- | --- | --- | --- | --- | --- |
| Original TT capture | 341 | .0090466 | .0451060 | 36 | — |
| FP32 suffix, earlier context unchanged | 339 | .0087843 | .0440040 | 36 | 36 |
| All six KV histories restored, TT state | 338 | 0.006665052 | 0.04338673 | 27 | 17 |
| All 23 recurrent states restored, TT KV | 337 | 0.01237393 | 0.05373711 | 48 | 29 |
| All histories restored | 351 | 4.39354e-07 | 1.502304e-08 | 0 | 0 |
| After layer 42, TT states at 44–50 | 349 | 0.0002645036 | 0.0002810785 | 1 | 1 |
| Layer 12 KV only | 341 | 0.009752457 | 0.0430392 | 37 | 22 |
| Layer 12 K only | 341 | 0.009810581 | 0.04305854 | 37 | 21 |
| Layer 12 V only | 348 | 0.001080042 | 0.001946043 | 3 | 3 |
| Layer 14 state only | 341 | 0.005540417 | 0.03128199 | 24 | 14 |
| Layer 16 state only | 344 | 0.002242918 | 0.01393263 | 14 | 7 |
| Layer 18 state only | 344 | 0.002563238 | 0.007251316 | 10 | 6 |
| Layer 19 KV only | 338 | 0.007385855 | 0.02997238 | 23 | 15 |
| Layer 19 K only | 343 | 0.005607071 | 0.01560337 | 17 | 12 |
| Layer 19 V only | 343 | 0.003276188 | 0.0133092 | 13 | 7 |
| Layer 26 KV only | 342 | 0.004002207 | 0.02122781 | 18 | 12 |
| Layer 33 KV only | 349 | 0.0007991191 | 0.001371584 | 2 | 1 |
| Layer 42 KV only | 350 | 0.001090327 | 0.003909619 | 5 | 2 |
| After layer 18, remaining contexts TT | 340 | 0.007809563 | 0.04094882 | 26 | 20 |
| After layer 19, remaining contexts TT | 337 | 0.007382565 | 0.0270665 | 23 | 16 |
| After layer 25, remaining contexts TT | 339 | 0.005521341 | 0.03158105 | 22 | 14 |
| After layer 26, remaining contexts TT | 346 | 0.002743393 | 0.01211094 | 8 | 3 |
| After layer 33, remaining contexts TT | 347 | 0.001577298 | 0.005228513 | 5 | 2 |

The full FP32 context control recovers 351 of 351 top choices
with mean KL 4.39e-7, p95 1.50e-8 and no row above .020.
The 1,024-row FP32 suffix uses a different reduction
order from the 1,048,576-row teacher. It uses smaller attention, recurrent
and expert batches. Relative error on scored hidden states
after layer 51 was .002046. On the same suffix, restoring
only recurrent histories makes p95 worse than the unchanged
control, while restoring only the KV histories reduces the
mean but barely changes p95. Treating either context family
as sufficient to correct the other would be misleading.

The direct layer errors and the final KL rank the layers
differently. A layer 19 KV change produces a relative
residual error of .001418 at that layer, then .004618 at
layer 20, .01126 at 22 and .02154 at 24. Restoring both K
and V is relevant at that point. Either perturbation alone
gives a smaller p95 than their joint intervention. Layer 42
has less opportunity for amplification across successive
expert blocks. Its KV history in isolation gives p95 .00391
despite a larger local residual error than layer 19.

With all six earlier attention caches restored, retained TT
Mamba history alone leaves p95 .04339. In that run the
relative error over scored residual rows climbs from .000095
at layer 13 to .00170 at layer 14, .00665 at layer 15,
.01566 at layer 17 and .03232 at layer 24. Restoring the
attention cache alone is therefore insufficient to clear
the .020 p95 threshold on this conditional CPU reconstruction.
The comparison isolates earlier-state sensitivity, including
contributions inherited when creating those states. The
result is specific to the 269cf256a5a capture.

### How far along the stack the errors matter

The final “After layer” rows restart the CPU path from exact
teacher residuals at successive depths and keep the device
histories for all later blocks. The first cut tested with
p95 below .020 was post-26. Advancing the cut from layer 25 to
26 reduced p95 from .03158 to .01211 and reduced the count
above .020 from 22 to eight. After layer 33 p95 was .00523.
The cuts need not be monotone, as illustrated by the small
increase from 19 to 25.

The strongest single effect came from the keys at layer 12.
With only the earlier device keys substituted there, p95 was
.04306. Substituting only values there gave .00195.
The layer 12 KV history, the layer 14 recurrent state, layer
19 KV and layer 26 KV each drive p95 above .020 in isolation.
In this trajectory the first priority is reducing upstream
errors that reach many stored histories through layer 26. Swapping
only the leading 32,768 rows, correcting all K and V alone,
or improving only the late attention projections leaves
important sources of drift unaddressed. The largest
conditional source before layer 26 can include numerical
differences caused by earlier router decisions. These runs
do not identify a new arithmetic change that would avoid
those decisions or meet the gates on the device.

Regenerating the full device trajectory after changing an
early layer also changes downstream contexts. The release decisions
use the actual TT accuracy and speed measurements.

## Reproduction

The measurement sources are `max_later` at a6d2c928780,
`max_context` at fb67203bd17, `max_history` at 508d7b2397d,
`max_boundaries` and `max_study` at 1fb948a62e0, and
`max_sources` at c5ce1f92d32. The initial extraction hooks
were tested at f048f8af9f1.

The commands below run on CPU in the existing environment
from the checkout root. Set `W` to the resolved full HF
snapshot, `D` to the original reference directory, `Y` to
the complete 1,024-row device capture, and `P`, `B` to new
output directories. Existing source files and the device
residuals, state and KV captures are inputs only.

```bash
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
R=models.autoports.nemotron_cascade.reference
D=/tmp/cascade-reference
Y=/tmp/nemotron-cascade-qb2/20261227-105449-269cf256a5a
# Fresh P and B are required. P holds the teacher data and B holds TT boundaries.
nice -n 19 python -m "$R.max_later" "$W" "$D" "$P" --threads 8
nice -n 19 python -m "$R.max_boundaries" "$W" "$D" "$P" first --threads 4
nice -n 19 python -m "$R.max_boundaries" "$W" "$D" "$P" after12 after5 after42 --threads 8
nice -n 19 python -m "$R.max_study" "$W" "$D" "$P" "$Y" "$B" --threads 4
nice -n 19 python -m "$R.max_sources" "$W" "$D" "$P" "$Y" --threads 4 \
  --target 26 7 --target 33 20 --target 42 5
```

I interleaved per-layer checks with `max_later` using
`--captures "$Y" --boundaries "$D/recompute52"`, and used
`max_context` for the outer Mamba checks as those inputs
became available. The new `max_study` CLI includes these
same checks, baseline and all-KV replay in sequence. Its
`prepare` step unpacked the 23 starting histories and
states identically to `recompute52`. My original local run
kept recovered files in `$D/later/work`. The
`$D/later/verified` directory contains hard links to
the unaffected files, plus separately verified boundary
reconstructions. The script writing the original logit
window supplied states at layers 44, 46, 48 and 50 with
the same `observe_recurrent` extraction.

To reproduce the single-history arms use
`nice -n 19 python -m "$R.max_history" "$W" "$D" "$P" "$Y" "$B" --threads 4`.
Set `--after` to the preceding layer index and supply
`--exact-state` and `--exact-kv` with all layer indices
strictly after the target of each corresponding type.
Omit an option for an empty set. To perturb only K at layer 19
add `--exact-value 19`. To perturb only V add `--exact-key 19`.
Use the analogous options at index 12 for the separate layer 12
key and value controls.
For the post-42 arm use only `--after 42`. For example,
the complete layer 19 joint-history command is

```bash
nice -n 19 python -m "$R.max_history" "$W" "$D" "$P" "$Y" "$B" \
  --threads 4 --after 18 --exact-kv 26 33 42 \
  --exact-state 21 23 25 28 30 32 35 37 39 41 44 46 48 50
```

For the cuts marked “After layer”, use only `--after N` with
the indicated N. For the all-state arm run

```bash
nice -n 19 python -m "$R.max_history" "$W" "$D" "$P" "$Y" "$B" --threads 4 \
  --exact-state 0 2 4 7 9 11 14 16 18 21 23 25 28 30 32 35 37 39 41 44 46 48 50
```

Add `--exact-kv 5 12 19 26 33 42` to that command to reproduce
the full teacher control.

## Cost and limits

All timings are CPU wall seconds inside the scripts, apart
from the 1,024-row unpack check which includes process startup.
The continuation ran at nice 19 on at most eight compute
threads and paused for approximately 5.2 hours during the
foreground speed sweep. The 17.91 hours in its row include
that pause. The original estimate was 13.9–15.4 hours before
pause, against 12.71 active hours measured. The other probes
also ran at nice 19, typically on four threads. I serialized
the heavy controls with the main trajectory, then ran at most
two four-thread processes together. The largest recorded RSS
was approximately 64 GiB including memory-mapped files.
The added experiment directory occupied 8.7 GiB with shared
files counted once. No extra TT jobs were submitted for
these measurements. The first two rows below occurred while
the existing middle CPU checkpoint was finishing. The
individual replay times overlap some boundary recoveries and
other experiments in the main report.

| Item | Estimated h | Measured s | Measured h |
| --- | --- | --- | --- |
| Hook and split fixture | .01 | 12.49 | .0035 |
| Early and final state checks | .02 | 13.48 | .0037 |
| Full continuation, including interleaved local checks and sweep pause | 14.5 | 64459.78 | 17.9055 |
| Unpack and compare 23 states | .005 | 8 | .0022 |
| Source attribution and independent checks | .10 | 71.50 | .0199 |
| First 13–18 recovery at four threads, failed check | .75 | 3988.28 | 1.1079 |
| State recovery from separate post-1, post-3 and embedding inputs | .40 | 1285.73 | .3571 |
| 13–18 and 6–11 recovery at eight threads | .95 | 3106.62 | .8630 |
| All six KV histories restored, TT state | 0.170 | 611.91 | 0.1700 |
| All 23 recurrent states restored, TT KV | 0.170 | 322.89 | 0.0897 |
| All histories restored | 0.170 | 407.36 | 0.1132 |
| After layer 42, TT states at 44–50 | 0.020 | 31.59 | 0.0088 |
| Layer 12 KV only | 0.090 | 351.82 | 0.0977 |
| Layer 12 K only | 0.090 | 281.88 | 0.0783 |
| Layer 12 V only | 0.090 | 279.19 | 0.0776 |
| Layer 14 state only | 0.090 | 265.01 | 0.0736 |
| Layer 16 state only | 0.090 | 260.28 | 0.0723 |
| Layer 18 state only | 0.090 | 214.67 | 0.0596 |
| Layer 19 KV only | 0.090 | 264.57 | 0.0735 |
| Layer 19 K only | 0.090 | 264.45 | 0.0735 |
| Layer 19 V only | 0.090 | 267.93 | 0.0744 |
| Layer 26 KV only | 0.060 | 194.76 | 0.0541 |
| Layer 33 KV only | 0.050 | 133.30 | 0.0370 |
| Layer 42 KV only | 0.025 | 68.08 | 0.0189 |
| After layer 18, remaining contexts TT | 0.075 | 234.59 | 0.0652 |
| After layer 19, remaining contexts TT | 0.055 | 209.56 | 0.0582 |
| After layer 25, remaining contexts TT | 0.055 | 210.84 | 0.0586 |
| After layer 26, remaining contexts TT | 0.040 | 130.93 | 0.0364 |
| After layer 33, remaining contexts TT | 0.025 | 65.76 | 0.0183 |

From the request at 13:06 UTC on December 27 through the last replay
at 10:40:40 UTC on December 28, this work spanned 21.58
agent-hours, including the sweep pause and monitoring during
long CPU calls. The initial time box was 21.9 hours including
the pause. See the main report for shared token and API
cost accounting. The timings of recovery at 44–50 belong
to the separate CPU logit-window run. The 8.7 GiB disk
total includes those boundary files.
