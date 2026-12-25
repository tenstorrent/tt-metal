# Routed expert weights and accuracy

[Flash prefill](../README.md) · [Environment and setup](../README.md#reproduce-the-results)

The serving path uses one projected BFP4_B matrix per projection. It applies
one checkpoint-only rule across all experts. Start with
[the serving loader](#stream-the-uniform-conversion-through-the-blaze-worker),
then [compare the weights](#compare-converted-and-plain-weights-on-the-same-inputs).
The [block sweep](blocks.md#check-the-full-schedule) supplies matched inputs.
Extra matrices, BFP8_B routed weights and [offline calibration](experiments.md)
are diagnostic controls. Do not include them in serving measurements.

- [Isolate activation packing](#isolate-activation-packing)
- [Attribute changes to the device router](#attribute-changes-to-the-device-router)
- [Compare two conversions of the same checkpoint](#compare-two-conversions-of-the-same-checkpoint)
- [Uniform W1 precision experiment](#uniform-w1-precision-experiment)
- [Compare the two expert projections](#compare-the-two-expert-projections)
- [Compare converted and plain weights on the same inputs](#compare-converted-and-plain-weights-on-the-same-inputs)
- [Propagate the same checkpoint-only conversion](#propagate-the-same-checkpoint-only-conversion)
- [Check the predictions across a whole prompt](#check-the-predictions-across-a-whole-prompt)
- [Check both serving stages on recorded MoE inputs](#check-both-serving-stages-on-recorded-moe-inputs)
- [Stream the uniform conversion through the Blaze worker](#stream-the-uniform-conversion-through-the-blaze-worker)
- [Check resident routed weights on either stage](#check-resident-routed-weights-on-either-stage)
- [Qualify short and held-out F1 replays](#qualify-short-and-held-out-f1-replays)

## Isolate activation packing

Use the same full F1 fixtures to separate the input sent by sparse dispatch from the clamped
ReLU² result passed to W2. This CPU diagnostic keeps the original expert weights and route
coefficients. It checks the original router, shared branch and routed output before scoring.

```bash
python -m "$mod.scripts.routed_precision" "$M5_CHECKPOINT" "$work/replay" "$M5_BLOCK_INPUTS" \
    --activation-packing --layers 5 38 42 --starts 0
```

The `packing` record gives the number of token–expert assignments and FP64 PCC and NRMSE
for the complete MoE output, including the shared branch. `input` round-trips the latent input
through native BFP8_B. `activation` round-trips only the clamped ReLU² result. `both` enables
both round trips. `both_bf16` is a precision control. The original CPU expert loop supplies
the unpadded rows and the diagnostic preserves its padded matmul sizes. This experiment
isolates storage error. The Galaxy measurements also include projection weights, device
math, reductions and communication.

Use `--input-transform` in place of `--activation-packing` to include the shared latent
projection and two BFP4_B terms for both expert matrices. All three controls pack the
transposed projection to BFP8_B, its result to BF16, the dispatch input to BFP8_B and
the ReLU² output to BFP8_B. `baseline` keeps channel order. `reorder` groups channels by
their magnitude in the leading left singular vector of the projection and restores the
order after dispatch. `folded` keeps the 16 strongest channels and removes their dominant
component from the other channels. The inverse is absorbed into 16 columns of W1 before
rounding, with up to three one-code changes per output to reduce error along this direction.
The identity holds in exact arithmetic and requires no routing samples. The diagnostic
uses FP32 products and the original shared branch. Check the packed matrices, device
arithmetic and downstream predictions separately before changing any serving weights.

## Attribute changes to the device router

For an isolated or resident F1 timing run, set `M5_CAPTURE_MOE_ROUTES` to a fresh private
directory. Save the timing log. After the timing loop and exact replay checks, each call
writes its logical checkpoint expert IDs, BF16 coefficient bits and BF16 output. Keep
the files private like the other reference tensors. Each file is written once.

```bash
python -m "$mod.scripts.routed_precision" "$M5_CHECKPOINT" "$work/replay" "$M5_BLOCK_INPUTS" \
    --device-routes "$M5_CAPTURE_MOE_ROUTES" "$work/bottom.log" --layers 38 42 --starts 0
```

Use the same checkpoint, CPU replay and input directory as the measured chunk. This
diagnostic checks the source and all three tensor hashes against a single matching timing
record. It first reproduces the original CPU output and the measured accuracy score. It then
changes only the expert IDs and their coefficients in the original CPU graph. Compare
`route_only` and `device` against the original output. `device_vs_route_replay` compares
the physical result with the CPU result on the physical routes. The three errors need
not add. `changed_error_fraction` is the share of the measured squared error on tokens
with a different set of experts. It can include other errors on the same rows.
The reference and release checks always use the live router.

## Compare two conversions of the same checkpoint

The default `plain` run uses the donor's TTNN conversion. Set `M5_MOE_CONVERSION=projected` for the Galaxy comparison or pass `--rounding-trial` to the CPU comparison. Both use exactly one BFP4_B W1 and one BFP4_B W2 per expert. This option is local to the benchmark. The serving loader still uses plain conversion.

1. Work in the transposed packer's groups of 16 outputs at each input coordinate. Compare the standard scale with one power of two finer. Pick the smaller sum of squared errors including saturation.
2. For W1, compute the leading left singular vector of the layer's latent down projection once. At exact halfway values, flip a code only if that reduces the row's error along this direction. Continue past an oversized change so smaller ties can help. Each choice leaves the individual weight error unchanged.
3. Apply the same rule to every expert. No requests or calibration data enter the conversion. Reject `M5_MOE_CALIBRATION` or `M5_MOE_UP_RESIDUAL` in the projected run.

```bash
python -m "$mod.scripts.routed_precision" "$M5_CHECKPOINT" "$M5_GOLDEN" "$M5_BLOCK_INPUTS" \
    --rounding-trial --layers 8 41 --starts 0 2560 5120
(
    unset M5_MOE_CALIBRATION M5_MOE_UP_RESIDUAL
    export M5_MOE_CONVERSION=projected M5_SWEEP_MOE_LAYERS=1 M5_MOE_CHUNKS=3 MOE_PERF_BARRIER=1
    for rank in 0 1; do
        half=top
        if [ "$rank" = 1 ]; then half=bottom; fi
        M5_RANK=$rank bash models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh --half "$half" -- \
            "$pkg/tests/perf/test_blocks.py" -k 'moe8 or moe41' -sq
    done
)
```

Both tests verify all 1,024 matrices through the shared TTNN packer before running. Compare `routed_sha256` between CPU and device for each layer. The cache path includes the conversion version and this digest. On CPU, `rounding_trial` reports checkpoint error for the converted pair and `both` reports plain packing. On Galaxy, `pcc` and `nrmse` compare to the original checkpoint. `packed_pcc` and `packed_nrmse` compare to the CPU loop with the exact stored matrices. Record all four before assessing performance. Timing excludes host conversion and verification.

## Uniform W1 precision experiment

For the CPU comparison, replace `--rounding-trial` with `--half-w1`. This separate experiment uses
one rule for all experts, with no calibration or routing samples. Split W1 at 768 of its 1,536 input
channels. On the first half, round the weight and its remaining error to separate BFP4_B matrices.
On the second half, use the checkpoint direction to resolve ties. W2 retains the scale-only conversion.
Sum both W1 contributions before applying the activation once. The reference verifies the primary
matrices and every compact correction with TTNN and includes all three in `routed_sha256`.

Use the Galaxy command above with `M5_MOE_CONVERSION=half-w1` and unset `PREFILL_TTNN_CACHE`.
Both the CPU and device comparisons use FP64 scoring. Compare `routed_sha256` for the same layer
and require the same route IDs, BF16 router coefficients and traffic as the plain run.
The comparison requires the split-down BFP4_B loader. Neither the router nor expert placement
uses activation samples to choose corrections. The serving path keeps its original weight shapes.

The flat plan appends three 256-input blocks per local expert in each up bank. The reader
issues the extra read only for those three blocks. It shares the primary product's destination
tile, including on pinned and multi-pass loads. The down projection is unchanged. An isolated
operator test covers the full layout, selected slots with compact corrections and all 32 slots.

A compact correction adds 3,096,576 bytes per expert, or 25% to the routed pair. This adds
94.5 MiB per chip for one MoE layer, or 1,701 MiB per chip for a stage with 18 such layers.
The measured-route roofline uses the active slots and padded row tiles on each chip.
For a projection from a plain run use `--project-w1-fraction 0.5`. Apply it only once.
The numerical CPU check excludes chip arithmetic, allocation overhead and runtime cost.

## Compare the two expert projections

Use the same uncached `tests/perf/test_blocks.py` command for these batch-one accuracy controls.
Each choice applies to every expert. The second term rounds the error remaining after the first
BFP4_B conversion. The program accumulates both W1 terms before one activation. Each W2 worker
reads the selected leading blocks of its K slice a second time with the residual weights and
the same activation tiles. It accumulates both products before the existing BF16 reduction.

| `M5_MOE_CONVERSION` | W1 blocks of 6 | W2 blocks of 14 per worker | Routed bytes vs plain |
| --- | ---: | ---: | ---: |
| `half-both` | 3 | 7 | 1.50× |
| `wide-both` | 5 | 12 | 1.85× |
| `full-both` | 6 | 14 | 2.00× |

The four matrices share a single digest per layer. Check that every prior KV length has the same
digest and compare routes against the plain run. To estimate the cost of the first row from
an uncorrected owner report, use `--project-w1-fraction 0.5 --project-w2-blocks 7`.
To run the replay, control report and pipeline below with a W1 and W2 correction, replace
every occurrence of `half-w1` in those commands with the same entry from the table. For example,
use `full-both` as the conversion name and as a fresh replay directory. Keep the other
conversion switches and the persistent tensor cache unset. Each primary and correction goes
through the production BFP4_B packer. Both replay and device loader check the four matrices
in the same order. This is an opt-in accuracy experiment. Measure the extra reads before
enabling it for serving.

## Compare converted and plain weights on the same inputs

Collect all 36 MoE layers on the same two physical stages for each conversion. Supply
multiple disjoint log files per stage if the measurements were split across runs. Include the
original three chunks and the held-out replay’s last complete chunk in each run.

```bash
python -m "$mod.scripts.block_report" "$M5_CHECKPOINT" --compare-conversion \
    --moe-start 0 --moe-chunks 3 --replay "$M5_GOLDEN" --moe-tail-replay "$work/long" \
    --top "$work/converted/top.log" --bottom "$work/converted/bottom.log" \
    --moe-control-top "$work/plain/top.log" --moe-control-bottom "$work/plain/bottom.log" \
    > "$work/conversion-comparison.json"
```

Check `conversion_over_limit` before changing an accelerator kernel. This counts
stored-reference outputs whose NRMSE against the original checkpoint already
exceeds 10%. `original_failures_already_over_limit` counts how many of these
also fail the device comparison with the original. The stored-reference and
device errors have different denominators and cannot be added. With the
projected weights, all 144 calls passed against the stored reference. Of 17
misses against the checkpoint, 16 already exceeded 10% before device arithmetic.

For a fixed output, `best_affine_nrmse` is the minimum normalized error achievable
by a single gain and bias across the entire tensor. The least-squares residual
norm is the centered reference norm times √(1 − PCC²). This diagnostic changes
neither the output nor the acceptance limits.

Each side reports `split_floor` and `split_floor_by_start`. Read the DRAM, W1 and W2
maxima from `split_floor_us` in each layer. The weight bound uses active experts at 512 GB/s.
The matrix bounds use padded row tiles, LoFi and the separate 56-worker and 48-worker pools.
Each includes the extra K blocks for its own correction. Take the maximum of these three
bounds because the streams overlap. The summary counts how often each one is largest.
`median_floor_fraction` divides each maximum by that call's measured experts-plus-combine
time before taking the median. This estimate omits communication, launch and pipeline effects.
It does not measure DRAM utilization. Older profiles without split counts have zero
eligible calls and null medians.

For uniform weights, `serial_estimate.balanced_ceiling_no_dispatch` estimates how far
expert placement alone could go. For each call, divide active experts and padded row tiles
by 16 and round each count up independently. Use those counts for DRAM and matrix work,
give dispatch zero cost and retain all other serial phases. This optimistic estimate lets
placement change with every input. It assumes the same resident weights and slots. Reports
without split counts or with corrections on a subset of experts omit the estimate.

The adjacent `active_dram` section isolates bandwidth. It counts each active expert once per
layer, replaces the all-experts term of the aggregate roofline with those bytes and retains
the other transfers. Pool all 16 interfaces on a stage across the entire chunk. This allows
arbitrary overlap with computation, ignores link time and removes layer barriers. The slower
stage sets the ceiling. `routed_fraction` is the routed weight share of the modeled
bytes on that stage. Hardware profiling is still required to measure actual traffic.

For the three-chunk test alone, omit `--moe-tail-replay` and use logs containing just those
offsets. The report checks each input against its own prompt manifest and rejects incomplete
coverage, changed routing, mismatched worker layouts and mixed conversion recipes. It checks
the logical and physical top-10 choices, BF16 coefficients, per-chip loads and dispatch traffic.
For each matched pair the first measurement is plain and the second is converted. The median
added time uses the difference within each pair. Read checkpoint accuracy, stored-weight
accuracy and timing separately. The original timing and accuracy thresholds still apply.

## Propagate the same checkpoint-only conversion

Run the full CPU graph after verifying the isolated blocks. Use one recipe across all layers
and a fresh destination for each recipe. Both references use the original input tokens.
Each recomputes routing and state from its own hidden outputs.

```bash
(
    unset M5_MOE_CALIBRATION M5_MOE_UP_RESIDUAL PREFILL_TTNN_CACHE
    export M5_MOE_CONVERSION=half-w1
    export NUMBA_THREADING_LAYER=omp NUMBA_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
    export MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=1048576 MALLOC_TRIM_THRESHOLD_=1048576
    python -m "$mod.scripts.stored_replay" "$M5_CHECKPOINT" "$M5_GOLDEN" "$work/half-w1" \
        --conversion "$M5_MOE_CONVERSION" --checkpoint-layers 1
    M5_REAL_REPLAY="$M5_GOLDEN" M5_STORED_REPLAY="$work/half-w1" PREFILL_FORWARD_TOKENS_BUDGET=2560 \
        bash "$pkg/scripts/galaxy.sh" python3 -m pytest "$pkg/tests/pipeline/test_blaze.py" -sq
)
```

For the single-matrix control use `projected` throughout, including the destination name.
The optional glibc settings let both ranks release large host allocations between layers.
The converted pipeline test allows seven hours for packing, verification and runtime checks.
The normal pipeline timeout stays at two hours. Neither timeout is a latency target.
Use the same CPU thread settings as the original replay. Add `--resume` to restart recording
from a saved boundary. Source hashes, conversion version and the parent replay must still match.
For a tail-only reference, use the same `--layer-tail-chunks` and `M5_REPLAY_TAIL_CHUNKS`
settings on both paths. Each retained layer starts with a digest of its verified primary and
correction weights in checkpoint order. Each rank compares that digest before uploading the layer
and releases the host matrices after the F1 block owns the packed weights. The plain comparison
and the serving loader do not opt into this mode.

## Check the predictions across a whole prompt

```bash
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python -m "$mod.scripts.control_report" \
    "$M5_CHECKPOINT" "$M5_GOLDEN" "$work/half-w1" --conversion half-w1 \
    --all-positions --output "$work/half-w1-quality.json"
```

Use the same CPU thread count used to record the original prompt. For an original made with 24 threads,
set both thread counts to 24. The exact checks before the first MoE are sensitive to FP32 reduction order.
For a replay with only the last layer table retained add `--layer-tail-chunks 1`.

The normal comparison checks the last prediction and the last 32 rows per chunk. Passing
`--all-positions` also compares the greedy next-token prediction at every position against
the original model on the same input tokens. Both projections run in batches of at most 128 rows.
The report counts all matches and separately counts matches where the top two original logits
differ by at least 1. It gives the largest original margin among changed predictions and its
zero-based position. This test measures the effect of the stored weights on the CPU graph.
Keep the independent device comparisons and full-state checks.

For repeated all-position tests, optionally set `M5_REFERENCE_TOP1` to a private
directory. On first use, the checker records only the CPU head's first-choice
token and FP32 gap to second place per position. Each entry covers the exact
ordered block of final norms, head weights, reference implementation and
PyTorch precision. It verifies the checksum before reuse. Keep the directory
unset to recompute every reference projection. The Galaxy head, final logits,
32-row windows and accuracy thresholds are identical in both modes.

Set `M5_REPLAY_ALL_POSITIONS=1` for the resident chain or two-rank real-prompt test to
check the Galaxy predictions too. The last stage runs the validation head on 32 rows per
sequence shard at a time, 20 times per full chunk. Each group of 128 predictions uses the
original token positions from the four shards. `Flash all predictions` reports greedy matches,
matches at a reference gap of at least 1, and the largest gap and position of any disagreement.
The test requires every position once and every high-margin choice correct. Each chunk has a
recorded final norm, even when only the last chunk has individual layer records. Validation runs
outside the timing interval.

In the same run, set `M5_HELD_OUT_REPLAY` to the independent 56,320-token CPU
recording made with `--layer-tail-chunks 1`. Keep `M5_REAL_REPLAY` on the 7,680-token
request. The same weights serve both prompts. Slot 7 takes the primary request and slot 8
takes the held-out request. With `M5_TIMED_TRACE=1`, slots 13 and 14 run the corresponding
requests from scratch through the trace and check live state against eager execution.
The long prompt checks the terminal token and 32-row window of all 22 chunks. Only the
last chunk has recorded per-layer state. With all-position validation enabled, the head also
checks all 56,320 predictions, including the 53,760 positions before that last chunk. Set
`M5_HELD_OUT_STORED_REPLAY` to include a second stored-weight reference. For a uniform
conversion its routed digests must match the primary replay before the mesh opens.
The two token sequences must differ and share the same checkpoint inputs. Held-out logs
use the `Flash held-out` prefix and any captured boundaries go under `held-out/`.

The same two prompts run with `PREFILL_FORWARD_TOKENS_BUDGET=10240` for F4.
Use the serving weights. Leave the F1-only profiler settings `M5_PROBE_F1`
and `M5_STAGE_PROFILE` unset. Each forward carries up to four consecutive
chunks for the same slot. The 7,680-token request takes one forward with
one empty lane. The 56,320-token request takes six forwards with two empty
lanes at the end. Exclude empty lanes from timing numerators and accuracy.
Use `M5_CHECK_F4_LAYERS=1` separately to compare four independent users
with the same first chunk and separate state.

During eager F4 validation the existing layer completion callback reads
each lane's live state before the next lane can overwrite it. The observer
restores token order in the routing table, checks all live residuals and
scores the validation head per chunk. The same request then runs on a
disjoint trace slot. No observer or per-layer state readback runs inside
the trace timer. Compare all state fields after replay and report the
checkpoint scores separately from trace parity.

```bash
unset M5_PROBE_F1 M5_STAGE_PROFILE M5_MOE_BALANCE M5_MOE_CONVERSION
unset M5_STORED_REPLAY M5_HELD_OUT_STORED_REPLAY M5_MOE_CALIBRATION M5_MOE_UP_RESIDUAL
export PREFILL_FLASH_ROUTED_CONVERSION=projected PREFILL_FORWARD_TOKENS_BUDGET=10240
export M5_REAL_REPLAY="$M5_GOLDEN" M5_HELD_OUT_REPLAY="$work/long"
export M5_REPLAY_TAIL_CHUNKS=3 M5_REPLAY_ALL_POSITIONS=1 M5_TIMED_TRACE=1
M5_EAGER_TIMING_RUNS=10 bash "$pkg/scripts/galaxy.sh" python3 -m pytest "$pkg/tests/pipeline/test_blaze.py" -sq
```

With a real prompt and `M5_TIMED_TRACE=1`, `M5_EAGER_TIMING_RUNS` also
sets the number of additional timed prompt replays after the first pass.
Each repetition checks the four exported slab addresses, captured input,
metadata and output where present, and retained bytes per bank in DRAM,
L1 and small L1. Both stages finish the same transfers before failing on
any drift. Verify the two `Flash stable` records per prompt alongside the
per-rank `Flash pipeline` timing records.

For a direct width comparison set `M5_CAPTURE_BOUNDARY` to a new private
directory for each run. Use the same checkpoint, prompts and conversion.
With the tail settings above this saves the BF16 residuals for layers
49–51 at offsets 0, 2,560 and 5,120 plus the held-out offset 53,760.
Pass `--boundaries "$work/f1" "$work/f4"` to `scripts.evidence` to score
all 12 pairs using the 1% serial limit and count byte-identical pairs.
This checks width agreement. Checkpoint accuracy is still required.

## Check both serving stages on recorded MoE inputs

Use the original 7,680-token prompt and a distinct 56,320-token prompt from the
same checkpoint. Set `M5_BLOCK_INPUTS`, `M5_GOLDEN` and `M5_CHECKPOINT` as for
the isolated run. Set `M5_MOE_EXTRA_REPLAYS` to one entry for the second prompt
with `inputs`, `golden` and `"start": 53760`. Each rank checks both manifests,
loads its 18 MoEs through the serving path and measures four separate batch-one
forwards per layer. The ranks rendezvous before measurement. Packing and cache
loads stay outside the timers.

```bash
unset M5_MOE_CONVERSION M5_MOE_CALIBRATION M5_MOE_UP_RESIDUAL
unset M5_STORED_REPLAY M5_HELD_OUT_STORED_REPLAY TT_METAL_FABRIC_DISABLE_INTERMESH_VC
export PREFILL_FORWARD_TOKENS_BUDGET=2560 MOE_PERF_BARRIER=1
M5_MOE_BALANCE=0 PREFILL_FLASH_ROUTED_CONVERSION=projected bash "$pkg/scripts/galaxy.sh" \
    python3 -m pytest "$pkg/tests/pipeline/test_moe.py" -sq
```

Repeat with `PREFILL_FLASH_ROUTED_CONVERSION=plain` for the control.
Each `Flash block` row includes the source, route and output hashes, per-chip
traffic, trace replays and per-program budgets. Match source, logical and
physical picks, router weights and dispatch traffic before comparing timings.
This test gates all 144 outputs against the original checkpoint. The separate
stored-weight checks above establish parity with what the device reads.

Set `M5_HELD_OUT_REPLAY` to the second prompt's `golden` directory. Run
both modes with separate rank logs to compare routing and per-program work. This command preserves logs for failed gates. The report
checks input identity, hashes, placement, the raw timing samples and the
four prior lengths before reporting deltas. It counts zero stored-weight
checks. Use the verified conversion test for that independent control.

```bash
for mode in plain projected; do
    M5_MOE_BALANCE=0 PREFILL_FLASH_ROUTED_CONVERSION="$mode" bash "$pkg/scripts/galaxy.sh" \
        bash -c 'rank=${OMPI_COMM_WORLD_RANK:-${PMI_RANK:?missing rank}}
                 exec python3 -m pytest "$1/tests/pipeline/test_moe.py" -sq \
                     > "$PREFILL_FLASH_ROUTED_CONVERSION-$rank.log" 2>&1' _ "$pkg" \
        || echo "Check $mode rank logs for failed gates"
done
python3 -m models.demos.nemochonk_flash_422b_a24b_preview.scripts.block_report \
    "$M5_CHECKPOINT" --compare-serving --moe-start 0 --moe-chunks 3 \
    --replay "$M5_GOLDEN" --moe-tail-replay "$M5_HELD_OUT_REPLAY" \
    --top projected-0.log --bottom projected-1.log \
    --moe-control-top plain-0.log --moe-control-bottom plain-1.log
```

To isolate expert placement, repeat the projected run above with
`M5_MOE_BALANCE=1` and save its logs as `remap-0.log` and `remap-1.log`.
Projected F1 serving uses this placement by default. F4 and plain weights keep
the original chip assignments. The two test commands above set `M5_MOE_BALANCE=0`
to hold placement fixed across conversions. When only one physical order
is cached, F1 and F4 can both use those projected weights. The comparison rejects
changed logical routes, coefficient bits or output bytes. Physical expert
IDs and link traffic can differ.

On the paired one-Galaxy F1 runs the median MoE call went from 1.533 to
1.471 ms. All five timing limits passed on 113 of 144 calls, up from 99.
Five real 7,680-token traces improved from 43,321 to 43,659 tokens/s warm
and from 33,265 to 33,937 including fill. One 56,320-token trace improved
from 41,948 to 43,328 tokens/s including fill. These are diagnostic rates.
The recorded layer, state and prediction scores matched between placements.
Both missed 11 high-margin choices on the short prompt and 141 on the long one.

To check the effect on the whole F1 pipeline, run
`tests/pipeline/test_blaze.py` twice with the same projected checkpoint,
prompts and trace settings. Set `M5_MOE_BALANCE=0` for the control and
`M5_MOE_BALANCE=1` for the candidate. Check the `Flash expert placement`
line on each rank for the selected order and 18 MoEs. Compare complete
chunk intervals and scoring results. The MoE-only times exclude the rest
of the stage and cannot establish a pipeline throughput improvement.
The placement comparison requires an F1 allocation. Leave the flag unset
for F4, including the serial calls that reuse its weights.

```bash
python3 -m models.demos.nemochonk_flash_422b_a24b_preview.scripts.block_report \
    "$M5_CHECKPOINT" --compare-serving-placement --moe-start 0 --moe-chunks 3 \
    --replay "$M5_GOLDEN" --moe-tail-replay "$M5_HELD_OUT_REPLAY" \
    --top remap-0.log --bottom remap-1.log \
    --moe-control-top projected-0.log --moe-control-bottom projected-1.log
```

## Stream the uniform conversion through the Blaze worker

The Blaze bring-up defaults to the single-matrix `projected` conversion on both
ranks. Set `PREFILL_FLASH_ROUTED_CONVERSION=plain` for the unmodified control.
The isolated `test_blocks.py` reference controls keep their own selection.
The loader applies the same rule to all 36 MoEs with the original expert order,
K split, matmul fidelity and BFP4_B packer. W1 and W2 each use one matrix and
one product. A fully active owner reads 378 MiB for 32 experts. The worker
rejects extra products through `PREFILL_FLASH_ROUTED_CONVERSION`.

For each input coordinate, the packer shares a power-of-two step across 16
outputs. The converter compares the ordinary step with a step half as large
and keeps the lower sum of squared errors, including any clipping. For W1,
it breaks exact rounding ties by reducing the error along the leading left
singular vector of the checkpoint's latent down projection. W2 uses the nearest
values on the selected grid. This rule needs no prompts, fitted weights or
layer-specific parameters. Verify accuracy against the original checkpoint
separately from agreement with the converted matrices.
The loader releases the host matrices after each flat gather batch. F1 and F4
reuse the same weight sources.
The optional `PREFILL_TTNN_CACHE` stores converted tensors in separate versioned folders
under the checkpoint and owner order. A warm cache hit needs no conversion. A missing
projection is rebuilt from the checkpoint even when the other one is present.
Allow about 213 GiB for all routed weights across both stages plus tensorbin metadata.
Keep the cache unset if space is limited.

The loader test reads one real expert per owner, compares every device value with the
CPU conversion, then repeats with warm and partially populated caches in a temporary
directory. It leaves any existing serving cache alone.

```bash
M5_RANK=0 bash "$launcher" --half top -- "$pkg/tests/layers/test_moe_sources.py" -k projected -sq
M5_RANK=1 bash "$launcher" --half bottom -- "$pkg/tests/layers/test_moe_sources.py" -k projected -sq
```

For certification, unset `PREFILL_FLASH_ROUTED_CONVERSION` and use the verified
`M5_MOE_CONVERSION` replay above. It validates every layer digest before upload.
Do not mix a streaming conversion with a stored replay, offline calibration or
per-layer overrides. Verified replay jobs use their own source when no serving choice
is set. The bring-up default still needs to pass every original accuracy, timing and
end-to-end gate before release.

## Check resident routed weights on either stage

Use the same block inputs and independent replay as the isolated run. Set `M5_MOE_EXTRA_REPLAYS`
to one group containing the independent 53,760-token offset. Keep the per-layer override, calibration
and standard expert cache unset. Choose the same conversion as the isolated run, for example
`full-both` for a second term in both matrices. Run each half separately on the same Galaxy.

To time F1, export `M5_RESIDENT_TIMING=1 MOE_PERF_BARRIER=1` in the subshell on a
high-power device with the realtime profiler enabled. Each layer uses the isolated benchmark
and its original timing limits while loading. The fully loaded stage must reproduce each
timed F1 output bit for bit on both passes. These timings cover F1 during loading.
The packed F4 test checks outputs and memory use only.

Set `M5_RESIDENT_CHAIN=1` to reuse the loaded weights for a separate batch-one stage check.
Use the original 7,680-token `M5_GOLDEN` replay. First check all 26 local layers independently
on their recorded first-chunk inputs in slot 15, including each residual stream and live state.
Then chain the same 26 layers on three consecutive chunks in slot 7. Stage 0 starts with token IDs. Stage 1 starts each chunk with the original CPU
residual entering layer 26. Both retain their own cache and recurrent state. Check all live hidden
rows and state after every layer, and report routing overlap. Stage 1 also checks the last-token
prediction and all preselected high-margin positions in the last 32 rows of each chunk.
This isolates error within each tray. The two-rank test separately checks the actual link and
cumulative error across all 52 layers.

To replay the actual layer 25 outputs across two separate stage runs, set
`M5_RESIDENT_BOUNDARY_DIR` to the same new directory on both ranks, with
`M5_RESIDENT_CHAIN=1`. Run rank 0 first. It writes the BF16 output of each chunk and
publishes a manifest after the last chunk. Rank 1 checks the prompt, conversion,
order, shape and each file digest, then uploads the streams with the same SP and TP
partitioning. It runs the independent short control on slot 7 and the saved handoff on
slot 9. To include a second recording set `M5_HELD_OUT_REPLAY` on both ranks.
Both process its full prefix in slot 8. Check the final 32 logits on each chunk and
all available layer boundaries on its last chunk. Set `M5_REPLAY_ALL_POSITIONS=1` to
score every prediction on both prompts. The 3 + 22 chunks use about 2 GiB
of private scratch. This diagnostic excludes link transfer and throughput timing.

```bash
(
    unset M5_MOE_CALIBRATION M5_MOE_UP_RESIDUAL PREFILL_TTNN_CACHE
    export M5_MOE_CONVERSION=half-w1
    for rank in 0 1; do
        half=top
        if [ "$rank" = 1 ]; then half=bottom; fi
        M5_RANK="$rank" bash models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh \
            --half "$half" -- "$pkg/tests/layers/test_moe_resident.py" -sq || exit 1
    done
)
```

Keep all 26 layers and 16 full-length slots resident while exercising all 18 routed layers.
The test checks that F1 and F4 share packed tensors and each width has one workspace. It runs
the four inputs separately and together, scores every lane against both references in FP64,
then repeats the sequence to check hashes and per-bank allocations. The packed inputs probe
the MoE independently of attention state. Check slot isolation and cache contents in the
two-stage tests.

## Qualify short and held-out F1 replays

Use the same checkpoint and conversion for both prompts. In the resident run, save one
complete log per rank and use the same new boundary directory. In the distributed run,
save the complete tt-run output. The two reports are separate. Supply only the log options
available so far.

```bash
python -m "$mod.scripts.evidence" "$results" --checkpoint "$M5_CHECKPOINT" \
    --resident "$work/top.log" "$work/bottom.log" --f1 "$work/blaze-f1.log" --f4 "$work/blaze-f4.log"
```

Check `resident.qualification` for sequential handoff. Use `F1.qualification` and
`F4.qualification` to check the live runs at each width.
Each requires 7,680 and 56,320 input positions, the original 32-row windows, all-position
prediction counts and every retained layer score. Check all three short chunks and the last
long chunk. Compare the exact 36 routed layer IDs with the checkpoint at each retained
offset, including the stored-weight comparison when supplied. Each router selects 25,600
token-expert pairs. Overlap with the original selections is diagnostic. The sequential
path requires matching stage boundary hashes. The live path requires exact trace-state
comparisons on both ranks. These fields summarize prompt accuracy only. Check the overall
test exit, isolated layers, timing limits, capacity and serving evidence separately.

The suite summary tracks all nine invocations in `scripts/verify.sh`, including scaled FP8
sparse attention and the recurrent scans on both halves. A missing or partial XML result
keeps that suite open.

Each 4×4 block suite also runs `test_flash_projection_plans`. It checks the GDP input,
dense W1, the seven fused reduce-scatter projections and both cache formats on layers 0
and 3. F4 must select the same projection plans for each of its four lanes. Capture must
match eager selection and replay must reuse the compiled programs. A separate F1 control
covers the optional gathered QKV projection. The test checks program selection only.
Use the block and prompt tests for numerical checks and timing.
