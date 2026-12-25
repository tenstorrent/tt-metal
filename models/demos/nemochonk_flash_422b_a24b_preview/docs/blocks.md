# Block timing, capacity and roofline

[Flash prefill](../README.md) · [Environment and setup](../README.md#reproduce-the-results)

Time a full 2,560-token call before timing a chain. Match the prior KV length,
active users, expert layout and fabric payload in each pair. See
[expert conversion](moe.md) for the stored-weight and original references.
The analytical roofline is an upper bound. The independent
[Blaze timing gate](blaze.md#compare-the-56320-token-performance-runs)
uses the measured configuration.

- [Batch-one block performance](#batch-one-block-performance)
- [Run a complete batch-one comparison](#run-a-complete-batch-one-comparison)
- [Comparing expert placement](#comparing-expert-placement)
- [Interpreting matched timing runs](#interpreting-matched-timing-runs)
- [Wide residuals and normalization](#wide-residuals-and-normalization)
- [Three-update GDP packing](#three-update-gdp-packing)
- [GDP chunk summary](#gdp-chunk-summary)
- [GDP scan comparison](#gdp-scan-comparison)
- [One FP32 state for both scan views](#one-fp32-state-for-both-scan-views)
- [GDP relay placement](#gdp-relay-placement)
- [GDP relay output and state widths](#gdp-relay-output-and-state-widths)
- [Performance and capacity](#performance-and-capacity)
- [Check the full schedule](#check-the-full-schedule)
- [Inspect isolated device profiles](#inspect-isolated-device-profiles)
- [Measure each block within a pipeline stage](#measure-each-block-within-a-pipeline-stage)
- [Sparse attention transport](#sparse-attention-transport)
- [DSA projection comparison](#dsa-projection-comparison)
- [Fabric payload and MoE timing](#fabric-payload-and-moe-timing)

## Batch-one block performance

Generate inputs from at least 2,560 real token IDs from the reference prompt. The recorder checks every checkpoint file against the replay manifest before extracting the block inputs. Keep the replay and derived tensors private.

```bash
python -m "$mod.reference.golden" "$M5_CHECKPOINT" "$work/replay" --token-file "$token_file" --chunk-size 2560 --layer-records-only
export M5_BLOCK_INPUTS="$work/inputs" M5_PROFILE_DIR="$work/profiles"
python -m "$mod.scripts.block_inputs" "$M5_CHECKPOINT" "$work/replay" "$M5_BLOCK_INPUTS" --routed-bfp4
bash models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh --half top -- "$pkg/tests/perf/test_blocks.py" -sq
```

Set `work` to an empty working directory and `token_file` to a JSON array of IDs. Each case runs on one 4×4 line × ring half at high power with two links. Use `-k ffn0`, `-k gdp2`, `-k dsa3`, `-k moe5` or `-k moe41` to isolate a case. Each `Flash block` JSON line contains timings, reference comparisons, and measured and allowed microseconds. The test saves the median device profile to `M5_PROFILE_DIR` when set.

| Block | Metric | Acceptance limit |
|---|---|---|
| FFN L0 | Median of seven device sums, slowest chip per program | 800 µs |
| GDP L2 | Synchronized trace, empty and 1,600 prior | 1.32 and 1.36 ms |
| DSA L3 | Synchronized trace, empty, 51,200, 512,000 and 1,044,480 prior | 1.30, 1.95, 4.95 and 7.20 ms |
| MoE L5 and L41 | Synchronized trace with balanced and skewed routing | 2.65 ms each |
| MoE operator checks | Head, dispatch, experts with combine, tail | 350, 110, 2,050 and 120 µs |

For F1, the lower stage uses the shared block's `shared_flat_cores` combine placement. On the same 18 inputs this reduced the layer 40 tail from 127.5 to 90.7 µs. The sum of lower-stage MoE traces rose from 27.30 to 27.75 ms, still below the upper stage's 27.90 ms. The other 18 layers and F4 allocations retain the default placement. Rerun on both halves after a topology or dispatch change.

These are engineering targets. Each trace uses a warm replay and the median of 15 synchronized replays. Each case also reports the donor harness's single trace and eager samples. The GLM 5.3 FFN reference measured 357 µs on this topology. Scaling by two HiFi4 projections of 5,632 × 22,528 versus three HiFi2 projections of 6,144 × 12,288 gives 800 µs. K3.1 gates its SP4×TP4 KDA trace at 1.025 ms with a 3% tolerance. Flash has three updates per token and 64 value channels. The sparse comparison uses the same populated prefix generator as K3.1 and GLM. It checks for diverse historical hits. On this mesh a fully active MoE owner reads 396.36 MB of BFP4_B weights per layer. The expert limit requires at least 193 GB/s of useful weight reads. Layer 41 also tests skewed routing. Compare each output to the raw checkpoint and to the packed BFP4_B CPU result separately. The profiler inserts one mesh barrier before the block. A slow chip in one program can delay the following program on its peers.

For a three-chunk stress run, prepare the replay above with at least 7,680 tokens. Use the same checkpoint and original 2,560-token boundaries. Each measurement runs one chunk and has its own CPU reference. The adapter can reuse routed tensorbins under `PREFILL_TTNN_CACHE` when that variable is set.

```bash
for start in 2560 5120; do
    python -m "$mod.scripts.block_inputs" "$M5_CHECKPOINT" "$work/replay" "$M5_BLOCK_INPUTS" --start "$start" --layers 5 41 --routed-bfp4
done
for half in top bottom; do
    M5_MOE_CHUNKS=3 bash "$launcher" --half "$half" -- "$pkg/tests/perf/test_blocks.py" -k 'moe5 or moe41' -sq
done
```

On the original three inputs the 12 measurements across both tray halves met the trace and program limits. The layer 41 test still fails the original checkpoint gate on every input. Against the CPU calculation with stored BFP4_B weights, error was 2.02–2.12%. The checkpoint comparison measured 18.93–22.41%. The routing tests verify each token index and BF16 weight, per-chip regions, expert counts and padding. Repeated-token cases cover 1,023, 1,024, 1,025 and 2,560 live rows.

Each cold case requires PCC ≥ 0.99 and normalized RMS error ≤ 0.10 against the CPU block. Replaying from the same initial state must match the eager output exactly. The rotated GDP case times a rolling state, then reseeds the slot outside the clock for its exact comparison. A fixed prefix DSA timing does not qualify changing device metadata, service handoff or the complete model.

Run the controlled MoE check on the same fixture set to separate assignment skew from expert weight traffic. It keeps the real BFP4_B projections and forces ten distinct selections per row with an identity test router. The balanced sweep changes the active experts per chip from 16 through 20, 24 and 28 to 32. Every point has the same per-token destination chips, 1,600 assignments and 64 padded row tiles per chip. All five cases occupy each trial position once. The `Flash weight response` record fits a line to the five median routed times and reports the largest deviation in µs. A positive slope gives an incremental weight rate that includes all per-expert overhead. This rate cannot establish DRAM saturation on its own. The separate skew sweep holds either 16 or 32 experts active per chip and moves up to 8,166 of the 25,600 assignments to one chip. The test checks every route, the device placement table and exact trace replay. Only the unmodified model counts toward checkpoint accuracy.

```bash
M5_RANK=0 bash "$launcher" --half top -- "$pkg/tests/perf/test_moe_load.py" -sq
M5_RANK=1 bash "$launcher" --half bottom -- "$pkg/tests/perf/test_moe_load.py" -sq
```

For K-split timing records the owner roofline compares the weight read for the maximum active expert count with the down projection's arithmetic on 48 of 120 cores, including each expert's final partial tile. The up and down groups overlap. The estimate omits padding beyond the counted tiles, activation traffic, collective waits and reduction overhead. Legacy reports without per-chip tile counts retain the whole-chip useful compute floor.

To estimate a second BFP4_B product over part of every routed W1, add `--project-w1-fraction 0.5` to
`scripts.roofline --mode F1 --context 2560 --owners <evidence.json>`. Use a split-down run with one
BFP4_B matrix per projection. The estimate leaves the recorded routing and `owner_floor` intact.
`projected_owner_floor` charges extra reads for active experts, proportionate work on the same 56 up
workers and resident bytes for all 32 local experts in each of the stage’s 18 MoE layers. The estimate
assumes even work and no additional synchronization. The optional fractions are 0.25, 0.5, 0.75 and 1.
A projected ceiling is an optimistic bound. Time any implementation separately and recheck capacity
with the extra weights resident. The slot count from `--free-mib` applies to the supplied measurement.

When all 36 MoEs include verified dispatch counters, the full block report also
includes `owner_roofline.serial_estimate`. For comparison across prior lengths,
call `scripts.block_report.owner_schedule` with one set of 36 raw rows keyed by layer
and, optionally, `extra_w1_fraction=0.5` on plain weights. The serial estimate adds
the payload on each dispatch's busiest directed link at 25 GB/s, plus the GDP
recurrence and DSA score and attention work omitted by the projection model.
It overlaps the GDP scan arithmetic with one write and read of the spilled term.
The scan estimate assumes all 16 chips can sustain four times the HiFi4 rate.
The model excludes other collectives, launch overhead and state traffic.
It assumes separate phases with no overlap between layers. The slower stage sets
the steady-state estimate in tokens/s, calculated as 2,560,000 divided by
`slow_stage_ms`. Treat this as a diagnostic. Compare measured throughput on
the same prompt, prior KV length, forwarding width, trace mode and device layout.
Report throughput including pipeline fill separately from warm throughput.
Block timing gates and accuracy requirements still apply.

### Run a complete batch-one comparison

The `qualify_blocks` runner uses the shared 4×4 launcher and the same pytest cases as a manual run. Prepare all 52 input files once with `--all-blocks --routed-bfp4`. For three MoE chunks also generate the 36 routed inputs at offsets 2,560 and 5,120 as in the full schedule below. Set `M5_GOLDEN` to that original CPU replay and `M5_BLOCK_INPUTS` to the resulting fixtures.

```bash
python -m "$mod.scripts.qualify_blocks" baseline --inputs-only
python -m "$mod.scripts.qualify_blocks" baseline "$work/baseline"
python -m "$mod.scripts.qualify_blocks" moe-gather "$work/moe-gather" --chunks 3
python -m "$mod.scripts.qualify_blocks" gdp-scan "$work/gdp-scan"
python -m "$mod.scripts.qualify_blocks" gdp-single "$work/gdp-forward"
python -m "$mod.scripts.qualify_blocks" gdp-single "$work/gdp-reverse" --candidate-first
python -m "$mod.scripts.qualify_blocks" dsa-packets "$work/dsa-packets"
```

Each command runs independently. The input check reads headers and verifies the recorded source, dtype, shape and checkpoint identity. It opens no device. A measurement needs a new output directory and a free Galaxy. The runner applies one change at a time. The MoE trials are `moe-gather`, `moe-schedule` and `moe-placement`. The GDP trials are `gdp-paths`, `gdp-direct`, `gdp-scan`, `gdp-width`, `gdp-single` and `gdp-resident`. The last uses the single-head control. The DSA trials are `dsa-packets` and `dsa-qkv`. QKV times its own scatter control with rebuilt cache state.

Each stage keeps its own log, JUnit XML and profiles. The runner rejects missing or repeated measurements, changed or overlapping tray assignments, skips and incomplete runs. For MoE it requires a profiling barrier, chip map and dispatch counts. A completed run writes `report.json` even when a timing or accuracy gate fails, then exits with a failure status. `gates_passed` describes the existing checks. Review the paired replay spread separately before selecting a faster implementation.

### Comparing expert placement

```bash
python -m "$mod.scripts.qualify_blocks" moe-placement "$work/moe-placement" --chunks 3
```

For a single block set `M5_MOE_BALANCE=1` in `test_blocks.py`'s environment. This experiment assigns the 512 experts to 16 owners of 32 slots each using only the checkpoint's gate rows. It separates similar rows, which can select the same tokens. The router uses the original order for logits, tie-breaking and weight normalization. One additional uint16 tile per layer and chip maps the selected IDs to physical slots. The four joint routing-row builders use that table before sending the rows to dispatch and combine. All owners still use the existing flat BFP4_B weights, kernels and activation. This adds no per-user state.

Compare the ordered checkpoint IDs, BF16 routing weights and output bytes for every layer and position. Physical IDs, chip loads and packet paths can change. Both runs must pass their usual original-weight and storage checks.

For projected BFP4_B either width can populate an empty cache first. With a
complete batch the loader prefers the native order, otherwise it reassembles
the other order's host shards in memory. It opens each needed tensorbin once
per gather batch. An unavailable batch falls back to the same conversion in
the requested order. Plain and projected caches remain separate.

### Interpreting matched timing runs

`scripts.block_report` reports the replay spread for every isolated family, stage and input offset. For each call it sorts all 15 synchronized trace samples. It adds the fourth, eighth and twelfth values separately across the assigned layers. These three sums describe repeatability of isolated timings. They do not predict a distribution of full-stage or prompt times. The seven FFN device samples and five MoE program samples keep their existing gates.

Use `--candidate-first` for a second paired run if replay ranges overlap. It reverses both stage launches together and preserves the labels in the report. Check `run_order` and the sign of the change on each stage in both orders. Only trials with two separate launches accept this flag.

The GDP, MoE, QKV and KV packet comparisons include `replay_comparison`. Inspect each stage and start. A group is faster when the candidate upper quartile sum is below the control lower quartile sum. The reverse is slower. Overlap calls for another measurement when the difference matters. A shifted gather timing in the packet comparison is a negative control and earns no speedup credit. This diagnostic has no effect on the original timing or accuracy thresholds.

Read `timing_passes`, `original_passes` and `stored_passes` with their separate denominators. The original CPU reference covers every MoE offset and the initial GDP and DSA chunk. The stored-weight check applies only to MoE. A faster schedule can still fail a component budget or miss raw checkpoint accuracy. Compare the same traced workload on both halves and check the applicable state, route and output comparisons before adopting any change.

### Wide residuals and normalization

Each decoder block mixes the three TP-local streams and passes the result to the shared distributed RMSNorm. For B1 the short-lived BF16 mixture uses 640 × 1,408 × 2 bytes per chip. Reserve the persistent RMSNorm semaphores before allocating that slice in L1 so the GDP relay can still allocate its circular buffers. Packed F4, the final unsharded read, residual writes and all persistent user data keep their original placement.

Run `tests/blocks/test_wide.py` for exact BF16 and FP32 comparisons with the DRAM path under trace. For each stage, `stage_profile` uses `wide_mix_l1` in the host timing file to count four DRAM slices per decoder read with staging or six in historical runs. This removes 220 MiB of modeled traffic per chip over 64 reads.

In each of 18 MoE layers per stage the attention and shortcut readers use different coefficients on the same three incoming streams. F1 reads the streams once, forms two BF16 mixtures in L1 and applies both original RMSNorms before attention. The second mixture costs 1.72 MiB of temporary L1 per chip. The normalized shortcut stays in DRAM until the MoE call. No slot allocation changes. With BF16 residuals the 18 saved reads of three streams remove another 92.81 MiB of modeled DRAM traffic per chip per stage.

For the timing comparison repeat the same F1 `test_blaze` profile with `M5_SEPARATE_SHORTCUT_READ=1` and a fresh `M5_STAGE_PROFILE` directory. Require identical prompt, rank placement, trace mode and output checks. Verify `shared_shortcut_read` in each rank file. The profiler expects 46 mixture calls with sharing and 64 without, with 64 normalizations in either case. Compare both stage times as well as `read_parts` before attributing a speedup.

### Three-update GDP packing

The Flash packer feeds the shared K3.1 recurrence. A 32-token input tile yields three chronological tiles. Q uses just the last update and log-decay just the first, so the reader clears their unused rows. The reader also clears all padded V columns and partial tiles. Full K, unpadded V and beta tiles overwrite every element and skip the clear. At 640 local rows this avoids 1,460 clears of 6 KiB per chip per call. The packed F4 call packs a full stripe and the KDA bounds mask the live rows. Run `tests/blocks/test_scan_pack.py` on both halves to check exact outputs, boundary lengths and traced timing.

F1 uses direct preparation by default. Use `M5_GDP_DIRECT_PREP=0` in the isolated block test for the original packed control. The K3.1 preparation kernels consume 640 BF16 convolution rows in their original owner order. The reader expands Q, V, decay and beta. The writer expands K. Each holds the last 32-token group across two-item compute batches. The seven terms, HiFi4 preparation, FP32 state, relay and slot ownership stay the same. The additional 26 BF16 scratch tiles per worker are temporary. The scalar gate uses six fewer tiles. No expanded inputs survive in interleaved L1.

For a full chunk, source reads, pack writes and preparation reads are 5,360 + 8,760 + 10,080 tiles per chip with packing. Direct preparation reads 240 groups × 26 tiles. This models a reduction from 47.27 to 12.19 MiB of input transfers. It excludes local copies, clears, term writes and compute. Compare `pack_prepare_saved_ms` and the independent `trace_saved_ms` per stage. The full-stage profile records `gdp_direct_prep` and checks the pack count for each GDP call.

Run `tests/blocks/test_scan_pack.py` and `tests/blocks/test_gdp_state.py` on both halves. Check all seven terms against the packed path and require exact replayed outputs and state, including slots that were idle. Use identical inputs for the two modes.

```bash
for rank in 0 1; do
    half=top
    if [ "$rank" -eq 1 ]; then half=bottom; fi
    for direct in 0 1; do
        M5_GDP_DIRECT_PREP="$direct" M5_GDP_PLACEMENT=standard M5_PARALLEL_GDP_SCAN=0 \
            M5_SWEEP_BLOCKS=1 M5_RANK="$rank" bash "$launcher" --half "$half" -- \
            "$pkg/tests/perf/test_blocks.py" -k gdp -sq > "$work/prep-$direct-$half.log" 2>&1 || exit 1
    done
done
python -m "$mod.scripts.block_report" "$M5_CHECKPOINT" --replay "$work/replay" \
    --top "$work/prep-1-top.log" --bottom "$work/prep-1-bottom.log" \
    --gdp-control-top "$work/prep-0-top.log" --gdp-control-bottom "$work/prep-0-bottom.log"
```

### GDP chunk summary

The F1 scan uses K3.1’s value-block split. When the summary emits per-chunk outputs, with one value tile per worker, FP32 `k_dec_t` in L1 and BF16 `final_decay` in DRAM, its writer can use the recurrence’s second multicast path. The reader multicasts `kd`, `t_inv`, `q_decay` and `intra`. The writer delivers the two state-update operands up to one chunk ahead. For a 128-wide head, each path carries 24 KiB of shared inputs per 32 updates. This splits the former 48 KiB across two NoCs. The total payload and FP32 carry are unchanged.

Run `tests/ttnn/integration_tests/kda/test_summarize_chunk_recurrence_mesh.py -k 'galaxy4x4 and spilled_decay'` on each stage. It checks both summary slots against a CPU oracle, then compares every defined term and final transform bit for bit with the DRAM placement under trace. Cases include inactive ranks, one chunk and a restart after the first chunk. Use the 2,560-token GDP block timing and the per-layer scan time to measure the effect.

### GDP scan comparison

The shared K3.1 scan advances two states per value tile, one from zero and one from the identity. F1 uses 96 workers, giving each seed its own worker. F4 keeps the 48-worker path. Set `M5_PARALLEL_GDP_SCAN=0` for the serial control in isolated tests. Both workers use the same per-head multicast. At a sequence boundary the identity worker sends its four FP32 state tiles to its partner. The partner writes the original packed relay input and final state. No additional user state persists. The FP32 state, BF16 packet and matrix fidelity settings stay fixed.

Run `tests/ttnn/integration_tests/kda/test_summarize_chunk_recurrence_mesh.py -k emitted_summary_with_spilled_decay_under_trace` and the Flash `tests/blocks/test_gdp_state.py -k gdp_relay_trace` on each stage first. Use the all-layer input fixtures below for paired timing runs. Collect the logs on otherwise idle hardware with both halves using the same checkpoint and replay.

```bash
for rank in 0 1; do
    half=top
    if [ "$rank" -eq 1 ]; then half=bottom; fi
    for parallel in 0 1; do
        M5_PARALLEL_GDP_SCAN="$parallel" M5_SWEEP_BLOCKS=1 M5_RANK="$rank" \
            bash "$launcher" --half "$half" -- "$pkg/tests/perf/test_blocks.py" -k gdp -sq \
            > "$work/gdp-$parallel-$half.log" 2>&1 || exit 1
    done
done
python -m "$mod.scripts.block_report" "$M5_CHECKPOINT" --replay "$work/replay" \
    --top "$work/gdp-1-top.log" --bottom "$work/gdp-1-bottom.log" \
    --serial-top "$work/gdp-0-top.log" --serial-bottom "$work/gdp-0-bottom.log"
```

The report requires 40 layers × two starts for each variant. Start 0 uses the CPU reference. Start 1,600 rotates the chunk across the SP boundary and uses a seeded continuation. Compare exact outputs, convolution history and recurrent states from all 16 owners outside the timed region. Keep the opt-in path experimental until all comparisons pass, the scan gets faster, and both stages improve at both starts. Each full GDP call must also stay below the existing 1.32 ms and 1.36 ms limits respectively. Record the timing of the complete block alongside the scan because multicast and relay overlap can change.

### One FP32 state for both scan views

The K3.1 scan uses a matmul view for the recurrence and an exact UnpackToDest view for the published state. In the control, the packer applies each update to two FP32 buffers. `M5_GDP_SHARE_SCAN_STATE=1` gives both views the same L1 allocation. Only the matmul view receives the update. The exact view is published at each segment boundary, consumed before the next seed. This keeps the zero and identity paths independent, preserves HiFi4 and FP32 accumulation, and leaves the persistent user slots and relay width unchanged.

On the 4×4 planner the serial scan drops one 32 KiB buffer from each of 48 workers. The parallel scan drops one 16 KiB buffer from each of 96 workers. Both free 1.5 MiB per chip. A full local scan updates 12 heads × two paths × 128 × 128 FP32 values 60 times, reducing the modeled L1 update writes from 180 to 90 MiB per chip. A fresh seed costs another 1.5 MiB per copy and the rank with a separated tail seeds twice. The modeled byte counts exclude input reads, the peer exchange and output publication.

Run `tests/ttnn/integration_tests/kda/test_summarize_chunk_recurrence_mesh.py -k spilled_decay` for the shared primitive. Compare all live terms, both transitions and the clipped and empty intervals. Run `tests/blocks/test_gdp_state.py` on both stages to check slot reuse and continuation. Then compare the two storage modes with identical settings.

```bash
for rank in 0 1; do
    half=top
    if [ "$rank" -eq 1 ]; then half=bottom; fi
    for shared in 0 1; do
        M5_GDP_SHARE_SCAN_STATE="$shared" M5_GDP_COMPACT_STATE=0 M5_GDP_DIRECT_PREP=0 \
            M5_GDP_PLACEMENT=standard M5_PARALLEL_GDP_SCAN=0 M5_SWEEP_BLOCKS=1 M5_RANK="$rank" \
            bash "$launcher" --half "$half" -- "$pkg/tests/perf/test_blocks.py" -k gdp -sq \
            > "$work/scan-state-$shared-$half.log" 2>&1 || exit 1
    done
done
python -m "$mod.scripts.block_report" "$M5_CHECKPOINT" --replay "$work/replay" \
    --top "$work/scan-state-1-top.log" --bottom "$work/scan-state-1-bottom.log" \
    --gdp-control-top "$work/scan-state-0-top.log" --gdp-control-bottom "$work/scan-state-0-bottom.log"
```

Compare `scan_saved_ms` and `trace_saved_ms` on both stages at 0 and 1,600 prior tokens. Check `scan_state_per_call` against the captured allocation graphs. Repeat with parallel workers under a separate log directory. Require 40 first-chunk comparisons, all 80 matched outputs and states, all existing timing limits and lower full trace totals before promotion.

### GDP relay placement

The F1 runtime and isolated block tests use one head per relay worker on a 12×10 grid. F4 retains two heads per worker, including single-chunk replays on an F4 allocation. Smaller grids keep the standard relay. Set `M5_GDP_PLACEMENT=standard` for the isolated two-head control. Use the same placement for both sides of a preparation, scan or state-width trial. Keep final decay in DRAM for both defaults.

On a 12×10 worker grid, compare three placements with a fixed number of summary workers. The standard K3.1 relay uses six relay workers, two heads per worker and 256 KiB of landing space per worker. The single-head placement uses twelve workers and 128 KiB each. Both have 72 correction workers and keep the same six preparation results in L1. The resident placement uses the single-head relay and keeps the seventh result, final decay, on chip as well.

The landing area is temporary. Each head still has one entry and one final slot and the same owner for persistent state. On the mock 4×4, the one-head relay saved 128 KiB per core and the final decay used 48 KiB of that. Keeping the decay in L1 avoids a modeled 5.625 MiB write and read per chip per call. The fully resident layout uses the K3.1 reader for all seven terms. The spilled layout also uses the writer’s NoC. Check scan time as well as the preparation and relay kernels before attributing a change to DRAM.

Run `tests/perf/test_projection_plans.py` for all 48 combinations of preparation, relay width, placement, scan storage and worker count, then the device comparisons in the preceding section. For a controlled placement sweep use the same all-layer fixtures.

```bash
for rank in 0 1; do
    half=top
    if [ "$rank" -eq 1 ]; then half=bottom; fi
    for placement in standard single resident; do
        M5_GDP_PLACEMENT="$placement" M5_PARALLEL_GDP_SCAN=0 M5_SWEEP_BLOCKS=1 M5_RANK="$rank" \
            bash "$launcher" --half "$half" -- "$pkg/tests/perf/test_blocks.py" -k gdp -sq \
            > "$work/gdp-$placement-$half.log" 2>&1 || exit 1
    done
done
control=standard
for placement in single resident; do
    python -m "$mod.scripts.block_report" "$M5_CHECKPOINT" --replay "$work/replay" \
        --top "$work/gdp-$placement-top.log" --bottom "$work/gdp-$placement-bottom.log" \
        --gdp-control-top "$work/gdp-$control-top.log" --gdp-control-bottom "$work/gdp-$control-bottom.log" || exit 1
    control=$placement
done
```

Each comparison accepts one change in preparation mode, relay width, placement, scan storage or worker count. Check all 40 CPU comparisons, 80 paired outputs and state digests, all existing timing gates and the totals at each start on each stage. Repeat with 96 workers in a separate log directory. Retain the standard placement until the complete GDP traces improve on both stages.

### GDP relay output and state widths

The K3.1 relay forms `F(0) + (F(I) − F(0)) @ seed`. Flash uses only the leading 64 corrected columns. Each correction worker accumulates two output tiles over all four K tiles. On 12 padded heads × 1,920 local update rows this removes 5,760 of 11,520 tile products per chip and frees 8 KiB per correction worker. This correction is already enabled.

F1 uses the 64-column relay with direct preparation and the 96-worker scan. F4 keeps the square relay. Set `M5_GDP_COMPACT_STATE=0` in the isolated test for the square control. The compact relay reads the 128×64 FP32 slab directly. It sends two tile columns per head, returns the final state to its owner, and skips the initial pad and final slice. Each column of `S + E @ S + B` depends only on the corresponding column of S and B. The reduction, E and the stored transformations stay 128 wide. The entry landing buffer must still accommodate the square E for a separated tail. Persistent storage, ownership and the gated Kimi path stay the same.

On four SP lines, each 16,384-byte column uses payloads of 7,232, 7,232 and 1,920 bytes. Each line sends 12 heads around four ranks and returns nine to remote owners. A continuation first brings nine remote entries to the starting rank. The 128-column control sends 14.25 MiB on a new request and 16.5 MiB on a continuation per 4×4 call. The candidate sends 7.125 and 8.25 MiB. `relay_model_per_call` also counts physical hops across the line, including SP3 → SP0. Its serialization floor assumes 25 GB/s per lane and excludes packet headers, control and synchronization. Measure both the relay interval and the whole trace.

Run `models/demos/deepseek_v3_d_p/tests/kda/components/test_relay_chunk_scan.py -k 'galaxy4x4 and raw_output'` on each 4×4 stage. It checks the independent reference, compares 32, 64 and 96 raw columns with a 128-column call, checks the active FP32 slab entry on each owner and verifies both guard slots. Check both streamed and L1 layouts, then run `tests/blocks/test_gdp_state.py` with the Flash inputs.

```bash
for rank in 0 1; do
    half=top
    if [ "$rank" -eq 1 ]; then half=bottom; fi
    for compact in 0 1; do
        M5_GDP_COMPACT_STATE="$compact" M5_GDP_DIRECT_PREP=1 M5_GDP_PLACEMENT=standard \
            M5_PARALLEL_GDP_SCAN=1 M5_SWEEP_BLOCKS=1 M5_RANK="$rank" \
            bash "$launcher" --half "$half" -- "$pkg/tests/perf/test_blocks.py" -k gdp -sq \
            > "$work/state-$compact-$half.log" 2>&1 || exit 1
    done
done
python -m "$mod.scripts.block_report" "$M5_CHECKPOINT" --replay "$work/replay" \
    --top "$work/state-1-top.log" --bottom "$work/state-1-bottom.log" \
    --gdp-control-top "$work/state-0-top.log" --gdp-control-bottom "$work/state-0-bottom.log"
```

Compare `projection_saved_ms` (includes the input pad), `relay_saved_ms` (includes state publication and the output slice) and `trace_saved_ms` independently. Require 40 first-chunk reference passes, identical activations, projection plans, outputs, carries and taps for all 80 pairs, unchanged timing gates and lower complete GDP trace totals at both starts on both stages before enabling.

## Performance and capacity

```bash
python "$pkg/scripts/roofline.py" --mode AABC --context 1048576 --users 16 --free-mib 700 680
python "$pkg/scripts/roofline.py" --mode F1 --context 7680 --conversion full-both
```

Use `--conversion` to charge the extra W1 and W2 products and bytes in the aggregate model.
Each of the 18 MoE layers stores 32 experts per chip. Across the stage, a bank holds 850.50 MiB
for plain BFP4_B, 1,063.125 MiB for half W1 or 1,701 MiB for full W1 + W2. These weights are
shared by F1 and F4. `--expert-reads` changes traffic only. Combine and dispatch send the same
number of tokens. The aggregate comparison uses the supplied effective rate for all products.
Use the separate owner report for worker partitioning, LoFi and actual routing. With
`--owners`, project a conversion only from a plain, uncorrected BFP4_B run.

Supply the minimum **remaining MiB per DRAM bank** for each stage after weights, program buffers, peak scratch, traces and reserve. The example budgets are hypothetical. The lower stage limit sets service capacity. Sixteen full-depth slots measured 644.08 MiB per bank for F1 or 684.07 MiB for F4 state alone. The difference from the estimated slab bytes was 4 KiB per bank on both stages. F4 modes AAAA, AAAB, AABB, AABC and ABCD describe contiguous chunks of one to four users ending at the requested context. These are analytical estimates. The compute, DRAM, SP and seam rates are assumptions. The calculation omits staging overhead, padding work, synchronization and imbalance.

## Check the full schedule

For a full batch-one sweep, prepare a reference for each of the 52 layers. Run on both halves so each of the 92 blocks is timed where its weights live. This gives 168 measurements across four dense FFNs, 36 MoEs, 40 GDPs with two starts and 12 DSAs with four starts. GDP uses real first-chunk inputs and a rotated continuation. DSA uses real first-chunk inputs and the shared seeded generator for the three populated histories. The last aligned full chunk ends at 1,047,040. The direct 1,536-token tail and the serving cut at 1,048,512 are eager correctness checks in `test_dsa_trace.py`. Set `M5_PROFILE_DIR` to keep the per-program breakdown of the median device sample. Pytest's `-k` selects families after the stage split.

```bash
python -m "$mod.scripts.block_inputs" "$M5_CHECKPOINT" "$work/replay" "$M5_BLOCK_INPUTS" --all-blocks --routed-bfp4
M5_SWEEP_BLOCKS=1 M5_RANK=0 bash "$launcher" --half top -- "$pkg/tests/perf/test_blocks.py" -sq
M5_SWEEP_BLOCKS=1 M5_RANK=1 bash "$launcher" --half bottom -- "$pkg/tests/perf/test_blocks.py" -sq
```

Save each stage's pytest output with `-s`. To reconstruct the timing gates, the separate accuracy checks, the DRAM and compute floors for the busiest MoE owners and the block-only rate estimates, run the following command. Each side accepts one or more logs. Missing, duplicate or wrong-stage cases invalidate the report. The rate estimate sums independent trace medians on each stage and uses the slower stage. It excludes residuals, socket transfers, pipeline fill and drain.

```bash
python -m "$mod.scripts.block_report" "$M5_CHECKPOINT" --replay "$work/replay" --top "$work/top.log" --bottom "$work/bottom.log"
```

The report also emits `reference_timings` in microseconds. It reads the 4×4 target tables used by the shared model tests in `deepseek_v3_d_p/tests/measure/stage_targets.py`. The host clocks use the fastest of ten eager calls and one synchronized replay. Keep the median of 15 warm replays for the Flash timing limits. A reference overrun flags a comparison to investigate. The checkpoint gates still use their original accuracy and timing limits.

Compare full-indexer DSA only at 51,200 and 512,000 prior tokens, and GDP with K3.1 at 1,600. The other prefixes have no matched source target. FFN compares seven device sums against GLM's ring × ring gate. The MoE program table uses the slowest chip per program on five replays. The Flash, Large 4 and GLM line × ring cases share the mesh topology. GLM and K3.1 host targets use ring × ring. The cases use different weights and routing loads. The report shows the layer IDs above each upper limit, and separately those faster than two-sided bands. With `MOE_PERF_BARRIER=0` it omits the program comparison. Older logs leave the barrier flag unknown.

Use the same 2,560-token CPU records to test all 36 MoE layers, one input per layer. The conversion control keeps the original inputs, expert IDs, routing weights and shared path fixed. It reports the storage error at the MoE output and after each of the three residual writes. Each device case checks placement, the checkpoint result, the stored-weight reference and the four program times independently.

```bash
python -m "$mod.scripts.block_inputs" "$M5_CHECKPOINT" "$work/replay" "$M5_BLOCK_INPUTS" --all-moe --routed-bfp4
M5_SWEEP_MOE_LAYERS=1 M5_RANK=0 bash "$launcher" --half top -- "$pkg/tests/perf/test_blocks.py" -sq
M5_SWEEP_MOE_LAYERS=1 M5_RANK=1 bash "$launcher" --half bottom -- "$pkg/tests/perf/test_blocks.py" -sq
```

For all 108 calls, use a three-chunk CPU replay and repeat the same MoE on distinct recorded inputs. Pass `--moe-start 0 --moe-chunks 3` to the report. These are three batch-one calls. The report matches by layer and offset even when log order differs. It gives the between-input range for each layer, the slowest-chip program medians across calls, the active-expert and tile peaks and separate timing, raw and packed counts. No end-to-end rate is inferred from MoE alone.

```bash
for start in 0 2560 5120; do
    python -m "$mod.scripts.block_inputs" "$M5_CHECKPOINT" "$work/replay" "$M5_BLOCK_INPUTS" \
        --start "$start" --all-moe --routed-bfp4
done
for rank in 0 1; do
    half=top
    if [ "$rank" -eq 1 ]; then half=bottom; fi
    M5_SWEEP_MOE_LAYERS=1 M5_RANK="$rank" M5_MOE_START=0 M5_MOE_CHUNKS=3 \
        bash "$launcher" --half "$half" -- "$pkg/tests/perf/test_blocks.py" -sq > "$work/moe-$half.log" 2>&1
done
python -m "$mod.scripts.block_report" "$M5_CHECKPOINT" --moe-start 0 --moe-chunks 3 --replay "$work/replay" \
    --top "$work/moe-top.log" --bottom "$work/moe-bottom.log"
```

The optional F1 head gathers the TP-sharded shortcut and shared input over the existing ring. The default still gathers the shared input separately. Only the isolated MoE benchmark honors `M5_HEAD_GATHER=1`. On each half, first run the exact output test, then repeat the 108-call sweep with the same fixtures, fabric payload and clocks. Use control logs from this build so both paths have route and output hashes.

```bash
for rank in 0 1; do
    half=top
    if [ "$rank" -eq 1 ]; then half=bottom; fi
    bash "$launcher" --half "$half" -- "$pkg/tests/blocks/test_moe.py" -k two_input_head -sq
    M5_HEAD_GATHER=1 M5_SWEEP_MOE_LAYERS=1 M5_RANK="$rank" M5_MOE_START=0 M5_MOE_CHUNKS=3 \
        bash "$launcher" --half "$half" -- "$pkg/tests/perf/test_blocks.py" -sq > "$work/paired-$half.log" 2>&1
done
python -m "$mod.scripts.block_report" "$M5_CHECKPOINT" --moe-start 0 --moe-chunks 3 --replay "$work/replay" \
    --top "$work/paired-top.log" --bottom "$work/paired-bottom.log" \
    --separate-top "$work/moe-top.log" --separate-bottom "$work/moe-bottom.log"
```

Compare paired whole-call trace medians and both stage sums at each offset. Check the 350 µs head limit independently, including when the head moves both inputs. The bandwidth model for the two-input path removes one full-width BF16 write and read per chip (13.75 MiB per call). The ring still carries three remote copies of each local TP shard. A traffic reduction alone does not establish a speedup.

F1 uses the two-expert schedule from `mstaletovic/flat-expert-ksplit` at `25184ecc211` on both stages for BFP4_B. Packed F4 and the BF8 control keep their previous schedule. The isolated comparison sets `M5_MOE_PIN_TWO=0` to run the single-expert control. The two-expert schedule changes the order of expert work. It keeps the same router, up and down matrices, BFP4_B packing, LoFi products, BF16 reduction traffic and two resident weight regions. Each long run uses one region in turn. Small loads use the other. Both projections read once per active expert.

```bash
for rank in 0 1; do
    half=top
    if [ "$rank" -eq 1 ]; then half=bottom; fi
    M5_RANK="$rank" bash "$launcher" --half "$half" -- "$pkg/tests/perf/test_moe_load.py" -k pin_two -sq
    for mode in 0 1; do
        M5_MOE_PIN_TWO="$mode" M5_SWEEP_MOE_LAYERS=1 M5_RANK="$rank" M5_MOE_START=0 M5_MOE_CHUNKS=3 \
            bash "$launcher" --half "$half" -- "$pkg/tests/perf/test_blocks.py" -sq > "$work/pin-$mode-$half.log" 2>&1
    done
done
python -m "$mod.scripts.block_report" "$M5_CHECKPOINT" --moe-start 0 --moe-chunks 3 --replay "$work/replay" \
    --top "$work/pin-1-top.log" --bottom "$work/pin-1-bottom.log" \
    --moe-control-top "$work/pin-0-top.log" --moe-control-bottom "$work/pin-0-bottom.log"
```

The controlled test compares balanced, one-long-run and two-long-run routes with 16 and 32 active experts per chip. Keep every token's destination chips, 1,600 assignments and 64 padded tiles per chip unchanged. Each schedule pair must have identical ordered top-k IDs, dispatch traffic and outputs. The checkpoint comparison repeats these checks for 36 layers per offset and reports the change in the fused experts and combine program separately from the change in the full warm trace. A faster trace does not waive individual program timing limits or checkpoint comparisons.

For a real continuation, select an aligned `M5_MOE_START`. One isolated MoE has no KV input. Keep the 2.65 ms trace ceiling and all four operator limits fixed. Prompt-dependent routing changes the number of active experts and the tile count on the busiest chip. The commands below use the final full chunk of the 56,320-token CPU replay and its recorded layer inputs. The reference directory must contain the 53,760 layer records. These checks need no earlier block fixtures.

```bash
python -m "$mod.scripts.block_inputs" "$M5_CHECKPOINT" "$work/long" "$work/moe56320" \
    --start 53760 --all-moe --routed-bfp4
M5_BLOCK_INPUTS="$work/moe56320" M5_SWEEP_MOE_LAYERS=1 M5_MOE_START=53760 M5_MOE_CHUNKS=1 M5_RANK=0 \
    bash "$launcher" --half top -- "$pkg/tests/perf/test_blocks.py" -sq > "$work/moe56320-top.log" 2>&1
M5_BLOCK_INPUTS="$work/moe56320" M5_SWEEP_MOE_LAYERS=1 M5_MOE_START=53760 M5_MOE_CHUNKS=1 M5_RANK=1 \
    bash "$launcher" --half bottom -- "$pkg/tests/perf/test_blocks.py" -sq > "$work/moe56320-bottom.log" 2>&1
python -m "$mod.scripts.block_report" "$M5_CHECKPOINT" --moe-start 53760 --replay "$work/long" \
    --top "$work/moe56320-top.log" --bottom "$work/moe56320-bottom.log"
```

The report checks each layer's source digest against the replay manifest. It requires all 18 layers from each assigned stage, five samples per operator and 15 synchronized replays per layer. It separates checkpoint accuracy from the stored-weight control and pairs each layer’s measurements with its traffic and math estimates. Its stage sums cover only the 18 MoE calls on each stage.

To separate the two routed matrices, run the CPU comparison on those same fixtures. It recomputes the router, shared output and both endpoint results, checking each against the fixture exactly. It measures PCC and NRMSE for W1 alone, W2 alone and both together after adding the shared expert. The W1 conversion precedes the squared ReLU. W2 follows it, so the errors need not add. These diagnostic runs leave production BFP4_B weights and accuracy thresholds unchanged.

```bash
python -m "$mod.scripts.routed_precision" "$M5_CHECKPOINT" "$work/replay" "$M5_BLOCK_INPUTS"
```

Pass `--layers 5 41 --starts 0 2560 5120` for a subset with continuation fixtures. A run caches the selected packed weights of one layer. Use `--dense` to retain the unrounded layer in memory as well, adding up to about 21 GiB on the host.

Add `--trace-w1` to compare the W1-only control at each step of the CPU expert loop. The `w1_path` object reports normalized RMS before the activation, after clamped ReLU², after W2 and route weighting, after summing contributions by token and after restoring the model width. The separate `w1.nrmse` field includes the shared expert. Per-expert metrics exclude tile padding. `changed_sign` is the fraction of active expert elements whose positive mask changed. This option keeps one chunk of intermediate values in host memory.

### Inspect isolated device profiles

The isolated FFN, GDP and DSA reports retain `programs_us` from the median of seven device sums, even without `M5_PROFILE_DIR`. Each program contributes the duration on its slowest chip. The analyzer splits that exact run at the same operation boundaries as the pipeline, and checks that its parts recover the device sum. The synchronized trace median comes from a separate set of 15 calls. For MoE use its existing four program gates and per-owner records, with the barrier ahead of the call. Its per-program medians can come from different replays and different chips.

### Measure each block within a pipeline stage

For a 4×4 F1 MoE call the TTNN head planner places 110 workers on the shared and latent projections and router logits. It counts 23,744,512 bytes per chip for the BFP8_B up, down and latent projection matrices. The BF16 router matrix adds 1,441,792 bytes. The physical model also counts two reads of the shared input and one local shortcut read. The latent tail uses HiFi2 for its projection on the 11×10 engine and HiFi4 for the normalization sums. Only the projection math is modeled. The routed read estimate uses BFP4_B and each layer's actual assignment counts. The head planner's fitted time uses separate coefficients for layout choice. Keep it separate from both the stage estimate and measured device time.

Use `tests/blocks/test_moe.py::test_flash_moe_plan` to verify F1 and F4 packing and `models/demos/deepseek_v3_d_p/tests/moe_block/test_moe_block_models.py::test_head_plan_weight_traffic` to compare Flash, GLM 5.3, K3.1 and Mistral Large 4 on each model's 4×4 profile. Both tests check planning only.

Set `M5_STAGE_PROFILE="$work/stage-profile"` on the preceding F1 test to run five extra timed streams and five separate device profiles. Use a fresh output directory for each run. Coverage includes all 16 chips of each stage. Each pass resets the text slot at token zero. The original eager slot is preserved and checked again after profiling.

```bash
python -m "$mod.scripts.stage_profile" "$M5_CHECKPOINT" "$work/stage-profile" \
    --calls-csv "$work/calls.csv" > "$work/time-by-block.json"
```

The CSV gives one row per block call with the stage, replay, profiler chip, KV range and operation times in µs. Each call belongs to the median stage replay. For the same-input range, hold its chip fixed across all five repeats. The JSON `call_ranges` section also compares the fastest and slowest complete calls of a layer across prompt chunks. Operation deltas share those two endpoints and can be negative. Input, KV depth, chosen chip and routing can all change between chunks.

To compare DRAM and compute floors for the exact routing on each chunk, save stdout from the same full replay to `$work/pipeline.log` and add `--routing-log "$work/pipeline.log"` to the analyzer. It requires all 36 MoE layers on every chunk, 16 owners per layer and 25,600 assignments. The eager diagnostic uses the physical expert IDs before converting them to checkpoint order. The timed trace carries no routing readback. A tail-only layer replay supplies incomplete owner data and cannot be used for this comparison.

For each layer the analyzer reports the median of five slowest-chip routed-expert-and-combine kernel durations alongside the cost of one BFP4_B weight read and the split-down projection. The two lower bounds can occur on different chips and can overlap. The separate combine-to-tail span includes the launch gap. Keep these diagnostics separate from additive stage times.

Use `peak_weight_rate` to compare bytes and time on the same owners. On each of five replays take the slowest combine among the chips with the most active experts, then take the median across replays. A profile with an owner map reports that duration and the effective BFP4_B weight rate. Both endpoints coincide. An old capture may only have anonymous chip times. If k owners tie, their maximum lies between the kth shortest duration and the longest duration on that replay. Apply these limits before taking medians and invert them for the GB/s range. Never infer the owner map from numeric chip order. This is a one-read estimate over the full routed and combine kernel. It includes waits, computation and communication.

Each profile records the local chip ID for every row-major expert owner via `MeshDevice.get_device_id`. Older profiles can compare chip durations within one run but cannot establish which chip owned a given expert. For each replay, `combine_tail` identifies the longest kernel, longest tail and longest contiguous pair. On the chip with the longest pair, `critical_combine_us + critical_gap_us + critical_tail_us` equals `span_us`. The extra time from adding the independent maxima is `independent_excess_us`. All arithmetic uses durations measured on a single chip at a time.

In an isolated F1 profile, `moe_window` follows each chip from its own head start to its tail exit, including the gaps on both sides of the expert kernel. For each tensor-parallel row of four chips, compare the spread in elapsed time at tail entry and exit. A shrinking spread is consistent with early arrivals spending longer in the tail. It cannot establish wait time because the chips can start their heads at different times. Compare `critical_tail_us` on the longest local path with the existing slowest-chip tail gate, then verify any change with synchronized whole-call traces. Older logs omit this window.

For each isolated MoE call, `head_dispatch` also reports how much the longest local head and dispatch interval would change if dispatch met its 110 µs budget. Cap only the excess on each chip, preserve the local head and launch gap, and take the longest remaining interval per replay before computing the median. This accounts for a change of the slowest chip. A zero `dispatch_at_gate_saved_us` leaves the timing failure in place. Re-measure on hardware to capture any change in cross-chip dependencies.

The F1 and F4 BFP4_B plan tests check each of the 32 local expert IDs on every bank. The two expert buffers keep a split hot expert resident. Each active expert requests 1,344 up tiles and 1,344 down tiles per bank. With 576 bytes per tile, 32 active experts require 49,545,216 bytes per bank, or 396,361,728 bytes per chip. At 512 GB/s per chip the weight floor is 774.144 µs. Equal byte counts do not guarantee concurrent service. The replay checks the same layout outside the timed trace.

Each layer's `routed_payload` divides active weight bytes by the median slowest-chip kernel time. It reports the mean per-chip rate and the rate for the chip with the most active experts. These effective rates exclude activation, dispatch and combine bytes. The timing includes compute and combine. Use hardware counters to measure DRAM utilization. The analyzer rejects explicit BFP8_B control runs and accepts legacy Flash logs recorded before the routed format was printed.

With the routing log, `moe_sensitivity` replaces the routed and combine spans with their per-layer bounds. A second estimate replaces the entire MoE with those bounds plus the shared, latent and router projection floors. It assumes zero gather, dispatch and other overhead within MoE. Both estimates keep the other costs fixed and recompute the slower stage. Compare the resulting stage capacity with the measured completion rate separately.

For two BF16 F1 rank records, the same analyzer adds `clock_ghz` and `programs` for the selected device in each median sample. Each row compares the mean duration of a named interval with its compute, selected DRAM and TP link estimates per call. The program estimate uses 4,096 LoFi operations per core per cycle and one phase per fidelity level. The fixed input projections run on 110 cores. The Kimi SP summary uses HiFi4 on 48 cores and emits both zero and identity terms before the HiFi3 relay. The three output projections use 110 workers and one weight pass. DSA QKV has 60 workers. The busiest worker processes 23 tile columns in each of four TP steps. The TTNN streaming plan models four reads of the BFP8_B weights. Projection traffic counts one BF16 read of the local input and the planned weight reads. It excludes outputs, temporary writes and inter-chip transfers. The Flash indexer uses the K3.1 direct-query chain. Its three BF16 matmuls use HiFi2 on 10, 55 and 5 workers, accumulate in FP32 and emit BF16 tiles. The analyzer checks all nine program boundaries before scoring. Their sum must match the index interval in each individual DSA call. The indexer detail is nested in DSA and must be counted only once. The first untimed call in each isolated block test records the actual matmul reduce-scatter plan. Run `tests/perf/test_projection_plans.py` on a real or mock Blackhole Galaxy to cross-check those assumptions against the Flash Python blocks without timing. The memory estimates for residuals include the three streams and the intermediate BF16 mix. See `scripts/operation_cost.py` for the scoped traffic and compute counts. Collective time, synchronization and additional traffic are included in measured intervals. A gap to the estimate is not a predicted speedup. Do not add these selected costs to the model-wide compute estimate.

The TP link estimate reuses the four outbound links at 25 GB/s each from `deepseek_v3_d_p/tests/perf/benchmark_moe_tail.py`. Each balanced TP4 gather or reduce-scatter sends three of four logical BF16 shards per chip. For the shared MoE input and GDP output this gives 5,406,720 bytes and 54.0672 µs at 100 GB/s. For the Kimi latent tail the corresponding payload is three 160 × 1,536 shards, or 14.7456 µs. The TP model covers eleven transfers, assumes full directional balance and excludes headers, padding, contention, SP traffic and the remaining collectives. A missing link estimate does not imply a transfer is free.

For the DSA score interval, count the populated prefix including the current chunk. A closed 16-chip ring moves the 136-byte BFP8_B keys over two links per direction. The busier direction sends eight of sixteen stripes per chip. The DRAM estimate counts the gather read and remote writes, one scoring read, BF16 scores and two-level BF16 maxima starting at 163,840 keys. Five groups of 22 HiFi2 workers compute 320-key units. The ring planner assigns work over the entire padded trace capacity and skips units beyond the live prefix. Use the busiest lane, including the last partially populated unit. These bytes describe the indexer only. Sparse SDPA reads the separate row-major scaled FP8 main cache.

Use `schedule_comparison` to reconcile the stage total for each bandwidth setting. For each block it measures the intervals covered by the model once, using the chip selected for the stage. It includes the full routed and combine interval. The other measured work goes into `omitted_ms`. The difference between the synchronized host median and the selected device interval is `outside_ms`. A negative difference can occur when these clocks come from different repetitions. These three columns sum to the stage median.

Five estimates of covered work hold the clock, routing counts and KV interval fixed. They model the measured trace, the 48-worker baseline, the current F1 layout with 96 workers, the optional two-input MoE head with 48 workers and that head with 96 workers. The profiler records `parallel_summary_paths` per stage. Older captures use 48 workers. The head absorbs the separate gather. For the sensitivity check `both_with_remainder_ms`, add the measured omitted intervals and clock difference to the last estimate. These scenarios do not change the measured values or qualify the two experiments for use on device.

By default `schedule_comparison` reports the peak owner weight bytes and leaves
`target_ms`, `routed_budget_ms` and `required_weight_gbs` unset. To explore a
hypothetical rate, supply a positive, finite `target_tps`. The calculation charges
one BFP4_B read for the busiest owner in each layer. Subtract the modeled work
outside the routed kernel from the hypothetical stage interval. Divide the bytes
by the remaining time. A nonpositive interval leaves no finite rate. This estimate
assumes free combine and routed compute, and ignores unmodeled work. A rate
below peak DRAM bandwidth alone cannot establish feasibility.

The `schedule` rows estimate the cost of the recorded 4×4 layout at 100%, 90% and 80% of 512 GB/s per chip. They use the selected clock for each stage. Each estimate adds sixteen disjoint intervals including MoE head, tail and input gather. It charges the larger of routed weight and down math times once per routed layer. Within an interval the model takes the maximum of math, DRAM and the covered TP or index ring time. Between intervals this model assumes serial execution, with each routed call waiting for its busiest owner. Only the expert aggregate uses different owners across layers. The model omits SDPA, index normalization and top-k, GDP preparation and relay, activation functions, network waits, embedding and stage transfer. Use it to test the budget under these assumptions. The common-rate roofline and measured completion interval are separate quantities.

The analyzer retains five `block_replays` per rank and chunk. Each replay gives the ordered block calls on the chip with the longest stage interval and a `chip_ms` array in that same call order for every chip. To measure repeatability, take the range over five replays for a single chip, layer, block and starting position. To compare chips, take the range across the 16 local durations on one replay. Never subtract timestamps across chips. Differences in arrival time at collectives can move waits between adjacent blocks. Only the selected stage sample supplies the additive totals.

To verify a worker export offline, keep the descriptor, table, device map and both rank sidecars from one run. The audit uses the same table loader as the producer. It checks the map, per-bank extents and every record. It does not read private prompts or payload bytes.

```bash
python -m "$mod.scripts.audit_export" "$M5_CHECKPOINT" "$PREFILL_MODEL_DESCRIPTOR_PATH" \
    "$PREFILL_MIGRATION_TABLE_PATH" "$PREFILL_MIGRATION_DEVICE_MAP_PATH"
```

The report gives prior and final KV lengths, two stage clocks, completion intervals, and a per-layer breakdown. It assigns every interval between the first residual read and last residual write once, including communication and waits. The MoE row includes its input gather, head, dispatch, routed experts with combine, and tail. Each sample uses the slowest chip over that entire span. The median sample by duration supplies all the displayed parts together. Host medians come from separate unprofiled runs and include stage work outside the layer markers. The first completion includes pipeline fill. Check parity and replay state independently of these timings.

The isolated MoE test keeps the original slowest-chip gates. `owner_profile` records the 16 profiler IDs in expert owner order and the five chip timing windows already used by those gates. Each replay includes four `by_owner_ns` arrays and a `pair` computed from the same chip-local launch boundaries as in the pipeline. Compare the arrays to `active_per_chip`, `assignments_per_chip` and `tiles_per_chip` in this record. A missing chip, repeated operation or disagreement with the slowest-chip measurement invalidates the diagnostic.

The `combine_tail` field retains five per-layer measurements in microseconds. For each sample, `span_us` runs from experts-and-combine launch to tail completion on the chip with the longest such interval. `critical_tail_us` is that chip's tail. Compare it with `max_tail_us` across all chips and inspect the time before the tail on that chip. Adding independent maxima can count time twice when a chip reaches the collective early. This diagnostic leaves the separate 120 µs isolated test intact.

The `adjacent` records check whether a large spread in one collective persists across a longer interval. For each replay and stage, `chip_us` gives three consecutive durations on each of 16 chips. In `moe_gdp` they cover MoE, the residual write through the next GDP projection, and that GDP convolution including its SP history exchange. In `dsa_moe` they cover DSA, the following writes, reads and MoE input gather, then the MoE head and dispatch together. The layer number identifies the first block. Each interval ends when the next starts. No timestamp crosses a device.

`next_range_us` is the range of the third interval. `together_range_us` is the range of the three-interval sums computed on each chip. A decrease is consistent with earlier arrivals waiting during the next collective. `independent_excess_us` shows how much adding the slowest first two intervals together and the slowest third interval separately would overstate the longest continuous sample. These overlapping diagnostics must stay outside the additive stage totals.

## Sparse attention transport

The Flash adapter selects row scatter in K3.1’s `TtIndexer.write_k` on chunk-aligned starts. A 5 × 4 grid reduces all 128 channels of each chip’s 160 keys. Layer norm writes those keys in BFP8_B. This avoids the TP column gather and reduces the normalization from 640 rows to 160 on each chip. Rotated starts still use column scatter and its gather, whose shared output is reserved during warmup. Check the 16 shards against the gathered result and check top-k against the CPU in `tests/blocks/test_indexer.py`. The stage analyzer checks both program orders and keeps the 10-worker cost model for prior captures.

The K3.1 row reduce-scatter produces 160 local rows of 512 BF16 channels on each of the 16 chips. At a 2,560-token boundary this is already the order of the SP-major, TP-minor cache. The shared cache writer can consume these rows directly with its full-mesh window. This path also handles partial final chunks and device metadata. Rotated prefix writes retain the 640-row TP gather and the original window. Both paths write the same scaled FP8 record. Compare both slots and the entire cache in `tests/blocks/test_dsa.py` and `tests/blocks/test_dsa_trace.py`. The profiler reports QKV projection, optional TP gather and cache write separately under `main_kv`.

For separate V and K, each selected row needs just the first 528 bytes of a 704-byte aligned page. The two NoCs gather 512 bytes of FP8 data followed by four FP32 scales. The bulk L1 staging copy, destination stride, cache size and decode contract stay unchanged. A full chip requests 160 × 2,048 rows. Each pick supplies all 32 query heads, so the requested payload changes from 220 to 165 MiB per call. Only misses read these rows directly from DRAM. The rest come from L1. The source of the load and transaction alignment both matter when comparing with DRAM counters.

Run `tests/ttnn/unit_tests/operations/sdpa/test_sparse_sdpa.py -k 'scaled_fp8_vk or scaled_fp8_kv'` on one Blackhole device. This compares the staged and unstaged paths with the padded-query control and covers the ordinary scaled MLA path with its BF16 RoPE field.

Each of the 12 DSA layers has its own full indexer in the checkpoint. A shared layer in GLM can use the previous layer’s selections to start sending KV inside SDPA. Flash computes its next selections from the next DSA input. Reusing selections across these independent indexers changes the model. Flash and MLA share the Python `SparseKvTransport` for score selection, gather, compact dispatch, sparse attention, the inverse head exchange and trace transitions.

Flash passes row-major scaled FP8 `[V | K]` with a 256-wide V and 128-key SDPA chunks. Kimi and GLM keep their scaled FP8 latent and 256-key chunks. After early query resharding the shared code places BF16 context in L1 for the inverse all-to-all when it fits. At B1 this avoids one write and one read of 32 × 160 × 256 BF16 values per chip per call, or 30 MiB across six calls in a stage. Verify placement with `tests/perf/test_projection_plans.py`. On a Galaxy, `tests/blocks/test_dsa_trace.py` checks exact parity against the DRAM path across two slots, including the dispatch transition.

For a full chunk at 161,280 prior tokens the populated key count reaches 163,840. The indexer begins two-level selection and the planner dispatches selected KV on this same chunk. On four layers, all 48 gather and dispatch comparisons agreed exactly up to 1,044,480 prior tokens. Dispatch saved time on three of four layers at the cutoff. The 327,680-row shared KV buffer costs 27.50 MiB per bank at a measured 704 B pitch, versus 89.375 MiB for a full gather at 1M. Both figures exclude planner and index buffers.

Each Flash layer dispatches all its selected rows once. The shared planner exchanges the plan for the current slot and skips its optional route recording (`record_routes=False`). This keeps TTNN trace replay enabled. Each replay still computes the current indices, exchanges the slices, sends KV and rewrites the compact indices. GLM and other callers that share selections keep recording and replaying routes. The Flash trace test checks that the planner keeps its inbox and releases every per-layer plan without allocating a route record.

The isolated B1 profile saves `kv_rows` from the eager call before timing. It reads the 16 global top-k shards before the planner renumbers their indices. Every query must have the right count of unique causal positions. `historical` counts distinct rows before the chunk per destination, `current` counts the rest, and `owner_rows[d][s]` counts rows needed by destination `d` from owner `s`. Each owner holds 160 contiguous positions per chunk. Multicast and local copies affect link traffic. Off-diagonal demand alone cannot establish bandwidth.

`programs_us` uses the median of seven device samples. The nested `selection_us` splits top-k, planning, dispatch and query layout for compact dispatch. At short contexts the overlapping top-k and whole-prefix gather share one entry. Sum the primary programs once. The 15-replay host clock and the device profiler measure different quantities.

For a compact ALL send, `kv_rows.dispatch` estimates the load on each directed link. The host model uses TTNN’s `span_entry` for each line or ring, then applies the dispatch kernel’s shorter-tree choice, hash and lane split. `rows_by_link[chip][direction][lane]` uses row-major chip IDs, X+, X−, Y+, Y− and two physical links per direction. A single multicast hop serving several destinations counts once.

The 7,232-byte Galaxy payload fits twelve 576-byte SCALED_FP8_VK rows and 128 bytes of routing metadata. The 528 live bytes include V, K and four FP32 scales. The rest provides alignment and room for the arrival stamp. Both the persistent cache and the compact output still have a 704-byte DRAM stride. The compact suffix beyond the scales is unspecified. Other MLA callers retain the whole page and can read their RoPE fields.

Use `M5_FULL_KV_PACKETS=1` in the B1 block test to repeat the previous 704-byte transfer (ten rows per packet). Collect the same starts and compare `selection_us.dispatch`, the full DSA trace and `kv_rows.dispatch` for identical selections. Run `tests/blocks/test_dsa_trace.py` on each half for exact attention outputs and the full `torus_x` tier of `tests/ttnn/integration_tests/deepseek_v3_d_p/test_sparse_kv_dispatch.py` for the packet bytes. Before using timings, require agreement for all 528 live bytes per selected page, unchanged unselected pages and source cache, and bit-exact attention outputs at both slot boundaries. The gather path below the threshold is unchanged.

The busy-link estimate assumes full slots plus a possible partial slot at 25 GB/s. It excludes additional partial packets, framing, plan exchange and barriers. The 512 GB/s DRAM estimate counts one source read per distinct row and one compact write per destination at the transfer width. Both numbers describe ideal service on this route. Check the host model with `tests/host/test_kv_traffic.py`.

After preparing `--all-blocks` above, compare all twelve DSA layers on their assigned stages. Use a fresh directory for each invocation.

```bash
for full in 1 0; do
    for rank in 0 1; do
        half=top
        if [ "$rank" = 1 ]; then half=bottom; fi
        base="$work/dsa-$full-$half"
        M5_FULL_KV_PACKETS="$full" M5_SWEEP_BLOCKS=1 M5_RANK="$rank" M5_PROFILE_DIR="$base" \
            bash "$launcher" --half "$half" -- "$pkg/tests/perf/test_blocks.py" -k dsa -sq > "$base.log" 2>&1
    done
done
python -m "$mod.scripts.block_report" "$M5_CHECKPOINT" --replay "$work/replay" \
    --top "$work/dsa-0-top.log" --bottom "$work/dsa-0-bottom.log" \
    --full-top "$work/dsa-1-top.log" --full-bottom "$work/dsa-1-bottom.log"
```

The comparison uses the same 7,232 B fabric payload throughout. It checks the source record, every ordered global top-k ID and the output by digest before accepting a timing pair. The hashes come from the untimed eager call. Each last trace replay must also match that call exactly. The report separates 24 dispatch pairs from 24 gather controls and prints signed changes in µs. Positive values mean the shorter packets saved time. For each pair the dispatch clock is the program inside the median device sum. The trace clock measures the entire call independently. Check test exit codes, first-chunk accuracy and time limits separately.

### DSA projection comparison

F1 and F4 use K3.1 row reduce-scatter. Each chip streams its 1,408 × 8,704 weight shard four times on a 5 × 12 grid. The optional F1 trial uses Kimi’s fused gather and matmul on 10 × 10 workers with GLM’s variable-width output split. Each TP column holds 2,048 Q channels and 128 contiguous channels of [V | K]. Two of MLA’s head-to-sequence exchanges produce exactly 160 rows of Q and KV per chip. The cache writer, rotated-start fallback, indexer and sparse attention stay the same. Both projections use BFP8_B weights, HiFi4 and BF16 outputs. Neither changes the persisted user layout.

With a 1.35 GHz clock, 512 GB/s DRAM and 25 GB/s per directed link, `operation_costs` models 52,084,736 versus 13,021,184 weight bytes per chip. The gathered estimate adds the two exchanges after the projection, including the two-hop peer. This gives 191.9 versus 144.7 µs per call before the cache write. On both tray halves with 2,560 tokens, measured projection time including the cache write fell from 291.8 to 219.2 µs across 48 calls. The six DSA layers on each stage saved 0.51–0.56 ms over the four prefix lengths. Top-k selections matched exactly. The two matmuls accumulate in different orders.

Keep reduce-scatter as the default. On the 2,560-token live d-gen handoff the gathered projection increased layer 24 recurrent state NRMSE from 0.09902 to 0.10149 against the checkpoint. Both a fresh worker and a reused slot reproduced the miss at the fixed 0.10 limit. Both schedules passed all 116 field checks against the stored weights. The isolated benchmark measures reduce-scatter by default. With `M5_DSA_GATHER_QKV=1` the paired test runs reduce-scatter first and refills the same slot for the gathered projection, including the seeded 51,200, 512,000 and 1,044,480-token prefixes. It keeps four CPU outputs from the control. Require identical ordered top-k IDs and traffic, PCC ≥ 0.99 and relative L2 error ≤ 0.10 against the control at each prefix. Both first chunks also check the CPU reference. The projection clock includes the split matmul, both exchanges when used, and the cache write. Report that clock separately from the median of 15 synchronized whole-layer replays.

```bash
python -m pytest "$pkg/tests/bringup/test_dsa_qkv.py" -q
for rank in 0 1; do
    half=top
    if [ "$rank" = 1 ]; then half=bottom; fi
    bash "$launcher" --half "$half" -- "$pkg/tests/blocks/test_dsa.py" "$pkg/tests/blocks/test_dsa_trace.py" -sq
    base="$work/qkv-$half"
    M5_DSA_GATHER_QKV=1 M5_FULL_KV_PACKETS=0 M5_SWEEP_BLOCKS=1 M5_RANK="$rank" M5_PROFILE_DIR="$base" \
        bash "$launcher" --half "$half" -- "$pkg/tests/perf/test_blocks.py" -k dsa -sq > "$base.log" 2>&1
done
python -m "$mod.scripts.block_report" "$M5_CHECKPOINT" --replay "$work/replay" \
    --qkv --top "$work/qkv-top.log" --bottom "$work/qkv-bottom.log"
```

The CPU test compares every packed weight in all twelve DSA layers. Device tests check Q, V and K per cache owner, the CPU attention output, both cache paths, slot isolation, partial inputs and trace transitions. The mock projection test verifies the actual TTNN worker plan, split widths, dtypes and memory destinations. A mock pass does not give device timings or numerical parity.

## Fabric payload and MoE timing

The model profile uses the shared Blaze sizing helper on both 4×4 line × ring stages. Use Kimi K3.1’s 7,232-byte maximum on both halves. One remote result fits in a single packet. The limits below exclude the fabric header.

| Transfer | Payload |
|---|---:|
| Dispatch, 1,536 BFP8_B values with two exponent blocks | 1,664 B |
| Combine, 1,536 BF16 values and one 32-byte trailer | 3,104 B |
| One router logits tile in FP32 | 4,096 B |

The isolated B1 benchmark reads the head’s route words after timing. It checks every chip mask against the top-ten IDs, along with axis order and link selection. The controlled MoE load sweep runs the same checks. For dispatch, count one 1,664-byte BFP8_B row per edge in the multicast tree. The 16-by-4-by-2 table in `dispatch_traffic.rows_by_link` uses row-major chips, directions X+, X−, Y+, Y− and the two links. Divide the busiest link’s payload by 25 GB/s for a lower bound. This excludes manifests, headers, encoding, fences and stalls. `scripts/mesh_traffic.py` uses the same mesh spans for MoE and KV dispatch, with different token hashes and row sizes.

The combine writer sends one packet per remote expert result. The receiver rounds each slot to 3,136 bytes. A token routed to ten remote experts can generate 31,040 bytes of combine payload before accounting for link hops. A batch does not increase the size of an individual row.

Run the checkpoint comparison separately on an idle tray half. It reports each size before checking the same timing and accuracy limits. Omit `-x` to retain every layer 41 checkpoint failure.

```bash
M5_SWEEP_PAYLOADS=1 M5_MOE_CHUNKS=3 bash "$launcher" --half bottom -- "$pkg/tests/perf/test_blocks.py" -k 'moe41' -sq
```

For a synthetic input and separate checks of the shared and routed input buffers, run the layer 5 test.

```bash
bash models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh --half top -- "$pkg/tests/perf/test_moe_payload.py" -k 'bf4 and F1' -sxq
```

The test loads all 512 layer-5 experts, fixes the synthetic input seed and compares each trace with eager output. It uses Blaze's slowest-chip profiler for five replays per size. Each replay includes a single shared head and a single experts-plus-combine. Before splitting the down projection, the real first chunk of layer 41 showed little sensitivity to packet size. Changing the payload among 4,096, 4,352, 5,632, 6,208 and 7,232 B moved experts plus combine between 2.924 and 2.934 ms. The fastest trace was 3.577 ms. The original 5,632 B trace took 3.610 ms. A single owner received 8,166 of 25,600 assignments. With the integrated split at 5,632 B the same chunk took 2.008 ms on the bottom half and 2.029 ms on the top half.

At 7,232 B the first L41 trace took 1.990 ms on the bottom half and 1.999 ms on the top half. This maximum and the 6,208 B GLM 5.3 and Mistral 4 Large profile allow three BF16 tiles per head gather packet. At 5,632 B only two fit. Over 48 MoE and 36 FFN, GDP and DSA cases, all timing checks passed. The 7,232 B profile gave the shortest 512K DSA trace on both halves at 5.208 and 5.215 ms. At short context the sum of isolated medians for one stage favored 6,208 B by less than 30 µs. These sums omit norms, residual operations, transfer and runtime costs.
