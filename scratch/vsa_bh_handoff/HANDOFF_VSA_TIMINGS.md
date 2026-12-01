# Handoff: rerun the VSA sparse-op timing analysis

Goal: reproduce every number in the "VSA Floor on Wormhole" page (https://claude.ai/artifact/3Sc1ieNTGu44uHwJTRaout),
on the Wormhole Galaxy as a check or on a single Blackhole Galaxy (4x8 only; no multi-Galaxy meshes, so the comparison is
apples to apples) to fill the page's section 9 template.

Everything referenced below lives in this folder: `~/h3_wormhole_results/vsa_wh_fixes_2026-11-30/` (call it `$R`).

**Getting the files (scratch branch `jameslee/vsa_bh_handoff_scratch`, not for merge):** the three scratch tests are in
`models/tt_dit/tests/models/minimax_h3/`, and the rest of this folder (scripts, patch, page data, this doc, WH reference
logs under `wh_reference_logs/`, minus the 553 KB profiler run log) is in `scratch/vsa_bh_handoff/` (repo root). Make a fresh results
folder and copy that directory into it: `export R=~/h3_bh_results/vsa_bh_<date>; mkdir -p $R; cp -r
scratch/vsa_bh_handoff/* $R/`. The tests are already in place, so skip the `cp` of
`test_scratch_vsa_*.py` below. The branch is `jameslee/vsa_wh_fixes` (4bd9eb56717a) plus these files only.
Measured 2026-12-01 on the WH 4x8 Galaxy, branch `jameslee/vsa_wh_fixes` at `4bd9eb56717a` (pushed to origin 2026-12-01).

## What the analysis is

The sparse attention op (`ttnn.transformer.sparse_ring_sdpa`) behind MiniMax-H3's VSA has a fixed cost that doesn't
depend on how much attention is kept: ~445 ms per layer at UC6 15 s on WH, against 833 ms for dense attention doing
all the work. Each core holds ~105 Q blocks but L1 fits ~6 at a time, so it runs 18 passes. Every pass re-streams all
472 K/V pieces of the ring through one serialized producer core per head group (DRAM read, wait, multicast, flush).
The page explains the mechanism. This file says how to measure it.

## Ground rules (hang safety)

- Always set `TT_METAL_OPERATION_TIMEOUT_SECONDS=300`. Sparse-op hangs on WH have wedged PCIe on all 32 chips and
  needed a chassis power cycle. `tt-smi -glx_reset_auto` recovers lighter hangs.
- Run only one device job at a time. Check with `pgrep -af pytest` first.
- Before any run with a kernel change or the device profiler, run the mock-compile stack check (step 4). It touches
  no hardware.
- Revert the profiling patch when done (`git apply -R`). It is for measurement only.

## Files

| file | what |
|---|---|
| `test_scratch_vsa_uc6_kernels.py` | UC6 15 s attention kernels only, random Q/K/V, traced. Variants: dense q256/q128/q64, sparse main/ref/all at several sparsities, and forced passes (`_qbpp8/6/4/2`) |
| `test_scratch_vsa_floor.py` | Sparse op at 1 % and 0.1 % kept, plus the K/V all-gather alone, across 5 ladder rungs |
| `test_scratch_vsa_ref_policy.py` | One full attention module (prepass + op + gate + out) for dense, VSA main policy, VSA trained policy, at 5 layouts. `vsa_sub` splits prepass and op |
| `sum_zones_profiling.patch` | Adds 4 accumulating profiler zones (reader: K/V wait, back-pressure; compute: K/V wait, steps). Compiles to nothing unless the profiler is on |
| `scripts/stack_check.sh` | Mock-cluster compile with the profiler on + worst-case stack per kernel ELF (uses `mock_compile.py`, `repro_sparse_ring.py`, `stack_depth.py`) |
| `scripts/analyze_sum_profile.py` | Parses `profile_log_device.csv`: op span, per-role medians, per-core table, per-head-group split |
| `scripts/core_roles.py` | Producer / consumer / own-read role of every core from the factory's rules, checked against the profile |
| `scripts/build_vsa_page.py` | Rebuilds the page HTML from `page_data/*.json`. Prose and table numbers are literals in the script |
| `REF_POLICY_RESULTS.md` | Running notes with every result table |

The three tests are untracked scratch files. Copy them into the repo before running:
```bash
cp $R/test_scratch_vsa_*.py ~/tt-metal/models/tt_dit/tests/models/minimax_h3/
```
They import constants from `test_vsa_attention_minimax_h3.py` and the WH mesh parameter `WH_RING_TRACE` (defined in
`test_scratch_vsa_ref_policy.py`: 4x8, SP axis 1, TP axis 0, 4 links, 4 KB payload, FSDP on, 200 MB trace region,
marked `_WH_ONLY`).

**On Blackhole**, add a matching 4x8 parameter (TP4/SP8, same axes as WH) with 2 links and `_ring_8k` (see `GALAXY_RING` in
`tests/models/minimax_h3/common.py`), marked `_BH_ONLY`, and use it in place of `WH_RING_TRACE` in all three tests.
**Dense baseline = `ring_joint_scaled_dot_product_attention` on both arches.** On the 4x8 (SP8) that is also the BH
model's own dense path; `exp_ring_joint_scaled_dot_product_attention` only turns on at TP4/SP32 (`use_exp_ring_sdpa`,
`attention_minimax_h3.py:283`), which is out of scope. Check `model.use_exp_ring_sdpa` is False in the layer test and
the e2e campaign's log, and that the UC6 test's logged `module_default=qXkY` is one of its dense variants.

## Setup

```bash
export R=~/h3_wormhole_results/vsa_wh_fixes_2026-11-30   # or a fresh results folder; copy scripts/, the tests and the patch into it
cd ~/tt-metal && git checkout jameslee/vsa_wh_fixes   # or the branch under test; record its commit
./build_metal.sh --build-type Release > $R/build.log 2>&1   # what this WH build used (clang-20 toolchain, unity builds)
source python_env/bin/activate
export TT_METAL_OPERATION_TIMEOUT_SECONDS=300
```

## Step 1: kernel-only timings at UC6 15 s (~7 min)

```bash
pytest -s models/tt_dit/tests/models/minimax_h3/test_scratch_vsa_uc6_kernels.py -k "not qbpp" > $R/uc6_kernels.log 2>&1
grep RESULT $R/uc6_kernels.log
```
Each `RESULT` line has `op_ms` (median of traced replays) and, for sparse variants, `kept_block_frac` (read back from
the mask on all devices). Expected on WH:

| variant | op ms | kept |
|---|---|---|
| dense_q256k512 (module default) | 832.6 | 1 |
| dense_q128k512 / dense_q64k512 | 1247.2 / 2402.9 | 1 |
| sparse_main_s0.9 | 1092.1 | 0.810 |
| sparse_ref_s0.9 | 695.4 | 0.294 |
| sparse_all_s0.9 / s0.99 | 559.0 / 445.0 | 0.100 / 0.010 |
| sparse_main_s0.0 | fails: routing CBs need 1.50 MB of L1 (> 1.3 MB) | |

## Step 2: floor vs sequence length, and the all-gather (~6 min)

```bash
pytest -s models/tt_dit/tests/models/minimax_h3/test_scratch_vsa_floor.py > $R/floor.log 2>&1
grep RESULT $R/floor.log
```
Expected on WH (op ms):

| rows/device | piece | 1 % kept | 0.1 % kept | all-gather |
|---|---|---|---|---|
| 8160 | 256 | 22.0 | 21.0 | 6.5 |
| 13312 | 256 | 48.2 | 44.8 | 10.4 |
| 18464 | 320 | 97.3 | 88.7 | 14.3 |
| 25568 | 448 | 253.6 | 226.2 | 19.6 |
| 30080 | 512 | 446.7 | 395.2 | 23.1 |

The rungs are the same on the BH 4x8, so rows/device match WH.

## Step 3: pass count (~3.5 min)

```bash
pytest -s models/tt_dit/tests/models/minimax_h3/test_scratch_vsa_uc6_kernels.py -k qbpp > $R/uc6_qbpp.log 2>&1
```
This forces `q_blocks_per_pass` (8/6/4/2) by wrapping `ttnn.transformer.sparse_ring_sdpa`. Then:
1. Fit `op_ms = fixed + per_pass × passes`, where `passes = ceil(max Q blocks per core / qbpp)`. Max Q blocks per core
   is the first core's count: `ceil(heads × Q blocks per head / cores)`, and `core_roles.py` prints the counts.
2. The default's pass count is `(default_ms − fixed) / per_pass`.

WH: 445 / 445 / 633 / 1169 ms for 8 / 6 / 4 / 2 Q blocks per pass, i.e. 18 / 18 / 27 / 53 passes. Fit: 77 ms + 20.6 ms
per pass, so the default is ~6 Q blocks per pass and 18 passes.

The op logs its real pass split at debug level (`SparseRingSDPA: ... pass(es) of at most ...`,
`sparse_ring_sdpa_program_factory.cpp:1246`). Debug logging seemed compiled out in the Release build, which is why
the sweep is used.

## Step 4: stack check before profiling (~10 min, no hardware)

```bash
git apply $R/sum_zones_profiling.patch
bash $R/scripts/stack_check.sh $R/stack_check_out
```
Must print `RESULT PASS` and a positive `spare` for every kernel. WH reference (bytes spare): reader NCRISC 1248,
compute TRISC0 252, TRISC1 1364, TRISC2 276, writer BRISC 2096. On BH, set `ARCH_NAME=blackhole`, `MOCK_DESC` to a
BH Galaxy descriptor, and the local-memory tops in the script (comments explain). If anything is negative or the
compile fails, stop: don't run the profiler on silicon.

## Step 5: device profile of the floor (~1 min run)

With the patch still applied:
```bash
rm -rf generated/profiler/.logs
TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_SUM=1 pytest -s \
  "models/tt_dit/tests/models/minimax_h3/test_scratch_vsa_uc6_kernels.py::test_scratch_vsa_uc6_kernels[wormhole_b0-sparse_all_s0.99-wh4x8_fsdp1]" \
  > $R/prof_s099.log 2>&1
mkdir -p $R/prof_s099 && cp -r generated/profiler/.logs $R/prof_s099/
git apply -R $R/sum_zones_profiling.patch     # revert right after
```
Use `pytest --collect-only -q <file>` for the exact test id on BH. With the profiler on, the op time should match
step 1 within ~1 ms (WH: 446.0 vs 445.0).

Analyze one traced replay (`--trace-counter 3`). `--device` is a run-host id from the CSV (one per device; WH device
0 was 10240):
```bash
python3 $R/scripts/analyze_sum_profile.py $R/prof_s099/.logs/profile_log_device.csv --device 10240 > $R/prof_s099/summary.txt
python3 $R/scripts/core_roles.py --check $R/prof_s099/summary.txt --json $R/page_data/grid_roles.json
python3 $R/scripts/analyze_sum_profile.py $R/prof_s099/.logs/profile_log_device.csv --device 10240 \
  --roles $R/page_data/grid_roles.json --json $R/page_data/group_times.json | tail -16
```

`core_roles.py` defaults are WH 4x8 at UC6: 14 heads, 470 Q blocks per head, 7x9 grid, WH physical columns and rows.
For BH pass:
- `--heads 14`;
- `--q-blocks-per-head` = ceil(rows/device / 64);
- `--grid 11x10`;
- `--phys-x` / `--phys-y` from the CSV's core coordinates of the compute cores, in order.

It must report 0 mismatches. If it doesn't, the role rules changed: read the factory around
`sparse_ring_sdpa_program_factory.cpp:1373` and `:1591`.

Expected on WH, medians over 32 devices (ms):

| role | cores | kernel | reader |
|---|---|---|---|
| producer | 448 | 349 | DRAM fetch 173, credit wait 0.3 |
| consumer | 1152 | 353 | multicast wait 309, back-pressure 0 |
| own-read | 416 | 143 | not instrumented |

Op span 438–439 ms on every device. Per group on device 0: fetch 156–205 ms for every group. The rest of the producer's
time is 122 ms (head 13) to 268 ms (head 1), and the slowest groups wrap onto a second row.

Caveats:
- The CSV attaches the compute sum zones to shuffled TRISC labels. The script takes the largest `SR_C_STEPS` value
  per core as "inside steps". It includes stalls, so it's an upper bound on the math.
- Own-read cores' K/V path has no zones.

## Step 6: whole attention layer (~10 min)

```bash
pytest -s models/tt_dit/tests/models/minimax_h3/test_scratch_vsa_ref_policy.py > $R/ref_policy.log 2>&1
grep RESULT $R/ref_policy.log
```
WH at uc6_15s:
- dense_own 932.5 ms;
- vsa_main 1225.1 ms;
- vsa_ref 828.0 ms;
- vsa_sub: prepass 20.2 ms, sparse op 1092.1 ms.

"Rest of the layer" = total − prepass − op (dense: total − step 1's dense op).

## Step 7: end to end (from a campaign, no new run needed if one exists)

Per request, the server logs one line like:
`denoise breakdown: preamble 2.4s | first step 68.8s | steady 477.2s over 7 steps (68165 ms/step)`
and X-Generation-Time is in the campaign's `RESULTS.md` / `results/ref2va.jsonl`. Match the UC6 15 s request by the
preceding `ref2va 1344x768, 362 frames ... references=[image x6, video x3, audio x3]` line.

WH:
- dense (`campaign_fasth3_omni_2026-10-30`): 55.3 s/step, 510.8 s/request;
- VSA main (`campaign_fasth3_omni_main_vsa_2026-11-25`): 68.2 s/step, 607.2 s/request.

The page's split is modeled: per-layer numbers × 50 layers per step × 8 forwards. Outside denoising = total − logged
denoise time. Fixed cost per request = 8 × 50 × floor.

## Step 8: update the page

1. Edit the literal numbers in `scripts/build_vsa_page.py`: prose, the `table(...)` rows, the bar values in
   `layer_svg` / `step_svg` / `e2e_svg` / `op_svg`, the pass chart points in `pass_chart`, and `CCL_MS` for the
   all-gather column. For BH, fill the section 9 table instead, or copy the script and retitle it.
2. Rebuild:
   ```bash
   python3 $R/scripts/build_vsa_page.py $R/page_data out.html
   ```
   The grid and group charts come from `page_data/*.json`.
3. Publish `out.html` to the artifact URL above (an update keeps the link) or as a new page.

The grid figure assumes a 7-column SDPA grid plus one CCL column, and 9 rows. For BH's 11x10, adjust `grid_svg`'s
loops and viewBox, and `die_svg`'s physical layout (BH has a different DRAM and ethernet placement).

## Known gaps

- The 6-slot / 18-pass split is inferred from the step 3 sweep, not read from the op.
- The L1 split in the page's section 3 figure is an estimate.
- The wrap-vs-time pattern across head groups is one device, one run.
- The producer's "rest" (multicast, flush, per-piece bookkeeping) isn't split further. A next zone would go around
  the multicast + flush in `stream_piece_group` (`sparse_ring_reader.cpp:931–963`). Sum zones allow 2 per RISC, so
  replace the credit-wait zone, which measures ~0.
