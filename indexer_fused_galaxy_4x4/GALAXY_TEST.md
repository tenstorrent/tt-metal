# Galaxy validation of the fused indexer (PRs #67901 / #67936): instructions for the agent running it, run 4

You are on a node with a 32-chip Blackhole Galaxy. Run the tests below on branch
`malimpic/indexer_fused_mla_layer_galaxy_4x4`, record the results in `indexer_fused_galaxy_4x4/run4/`, and push them
back to the same branch. You test; you do not change the op, the layer or the tests.

This branch is PR #67936's branch (`malimpic/indexer_fused_mla_layer`: the sparse MLA layer with the fused indexer
stem, stacked on the op PR #67901, branch `malimpic/indexer_fused_experimental`) plus this directory. Never push to
either PR branch.

## Context

`ttnn.experimental.indexer_fused` replaces the sparse MLA indexer's stem (7 programs on Kimi K3.1, 11 on GLM-5.3) with
one program per mesh. It moves data only along the TP axis, as a Ring or a Linear chain. The layer now uses it by
default wherever it applies (Blackhole, a TP group, Kimi K3.1 and GLM-5.3 query-carrying indexer layers), fixed when
the layer is built (`_use_fused_stem`); there is no environment switch any more (`DS_INDEXER_FUSED` is gone). The
bench test `test_indexer_layer` still runs both stems by overriding that flag.

Earlier runs:
- 8x4, run 1 (branch `malimpic/indexer_fused_experimental_galaxy`, `indexer_fused_galaxy/README.md`): the layer, the
  stem and the host cost at 640 rows per SP chip, fused vs chain.
- 4x4, runs 1-3 (`README.md`, `run2/`, `run3/` here). Run 3 passed everything: the op's 4x4 test 13 + 13 + 22 and the
  layer's 24 4x4 cases with the fused stem.

What changed since run 3 (commits `3fc93c1d5af`, `a54882512d5`, `a4bc662e2aa` and `ab18b7a5264`, main merged in at
`0bf99666062`), and why this run:
- **The op's exchange buffers are now circular buffers.** The send entries and landing zones were an L1 tensor the op
  allocated per call; they are now the program's first circular buffers, at the same L1 address on every core of
  every chip, written by the neighbouring chips over the fabric. This changes how data lands across chips, so it must
  be re-checked on real Galaxy carves: run 3's results predate it.
- **The resources (counters, mailboxes) are in L1 by default**; a caller may ask for L1_SMALL. The layer makes them
  once, when its first indexer layer is built, so they sit at the top of L1.
- **The layer runs the fused stem by default** (above), so every sparse MLA test and perf gate on a Blackhole TP group
  now runs it. The sparse MLA perf gates (`test_sparse_mla_perf.py`, two-sided) were centred on the chain; step 8
  measures them with the fused stem so their targets can be re-centred.
- **Row blocks.** Above about 5,120 rows per SP chip (Kimi K3.1) / 4,224 (GLM-5.3) the op used to refuse the call
  (L1). It now runs the rows in several passes ("row blocks"), with a per-block handshake between neighbouring chips
  over the fabric. The op's 4x4 test has a new `test_galaxy_4x4_row_blocks` (10,240 rows per SP chip, the 40,960-token
  stage chunk, on each layout's last fabric) that runs this handshake on real carves for the first time.
- New refusals (non-default tiles, a tensor not on every device of the mesh) and output placement labels. The tests
  cover them; nothing to do here.
- `test_galaxy_4x4_ring_refused` was dropped by mistake in `3fc93c1d5af` and is back in `a54882512d5`.
- **Open question this run answers:** on a QuietBox 2 (4 chips) the fused stem saves little untraced, because host
  dispatch to 4 chips is cheap and hides under device time. On the 8x4 (32 chips) run 1 measured large untraced
  savings at 640 rows (stem host time 343 → 89 us Kimi K3.1, 572 → 98 us GLM-5.3). Steps 5 and 6 measure fused vs chain
  on the 8x4 across chunk sizes (rows per SP chip 128, 256, 640, 1280, 2560), traced and untraced.

## Rules

- Do not use `scripts/run_safe_pytest.sh`: it resets the whole Galaxy after every run, and on a tt-sbatch Galaxy a
  reset inside the job container leaves the node undiscoverable (found in 4x4 run 1). Use the commands below.
- Always set `TT_METAL_OPERATION_TIMEOUT_SECONDS=60` and wrap each run in `timeout`, as written below.
- On a tt-sbatch Galaxy never run `tt-smi -r`: after a hang, stop that step, record it, and continue with the next step
  only if `pgrep -af pytest` prints nothing and the next step's first test opens the device. Elsewhere, reset only
  after a hang and only when no test process is running.
- Never run two steps at once, except the two tray halves inside steps 1 and 3 as written.
- Do not modify the op, the layer, the tests or the runner scripts to make a run pass. A failure is a result: record
  it and push it.
- If console output stops for more than 10 minutes, suspect a hang.
- Leave `TT_VISIBLE_DEVICES` and `TT_MESH_GRAPH_DESC_PATH` unset in your shell. The 4x4 runner scripts set them per
  process; the 8x4 steps need the whole box.

## Setup

```bash
ls /dev/tenstorrent | grep -c '^[0-9]*$'        # must print 32
git fetch origin malimpic/indexer_fused_mla_layer_galaxy_4x4
git checkout malimpic/indexer_fused_mla_layer_galaxy_4x4   # or a fresh worktree on it
git submodule update --init --recursive
./build_metal.sh                                 # with the profiler: no --disable-profiler (the device times need it)
[ -d python_env ] || ./create_venv.sh
source python_env/bin/activate
git rev-parse --short HEAD                       # record this: the SHA you tested
git merge-base --is-ancestor ab18b7a5264 HEAD && echo HAS_RUN4_CHANGES   # must print HAS_RUN4_CHANGES (layer with the static fused branch)
python3 -c "import ttnn; assert 'buffer_type' in ttnn.experimental.indexer_fused_resources.__doc__; print('NEW_OP_LOADED')"
rm -rf /tmp/glm_5_3_mla_ref_cache /tmp/kimi_k3_1_mla_ref_cache
rm -rf galaxy_logs && mkdir -p galaxy_logs
python3 models/demos/deepseek_v3_d_p/utils/gen_pipeline_binding.py --layout 4x4   # tray-half device map, Galaxy idle
export TT_METAL_OPERATION_TIMEOUT_SECONDS=60
```

`NEW_OP_LOADED` must print: without it Python is importing a stale `_ttnn.so` (a build without the install step) and
the run tests the old op. If the disk cannot hold a build with the profiler, build with `--disable-profiler`, say so
in the report and run anyway: the 4x4 op test then checks accuracy and a replayed trace and logs "not measured", and
step 5 is skipped.

## Step 1: op 4x4 test on both tray halves, in parallel

```bash
OP=tests/ttnn/unit_tests/operations/experimental/indexer_fused/galaxy/run_galaxy_4x4.sh
op() {  # op <half> <layout>
  timeout -k 1m 3600 $OP --half "$1" --layouts "$2" -- -v --timeout=900 -rs 2>&1 | tee "galaxy_logs/op_$2_$1.log"
  echo "op $2 $1 exit ${PIPESTATUS[0]}" | tee -a galaxy_logs/exit_codes.txt
}
op top tray &
op bottom tray &
wait
```

Each log must end with 19 passed (10 `test_galaxy_4x4`, 6 `test_galaxy_4x4_row_blocks`, 3
`test_galaxy_4x4_ring_refused`).

## Step 2: op 4x4 test on the sub-torus

```bash
pgrep -af pytest                                 # must print nothing
op top subtorus                                  # --half does not apply to the sub-torus
```

The log must end with 30 passed (20 `test_galaxy_4x4`, 8 `test_galaxy_4x4_row_blocks`, 2
`test_galaxy_4x4_ring_refused`).

Case id: `<layout>-<fabric>-<model>-sp<sp_axis>-<linear|ring>`; the production 4x4 stage is
`tray-FABRIC_2D_TORUS_X-<model>-sp1-linear`. Expected device times (`grep INDEXER-FUSED-PERF`), as in run 3
(`run3/README.md`, table 1): production stage Kimi K3.1 ≈34.7 us, GLM-5.3 ≈51.3-51.6 us; Kimi K3.1 Ring ≈30 us. A case
more than 10 % slower than its run 3 median is a finding: list it. `test_galaxy_4x4_row_blocks` checks accuracy only
(no timing); a hang there points at the row-block handshake: record its triage report.

## Step 3: the layer's 4x4 cases with the fused stem

```bash
T=models/demos/deepseek_v3_d_p/tests
tray() {  # tray <half> <model>
  timeout -k 1m 3600 $T/run_4x4_stage_tests.sh --half "$1" -- \
    $T/sparse_mla/test_sparse_mla.py::test_sparse_mla_chunked_4x4_fabrics \
    -k "tray and $2" -vvv --tb=short -rs 2>&1 | tee "galaxy_logs/layer4x4_tray_$1_$2_fused.log"
  echo "layer4x4 tray $1 $2 fused exit ${PIPESTATUS[0]}" | tee -a galaxy_logs/exit_codes.txt
}
pgrep -af pytest                                 # must print nothing
tray top kimi_k3_1 &
tray bottom glm_5_3 &
wait
pgrep -af pytest                                 # must print nothing
$T/run_subtorus_4x4_tests.sh --timeout-s 7200 --expect 16 \
  $T/sparse_mla/test_sparse_mla.py::test_sparse_mla_chunked_4x4_fabrics -k 4x4_fabrics \
  2>&1 | tee galaxy_logs/layer4x4_subtorus_fused.log
echo "layer4x4 subtorus fused exit ${PIPESTATUS[0]}" | tee -a galaxy_logs/exit_codes.txt
```

Each tray log: 4 passed. Sub-torus: 16 passed (the script fails on any skip). Per case, compare the index-cache and
output PCC with run 3's (`run3/README.md`, table 3); identical or within 0.00001 is expected.

## Step 4: the layer on the whole Galaxy (8x4), fused stem

```bash
T=models/demos/deepseek_v3_d_p/tests
pt() {  # pt <log name> <timeout s> <pytest args...>: plain pytest on the whole box, no reset
  local name=$1 secs=$2; shift 2
  pgrep -af pytest && { echo "a pytest is still running: stop" | tee -a galaxy_logs/exit_codes.txt; return 1; }
  timeout -k 1m "$secs" python3 -m pytest "$@" --timeout=1800 -rs 2>&1 | tee "galaxy_logs/$name.log"
  echo "$name exit ${PIPESTATUS[0]}" | tee -a galaxy_logs/exit_codes.txt
}
pt layer8x4_fused 7200 $T/sparse_mla/test_sparse_mla.py -vvv --tb=short
```

- No failures (8x4 run 1: 18 passed with either stem; the 4x4 cases in the file skip on the whole box). A failure is a
  finding: the chain is no longer run here, so compare with run 1's chain results (`indexer_fused_galaxy/README.md` on
  branch `malimpic/indexer_fused_experimental_galaxy`).
- `grep -c "do not merge"` prints 0 (a match means the op fell back to one program per chip).
- Per case, the index-cache and output PCC are close to 8x4 run 1's fused values.

## Step 5: stem device time on the 8x4, across chunk sizes (needs the profiler build)

```bash
B=$T/sparse_mla/test_indexer_fused_bench.py
TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1 \
TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES=1 INDEXER_BENCH_EXPERIMENTS=20 \
INDEXER_BENCH_OUT=indexer_fused_galaxy_4x4/run4/results/stem \
  pt stem8x4_profiler 10800 $B -k "test_indexer_stem and 8x4" -s
```

- 10 cases: `test_indexer_stem[...-8x4-<model>-<rows>]`, rows 128, 256, 640, 1280, 2560. Each runs both stems on the same layer and inputs, checks that q, head weights and
  the index cache agree and the same cache rows are written, then times both: traced (a trace of [spin, 5 calls]
  replayed) and untraced.
- At 128 rows main's chain refuses (`a balanced ring needs >= 2 matmul cores`): the JSON records `chain_refused`
  and the fused stem is still timed. That is expected. At the largest sizes the chain may also fail (for example out
  of memory): record the error line; the case passes when the fused stem ran and was checked.
- Output: `run4/results/stem/stem_8x4_<model>_<rows>.json`. Record per case the slowest-chip traced device window
  (median) of chain and fused, the PCC values printed on the `stem check:` line, and `chain_refused`.
- Expected traced fused times, about as on the QuietBox 2 (the work per chip is the same): Kimi K3.1 / GLM-5.3 at 128
  rows 24 / 35 us, 640 rows 30 / 52 us (8x4 run 1: 30.3 / 52.5; chain 103.8 / 133.8), 2560 rows 85 / 170 us. Fused
  clearly above these at any size is a finding.

## Step 6: untraced host cost on the 8x4, across chunk sizes (no profiler)

The device profiler inflates host times, so these run without it. Two rounds, to show drift on the box.

```bash
for round in 1 2; do
  INDEXER_BENCH_OUT=indexer_fused_galaxy_4x4/run4/results/host INDEXER_BENCH_LABEL="r${round}" \
    pt "host8x4_r${round}" 7200 $T/sparse_mla/test_indexer_fused_host.py -k 8x4 -s
done
INDEXER_BENCH_OUT=indexer_fused_galaxy_4x4/run4/results/stem \
  pt stem8x4_host 7200 $B -k "test_indexer_stem and 8x4" -s
```

- `test_indexer_fused_host.py` (10 cases, the same sizes): per stem, per call, median of 50:
  - `ops`: per-op dispatch;
  - `dispatch_sum_us`: time inside the ttnn op calls;
  - `host_us`: the stem call, call to return;
  - `e2e_us`: call to the end of `synchronize_device`;
  - `burst_per_call_us`: 20 calls back to back, then one sync.

  Output: `run4/results/host/host_8x4_<model>_<rows>_r<round>.json`.
- `test_indexer_stem` without the profiler records only its untraced host times:
  `run4/results/stem/stem_8x4_<model>_<rows>_host.json` (`untraced_host_pipelined_us_per_call`,
  `untraced_host_single_call_synced_median_us`, `untraced_host_single_call_synced_min_us`).
- Expected at 640 rows (8x4 run 1): `host_us` chain 331-343 us Kimi K3.1, 534-572 us GLM-5.3; fused 88-98 us;
  `burst_per_call_us` chain 307-328 / 511-543 us, fused 83-90 us. The chain's host time should stay roughly the same
  at every size (it is per-op dispatch), while its device time grows; the question is from which size the device time
  hides the host cost. Report both numbers per size.

## Step 7: the whole layer on the 8x4, traced and untraced, fused vs chain

```bash
INDEXER_BENCH_OUT=indexer_fused_galaxy_4x4/run4/results/layer \
  pt layerbench8x4 7200 $B -k "test_indexer_layer and 8x4" -s
```

- 2 cases (640 rows per SP chip). Output: `run4/results/layer/layer_8x4_<model>.json`: host ms, untraced (fastest of
  10) and traced (median of 20 replays) for each stem, and the output PCC fused vs chain.
- Expected (8x4 run 1): fused saves about 260 us (Kimi K3.1) and 410-440 us (GLM-5.3) untraced per layer, and about
  the stem's device saving traced; output PCC fused vs chain close to run 1's.

## Step 8: the sparse MLA perf gates with the fused stem (no profiler)

The CI perf gates time one chunk of the whole layer and fail when it is more than the margin away from the target in
either direction; the targets were measured with the chain stem. Run them as CI does, three rounds, so the targets can
be re-centred on the mean:

```bash
for round in 1 2 3; do
  for model in kimi_k3_1 glm_5_3; do
    LOGURU_LEVEL=ERROR TT_METAL_SHM_TRACKING_DISABLED=1 \
      pt "sparse_perf8x4_${model}_r${round}" 3600 $T/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_perf \
      -k "$model" -vvv --tb=short -s
  done
  pgrep -af pytest                               # must print nothing
  LOGURU_LEVEL=ERROR TT_METAL_SHM_TRACKING_DISABLED=1 timeout -k 1m 3600 $T/run_4x4_stage_tests.sh --half top -- \
    $T/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_perf -k kimi_k3_1 -vvv --tb=short -s \
    2>&1 | tee "galaxy_logs/sparse_perf4x4_kimi_k3_1_r${round}.log"
  echo "sparse_perf4x4 kimi_k3_1 r${round} exit ${PIPESTATUS[0]}" | tee -a galaxy_logs/exit_codes.txt
done
```

A gate failing because the layer got faster is expected; record it like a pass. For every case (model, warm / long,
untraced / traced) record the measured ms of each round and the target the test printed.

## What to check in every log

- `grep -c "do not merge"`: must print 0.
- A failure: the case id, the first error line, and the triage report if a hang wrote one
  (`generated/tt-triage/triage.txt`).

## Report

Write `indexer_fused_galaxy_4x4/run4/README.md`:

- the SHA tested, the host, the date, how the build was made (profiler or not), and the step 0 checks
  (`HAS_RUN4_CHANGES`, `NEW_OP_LOADED`);
- a summary table: step, expected, result;
- table 1, the op 4x4 test: one row per case id (tray top, tray bottom, sub-torus), result, median / min / max us, and
  the change against run 3's median;
- table 2, the op refusals and `test_galaxy_4x4_row_blocks` (case id, result);
- table 3, the layer 4x4 cases: 24 case ids, result, PCC, change against run 3;
- table 4, the layer on the 8x4: chain and fused counts, PCC per case;
- table 5, the stem on the 8x4 by rows per SP chip and model: traced device time chain / fused / saving; untraced
  `host_us`, `e2e_us` and `burst_per_call_us` chain / fused (both rounds, or their range); `chain_refused`;
- table 6, the layer bench on the 8x4: traced and untraced ms per stem, the saving, the PCC;
- table 7, the sparse MLA perf gates (step 8): per box (8x4, 4x4 tray top), model, scenario and mode, the three rounds'
  ms, their mean, the target and the change;
- every failure with its first error line, and anything you did to the box.

Copy `galaxy_logs/` into `indexer_fused_galaxy_4x4/run4/logs/`. Each file must stay under 500 KB (a pre-commit hook
rejects larger files); for a larger log commit `<name>.excerpt.log` instead, holding the `PASSED` / `FAILED` / `ERROR`
lines and the summary line, every `do not merge`, `stem check:`, `INDEXER-FUSED-PERF` and PCC line,
the result lines the tests print, and the full traceback of each failure. Then:

```bash
git status --short ttnn tests models    # must print nothing: you changed no code
git add indexer_fused_galaxy_4x4
git commit -m "indexer_fused: Galaxy run 4, 4x4 op and layer re-run, 8x4 stem and host sweep, perf gates (tested at <SHA>)"
git pull --rebase origin malimpic/indexer_fused_mla_layer_galaxy_4x4
git push origin malimpic/indexer_fused_mla_layer_galaxy_4x4
```

Never force-push. Push results even when tests fail: a recorded failure is what this run is for.
