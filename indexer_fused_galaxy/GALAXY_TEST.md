# Galaxy validation of ttnn.experimental.indexer_fused (PR #67901): instructions for the agent running it

You are on a node with a 32-chip Blackhole Galaxy. Run the tests below on branch
`malimpic/indexer_fused_experimental_galaxy`, record the results in `indexer_fused_galaxy/`, and push them back to the
same branch. You test; you do not change the op.

This branch is PR #67901's branch (`malimpic/indexer_fused_experimental`, off main) plus this file. Never push to the
PR branch itself.

## Context

`ttnn.experimental.indexer_fused` (`ttnn/cpp/ttnn/operations/experimental/indexer_fused/`) replaces the sparse MLA
indexer's stem with one program per mesh. Main's stem is 7 programs on Kimi-K3.1 and 11 on GLM-5.3: the k projection,
LayerNorm, RoPE and Hadamard (GLM-5.3), the index-cache write, the q projection and head split, and the head weights.

`TtIndexerBase.score()` in `models/demos/deepseek_v3_d_p/tt/mla/indexer.py` picks the stem:

- `DS_INDEXER_FUSED=1` runs `_fused_stem` (the op).
- Anything else runs `_chain_stem` (main's ops, unchanged).

Each indexer logs its choice once at INFO, e.g.:

```
indexer stem: _fused_stem (layer slot 23, tp 4, key_only False, DS_INDEXER_FUSED=1)
```

An earlier Galaxy run (run 1, 2026-11-30) tested the same kernels as a Python `generic_op` on an older main. Its
numbers are the reference below. Since then the op became a C++ op that dispatches one program per mesh, and the branch
moved onto a newer main, so the chain numbers may differ from run 1 as well.

This run produces the PR's numbers: accuracy, stem device time, host cost, and the full layer, traced and untraced,
fused vs chain.

## Rules

- Run device tests only through `scripts/run_safe_pytest.sh`, in the foreground, always with `--run-all`. Never run raw
  `pytest` or `python3` with device code. Never run `tt-smi -r`: the script resets the device after every run.
- Leave `TT_MESH_GRAPH_DESC_PATH` unset. The tests detect the box from `/dev/tenstorrent/*` and collect only their 8x4
  cases on a 32-chip box.
- Do not modify the op (`ttnn/cpp/ttnn/operations/experimental/indexer_fused/`), `indexer.py` or main's tests to make a
  run pass. A failure is a result: record it and push it.
- You may fix a bug in `tests/sparse_mla/test_indexer_fused_bench.py` or `test_indexer_fused_host.py` that only shows
  on 8x4 (for example a fixture or parametrization error before the op runs). Fix it in a separate commit that says
  what broke and why.
- If console output stops for more than a few minutes, suspect a hang. The script detects dispatch timeouts and writes
  `generated/tt-triage/triage.txt`.

## Setup

```bash
ls /dev/tenstorrent | grep -c '^[0-9]*$'        # must print 32
git fetch origin malimpic/indexer_fused_experimental_galaxy
git checkout malimpic/indexer_fused_experimental_galaxy   # or a fresh worktree on it
git submodule update --init --recursive
./build_metal.sh
[ -d python_env ] || ./create_venv.sh
source python_env/bin/activate
git rev-parse --short HEAD                      # record this: the SHA you tested
rm -rf /tmp/glm_5_3_mla_ref_cache /tmp/kimi_k3_1_mla_ref_cache
mkdir -p galaxy_logs
```

Not a Blackhole Galaxy, or not 32 chips: stop and report that. Don't run on a smaller box.

## Step 1: layer accuracy, chain and fused (required)

```bash
scripts/run_safe_pytest.sh --run-all \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla.py 2>&1 | tee galaxy_logs/accuracy_chain.log
DS_INDEXER_FUSED=1 scripts/run_safe_pytest.sh --run-all \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla.py 2>&1 | tee galaxy_logs/accuracy_fused.log
```

Pass criteria:

- Fused has the same pass / fail / skip counts as chain. Run 1: 18 / 0 / 35 for both.
- `grep "indexer stem:" galaxy_logs/accuracy_fused.log`: every line with `key_only False` says `_fused_stem`.
- `grep -c "do not merge" galaxy_logs/accuracy_fused.log` prints 0. A match means the op fell back to one program per
  chip: record the line.
- Per case, the fused index-cache and output PCC (`grep -i pcc`) pass the test's thresholds and are close to chain's.

## Step 2: stem correctness and device time (required)

```bash
TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1 \
TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES=1 INDEXER_BENCH_EXPERIMENTS=20 \
INDEXER_BENCH_OUT=indexer_fused_galaxy/results/stem \
scripts/run_safe_pytest.sh --run-all \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_indexer_fused_bench.py -k test_indexer_stem \
    2>&1 | tee galaxy_logs/stem.log
```

- Cases: `test_indexer_stem[8x4-kimi_k3_1]` and `test_indexer_stem[8x4-glm_5_3]`.
- The test runs both stems on the same layer and inputs, asserts that q, head weights and index cache agree
  (PCC > 0.99) and that the same cache rows are written, and times each stem in a trace of [spin, 5 calls], per call
  and chip.
- Output: `indexer_fused_galaxy/results/stem/stem_8x4_*.json`.
- Expected, slowest chip: fused K3.1 ≈30 µs, GLM-5.3 ≈52 µs (run 1: 30.3 / 52.5; chain 103.8 / 133.7). A fused time
  clearly above run 1's means the per-device runtime args reach the kernels wrong or late: report it.

## Step 3: host cost and full layer (required)

Two rounds, so that drift on the box shows:

```bash
for round in 1 2; do
  INDEXER_BENCH_OUT=indexer_fused_galaxy/results/host INDEXER_BENCH_LABEL="r${round}" \
    scripts/run_safe_pytest.sh --run-all \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_indexer_fused_host.py -s \
    2>&1 | tee "galaxy_logs/host_r${round}.log"
  INDEXER_BENCH_OUT="indexer_fused_galaxy/results/layer_r${round}" \
    scripts/run_safe_pytest.sh --run-all \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_indexer_fused_bench.py -k test_indexer_layer -s \
    2>&1 | tee "galaxy_logs/layer_r${round}.log"
done
```

- Host output: `indexer_fused_galaxy/results/host/host_8x4_<model>_r<round>.json`, `chain` and `fused` entries:
  - `ops`: per-op dispatch;
  - `dispatch_sum_us`: time inside the ttnn op calls;
  - `host_us`: the stem call, call to return;
  - `e2e_us`: call to the end of `synchronize_device`;
  - `burst_per_call_us`: 20 calls back to back, then one sync.
- Layer output: `indexer_fused_galaxy/results/layer_r<round>/layer_8x4_<model>.json`: the whole layer with each stem,
  traced and untraced, and the output PCC fused vs chain.
- `grep -c "do not merge"` on all logs must print 0.
- Expected:
  - fused `dispatch_sum_us` far below chain's (one call vs 7 / 11 programs and their glue);
  - layer untraced: fused faster than chain (run 1, with the Python op, was 16-24 ms slower; the C++ op removed that
    cost);
  - layer traced: fused faster than chain by about the step 2 stem saving (run 1: −73.5 µs K3.1, −81.2 µs GLM-5.3);
  - layer output PCC fused vs chain close to run 1's 0.990-0.992.

## Step 4: main's Galaxy perf gate (run it; it may refuse a low-power box)

```bash
scripts/run_safe_pytest.sh --run-all \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py -k test_sparse_mla_perf \
    2>&1 | tee galaxy_logs/perf_chain.log
DS_INDEXER_FUSED=1 scripts/run_safe_pytest.sh --run-all \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py -k test_sparse_mla_perf \
    2>&1 | tee galaxy_logs/perf_fused.log
```

- The test needs the box in high-power mode (`require_high_power`). Run 1's box was 75 W and the test refused it. If it
  refuses, record the message and skip the rest of this step.
- The test gates two-sided against `_TARGETS_MS["Galaxy"]`: untraced ±5 %, traced ±3 %. A fused run faster than the
  target fails with "faster than the target, re-centre it". That is expected, not a regression. Record it and do not
  re-centre the targets.
- `glm_5_3-no_indexer` runs no indexer and must match between the two runs.
- Record `measured_ms` per (case, scenario, mode) from both logs.

## If something fails or hangs

- **Hang:** keep `generated/tt-triage/triage.txt`. Rerun only the hanging case once with `--dev` (watcher, kernel
  asserts), and keep that log and triage report too. Then continue with the next step.
- **`validate()` error about `index_kv_cache`'s shape:** it can also mean `layer_idx >= num_layers`; the op reports
  both the same way.
- **PCC failure:** record the case, which tensor (q, weights, index cache, layer output) and its PCC. Don't debug the
  op beyond that unless asked.

## What to push

Everything goes under `indexer_fused_galaxy/`:

1. `README.md`, filled in from the template below.
2. `results/` (the JSON files from steps 2 and 3).
3. `logs/`: the test logs from `galaxy_logs/`. Each file must stay under 500 KB (a pre-commit hook rejects larger
   files). For a larger log, commit an excerpt `<name>.excerpt.log` holding:
   - the `PASSED` / `FAILED` / `ERROR` lines and the final summary line;
   - every `indexer stem:` and `do not merge` line;
   - every PCC line;
   - the JSON / result lines the tests print;
   - the full traceback of each failure.
4. Any `triage.txt` from a hang, renamed `logs/triage_<step>_<case>.txt`.

```bash
git status --short ttnn/cpp/ttnn/operations/experimental/indexer_fused   # must print nothing
git add indexer_fused_galaxy
git commit -m "indexer_fused: Galaxy 8x4 results for PR #67901 (<pass/fail summary>, tested at <SHA>)"
git pull --rebase origin malimpic/indexer_fused_experimental_galaxy
git push origin malimpic/indexer_fused_experimental_galaxy
```

Never force-push. Push results even when tests fail: a recorded failure is what this run is for.

### `indexer_fused_galaxy/README.md` template

```markdown
# ttnn.experimental.indexer_fused on Galaxy 8x4 (PR #67901)

Box: <hostname>, Blackhole Galaxy, 32 chips, FABRIC_2D_TORUS_XY. Tested SHA: <sha>. Date: <date>.

## Step 1: test_sparse_mla.py

| | chain | fused |
|---|---|---|
| passed / failed / skipped | | |

Stem lines: <N> `_fused_stem`, <M> `_chain_stem` (all `key_only True`: yes/no). "do not merge" lines: <count>.

| case | model | chain index-cache PCC | fused | chain output PCC | fused |
|---|---|---|---|---|---|

## Step 2: stem device time (µs, median, fastest / slowest chip)

| model | chain | fused | q / weights / cache PCC | same cache rows |
|---|---|---|---|---|

## Step 3: host cost of the stem (µs, median of 50, round 1 / round 2)

| model | stem | dispatch | host | e2e | burst |
|---|---|---|---|---|---|

Chain dispatch per op (round 1): <op µs, ...>; Python glue <µs>.

## Step 3: full layer (ms, round 1 / round 2)

| model | chain traced | fused traced | chain untraced | fused untraced | output PCC fused vs chain |
|---|---|---|---|---|---|

## Step 4: perf gate (ms, measured / target)

<table, or "skipped: <refusal message>">

## Failures and hangs

<one entry per failure: case, step, error or PCC, triage file; "none" if none>

## Bench fixes

<commits that changed the bench or host test, and why; "none" if none>
```

## What to report when done

Your final message:
- the pushed commit SHA;
- the step 1 pass counts;
- the step 2 and 3 tables;
- every failure or hang, with its file under `indexer_fused_galaxy/`.
