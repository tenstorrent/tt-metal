# Galaxy validation of indexer_fused, run 2: instructions for the agent running it

You are on a node with a 32-chip Blackhole Galaxy. Your job: run the tests below on branch
`malimpic/indexer_fused_native`, record the results in the files named in "What to push", and push them back to the same
branch. You test; you do not change the op.

## Context

`indexer_fused` replaces the sparse MLA indexer's stem with one op. Main's stem is 7 programs on Kimi-K3.1 and 11 on
GLM-5.3. The stem covers:
- the k projection, LayerNorm, RoPE and Hadamard (GLM-5.3);
- the index-cache write;
- the q projection and head split;
- the head weights.

`MLA_INTEGRATION.md` describes the wiring and every result so far. `TtIndexerBase.score()` in
`models/demos/deepseek_v3_d_p/tt/mla/indexer.py` picks the stem:

- `DS_INDEXER_FUSED=1` runs `_fused_stem` (the op).
- Anything else runs `_chain_stem` (main's ops, unchanged).

Each indexer logs its choice once at INFO, e.g.:

```
indexer stem: _fused_stem (layer slot 23, tp 4, key_only False, DS_INDEXER_FUSED=1)
```

**Run 1** (2026-11-30, `galaxy_results/`) tested the op when it was a Python `generic_op`. On 8x4:
- accuracy, the stem and the traced layer passed;
- untraced, the fused layer was 16-24 ms slower than the chain, because the Python op rebuilt its mesh program
  descriptor on every call.

Since then, two changes on this branch:

1. **Native C++ op.** `ttnn.indexer_fused` (`ttnn/cpp/ttnn/operations/indexer_fused/`) replaced the Python route, with
   the same kernels. On QuietBox 2x2, the fused stem dispatches in ~21 µs (chain: 64-111 µs), and the untraced layer is
   faster than the chain.
2. **One program per mesh.** The op used to dispatch one program per chip; it now dispatches one program for the whole
   mesh with per-device runtime args (PR #65124's mechanism, applied as PR #65125 did for other ops). On 4 chips this
   saves ~3 µs per call. The saving should grow with the chip count. PR #65124 measured a Galaxy enqueue at 29.1 µs for
   32 programs and 12.7 µs for one program with 30 per-device fields.

Nothing of either change has run on a Galaxy. This run measures:

- that the native, merged op is still correct on 8x4 (32 chips, eight TP rings, torus);
- the untraced layer with the native op;
- how much host time the one-program-per-mesh change saves on 32 chips, against the same op built one program per chip.

Two builds are compared:

| label | commit | what it is |
|---|---|---|
| `perchip` | `67409c1f63a` | native op, one program per chip |
| `merged` | the branch head | native op, one program per mesh |

Between the two commits only `ttnn/cpp/ttnn/operations/indexer_fused/` and docs change, so a switch rebuilds one
library.

## Rules

- Run device tests only through `scripts/run_safe_pytest.sh`, in the foreground. Never run raw `pytest` or `python3`
  with device code. Never run `tt-smi -r`: the script resets the device after every run.
- Always pass `--run-all` (full pass/fail counts) and `--no-precompile`. The precompile warm pass makes
  `test_sparse_mla.py` write its CPU reference files from a run with no device dispatch, and the graded pass then
  fails with PCC 0.0.
- Leave `TT_MESH_GRAPH_DESC_PATH` unset. The tests detect the box from `/dev/tenstorrent/*` and collect only their 8x4
  cases on a 32-chip box.
- Do not modify the op (`ttnn/cpp/ttnn/operations/indexer_fused/`, `ttnn/ttnn/operations/indexer_fused/`), `indexer.py`
  or main's tests to make a run pass. A failure is a result: record it and push it.
- You may fix a bug in `tests/sparse_mla/test_indexer_fused_bench.py` or `test_indexer_fused_host.py` that only shows
  on 8x4 (for example a fixture or parametrization error before the op runs). Fix it in a separate commit that says
  what broke and why.
- If console output stops for more than a few minutes, suspect a hang. The script detects dispatch timeouts and writes
  `generated/tt-triage/triage.txt`.
- Never leave the op directory at the `perchip` commit when you commit: step 3 restores it.

## Setup

```bash
ls /dev/tenstorrent | grep -c '^[0-9]*$'        # must print 32
git fetch origin malimpic/indexer_fused_native
git checkout malimpic/indexer_fused_native      # or a fresh worktree on it
git submodule update --init --recursive
./build_metal.sh
[ -d python_env ] || ./create_venv.sh
source python_env/bin/activate
git rev-parse --short HEAD                      # record this: the merged SHA you tested
rm -rf /tmp/glm_5_3_mla_ref_cache /tmp/kimi_k3_1_mla_ref_cache
mkdir -p galaxy_logs
```

Not a Blackhole Galaxy, or not 32 chips: stop and report that. Don't run on a smaller box.

Steps 1 and 2 use the `merged` build (the branch head as built above).

## Step 1: layer accuracy with the native op (required)

```bash
DS_INDEXER_FUSED=1 scripts/run_safe_pytest.sh --run-all --no-precompile \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla.py 2>&1 | tee galaxy_logs/accuracy_fused.log
```

Pass criteria:

- The same pass / fail / skip counts as run 1's fused run (`galaxy_results/accuracy_fused.log`: 18 / 0 / 35).
- `grep "indexer stem:" galaxy_logs/accuracy_fused.log`:
  - every line with `key_only False` says `_fused_stem`;
  - any `_chain_stem` line with `key_only False` means the op did not run in that test.
- `grep -c "do not merge" galaxy_logs/accuracy_fused.log` prints 0. A match means the op fell back to one program per
  chip: record the line.
- The index-cache and output PCC lines (`grep -i pcc`) match run 1's fused values per case
  (`galaxy_results/README.md`, step 1 table). The kernels are the same, so expect equal values or differences in the
  last digits.

You do not need to rerun the chain: run 1's `galaxy_results/accuracy_chain.log` is the reference.

## Step 2: stem correctness and device time (required)

```bash
TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1 \
TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES=1 INDEXER_BENCH_EXPERIMENTS=20 INDEXER_BENCH_OUT=generated/indexer_fused_bench/run2 \
scripts/run_safe_pytest.sh --run-all --no-precompile \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_indexer_fused_bench.py -k test_indexer_stem \
    2>&1 | tee galaxy_logs/stem.log
```

- Cases: `test_indexer_stem[8x4-kimi_k3_1]` and `test_indexer_stem[8x4-glm_5_3]`.
- What the test does:
  - runs both stems on the same layer and inputs;
  - asserts that q, head weights and index cache agree (PCC > 0.99) and that the same cache rows are written;
  - times each stem in a trace of [spin, 5 calls], per call and chip, from the first program's start to the last
    program's end.
- Output: `generated/indexer_fused_bench/run2/stem_8x4_*.json`.
- Expected: the merge changes host dispatch, not device time. The slowest chip should match run 1 (fused K3.1
  30.3 µs, GLM-5.3 52.5 µs; chain 103.8 / 133.7 µs). A fused time clearly above run 1's means the per-device args
  reach the kernels wrong or late: report it.

## Step 3: host cost and layer time, per chip vs merged (required)

The two builds run alternately, twice each, so that drift on the box affects both alike. Each round runs two tests:

- **host cost:** `test_indexer_fused_host.py`, the stem untraced, per-op dispatch for the chain and one call for the
  fused op;
- **layer:** `test_indexer_layer`, the whole layer with the chain and with the fused stem, untraced and traced.

```bash
PERCHIP=67409c1f63a
OP=ttnn/cpp/ttnn/operations/indexer_fused
for round in 1 2; do
  for label in perchip merged; do
    if [ "$label" = perchip ]; then git checkout "$PERCHIP" -- "$OP"; else git checkout HEAD -- "$OP"; fi
    ./build_metal.sh > "galaxy_logs/build_${label}_r${round}.log" 2>&1 || { echo "build failed: $label r$round"; break 2; }
    INDEXER_BENCH_OUT=generated/indexer_fused_bench/run2 INDEXER_BENCH_LABEL="${label}_r${round}" \
      scripts/run_safe_pytest.sh --run-all --no-precompile \
      models/demos/deepseek_v3_d_p/tests/sparse_mla/test_indexer_fused_host.py -s \
      2>&1 | tee "galaxy_logs/host_${label}_r${round}.log"
    INDEXER_BENCH_OUT="generated/indexer_fused_bench/run2/layer_${label}_r${round}" \
      scripts/run_safe_pytest.sh --run-all --no-precompile \
      models/demos/deepseek_v3_d_p/tests/sparse_mla/test_indexer_fused_bench.py -k test_indexer_layer -s \
      2>&1 | tee "galaxy_logs/layer_${label}_r${round}.log"
  done
done
git checkout HEAD -- "$OP" && git status --short "$OP"   # must print nothing
./build_metal.sh > galaxy_logs/build_final.log 2>&1
```

- Host test output: `generated/indexer_fused_bench/run2/host_8x4_<model>_<label>_r<round>.json`. Per model it has
  `chain` and `fused` entries:
  - `ops`: per-op dispatch;
  - `dispatch_sum_us`: time inside the ttnn op calls;
  - `host_us`: the stem call, call to return;
  - `e2e_us`: call to the end of `synchronize_device`;
  - `burst_per_call_us`: 20 calls back to back, then one sync.
- Layer output: `generated/indexer_fused_bench/run2/layer_<label>_r<round>/layer_8x4_<model>.json`.
- `grep -c "do not merge"` on the `merged` logs must print 0, and the `perchip` logs never print it.
- Expected:
  - fused `dispatch_sum_us`, `perchip` higher than `merged`. 4-chip QuietBox: ~21 vs ~18 µs. On 32 chips the gap
    should be larger: #65124's benchmark suggests ~15 µs.
  - fused `e2e_us` lower by about the same.
  - the chain entries are the same code in both builds, so they measure the box's drift.
  - layer, untraced: fused faster than chain. Run 1, with the Python op, was 16-24 ms slower.
  - layer, traced: fused faster than chain by about the step 2 stem saving, the same in both builds. Run 1: −73.5 µs
    (K3.1), −81.2 µs (GLM-5.3).
  - layer output PCC fused vs chain: equal in both builds, and close to run 1's 0.990-0.992.

## Step 4: main's Galaxy perf gate (run it; it may refuse a low-power box)

On the `merged` build:

```bash
scripts/run_safe_pytest.sh --run-all --no-precompile \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py -k test_sparse_mla_perf \
    2>&1 | tee galaxy_logs/perf_chain.log
DS_INDEXER_FUSED=1 scripts/run_safe_pytest.sh --run-all --no-precompile \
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
  asserts), and keep that log and triage report too. Then continue with the next step. A hang only in the `merged`
  build points at the per-device args: say so.
- **`validate()` error about `index_kv_cache`'s shape:** it can also mean `layer_idx >= num_layers`; the op reports
  both the same way.
- **PCC failure:** record the case, which tensor (q, weights, index cache, layer output) and its PCC. Don't debug the
  op beyond that unless asked.

## What to push

Put everything under `ttnn/ttnn/operations/indexer_fused/galaxy_results/run2/` (run 1's files stay where they are):

1. `README.md`, filled in from the template below.
2. The JSON files from `generated/indexer_fused_bench/run2/` (steps 2 and 3), keeping the directory layout.
3. The test logs from `galaxy_logs/` (not the build logs, unless a build failed). Each file must stay under 500 KB (a
   pre-commit hook rejects larger files). For a larger log, commit an excerpt `<name>.excerpt.log` holding:
   - the `PASSED` / `FAILED` / `ERROR` lines and the final summary line;
   - every `indexer stem:` and `do not merge` line;
   - every PCC line;
   - the JSON / result lines the tests print;
   - the full traceback of each failure.
4. Any `triage.txt` from a hang, renamed `triage_<step>_<case>.txt`.

Then update `ttnn/ttnn/operations/indexer_fused/MLA_INTEGRATION.md`:

- Add a section `## Results (Galaxy 8x4, native op, one program per mesh, <date>)` after "One program per mesh
  (QuietBox 2, ...)". Put the step 2 and 3 tables in it (and step 4 if it ran), and link `galaxy_results/run2/README.md`.
- In "Open items", replace the "Galaxy 8x4 with the native op ..." line with the outcome in one line.

Commit and push:

```bash
git status --short ttnn/cpp/ttnn/operations/indexer_fused   # must print nothing
git add ttnn/ttnn/operations/indexer_fused/galaxy_results/run2 ttnn/ttnn/operations/indexer_fused/MLA_INTEGRATION.md
git commit -m "indexer_fused: Galaxy 8x4 run 2, native op (<pass/fail summary>, tested at <SHA>)"
git pull --rebase origin malimpic/indexer_fused_native
git push origin malimpic/indexer_fused_native
```

Never force-push. If the rebase conflicts outside your files, stop and report.

Push results even when tests fail: a recorded failure is what this run is for.

### `galaxy_results/run2/README.md` template

```markdown
# indexer_fused on Galaxy 8x4, run 2: native op, one program per mesh

Box: <hostname>, Blackhole Galaxy, 32 chips, FABRIC_2D_TORUS_XY. Tested SHA (merged): <sha>; perchip: 67409c1f63a.
Date: <date>.

## Step 1: test_sparse_mla.py, fused (native, merged)

| | run 1 fused (generic_op) | run 2 fused |
|---|---|---|
| passed / failed / skipped | 18 / 0 / 35 | |

Stem lines: <N> `_fused_stem`, <M> `_chain_stem` (all `key_only True`: yes/no). "do not merge" lines: <count>.

| case | model | run 1 fused index-cache PCC | run 2 | run 1 fused output PCC | run 2 |
|---|---|---|---|---|---|

## Step 2: stem device time (µs, median, fastest / slowest chip)

| model | chain | fused | run 1 fused (slowest) | q / weights / cache PCC | same cache rows |
|---|---|---|---|---|---|

## Step 3: host cost of the stem (µs, median of 50, round 1 / round 2)

| model | stem | build | dispatch | host | e2e | burst |
|---|---|---|---|---|---|---|
| K3.1 | chain | perchip | | | | |
| K3.1 | chain | merged | | | | |
| K3.1 | fused | perchip | | | | |
| K3.1 | fused | merged | | | | |
| GLM-5.3 | ... | | | | | |

Chain dispatch per op (merged build, round 1): <op µs, ...>; Python glue <µs>.

## Step 3: layer (ms, round 1 / round 2)

| model | build | chain traced | fused traced | chain untraced | fused untraced | output PCC fused vs chain |
|---|---|---|---|---|---|---|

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
- the per-chip vs merged dispatch difference;
- every failure or hang, with its file under `galaxy_results/run2/`.
