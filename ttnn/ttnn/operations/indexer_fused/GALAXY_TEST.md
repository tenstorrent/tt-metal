# Galaxy validation of indexer_fused: instructions for the agent running it

You are on a node with a 32-chip Blackhole Galaxy. Your job: run the tests below on branch `malimpic/indexer_fused_mla`,
record the results in the files named in "What to push", and push them back to the same branch. You test; you do not
change the op.

## Context

`indexer_fused` (`ttnn/ttnn/operations/indexer_fused/`) replaces the sparse MLA indexer's stem with one program per
chip. Main's stem is 7 programs on Kimi-K3.1 and 11 on GLM-5.3. The stem covers the k projection, LayerNorm, RoPE and
Hadamard (GLM-5.3), the index-cache write, the q projection and head split, and the head weights. `MLA_INTEGRATION.md`
describes the wiring and the QuietBox results. `TtIndexerBase.score()` in `models/demos/deepseek_v3_d_p/tt/mla/indexer.py`
picks the stem:

- `DS_INDEXER_FUSED=1` runs `_fused_stem` (the op).
- Anything else runs `_chain_stem` (main's ops, unchanged).

Each indexer logs its choice once at INFO, e.g.:

```
indexer stem: _fused_stem (layer slot 23, tp 4, key_only False, DS_INDEXER_FUSED=1)
```

All runs so far were on a 4-chip QuietBox: the stem on a 1x4 ring and on 2x2, the whole layer on 2x2. Production is
Galaxy 8x4 (SP=8 on mesh axis 0, TP=4 on axis 1, `FABRIC_2D_TORUS_XY`). The first Galaxy run (2026-11-30, SHA
f459f67babe, `galaxy_results/README.md`) passed steps 1-3: SP=8, eight TP rings at once and the whole layer at the
production shape all work. Its host times were taken without holding the CPU clock, and step 4 refused the box (75 W).
This rerun repeats steps 2-4 with the clock held (see Rules); step 1 measures no time, so rerun it only if the op or
the layer changed since that SHA.

## Rules

- Run device tests only through `scripts/run_safe_pytest.sh`, in the foreground. Never run raw `pytest` or `python3`
  with device code. Never run `tt-smi -r`: the script resets the device after every run.
- Always pass `--run-all` (full pass/fail counts) and `--no-precompile`. The precompile warm pass makes
  `test_sparse_mla.py` write its CPU reference files from a run with no device dispatch, and the graded pass then
  fails with PCC 0.0.
- Leave `TT_MESH_GRAPH_DESC_PATH` unset. The tests detect the box from `/dev/tenstorrent/*` and collect only their 8x4
  cases on a 32-chip box.
- Do not modify the op (`ttnn/ttnn/operations/indexer_fused/`, its kernels), `indexer.py`, or main's tests to make a
  run pass. A failure is a result: record it and push it.
- You may fix a bug in `tests/sparse_mla/test_indexer_fused_bench.py` that only shows on 8x4 (for example a fixture or
  parametrization error before the op runs). Fix it in a separate commit that says what broke and why.
- Every time measured on the Galaxy is taken with the host CPU held at full clock: `hold_full_cpu_clock()` from
  `tt_py_test_utils_common/perf/cpu_clock.py`. Untraced time is mostly host dispatch, and the `schedutil` governor
  can leave the dispatching core at 1.5-2.3 GHz instead of 3.8 GHz, which reads as 1.5-2x slower host time. The
  tests below already hold it (`test_indexer_fused_bench.py` in both tests, `test_sparse_mla_perf.py` in its gate)
  and print one line per case, `<variant> host: governor schedutil; uclamp_min 1024 on N/N threads`. Check those
  lines: a governor other than `schedutil` makes the clamp a no-op (`performance` is already at full clock), and any
  `failed:` means some threads ran unclamped. Record the line in the README. Any timing you add yourself holds it
  too: `clock = hold_full_cpu_clock()` after the mesh opens, `request.addfinalizer(clock.restore)`.
- If console output stops for more than a few minutes, suspect a hang. The script detects dispatch timeouts and writes
  `generated/tt-triage/triage.txt`.

## Setup

```bash
ls /dev/tenstorrent | grep -c '^[0-9]*$'        # must print 32
git fetch origin malimpic/indexer_fused_mla
git checkout malimpic/indexer_fused_mla         # or a fresh worktree on it
git submodule update --init --recursive
./build_metal.sh
[ -d python_env ] || ./create_venv.sh
source python_env/bin/activate
git rev-parse --short HEAD                      # record this: the SHA you tested
rm -rf /tmp/glm_5_3_mla_ref_cache /tmp/kimi_k3_1_mla_ref_cache
mkdir -p galaxy_logs
```

Not a Blackhole Galaxy, or not 32 chips: stop and report that. Don't run on a smaller box.

## Step 1: layer accuracy (required)

Main's sparse MLA accuracy suite, once with the chain and once with the fused stem:

```bash
scripts/run_safe_pytest.sh --run-all --no-precompile \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla.py 2>&1 | tee galaxy_logs/accuracy_chain.log
DS_INDEXER_FUSED=1 scripts/run_safe_pytest.sh --run-all --no-precompile \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla.py 2>&1 | tee galaxy_logs/accuracy_fused.log
```

Pass criteria:

- Every case that passes in `accuracy_chain.log` also passes in `accuracy_fused.log`. A case that fails with the chain
  too is main's problem; record it, but it does not count against the op.
- `grep "indexer stem:" galaxy_logs/accuracy_fused.log`:
  - every line with `key_only False` says `_fused_stem`;
  - a `_chain_stem` line with `key_only True` is expected (key-only layers keep the chain);
  - any other `_chain_stem` line means the fused op did not run in that test, so the result proves nothing for it.
- Collect the PCC lines both runs print for the index cache and the layer output (`grep -i pcc`). Compare them per
  case. QuietBox 2x2: fused index-cache PCC 0.999924 (GLM-5.3) and 0.999934 (K3.1) vs chain 0.999899 / 0.999922; fused
  layer output PCC equal to or higher than the chain's in every case.

## Step 2: stem correctness and time (required)

```bash
TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1 \
TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES=1 INDEXER_BENCH_EXPERIMENTS=20 \
scripts/run_safe_pytest.sh --run-all --no-precompile \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_indexer_fused_bench.py -k test_indexer_stem \
    2>&1 | tee galaxy_logs/stem.log
```

- Cases: `test_indexer_stem[8x4-kimi_k3_1]` and `test_indexer_stem[8x4-glm_5_3]`.
- The test runs both stems on the same layer and inputs. It asserts that q, head weights and index cache agree
  (PCC > 0.99) and that the same cache rows are written. Then it times each stem: a trace of [spin, 5 calls], per
  call and chip the window from the first program's start to the last program's end; medians, fastest and slowest chip.
- Output: `generated/indexer_fused_bench/stem_8x4_kimi_k3_1.json` and `stem_8x4_glm_5_3.json`, each with its
  `host_clock` status.
- Expected: each chip does the same work as on the QuietBox 1x4 ring (640 rows per SP chip, a TP ring of 4). There,
  the slowest chip took:

  | model | chain | fused |
  |---|---|---|
  | K3.1 | 101.3 µs | 29.5 µs |
  | GLM-5.3 | 131.2 µs | 51.2 µs |

  A fused time far above these points at contention between the eight TP rings: say so in the summary.

## Step 3: whole-layer time (required)

```bash
scripts/run_safe_pytest.sh --run-all --no-precompile \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_indexer_fused_bench.py -k test_indexer_layer \
    2>&1 | tee galaxy_logs/layer.log
```

- Cases: `test_indexer_layer[8x4-kimi_k3_1]` and `test_indexer_layer[8x4-glm_5_3]`. One warm chunk forward of main's
  layer with the chain, then with the fused stem:
  - untraced (fastest of 10);
  - traced (median of 20 replays);
  - the output PCC between the two stems.
- Output: `generated/indexer_fused_bench/layer_8x4_kimi_k3_1.json` and `layer_8x4_glm_5_3.json`, each with its
  `host_clock` status.
- Expected:
  - Traced, fused is faster than chain by about the step 2 stem saving. QuietBox 2x2: K3.1 4.895 → 4.790 ms, GLM-5.3
    3.702 → 3.566 ms.
  - Untraced, fused is slower: the op rebuilds its mesh program descriptor in Python on every call, and that grows
    with the mesh. QuietBox 2x2: +1.3-1.5 ms. Galaxy 8x4, first run, clock not held: chain 3.15 / 3.37 ms, fused
    26.89 / 19.67 ms (K3.1 / GLM-5.3). Report how far the held clock moves these.
  - The fused-vs-chain output PCC was 0.990-0.992. Zero caches tie the top-k, so the selection is sensitive to bf8
    rounding. Step 1 is the accuracy check, not this number.

## Step 4: main's Galaxy perf gate (only if steps 1-3 ran)

```bash
scripts/run_safe_pytest.sh --run-all --no-precompile \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py -k test_sparse_mla_perf \
    2>&1 | tee galaxy_logs/perf_chain.log
DS_INDEXER_FUSED=1 scripts/run_safe_pytest.sh --run-all --no-precompile \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py -k test_sparse_mla_perf \
    2>&1 | tee galaxy_logs/perf_fused.log
```

- The test needs a high-power box (`require_high_power`: smbus `TDP_LIMIT_MAX` >= 130 W, read through `tt-smi -s`).
  If it refuses, record the reported value and skip the step. The first run's box (bh-glx-110-a07u14) reported 75 W.
  If you wrap `tt-smi` (e.g. to block resets), let `tt-smi -s` through: blocked, it reads as `TDP_LIMIT_MAX=None`.
- `-k test_sparse_mla_perf` also matches the file name, so the file's other tests run too:
  `test_sparse_mla_real_data_perf` (gated the same way) and `test_mla_chunked_perf` (reports only, no power check).
  Record only `test_sparse_mla_perf`'s results.
- The test gates two-sided against `_TARGETS_MS["Galaxy"]`: untraced ±5 %, traced ±3 %. Traced K3.1 warm is 2.53 ms.
  A fused run ~0.1 ms faster fails with "faster than the target, re-centre it". That is expected, not a regression;
  record it and do not re-centre the targets.
- `glm_5_3-no_indexer` runs no indexer and must match between the two runs.
- Record `measured_ms` per (case, scenario, mode) from both logs.

## If something fails or hangs

- Hang: keep `generated/tt-triage/triage.txt`. Rerun only the hanging case once with `--dev` (watcher, kernel asserts)
  and keep that log and triage report too. Then continue with the next step.
- A `validate()` error about `index_kv_cache`'s shape can also mean `layer_idx >= num_layers`; the op reports both
  the same way.
- PCC failure in step 1 or 2: record the case, which tensor (q, weights, index cache, layer output) and its PCC.
  Don't debug the op beyond that unless asked.

## What to push

Put everything under `ttnn/ttnn/operations/indexer_fused/galaxy_results/`:

1. `README.md`, filled in from the template below.
2. The four JSON files from `generated/indexer_fused_bench/` (steps 2 and 3).
3. The logs from `galaxy_logs/`. Each file must stay under 500 KB (a pre-commit hook rejects larger files). For a
   larger log, commit an excerpt `<name>.excerpt.log` instead, holding:
   - the `PASSED` / `FAILED` / `ERROR` lines and the final summary line;
   - every `indexer stem:` line;
   - every PCC line;
   - the JSON / result lines the bench prints;
   - the full traceback of each failure.
4. Any `triage.txt` from a hang, renamed `triage_<step>_<case>.txt`.

Then update `ttnn/ttnn/operations/indexer_fused/MLA_INTEGRATION.md`:

- Add a section `## Results (Galaxy 8x4, <date>)` after the QuietBox results, with the step 1-3 tables (and step 4 if
  it ran). Link `galaxy_results/README.md`.
- In "Open items", replace "Galaxy 8x4 (production): not run" with the outcome in one line.

Commit and push:

```bash
git add ttnn/ttnn/operations/indexer_fused/galaxy_results ttnn/ttnn/operations/indexer_fused/MLA_INTEGRATION.md
git commit -m "indexer_fused: Galaxy 8x4 results (<pass/fail summary>, tested at <SHA>)"
git pull --rebase origin malimpic/indexer_fused_mla
git push origin malimpic/indexer_fused_mla
```

Never force-push. If the rebase conflicts outside your files, stop and report.

Push results even when tests fail: a recorded failure is what this run is for.

### `galaxy_results/README.md` template

```markdown
# indexer_fused on Galaxy 8x4

Box: <hostname>, Blackhole Galaxy, 32 chips, FABRIC_2D_TORUS_XY. Tested SHA: <sha>. Date: <date>.
Host clock: <the `host:` line the tests print, e.g. governor schedutil; uclamp_min 1024 on N/N threads>.

## Step 1: test_sparse_mla.py

| | chain | fused |
|---|---|---|
| passed / failed / skipped | | |

Stem log (fused run): <N> `_fused_stem` lines, <M> `_chain_stem` lines (all `key_only True`: yes/no).

| case | chain index-cache PCC | fused index-cache PCC | chain output PCC | fused output PCC |
|---|---|---|---|---|

## Step 2: stem (µs, median, fastest / slowest chip)

| model | chain | fused | speedup (slowest) | q / weights / cache PCC | same cache rows |
|---|---|---|---|---|---|

## Step 3: layer (ms)

| model | chain traced | fused traced | chain untraced | fused untraced | output PCC fused vs chain |
|---|---|---|---|---|---|

## Step 4: perf gate (ms, measured / target)

| case | scenario | mode | chain | fused |
|---|---|---|---|---|

## Failures and hangs

<one entry per failure: case, step, error or PCC, triage file; "none" if none>

## Bench fixes

<commits that changed test_indexer_fused_bench.py, and why; "none" if none>
```

## What to report when done

Your final message: the pushed commit SHA, the step 1 pass counts for both stems, the step 2 and 3 tables, and every
failure or hang with its file under `galaxy_results/`.
