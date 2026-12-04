---
name: run-test
description: Run LLK tests using the test runner agent. Never run pytest directly.
user_invocable: true
---

# /run-test — Run LLK Tests

Wraps `.claude/scripts/run_test.sh`, which serialises execution with `flock`,
fetches SFPI when missing, selects Quasar Aether emulation or VCS through
`QSR_SIM_BACKEND`, sets `TT_UMD_SIMULATOR_PATH`, watches the run and kills a
hang gracefully, reaps stale Aether jobs, and exposes `count` / `compile` /
`simulate` / `run` subcommands. With `--ttsim` it runs the same flow on the
in-process ttsim functional simulator instead. It is a single blocking call — invoke it like
pytest and wait for the verdict. Agents and Claude must never call `pytest`
directly for tests that build kernels or use a device or simulator, functional or
perf.

Exceptions are explicit: use `tests/run_hardware_free.sh` for the host-only
suite and `compare_test_and_perf.py` for static coverage comparison. SFPU ULP
and accuracy workflows must follow the documented raw commands in
`tests/SFPU_ULP.md` and `docs/tests/accuracy_tests.md`; this runner does not
expose `--ulp-emit`, `--ulp-measure`, or accuracy `--mode`.

## Usage

```
/run-test <test_file> [--arch <arch>] [options]
```

Examples:
```
/run-test test_eltwise_binary_quasar.py --arch quasar --count
/run-test test_eltwise_binary_quasar.py --arch quasar
/run-test test_sfpu_square_quasar.py --arch quasar --k Float16
/run-test test_eltwise_binary_quasar.py --arch quasar --rerun
/run-test test_eltwise_binary_quasar.py --arch quasar --compile-only
/run-test test_sfpu_square_quasar.py --arch quasar --no-split
/run-test test_eltwise_binary_quasar.py --arch quasar --maxfail 5
/run-test test_sfpu_fill_quasar.py --arch quasar --ttsim
/run-test test_matmul_quasar.py --arch quasar --test-id 'test_matmul_quasar.py::test_matmul[math_fidelity:LoFi-...-format:Float16->Float16-...]'
# --run-tag is single-use; choose a fresh value for every invocation.
/run-test perf_pack_l1_acc.py --arch wormhole --perf --speed-of-light --run-tag pack-l1-acc-sol-1
/run-test perf_matmul_quasar.py --arch quasar --perf --perf-counters
```

## Arguments

- `<test_file>` — required, e.g. `test_sfpu_square_quasar.py`
- `--arch <arch>` — `quasar`, `blackhole`, `wormhole`. Required unless inferable (see below)
- `--count` — collect the selected variants through the runner without
  compiling or opening a device. Reports compile-producer and consumer pytest
  item counts; stdout is the consumer (runtime-variant) integer, which the
  Quasar codegen agents size `--maxfail` and pick perf modules with. For normal
  functional tests these are the deduplicated ELF and full runtime-variant
  counts. Under `--perf`, each item expands over its `run_types`, so actual ELF
  builds and launches are the reported item counts multiplied by the number
  of run types.
  Mutually exclusive with `--compile-only`, `--rerun`, and `--no-split`. `--perf`,
  `--op`, `--k` and `--test-id` narrow the count; `--speed-of-light` builds one
  ELF per variant, so its ELF count equals the runtime count
- `--k <expr>` — pytest `-k` filter (applied to both compile-producer and consumer so the two phases stay aligned)
- `--test-id <id>` — single parametrize ID (single-quotes/brackets safe); a leading `<arch>/` rootdir prefix, as emitted by `count`/`--collect-only`, is stripped automatically
- `--op <op>` — with `--perf`, keep only SFPU sweep variants for that `MathOperation` name (repeatable; applied to count, compile and consumer)
- `--maxfail <N>` — stop after N failures
- `--rerun` — skip compile, simulate only (uses prior compile-producer artifacts)
- `--compile-only` — compile-producer only, no simulate
- `--no-split` — combined compile+run in one pytest invocation (issue-solver tests)
- `--port <N>` — deprecated and ignored: the UMD simulation host needs no port
- `--stall <secs>` — log-stall seconds that mark a hang (default 180 emulator, 1800 emulator with `ENABLE_WAVEFORM=1`, 300 silicon and ttsim)
- `--ttsim [<lib.so>]` — run on the ttsim functional simulator (any arch). With a library path the script uses it; without one, Quasar uses `QSR_TTSIM_SO_PATH` or the release pinned in `tt_metal/ttsim-version`, and Blackhole/Wormhole need the path
- `--speed-of-light` — compile runtime parameters as constants (the build the nightly `LLK perf` run measures; the PR and merge perf gates build without it)
- `--perf` — perf sweep matching each architecture's CI assert mode: `TT_LLK_DISABLE_ASSERTS=1` for Wormhole/Blackhole and `=0` for Quasar, plus `-m perf` (`--mode perf` for SFPU sweep modules) and `--dist loadgroup -n 15` for the silicon consumer. Unlike CI the local runner does not stop at the first failure (no compile `-x`, no default `--maxfail`). Asserts-on and asserts-off builds have distinct ELF variant IDs, so `simulate` cannot reuse the other kind. A module or `--k` with no perf variants exits 4. Prints a `RUN_LLK_TESTS_PERF_REPORT` line naming `perf_data/runs/<tag>` before the verdict; a non-PASS consumer marks it partial. See `perf-report` for validating a PASS result
- `--run-tag <tag>` / `--keep-runs <N>` — perf report directory name and retention (`PERF_RUN_TAG`, `PERF_KEEP_RUNS`; `--keep-runs 0` keeps all); need `--perf`. Tags match `[A-Za-z0-9][A-Za-z0-9._-]*` and are single-use
- `--consumer-jobs <N>` — silicon consumer parallelism (default 15; 0 is serial); needs `--perf`
- `--perf-counters` / `--dump-perf-counters` — counter report (a separate report kind); need `--perf`
- `--keep-asserts` — keep `LLK_ASSERT` in a `--perf` build (already the Quasar default; differs from Wormhole/Blackhole CI)

## Blocking call, hang-bounded

`run_test.sh` is a single synchronous call — invoke it and wait for the
verdict; there is no resume loop and no timeout to tune. The only wait is on
the execution lock (first-come, first-served, unbounded). Quasar uses
`QSR_AETHER_LOCK` when configured so separate compute hosts share one lock.
Once a run starts a watcher bounds it: a post-ready log stall (Aether) or
`TENSIX TIMED OUT` (silicon) is detected, killed gracefully, and reported as
HANG (exit 5). The `llk-test-runner` agent passes the Bash-tool maximum
`timeout: 600000` as a backstop only.

## Sandbox

Every `run_test.sh` call must run with `dangerouslyDisableSandbox: true` — the script needs network to the remote emulator and writes the build cache under `/tmp`, both of which a sandboxed Bash blocks (surfacing as a false `ENV_ERROR`). The flag is a no-op when the run is already un-sandboxed, e.g. the headless codegen launchers (`batch_generate.sh` / `run_5_kernels.sh`) run `claude -p --dangerously-skip-permissions`. The `llk-test-runner` agent applies it automatically.

## Arch Inference

If `--arch` is not provided, infer in this order:
1. **Test path**: file lives in `tests/python_tests/quasar/` → `quasar`
2. **Filename suffix**: `*_quasar.py` / `*_blackhole.py` / `*_wormhole.py` → use that
3. Otherwise (top-level cross-arch tests like `test_matmul.py`): ask the user

## What to Do

1. **Parse** the test file, arch (or infer), and options.

2. **Pick a subcommand** for the script:
   - `--count` → `count`
   - `--compile-only` → `compile`
   - `--rerun` → `simulate`
   - `--no-split` → `run --no-split` (combined invocation)
   - Default → `run` (compile then simulate)

3. **Spawn the `llk-test-runner` agent** — synchronously, in the foreground. Never set `run_in_background`, and never end your turn while it runs: a sim orphaned by an ended turn leaks a remote emulator job. Its system prompt covers env setup, script invocation, exit-code diagnosis, and output formatting — just pass the inputs:

   ```
   Agent tool:
     subagent_type: "llk-test-runner"
     description: "Run tests: {test_file} ({arch})"
     prompt: |
       test_file: {test_file}
       arch:      {arch}
       command:   {compile|simulate|run|count}
       options:   {whatever applies from --k / --test-id / --maxfail / --no-split /
                   --speed-of-light / --perf / --op / --run-tag / --keep-runs / --consumer-jobs /
                   --perf-counters / --dump-perf-counters / --keep-asserts}
       backend:   {ttsim, plus --sim-path <lib.so> when given — only with --ttsim}
   ```

4. **Relay** both labeled ELF and runtime totals for `--count`; no PASS verdict
   or device run is expected. Otherwise relay the agent's verdict. For `--perf`,
   include the report directory; a PASS says nothing about whether the numbers
   are plausible, so hand off to `perf-report` validation. On FAIL or
   COMPILE_FAIL, suggest `/debug-kernel`. On HANG, surface the diagnosis and stop — don't auto-retry (the same hang reappears; the script already reset the device / reaped the emulator job). On ENV_ERROR, one retry is acceptable (the emulator may have been transiently congested); a persistent ENV_ERROR needs a human.

## Inspecting a wedged device manually

On a silicon (BH/WH) hang the script resets the device with `tt-smi -r`. To read Tensix state before a reset, run the triage script standalone:

```bash
source tests/.venv/bin/activate
python3 .claude/scripts/llk_triage.py --arch blackhole \
    [--location 0,0] [--device-id 0]
```
