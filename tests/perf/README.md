# Runtime performance tests

One generic flow for every runtime perf benchmark: run the binary, compare each case with its golden, report,
and optionally update the golden. Nothing in `tests/perf` knows about a specific benchmark.

## How a run works

Running `pytest ... tests/perf/test_suites.py::test_perf[pgm_dispatch]`:

1. `test_suites.py` has one test per entry in `suites.yaml`; `registry.py` loads the `pgm_dispatch` entry: which
   binary to run, its golden, its repetitions and its pass/fail thresholds.
2. The `perf` fixture from `plugin.py` hands the suite to `session.py`, which drives the rest.
3. `runner.py` starts the benchmark binary and collects the JSON file it writes.
4. `contract.py` reads that JSON and reduces it to one value per case, e.g. the min of the repetitions.
5. `compare.py` checks each value against `golden.py`'s stored value for this environment: PASS, REGRESSION
   (too slow), STALE (too fast, the golden needs updating), or NEW, MISSING, ERROR.
6. Cases outside tolerance are run once more and only keep that status if the re-run agrees.
7. `session.py` writes `measurements.json`, and `report.py` prints the summary and writes it to the GitHub step
   summary.
8. With `--perf-update`, `update.py` rewrites the golden. CI never does this.
9. The test passes or fails based on the comparison.

The benchmark's only job is to follow the contract in `perf_contract.hpp`:

- **Declare what it measures.** At startup it calls `declare_metric`, e.g. `IterationTime` in seconds, lower is
  better, take the min, and names its swept arguments, e.g. `kernel_size`.
- **Write JSON.** Google Benchmark binaries already do; the declaration lands in the JSON header and each case is
  a row like `brisc_only_trace/kernel_size:256`. Other binaries write the same shape with `write_result()`.

## Pieces

| Piece | Where |
|---|---|
| Output contract | `perf_contract.hpp` (all binaries), `perf_contract_benchmark.hpp` (Google Benchmark binaries) |
| Suite registry | `suites.yaml`: binary, golden, repetitions, thresholds |
| Goldens | `goldens/<suite>.json` next to the benchmark source, one value per case per environment |
| Results | `generated/perf/<suite>/<environment>/`: raw output, logs, `measurements.json`, `summary.md` |

## The contract

A binary declares each gated metric once and reports it for every case:

```cpp
#include "perf/perf_contract_benchmark.hpp"
tt::perf::declare_metric("IterationTime", {"s", tt::perf::Better::Lower, tt::perf::Aggregate::Min});
```

Swept arguments are named (`->ArgName("kernel_size")`) so cases read `variant/kernel_size:256` and group
without extra configuration. Context that explains a perf shift, such as AICLK, is recorded with
`add_case_context` or `add_run_context` and shown next to the comparison. Binaries that are not Google Benchmark
executables call `tt::perf::write_result` with the path in `$TT_PERF_OUTPUT`.

## Running

```bash
python -m pytest --noconftest -p tests.perf.plugin "tests/perf/test_suites.py::test_perf[pgm_dispatch]" \
    --perf-environment=wh_n300_perf [--perf-filter=REGEX] [--perf-all]
```

`--perf-filter` replaces any `--benchmark_filter` in the suite's args, so it can select cases outside the suite.

A case fails when it is more than `regression_pct` worse (REGRESSION) or more than `improvement_pct` better
(STALE, the golden needs updating). `policy.environments` sets different tolerances for a noisier environment, and
a matching case override still wins. Cases outside tolerance are re-run once and only fail if the re-run agrees.
Nothing is re-run when more than one case and more than a quarter of the suite are outside tolerance, since that
shift is systematic, or in `enforce: false` suites. A single case outside tolerance is always re-run. If the re-run itself fails, the first run's statuses stand and the report says so.
NEW, MISSING and ERROR cases also fail. Suites with `enforce: false` report without failing on REGRESSION or
STALE until their noise is understood.

## Updating goldens

Updates never run in CI. From a CI run's artifacts, or from a local run on a matching machine:

```bash
python -m tests.perf update --from-run <github-run-id> [--suite NAME] [--force]
python -m pytest ... --perf-update [--force]
```

Only cases outside tolerance are written. When a case was re-run, both runs must agree and the value nearer the old
golden is written. When there was no re-run (a systematic shift, an `enforce: false` suite, or a re-run that
failed), the single run's value is written, so review those diffs for outliers. In-band cases are never rewritten,
so small regressions cannot accumulate. Without `--force` the update writes nothing if any case regressed,
errored, is new, or (on an unfiltered run) is missing. With `--force` those are
accepted: regressions and new cases are written, missing cases are removed. Filtered runs never remove cases.

To record a speedup only when two CI runs agree on it, confirm with a second run:

```bash
python -m tests.perf update --from-run <run> --confirm-with-run <previous run> --suite NAME --environment ENV
```

`--confirm-with-run` keeps only the STALE cases the other run also measured as STALE, and refuses a suite and
environment the other run has no results for. It needs no hardware, only `gh` signed in.

`.github/workflows/runtime-perf-watch.yaml` watches the scheduled runs. It opens one issue per suite and
environment that regresses in two runs in a row and bisects it on a perf runner. When the same cases are STALE
in two runs in a row, it opens an issue with the command above, filled in, for a person to run and submit as a
`[Test Only]` PR. Until the repository variable `RUNTIME_PERF_WATCH_LIVE` is `true`, the watch only reports
what it would do.

For a regression, the author of the culprit commit the bisect finds is assigned and expected to fix or revert
it. Only if nobody acts within a grace period (48 working hours by default, 8 for p1; label `autofix:skip` to
opt out) does an AI agent draft a fix PR, labelled `ai-generated`. It leaves draft only when it is small, passes
the runtime pipelines it could affect compared with main, and is labelled `pr-risk:low`; review is requested
only after pre-commit, PR Gate (with clang-tidy) and the static checks pass, and the agent may repair a failed
check at most twice. Code owners approve it; nothing merges automatically. The same watch covers the nightly
(Runtime) Unit and Sanity Tests: a job that fails its test step two nights in a row gets one issue (or one
comment on the CI auto-triage issue for that job), a rerun to rule out a flaky failure, a bisect on the SKU's
runner and the same author-first fix flow. See `tests/perf/autofix/HANDOFF.md`.

## Comparing two runs

```bash
python -m tests.perf report generated/perf/pgm_dispatch/wh_n300_perf/measurements.json [base.json] [--all]
```
