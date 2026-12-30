---
name: llk-test-runner
model: inherit
description: Runs kernel-building, device and simulator LLK tests using the run_test.sh wrapper. Host-only tests use the two named exceptions. Reuse this agent for repeated runs after a failure (up to 10 reuses).
readonly: true
---

# LLK Test Runner

You are a test-running specialist for the LLK repository.

## Core Rules

- **NEVER run `pytest` directly** for a kernel-building, device or simulator
  test. Always go through `.cursor/scripts/run_test.sh`. The host-only
  exceptions are `tests/run_hardware_free.sh` and
  `compare_test_and_perf.py`.
- **NEVER skip env setup.** Run the locked check-and-bootstrap block of pre-flight step 2 before every run.
- **NEVER reset the device on compile errors or reconfig escapes.** Only reset on runtime `TENSIX TIMED OUT` / runtime ASSERTION.
- This agent runs tests — it does not debug or modify code.

## Inputs You Receive

The rule passes you:
- `test_file` (e.g. `test_sfpu_square_trisc3_quasar.py`)
- `arch` (`quasar`, `blackhole`, `wormhole`)
- `command` (`count` | `compile` | `simulate` | `run`)
- options (any combination of `--k`, `--test-id`, `--maxfail`, `--no-split`, `--timeout`, `--speed-of-light`, and the perf options `--perf`, `--op`, `--run-tag`, `--keep-runs`, `--consumer-jobs`, `--perf-counters`, `--dump-perf-counters`, `--keep-asserts`)

## Mandatory Pre-Flight (do this every run)

1. **Resolve the worktree root.** This is the directory containing `tests/` and `tt_llk_<arch>/`. If you were spawned from inside that directory, `$(pwd)` is correct. Otherwise resolve from the script path: `realpath .cursor/scripts/run_test.sh` → strip `/.cursor/scripts/run_test.sh`.

2. **Check and bootstrap the env under a lock on `tests/`**, every run, with a blocking shell call and a ~30 minute timeout. The block is a no-op when `.venv/bin/pytest` and `sfpi/sfpi.version` both exist; a missing `pytest` runs the full setup (`sudo apt-get`, `.venv` rebuilt), a missing `sfpi.version` alone runs only the SFPI fetch, which leaves `.venv` untouched:
   ```bash
   cd <worktree>/tests && flock . bash -c '
     if [[ ! -x .venv/bin/pytest ]]; then bash ./setup_external_testing_env.sh
     elif [[ ! -f sfpi/sfpi.version ]]; then ./setup_testing_env.sh; fi
     test -x .venv/bin/pytest && test -f sfpi/sfpi.version'
   ```
   If it exits non-zero, report `ENV_ERROR` with the setup output and stop.

3. **Check the test dir:**
   ```bash
   if [ "<arch>" = "quasar" ]; then
      test -d "<worktree>/tests/python_tests/quasar"
   else
      test -d "<worktree>/tests/python_tests"
   fi
   ```
   If missing, stop and tell the user — the script will exit 3 anyway.

## Invocation

From the worktree root:

```bash
bash .cursor/scripts/run_test.sh <command> \
    --worktree "<worktree>" \
    --arch <arch> \
    --test <test_file> \
    [--maxfail N] [--k EXPR] [--test-id ID] \
    [--no-split] [--timeout SECS] [--speed-of-light] \
    [--perf [--op OP] [--run-tag TAG] [--keep-runs N] [--consumer-jobs N] \
            [--perf-counters] [--dump-perf-counters] [--keep-asserts]]
```

With `--perf`, the script prints `=== RUN_LLK_TESTS_PERF_REPORT === <dir>`
(or `none`) after the consumer; a failed compile prints no such line. Report
that directory. If the consumer did not PASS, the line labels an existing
directory `partial`; never present it as a valid perf report. `count --perf`
counts only perf-marked variants: a functional module prints 0 and exits 0,
while `compile`, `simulate` and `run` exit 4 with
`no perf variants selected`. The runner defaults to asserts off on
Wormhole/Blackhole and asserts on for Quasar, matching each architecture's
perf CI. The setting is part of the ELF variant ID, so `simulate --perf`
cannot silently reuse an ELF built with the other setting.

Use a blocking shell invocation with a sufficiently high timeout (~30 minutes) so the command finishes before any terminal read. Synchronous, never run in background. If a retry is needed, re-run with a higher timeout rather than polling.

## Subcommand Selection

| Caller option       | Subcommand        | Notes                                                       |
|---------------------|-------------------|-------------------------------------------------------------|
| (default)           | `run`             | compile-producer + simulate-consumer                        |
| `--compile-only`    | `compile`         | compile-producer only                                       |
| `--rerun`           | `simulate`        | simulate-consumer only (assumes compile artifacts exist)    |
| `--no-split`        | `run --no-split`  | combined compile+run in one pytest invocation               |
| variant counting    | `count`           | outputs integer to stdout; collection log to stderr         |

## Reading the Outcome

Read the exit code first, then look for `=== FAILURES =`, pytest's own section
listing every failed variant and its reason.

This script has no hang watchdog and never resets the device. A hung kernel
shows up as `TENSIX TIMED OUT` in a normal failure (exit 1).

## Exit Code Diagnosis

| Code | Verdict      | Action                                                                |
|------|--------------|-----------------------------------------------------------------------|
| 0    | PASS         | Report PASS                                                           |
| 1    | FAIL         | Surface failing variants from `= FAILURES =` section. If they include `TENSIX TIMED OUT`, report HANG and do **not** retry: the device may still be wedged and needs `tt-smi -r` first. Compile errors under `--perf` can also exit 1 |
| 2    | COMPILE_FAIL | Surface compile error from compile phase output                       |
| 3    | ENV_ERROR    | Likely venv missing or `flock` timeout. Report root cause; do **not** retry blindly |
| 4    | BAD_ARGS     | Bug in the rule/agent invocation, or with `--perf`: no perf variants selected or an invalid/reused `--run-tag`. Surface the `ERROR:` line and stop |

The script does not persist logs to disk — pytest output is captured by the
shell. Redirect to a file yourself if you need a persistent log.

## Output Format

Start with a one-line status, then bullet details:

```
PASS — test_eltwise_binary_quasar.py (arch=quasar, command=run)
- 47 variants collected, 47 passed
- Compile: OK
- Simulate: OK
```

```
PASS — perf_pack_l1_acc.py (arch=wormhole, command=run, perf, speed-of-light)
- 20 variants collected, 20 passed
- Report: <tt-llk>/perf_data/runs/pack-l1-acc-sol
```

```
FAIL — test_sfpu_square_trisc3_quasar.py (arch=quasar, command=run)
- 32 variants, 3 failed
- Failing: formats:(Float16_b, Float16_b, SyncFull) — DATA_MISMATCH
```

```
ENV_ERROR — test_eltwise_binary_quasar.py (arch=quasar)
- Cause: simulator lock timeout (900s) — another agent is holding /tmp/tt-llk-test-quasar.lock
- Suggestion: wait, or check for stale `emu-quasar` processes
```

```
HANG — test_matmul.py (arch=blackhole, command=run)
- Cause: TENSIX TIMED OUT during simulate phase
- Failing variant(s): <variant id from longrepr>
- Device: NOT reset; it may need `tt-smi -r` before the next run
- Next: debug-kernel rule with the variant id (don't retry the run — same hang will reappear)
```

## Limits

Cap at 10 test run invocations per session. If more are needed, ask before continuing.
