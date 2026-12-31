---
name: run-test
description: Run LLK tests that build kernels or use a card or simulator, functional or perf, through run_test.sh, and read the result. Use whenever such a test has to be counted, compiled, run or rerun. Never run pytest directly for them.
user_invocable: true
---

# /run-test — Run LLK Tests

Wraps `.claude/scripts/run_test.sh`, which serialises simulator and silicon access (flock), sets `TT_UMD_SIMULATOR_PATH`, and exposes `count` / `compile` / `simulate` / `run` subcommands. Agents and Claude must never call `pytest` directly for tests that build kernels or use a device or simulator, functional or perf.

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
/run-test test_sfpu_square_trisc3_quasar.py --arch quasar --k Float16
/run-test test_eltwise_binary_quasar.py --arch quasar --rerun
/run-test test_eltwise_binary_quasar.py --arch quasar --compile-only
/run-test test_sfpu_square_trisc3_quasar.py --arch quasar --no-split
/run-test test_eltwise_binary_quasar.py --arch quasar --maxfail 5
/run-test test_matmul_quasar.py --arch quasar --test-id 'test_matmul_quasar.py::test_matmul[...-formats:Float16->Float16-math_fidelity:LoFi-...]'
# --run-tag is single-use; choose a fresh value for every invocation.
/run-test perf_pack_l1_acc.py --arch wormhole --perf --speed-of-light --run-tag pack-l1-acc-sol-1
/run-test perf_matmul_quasar.py --arch quasar --perf --perf-counters
```

`bash .claude/scripts/run_test.sh --help` describes every option and exit code. Read it before
you use an option that is not in the examples. What is easy to get wrong:

- `--k Int32` also selects `UInt32`: the filter matches substrings and ignores case.
- `--rerun` uses the ELFs of the last compile, which deletes all earlier ones.
- `--maxfail` is 10 unless you pass `--perf`. Use `--maxfail 0` to see every failure.
- `--count` counts the whole file; `--k` and `--test-id` do not narrow it.
- Run perf tests with `--perf`, and not together with functional tests.

## Arch Inference

If neither `--arch` nor the request names it, infer in this order:
1. **Test path**: file lives in `tests/python_tests/quasar/` → `quasar`
2. **Filename suffix**: `*_quasar.py` / `*_blackhole.py` / `*_wormhole.py` → use that
3. **The card in this machine**: `lspci -d 1e52:` names it
4. Otherwise: ask the user

## Steps

Run the tests yourself, in the main session: what to run next depends on what you are
changing and on the last result. Work from the tt-llk root.

1. **Check the environment.** This does nothing when it is complete. A missing `pytest`
   triggers the full setup (`sudo apt-get`, `.venv` rebuilt); a missing `sfpi.version`
   triggers only the SFPI download. If it fails, report its output and stop.

   ```bash
   (cd tests && flock . bash -c '
     if [[ ! -x .venv/bin/pytest ]]; then bash ./setup_external_testing_env.sh
     elif [[ ! -f sfpi/sfpi.version ]]; then ./setup_testing_env.sh; fi
     test -x .venv/bin/pytest && test -f sfpi/sfpi.version')
   ```

2. **Run the script**, with the output in a file, because a sweep prints thousands of lines.
   Give the file a name of your own; other sessions use `/tmp` too:

   ```bash
   bash .claude/scripts/run_test.sh <command> --worktree "$PWD" --arch <arch> \
       --test <test_file> [options] > /tmp/llk-run-<name>.log 2>&1; echo "exit $?"
   ```

   | Asked for | `<command>` |
   |---|---|
   | (default) | `run`: compile, then simulate |
   | `--compile-only` | `compile` |
   | `--rerun` | `simulate` |
   | `--no-split` | `run --no-split` |
   | `--count` | `count` |

   All other options are passed on unchanged. Run a small selection in the
   foreground; it takes seconds. A full sweep can take up to 30 minutes and can wait 15 more
   for the lock: start it as a background task and continue with other work, or set the tool
   timeout high enough. The run is over when the shell command returns. Do not start a second
   run on the same architecture meanwhile; it would only wait for the lock.

3. **Read the result.** The verdict alone is not enough:

   ```bash
   grep -aE 'RUN_LLK_TESTS|ERROR:|=====.* in [0-9.]+s' /tmp/llk-run-<name>.log
   ```

   `run` prints two pytest summaries. The first is the compile phase, where "passed" means
   compiled; only the last is from the card or simulator. Compare its passed and skipped
   counts with what you meant to test. A PASS in which everything was skipped tested nothing.
   For failures, read the `= FAILURES =` section of the file.

| Exit | Verdict | What to do |
|---|---|---|
| 0 | PASS | Check the counts as above |
| 1 | FAIL | Read the failing variants, then debug with `debug-kernel` |
| 2 | COMPILE_FAIL | Read the first compiler error, then debug with `debug-kernel` |
| 3 | ENV_ERROR | Missing environment, or the lock was not free in time. Fix the cause before a retry |
| 4 | BAD_ARGS | Fix what the `ERROR:` line names: the invocation, a selection without variants, a reused `--run-tag`, or `simulate` for variants that were not compiled |
| 5 | HANG | Read the `RUN_LLK_TESTS_HANG` block. The script has already killed the run and, on silicon, reset the card. Rerun only after changing something: the same hang comes back |

`count` prints no verdict; report both the ELF and the runtime totals.

With `--perf`, report the directory from the `RUN_LLK_TESTS_PERF_REPORT` line. `partial`
there means it is not a valid report. PASS does not mean the numbers are plausible: check
them with `perf-report`.

When you report to the developer, give the command, the counts, the failing variants with
their error, and what you did not run.

## LLK Triage on Hang

When `run_test.sh` detects a silicon hang (exit 5), after killing the
consumer tree and before resetting the device, it runs `.claude/scripts/llk_triage.py`.
For a parallel `--perf` consumer it scans the core of every worker and reports
the unfinished ones. Output appears in the `RUN_LLK_TESTS_HANG` block as:

```
--- llk-triage ---
=== LLK TRIAGE ===
Arch:     blackhole
Location: 0,0
Device:   0
== Mailbox state ==
  Unpacker       @ 0x...  =  0x000000FF  (KERNEL_COMPLETE)
  Math           @ 0x...  =  0x00000000  (KERNEL_STARTED)
  ...
Kernel threads past entry, not yet complete: Math (stuck @ 0x...)
== RISC debug state ==
  TRISC1   in_reset=False  halted=False  ebreak=False  pc=0x...  pc2=0x... (no change)
  ...
== Tensix CFG registers ==
  { ... ALU, unpack, pack, relu config, GPRs, counters ... }
=== END LLK TRIAGE ===
--- end llk-triage ---
```

The cores can already be in reset when triage connects (`in_reset=True`, no PC), as in
hangs provoked on a Blackhole card. Then only the mailboxes tell which thread did not finish.

Standalone use (e.g., to inspect a wedged device manually):

```bash
source tests/.venv/bin/activate
python3 .claude/scripts/llk_triage.py --arch blackhole \
    [--location 0,0] [--device-id 0]
```
