#!/bin/bash
# run_test.sh — centralised LLK test runner for AI agents.
#
# Encapsulates the two-step compile-then-simulate flow, flock-based simulator
# serialisation, and temp-file lifecycle so agents never have to manage any of
# that themselves. Stale simulation hosts are killed by SimulationServer.
#
# Usage:
#   run_test.sh <COMMAND> --worktree DIR --arch ARCH --test FILE [FILE ...] [OPTIONS]
#
# Commands:
#   count     Count the variants of whole files, without compiling or opening a
#             device; --k and --test-id do not narrow it. Prints the compile
#             (ELF) item count to stdout, and both that and the consumer
#             (runtime) item count, with all test IDs, to stderr. With --perf
#             each item still expands over its run types.
#   compile   Run compile-producer step (parallel, no flock needed)
#   simulate  Run the consumer step (flock-serialised; serial, except --perf
#             on silicon, which uses --dist loadgroup -n <consumer-jobs>).
#             Quasar uses the UMD simulator; Blackhole/Wormhole run on silicon.
#   run       compile + simulate in sequence (most common agent use case)
#
# Required:
#   --worktree DIR    Absolute path to the LLK working directory
#                     (contains tests/ and tt_llk_<arch>/ as direct children)
#   --arch     ARCH   Target architecture (quasar, blackhole, ...)
#   --test     FILE   Test file name, e.g. test_sfpu_square_trisc3_quasar.py. More
#                     file names may follow it; all run with the same options.
#
# Optional:
#   --maxfail  N      Stop after N failures (simulate/run; default: 10, or no limit
#                     with --perf). 0 means no limit; use it for verification.
#   --k        EXPR   pytest -k filter, applied to compile and simulate alike. Matches
#                     substrings and ignores case: Int32 also selects UInt32.
#   --op       OP     SFPU op filter for --perf sweeps, a MathOperation name (pytest
#                     --op; repeatable; applies to count too)
#   --test-id  ID     A single variant, as FILE::FUNCTION[ID]; count prints the IDs
#                     (single-quotes, brackets, commas are safe — no escaping needed)
#   --port     PORT   Deprecated, ignored
#   --timeout  SECS   pytest --timeout ceiling (default: 600)
#   --jobs     N      Compile parallelism (default: 15)
#   --lock     FILE   flock lock file (default: /tmp/tt-llk-test-<arch>.lock)
#                     Per-arch by default so QSR/BH/WH agents only block on
#                     same-arch peers (the simulator or that arch's silicon).
#   --lock-timeout N  Seconds to wait for the lock (default: 900)
#   --sim-path PATH   Override TT_UMD_SIMULATOR_PATH
#                     (default: /proj_sw/user_dev/$USER/tt-umd-simulators/build/emu-<arch>-1x3)
#   --speed-of-light  Compile the runtime parameters as constants. The nightly LLK perf
#                     run measures this build; the PR and merge perf gates do not.
#   --perf            Perf sweep with CI's build: selects -m perf (and
#                     --mode perf for SFPU sweep modules), sets
#                     TT_LLK_DISABLE_ASSERTS=1 for Wormhole/Blackhole and =0
#                     for Quasar, and on silicon runs the consumer with
#                     --dist loadgroup -n <consumer-jobs>.
#                     Unlike CI it does not stop at the first failure: the
#                     default --maxfail and the compile -x are dropped, so one
#                     failing variant does not cut the sweep short. Asserts off
#                     is the Wormhole/Blackhole CI build; Quasar perf CI keeps
#                     them by default. Prints the report directory in a
#                     RUN_LLK_TESTS_PERF_REPORT line before the verdict, marked
#                     partial when the consumer did not pass. Selecting no perf
#                     variant is exit 4.
#   --run-tag  TAG    Perf report directory name, perf_data/runs/<TAG>
#                     (sets PERF_RUN_TAG; default local-<utc timestamp>-<pid>;
#                     an existing report directory is refused, again under the
#                     lock, which only serialises runs sharing that lock).
#                     Must match [A-Za-z0-9][A-Za-z0-9._-]*
#   --keep-runs N     Perf run directories to retain (sets PERF_KEEP_RUNS;
#                     default 10; 0 keeps all). Raise it for A/B or repeat series.
#   --consumer-jobs N Silicon consumer parallelism in --perf mode (default: 15,
#                     as CI). 0 runs the consumer serially.
#   --perf-counters   Pass --enable-perf-counters (a separate report kind).
#   --dump-perf-counters
#                     Also write raw counter values (<module>.counters.csv).
#   --keep-asserts    In --perf mode, keep LLK_ASSERT compiled in. This is the
#                     Quasar default and differs from Wormhole/Blackhole CI. ELFs
#                     with and without asserts are distinct, so simulate cannot
#                     reuse the other kind.
#   --no-split        Skip compile-producer step; run pytest --run-simulator without
#                     --compile-consumer (combined compile+run in one pytest invocation).
#                     Use for issue-solver tests that don't pre-build ELFs.
#   --log-dir  DIR    DEBUG-ONLY. When set, append combined stdout+stderr from each
#                     phase to <DIR>/compile.log and <DIR>/run.log (created if missing).
#                     Output still streams to the terminal as usual; the file is only
#                     so you can scroll back through long verification runs and see
#                     in-timeline what happened. Default: no log file.
#   --progress        Manual-debug aid: emit a periodic `[progress]` status line to
#                     stderr during the compile and simulate phases (elapsed time;
#                     in simulate also the age of the last output line). Off by
#                     default. Use when a phase is quiet for tens of seconds (Quasar
#                     model load, BH/WH long compile) and you want to know it's
#                     still alive vs. silently stuck.
#   --progress-interval N
#                     Seconds between progress lines (default: 30). Ignored unless
#                     --progress is set.
#   --verbose         Print step headers to stderr
#
# Exit codes:
#   0  All tests passed (or count written to stdout successfully)
#   1  One or more tests failed
#   2  Compile step failed (from compile and run)
#   3  Environment error (flock timeout, venv missing)
#   4  Usage / validation error (missing required options), no variants
#      selected, or selected variants that were not compiled. With --perf also
#      an invalid or already used --run-tag
#   5  Hang detected by watchdog. Both modes watch the consumer's stdout
#      cadence via a heartbeat file's mtime; if it goes quiet past the per-mode
#      threshold (QSR=120s, silicon=300s) the watchdog kills the consumer tree.
#      Silicon additionally runs llk_triage.py and tt-smi -r.
#      See _watchdog_emu / _watchdog_silicon.
#
# The script blocks until completion and returns one
# of the exit codes above — the agent reads that code and decides the diagnosis
# (PASS / compile error / test failure / ENV_ERROR / HANG) without parsing
# internals. A HANG (exit 5) is the side-channel signal that the device or
# simulator wedged, distinct from a normal test failure (exit 1) — same trick
# as tt-metal's run_safe_pytest.sh uses with tt-triage.
#
# Examples:
#   # Count variants before deciding --maxfail
#   VARIANT_COUNT=$(bash "$WORKTREE_DIR/.claude/scripts/run_test.sh" count \
#       --worktree "$WORKTREE_DIR" --arch quasar --test test_sfpu_square_trisc3_quasar.py)
#
#   # Compile + simulate, stop after 5 failures
#   bash "$WORKTREE_DIR/.claude/scripts/run_test.sh" run \
#       --worktree "$WORKTREE_DIR" --arch quasar --test test_sfpu_square_trisc3_quasar.py \
#       --maxfail 5
#   RUN_EXIT=$?
#
#   # Verification run — full matrix, no failure limit
#   bash "$WORKTREE_DIR/.claude/scripts/run_test.sh" run \
#       --worktree "$WORKTREE_DIR" --arch quasar --test test_sfpu_square_trisc3_quasar.py \
#       --maxfail 0
#
#   # Single variant by parametrize ID (single-quotes and brackets are safe)
#   bash "$WORKTREE_DIR/.claude/scripts/run_test.sh" simulate \
#       --worktree "$WORKTREE_DIR" --arch quasar --test test_sfpu_square_trisc3_quasar.py \
#       --test-id "test_sfpu_square_trisc3_quasar.py::test_sfpu_square_trisc3_quasar[...-dest_sync:Full-...]"
#
#   # Perf report, speed-of-light build as the nightly LLK perf run measures.
#   # A run tag is single-use: pick a new one for every run.
#   bash "$WORKTREE_DIR/.claude/scripts/run_test.sh" run \
#       --worktree "$WORKTREE_DIR" --arch wormhole --test perf_pack_l1_acc.py \
#       --perf --speed-of-light --run-tag pack-l1-acc-sol

# ── Parse ────────────────────────────────────────────────────────────────────

# The help text is the header comment, up to the Parse marker.
_print_help() {
  sed -n '2,/^# ── Parse/{/^# ── Parse/d;s/^# \{0,1\}//p}' "$0"
}

CMD="${1:-}"
shift 2>/dev/null || true

WORKTREE=""
ARCH=""
TEST_FILES=()
MAXFAIL="10"
MAXFAIL_SET="false"
K_FILTER=""
OP_FILTERS=()
TEST_ID=""
TIMEOUT="600"
JOBS="15"
LOCKFILE=""  # set in _validate based on ARCH if not user-overridden
LOCK_TIMEOUT="900"
SIM_PATH=""
NO_SPLIT="false"
SPEED_OF_LIGHT="false"
PERF="false"
RUN_TAG=""
KEEP_RUNS=""
CONSUMER_JOBS="15"
CONSUMER_JOBS_SET="false"
PERF_REPORT_DIR=""
PERF_COUNTERS="false"
DUMP_PERF_COUNTERS="false"
KEEP_ASSERTS="false"
LOG_DIR=""
PROGRESS_ENABLED="false"
PROGRESS_INTERVAL="30"
VERBOSE="false"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --worktree)      WORKTREE="$2";      shift 2 ;;
    --arch)          ARCH="$2";          shift 2 ;;
    --test)          TEST_FILES+=("$2"); shift 2 ;;
    --maxfail)       MAXFAIL="$2"; MAXFAIL_SET="true"; shift 2 ;;
    --k)             K_FILTER="$2";      shift 2 ;;
    --op)            OP_FILTERS+=("$2"); shift 2 ;;
    --test-id)       TEST_ID="$2";       shift 2 ;;
    --port)          shift 2 ;;
    --timeout)       TIMEOUT="$2";       shift 2 ;;
    --jobs)          JOBS="$2";          shift 2 ;;
    --lock)          LOCKFILE="$2";      shift 2 ;;
    --lock-timeout)  LOCK_TIMEOUT="$2";  shift 2 ;;
    --sim-path)      SIM_PATH="$2";      shift 2 ;;
    --log-dir)       LOG_DIR="$2";       shift 2 ;;
    --progress)      PROGRESS_ENABLED="true"; shift ;;
    --progress-interval) PROGRESS_INTERVAL="$2"; shift 2 ;;
    --speed-of-light) SPEED_OF_LIGHT="true"; shift ;;
    --perf)          PERF="true";        shift   ;;
    --run-tag)       RUN_TAG="$2";       shift 2 ;;
    --keep-runs)     KEEP_RUNS="$2";     shift 2 ;;
    --consumer-jobs) CONSUMER_JOBS="$2"; CONSUMER_JOBS_SET="true"; shift 2 ;;
    --perf-counters) PERF_COUNTERS="true"; shift ;;
    --dump-perf-counters) DUMP_PERF_COUNTERS="true"; shift ;;
    --keep-asserts)  KEEP_ASSERTS="true"; shift  ;;
    --no-split)      NO_SPLIT="true";    shift   ;;
    --verbose|-v)    VERBOSE="true";     shift   ;;
    --help|-h)
      _print_help
      exit 0
      ;;
    -*)
      echo "ERROR: Unknown option: $1" >&2
      echo "Run with --help for usage." >&2
      exit 4
      ;;
    *)
      TEST_FILES+=("$1")
      shift
      ;;
  esac
done

# ── Helpers ───────────────────────────────────────────────────────────────────

_vlog() {
  if [[ "$VERBOSE" == "true" ]]; then
    echo "[run_llk_tests] $*" >&2
  fi
}

# The test files as one comma-separated label for messages.
_test_label() {
  local joined
  [[ ${#TEST_FILES[@]} -eq 0 ]] && return 0
  printf -v joined '%s, ' "${TEST_FILES[@]}"
  printf '%s' "${joined%, }"
}

# Validate required args and derive VENV, TEST_DIR, SIM_PATH.
# Sets these as script-global variables; exits on any problem.
_validate() {
  local errors=0
  [[ -z "$WORKTREE"  ]] && { echo "ERROR: --worktree is required" >&2; ((errors++)); }
  [[ -z "$ARCH"      ]] && { echo "ERROR: --arch is required"     >&2; ((errors++)); }
  [[ ${#TEST_FILES[@]} -eq 0 ]] && { echo "ERROR: --test is required" >&2; ((errors++)); }
  [[ -n "$TEST_ID" && ${#TEST_FILES[@]} -gt 1 ]] && { echo "ERROR: --test-id takes exactly one test file" >&2; ((errors++)); }
  [[ $errors -gt 0 ]] && exit 4

  VENV="${WORKTREE}/tests/.venv"
  # Test layout is arch-dependent:
  #   quasar              → tests/python_tests/quasar/  (arch-specific *_quasar.py)
  #   blackhole/wormhole  → tests/python_tests/         (cross-arch tests, CHIP_ARCH selects)
  case "$ARCH" in
    quasar)              TEST_DIR="${WORKTREE}/tests/python_tests/quasar" ;;
    blackhole|wormhole)  TEST_DIR="${WORKTREE}/tests/python_tests"        ;;
    *)                   TEST_DIR="${WORKTREE}/tests/python_tests/${ARCH}" ;;
  esac

  if [[ ! -d "$VENV" ]]; then
    echo "ERROR: venv not found: ${VENV}" >&2
    echo "       Run 'bash ./setup_external_testing_env.sh' (needs sudo) in ${WORKTREE}/tests/ first." >&2
    exit 3
  fi
  if [[ ! -d "$TEST_DIR" ]]; then
    echo "ERROR: test directory not found: ${TEST_DIR}" >&2
    exit 3
  fi
  local test_file
  for test_file in "${TEST_FILES[@]}"; do
    if [[ ! -f "${TEST_DIR}/${test_file}" ]]; then
      echo "ERROR: test file not found: ${TEST_DIR}/${test_file}" >&2
      echo "       Hint: blackhole/wormhole tests live at tests/python_tests/," >&2
      echo "             quasar tests live at tests/python_tests/quasar/." >&2
      exit 3
    fi
  done
  # pytest prints Quasar IDs relative to python_tests/, but runs in quasar/ here.
  [[ "$ARCH" == "quasar" ]] && TEST_ID="${TEST_ID#quasar/}"

  if [[ -z "$SIM_PATH" ]]; then
    SIM_PATH="/proj_sw/user_dev/${USER}/tt-umd-simulators/build/emu-${ARCH}-1x3"
  fi

  # Per-arch lock file: QSR/BH/WH agents only serialise against their own arch.
  if [[ -z "$LOCKFILE" ]]; then
    LOCKFILE="/tmp/tt-llk-test-${ARCH}.lock"
  fi

  # An inherited LLK_HOME would compile another tree and write its perf_data.
  export LLK_HOME="${WORKTREE}"
  # Mode inferred from arch: quasar runs against the UMD simulator; blackhole
  # and wormhole run against physical silicon. Hardware mode skips the
  # --run-simulator flag and TT_UMD_SIMULATOR_PATH.
  case "$ARCH" in
    quasar)              MODE="simulator" ;;
    blackhole|wormhole)  MODE="hardware"  ;;
    *)                   MODE="simulator" ;;
  esac

  if [[ "$PERF" == "true" ]]; then
    # A perf report covers the whole sweep; stopping early leaves a partial CSV.
    [[ "$MAXFAIL_SET" == "false" ]] && MAXFAIL=""
    if [[ -n "$MAXFAIL" && ( "$CMD" == "run" || "$CMD" == "simulate" ) ]]; then
      echo "WARNING: --maxfail ${MAXFAIL} with --perf: the report is partial if the sweep stops early." >&2
    fi
    if [[ -z "$RUN_TAG" ]]; then
      RUN_TAG="local-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    fi
    # The report writer prunes this path's siblings, so refuse absolute or ../ tags.
    if [[ ! "$RUN_TAG" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
      echo "ERROR: --run-tag must match [A-Za-z0-9][A-Za-z0-9._-]*, got '${RUN_TAG}'" >&2
      exit 4
    fi
    PERF_REPORT_DIR="${WORKTREE}/perf_data/runs/${RUN_TAG}"
    # The report writer only replaces what this sweep produces, so a reused tag
    # mixes old and new rows.
    if [[ "$CMD" == "run" || "$CMD" == "simulate" ]] && [[ -e "$PERF_REPORT_DIR" ]]; then
      echo "ERROR: perf report directory already exists: ${PERF_REPORT_DIR}" >&2
      echo "       Pick a new --run-tag." >&2
      exit 4
    fi
    if [[ -n "$KEEP_RUNS" && ! "$KEEP_RUNS" =~ ^[0-9]+$ ]]; then
      echo "ERROR: --keep-runs must be a non-negative integer, got '${KEEP_RUNS}'" >&2
      exit 4
    fi
    if [[ ! "$CONSUMER_JOBS" =~ ^[0-9]+$ ]]; then
      echo "ERROR: --consumer-jobs must be a non-negative integer, got '${CONSUMER_JOBS}'" >&2
      exit 4
    fi
    # A leading zero would otherwise read as octal ("08" is an error).
    CONSUMER_JOBS=$((10#$CONSUMER_JOBS))
    local op
    for op in ${OP_FILTERS+"${OP_FILTERS[@]}"}; do
      if [[ ! "$op" =~ ^[A-Za-z0-9_]+$ ]]; then
        echo "ERROR: --op must be an SFPU op name, got '${op}'" >&2
        exit 4
      fi
    done
  elif [[ -n "$RUN_TAG$KEEP_RUNS${OP_FILTERS[*]}" || "$CONSUMER_JOBS_SET$PERF_COUNTERS$DUMP_PERF_COUNTERS$KEEP_ASSERTS" == *true* ]]; then
    echo "ERROR: --op, --run-tag, --keep-runs, --consumer-jobs, --perf-counters, --dump-perf-counters and --keep-asserts need --perf" >&2
    exit 4
  fi
}

# pytest exit 5 means nothing was collected: the module, --k or --op selects no
# variants. That is a bad selection, not a hang or a compile failure.
_no_variants() {
  echo "ERROR: no $([[ "$PERF" == "true" ]] && echo "perf ")variants selected in $(_test_label)${K_FILTER:+ with --k '${K_FILTER}'}${OP_FILTERS[*]:+ with --op ${OP_FILTERS[*]}}${TEST_ID:+ (--test-id)}" >&2
}

# pytest selection and report flags shared by every phase of a --perf run, so
# count, compile and simulate select the same variants.
_perf_pytest_args() {
  PERF_PYTEST_ARGS=()
  [[ "$PERF" == "true" ]] || return 0
  PERF_PYTEST_ARGS=(-m perf --mode perf)
  [[ "$PERF_COUNTERS" == "true" ]] && PERF_PYTEST_ARGS+=(--enable-perf-counters)
  [[ "$DUMP_PERF_COUNTERS" == "true" ]] && PERF_PYTEST_ARGS+=(--dump-perf-counters)
  local op
  for op in ${OP_FILTERS+"${OP_FILTERS[@]}"}; do
    PERF_PYTEST_ARGS+=(--op "$op")
  done
  return 0
}

# --perf build env: asserts off on Wormhole/Blackhole and on for Quasar, as in CI.
_perf_env_prefix() {
  PERF_ENV=()
  [[ "$PERF" == "true" ]] || return 0
  # Set both ways, so an exported TT_LLK_DISABLE_ASSERTS cannot override the flag.
  if [[ "$KEEP_ASSERTS" == "true" || "$ARCH" == "quasar" ]]; then
    PERF_ENV+=(TT_LLK_DISABLE_ASSERTS=0)
  else
    PERF_ENV+=(TT_LLK_DISABLE_ASSERTS=1)
  fi
  return 0
}

# ── watchdog ──────────────────────────────────────────────────────────────────
# Hang detection runs as a sidecar process during _do_simulate. It writes
# HANG_LOG as the side-channel signal that the wrapper checks after wait —
# non-empty = "this was a hang, not a normal pytest failure" (same pattern as
# tt-metal's run_safe_pytest.sh uses with tt-triage's log file).
#
# Both flavours poll a heartbeat file's mtime (fed by tee-ing consumer
# stdout/stderr). They differ only in stall threshold and on-trip cleanup:
#   * QSR (emulation): emu-quasar-1x3 is an SSH wrapper that blocks on a
#     remote Zebu emulator — local CPU ticks stay flat for tens of seconds
#     even when the remote model is healthy, so a CPU-tick signal produces
#     false positives. SSH output cadence (model-load INFO lines, xtor
#     init, pytest progress) is the only reliable local signal.
#   * BH/WH (silicon): same heartbeat signal. On stall, _do_simulate
#     runs llk_triage.py (mailbox, RISC and Tensix CFG state, to stderr) and
#     tt-smi -r afterwards.

HANG_POLL_SECS=5
HANG_STALL_QUASAR=120       # absorbs Zebu model-load quiet phases (~30s max)
HANG_STALL_SILICON=300      # loose: absorbs compile-consumer's quiet phases
LLK_TRIAGE_SCRIPT_REL=".claude/scripts/llk_triage.py"

# Background ticker: prints a `[progress]` line to stderr every
# PROGRESS_INTERVAL seconds for as long as the supervised PID is alive. Lets
# the caller see "still in compile / still in simulate" during phases that go
# tens of seconds without output (Zebu model load, BH/WH long compile).
# Heartbeat is optional: when supplied, the line also includes "last_output=Ns
# ago" so a quiet but progressing phase looks different from a wedged one.
_progress_ticker() {
  local supervised_pid="$1" heartbeat="$2" phase="$3"
  local start_ts now mtime hb_age elapsed
  start_ts=$(date +%s)
  while kill -0 "$supervised_pid" 2>/dev/null; do
    sleep "$PROGRESS_INTERVAL"
    kill -0 "$supervised_pid" 2>/dev/null || break
    now=$(date +%s)
    elapsed=$((now - start_ts))
    if [[ -n "$heartbeat" && -f "$heartbeat" ]]; then
      mtime=$(stat -c %Y "$heartbeat" 2>/dev/null || echo "$now")
      hb_age=$((now - mtime))
      echo "[run_llk_tests][progress] ${phase}: elapsed=${elapsed}s, last_output=${hb_age}s ago" >&2
    else
      echo "[run_llk_tests][progress] ${phase}: elapsed=${elapsed}s" >&2
    fi
  done
}

# Recursively kill PID and all descendants. We need this instead of
# `pkill -9 -P pid` (which only walks one level) because the consumer tree
# is `subshell → bash sim_script → pytest → xdist workers`. A shallow kill
# leaves pytest alive and reparented to init, where it keeps holding the
# device — which then makes the next run's consumer phase hang on device
# acquisition, masquerading as a "tt-smi -r didn't recover" symptom.
_kill_tree() {
  local pid="$1" child
  for child in $(pgrep -P "$pid" 2>/dev/null || true); do
    _kill_tree "$child"
  done
  kill -9 "$pid" 2>/dev/null || true
}

# Kill what _kill_tree cannot reach: descendants that were reparented when their
# parent died. They are found by the token the consumer script exported, so
# another run (other arch, other worktree) is never touched.
_kill_stragglers() {
  local token="$1" environ_file pid
  for environ_file in /proc/[0-9]*/environ; do
    grep -qzxF "LLK_RUN_TEST_TOKEN=${token}" "$environ_file" 2>/dev/null || continue
    pid="${environ_file#/proc/}"
    kill -9 "${pid%/environ}" 2>/dev/null || true
  done
}

# Emit a single-line outcome marker at the very end of a phase so callers
# (especially AI agents) can identify what happened by
# tailing the output instead of scanning the full pytest stream. Goes to
# stderr to stay distinct from pytest stdout.
_emit_verdict() {
  local exit_code="$1" phase="$2"
  local verdict
  case "$exit_code" in
    0) verdict="PASS" ;;
    1) verdict="FAIL" ;;
    2) verdict="COMPILE_FAIL" ;;
    3) verdict="ENV_ERROR" ;;
    4) verdict="BAD_ARGS" ;;
    5) verdict="HANG" ;;
    *) verdict="EXIT_${exit_code}" ;;
  esac
  echo >&2 # the output before may not end in a newline
  echo "=== RUN_LLK_TESTS_VERDICT === ${verdict} (exit ${exit_code}, phase=${phase}, test=$(_test_label), arch=${ARCH})" >&2
}

# Record why the watchdog tripped. Just the reason line — actual device
# triage runs later in _do_simulate's hang-handling section, AFTER the
# consumer tree has been killed (so a fresh ttexalens session can open the
# device handle the dying pytest just released).
_dump_hang_diagnosis() {
  local hang_log="$1" reason="$2"
  printf '%s\n' "$reason" >"$hang_log"
}

# Run the LLK-specific triage script and stream output to stderr. Called
# after _kill_tree (so the device handle is free) and before tt-smi -r
# (so the wedged Tensix state is still observable). The script needs the
# tests venv for ttexalens — activate it before invoking python3.
#
# tt-metal/tools/tt-triage.py is intentionally NOT used here. It reads
# state through Metal's Inspector subsystem (RPC socket or
# /tmp/tt-metal/inspector log dir). LLK tests bypass Metal entirely, so
# Inspector data never exists and every downstream tt-triage check just
# prints "Cannot run script due to failed dependencies".
_run_llk_triage() {
  local triage_script="${WORKTREE}/${LLK_TRIAGE_SCRIPT_REL}"
  if [[ ! -f "$triage_script" ]]; then
    echo "[llk-triage] not found: ${triage_script}" >&2
    return
  fi
  echo "--- llk-triage ---" >&2
  (
    # shellcheck disable=SC1091
    source "${VENV}/bin/activate"
    timeout 60 python3 "$triage_script" --arch "$ARCH" "$@" 2>&1
  ) >&2 || true
  echo "--- end llk-triage ---" >&2
}

# QSR watchdog. Polls the heartbeat file's mtime — emu-quasar-1x3 is an SSH
# wrapper that's mostly idle while the remote Zebu emulator runs, so CPU
# ticks on the local wrapper are flat even during healthy emulation. The
# stream of model-load / xtor / pytest output piped through the heartbeat
# file is the reliable local signal that the remote side is alive.
_watchdog_emu() {
  local consumer_pid="$1" hang_log="$2" heartbeat="$3"
  local now mtime quiet_for

  while kill -0 "$consumer_pid" 2>/dev/null; do
    sleep "$HANG_POLL_SECS"
    now=$(date +%s)
    mtime=$(stat -c %Y "$heartbeat" 2>/dev/null || echo "$now")
    quiet_for=$((now - mtime))
    if [[ "$quiet_for" -ge "$HANG_STALL_QUASAR" ]]; then
      _dump_hang_diagnosis "$hang_log" \
        "emu-quasar hang: no output for ${quiet_for}s (threshold ${HANG_STALL_QUASAR}s)"
      pkill -9 -f "emu-${ARCH}" 2>/dev/null || true
      _kill_tree "$consumer_pid"
      return
    fi
  done
}

# Silicon (BH/WH) watchdog. Two trip conditions:
#   1. TENSIX TIMED OUT appears in the consumer's output. Inline detection
#      lets us catch a per-test timeout the moment pytest emits it. NOTE: with
#      stock pytest flags, the longrepr containing this string is buffered until
#      the end-of-run failures section, so this path mostly catches the tail.
#      The post-mortem grep in _do_simulate covers the buffered case.
#   2. Heartbeat mtime hasn't advanced past HANG_STALL_SILICON seconds — pytest
#      itself is wedged with no output at all (kernel hang where the Python
#      side never gets its own timeout).
# On trip: write the reason to HANG_LOG, kill the consumer tree, return.
# _do_simulate runs llk_triage.py and tt-smi -r after wait so they don't race
# with the still-running consumer.
_watchdog_silicon() {
  local consumer_pid="$1" hang_log="$2" heartbeat="$3"
  local now mtime quiet_for tensix_line

  while kill -0 "$consumer_pid" 2>/dev/null; do
    sleep "$HANG_POLL_SECS"

    # Live path: TENSIX TIMED OUT in the output stream.
    tensix_line=$(grep -m1 "TENSIX TIMED OUT" "$heartbeat" 2>/dev/null || true)
    if [[ -n "$tensix_line" ]]; then
      _dump_hang_diagnosis "$hang_log" \
        "tensix-timeout in output: ${tensix_line}"
      _kill_tree "$consumer_pid"
      return
    fi

    # Stall path: no output at all for HANG_STALL_SILICON seconds.
    now=$(date +%s)
    mtime=$(stat -c %Y "$heartbeat" 2>/dev/null || echo "$now")
    quiet_for=$((now - mtime))
    if [[ "$quiet_for" -ge "$HANG_STALL_SILICON" ]]; then
      _dump_hang_diagnosis "$hang_log" \
        "silicon hang: no pytest output for ${quiet_for}s (threshold ${HANG_STALL_SILICON}s)"
      _kill_tree "$consumer_pid"
      return
    fi
  done
}

# ── count ─────────────────────────────────────────────────────────────────────
# Outputs the compile-producer (ELF) variant count as an integer to stdout.
# Collection logs and a labeled ELF/runtime summary go to stderr so callers can
# still capture the ELF count: ELF_COUNT=$(run_test.sh count ...)

# The N of pytest's "N tests collected" or "N/M tests collected (.. deselected)".
# It is not the last line: libraries can print warnings when Python exits.
_collected_count() {
  local count
  count=$(printf '%s\n' "$1" | grep -oE '^[0-9]+(/[0-9]+)? tests? collected' | tail -1 | grep -oE '^[0-9]+')
  echo "${count:-0}"
}

_do_count() {
  _validate
  _vlog "count: $(_test_label) (arch=${ARCH})"

  _perf_pytest_args
  local -a solflag=()
  [[ "$SPEED_OF_LIGHT" == "true" ]] && solflag=(--speed-of-light)
  local producer_output producer_exit runtime_output runtime_exit
  producer_exit=0
  producer_output=$(
    # shellcheck disable=SC1091
    source "${VENV}/bin/activate"
    cd "${TEST_DIR}"
    CHIP_ARCH="${ARCH}" pytest --compile-producer --co -q ${solflag+"${solflag[@]}"} \
      ${PERF_PYTEST_ARGS+"${PERF_PYTEST_ARGS[@]}"} "${TEST_FILES[@]}" 2>&1
  ) || producer_exit=$?

  runtime_exit=0
  runtime_output=$(
    runtime_tmp=$(mktemp -d "${TMPDIR:-/tmp}/llk_count_XXXXXX") || exit
    trap 'rm -rf -- "${runtime_tmp}"' EXIT
    # shellcheck disable=SC1091
    source "${VENV}/bin/activate"
    cd "${TEST_DIR}"
    RUNNER_TEMP="${runtime_tmp}" LLK_HARDWARE_FREE=1 CHIP_ARCH="${ARCH}" pytest --co -q ${solflag+"${solflag[@]}"} \
      ${PERF_PYTEST_ARGS+"${PERF_PYTEST_ARGS[@]}"} "${TEST_FILES[@]}" 2>&1
  ) || runtime_exit=$?

  printf '%s\n' "${producer_output}" >&2
  printf '%s\n' "${runtime_output}" >&2

  if [[ $producer_exit -ne 0 || $runtime_exit -ne 0 ]]; then
    echo "0"
    if [[ "$PERF" == "true" && $producer_exit -eq 5 && $runtime_exit -eq 5 ]]; then
      echo "=== RUN_LLK_TESTS_COUNT === elf=0 runtime=0" >&2
      return 0
    fi
    [[ $producer_exit -ne 0 ]] && return "$producer_exit"
    return "$runtime_exit"
  fi

  local producer_count runtime_count
  producer_count=$(_collected_count "$producer_output")
  runtime_count=$(_collected_count "$runtime_output")
  echo "=== RUN_LLK_TESTS_COUNT === elf=${producer_count} runtime=${runtime_count}" >&2
  echo "${producer_count}"
}

# ── compile ───────────────────────────────────────────────────────────────────
# Runs compile-producer with -n JOBS parallelism.
# No flock needed — compile does not touch the simulator.

_do_compile() {
  _validate
  _vlog "compile: $(_test_label) (arch=${ARCH}, -n ${JOBS}${K_FILTER:+, -k '${K_FILTER}'}$([[ "$SPEED_OF_LIGHT" == true ]] && echo ', sol'))"

  # The two-phase flow requires compile and simulate to filter to the same set:
  # simulate's --compile-consumer reads per-variant artifacts that producer
  # wrote, so an unfiltered producer + filtered consumer would either rebuild
  # variants the consumer skips or miss variants the consumer needs.
  # Resolution order matches _do_simulate: --test-id > --k > whole file.
  local -a pytest_args=()
  if [[ -n "$TEST_ID" ]]; then
    pytest_args=("$TEST_ID")
  elif [[ -n "$K_FILTER" ]]; then
    pytest_args=(-k "$K_FILTER" "${TEST_FILES[@]}")
  else
    pytest_args=("${TEST_FILES[@]}")
  fi
  [[ "$SPEED_OF_LIGHT" == "true" ]] && pytest_args=(--speed-of-light "${pytest_args[@]}")
  _perf_pytest_args
  _perf_env_prefix
  pytest_args=(${PERF_PYTEST_ARGS+"${PERF_PYTEST_ARGS[@]}"} "${pytest_args[@]}")
  # A perf sweep compiles every variant, as CI's producer does.
  local exitfirst=(-x)
  [[ "$PERF" == "true" ]] && exitfirst=()
  # Background pytest so the progress ticker can run alongside. If progress is
  # disabled we still pay the (negligible) cost of background+wait — keeps the
  # control flow uniform.
  local compile_pid progress_pid="" compile_exit
  if [[ -n "$LOG_DIR" ]]; then
    mkdir -p "$LOG_DIR"
    (
      # shellcheck disable=SC1091
      source "${VENV}/bin/activate"
      cd "${TEST_DIR}"
      env ${PERF_ENV+"${PERF_ENV[@]}"} CHIP_ARCH="${ARCH}" \
        pytest --compile-producer -n "${JOBS}" ${exitfirst+"${exitfirst[@]}"} "${pytest_args[@]}"
    ) > >(tee -a "${LOG_DIR}/compile.log") 2> >(tee -a "${LOG_DIR}/compile.log" >&2) &
    compile_pid=$!
  else
    (
      # shellcheck disable=SC1091
      source "${VENV}/bin/activate"
      cd "${TEST_DIR}"
      env ${PERF_ENV+"${PERF_ENV[@]}"} CHIP_ARCH="${ARCH}" \
        pytest --compile-producer -n "${JOBS}" ${exitfirst+"${exitfirst[@]}"} "${pytest_args[@]}"
    ) &
    compile_pid=$!
  fi

  if [[ "$PROGRESS_ENABLED" == "true" ]]; then
    _progress_ticker "$compile_pid" "" "compile" &
    progress_pid=$!
  fi

  wait "$compile_pid"
  compile_exit=$?

  if [[ -n "$progress_pid" ]]; then
    kill "$progress_pid" 2>/dev/null || true
    wait "$progress_pid" 2>/dev/null || true
  fi

  # pytest's own codes are not this script's: 5 is an empty selection, 4 a bad
  # selection, and any other failure is a failed compile.
  case "$compile_exit" in
    0|4) return "$compile_exit" ;;
    5)   _no_variants; return 4 ;;
    *)   echo "ERROR: compile step failed (pytest exit ${compile_exit})" >&2; return 2 ;;
  esac
}

# ── simulate ──────────────────────────────────────────────────────────────────
# Runs the consumer step under a per-arch flock so only one agent at a time
# uses the resource for that arch — the UMD simulator for quasar, or the
# physical card for blackhole / wormhole. All internals (temp-script lifecycle
# and lock acquisition) are handled here; callers just read the exit code.

_do_simulate() {
  _validate
  if [[ "$MODE" == "simulator" ]]; then
    _vlog "consume: $(_test_label) (arch=${ARCH}, mode=simulator)"
  else
    _vlog "consume: $(_test_label) (arch=${ARCH}, mode=hardware)"
  fi

  # Remove temp scripts left by runs that died before their trap fired
  find /tmp -maxdepth 1 -name 'llk_run_sim_*' -mmin +60 -delete 2>/dev/null || true

  # Write the pytest invocation to a temp file so that:
  #   1. flock can use "flock LOCK bash SCRIPT" without inline quoting nightmares
  #   2. TEST_ID values (single-quotes, brackets, commas) are literal, not shell-expanded
  local sim_script hang_log heartbeat junit
  local report_dir="${PERF_REPORT_DIR}" tag_taken
  sim_script=$(mktemp /tmp/llk_run_sim_XXXXXX.sh)
  tag_taken="${sim_script}.tag-taken"
  junit="${sim_script}.junit.xml"
  hang_log=$(mktemp /tmp/llk_hang_XXXXXX.log)
  heartbeat=$(mktemp /tmp/llk_heartbeat_XXXXXX.log)
  : >"$hang_log"
  : >"$heartbeat"
  # Trap ensures temp files are removed even on SIGTERM / SIGINT
  trap 'rm -f "${sim_script}" "${hang_log}" "${heartbeat}" "${tag_taken}" "${junit}"' EXIT INT TERM

  # Build the pytest flags string.
  # Simulator mode adds --run-simulator; hardware mode targets silicon directly.
  # --no-split: run combined (no prior compile step needed, no --compile-consumer).
  # Default (split): requires a prior compile-producer run; passes --compile-consumer.
  local pytest_flags="--timeout=${TIMEOUT} -rN --junitxml=${junit}"
  if [[ "$MODE" == "simulator" ]]; then
    pytest_flags="${pytest_flags} --run-simulator"
  fi
  [[ "$NO_SPLIT" == "false" ]] && pytest_flags="${pytest_flags} --compile-consumer"
  [[ "$SPEED_OF_LIGHT" == "true" ]] && pytest_flags="${pytest_flags} --speed-of-light"
  [[ -n "$MAXFAIL" ]] && pytest_flags="${pytest_flags} --maxfail=${MAXFAIL}"
  _perf_pytest_args
  _perf_env_prefix
  if [[ "$PERF" == "true" ]]; then
    pytest_flags="${pytest_flags} ${PERF_PYTEST_ARGS[*]}"
    if [[ "$MODE" == "hardware" && "$CONSUMER_JOBS" -gt 0 ]]; then
      pytest_flags="${pytest_flags} --dist loadgroup -n ${CONSUMER_JOBS}"
    fi
  fi

  # The test target: a single variant by ID, or the files with an optional -k
  # filter. %q keeps quotes, brackets and spaces literal in the script.
  local -a target=("${TEST_FILES[@]}")
  if [[ -n "$TEST_ID" ]]; then
    target=("$TEST_ID")
  elif [[ -n "$K_FILTER" ]]; then
    target=(-k "$K_FILTER" "${TEST_FILES[@]}")
  fi
  local pytest_target
  printf -v pytest_target '%q ' "${target[@]}"

  # Write the consumer script. Simulator mode sets the TT_UMD_SIMULATOR_PATH
  # env var; hardware mode skips it since BH/WH run against silicon directly.
  # Single-quotes around variable expansions are intentional: the values are
  # fixed at script-write time and contain no shell-special chars that matter
  # to the inner bash invocation.
  {
    printf '#!/bin/bash\n'
    printf 'set -u\n\n'
    printf 'export LLK_RUN_TEST_TOKEN=%q\n' "${sim_script}"
    printf 'source %q\n' "${VENV}/bin/activate"
    printf 'cd %q\n\n' "${TEST_DIR}"
    if [[ "$PERF" == "true" ]]; then
      # Checked again under the lock: a run queued behind another with the same
      # tag must not append to its report.
      printf 'if [[ -e %q ]]; then\n' "${report_dir}"
      printf '  echo %q >&2\n' "ERROR: perf report directory already exists: ${report_dir}"
      printf '  : >%q\n' "${tag_taken}"
      printf '  exit 4\n'
      printf 'fi\n\n'
    fi
    if [[ "$MODE" == "simulator" ]]; then
      printf 'TT_UMD_SIMULATOR_PATH=%q \\\n' "${SIM_PATH}"
    fi
    if [[ "$PERF" == "true" ]]; then
      local perf_var
      for perf_var in ${PERF_ENV+"${PERF_ENV[@]}"}; do
        printf '  %s \\\n' "${perf_var}"
      done
      printf '  PERF_RUN_TAG=%q \\\n' "${RUN_TAG}"
      [[ -n "$KEEP_RUNS" ]] && printf '  PERF_KEEP_RUNS=%q \\\n' "${KEEP_RUNS}"
    fi
    printf '  CHIP_ARCH=%q \\\n' "${ARCH}"
    printf '  pytest %s %s\n' "${pytest_flags}" "${pytest_target}"
  } >"${sim_script}"
  chmod +x "${sim_script}"

  _vlog "Acquiring ${MODE} lock: ${LOCKFILE} (timeout=${LOCK_TIMEOUT}s)"

  # This shell takes the lock, before the watchdog starts, and keeps it until
  # the hang cleanup is done. The watchdog must not count the wait for the lock
  # as a hang, and the cleanup must not kill or reset the run that is next in
  # the queue. The consumer inherits the fd, so the device stays locked while
  # any consumer process lives.
  exec 9>>"${LOCKFILE}"
  if ! flock --nonblock 9; then
    echo "Waiting for the ${MODE} lock ${LOCKFILE} (up to ${LOCK_TIMEOUT}s)..." >&2
    if ! flock --timeout "${LOCK_TIMEOUT}" 9; then
      echo "ERROR: Could not acquire ${MODE} lock ${LOCKFILE} after ${LOCK_TIMEOUT}s" >&2
      echo "       Another agent is likely running on arch=${ARCH}. Retry or check for stale locks." >&2
      exec 9>&-
      rm -f "${sim_script}" "${hang_log}" "${heartbeat}"
      return 3
    fi
  fi
  _vlog "Lock acquired; running ${MODE}"
  touch "$heartbeat"

  # Consumer is backgrounded so the watchdog runs concurrently; `wait` gives
  # us pytest's exit code. Output is tee'd through the heartbeat file so the
  # silicon watchdog has an mtime signal to poll. LOG_DIR adds an extra tee
  # target without disturbing the heartbeat path.
  local sim_exit consumer_pid watchdog_pid=""
  local -a tee_files=("${heartbeat}")
  if [[ -n "$LOG_DIR" ]]; then
    mkdir -p "$LOG_DIR"
    tee_files+=("${LOG_DIR}/run.log")
  fi
  (
    bash "${sim_script}"
  ) > >(tee -a "${tee_files[@]}") 2> >(tee -a "${tee_files[@]}" >&2) &
  consumer_pid=$!

  # Spawn the appropriate watchdog. Picked by MODE rather than ARCH so future
  # simulator/silicon arches inherit the right behaviour automatically.
  if [[ "$MODE" == "simulator" ]]; then
    _watchdog_emu "$consumer_pid" "$hang_log" "$heartbeat" 9>&- &
    watchdog_pid=$!
    _vlog "Watchdog: emu-${ARCH} heartbeat monitor (stall=${HANG_STALL_QUASAR}s, poll=${HANG_POLL_SECS}s)"
  else
    _watchdog_silicon "$consumer_pid" "$hang_log" "$heartbeat" 9>&- &
    watchdog_pid=$!
    _vlog "Watchdog: silicon stdout-cadence (stall=${HANG_STALL_SILICON}s, poll=${HANG_POLL_SECS}s)"
  fi

  local progress_pid=""
  if [[ "$PROGRESS_ENABLED" == "true" ]]; then
    _progress_ticker "$consumer_pid" "$heartbeat" "simulate" 9>&- &
    progress_pid=$!
  fi

  wait "$consumer_pid"
  sim_exit=$?

  # Stop watchdog. If it already tripped and returned, this is a no-op.
  kill "$watchdog_pid" 2>/dev/null || true
  wait "$watchdog_pid" 2>/dev/null || true

  if [[ $sim_exit -eq 5 && ! -s "$hang_log" ]]; then
    _no_variants
    sim_exit=4
  elif [[ $sim_exit -eq 2 ]]; then
    sim_exit=1 # xdist reports a --maxfail stop as "interrupted"; 2 is COMPILE_FAIL here
  fi

  # The harness skips a variant that was never compiled, so without this check a
  # consumer that ran nothing would pass. Every compile run deletes the previous ELFs.
  local not_compiled
  not_compiled=$(grep -oF 'message="no ELFs: ' "$junit" 2>/dev/null | wc -l)
  if [[ "$not_compiled" -gt 0 ]]; then
    echo "ERROR: ${not_compiled} selected variant(s) did not run, because they have no ELFs. Compile them first, with the same options." >&2
    [[ $sim_exit -eq 0 ]] && sim_exit=4
  fi

  if [[ -n "$progress_pid" ]]; then
    kill "$progress_pid" 2>/dev/null || true
    wait "$progress_pid" 2>/dev/null || true
  fi

  # Post-mortem: if the watchdog didn't trip live but pytest exited non-zero
  # AND the captured output contains TENSIX TIMED OUT, reclassify as a hang.
  # This is the common path on silicon: pytest's failures section emits the
  # longrepr only at end of run, so the watchdog's live grep usually fires too
  # late to kill pytest — but the device is still wedged from the last failing
  # variant, so llk_triage.py can still read meaningful state.
  if [[ ! -s "$hang_log" && $sim_exit -ne 0 && "$MODE" == "hardware" ]]; then
    if grep -q "TENSIX TIMED OUT" "$heartbeat" 2>/dev/null; then
      _dump_hang_diagnosis "$hang_log" \
        "post-mortem: TENSIX TIMED OUT found in pytest output (pytest exit ${sim_exit})"
    fi
  fi

  # Classification: non-empty hang_log = watchdog tripped or post-mortem
  # caught it = this was a hang, not a normal failure. Override sim_exit with
  # 5 and run the arch-specific cleanup (sim straggler kill, or device reset).
  if [[ -s "$hang_log" ]]; then
    echo "========================================" >&2
    echo "RUN_LLK_TESTS_HANG: watchdog tripped" >&2
    cat "$hang_log" >&2
    if [[ "$MODE" == "simulator" ]]; then
      pkill -9 -f "emu-${ARCH}" 2>/dev/null || true
    else
      # A stale pytest that survives the reset keeps holding the device, and the
      # NEXT run then hangs on device acquisition.
      _kill_stragglers "$sim_script"
      # LLK-specific triage runs HERE: the consumer's ttexalens session
      # was released by _kill_tree + _kill_stragglers, but the Tensix
      # is still wedged. A fresh ttexalens session can now read mailbox /
      # RISC state. After triage, tt-smi -r fully resets the device.
      # Parallel consumers run one worker per core, so look at every worker's.
      local -a triage_args=()
      if [[ "$PERF" == "true" && "$CONSUMER_JOBS" -gt 0 ]]; then
        triage_args=(--workers "$CONSUMER_JOBS")
      fi
      _run_llk_triage ${triage_args+"${triage_args[@]}"}
      echo "Resetting device (tt-smi -r)..." >&2
      tt-smi -r >&2 || echo "WARNING: tt-smi -r failed" >&2
    fi
    echo "========================================" >&2
    sim_exit=5
  fi

  local tag_was_taken=false
  [[ -e "$tag_taken" ]] && tag_was_taken=true
  rm -f "${sim_script}" "${hang_log}" "${heartbeat}" "${tag_taken}" "${junit}"
  trap - EXIT INT TERM
  exec 9>&-

  if [[ "$PERF" == "true" ]]; then
    if [[ "$tag_was_taken" == "true" ]]; then
      echo "=== RUN_LLK_TESTS_PERF_REPORT === none (${report_dir} was written by another run; pick a new --run-tag)" >&2
      sim_exit=4
    elif [[ -d "$report_dir" && $sim_exit -ne 0 ]]; then
      echo "=== RUN_LLK_TESTS_PERF_REPORT === ${report_dir} (partial: consumer exit ${sim_exit})" >&2
    elif [[ -d "$report_dir" ]]; then
      echo "=== RUN_LLK_TESTS_PERF_REPORT === ${report_dir}" >&2
    else
      echo "=== RUN_LLK_TESTS_PERF_REPORT === none (expected ${report_dir}; every case deselected or the consumer never finished)" >&2
    fi
  fi

  return "$sim_exit"
}

# ── run ───────────────────────────────────────────────────────────────────────
# With --no-split: skips the compile step, calls simulate directly (combined mode).
# Default (split): compile first (exits 2 on failure), then simulate.

_do_run() {
  _validate
  _vlog "run ($([ "$NO_SPLIT" = true ] && echo combined || echo compile+simulate)): $(_test_label) (arch=${ARCH})"

  if [[ "$NO_SPLIT" == "false" ]]; then
    _do_compile || return $?
  fi

  _do_simulate
}

# ── Dispatch ─────────────────────────────────────────────────────────────────

_dispatch_exit=0
case "${CMD}" in
  count)    _do_count    ; _dispatch_exit=$? ;;
  compile)  _do_compile  ; _dispatch_exit=$? ;;
  simulate) _do_simulate ; _dispatch_exit=$? ;;
  run)      _do_run      ; _dispatch_exit=$? ;;
  help|--help|-h)
    _print_help
    exit 0
    ;;
  "")
    echo "ERROR: No command specified. Use: count | compile | simulate | run" >&2
    exit 4
    ;;
  *)
    echo "ERROR: Unknown command '${CMD}'. Use: count | compile | simulate | run" >&2
    exit 4
    ;;
esac

# Emit a single verdict line for the workflow commands. `count` is excluded
# because its stdout contract is "just the integer" — a marker line would
# corrupt callers like `COUNT=$(run_test.sh count …)`.
case "${CMD}" in
  compile|simulate|run) _emit_verdict "$_dispatch_exit" "$CMD" ;;
esac

exit "$_dispatch_exit"
