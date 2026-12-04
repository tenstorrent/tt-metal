#!/bin/bash
# run_test.sh — synchronous LLK test runner for codegen agents and humans.
#
# Invoke it like pytest: one blocking call, wait for the verdict. There is no
# timeout to set and no resume loop. Build entry and device locks are first come,
# first served and unbounded; once a run starts, a watcher bounds it — a hang is
# detected from a log stall and killed gracefully, so the call always returns.
#
# Three device paths:
#   quasar              Aether VCS/emulator — pytest --run-simulator; the UMD
#                       simulation host (tt-exalens server on bases before the
#                       UMD switch) boots, runs, tears down. HANG = post-ready
#                       log stall. QSR_SIM_BACKEND selects vcs|emu.
#   blackhole/wormhole  real silicon (/dev/tenstorrent). HANG = TENSIX TIMED OUT
#                       or log stall; recovered with llk_triage.py + tt-smi -r.
#   ttsim (any arch)    in-process functional simulator, selected by
#                       --sim-path <libttsim_*.so> or, for quasar,
#                       QSR_SIM_BACKEND=ttsim (library from QSR_TTSIM_SO_PATH,
#                       else the release pinned in tt_metal/ttsim-version,
#                       downloaded by tests/ttsim_provision.sh). Each test runs
#                       --forked; SFPLOADMACRO is compiled out. No device lock.
#                       A ttsim Unimplemented/UnsupportedFunctionality error is
#                       reported as a TTSIM_ISA_GAP line (a simulator gap, not a
#                       kernel bug); other ttsim errors as TTSIM_ERROR lines.
#                       Pass the same backend to compile and simulate.
#
# ONE global device lock (/tmp/tt-llk-test.lock) serialises execution. Build
# artifacts are isolated by run/worktree + full build-input digest, with a
# per-entry build lock, so independent producers never wipe each other's files.
#
# BUILD STAMP (why simulate can rebuild): `compile` and `simulate` are separate
# script invocations but derive the same attempt-owned artifact directory and
# stamp. If source/compiler/selection changes, `simulate` derives a new digest
# and rebuilds before execution.
#
# Usage:
#   run_test.sh <COMMAND> --worktree DIR --arch ARCH --test FILE [OPTIONS]
#
# Commands:
#   host      Run explicitly llk_host-marked checks locally; no compiler/device.
#   count     Count test variants (collection-only; prints the runtime variant
#             count, the number of tests simulate runs, as an integer on stdout).
#             Also prints "=== RUN_LLK_TESTS_COUNT === elf=<E> runtime=<R>" on
#             stderr, E being the compile-producer (ELF) count. Uses its own
#             artifact entry, separate from compiled outputs.
#   compile   Compile-producer step (parallel, -x). Locks only its artifact entry.
#   simulate  Run the pre-built variants. Takes the lock; rebuilds under it when
#             the build stamp is not ours; then runs on the device/emulator
#             (serially, except --perf on silicon, which uses
#             --dist loadgroup -n <consumer-jobs>).
#   run       compile + run in one held-lock session (always rebuilds).
#
# Required:
#   --worktree DIR    LLK working dir (contains tests/ and tt_llk_<arch>/).
#   --arch     ARCH   quasar | blackhole | wormhole.
#   --test     FILE   Test file, e.g. test_sfpu_where_quasar.py
#
# Optional:
#   --maxfail  N      Stop after N failures (default 10). simulate/run only — lets a
#                     few variants fail so their tile dumps reveal the pattern, then
#                     pytest ends cleanly.
#   --k        EXPR   pytest -k filter (applied to compile AND run).
#   --op       OP     SFPU op filter for --perf sweeps (pytest --op; repeatable).
#   --test-id  ID     Full parametrize id (quotes/brackets safe). A leading
#                     "<arch>/" rootdir prefix is stripped automatically.
#   --no-split        Combined compile+run in one pytest invocation.
#   --jobs     N      compile parallelism (default 15).
#   --port     PORT   Deprecated, ignored: the UMD simulation host needs no port.
#   --sim-path PATH   Override TT_UMD_SIMULATOR_PATH. A path ending in .so is a
#                     ttsim library and selects the ttsim path for any arch.
#   --lock     FILE   Global lock file (default /tmp/tt-llk-test.lock).
#   --log-dir  DIR    Append the run's output to <DIR>/run.log (compile output to
#                     <DIR>/compile.log).
#   --result-json-out FILE  Write the exact structured verification result here.
#   --collect-only         Host only: validate/collect, without executing or a receipt.
#   --stall    SECS   Log-stall seconds that mark a hang (default 180 emulator,
#                     1800 emulator with ENABLE_WAVEFORM=1, 300 silicon). Also
#                     settable via HANG_STALL.
#   --speed-of-light  Pass pytest --speed-of-light (compile-time formats / SOL path).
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
#                     variant is exit 4. Not a host option.
#   --run-tag  TAG    Perf report directory name, perf_data/runs/<TAG>
#                     (sets PERF_RUN_TAG; default local-<utc timestamp>-<pid>;
#                     an existing report directory is refused, again under the
#                     lock, which only serialises runs sharing that lock)
#   --keep-runs N     Perf run directories to retain (sets PERF_KEEP_RUNS;
#                     default 10; 0 keeps all). Raise it for A/B or repeat series.
#   --consumer-jobs N Silicon consumer parallelism in --perf mode (default: 15,
#                     as CI). 0 runs the consumer serially.
#   --perf-counters   Pass --enable-perf-counters (a separate report kind).
#   --dump-perf-counters
#                     Also write raw counter values (<module>.counters.csv).
#   --keep-asserts    In --perf mode, keep LLK_ASSERT compiled in. This is the
#                     Quasar default and differs from Wormhole/Blackhole CI.
#   --verbose         Print step headers to stderr.
#
# Exit codes:
#   0  PASS   1  FAIL   2  COMPILE_FAIL   3  ENV_ERROR   4  BAD_ARGS   5  HANG
#   With --perf, 4 is also an invalid or already used --run-tag, or no perf
#   variants selected.
#
# Example — perf report, speed-of-light build as the nightly LLK perf run
# measures. A run tag is single-use: pick a new one for every run.
#   bash "$WORKTREE_DIR/.claude/scripts/run_test.sh" run \
#       --worktree "$WORKTREE_DIR" --arch wormhole --test perf_pack_l1_acc.py \
#       --perf --speed-of-light --run-tag pack-l1-acc-sol
#
# Verdict line (always last, on stderr):
#   === RUN_LLK_TESTS_VERDICT === <V> (exit N, phase=<cmd>, test=<f>, arch=<a>)

# ── Args ─────────────────────────────────────────────────────────────────────

# The help text is the header comment, up to the Args marker.
_print_help() {
  sed -n '2,/^# ── Args/{/^# ── Args/d;s/^# \{0,1\}//p}' "$0"
}

CMD="${1:-}"
shift 2>/dev/null || true

WORKTREE="" ARCH="" TEST_FILE=""
MAXFAIL="10" MAXFAIL_SET="false" K_FILTER="" TEST_ID=""
OP_FILTERS=()
SPEED_OF_LIGHT="false"
PERF="false" PERF_RUN_TAG="" KEEP_RUNS="" PERF_REPORT_DIR=""
CONSUMER_JOBS="15" CONSUMER_JOBS_SET="false"
PERF_COUNTERS="false" DUMP_PERF_COUNTERS="false" KEEP_ASSERTS="false"
JOBS="15"
LOCKFILE="" SIM_PATH="" LOG_DIR=""
RESULT_JSON_OUT=""
NO_SPLIT="false" VERBOSE="false"
STALL=""

# Tunables (rarely overridden).
WATCH_INTERVAL="${WATCH_INTERVAL:-5}"   # seconds between log-stall checks
GRACE_SECS="${GRACE_SECS:-30}"          # wait after SIGINT before SIGKILL
# Simulator readiness marker as it appears in the PYTEST log. The UMD simulation
# host logs "Simulation host ready (PID …)"; worktrees whose base predates the UMD
# switch log "tt-exalens ready (PID …)" instead (the "[4B MODE]" string lives only
# in the separate tt-exalens.log; kept as a fallback for 4B-mode configs).
READY_RE='Simulation host ready|tt-exalens ready|\[4B MODE\]'
QSR_SIM_BACKEND="${QSR_SIM_BACKEND:-emu}"
EMU_HOST="${EMU_HOST:-${QSR_AETHER_HOST:-${SSH_MACHINE_NAME:-soc-l-12}}}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --worktree)  WORKTREE="$2";  shift 2 ;;
    --arch)      ARCH="$2";      shift 2 ;;
    --test)      TEST_FILE="$2"; shift 2 ;;
    --maxfail)   MAXFAIL="$2"; MAXFAIL_SET="true"; shift 2 ;;
    --k)         K_FILTER="$2";  shift 2 ;;
    --op)        OP_FILTERS+=("$2"); shift 2 ;;
    --test-id)   TEST_ID="$2";   shift 2 ;;
    --port)      shift 2 ;;
    --jobs)      JOBS="$2";      shift 2 ;;
    --lock)      LOCKFILE="$2";  shift 2 ;;
    --sim-path)  SIM_PATH="$2";  shift 2 ;;
    --log-dir)   LOG_DIR="$2";   shift 2 ;;
    --result-json-out) RESULT_JSON_OUT="$2"; shift 2 ;;
    --collect-only) HOST_COLLECT_ONLY=true; shift ;;
    --stall)     STALL="$2";     shift 2 ;;
    --no-split)  NO_SPLIT="true"; shift ;;
    --speed-of-light) SPEED_OF_LIGHT="true"; shift ;;
    --perf)      PERF="true";    shift ;;
    --run-tag)   PERF_RUN_TAG="$2"; shift 2 ;;
    --keep-runs) KEEP_RUNS="$2"; shift 2 ;;
    --consumer-jobs) CONSUMER_JOBS="$2"; CONSUMER_JOBS_SET="true"; shift 2 ;;
    --perf-counters) PERF_COUNTERS="true"; shift ;;
    --dump-perf-counters) DUMP_PERF_COUNTERS="true"; shift ;;
    --keep-asserts) KEEP_ASSERTS="true"; shift ;;
    --verbose|-v) VERBOSE="true"; shift ;;
    # Deprecated no-ops: the watcher bounds the run, so there is no timeout or
    # poll budget. Accepted (and ignored) so pre-rewrite callers don't hard-fail.
    --timeout|--poll-budget) shift 2 ;;
    --help|-h)   _print_help; exit 0 ;;
    *) echo "ERROR: unknown option: $1" >&2; echo "Run with --help for usage." >&2; exit 4 ;;
  esac
done

# ── Helpers ──────────────────────────────────────────────────────────────────

_vlog() { [[ "$VERBOSE" == "true" ]] && echo "[run_test] $*" >&2; return 0; }

# shellcheck source=../../codegen/scripts/nng_channel.sh
source "$(dirname "${BASH_SOURCE[0]}")/../../codegen/scripts/nng_channel.sh"
# shellcheck source=../../codegen/scripts/hang_stall.sh
source "$(dirname "${BASH_SOURCE[0]}")/../../codegen/scripts/hang_stall.sh"

# Activate the venv only if it exists (external setup); else use the ambient
# python (tt-metal Docker image, deps installed system-wide).
# shellcheck disable=SC1091
_activate_venv() { [[ -f "${VENV}/bin/activate" ]] && source "${VENV}/bin/activate"; return 0; }

# Validate args and derive VENV, TEST_DIR, SIM_PATH, LOCKFILE, MODE, STALL, the
# NNG channel, and the build-stamp identity. Exits on error.
_validate() {
  local errors=0
  [[ -z "$WORKTREE"  ]] && { echo "ERROR: --worktree is required" >&2; ((errors++)); }
  [[ -z "$ARCH"      ]] && { echo "ERROR: --arch is required"     >&2; ((errors++)); }
  [[ -z "$TEST_FILE" ]] && { echo "ERROR: --test is required"     >&2; ((errors++)); }
  [[ $errors -gt 0 ]] && exit 4

  VENV="${WORKTREE}/tests/.venv"
  case "$ARCH" in
    blackhole|wormhole) TEST_DIR="${WORKTREE}/tests/python_tests" ;;
    *)                  TEST_DIR="${WORKTREE}/tests/python_tests/${ARCH}" ;;
  esac
  [[ -d "$TEST_DIR" ]] || { echo "ERROR: test directory not found: ${TEST_DIR}" >&2; exit 3; }
  [[ -f "${TEST_DIR}/${TEST_FILE}" ]] || { echo "ERROR: test file not found: ${TEST_DIR}/${TEST_FILE}" >&2; exit 3; }

  case "$ARCH" in
    blackhole|wormhole) MODE="hardware"  ;;
    *)                  MODE="simulator" ;;
  esac

  if [[ "$SIM_PATH" == *.so ]]; then
    MODE="ttsim"
  elif [[ -z "$SIM_PATH" ]]; then
    if [[ "$ARCH" == "quasar" ]]; then
      case "$QSR_SIM_BACKEND" in
        emu|emulator)
          QSR_SIM_BACKEND="emu"
          SIM_PATH="${QSR_EMU_SIM_PATH:-/proj_sw/user_dev/${USER}/tt-umd-simulators/build/emu-quasar-1x3}"
          ;;
        vcs)
          SIM_PATH="${QSR_VCS_SIM_PATH:-/proj_sw/user_dev/${USER}/tt-umd-simulators/build/vcs-quasar-1x3}"
          ;;
        ttsim)
          MODE="ttsim"
          SIM_PATH="${QSR_TTSIM_SO_PATH:-}"
          ;;
        *)
          echo "ERROR: QSR_SIM_BACKEND must be emu, vcs or ttsim, got '$QSR_SIM_BACKEND'" >&2
          exit 3
          ;;
      esac
    else
      SIM_PATH="/proj_sw/user_dev/${USER}/tt-umd-simulators/build/emu-${ARCH}-1x3"
    fi
  fi

  # ttsim compiles SFPLOADMACRO out (it does not implement it), so the flag is
  # part of the build identity and must be set for compile and simulate alike.
  # Only simulate/run load the library, so only they provision and check it.
  if [[ "$MODE" == "ttsim" ]]; then
    export TT_METAL_DISABLE_SFPLOADMACRO="${TT_METAL_DISABLE_SFPLOADMACRO:-1}"
    if [[ "$CMD" == "simulate" || "$CMD" == "run" ]]; then
      if [[ -z "$SIM_PATH" ]]; then
        # shellcheck source=../../tests/ttsim_provision.sh
        source "$(dirname "${BASH_SOURCE[0]}")/../../tests/ttsim_provision.sh"
        SIM_PATH="$(ttsim_provision "$ARCH")" || { echo "ERROR: ttsim provisioning failed for ${ARCH}" >&2; exit 3; }
      fi
      case "$SIM_PATH" in "~/"*) SIM_PATH="${HOME}/${SIM_PATH#\~/}" ;; esac
      [[ -f "$SIM_PATH" ]] || { echo "ERROR: ttsim library not found: ${SIM_PATH}" >&2; exit 3; }
      [[ -f "$(dirname "$SIM_PATH")/soc_descriptor.yaml" ]] ||
        { echo "ERROR: no soc_descriptor.yaml beside ${SIM_PATH}" >&2; exit 3; }
      _vlog "ttsim library ${SIM_PATH}"
    fi
  fi

  # Quasar's Aether resource is remote and shared by both compute runners. Use
  # QSR_AETHER_LOCK (a shared-filesystem path) when configured so tensix-l-04
  # and tensix-l-05 cannot start or reap each other's runs. Other paths retain
  # the historical node-local lock.
  # Zebu grants concurrent 1x3 jobs freely; the scarce resource is the NNG
  # callback channel, of which IRD forwards exactly ONE per reservation. So a
  # reservation hosts one live emu session and the lock is qualified by hostname:
  # each reservation serializes its own solves while separate compute hosts run
  # concurrently. QSR_AETHER_LOCK_SCOPE=global restores fleet-wide serialization.
  if [[ -z "$LOCKFILE" ]]; then
    if [[ "$ARCH" == "quasar" && -n "${QSR_AETHER_LOCK:-}" ]]; then
      if [[ "${QSR_AETHER_LOCK_SCOPE:-host}" == "global" ]]; then
        LOCKFILE="$QSR_AETHER_LOCK"
      else
        LOCKFILE="${QSR_AETHER_LOCK}.$(hostname 2>/dev/null || uname -n)"
      fi
    else
      LOCKFILE="/tmp/tt-llk-test.lock"
    fi
  fi

  # Hang threshold: emulator gets the post-ready stall; silicon keeps the larger
  # default; a waveform capture (ENABLE_WAVEFORM=1) gets a long one. Explicit
  # --stall / HANG_STALL wins.
  if [[ -z "$STALL" ]]; then
    STALL="$(llk_default_stall "$MODE")"
  fi

  # --collect-only / count emit node-ids relative to the pytest rootdir, so a
  # quasar id carries a leading "quasar/". We cd into the arch subdir before
  # running, so strip that prefix or pytest collects 0 items.
  [[ -n "$TEST_ID" ]] && TEST_ID="${TEST_ID#${ARCH}/}"

  # Codegen infra (symlinked into each worktree).
  REAP="${WORKTREE}/codegen/scripts/reap_stale_emu.sh"
  TRIAGE="${WORKTREE}/.claude/scripts/llk_triage.py"
  RUN_TAG="ttllk_${ARCH}_$$"

  # An inherited LLK_HOME would compile another tree and write its perf_data.
  export LLK_HOME="${WORKTREE}"
  _validate_perf

  [[ "$CMD" != "host" ]] || MODE="host"
  if [[ "$MODE" == "simulator" ]]; then
    _resolve_nng_channel || exit $?
    _vlog "NNG callback ${NNG_ADDR} -> local port ${NNG_LOCAL}"
  fi
}

# --perf options, checked before anything is built.
_validate_perf() {
  if [[ "$PERF" == "true" ]]; then
    [[ "$CMD" != "host" ]] || { echo "ERROR: --perf is not a host option" >&2; exit 4; }
    # A perf report covers the whole sweep; stopping early leaves a partial CSV.
    [[ "$MAXFAIL_SET" == "false" ]] && MAXFAIL=""
    if [[ -n "$MAXFAIL" && ( "$CMD" == "run" || "$CMD" == "simulate" ) ]]; then
      echo "WARNING: --maxfail ${MAXFAIL} with --perf: the report is partial if the sweep stops early." >&2
    fi
    [[ -n "$PERF_RUN_TAG" ]] || PERF_RUN_TAG="local-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    # The report writer prunes this path's siblings, so refuse absolute or ../ tags.
    if [[ ! "$PERF_RUN_TAG" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
      echo "ERROR: --run-tag must match [A-Za-z0-9][A-Za-z0-9._-]*, got '${PERF_RUN_TAG}'" >&2
      exit 4
    fi
    PERF_REPORT_DIR="${WORKTREE}/perf_data/runs/${PERF_RUN_TAG}"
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
    # --perf build env: asserts off on Wormhole/Blackhole and on for Quasar, as in
    # CI. Set both ways, so an exported TT_LLK_DISABLE_ASSERTS cannot override it.
    if [[ "$KEEP_ASSERTS" == "true" || "$ARCH" == "quasar" ]]; then
      export TT_LLK_DISABLE_ASSERTS=0
    else
      export TT_LLK_DISABLE_ASSERTS=1
    fi
  elif [[ -n "$PERF_RUN_TAG$KEEP_RUNS${OP_FILTERS[*]}" || "$CONSUMER_JOBS_SET$PERF_COUNTERS$DUMP_PERF_COUNTERS$KEEP_ASSERTS" == *true* ]]; then
    echo "ERROR: --op, --run-tag, --keep-runs, --consumer-jobs, --perf-counters, --dump-perf-counters and --keep-asserts need --perf" >&2
    exit 4
  fi
  [[ "$SPEED_OF_LIGHT" == "false" || "$CMD" != "host" ]] || { echo "ERROR: --speed-of-light is not a host option" >&2; exit 4; }
}

# pytest exit 5 means nothing was collected. Under --perf that is a module or
# --k with no perf variants, not a hang or a compile failure.
_no_perf_variants() {
  echo "ERROR: no perf variants selected in ${TEST_FILE}${K_FILTER:+ with --k '${K_FILTER}'}${OP_FILTERS[*]:+ with --op ${OP_FILTERS[*]}}${TEST_ID:+ (--test-id)}" >&2
}

# pytest selection and report flags shared by every phase (count, compile,
# simulate), so they all select and build the same variants.
_selection_args() {
  SELECTION_ARGS=()
  [[ "$SPEED_OF_LIGHT" == "true" ]] && SELECTION_ARGS+=(--speed-of-light)
  [[ "$PERF" == "true" ]] || return 0
  SELECTION_ARGS+=(-m perf --mode perf)
  [[ "$PERF_COUNTERS" == "true" ]] && SELECTION_ARGS+=(--enable-perf-counters)
  [[ "$DUMP_PERF_COUNTERS" == "true" ]] && SELECTION_ARGS+=(--dump-perf-counters)
  local op
  for op in ${OP_FILTERS+"${OP_FILTERS[@]}"}; do
    SELECTION_ARGS+=(--op "$op")
  done
  return 0
}

# SFPI (the RISC-V toolchain) is mandatory to compile. Fetch it if absent.
_ensure_sfpi() {
  [[ -d "${WORKTREE}/tests/sfpi/compiler/bin" ]] && return 0
  echo "[run_test] SFPI missing — fetching (CHIP_ARCH=${ARCH} ./setup_testing_env.sh)" >&2
  ( cd "${WORKTREE}/tests" && CHIP_ARCH="$ARCH" ./setup_testing_env.sh ) >&2 2>&1
  [[ -d "${WORKTREE}/tests/sfpi/compiler/bin" ]] || { echo "[run_test] SFPI still missing after setup" >&2; return 3; }
  return 0
}

# Hash every tracked or candidate-created, nonignored tt-llk file by content.
# Paths, kinds, executable bits, sizes, and hashes are framed with NUL bytes so
# names cannot alias one another. This deliberately matches the dashboard's
# source policy instead of relying on size/mtime fingerprints.
_source_tree_sha256() {
  local -a files=()
  local relative path kind executable size digest target
  git -C "$WORKTREE" rev-parse --is-inside-work-tree >/dev/null 2>&1 || {
    echo "ERROR: worktree is not a git checkout: ${WORKTREE}" >&2
    return 3
  }
  mapfile -d '' files < <(
    git -C "$WORKTREE" ls-files -z --cached --others --exclude-standard -- .
  )
  [[ ${#files[@]} -gt 0 ]] || {
    echo "ERROR: worktree contains no tracked or candidate-created files: ${WORKTREE}" >&2
    return 3
  }
  (
    set -o pipefail
    {
      printf '%s\0' "tt-llk-git-files-v1"
      for relative in "${files[@]}"; do
        path="${WORKTREE}/${relative}"
        if [[ -L "$path" ]]; then
          kind="symlink"
          executable="false"
          target="$(readlink "$path")"
          size="$(printf '%s' "$target" | wc -c)"
          digest="$(printf '%s' "$target" | sha256sum | cut -d' ' -f1)"
        elif [[ -f "$path" ]]; then
          kind="file"
          [[ -x "$path" ]] && executable="true" || executable="false"
          size="$(stat -c %s "$path")"
          digest="$(sha256sum "$path" | cut -d' ' -f1)"
        else
          echo "ERROR: unsupported source-tree entry: ${relative}" >&2
          return 3
        fi
        printf '%s\0%s\0%s\0%s\0%s\0' \
          "$relative" "$kind" "$executable" "$size" "$digest"
      done
    } | sha256sum | cut -d' ' -f1
  )
}

# Use the run writer's canonical temporary-index algorithm so collection,
# execution, reduction, resume, and final packaging bind to identical bytes.
_patch_sha256() {
  local writer="${WORKTREE}/codegen/scripts/run_json_writer.py"
  [[ -f "$writer" ]] || {
    echo "ERROR: candidate patch writer is missing: ${writer}" >&2
    return 3
  }
  python3 "$writer" candidate-patch-digest \
    --worktree "$WORKTREE" --expected-base-sha "$EXPECTED_BASE_SHA"
}

# Derive the artifact path only after SFPI setup, so the selected compiler's
# bytes are part of the identity. `count` uses a separate purpose namespace and
# therefore cannot clear a compiled entry while collection initializes pytest.
_prepare_artifact_identity() {
  local purpose="${1:-build}"
  local compiler owner_scope selector required_manifest required_output verification_suite
  local manifest_base manifest_run manifest_attempt manifest_requirement
  compiler="${WORKTREE}/tests/sfpi/compiler/bin/riscv-tt-elf-g++"
  SOURCE_TREE_SHA256="$(_source_tree_sha256)" || return $?
  verification_suite="${CODEGEN_VERIFICATION_SUITE:-llk}"
  required_manifest="${CODEGEN_REQUIRED_VERIFICATION_MANIFEST:-}"
  if [[ -z "$required_manifest" && -n "$LOG_DIR" && -f "$LOG_DIR/state.json" ]]; then
    required_manifest="$(python3 - "$LOG_DIR/state.json" <<'PY'
import json, sys
try:
    print(json.load(open(sys.argv[1])).get("REQUIRED_VERIFICATION_MANIFEST") or "")
except (OSError, ValueError):
    print("")
PY
)"
  fi
  if [[ -n "$required_manifest" ]]; then
    [[ -f "$required_manifest" ]] || {
      echo "ERROR: required-verification manifest is missing: ${required_manifest}" >&2
      return 3
    }
    required_output="$(python3 - "$required_manifest" "$ARCH" "$TEST_FILE" "$TEST_ID" "$K_FILTER" "$verification_suite" "$purpose" <<'PY'
import hashlib, json, sys
path, arch, test, test_id, k, suite, purpose = sys.argv[1:8]
d = json.load(open(path))
payload = json.dumps({key: value for key, value in d.items() if key != "manifest_id"},
                     sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                     allow_nan=False).encode()
if (d.get("schema") != "tt.issue-solver.required-verification" or
    d.get("version") not in (1, 2) or
    d.get("manifest_id") != hashlib.sha256(payload).hexdigest() or
    d.get("waivers") != []):
    raise SystemExit("invalid required-verification manifest")
selector = {"test": test, "test_id": test_id or None, "k": k or None}
matches = [r for r in d.get("requirements", [])
           if r.get("architecture") == arch and r.get("suite") == suite
           and r.get("selector") == selector]
if len(matches) != 1:
    raise SystemExit(
        f"selector must match exactly one sealed {suite} requirement (matched {len(matches)})"
    )
if (matches[0].get("backend") == "host") != (purpose == "host"):
    raise SystemExit("host/device execution must match the sealed backend")
print(d["expected_base_sha"], d["run_id"], d["attempt_id"],
      matches[0]["requirement_id"], sep="\t")
PY
)" || {
      echo "ERROR: verification selector is not authorized by ${required_manifest}" >&2
      return 3
    }
    IFS=$'\t' read -r manifest_base manifest_run manifest_attempt manifest_requirement <<<"$required_output"
    [[ -z "${CODEGEN_RUN_ID:-}" || "$CODEGEN_RUN_ID" == "$manifest_run" ]] || {
      echo "ERROR: CODEGEN_RUN_ID does not match the required-verification manifest" >&2
      return 3
    }
    [[ -z "${CODEGEN_ATTEMPT_ID:-}" || "$CODEGEN_ATTEMPT_ID" == "$manifest_attempt" ]] || {
      echo "ERROR: CODEGEN_ATTEMPT_ID does not match the required-verification manifest" >&2
      return 3
    }
    [[ -z "${CODEGEN_REQUIREMENT_ID:-}" || "$CODEGEN_REQUIREMENT_ID" == "$manifest_requirement" ]] || {
      echo "ERROR: CODEGEN_REQUIREMENT_ID does not match the required-verification manifest" >&2
      return 3
    }
  fi
  ACTUAL_BASE_SHA="$(git -C "$WORKTREE" rev-parse HEAD 2>/dev/null)" || return 3
  EXPECTED_BASE_SHA="${CODEGEN_BASE_COMMIT:-${manifest_base:-$ACTUAL_BASE_SHA}}"
  [[ "$ACTUAL_BASE_SHA" =~ ^[0-9a-f]{40}$ && "$EXPECTED_BASE_SHA" =~ ^[0-9a-f]{40}$ ]] || {
    echo "ERROR: local verification requires exact base SHAs" >&2
    return 3
  }
  [[ "$ACTUAL_BASE_SHA" == "$EXPECTED_BASE_SHA" ]] || {
    echo "ERROR: checked-out base ${ACTUAL_BASE_SHA} does not match expected ${EXPECTED_BASE_SHA}" >&2
    return 3
  }
  if [[ "${CODEGEN_PATCH_SHA256:-}" =~ ^[0-9a-f]{64}$ ]]; then
    PATCH_SHA256="$CODEGEN_PATCH_SHA256"
  else
    PATCH_SHA256="$(_patch_sha256)" || return $?
  fi
  if [[ -f "$compiler" ]]; then
    COMPILER_SHA256="$(sha256sum "$compiler" | cut -d' ' -f1)"
  elif [[ "$purpose" == "count" || "$purpose" == "host" ]]; then
    COMPILER_SHA256="unavailable-for-collection"
  else
    echo "ERROR: compiler is unavailable after SFPI setup: ${compiler}" >&2
    return 3
  fi

  _selection_args
  selector="${ARCH}|${TEST_FILE}|${TEST_ID}|${K_FILTER}|${NO_SPLIT}|${SELECTION_ARGS[*]}"
  ARTKEY="$(printf '%s' "$selector" | sha256sum | cut -d' ' -f1)"
  BUILD_INPUT_DIGEST="$({
    printf '%s\0' "tt-llk-local-build-input-v2"
    printf '%s\0' "$purpose" "$SOURCE_TREE_SHA256" "$COMPILER_SHA256"
    printf '%s\0' "$ARCH" "$TEST_FILE" "$TEST_ID" "$K_FILTER" "$NO_SPLIT"
    printf '%s\0' "sfploadmacro-disabled=${TT_METAL_DISABLE_SFPLOADMACRO:-}"
    printf '%s\0' "llk-asserts-disabled=${TT_LLK_DISABLE_ASSERTS:-}"
    printf '%s\0' "selection=${SELECTION_ARGS[*]}"
  } | sha256sum | cut -d' ' -f1)"

  RUN_IDENTITY="${manifest_run:-${CODEGEN_RUN_ID:-${RUN_ID:-manual}}}"
  ATTEMPT_IDENTITY="${manifest_attempt:-${CODEGEN_ATTEMPT_ID:-manual}}"
  REQUIREMENT_IDENTITY="${manifest_requirement:-${CODEGEN_REQUIREMENT_ID:-${ARCH}:llk:1}}"
  owner_scope="${RUN_IDENTITY}|${ATTEMPT_IDENTITY}|${LOG_DIR:-no-log}|$(realpath -m "$WORKTREE")"
  ARTIFACT_OWNER="$(printf '%s' "$owner_scope" | sha256sum | cut -d' ' -f1)"
  MANAGED_ARTIFACT_ROOT="$(realpath -m "${TT_LLK_LOCAL_ARTIFACT_ROOT:-/tmp/tt-llk-build-v2}")"
  local worktree_root
  worktree_root="$(realpath -m "$WORKTREE")"
  case "$MANAGED_ARTIFACT_ROOT" in
    /|"$HOME"|"$worktree_root"|"$worktree_root"/*)
      echo "ERROR: unsafe managed artifact root: ${MANAGED_ARTIFACT_ROOT}" >&2
      return 3
      ;;
  esac
  ARTIFACT_DIR="${MANAGED_ARTIFACT_ROOT}/v2/${ARTIFACT_OWNER}/${BUILD_INPUT_DIGEST}"
  ARTIFACT_LOCK="${MANAGED_ARTIFACT_ROOT}/locks/${ARTIFACT_OWNER}-${BUILD_INPUT_DIGEST}.lock"
  STAMP_DIR="${MANAGED_ARTIFACT_ROOT}/stamps/${ARTIFACT_OWNER}"
  STAMP="${STAMP_DIR}/${ARTKEY}"
  mkdir -p "$(dirname "$ARTIFACT_DIR")" "$(dirname "$ARTIFACT_LOCK")" "$STAMP_DIR" || {
    echo "ERROR: cannot create managed artifact namespace: ${MANAGED_ARTIFACT_ROOT}" >&2
    return 3
  }
  EVIDENCE_DIR="${MANAGED_ARTIFACT_ROOT}/evidence/${ARTIFACT_OWNER}/${BUILD_INPUT_DIGEST}/${CMD}-$$"
  COLLECTION_JSON="${EVIDENCE_DIR}/collection.json"
  PRODUCER_JUNIT="${EVIDENCE_DIR}/producer.junit.xml"
  CONSUMER_JUNIT="${EVIDENCE_DIR}/consumer.junit.xml"
  CONSUMER_LOG="${EVIDENCE_DIR}/consumer.log"
  ARTIFACT_MANIFEST="${EVIDENCE_DIR}/artifact-manifest.json"
  mkdir -p "$EVIDENCE_DIR" || {
    echo "ERROR: cannot create evidence directory: ${EVIDENCE_DIR}" >&2
    return 3
  }
  if [[ -z "$RESULT_JSON_OUT" ]]; then
    if [[ -n "$LOG_DIR" ]]; then
      RESULT_JSON_OUT="${LOG_DIR}/verification-results/${CMD}-${ARCH}-${BUILD_INPUT_DIGEST:0:16}-$$.json"
    else
      RESULT_JSON_OUT="${EVIDENCE_DIR}/verification-result.json"
    fi
  fi
  [[ "$RUN_IDENTITY" != "manual" ]] || RUN_IDENTITY="manual-${ARTIFACT_OWNER:0:16}"
  JOB_IDENTITY="${CODEGEN_JOB_ID:-local-${ARTIFACT_OWNER:0:12}-$$}"
  RUN_JSON_WRITER="${WORKTREE}/codegen/scripts/run_json_writer.py"
  [[ -f "$RUN_JSON_WRITER" ]] || {
    echo "ERROR: result writer is missing: ${RUN_JSON_WRITER}" >&2
    return 3
  }
  [[ "$purpose" != "host" ]] || return 0
  if grep -Fq -- 'TT_LLK_ARTEFACTS_DIR' \
      "${WORKTREE}/tests/python_tests/helpers/test_config.py"; then
    export TT_LLK_ARTEFACTS_DIR="$ARTIFACT_DIR"
  else
    # Historical test_config.py only honors RUNNER_TEMP and appends its fixed
    # tt-llk-build basename. Point it at the same attempt-owned namespace and
    # seal the directory it actually creates.
    export RUNNER_TEMP="$ARTIFACT_DIR"
    ARTIFACT_DIR="${RUNNER_TEMP}/tt-llk-build"
    export TT_LLK_ARTEFACTS_DIR="$ARTIFACT_DIR"
  fi
  SRC_ID="${SOURCE_TREE_SHA256:0:16}"
  _vlog "artifact owner=${ARTIFACT_OWNER} build=${BUILD_INPUT_DIGEST} root=${ARTIFACT_DIR}"
}

_lock_artifact_entry() {
  exec 8>>"$ARTIFACT_LOCK" || {
    echo "ERROR: cannot open artifact lock ${ARTIFACT_LOCK}" >&2
    return 3
  }
  _vlog "waiting for artifact lock ${ARTIFACT_LOCK}"
  flock 8 || {
    echo "ERROR: cannot acquire artifact lock ${ARTIFACT_LOCK}" >&2
    return 3
  }
}

# Apply the optional -k filter to the selected file or node.
_build_target() {
  _selection_args
  TARGET=(${SELECTION_ARGS+"${SELECTION_ARGS[@]}"})
  [[ -z "$K_FILTER" ]] || TARGET+=(-k "$K_FILTER")
  TARGET+=("${TEST_ID:-$TEST_FILE}")
}

# Perform a pure collection pass. conftest explicitly skips device/runtime
# initialization when pytest is collecting only and atomically writes the
# selected, pre-filter collected, error, and process-exit counts.
_collect_tests() {
  local collection_log="${EVIDENCE_DIR}/collection.log"
  rm -f "$COLLECTION_JSON" "$collection_log"
  local rc
  # The harness hooks moved from conftest.py into helpers/llk_pytest_plugin.py;
  # probe both so either layout keeps the structured collection path.
  if grep -Fqs -- '"--codegen-collection-json"' \
      "${WORKTREE}/tests/python_tests/conftest.py" \
      "${WORKTREE}/tests/python_tests/helpers/llk_pytest_plugin.py"; then
    ( CHIP_ARCH="$ARCH" pytest --collect-only -q \
        --codegen-collection-json "$COLLECTION_JSON" "${TARGET[@]}" ) \
        >"$collection_log" 2>&1
    rc=$?
  else
    # Historical bases predate the structured collection option. Keep their
    # existing producer-mode collection path (which skips device setup), then
    # normalize its exact node IDs into the same strict result schema.
    ( CHIP_ARCH="$ARCH" pytest --collect-only -q --compile-producer \
        "${TARGET[@]}" ) >"$collection_log" 2>&1
    rc=$?
    python3 - "$COLLECTION_JSON" "$collection_log" "$rc" <<'PY'
import json
import os
import sys
from pathlib import Path

destination = Path(sys.argv[1])
lines = Path(sys.argv[2]).read_text(encoding="utf-8", errors="replace").splitlines()
returncode = int(sys.argv[3])
selected = sum(
    1
    for line in lines
    if "::" in line and not line.lstrip().startswith(("=", "WARNING"))
)
record = {
    "schema": "tt.issue-solver.pytest-collection",
    "version": 1,
    "selected": selected,
    "collected": selected,
    "errors": int(returncode in (1, 2, 3, 4)),
    "returncode": returncode,
}
destination.parent.mkdir(parents=True, exist_ok=True)
temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
temporary.write_text(
    json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n",
    encoding="utf-8",
)
os.replace(temporary, destination)
PY
  fi
  cat "$collection_log" >&2
  [[ -f "$COLLECTION_JSON" ]] || {
    echo "ERROR: pytest collection produced no structured result" >&2
    return 3
  }
  return "$rc"
}

_seal_artifacts() {
  python3 "$RUN_JSON_WRITER" artifact-manifest \
    --output "$ARTIFACT_MANIFEST" \
    --artifact-root "$ARTIFACT_DIR" \
    --owner-id "$ARTIFACT_OWNER" \
    --build-input-digest "$BUILD_INPUT_DIGEST" \
    --source-tree-sha256 "$SOURCE_TREE_SHA256" \
    --compiler-sha256 "$COMPILER_SHA256" >&2
}

_emit_structured_result() {
  local backend="${CODEGEN_VERIFICATION_BACKEND:-}"
  if [[ "$CMD" == "host" ]]; then
    [[ -z "$backend" || "$backend" == "host" ]] || return 3
    backend="host"
  fi
  if [[ -z "$backend" ]]; then
    if [[ "$MODE" == "ttsim" ]]; then backend="ttsim"
    elif [[ "$ARCH" == "quasar" ]]; then backend="quasar"
    elif [[ "$MODE" == "hardware" ]]; then backend="silicon"
    else backend="local"; fi
  fi
  local -a args=(
    verification-result
    --output "$RESULT_JSON_OUT"
    --collection-json "$COLLECTION_JSON"
    --junit "$CONSUMER_JUNIT"
    --output-log "$CONSUMER_LOG"
    --requirement-id "$REQUIREMENT_IDENTITY"
    --run-id "$RUN_IDENTITY"
    --attempt-id "$ATTEMPT_IDENTITY"
    --job-id "$JOB_IDENTITY"
    --architecture "$ARCH"
    --suite "${CODEGEN_VERIFICATION_SUITE:-llk}"
    --backend "$backend"
    --test "$TEST_FILE"
    --expected-base-sha "$EXPECTED_BASE_SHA"
    --actual-base-sha "$ACTUAL_BASE_SHA"
    --patch-sha256 "$PATCH_SHA256"
    --returncode "${CONSUMER_RETURN_CODE:-$_rc}"
  )
  if [[ "$backend" == "host" ]]; then
    args+=(--host-input-manifest "$HOST_INPUT_MANIFEST" --host-source-sha256 "$HOST_CURRENT_SOURCE")
  else
    args+=(--artifact-manifest "$ARTIFACT_MANIFEST" --artifact-root "$ARTIFACT_DIR")
  fi
  [[ -n "$TEST_ID" ]] && args+=(--test-id "$TEST_ID")
  [[ -n "$K_FILTER" ]] && args+=(--k "$K_FILTER")
  [[ "${CONSUMER_TIMED_OUT:-false}" == "true" ]] && args+=(--timed-out)
  [[ -n "${CONSUMER_SIGNAL:-}" ]] && args+=(--signal "$CONSUMER_SIGNAL")
  [[ -n "${CONSUMER_INFRA_CODE:-}" ]] && args+=(--infrastructure-code "$CONSUMER_INFRA_CODE")
  [[ "$NO_SPLIT" == "true" ]] && args+=(--infrastructure-code artifact_not_presealed)

  local writer_rc=0
  python3 "$RUN_JSON_WRITER" "${args[@]}" >&2 || writer_rc=$?
  if [[ ! -s "$RESULT_JSON_OUT" ]]; then
    echo "ERROR: structured verification result was not written: ${RESULT_JSON_OUT}" >&2
    return 3
  fi
  _vlog "structured result ${RESULT_JSON_OUT}"
  return "$writer_rc"
}

_emit_verdict() {
  local code="$1" phase="$2" v
  case "$code" in
    0) v=PASS ;; 1) v=FAIL ;; 2) v=COMPILE_FAIL ;; 3) v=ENV_ERROR ;; 4) v=BAD_ARGS ;; 5) v=HANG ;; *) v="EXIT_${code}" ;;
  esac
  echo "=== RUN_LLK_TESTS_VERDICT === ${v} (exit ${code}, phase=${phase}, test=${TEST_FILE:-?}, arch=${ARCH:-?})" >&2
}

# ── Producer (compile) ─────────────────────────────────────────────────────────

# Parallel compile with the transient parallel-build-setup retry. The producer's
# xdist workers share only this attempt-owned entry; the entry flock prevents a
# second producer from clearing it concurrently.
# Retry on that signature; treat anything else as a genuine compile failure.
# Returns pytest's exit code.
_producer() {
  local plog; plog="$(mktemp "${TMPDIR:-/tmp}/tt-llk-prod.XXXXXX")"
  local prc=1 attempt
  # A perf sweep compiles every variant, as CI's producer does.
  local -a exitfirst=(-x)
  [[ "$PERF" == "true" ]] && exitfirst=()
  for attempt in 1 2 3; do
    : > "$plog"
    ( CHIP_ARCH="$ARCH" pytest --compile-producer -n "$JOBS" ${exitfirst+"${exitfirst[@]}"} \
        --junitxml "$PRODUCER_JUNIT" "${TARGET[@]}" ) >"$plog" 2>&1
    prc=$?
    [[ -n "$LOG_DIR" ]] && { mkdir -p "$LOG_DIR"; cat "$plog" >> "${LOG_DIR}/compile.log"; }
    cat "$plog" >&2
    [[ $prc -eq 0 ]] && break
    if grep -q "create_build_directories" "$plog" && grep -q "FileNotFoundError" "$plog"; then
      echo "[run_test] transient parallel-build-setup race (attempt ${attempt}/3); retrying" >&2
      sleep 3; continue
    fi
    break   # genuine compile error — do not retry
  done
  rm -f "$plog"
  return "$prc"
}

# ── Silicon (BH/WH) hang cleanup ───────────────────────────────────────────────

# Free the device handle, dump LLK triage while the Tensix is still wedged, then
# reset. Triage is skipped if the script is absent.
_hw_hang_cleanup() {
  pkill -9 -f "pytest.*--compile-consumer" 2>/dev/null || true
  if [[ -f "$TRIAGE" ]]; then
    echo "--- llk-triage ---" >&2
    timeout 60 python3 "$TRIAGE" --arch "$ARCH" >&2 2>&1 || true
    echo "--- end llk-triage ---" >&2
  fi
  command -v tt-smi >/dev/null 2>&1 && { echo "[run_test] tt-smi -r" >&2; tt-smi -r >&2 2>&1 || true; }
}

# ── Consumer (run on device/emulator) with hang watchdog ───────────────────────

# Run pytest in the background, watch its log for a stall, and on a hang send
# SIGINT so conftest's handler tears the simulation host down gracefully (releasing the
# remote emulator), escalating to SIGKILL if pytest ignores it. Sets/clears the
# global CONSUMER_PID (the EXIT trap uses it). Returns the classified exit code.
_run_consumer() {
  local log="$CONSUMER_LOG"
  local hangflag="${log}.hang"
  rm -f "$log" "$hangflag" "$CONSUMER_JUNIT"
  : > "$log"
  CONSUMER_RETURN_CODE="" CONSUMER_TIMED_OUT="false"
  CONSUMER_SIGNAL="" CONSUMER_INFRA_CODE=""

  local -a flags=(-rN --junitxml "$CONSUMER_JUNIT")
  [[ -n "$MAXFAIL" ]] && flags+=("--maxfail=${MAXFAIL}")
  if [[ "$PERF" == "true" ]]; then
    if [[ "$MODE" == "hardware" && "$CONSUMER_JOBS" -gt 0 ]]; then
      flags+=(--dist loadgroup -n "$CONSUMER_JOBS")
    fi
    export PERF_RUN_TAG
    [[ -n "$KEEP_RUNS" ]] && export PERF_KEEP_RUNS="$KEEP_RUNS"
  fi
  [[ "$MODE" == "simulator" ]] && flags+=(--run-simulator)
  [[ "$NO_SPLIT" == "false" ]] && flags+=(--compile-consumer)

  if [[ "$MODE" == "ttsim" ]]; then
    # ttsim runs in-process and _Exit(1)s on an unimplemented instruction; a
    # forked child per test keeps that crash to one failed variant.
    flags+=(--run-simulator)
    if python3 -c 'import pytest_forked' 2>/dev/null; then
      flags+=(--forked)
    else
      echo "[run_test] WARN: pytest-forked missing; a ttsim crash ends the whole run" >&2
    fi
    export TT_METAL_SIMULATOR="$SIM_PATH"
    unset TT_UMD_SIMULATOR_PATH
  fi

  if [[ "$MODE" == "simulator" ]]; then
    export NNG_SOCKET_ADDR="$NNG_ADDR" NNG_SOCKET_LOCAL_PORT="$NNG_LOCAL" NNG_SOCKET_NAME="$RUN_TAG"
    export TT_UMD_SIMULATOR_PATH="$SIM_PATH"
    export SSH_MACHINE_NAME="$EMU_HOST"
  fi

  ( CHIP_ARCH="$ARCH" pytest "${flags[@]}" "${TARGET[@]}" ) >>"$log" 2>&1 &
  CONSUMER_PID=$!

  # Watchdog: a healthy run keeps emitting progress lines in EVERY phase — during
  # boot the server prints "still waiting" every 10s, then per-variant results — so
  # a log that stops advancing for STALL seconds means it wedged, no matter the
  # phase. Armed from the start (boot wedges included); the readiness marker is used
  # only to CLASSIFY the outcome afterwards (pre-ready stall = ENV), not to arm.
  (
    while kill -0 "$CONSUMER_PID" 2>/dev/null; do
      sleep "$WATCH_INTERVAL"
      local now mtime; now="$(date +%s)"; mtime="$(stat -c %Y "$log" 2>/dev/null || echo "$now")"
      if [[ $((now - mtime)) -ge "$STALL" ]]; then
        : > "$hangflag"
        # Graceful: conftest turns SIGINT/SIGTERM into KeyboardInterrupt →
        # pytest_sessionfinish/atexit → the simulation host's stop().
        kill -INT "$CONSUMER_PID" 2>/dev/null
        local waited=0
        while kill -0 "$CONSUMER_PID" 2>/dev/null && [[ $waited -lt $GRACE_SECS ]]; do
          sleep 1; waited=$((waited + 1))
        done
        # Ignored the signal (wedged in a C call) → hard-kill the tree.
        if kill -0 "$CONSUMER_PID" 2>/dev/null; then
          for p in $(pgrep -P "$CONSUMER_PID" 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
          kill -9 "$CONSUMER_PID" 2>/dev/null
        fi
        break
      fi
    done
  ) &
  local watch_pid=$!

  wait "$CONSUMER_PID"; local rc=$?
  CONSUMER_RETURN_CODE="$rc"
  if [[ $rc -ge 128 && $rc -le 255 ]]; then
    CONSUMER_SIGNAL="$((rc - 128))"
  fi
  kill "$watch_pid" 2>/dev/null; wait "$watch_pid" 2>/dev/null

  [[ -n "$LOG_DIR" ]] && { mkdir -p "$LOG_DIR"; cat "$log" >> "${LOG_DIR}/run.log" 2>/dev/null; }
  tail -80 "$log" >&2

  # Classify. Order matters: never-ready (infra) is checked before FAIL because a
  # kernel cannot run before the emulator is up.
  local code
  if [[ -f "$hangflag" ]] && [[ "$MODE" == "simulator" ]] && ! grep -qE "$READY_RE" "$log" 2>/dev/null; then
    # Stalled before the simulator ever reported ready → a boot wedge, not a kernel
    # hang. Transient (emulator congestion) → ENV so the caller may retry.
    echo "[run_test] ENV: stalled before the simulator became ready (boot wedge)" >&2
    [[ -x "$REAP" ]] && bash "$REAP" --arch "$ARCH" --emu-host "$EMU_HOST" --lock "$LOCKFILE" --tag "$RUN_TAG" --force >&2 2>&1 || true
    CONSUMER_TIMED_OUT="true" CONSUMER_INFRA_CODE="emulator_boot_stalled"
    code=3
  elif [[ -f "$hangflag" ]]; then
    echo "[run_test] HANG: no output for ${STALL}s" >&2
    if [[ "$MODE" == "simulator" ]]; then
      [[ -x "$REAP" ]] && bash "$REAP" --arch "$ARCH" --emu-host "$EMU_HOST" --lock "$LOCKFILE" --tag "$RUN_TAG" --force >&2 2>&1 || true
    elif [[ "$MODE" == "hardware" ]]; then
      _hw_hang_cleanup
    fi
    CONSUMER_TIMED_OUT="true" CONSUMER_INFRA_CODE="execution_stalled"
    code=5
  elif [[ "$MODE" == "simulator" && $rc -ne 0 ]] && ! grep -qE "$READY_RE" "$log" 2>/dev/null; then
    echo "[run_test] ENV: the simulator never became ready" >&2
    [[ -x "$REAP" ]] && bash "$REAP" --arch "$ARCH" --emu-host "$EMU_HOST" --lock "$LOCKFILE" --tag "$RUN_TAG" --force >&2 2>&1 || true
    CONSUMER_INFRA_CODE="emulator_not_ready"
    code=3
  elif [[ "$MODE" == "hardware" && $rc -ne 0 ]] && grep -qF "TENSIX TIMED OUT" "$log" 2>/dev/null; then
    echo "[run_test] HANG: TENSIX TIMED OUT" >&2
    _hw_hang_cleanup
    CONSUMER_TIMED_OUT="true" CONSUMER_INFRA_CODE="tensix_timed_out"
    code=5
  elif [[ $rc -ne 0 ]] && grep -qiE "No Tenstorrent devices? (were|was)? ?detected|No Tenstorrent devices" "$log" 2>/dev/null; then
    echo "[run_test] ENV: no Tenstorrent device detected (CHIP_ARCH / device access)" >&2
    CONSUMER_INFRA_CODE="no_device_available"
    code=3
  elif [[ $rc -eq 0 ]]; then
    code=0
  else
    code=1
  fi

  # Name each distinct ttsim error on its own line. Unimplemented/Unsupported
  # functionality is a simulator gap (TTSIM_ISA_GAP), not a kernel bug; any other
  # category (UndefinedBehavior, UnpredictableValueUsed, ...) is kernel evidence.
  if [[ "$MODE" == "ttsim" && $rc -ne 0 ]]; then
    grep -oE 'ERROR: [A-Za-z]+: [A-Za-z0-9_]+: .*' "$log" 2>/dev/null | sort -u |
      sed -E 's/^ERROR: (Unimplemented|Unsupported)Functionality: /[run_test] TTSIM_ISA_GAP: \1Functionality: /;
              s/^ERROR: /[run_test] TTSIM_ERROR: /' >&2
  fi

  CONSUMER_PID=""
  rm -f "$hangflag" 2>/dev/null
  return "$code"
}

# ── count / compile (per-entry artifact lock) ─────────────────────────────────

_do_count() {
  _validate; _activate_venv
  _prepare_artifact_identity count || { echo "0"; return 3; }
  _lock_artifact_entry || { echo "0"; return 3; }
  _build_target
  cd "$TEST_DIR" || { echo "0"; return 3; }
  local rc=0
  _collect_tests || rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "0"
    if [[ "$PERF" == "true" && $rc -eq 5 ]]; then
      echo "=== RUN_LLK_TESTS_COUNT === elf=0 runtime=0" >&2
      return 0
    fi
    return "$rc"
  fi
  local runtime_count elf_count elf_output elf_rc=0
  runtime_count="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"])' \
    "$COLLECTION_JSON")" || { echo "0"; return 3; }
  # The ELF count: the producer collection collapses variants that differ only
  # in runtime parameters (one ELF each).
  elf_output="$( CHIP_ARCH="$ARCH" pytest --compile-producer --co -q "${TARGET[@]}" 2>&1 )" || elf_rc=$?
  printf '%s\n' "$elf_output" >&2
  # "N tests collected" or, after producer deselection, "N/M tests collected ...";
  # native-extension teardown noise may follow it.
  elf_count="$(printf '%s\n' "$elf_output" | grep -oE '^[0-9]+(/[0-9]+)? tests? collected' |
    tail -1 | grep -oE '^[0-9]+' || true)"
  [[ $elf_rc -eq 5 ]] && elf_count=0
  [[ ( $elf_rc -eq 0 || $elf_rc -eq 5 ) && -n "$elf_count" ]] || elf_count="?"
  echo "=== RUN_LLK_TESTS_COUNT === elf=${elf_count} runtime=${runtime_count}" >&2
  echo "$runtime_count"
}

# Explicit host route. Collection and execution use the same isolated pytest
# configuration. The harness refuses unmarked tests and unknown fixture closures;
# this is device avoidance, not a sandbox for arbitrary Python source.
_do_host() {
  _validate; _activate_venv
  [[ -z "${CODEGEN_VERIFICATION_BACKEND:-}" || "$CODEGEN_VERIFICATION_BACKEND" == "host" ]] || { echo "ERROR: host command requires host backend" >&2; return 4; }
  [[ "$NO_SPLIT" == "false" ]] || { echo "ERROR: --no-split is not a host option" >&2; return 4; }
  _prepare_artifact_identity host || return 3
  _build_target; cd "$TEST_DIR" || return 3
  HOST_INPUT_MANIFEST="${EVIDENCE_DIR}/host-input-manifest.json"
  local limit="${CODEGEN_HOST_TIMEOUT_SECS:-300}" collection_rc=0
  [[ "$limit" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: invalid host timeout" >&2; return 4; }
  local -a identity=(--expected-base-sha "$EXPECTED_BASE_SHA" --actual-base-sha "$ACTUAL_BASE_SHA"
    --patch-sha256 "$PATCH_SHA256" --run-id "$RUN_IDENTITY" --attempt-id "$ATTEMPT_IDENTITY"
    --requirement-id "$REQUIREMENT_IDENTITY" --architecture "$ARCH" --test "$TEST_FILE")
  [[ -z "$TEST_ID" ]] || identity+=(--test-id "$TEST_ID")
  [[ -z "$K_FILTER" ]] || identity+=(--k "$K_FILTER")
  python3 "$RUN_JSON_WRITER" host-input-manifest --output "$HOST_INPUT_MANIFEST" \
    --host-source-sha256 "$SOURCE_TREE_SHA256" "${identity[@]}" || return 3
  local harness_tests host_plugin host_bootstrap
  harness_tests="$(dirname "$(dirname "$(dirname "$(realpath "$RUN_JSON_WRITER")")")")/tests/python_tests"
  # The hooks live in the plugin module; conftest.py is only a shim that would
  # import helpers from the tree under test. Older harnesses kept them in conftest.
  host_plugin="${harness_tests}/helpers/llk_pytest_plugin.py"
  [[ -f "$host_plugin" ]] || host_plugin="${harness_tests}/conftest.py"
  host_bootstrap='import importlib.util,sys,pytest
path=sys.argv.pop(1)
spec=importlib.util.spec_from_file_location("_codegen_host_harness",path)
plugin=importlib.util.module_from_spec(spec);spec.loader.exec_module(plugin)
raise SystemExit(pytest.main(sys.argv[1:],plugins=[plugin]))'
  local -a host_pytest=(env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTEST_PLUGINS= PYTEST_ADDOPTS= CHIP_ARCH="$ARCH"
    python3 -c "$host_bootstrap" "$host_plugin" --noconftest --codegen-host-only
    --rootdir "$TEST_DIR" --confcutdir "$TEST_DIR" -o addopts=)
  timeout --kill-after="$GRACE_SECS" "$limit" "${host_pytest[@]}" --collect-only -q \
    --codegen-collection-json "$COLLECTION_JSON" "${TARGET[@]}" >"${EVIDENCE_DIR}/collection.log" 2>&1 || collection_rc=$?
  cat "${EVIDENCE_DIR}/collection.log" >&2
  if [[ ! -f "$COLLECTION_JSON" ]]; then
    python3 - "$COLLECTION_JSON" "$collection_rc" <<'HOST_COLLECTION'
import json,sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({"schema":"tt.issue-solver.pytest-collection",
    "version":2,"selected":0,"collected":0,"errors":1,"returncode":int(sys.argv[2]),"nodeids":[]}))
HOST_COLLECTION
  fi
  if [[ "${HOST_COLLECT_ONLY:-false}" == true ]]; then
    cat "$COLLECTION_JSON"
    return "$collection_rc"
  fi
  CONSUMER_RETURN_CODE="$collection_rc"
  CONSUMER_TIMED_OUT=false
  if [[ "$collection_rc" == 0 ]]; then
    timeout --kill-after="$GRACE_SECS" "$limit" "${host_pytest[@]}" \
      --junitxml "$CONSUMER_JUNIT" --maxfail "$MAXFAIL" "${TARGET[@]}" >"$CONSUMER_LOG" 2>&1 &
    CONSUMER_PID=$!
    wait "$CONSUMER_PID"; CONSUMER_RETURN_CODE=$?
    unset CONSUMER_PID
    cat "$CONSUMER_LOG" >&2
  else
    cp "${EVIDENCE_DIR}/collection.log" "$CONSUMER_LOG"
  fi
  if [[ "$CONSUMER_RETURN_CODE" == 124 || "$CONSUMER_RETURN_CODE" == 137 ]]; then
    CONSUMER_TIMED_OUT=true
  fi
  HOST_CURRENT_SOURCE="$(_source_tree_sha256)" || return 3
  PATCH_SHA256="$(_patch_sha256)" || return 3
  ACTUAL_BASE_SHA="$(git -C "$WORKTREE" rev-parse HEAD)" || return 3
  return "$CONSUMER_RETURN_CODE"
}

_do_compile() {
  _validate; _activate_venv; _ensure_sfpi || return 3
  _prepare_artifact_identity build || return 3
  _lock_artifact_entry || return 3
  _build_target; cd "$TEST_DIR" || return 3
  local collection_rc=0
  _collect_tests || collection_rc=$?
  [[ "$PERF" == "true" && $collection_rc -eq 5 ]] && { _no_perf_variants; return 4; }
  [[ $collection_rc -eq 4 ]] && return 4
  [[ $collection_rc -ne 0 ]] && return 2
  _vlog "compile ${TEST_FILE} (arch=${ARCH}, -n ${JOBS})"
  _producer; local rc=$?
  if [[ $rc -eq 0 ]]; then
    _seal_artifacts || return 3
    printf '%s' "$BUILD_INPUT_DIGEST" > "$STAMP"
    return 0
  fi
  return 2
}

# ── simulate / run (under the global lock) ─────────────────────────────────────

# Acquire the global lock, rebuild under it when the stamp is not ours (or forced),
# then run the consumer. The producer and consumer run back-to-back without
# releasing the lock, so the ELFs consumed are exactly the ones just produced.
_run_under_lock() {
  local force="$1"
  _validate; _activate_venv; _ensure_sfpi || return 3
  _prepare_artifact_identity build || return 3
  _build_target; cd "$TEST_DIR" || return 3

  # ttsim is in-process and touches no device, so it skips the device lock.
  if [[ "$MODE" != "ttsim" ]]; then
    mkdir -p "$(dirname "$LOCKFILE")" 2>/dev/null ||
      { echo "ERROR: cannot create lock directory for ${LOCKFILE}" >&2; return 3; }
    exec 9>>"$LOCKFILE" || { echo "ERROR: cannot open lock ${LOCKFILE}" >&2; return 3; }
    _vlog "waiting for global lock ${LOCKFILE}"
    flock 9                       # unbounded — wait in line
    _vlog "acquired lock"
  fi
  _lock_artifact_entry || return 3

  # Pre-flight reap under the lock: any live emu job now is an orphan from a run
  # whose peer died non-gracefully. Clear it before booting ours.
  if [[ "$MODE" == "simulator" ]]; then
    _reap_previous_nng_job "$RUN_TAG" || return 3
  fi

  # Checked again under the lock: a run queued behind another with the same
  # tag must not append to its report.
  if [[ "$PERF" == "true" && -e "$PERF_REPORT_DIR" ]]; then
    echo "ERROR: perf report directory already exists: ${PERF_REPORT_DIR}" >&2
    echo "=== RUN_LLK_TESTS_PERF_REPORT === none (${PERF_REPORT_DIR} was written by another run; pick a new --run-tag)" >&2
    return 4
  fi

  local collection_rc=0
  _collect_tests || collection_rc=$?
  [[ "$PERF" == "true" && $collection_rc -eq 5 ]] && { _no_perf_variants; return 4; }
  [[ $collection_rc -eq 4 ]] && return 4
  [[ $collection_rc -ne 0 ]] && return 2

  # Build under the lock if forced or the stamp is not ours (a peer recompiled).
  # --no-split compiles inside the consumer, so it is skipped here.
  if [[ "$NO_SPLIT" == "false" ]]; then
    local need="$force"
    [[ "$(cat "$STAMP" 2>/dev/null)" != "$BUILD_INPUT_DIGEST" ]] && need=1
    if [[ "$need" == "1" ]]; then
      _vlog "building under lock (have=$(cat "$STAMP" 2>/dev/null) want=${BUILD_INPUT_DIGEST} force=${force})"
      _producer || return 2
      printf '%s' "$BUILD_INPUT_DIGEST" > "$STAMP"
    else
      _vlog "reusing build (stamp matches ${SRC_ID})"
    fi
    _seal_artifacts || return 3
  fi

  local execution_rc=0
  _run_consumer || execution_rc=$?
  if [[ "$NO_SPLIT" == "true" ]]; then
    _seal_artifacts || return 3
  fi
  if [[ "$PERF" == "true" ]]; then
    if [[ -d "$PERF_REPORT_DIR" && $execution_rc -ne 0 ]]; then
      echo "=== RUN_LLK_TESTS_PERF_REPORT === ${PERF_REPORT_DIR} (partial: consumer exit ${execution_rc})" >&2
    elif [[ -d "$PERF_REPORT_DIR" ]]; then
      echo "=== RUN_LLK_TESTS_PERF_REPORT === ${PERF_REPORT_DIR}" >&2
    else
      echo "=== RUN_LLK_TESTS_PERF_REPORT === none (expected ${PERF_REPORT_DIR}; every case deselected or the consumer never finished)" >&2
    fi
  fi
  return "$execution_rc"
  # The lock (fd 9) is released when the script exits.
}

# ── Cleanup trap ───────────────────────────────────────────────────────────────

CONSUMER_PID=""
# On any script exit — including a harness SIGTERM/SIGINT — if the consumer is
# still alive we are dying abnormally: tear it down gracefully so the simulator
# releases the remote emulator, escalate + reap if it ignores the signal. Normal
# completion clears CONSUMER_PID, so this no-ops.
_cleanup() {
  if [[ -n "${CONSUMER_PID:-}" ]] && kill -0 "$CONSUMER_PID" 2>/dev/null; then
    kill -INT "$CONSUMER_PID" 2>/dev/null
    local waited=0
    while kill -0 "$CONSUMER_PID" 2>/dev/null && [[ $waited -lt $GRACE_SECS ]]; do sleep 1; waited=$((waited + 1)); done
    kill -9 "$CONSUMER_PID" 2>/dev/null
    if [[ "${MODE:-}" == "simulator" && -x "${REAP:-}" ]]; then
      bash "$REAP" --arch "$ARCH" --emu-host "$EMU_HOST" --lock "$LOCKFILE" --tag "$RUN_TAG" --force >/dev/null 2>&1 || true
    fi
  fi
}
trap _cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

[[ "${HOST_COLLECT_ONLY:-false}" != true || "$CMD" == host ]] || { echo "ERROR: --collect-only is host-only" >&2; exit 4; }

# ── Dispatch ──────────────────────────────────────────────────────────────────

_rc=0
case "$CMD" in
  host)     _do_host        ; _rc=$? ;;
  count)    _do_count       ; _rc=$? ;;
  compile)  _do_compile     ; _rc=$? ;;
  simulate) _run_under_lock 0 ; _rc=$? ;;
  run)      _run_under_lock 1 ; _rc=$? ;;
  help|--help|-h) _print_help; exit 0 ;;
  "") echo "ERROR: no command. Use: host | count | compile | simulate | run" >&2; exit 4 ;;
  *)  echo "ERROR: unknown command '${CMD}'. Use: host | count | compile | simulate | run" >&2; exit 4 ;;
esac

# Once a consumer ran, the structured classification is authoritative. This can
# tighten an exit-0 process to coverage/infra failure but never turn a failing
# process into success.
if [[ "${HOST_COLLECT_ONLY:-false}" != true ]] && [[ "$CMD" == "simulate" || "$CMD" == "run" || "$CMD" == "host" ]] && [[ -n "${CONSUMER_RETURN_CODE:-}" ]]; then
  _emit_structured_result
  _rc=$?
fi

# count's stdout contract is "just the integer" — no verdict line.
if [[ "${HOST_COLLECT_ONLY:-false}" != true ]]; then
  case "$CMD" in host|compile|simulate|run) _emit_verdict "$_rc" "$CMD" ;; esac
fi
exit "$_rc"
