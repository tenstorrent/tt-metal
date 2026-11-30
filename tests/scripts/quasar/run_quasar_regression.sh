#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TT_METAL_HOME="$(cd "$SCRIPT_DIR/../../.." && pwd)"
export TT_METAL_RUNTIME_ROOT="$TT_METAL_HOME"

# Defaults
TESTS_FILE="$SCRIPT_DIR/quasar_regression_tests.yaml"
BUILD=false
FILTER_CONFIG=""
FILTER_GROUP=""
BUILD_DIR="$TT_METAL_HOME/build"
LOG_DIR="$SCRIPT_DIR/logs"
DRY_RUN=false
BACK2BACK=true
# emu: ZeBu emulator, one emu-quasar-<config>/ directory per grid config.
# ttsim: functional simulator; TT_METAL_SIMULATOR is one libttsim .so used for every config.
SIM_KIND=emu
# Retry when ZeBu reports a hostname reservation conflict in a local
# emu_<date>_<time>_.log file (the test hangs waiting for the device).
# One pytest process may close and reopen the device, which starts another
# emulator and another emu log. Every log and simulator PID from the run is
# monitored. Set QUASAR_EMU_HOSTNAME_MAX_RETRIES=0 to disable retries (still
# fails fast).
EMU_HOSTNAME_MAX_RETRIES="${QUASAR_EMU_HOSTNAME_MAX_RETRIES:-2}"
if [[ ! "$EMU_HOSTNAME_MAX_RETRIES" =~ ^[0-9]+$ ]]; then
    echo "ERROR: QUASAR_EMU_HOSTNAME_MAX_RETRIES must be a non-negative integer"
    exit 1
fi
EMU_HOSTNAME_RETRY_DELAY="${QUASAR_EMU_HOSTNAME_RETRY_DELAY:-30}"
# --ttsim only: seconds without gtest output before the running test counts as hung.
TTSIM_TEST_TIMEOUT="${QUASAR_TTSIM_TEST_TIMEOUT:-600}"
# --ttsim only: run the tests in JOBS copies of this script at once (--jobs), or run
# shard SHARD_INDEX of SHARD_COUNT of them (--shard, which --jobs passes to each copy).
JOBS=1
SHARD_INDEX=1
SHARD_COUNT=1
# --results-file: where a --shard copy leaves its result lines for the --jobs parent.
RESULTS_FILE=""
# --shuffle / --seed: run gtest tests in an order drawn from SEED, to expose state a test
# leaves behind that the next one fails to reinitialize.
SHUFFLE=false
SEED=""
ORIG_ARGS=("$@")
if [[ ! "$TTSIM_TEST_TIMEOUT" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: QUASAR_TTSIM_TEST_TIMEOUT must be a positive integer"
    exit 1
fi
EMU_MONITOR_POLL_INTERVAL="${QUASAR_EMU_HOSTNAME_POLL_INTERVAL:-2}"
EMU_LOG_GLOB='emu_*_.log'
EMU_HOSTNAME_CONFLICT_REGEX='zServer : ERROR.* is used by'
SIMULATOR_PID_REGEX='Simulator process spawned with PID: ([0-9]+)'

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Run Quasar emulator regression tests defined in a YAML file, batching entries
marked back2back: true into single invocations.

Gtest entries batch when they share group, config, env, and gtest_repeat.
Pytest entries batch when they share config, env, gtest_repeat, and pytest_mark,
even across different files, directories, or filters. Named filters become node
ids in one pytest command
(pytest dir_a dir_b file_a.py::test_one file_a.py::test_two ...).
Env key order does not matter.
A single pytest process shares one simulator config and one environment, so
entries that differ there stay in separate commands.

YAML entries default to runner: gtest (binary under build/test/tt_metal/<group>).
Set runner: pytest for Python tests (group is a .py file or directory relative to TT_METAL_HOME;
filter is the pytest node id after ::). Omit filter (or use "") to run all tests in the
gtest binary / pytest path. pytest_mark is passed as pytest -m (pytest only).

Required environment variables:
  TT_METAL_SIMULATOR_BASE   Base path containing simulator build directories
                           (e.g. the parent of emu-quasar-1x3/, emu-quasar-2x3/,
                           emu-quasar-2x3_DISPATCH/)
                           The script sets TT_METAL_SIMULATOR per test automatically.
                           If TT_METAL_SIMULATOR is already set, the base is
                           derived automatically (one directory up).
  NNG_SOCKET_ADDR          NNG socket address
  NNG_SOCKET_LOCAL_PORT    NNG local port

With --ttsim, the only required variable is TT_METAL_SIMULATOR: the path to the
Quasar ttsim library (libttsim_qsr.so, possibly renamed libttsim.so), with
soc_descriptor.yaml (a copy of tt_metal/soc_descriptors/quasar_32_arch_ttsim.yaml)
in the same directory. The NNG variables are not used. ttsim has one grid, so
every config entry runs on the same library; --config still filters entries.
TT_METAL_SLOW_DISPATCH_MODE=1 is exported because ttsim has no fast dispatch.
TT_METAL_CACHE (the JIT kernel cache) defaults to \${TMPDIR:-/tmp}/tt-metal-cache-\$USER
rather than ~/.cache/tt-metal-cache, which can fill a home directory under quota.
A gtest batch runs one process per gtest suite, because ttsim cannot run a
program on a device that was closed and reopened in the same process.
ttsim exits the process on functionality it does not model, and slow dispatch
waits forever for a kernel that hangs on it. For gtest, a test that ends the
process, or prints nothing for QUASAR_TTSIM_TEST_TIMEOUT seconds (default 600),
is recorded as failed and a new process runs the tests of the suite that have
not run yet. Some tests leave simulator state behind that breaks the next test,
so a test that ends the process after other tests ran is first run again alone;
if it passes alone, an earlier test left state behind that the next one did not
reset: it counts as failed, and its result names the error it hit after the earlier
tests.
With --jobs N, N copies of this script run at once, each on every Nth test
(--shard K/N), with its own TT_METAL_CACHE/shardK kernel cache and its own
log directory shardK/ holding its full output (run.log); the console shows
their progress lines, and one summary merges their results.
--shuffle passes --gtest_shuffle --gtest_random_seed=SEED to every gtest process
(pytest entries keep their order), and with --jobs it also deals the tests to the
shards in an order drawn from SEED, so tests meet different neighbours on each run.
The summary counts those tests under PASSED ALONE as well as under FAILED.

Options:
  --ttsim                          Run against ttsim instead of the ZeBu emulator
  --build                          Run build_metal.sh --build-tests before testing
  --config <1x3|2x3|2x3_DISPATCH>  Only run tests for the specified configuration
  --group <name>                   Only run tests from the specified test group
  --tests <path>                   Path to YAML test file (default: quasar_regression_tests.yaml)
  --build-dir <path>               Path to build directory (default: $BUILD_DIR)
  --log-dir <path>                 Save per-test results (gtest JSON / pytest JUnit XML)
  --no-back2back                   Run each test in a separate process
  --jobs <N>                       --ttsim: run the tests in N parallel shards (default: 1)
  --shard <K/N>                    --ttsim: run only shard K of N (what --jobs runs)
  --results-file <path>            Write result lines to <path> (used by --jobs)
  --shuffle                        Run gtest tests in a random order; the seed is printed
  --seed <1-99999>                 Shuffle with this seed, to repeat the order of an earlier
                                   run (same tests and --jobs N give the same shards)
  --dry-run                        Print commands without executing
  -h, --help                       Show this help message

Environment (optional):
  QUASAR_EMU_HOSTNAME_MAX_RETRIES   Retries after ZeBu hostname conflict (default: 2)
  QUASAR_EMU_HOSTNAME_RETRY_DELAY   Seconds to wait between retries (default: 30)
  QUASAR_EMU_HOSTNAME_POLL_INTERVAL Seconds between emu log polls (default: 2)
EOF
    exit 0
}

need_arg() { if [[ $# -lt 2 || "$2" == --* ]]; then echo "ERROR: $1 requires an argument"; exit 1; fi; }
while [[ $# -gt 0 ]]; do
    case "$1" in
        --build)       BUILD=true; shift ;;
        --ttsim)       SIM_KIND=ttsim; shift ;;
        --config)      need_arg "$1" "${2:-}"; FILTER_CONFIG="$2"; shift 2 ;;
        --group)       need_arg "$1" "${2:-}"; FILTER_GROUP="$2"; shift 2 ;;
        --tests)       need_arg "$1" "${2:-}"; TESTS_FILE="$2"; shift 2 ;;
        --build-dir)   need_arg "$1" "${2:-}"; BUILD_DIR="$2"; shift 2 ;;
        --log-dir)     need_arg "$1" "${2:-}"; LOG_DIR="$2"; shift 2 ;;
        --no-back2back) BACK2BACK=false; shift ;;
        --jobs)        need_arg "$1" "${2:-}"; JOBS="$2"; shift 2 ;;
        --shard)       need_arg "$1" "${2:-}"; SHARD_SPEC="$2"; shift 2 ;;
        --results-file) need_arg "$1" "${2:-}"; RESULTS_FILE="$2"; shift 2 ;;
        --shuffle)     SHUFFLE=true; shift ;;
        --seed)        need_arg "$1" "${2:-}"; SEED="$2"; SHUFFLE=true; shift 2 ;;
        --dry-run)     DRY_RUN=true; shift ;;
        -h|--help)     usage ;;
        *) echo "Unknown option: $1"; usage ;;
    esac
done

if [[ -n "$FILTER_CONFIG" && "$FILTER_CONFIG" != "1x3" && "$FILTER_CONFIG" != "2x3" && "$FILTER_CONFIG" != "2x3_DISPATCH" ]]; then
    echo "ERROR: invalid --config value '$FILTER_CONFIG'. Supported: 1x3, 2x3, 2x3_DISPATCH"
    exit 1
fi

if [[ ! "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: --jobs must be a positive integer"
    exit 1
fi
if [[ -n "${SHARD_SPEC:-}" ]]; then
    if [[ ! "$SHARD_SPEC" =~ ^([1-9][0-9]*)/([1-9][0-9]*)$ ]] || [[ ${BASH_REMATCH[1]} -gt ${BASH_REMATCH[2]} ]]; then
        echo "ERROR: --shard must be K/N with 1 <= K <= N, got '$SHARD_SPEC'"
        exit 1
    fi
    SHARD_INDEX="${BASH_REMATCH[1]}"
    SHARD_COUNT="${BASH_REMATCH[2]}"
    if [[ $JOBS -gt 1 ]]; then
        echo "ERROR: --jobs and --shard cannot be combined"
        exit 1
    fi
fi
if [[ "$SIM_KIND" != ttsim && ( $JOBS -gt 1 || $SHARD_COUNT -gt 1 ) ]]; then
    echo "ERROR: --jobs and --shard need --ttsim"
    exit 1
fi
# gtest takes seeds 1..99999 (0 would make it pick its own from the clock).
if [[ -n "$SEED" ]] && { [[ ! "$SEED" =~ ^[1-9][0-9]*$ ]] || [[ ${#SEED} -gt 5 ]]; }; then
    echo "ERROR: --seed must be an integer from 1 to 99999, got '$SEED'"
    exit 1
fi
if [[ "$SHUFFLE" == true && -z "$SEED" ]]; then
    SEED=$(( (RANDOM * 32768 + RANDOM) % 99999 + 1 ))
fi
# A dry run only prints commands, so there is nothing to run in parallel.
[[ "$DRY_RUN" == true ]] && JOBS=1

if [[ "$SIM_KIND" == ttsim ]]; then
    if [[ -z "${TT_METAL_SIMULATOR:-}" ]]; then
        echo "ERROR: --ttsim requires TT_METAL_SIMULATOR (path to the Quasar libttsim .so)"
        exit 1
    fi
    if [[ ! -f "$TT_METAL_SIMULATOR" ]]; then
        echo "ERROR: TT_METAL_SIMULATOR is not a file: $TT_METAL_SIMULATOR"
        exit 1
    fi
    # ttsim derives the SoC descriptor path from the library path.
    if [[ ! -f "$(dirname "$TT_METAL_SIMULATOR")/soc_descriptor.yaml" ]]; then
        echo "ERROR: soc_descriptor.yaml is missing next to $TT_METAL_SIMULATOR"
        echo "       Copy tt_metal/soc_descriptors/quasar_32_arch_ttsim.yaml there as soc_descriptor.yaml."
        exit 1
    fi
    TT_METAL_SIMULATOR="$(cd "$(dirname "$TT_METAL_SIMULATOR")" && pwd)/$(basename "$TT_METAL_SIMULATOR")"
    export TT_METAL_SIMULATOR
    export TT_METAL_SLOW_DISPATCH_MODE=1
    # ttsim does not implement SFPLOADMACRO or NOC API v2; keep a caller's override.
    export TT_METAL_DISABLE_SFPLOADMACRO="${TT_METAL_DISABLE_SFPLOADMACRO:-1}"
    export TT_METAL_QUASAR_NOC_API_VERSION="${TT_METAL_QUASAR_NOC_API_VERSION:-1}"
    # The JIT kernel cache goes to temp space, not ~/.cache, unless the caller chose a place.
    export TT_METAL_CACHE="${TT_METAL_CACHE:-${TMPDIR:-/tmp}/tt-metal-cache-${USER:-$(id -un)}}"
    # ttsim runs in-process and writes no emu logs, so there is no hostname conflict to retry.
    EMU_HOSTNAME_MAX_RETRIES=0
fi

# Derive SIMULATOR_BASE from TT_METAL_SIMULATOR if available
if [[ "$SIM_KIND" == emu && -z "${TT_METAL_SIMULATOR_BASE:-}" && -n "${TT_METAL_SIMULATOR:-}" ]]; then
    TT_METAL_SIMULATOR_BASE="$(cd "$(dirname "${TT_METAL_SIMULATOR%/}")" && pwd)"
    echo "Derived TT_METAL_SIMULATOR_BASE=$TT_METAL_SIMULATOR_BASE from TT_METAL_SIMULATOR=$TT_METAL_SIMULATOR"
fi

# Validate required environment variables
missing_vars=()
if [[ "$SIM_KIND" == emu ]]; then
[[ -z "${TT_METAL_SIMULATOR_BASE:-}" ]] && missing_vars+=("TT_METAL_SIMULATOR_BASE (or TT_METAL_SIMULATOR)")
[[ -z "${NNG_SOCKET_ADDR:-}" ]]       && missing_vars+=("NNG_SOCKET_ADDR")
[[ -z "${NNG_SOCKET_LOCAL_PORT:-}" ]] && missing_vars+=("NNG_SOCKET_LOCAL_PORT")
fi

if [[ ${#missing_vars[@]} -gt 0 ]]; then
    echo "ERROR: Required environment variables not set:"
    for v in "${missing_vars[@]}"; do
        echo "  $v"
    done
    echo ""
    echo "Example:"
    echo "  export TT_METAL_SIMULATOR_BASE=/path/to/simulators/build"
    echo "  export NNG_SOCKET_ADDR=tcp://hostname:port"
    echo "  export NNG_SOCKET_LOCAL_PORT=5555"
    exit 1
fi

SIMULATOR_BASE="${TT_METAL_SIMULATOR_BASE:-}"

if [[ ! -f "$TESTS_FILE" ]]; then
    echo "ERROR: Tests file not found: $TESTS_FILE"
    exit 1
fi

if ! command -v yq &>/dev/null; then
    echo "ERROR: yq is required but not found. Install from https://github.com/mikefarah/yq"
    exit 1
fi
if ! yq --version 2>&1 | grep -qi "mikefarah\|version v4"; then
    echo "WARNING: This script requires Mike Farah's yq (v4+)."
    echo "         Detected: $(yq --version 2>&1)"
    echo "         Install from https://github.com/mikefarah/yq"
    exit 1
fi

simulator_path_for_config() {
    local config="$1"
    if [[ "$SIM_KIND" == ttsim ]]; then
        echo "$TT_METAL_SIMULATOR"
    else
        echo "$SIMULATOR_BASE/emu-quasar-${config}"
    fi
}

# Build if requested
if [[ "$BUILD" == true ]]; then
    echo "=== Building tests ==="
    (cd "$TT_METAL_HOME" && ./build_metal.sh -c --build-tests)
    echo ""
fi

if [[ -n "$LOG_DIR" ]]; then
    # A --shard copy writes straight into the directory its --jobs parent made for it.
    [[ $SHARD_COUNT -eq 1 ]] && LOG_DIR="$LOG_DIR/$(date +%Y-%m-%d_%H%M%S)"
    mkdir -p "$LOG_DIR"
    LOG_DIR="$(cd "$LOG_DIR" && pwd)"
    echo "Logs:   $LOG_DIR"
fi

passed=0
failed=0
skipped=0
# YAML entries left out by --group/--config; reported apart from skipped tests.
filtered=0
declare -a results=()

# Load tests from YAML into an array (single-pass read via yq)
VALID_CONFIGS=("1x3" "2x3" "2x3_DISPATCH")

is_valid_config() {
    local cfg="$1"
    for valid in "${VALID_CONFIGS[@]}"; do
        [[ "$cfg" == "$valid" ]] && return 0
    done
    return 1
}

SEP=$'\x1f'   # field separator for test entry records
ENV_SEP='|'  # separator between env KEY=value pairs (yq join() does not interpret \u escapes)
EMPTY_ENV='-'  # TSV placeholder for empty env (bash read collapses consecutive tab fields)
EMPTY_GTEST_REPEAT='-'  # TSV placeholder for empty gtest_repeat (same issue as env)
EMPTY_FILTER='-'  # TSV placeholder for omitted/empty filter (run all tests)
EMPTY_PYTEST_MARK='-'  # TSV placeholder for omitted pytest_mark (-m)
VALID_RUNNERS=("gtest" "pytest")

# yq @tsv RFC4180-quotes fields that contain tabs/quotes/commas/newlines; bash read does not
# unquote. Undo that so env values like JSON survive the round-trip.
tsv_unquote() {
    local s="$1"
    if [[ ${#s} -ge 2 && "${s:0:1}" == '"' && "${s: -1}" == '"' ]]; then
        s="${s:1:${#s}-2}"
        s="${s//\"\"/\"}"
    fi
    printf '%s' "$s"
}

is_valid_runner() {
    local runner="$1"
    for valid in "${VALID_RUNNERS[@]}"; do
        [[ "$runner" == "$valid" ]] && return 0
    done
    return 1
}

declare -a test_entries=()
while IFS=$'\t' read -r group filter configs envvars gtest_repeat back2back runner pytest_mark; do
    [[ -z "$group" ]] && continue
    group="$(tsv_unquote "$group")"
    filter="$(tsv_unquote "$filter")"
    configs="$(tsv_unquote "$configs")"
    envvars="$(tsv_unquote "$envvars")"
    gtest_repeat="$(tsv_unquote "$gtest_repeat")"
    back2back="$(tsv_unquote "$back2back")"
    runner="$(tsv_unquote "$runner")"
    pytest_mark="$(tsv_unquote "$pytest_mark")"
    [[ "$filter" == "$EMPTY_FILTER" ]] && filter=""
    [[ "$gtest_repeat" == "$EMPTY_GTEST_REPEAT" ]] && gtest_repeat=""
    [[ "$pytest_mark" == "$EMPTY_PYTEST_MARK" ]] && pytest_mark=""
    if ! is_valid_runner "$runner"; then
        echo "ERROR: invalid runner '$runner' for test '$filter' in group '$group'"
        echo "       Supported runners: ${VALID_RUNNERS[*]}"
        exit 1
    fi
    if [[ "$runner" != "pytest" && -n "$pytest_mark" ]]; then
        echo "ERROR: pytest_mark is only valid for runner: pytest (group '$group', filter '$filter')"
        exit 1
    fi
    if [[ "$runner" == "pytest" && -n "$gtest_repeat" ]]; then
        echo "WARNING: gtest_repeat is ignored for pytest entry '$filter' in group '$group'"
        gtest_repeat=""
    fi
    # Split comma-separated configs and create one entry per config
    IFS=',' read -ra config_list <<< "$configs"
    for config in "${config_list[@]}"; do
        config="$(echo "$config" | xargs)"  # trim whitespace
        if ! is_valid_config "$config"; then
            echo "ERROR: invalid config '$config' for test '$filter' in group '$group'"
            echo "       Supported configs: ${VALID_CONFIGS[*]}"
            exit 1
        fi
        test_entries+=("${group}${SEP}${filter}${SEP}${config}${SEP}${envvars}${SEP}${gtest_repeat}${SEP}${back2back}${SEP}${runner}${SEP}${pytest_mark}")
    done
done < <(yq -r 'to_entries[] | .key as $group | .value[] | [$group, ((.filter // "" | tostring) | sub("^$"; "-")), .config, ((.env // {} | to_entries | map(.key + "=" + (.value | tostring)) | join("|") | sub("^$"; "-"))), ((.gtest_repeat // "" | tostring) | sub("^$"; "-")), (.back2back // false | tostring), (.runner // "gtest"), ((.pytest_mark // "" | tostring) | sub("^$"; "-"))] | @tsv' "$TESTS_FILE")

total_tests=${#test_entries[@]}

echo "=== Quasar Back-to-Back Tests ==="
echo "File:   $TESTS_FILE"
echo "Tests:  $total_tests total"
if [[ "$BACK2BACK" == true ]]; then
    echo "Mode:   back2back (batch entries with back2back: true)"
else
    echo "Mode:   sequential (--no-back2back)"
fi
[[ -n "$FILTER_CONFIG" ]] && echo "Filter: config=$FILTER_CONFIG"
[[ -n "$FILTER_GROUP" ]]  && echo "Filter: group=$FILTER_GROUP"
[[ "$SHUFFLE" == true ]] && echo "Order:  shuffled, seed $SEED (repeat with --seed $SEED)"
if [[ "$SIM_KIND" == ttsim ]]; then
    echo "Sim:    ttsim $TT_METAL_SIMULATOR (TT_METAL_SLOW_DISPATCH_MODE=1)"
    echo "Cache:  TT_METAL_CACHE=$TT_METAL_CACHE"
    [[ $JOBS -gt 1 ]] && echo "Jobs:   $JOBS parallel shards"
    [[ $SHARD_COUNT -gt 1 ]] && echo "Shard:  $SHARD_INDEX/$SHARD_COUNT"
elif [[ "$EMU_HOSTNAME_MAX_RETRIES" -gt 0 ]]; then
    echo "Emu:    monitor emu_<date>_<time>_.log, retry on hostname conflict (max ${EMU_HOSTNAME_MAX_RETRIES} retries, ${EMU_HOSTNAME_RETRY_DELAY}s delay)"
else
    echo "Emu:    monitor emu_<date>_<time>_.log, fail fast on hostname conflict"
fi
echo ""

fmt_duration() {
    local secs="$1"
    if [[ "$secs" -ge 60 ]]; then
        printf "%dm%02ds" $((secs / 60)) $((secs % 60))
    else
        printf "%ds" $secs
    fi
}

sanitize_name() { echo "$1" | tr -cs 'A-Za-z0-9_.-' '_' | sed 's/^_//;s/_$//'; }

declare -a emu_logs_baseline=()
declare -a simulator_baseline_pids=()

refresh_emu_logs_baseline() {
    emu_logs_baseline=()
    local f
    shopt -s nullglob
    for f in $EMU_LOG_GLOB; do
        emu_logs_baseline+=("$f")
    done
    shopt -u nullglob
}

emu_log_is_new() {
    local candidate="$1" known
    for known in "${emu_logs_baseline[@]}"; do
        [[ "$candidate" == "$known" ]] && return 1
    done
    return 0
}

# Read new lines from an emu log. Updates the named offset in this shell.
# Sets emu_poll_conflict_chunk and returns 0 when a hostname conflict is seen.
# Must not be called from a command substitution; that would drop the offset.
poll_emu_log_for_hostname_conflict() {
    local logfile="$1" offset_var="$2"
    local offset="${!offset_var}"
    local line new_size
    local -a matches=()

    emu_poll_conflict_chunk=""
    [[ -n "$logfile" && -f "$logfile" ]] || return 1

    new_size=$(stat -c %s "$logfile" 2>/dev/null || echo 0)
    if [[ $new_size -le $offset ]]; then
        return 1
    fi

    while IFS= read -r line || [[ -n "$line" ]]; do
        if [[ "$line" =~ $EMU_HOSTNAME_CONFLICT_REGEX ]]; then
            matches+=("$line")
        fi
    done < <(tail -c +$((offset + 1)) "$logfile" 2>/dev/null || true)

    printf -v "$offset_var" '%s' "$new_size"

    if [[ ${#matches[@]} -gt 0 ]]; then
        emu_poll_conflict_chunk="$(printf '%s\n' "${matches[@]}")"
        return 0
    fi
    return 1
}

# Remember a simulator PID spawned by this test. Later device reopen cycles
# append another PID instead of replacing the first.
remember_simulator_pid() {
    local pid="$1" known
    [[ -z "$pid" || ! "$pid" =~ ^[0-9]+$ ]] && return 1
    if [[ ${#tracked_sim_pids[@]} -gt 0 ]]; then
        for known in "${tracked_sim_pids[@]}"; do
            [[ "$known" == "$pid" ]] && return 1
        done
    fi
    tracked_sim_pids+=("$pid")
    active_tracked_sim_pids=("${tracked_sim_pids[@]}")
    echo "  EMU SIMULATOR PID: $pid"
    return 0
}

# Read new lines from TT_METAL_LOGGER_FILE for every detached simulator PID.
poll_metal_log_for_simulator_pids() {
    local logfile="$1" offset_var="$2"
    local offset="${!offset_var}" line new_size found=0

    [[ -n "$logfile" && -f "$logfile" ]] || return 1

    new_size=$(stat -c %s "$logfile" 2>/dev/null || echo 0)
    if [[ $new_size -le $offset ]]; then
        return 1
    fi

    while IFS= read -r line || [[ -n "$line" ]]; do
        if [[ "$line" =~ $SIMULATOR_PID_REGEX ]]; then
            remember_simulator_pid "${BASH_REMATCH[1]}" && found=1
        fi
    done < <(tail -c +$((offset + 1)) "$logfile" 2>/dev/null || true)

    printf -v "$offset_var" '%s' "$new_size"
    [[ $found -eq 1 ]]
}

snapshot_simulator_pids() {
    simulator_baseline_pids=()
    local pid
    while IFS= read -r pid; do
        [[ -n "$pid" ]] && simulator_baseline_pids+=("$pid")
    done < <(find_simulator_pids_for_path "$TT_METAL_SIMULATOR")
}

find_simulator_pids_for_path() {
    local sim_path="${1%/}"
    if [[ -z "$sim_path" || ! -d "$sim_path" ]]; then
        return
    fi
    if command -v pgrep &>/dev/null; then
        pgrep -f "${sim_path}/run\\.sh" 2>/dev/null || true
    fi
}

simulator_pid_is_new() {
    local candidate="$1" known
    for known in "${simulator_baseline_pids[@]}"; do
        [[ "$candidate" == "$known" ]] && return 1
    done
    return 0
}

collect_new_simulator_pids() {
    local -a pids=() pid
    while IFS= read -r pid; do
        [[ -z "$pid" ]] && continue
        if simulator_pid_is_new "$pid"; then
            pids+=("$pid")
        fi
    done < <(find_simulator_pids_for_path "$TT_METAL_SIMULATOR")
    printf '%s\n' "${pids[@]}"
}

wait_for_process_exit() {
    local pid="$1" timeout="${2:-10}" i
    [[ -z "$pid" ]] && return 0
    for ((i = 0; i < timeout; i++)); do
        kill -0 "$pid" 2>/dev/null || return 0
        sleep 1
    done
    return 1
}

terminate_process_tree() {
    local pid="$1" child
    [[ -z "$pid" || ! "$pid" =~ ^[0-9]+$ ]] && return

    if command -v pgrep &>/dev/null; then
        while IFS= read -r child; do
            [[ -n "$child" && "$child" != "$pid" ]] && terminate_process_tree "$child"
        done < <(pgrep -P "$pid" 2>/dev/null || true)
    fi

    kill -TERM "$pid" 2>/dev/null || true
    if ! wait_for_process_exit "$pid" 5; then
        kill -KILL "$pid" 2>/dev/null || true
        wait_for_process_exit "$pid" 3 || true
    fi
}

terminate_gtest_process() {
    local pid="$1"
    kill -TERM "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    if ! wait_for_process_exit "$pid" 10; then
        kill -KILL "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
        wait_for_process_exit "$pid" 5 || true
    fi
}

# The simulator is spawned detached (UV_PROCESS_DETACHED), so killing gtest alone
# leaves run.sh running and a retry would launch a second emulator.
cleanup_emu_attempt() {
    local gtest_pid="$1"
    shift
    local -a sim_pids=() extra_pids=() pid
    if [[ $# -gt 0 ]]; then
        extra_pids=("$@")
    fi

    terminate_gtest_process "$gtest_pid"
    wait "$gtest_pid" 2>/dev/null || true

    for pid in "${extra_pids[@]}"; do
        [[ -n "$pid" ]] && sim_pids+=("$pid")
    done
    while IFS= read -r pid; do
        [[ -z "$pid" ]] && continue
        local seen=0
        for known in "${sim_pids[@]}"; do
            [[ "$pid" == "$known" ]] && seen=1 && break
        done
        [[ $seen -eq 0 ]] && sim_pids+=("$pid")
    done < <(collect_new_simulator_pids)

    if [[ ${#sim_pids[@]} -gt 0 ]]; then
        echo "  terminating orphaned simulator process(es): ${sim_pids[*]}"
        for pid in "${sim_pids[@]}"; do
            terminate_process_tree "$pid"
        done
    fi

    local i
    for ((i = 0; i < 15; i++)); do
        [[ -z "$(collect_new_simulator_pids)" ]] && break
        sleep 1
    done

    refresh_emu_logs_baseline
}

# Attach any emu_<date>_<time>_.log created after the baseline. A later device
# open writes a new file; that log is monitored too, from its first byte.
discover_emu_logs_since_baseline() {
    local f
    shopt -s nullglob
    for f in $EMU_LOG_GLOB; do
        if emu_log_is_new "$f" && [[ -z "${emu_log_offsets[$f]+x}" ]]; then
            emu_log_offsets["$f"]=0
            echo "  EMU LOG: $f"
        fi
    done
    shopt -u nullglob
}

# Run a test command in the background and poll every emu_<date>_<time>_.log
# started during the run for hostname conflicts. Command argv is taken from
# emu_run_cmd; env from gtest_cmd_env.
# Sets gtest_emu_hostname_conflict=1 when any emulator log reports a conflict.
# Returns the command exit code (1 when terminated due to conflict).
# Tracks active_gtest_pid / active_tracked_sim_pids for INT cleanup (setsid
# isolates the process group from the terminal's Ctrl-C).
run_cmd_with_emu_monitor() {
    local cmd_pid rc=0
    local metal_offset=0 conflict_lines="" f offset_slot
    local -A emu_log_offsets=()

    gtest_emu_hostname_conflict=0
    gtest_emu_conflict_lines=""
    tracked_sim_pids=()
    active_tracked_sim_pids=()
    refresh_emu_logs_baseline
    snapshot_simulator_pids

    if command -v setsid &>/dev/null; then
        setsid "${gtest_cmd_env[@]}" "${emu_run_cmd[@]}" &
    else
        "${gtest_cmd_env[@]}" "${emu_run_cmd[@]}" &
    fi
    cmd_pid=$!
    active_gtest_pid=$cmd_pid

    while kill -0 "$cmd_pid" 2>/dev/null; do
        if [[ -n "$log_file" ]]; then
            poll_metal_log_for_simulator_pids "$log_file" metal_offset || true
        fi

        discover_emu_logs_since_baseline
        if [[ ${#emu_log_offsets[@]} -gt 0 ]]; then
            for f in "${!emu_log_offsets[@]}"; do
                offset_slot="${emu_log_offsets[$f]}"
                if poll_emu_log_for_hostname_conflict "$f" offset_slot; then
                    gtest_emu_hostname_conflict=1
                    conflict_lines+="${emu_poll_conflict_chunk}"$'\n'
                    echo "  EMU HOSTNAME CONFLICT in $f (terminating hung test)"
                fi
                emu_log_offsets["$f"]=$offset_slot
            done
        fi

        if [[ $gtest_emu_hostname_conflict -eq 1 ]]; then
            gtest_emu_conflict_lines="$conflict_lines"
            cleanup_emu_attempt "$cmd_pid" "${tracked_sim_pids[@]}"
            active_gtest_pid=""
            active_tracked_sim_pids=()
            tracked_sim_pids=()
            break
        fi

        sleep "$EMU_MONITOR_POLL_INTERVAL"
    done

    if [[ $gtest_emu_hostname_conflict -eq 0 ]]; then
        wait "$cmd_pid" || rc=$?
    else
        rc=1
    fi
    active_gtest_pid=""
    active_tracked_sim_pids=()
    tracked_sim_pids=()
    return $rc
}

# Parse gtest --gtest_output=json and record one summary line per test case.
record_gtest_result() {
    local config="$1" group="$2" label="$3" elapsed="$4" rc="$5" json_file="$6"
    shift 6
    local filters=("$@")
    local named_filters=() f
    for f in "${filters[@]}"; do
        [[ -n "$f" ]] && named_filters+=("$f")
    done

    local inv_passed=0 inv_failed=0 inv_skipped=0

    record_one_result() {
        local status="$1" test_label="$2" test_time="$3"
        case "$status" in
            PASS)
                passed=$((passed + 1))
                inv_passed=$((inv_passed + 1))
                results+=("PASS  $test_label  ($test_time)")
                ;;
            FAIL)
                failed=$((failed + 1))
                inv_failed=$((inv_failed + 1))
                results+=("FAIL  $test_label  ($test_time)")
                ;;
            SKIP)
                skipped=$((skipped + 1))
                inv_skipped=$((inv_skipped + 1))
                results+=("SKIP  $test_label  ($test_time)")
                ;;
        esac
    }

    if [[ -f "$json_file" ]]; then
        local count=0
        while IFS=$'\t' read -r classname testname result test_time has_failures; do
            [[ -z "$testname" ]] && continue
            local status
            if [[ "$result" == "SKIPPED" || "$result" == "SUPPRESSED" ]]; then
                status=SKIP
            elif [[ "$has_failures" == "true" ]]; then
                status=FAIL
            elif [[ "$result" == "COMPLETED" ]]; then
                status=PASS
            else
                status=FAIL
            fi
            record_one_result "$status" "[$config] $group ${classname}.${testname}" "$test_time"
            count=$((count + 1))
        done < <(yq -r '.testsuites[].testsuite[]? | [.classname, .name, .result, (.time // ""), ((.failures // []) | length > 0 | tostring)] | @tsv' "$json_file")

        if [[ $count -eq 0 ]]; then
            local no_match_status=SKIP
            [[ $rc -ne 0 ]] && no_match_status=FAIL
            if [[ ${#named_filters[@]} -gt 0 ]]; then
                for f in "${named_filters[@]}"; do
                    record_one_result "$no_match_status" "[$config] $group --gtest_filter=$f" "$(fmt_duration "$elapsed"), no tests ran"
                done
            else
                record_one_result "$no_match_status" "$label" "$(fmt_duration "$elapsed"), no tests ran"
            fi
        fi
    else
        local status=PASS
        [[ $rc -ne 0 ]] && status=FAIL
        if [[ ${#named_filters[@]} -gt 0 ]]; then
            for f in "${named_filters[@]}"; do
                record_one_result "$status" "[$config] $group --gtest_filter=$f" "$(fmt_duration "$elapsed")"
            done
        else
            record_one_result "$status" "$label" "$(fmt_duration "$elapsed")"
        fi
    fi

    if [[ $rc -ne 0 && $inv_failed -eq 0 ]]; then
        record_one_result FAIL "$label" "$(fmt_duration "$elapsed"), process exited with status $rc"
    fi
    if [[ $inv_failed -gt 0 ]]; then
        echo "  RESULT: ${inv_passed} passed, ${inv_failed} failed, ${inv_skipped} skipped"
    elif [[ $inv_skipped -gt 0 && $inv_passed -eq 0 ]]; then
        echo "  RESULT: ${inv_skipped} skipped"
    else
        echo "  RESULT: ${inv_passed} passed, ${inv_skipped} skipped"
    fi
}

# Parse pytest --junitxml and record one summary line per test case.
# Args after junit_file are group/filter pairs (one pytest file per group).
record_pytest_result() {
    local config="$1" label="$2" elapsed="$3" rc="$4" junit_file="$5"
    shift 5
    local -a groups=() filters=()
    while [[ $# -ge 2 ]]; do
        groups+=("$1")
        filters+=("$2")
        shift 2
    done

    local -A seen_groups=()
    local n_groups=0 g
    for g in "${groups[@]}"; do
        if [[ -z "${seen_groups[$g]:-}" ]]; then
            seen_groups["$g"]=1
            n_groups=$((n_groups + 1))
        fi
    done

    local inv_passed=0 inv_failed=0 inv_skipped=0

    record_one_result() {
        local status="$1" test_label="$2" test_time="$3"
        case "$status" in
            PASS)
                passed=$((passed + 1))
                inv_passed=$((inv_passed + 1))
                results+=("PASS  $test_label  ($test_time)")
                ;;
            FAIL)
                failed=$((failed + 1))
                inv_failed=$((inv_failed + 1))
                results+=("FAIL  $test_label  ($test_time)")
                ;;
            SKIP)
                skipped=$((skipped + 1))
                inv_skipped=$((inv_skipped + 1))
                results+=("SKIP  $test_label  ($test_time)")
                ;;
        esac
    }

    record_pytest_targets() {
        local status="$1" test_time="$2" i
        if [[ ${#groups[@]} -eq 0 ]]; then
            record_one_result "$status" "$label" "$test_time"
            return
        fi
        for i in "${!groups[@]}"; do
            record_one_result "$status" "[$config] pytest $(pytest_node_id "${groups[$i]}" "${filters[$i]}")" "$test_time"
        done
    }

    if [[ -f "$junit_file" ]]; then
        local count=0
        while IFS=$'\t' read -r classname testname test_time has_failure has_skipped; do
            [[ -z "$testname" ]] && continue
            local status=PASS shown
            if [[ "$has_skipped" == "true" ]]; then
                status=SKIP
            elif [[ "$has_failure" == "true" ]]; then
                status=FAIL
            fi
            if [[ $n_groups -gt 1 && -n "$classname" ]]; then
                shown="[$config] pytest ${classname}::${testname}"
            elif [[ $n_groups -gt 1 ]]; then
                shown="[$config] pytest $testname"
            else
                shown="[$config] ${groups[0]:-} $testname"
            fi
            record_one_result "$status" "$shown" "$test_time"
            count=$((count + 1))
        done < <(yq -p=xml -oy -r '
            .testsuites.testsuite.testcase
            | (select(type == "!!seq") // [.])
            | .[]
            | [(.["+@classname"] // ""), (.["+@name"] // ""), (.["+@time"] // ""),
               ((has("failure") or has("error")) | tostring), (has("skipped") | tostring)]
            | @tsv
        ' "$junit_file" 2>/dev/null || true)

        if [[ $count -eq 0 ]]; then
            local no_match_status=SKIP
            [[ $rc -ne 0 ]] && no_match_status=FAIL
            record_pytest_targets "$no_match_status" "$(fmt_duration "$elapsed"), no tests ran"
        fi
    else
        local status=PASS
        [[ $rc -ne 0 ]] && status=FAIL
        record_pytest_targets "$status" "$(fmt_duration "$elapsed")"
    fi

    if [[ $rc -ne 0 && $inv_failed -eq 0 ]]; then
        record_one_result FAIL "$label" "$(fmt_duration "$elapsed"), process exited with status $rc"
    fi
    if [[ $inv_failed -gt 0 ]]; then
        echo "  RESULT: ${inv_passed} passed, ${inv_failed} failed, ${inv_skipped} skipped"
    elif [[ $inv_skipped -gt 0 && $inv_passed -eq 0 ]]; then
        echo "  RESULT: ${inv_skipped} skipped"
    else
        echo "  RESULT: ${inv_passed} passed, ${inv_skipped} skipped"
    fi
}

print_summary() {
    echo ""
    echo "========================================="
    if [[ "$BACK2BACK" == true ]]; then
        echo "  BACK-TO-BACK REGRESSION SUMMARY"
    else
        echo "  REGRESSION SUMMARY"
    fi
    echo "========================================="
    if [[ ${#results[@]} -gt 0 ]]; then
        for r in "${results[@]}"; do
            echo "  $r"
        done
    fi
    echo "-----------------------------------------"
    echo "  PASSED:  $passed"
    echo "  FAILED:  $failed"
    echo "  SKIPPED: $skipped"
    # PASS/SKIP lines of tests that ended their process after earlier tests and were rerun alone.
    local r n_alone=0
    for r in "${results[@]}"; do
        [[ "$r" == *" alone; after earlier tests: "* ]] && n_alone=$((n_alone + 1))
    done
    if [[ $n_alone -gt 0 ]]; then
        echo "  PASSED ALONE: $n_alone (counted as FAILED: each failed after earlier tests in its process)"
    fi
    if [[ $filtered -gt 0 ]]; then
        echo "  NOT SELECTED: $filtered YAML entries (--group/--config)"
    fi
    local total_elapsed=$((SECONDS - run_start))
    echo "  ELAPSED: $(fmt_duration $total_elapsed)"
    [[ "$SHUFFLE" == true ]] && echo "  SEED:    $SEED"
    echo "========================================="
    if [[ -n "$RESULTS_FILE" ]]; then
        if [[ ${#results[@]} -gt 0 ]]; then
            printf '%s\n' "${results[@]}" > "$RESULTS_FILE"
        else
            : > "$RESULTS_FILE"
        fi
    fi
}

# Env maps compare equal regardless of YAML key order. Values are joined with
# ENV_SEP the same way they were serialized, then sorted.
canonical_env() {
    local envvars="$1"
    [[ "$envvars" == "$EMPTY_ENV" || -z "$envvars" ]] && { printf '%s' "$EMPTY_ENV"; return; }
    local -a pairs=()
    local untrimmed_pair pair out="" p
    while IFS= read -r -d "$ENV_SEP" untrimmed_pair || [[ -n "$untrimmed_pair" ]]; do
        pair="${untrimmed_pair%"${untrimmed_pair##*[![:space:]]}"}"
        [[ -z "$pair" ]] && continue
        pairs+=("$pair")
    done <<< "$envvars"
    while IFS= read -r p; do
        [[ -z "$p" ]] && continue
        if [[ -z "$out" ]]; then
            out="$p"
        else
            out="${out}${ENV_SEP}${p}"
        fi
    done < <(printf '%s\n' "${pairs[@]}" | LC_ALL=C sort)
    printf '%s' "$out"
}

batch_key() {
    local group="$1" config="$2" envvars="$3" gtest_repeat="$4" runner="$5" pytest_mark="${6:-}"
    if [[ "$runner" == "pytest" ]]; then
        # Pytest paths share one process when config, env, and pytest_mark match.
        # The path may be a file or a directory.
        echo "pytest${SEP}${config}${SEP}$(canonical_env "$envvars")${SEP}${gtest_repeat}${SEP}${pytest_mark}"
    else
        echo "${group}${SEP}${config}${SEP}${envvars}${SEP}${gtest_repeat}${SEP}${runner}"
    fi
}

apply_env_vars() {
    local envvars="$1"
    extra_env_pairs=()
    [[ "$envvars" == "$EMPTY_ENV" ]] && envvars=""
    if [[ -n "$envvars" ]]; then
        while IFS= read -r -d "$ENV_SEP" untrimmed_pair || [[ -n "$untrimmed_pair" ]]; do
            pair="${untrimmed_pair%"${untrimmed_pair##*[![:space:]]}"}"
            [[ -z "$pair" ]] && continue
            extra_env_pairs+=("$pair")
        done <<< "$envvars"
    fi
}

build_gtest_cmd_env() {
    local log_file="${1:-}"

    gtest_cmd_env=(env)
    if [[ -n "$log_file" ]]; then
        gtest_cmd_env+=("TT_METAL_LOGGER_FILE=${log_file}")
    fi
    for pair in "${extra_env_pairs[@]}"; do
        gtest_cmd_env+=("$pair")
    done
}

print_run_env() {
    echo "  TT_METAL_SIMULATOR=$TT_METAL_SIMULATOR"
    if [[ "$SIM_KIND" == emu ]]; then
        echo "  NNG_SOCKET_ADDR=$NNG_SOCKET_ADDR"
        echo "  NNG_SOCKET_LOCAL_PORT=$NNG_SOCKET_LOCAL_PORT"
    fi
    for pair in "${extra_env_pairs[@]}"; do
        echo "  ENV: $pair"
    done
}

combine_gtest_filters() {
    # Use a local loop var — a bare `for filter in` would clobber the caller's
    # `filter` via bash dynamic scoping (e.g. after flush_back2back_batch).
    local combined="" f
    for f in "$@"; do
        if [[ -z "$combined" ]]; then
            combined="$f"
        else
            combined="${combined}:${f}"
        fi
    done
    echo "$combined"
}

pytest_node_id() {
    local pyfile="$1" filter="$2"
    if [[ -n "$filter" ]]; then
        echo "${pyfile}::${filter}"
    else
        echo "$pyfile"
    fi
}

format_test_label() {
    local runner="$1" config="$2" group="$3" filter_summary="$4" gtest_repeat="$5" pytest_mark="${6:-}"
    local label
    if [[ "$runner" == "pytest" ]]; then
        label="[$config] pytest $(pytest_node_id "$group" "$filter_summary")"
        if [[ -n "$pytest_mark" ]]; then
            label="$label -m $pytest_mark"
        fi
    else
        label="[$config] $group"
        if [[ -n "$filter_summary" ]]; then
            label="$label --gtest_filter=$filter_summary"
        fi
        if [[ -n "$gtest_repeat" ]]; then
            label="$label --gtest_repeat=$gtest_repeat"
        fi
    fi
    echo "$label"
}

record_ttsim_result() {
    local status="$1" test_label="$2" detail="$3"
    case "$status" in
        PASS) passed=$((passed + 1)) ;;
        FAIL) failed=$((failed + 1)) ;;
        SKIP) skipped=$((skipped + 1)) ;;
    esac
    results+=("$status  $test_label  ($detail)")
}

# Add exact test names to the negative part of a gtest filter. gtest splits the
# filter at its first '-'; parameterized test names cannot contain one.
gtest_filter_exclude() {
    local filter="$1" names="$2"
    if [[ "$filter" == *-* ]]; then
        printf '%s:%s' "$filter" "$names"
    else
        printf '%s-%s' "${filter:-*}" "$names"
    fi
}

# Run one ttsim gtest process with output in $1, stopping it if it goes quiet.
# Slow dispatch waits on a simulator with no timeout, so a kernel that hangs on
# ttsim would stall the run for good. gtest prints a line when each test starts
# and ends; no output for TTSIM_TEST_TIMEOUT seconds means the current test hung.
# Sets ttsim_rc and ttsim_hung. gtest_cmd_env must be built by the caller.
run_ttsim_gtest_process() {
    local out="$1"
    shift
    local pid tail_pid idle
    ttsim_hung=0
    : > "$out"
    # Own process group, so a timeout stops the whole test at once.
    if command -v setsid &>/dev/null; then
        setsid "${gtest_cmd_env[@]}" "$@" > "$out" 2>&1 &
    else
        "${gtest_cmd_env[@]}" "$@" > "$out" 2>&1 &
    fi
    pid=$!
    active_gtest_pid=$pid
    tail -n +1 -f --pid="$pid" "$out" &
    tail_pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        sleep 5
        idle=$(( $(date +%s) - $(stat -c %Y "$out") ))
        if [[ $idle -ge $TTSIM_TEST_TIMEOUT ]]; then
            ttsim_hung=1
            echo "  TIMEOUT: no test output for ${idle}s; terminating the process"
            terminate_gtest_process "$pid"
            break
        fi
    done
    set +e
    wait "$pid"
    ttsim_rc=$?
    wait "$tail_pid" 2>/dev/null
    set -e
    active_gtest_pid=""
    [[ $ttsim_hung -eq 1 && $ttsim_rc -eq 0 ]] && ttsim_rc=124
    return 0
}

# Why the process in $1 ended during a test: a hang, or ttsim's last ERROR line.
ttsim_abort_reason() {
    local out="$1" rc="$2" hung="$3" msg
    if [[ $hung -eq 1 ]]; then
        printf 'hung: no output for %ss' "$TTSIM_TEST_TIMEOUT"
    else
        msg="$(grep -E 'ERROR' "$out" | tail -n 1 | cut -c1-200)"
        printf 'process exited with status %s%s' "$rc" "${msg:+: $msg}"
    fi
}

# ttsim calls _Exit(1) on functionality it does not model, which ends a
# back2back process at that test and loses every later test in the batch.
# Run the tests in one process, and after such an exit record what finished,
# deal with the test that was running, and start a new process on the tests
# that have not run yet. Results come from gtest's console output, since a
# process that exits this way writes no --gtest_output file.
#
# Some tests leave simulator state behind (tile counters, unpacker config) that
# makes the next test end the process or hang. So a test that ends the process
# after other tests ran in it is run again alone. If it passes alone, some earlier
# test left that state, which is a bug: it counts as failed, and its result line
# says it passes alone and names the error it hit after the earlier tests.
run_gtest_ttsim_resumable() {
    local config="$1" group="$2" label="$3" combined_filter="$4" log_base="$5"
    shift 5
    local -a extra_args=("$@")
    local binary="$BUILD_DIR/test/tt_metal/$group"
    local -a started=()
    local part=0 retries=0 rc hung filter out line current n_in_part reason
    local retry_out retry_status retry_detail
    local inv_passed=0 inv_failed=0 inv_skipped=0
    local tmp_out="" tmp_retry=""
    local result_re='^\[ +(OK|FAILED|SKIPPED) +\] ([^ ,]+)(.*\(([0-9]+ ms)\))?'

    while true; do
        part=$((part + 1))
        filter="$combined_filter"
        if [[ ${#started[@]} -gt 0 ]]; then
            filter="$(gtest_filter_exclude "$combined_filter" "$(IFS=:; echo "${started[*]}")")"
            echo "  RESUME: process $part, excluding ${#started[@]} test(s) that already ran"
        fi

        local -a cmd=("$binary")
        [[ -n "$filter" ]] && cmd+=(--gtest_filter="$filter")
        cmd+=("${extra_args[@]}")
        if [[ -n "$log_base" ]]; then
            out="${log_base}_part${part}.out"
            cmd+=("--gtest_output=json:${log_base}_part${part}.json")
            build_gtest_cmd_env "${log_base}_part${part}.log"
        else
            [[ -z "$tmp_out" ]] && tmp_out="$(mktemp)"
            out="$tmp_out"
            build_gtest_cmd_env ""
        fi
        run_ttsim_gtest_process "$out" "${cmd[@]}"
        rc=$ttsim_rc
        hung=$ttsim_hung

        # Only a result line for the test that is currently running counts; this
        # skips gtest's closing list of failed tests.
        current=""
        n_in_part=0
        while IFS= read -r line; do
            if [[ "$line" =~ ^\[\ RUN\ +\]\ ([^ ]+) ]]; then
                if [[ -n "$current" ]]; then
                    record_ttsim_result FAIL "[$config] $group $current" "no result before the next test started"
                    inv_failed=$((inv_failed + 1))
                fi
                current="${BASH_REMATCH[1]}"
                started+=("$current")
                n_in_part=$((n_in_part + 1))
            elif [[ -n "$current" && "$line" =~ $result_re ]] && [[ "${BASH_REMATCH[2]}" == "$current" ]]; then
                case "${BASH_REMATCH[1]}" in
                    OK)      record_ttsim_result PASS "[$config] $group $current" "${BASH_REMATCH[4]:-?}"; inv_passed=$((inv_passed + 1)) ;;
                    FAILED)  record_ttsim_result FAIL "[$config] $group $current" "${BASH_REMATCH[4]:-?}"; inv_failed=$((inv_failed + 1)) ;;
                    SKIPPED) record_ttsim_result SKIP "[$config] $group $current" "${BASH_REMATCH[4]:-?}"; inv_skipped=$((inv_skipped + 1)) ;;
                esac
                current=""
            fi
        done < "$out"

        [[ $rc -eq 0 ]] && break
        if [[ -z "$current" ]]; then
            # gtest exits non-zero when a test failed normally; those are already
            # recorded. Exiting before any test ran is a setup failure.
            if [[ $((inv_passed + inv_failed + inv_skipped)) -eq 0 ]]; then
                record_ttsim_result FAIL "$label" "process exited with status $rc before any test ran"
                inv_failed=$((inv_failed + 1))
            fi
            break
        fi
        reason="$(ttsim_abort_reason "$out" "$rc" "$hung")"
        if [[ $n_in_part -eq 1 ]]; then
            # It was the first test of its process, so it already ran on a fresh device.
            record_ttsim_result FAIL "[$config] $group $current" "$reason"
            inv_failed=$((inv_failed + 1))
            continue
        fi

        retries=$((retries + 1))
        echo "  RETRY: $current alone, after: $reason"
        if [[ -n "$log_base" ]]; then
            retry_out="${log_base}_part${part}_retry.out"
            build_gtest_cmd_env "${log_base}_part${part}_retry.log"
        else
            [[ -z "$tmp_retry" ]] && tmp_retry="$(mktemp)"
            retry_out="$tmp_retry"
            build_gtest_cmd_env ""
        fi
        run_ttsim_gtest_process "$retry_out" "$binary" --gtest_filter="$current" "${extra_args[@]}"
        retry_status=""
        retry_detail=""
        while IFS= read -r line; do
            if [[ "$line" =~ $result_re ]] && [[ "${BASH_REMATCH[2]}" == "$current" ]]; then
                retry_status="${BASH_REMATCH[1]}"
                retry_detail="${BASH_REMATCH[4]:-?}"
                break
            fi
        done < "$retry_out"
        case "$retry_status" in
            OK)
                record_ttsim_result FAIL "[$config] $group $current" "$retry_detail alone; after earlier tests: $reason"
                inv_failed=$((inv_failed + 1)) ;;
            SKIPPED)
                record_ttsim_result FAIL "[$config] $group $current" "skipped alone; after earlier tests: $reason"
                inv_failed=$((inv_failed + 1)) ;;
            FAILED)
                record_ttsim_result FAIL "[$config] $group $current" "$reason; alone it failed ($retry_detail)"
                inv_failed=$((inv_failed + 1)) ;;
            *)
                record_ttsim_result FAIL "[$config] $group $current" \
                    "$reason; alone: $(ttsim_abort_reason "$retry_out" "$ttsim_rc" "$ttsim_hung")"
                inv_failed=$((inv_failed + 1)) ;;
        esac
    done

    [[ -n "$tmp_out" ]] && rm -f "$tmp_out"
    [[ -n "$tmp_retry" ]] && rm -f "$tmp_retry"
    echo "  RESULT: ${inv_passed} passed, ${inv_failed} failed, ${inv_skipped} skipped, ${part} process(es), ${retries} retried alone"
    if [[ $inv_failed -gt 0 && -n "$log_base" ]]; then
        echo "  LOG: ${log_base}_part*.out"
    fi
}

# --shard K/N: deal the listed tests round-robin over the N shards and run this
# shard's share, one process per suite as in run_gtest_ttsim_per_suite. The count
# runs on across suites and invocations, so the shards stay even when suites are
# small, and every shard of a run computes the same split from the same listing.
shard_next_test=0

# Shuffle the array named $1 with a generator seeded by SEED. Every shard of a run, on
# any machine, gets the same order from the same seed; bash's RANDOM sequence changes
# between bash versions, so it is not used here.
shuffle_array() {
    local -n arr="$1"
    local i j tmp state=$SEED
    for ((i = ${#arr[@]} - 1; i > 0; i--)); do
        state=$(( (state * 1103515245 + 12345) % 2147483648 ))
        j=$(( (state >> 8) % (i + 1) ))
        tmp="${arr[$i]}"
        arr[$i]="${arr[$j]}"
        arr[$j]="$tmp"
    done
}

run_gtest_ttsim_shard() {
    local config="$1" group="$2" label="$3" combined_filter="$4" log_base="$5" listing="$6"
    shift 6
    local -a suites=()
    local -A suite_tests=()
    local suite name i n_mine=0
    local -a tests=()
    if [[ -z "$listing" ]]; then
        # The binary did not list any tests: shard 1 runs the filter so the failure is
        # recorded once.
        if [[ $SHARD_INDEX -eq 1 ]]; then
            run_gtest_ttsim_resumable "$config" "$group" "$label" "$combined_filter" "$log_base" "$@"
        fi
        return 0
    fi
    mapfile -t tests < <(awk '/^[^ \t]/ { s = $1; next } NF { print substr(s, 1, length(s) - 1) "\t" s $1 }' <<< "$listing")
    # Shuffled, the deal pairs each test with different neighbours, and the suites run in
    # a different order; gtest then shuffles the order inside each process.
    [[ "$SHUFFLE" == true ]] && shuffle_array tests
    for i in "${!tests[@]}"; do
        IFS=$'\t' read -r suite name <<< "${tests[$i]}"
        if [[ $((shard_next_test % SHARD_COUNT)) -eq $((SHARD_INDEX - 1)) ]]; then
            [[ -z "${suite_tests[$suite]+set}" ]] && suites+=("$suite")
            suite_tests[$suite]="${suite_tests[$suite]:+${suite_tests[$suite]}:}$name"
            n_mine=$((n_mine + 1))
        fi
        shard_next_test=$((shard_next_test + 1))
    done

    echo "  SHARD $SHARD_INDEX/$SHARD_COUNT: $n_mine test(s) in ${#suites[@]} suite(s); one process per suite"
    for i in "${!suites[@]}"; do
        suite="${suites[$i]}"
        echo "  SUITE $((i + 1))/${#suites[@]}: $suite"
        run_gtest_ttsim_resumable "$config" "$group" "$label [$suite]" "${suite_tests[$suite]}" \
            "${log_base:+${log_base}_suite$((i + 1))}" "$@"
    done
}

# The LLK fixtures close the device at the end of each gtest suite and open it again
# for the next one. On ttsim (v1.17.0) the first program after that reopen never
# completes, so each suite of the batch runs in its own process. Each process is
# resumable as above.
run_gtest_ttsim_per_suite() {
    local config="$1" group="$2" label="$3" combined_filter="$4" log_base="$5"
    shift 5
    local binary="$BUILD_DIR/test/tt_metal/$group"
    local -a suites=()
    local listing suite other exclude filter i
    local -a list_cmd=("$binary" --gtest_list_tests)
    [[ -n "$combined_filter" ]] && list_cmd+=(--gtest_filter="$combined_filter")

    # Suite lines are unindented and end in '.'; test lines are indented.
    if listing="$("${list_cmd[@]}" 2>/dev/null)"; then
        mapfile -t suites < <(awk '/^[^ \t]/ && $1 ~ /\.$/ { print substr($1, 1, length($1) - 1) }' <<< "$listing")
    else
        listing=""
    fi
    if [[ $SHARD_COUNT -gt 1 ]]; then
        run_gtest_ttsim_shard "$config" "$group" "$label" "$combined_filter" "$log_base" "$listing" "$@"
        return
    fi
    if [[ ${#suites[@]} -le 1 ]]; then
        run_gtest_ttsim_resumable "$config" "$group" "$label" "$combined_filter" "$log_base" "$@"
        return
    fi

    echo "  ${#suites[@]} test suites; one process per suite"
    for i in "${!suites[@]}"; do
        suite="${suites[$i]}"
        exclude=""
        for other in "${suites[@]}"; do
            [[ "$other" == "$suite" ]] && continue
            exclude="${exclude:+$exclude:}${other}.*"
        done
        filter="$(gtest_filter_exclude "$combined_filter" "$exclude")"
        echo "  SUITE $((i + 1))/${#suites[@]}: $suite"
        run_gtest_ttsim_resumable "$config" "$group" "$label [$suite]" "$filter" \
            "${log_base:+${log_base}_suite$((i + 1))}" "$@"
    done
}

# Args after label are group/filter pairs. Gtest pairs share one group; pytest
# pairs may name different files that run in one pytest process.
run_test_invocation() {
    local runner="$1" config="$2" envvars="$3" gtest_repeat="$4" label="$5" pytest_mark="${6:-}"
    shift 6
    local -a groups=() filters=()
    if [[ $# -lt 2 || $(( $# % 2 )) -ne 0 ]]; then
        echo "ERROR: internal: run_test_invocation expected group/filter pairs"
        exit 1
    fi
    while [[ $# -ge 2 ]]; do
        groups+=("$1")
        filters+=("$2")
        shift 2
    done
    local group="${groups[0]}"

    local sim_path
    sim_path="$(simulator_path_for_config "$config")"

    local gtest_extra_args=()
    if [[ "$runner" == "gtest" && -n "$gtest_repeat" ]]; then
        gtest_extra_args+=("--gtest_repeat=$gtest_repeat")
    fi
    if [[ "$runner" == "gtest" && "$SHUFFLE" == true ]]; then
        gtest_extra_args+=(--gtest_shuffle "--gtest_random_seed=$SEED")
    fi

    # A ttsim gtest invocation is split by test (run_gtest_ttsim_shard); anything
    # else goes whole to one shard, in turn.
    if [[ $SHARD_COUNT -gt 1 && ! ( "$SIM_KIND" == ttsim && "$runner" == "gtest" ) ]]; then
        if [[ $(( (run_num - 1) % SHARD_COUNT )) -ne $((SHARD_INDEX - 1)) ]]; then
            return
        fi
    fi

    echo "--- [$run_num] $label ---"

    if [[ "$runner" == "pytest" ]]; then
        if ! command -v pytest &>/dev/null; then
            echo "  SKIP: pytest not found on PATH"
            skipped=$((skipped + 1))
            results+=("SKIP  $label  (pytest not found)")
            return
        fi
        local -a missing_files=() missing_dirs=()
        local -A seen_missing=()
        local g pyfile
        for g in "${groups[@]}"; do
            pyfile="$TT_METAL_HOME/$g"
            [[ -e "$pyfile" || -n "${seen_missing[$pyfile]:-}" ]] && continue
            seen_missing["$pyfile"]=1
            # A group that is not a .py file is a directory collection.
            if [[ "$g" == *.py ]]; then
                missing_files+=("$pyfile")
            else
                missing_dirs+=("$pyfile")
            fi
        done
        if [[ ${#missing_dirs[@]} -gt 0 || ${#missing_files[@]} -gt 0 ]]; then
            local reason=""
            if [[ ${#missing_dirs[@]} -gt 0 ]]; then
                echo "  FAIL: pytest directory not found:"
                printf '    %s\n' "${missing_dirs[@]}"
                reason="pytest directory not found"
            fi
            if [[ ${#missing_files[@]} -gt 0 ]]; then
                echo "  FAIL: pytest file not found:"
                printf '    %s\n' "${missing_files[@]}"
                reason="pytest file not found"
            fi
            if [[ ${#missing_dirs[@]} -gt 0 && ${#missing_files[@]} -gt 0 ]]; then
                reason="pytest path not found"
            fi
            failed=$((failed + 1))
            results+=("FAIL  $label  ($reason)")
            return
        fi
    else
        local binary="$BUILD_DIR/test/tt_metal/$group"
        if [[ ! -f "$binary" ]]; then
            echo "  SKIP: binary not found: $binary"
            # Every shard finds the binary missing; shard 1 records it.
            [[ $SHARD_INDEX -ne 1 ]] && return 0
            skipped=$((skipped + 1))
            results+=("SKIP  $label  (binary not found)")
            return
        fi
    fi

    if [[ "$SIM_KIND" == ttsim ]]; then
        # Validated at startup; the same library serves every config.
        export TT_METAL_SIMULATOR="$sim_path"
    elif [[ ! -d "$sim_path" ]]; then
        echo "  SKIP: simulator path not found: $sim_path"
        skipped=$((skipped + 1))
        results+=("SKIP  $label  (simulator not found)")
        return
    else
        export TT_METAL_SIMULATOR="$sim_path/"
    fi
    apply_env_vars "$envvars"
    print_run_env

    local -a node_ids=()
    local combined_filter="" cmd_display=""
    if [[ "$runner" == "pytest" ]]; then
        local i
        for i in "${!groups[@]}"; do
            # Absolute path so pytest collects correctly even when cwd is not TT_METAL_HOME.
            node_ids+=("$(pytest_node_id "$TT_METAL_HOME/${groups[$i]}" "${filters[$i]}")")
        done
        cmd_display="pytest ${node_ids[*]}"
        if [[ -n "$pytest_mark" ]]; then
            cmd_display+=" -m ${pytest_mark}"
        fi
        echo "  CMD: $cmd_display"
    else
        combined_filter="$(combine_gtest_filters "${filters[@]}")"
        cmd_display="$BUILD_DIR/test/tt_metal/$group"
        if [[ -n "$combined_filter" ]]; then
            cmd_display+=" --gtest_filter=$combined_filter"
        fi
        cmd_display+="${gtest_extra_args[*]:+ ${gtest_extra_args[*]}}"
        echo "  CMD: $cmd_display"
    fi

    if [[ "$DRY_RUN" == true ]]; then
        results+=("DRY   $label")
        return
    fi

    local result_file=""
    local log_file=""
    local log_stem group_stem g n_groups=0
    local -A seen_log_groups=()
    for g in "${groups[@]}"; do
        if [[ -z "${seen_log_groups[$g]:-}" ]]; then
            seen_log_groups["$g"]=1
            n_groups=$((n_groups + 1))
        fi
    done
    if [[ "$runner" == "pytest" && $n_groups -gt 1 ]]; then
        group_stem="pytest"
        log_stem="back2back_${run_num}"
    else
        group_stem="$(sanitize_name "$group")"
        if [[ ${#filters[@]} -eq 1 && -n "${filters[0]}" ]]; then
            log_stem="$(sanitize_name "${filters[0]}")"
        elif [[ ${#filters[@]} -le 1 ]]; then
            log_stem="all"
        else
            log_stem="back2back_${run_num}"
        fi
    fi
    if [[ "$SIM_KIND" == ttsim && "$runner" == "gtest" ]]; then
        local ttsim_log_base=""
        [[ -n "$LOG_DIR" ]] && ttsim_log_base="$LOG_DIR/${config}_${group_stem}_${log_stem}"
        run_gtest_ttsim_per_suite "$config" "$group" "$label" "$combined_filter" "$ttsim_log_base" \
            "${gtest_extra_args[@]}"
        echo ""
        return
    fi

    local max_attempts=$((1 + EMU_HOSTNAME_MAX_RETRIES))
    local attempt=1
    local rc=0
    local test_start=$SECONDS

    while [[ $attempt -le $max_attempts ]]; do
        if [[ $attempt -gt 1 ]]; then
            echo "  RETRY: attempt $attempt/$max_attempts after emulator hostname conflict"
        fi

        emu_run_cmd=()
        result_file=""
        log_file=""
        if [[ -n "$LOG_DIR" ]]; then
            local log_base="$LOG_DIR/${config}_${group_stem}_${log_stem}"
            local count="${log_base_counts["$log_base"]-0}"
            count=$((count + 1))
            log_base_counts["$log_base"]=$count
            if [[ $count -gt 1 ]]; then
                log_base="${log_base}_${count}"
            fi
            log_file="${log_base}.log"
            echo "  TT_METAL_LOGGER_FILE=${log_file}"
            if [[ "$runner" == "pytest" ]]; then
                result_file="${log_base}.xml"
            else
                result_file="${log_base}.json"
            fi
        fi
        build_gtest_cmd_env "$log_file"

        if [[ "$runner" == "pytest" ]]; then
            emu_run_cmd=(pytest -vv)
            emu_run_cmd+=("${node_ids[@]}")
            if [[ -n "$pytest_mark" ]]; then
                emu_run_cmd+=(-m "$pytest_mark")
            fi
            if [[ -n "$result_file" ]]; then
                emu_run_cmd+=(--junitxml="$result_file")
            fi
        else
            emu_run_cmd=("$BUILD_DIR/test/tt_metal/$group")
            if [[ -n "$combined_filter" ]]; then
                emu_run_cmd+=(--gtest_filter="$combined_filter")
            fi
            emu_run_cmd+=("${gtest_extra_args[@]}")
            if [[ -n "$result_file" ]]; then
                emu_run_cmd+=("--gtest_output=json:${result_file}")
            fi
        fi

        rc=0
        gtest_emu_hostname_conflict=0
        run_cmd_with_emu_monitor || rc=$?

        if [[ $gtest_emu_hostname_conflict -eq 1 ]]; then
            if [[ $attempt -lt $max_attempts ]]; then
                echo "  EMU HOSTNAME CONFLICT (retrying in ${EMU_HOSTNAME_RETRY_DELAY}s):"
                while IFS= read -r line || [[ -n "$line" ]]; do
                    [[ -z "$line" ]] && continue
                    echo "    $line"
                done <<< "$gtest_emu_conflict_lines"
                sleep "$EMU_HOSTNAME_RETRY_DELAY"
                attempt=$((attempt + 1))
                continue
            fi
            echo "  EMU HOSTNAME CONFLICT (no retries remaining):"
            while IFS= read -r line || [[ -n "$line" ]]; do
                [[ -z "$line" ]] && continue
                echo "    $line"
            done <<< "$gtest_emu_conflict_lines"
            rc=1
        fi
        break
    done

    local elapsed=$((SECONDS - test_start))
    if [[ "$runner" == "pytest" ]]; then
        local -a pairs=()
        local i
        for i in "${!groups[@]}"; do
            pairs+=("${groups[$i]}" "${filters[$i]}")
        done
        record_pytest_result "$config" "$label" "$elapsed" "$rc" "$result_file" "${pairs[@]}"
    else
        record_gtest_result "$config" "$group" "$label" "$elapsed" "$rc" "$result_file" "${filters[@]}"
    fi
    if [[ $rc -ne 0 && -n "$log_file" ]]; then
        echo "  LOG: $log_file"
    fi

    echo ""
}

clear_back2back_batch() {
    batch_groups=()
    batch_filters=()
    batch_group=""
    batch_config=""
    batch_envvars=""
    batch_gtest_repeat=""
    batch_runner=""
    batch_pytest_mark=""
    batch_key_current=""
}

# Mixing empty (run-all) and named filters in one invocation would drop the
# run-all entry for gtest, and would run a pytest file twice. Pytest may mix
# those across different files (file_a.py file_b.py::test_name).
back2back_filters_are_mixed() {
    if [[ "$batch_runner" == "pytest" ]]; then
        local -A file_has_empty=() file_has_named=()
        local i f g mixed=false
        for i in "${!batch_filters[@]}"; do
            g="${batch_groups[$i]}"
            f="${batch_filters[$i]}"
            if [[ -z "$f" ]]; then
                file_has_empty["$g"]=1
            else
                file_has_named["$g"]=1
            fi
        done
        if [[ ${#file_has_empty[@]} -gt 0 ]]; then
            for g in "${!file_has_empty[@]}"; do
                if [[ -n "${file_has_named[$g]:-}" ]]; then
                    mixed=true
                    echo "ERROR: back2back batch for pytest file '$g' (config '$batch_config') mixes empty filter (run all) with named filters"
                fi
            done
        fi
        if [[ "$mixed" == true ]]; then
            echo "       Give every entry for that file a filter, or keep the run-all entry out of this batch."
            return 0
        fi
        return 1
    fi

    local has_empty=false has_named=false f
    for f in "${batch_filters[@]}"; do
        if [[ -z "$f" ]]; then
            has_empty=true
        else
            has_named=true
        fi
    done
    if [[ "$has_empty" == true && "$has_named" == true ]]; then
        echo "ERROR: back2back batch for group '$batch_group' (config '$batch_config') mixes empty filter (run all) with named filters:"
        for f in "${batch_filters[@]}"; do
            if [[ -z "$f" ]]; then
                echo "  - (empty / run all)"
            else
                echo "  - $f"
            fi
        done
        echo "       Give every entry a filter, or keep run-all entries in their own non-mixed batch."
        return 0
    fi
    return 1
}

flush_back2back_batch() {
    [[ ${#batch_filters[@]} -eq 0 ]] && return

    if back2back_filters_are_mixed; then
        exit 1
    fi

    run_num=$((run_num + 1))
    local label i
    if [[ "$batch_runner" == "pytest" && ${#batch_filters[@]} -gt 1 ]]; then
        local -a nodes=()
        for i in "${!batch_filters[@]}"; do
            nodes+=("$(pytest_node_id "${batch_groups[$i]}" "${batch_filters[$i]}")")
        done
        label="[$batch_config] pytest back2back(${#batch_filters[@]}): ${nodes[*]}"
    else
        local filter_summary="${batch_filters[0]}"
        if [[ ${#batch_filters[@]} -gt 1 ]]; then
            filter_summary="back2back(${#batch_filters[@]}): $(combine_gtest_filters "${batch_filters[@]}")"
        fi
        label="$(format_test_label "$batch_runner" "$batch_config" "${batch_groups[0]}" "$filter_summary" "$batch_gtest_repeat" "$batch_pytest_mark")"
    fi
    if [[ "$batch_runner" == "pytest" && -n "$batch_pytest_mark" && ${#batch_filters[@]} -gt 1 ]]; then
        label="$label -m $batch_pytest_mark"
    fi

    # Capture and clear before invoking so an INT mid-run cannot re-enter with
    # the same filters and launch a duplicate test/emulator.
    local -a groups_to_run=("${batch_groups[@]}")
    local -a filters_to_run=("${batch_filters[@]}")
    local -a pair_args=()
    local config="$batch_config"
    local envvars="$batch_envvars" gtest_repeat="$batch_gtest_repeat"
    local runner="$batch_runner"
    local pytest_mark="$batch_pytest_mark"
    for i in "${!filters_to_run[@]}"; do
        pair_args+=("${groups_to_run[$i]}" "${filters_to_run[$i]}")
    done
    clear_back2back_batch

    run_test_invocation "$runner" "$config" "$envvars" "$gtest_repeat" "$label" "$pytest_mark" "${pair_args[@]}"
}

# --jobs N: run N copies of this script at once, one per shard (--shard K/N), each
# with its own kernel cache (TT_METAL_CACHE/shardK: copies compiling the same kernel
# into one cache would race) and its own log directory (shardK/, output in run.log).
# The console shows each copy's progress lines; the results merge into one summary.
declare -a shard_pids=()
shard_root=""
run_parallel_shards() {
    local -a child_args=() tail_pids=()
    local i k
    # The copies get the caller's options except the ones set per copy here; the
    # build, if requested, already ran.
    i=0
    while [[ $i -lt ${#ORIG_ARGS[@]} ]]; do
        case "${ORIG_ARGS[$i]}" in
            --jobs|--log-dir|--results-file|--seed) i=$((i + 2)) ;;
            --build|--shuffle) i=$((i + 1)) ;;
            *) child_args+=("${ORIG_ARGS[$i]}"); i=$((i + 1)) ;;
        esac
    done
    # One seed for all shards, so they deal the tests the same way.
    [[ "$SHUFFLE" == true ]] && child_args+=(--seed "$SEED")
    shard_root="${LOG_DIR:-$(mktemp -d)}"

    # What the main loop would have counted as not selected.
    local entry group filter config envvars gtest_repeat back2back runner pytest_mark
    for entry in "${test_entries[@]}"; do
        IFS="$SEP" read -r group filter config envvars gtest_repeat back2back runner pytest_mark <<< "$entry"
        if [[ ( -n "$FILTER_CONFIG" && "$config" != "$FILTER_CONFIG" ) ||
              ( -n "$FILTER_GROUP" && "$group" != "$FILTER_GROUP" ) ]]; then
            filtered=$((filtered + 1))
        fi
    done

    echo "Starting $JOBS shards; each one's full output is in $shard_root/shard<K>/run.log"
    echo ""
    for ((k = 1; k <= JOBS; k++)); do
        mkdir -p "$shard_root/shard$k"
        : > "$shard_root/shard$k/run.log"
        TT_METAL_CACHE="$TT_METAL_CACHE/shard$k" "$0" "${child_args[@]}" --shard "$k/$JOBS" \
            --log-dir "$shard_root/shard$k" --results-file "$shard_root/shard$k/results.txt" \
            > "$shard_root/shard$k/run.log" 2>&1 &
        shard_pids+=($!)
        # Progress only: suites, results, retries, hangs and failed tests.
        tail -n +1 -F --pid="$!" "$shard_root/shard$k/run.log" 2>/dev/null |
            grep --line-buffered -E '^  ((SHARD|SUITE) [0-9]+/[0-9]+|RESULT|RESUME|RETRY|TIMEOUT|LOG):|^\[  FAILED  \] .*\([0-9]+ ms\)$' |
            sed -u "s/^/[shard $k] /" &
        tail_pids+=($!)
    done

    local rc
    for ((k = 1; k <= JOBS; k++)); do
        set +e
        wait "${shard_pids[$((k - 1))]}"
        rc=$?
        set -e
        echo "$rc" > "$shard_root/shard$k/rc"
    done
    for i in "${tail_pids[@]}"; do
        wait "$i" 2>/dev/null || true
    done
    shard_pids=()
    merge_shard_results
}

# Fold the shards' result lines into this process's totals, sorted by test so the
# summary does not depend on which shard ran what.
merge_shard_results() {
    local k rc line elapsed
    local -a merged=()
    echo ""
    for ((k = 1; k <= JOBS; k++)); do
        rc="$(cat "$shard_root/shard$k/rc" 2>/dev/null || echo "?")"
        elapsed="$(grep -oE 'ELAPSED: .*' "$shard_root/shard$k/run.log" | tail -n 1 | cut -d' ' -f2)"
        echo "[shard $k] finished: exit status $rc${elapsed:+, $elapsed}"
        if [[ -f "$shard_root/shard$k/results.txt" ]]; then
            while IFS= read -r line; do
                [[ -n "$line" ]] && merged+=("$line")
            done < "$shard_root/shard$k/results.txt"
        fi
        # 0: all passed; 1: some test failed, already in its results. Anything else
        # (setup error, interrupt, crash of the script) is a failure of its own.
        if [[ "$rc" != 0 && "$rc" != 1 ]]; then
            merged+=("FAIL  shard $k/$JOBS  (exited with status $rc; see $shard_root/shard$k/run.log)")
        elif [[ ! -f "$shard_root/shard$k/results.txt" ]]; then
            merged+=("FAIL  shard $k/$JOBS  (no results; see $shard_root/shard$k/run.log)")
        fi
    done
    if [[ ${#merged[@]} -gt 0 ]]; then
        mapfile -t merged < <(printf '%s\n' "${merged[@]}" | LC_ALL=C sort -s -k2)
    fi
    for line in "${merged[@]}"; do
        case "${line%% *}" in
            PASS) passed=$((passed + 1)) ;;
            FAIL) failed=$((failed + 1)) ;;
            SKIP) skipped=$((skipped + 1)) ;;
        esac
        results+=("$line")
    done
}

# Ctrl-C must not flush/re-run a batch: batch_filters used to remain set until
# run_test_invocation returned, so the INT trap re-entered flush and started
# duplicate work. Tests are also launched under setsid, so the terminal signal
# never reaches them — explicit cleanup is required to avoid leaking the detached
# simulator (UV_PROCESS_DETACHED).
on_interrupt() {
    trap - INT TERM
    echo ""
    echo "*** Interrupted ***"

    clear_back2back_batch

    # --jobs: stop the shards (each stops its own test), then report what they finished.
    # TERM, not INT: bash starts background commands with SIGINT ignored, and a shard
    # cannot trap a signal that was ignored when it started.
    if [[ ${#shard_pids[@]} -gt 0 ]]; then
        echo "  stopping ${#shard_pids[@]} shards..."
        kill -TERM "${shard_pids[@]}" 2>/dev/null || true
        local k rc
        for ((k = 1; k <= ${#shard_pids[@]}; k++)); do
            set +e
            wait "${shard_pids[$((k - 1))]}" 2>/dev/null
            rc=$?
            set -e
            echo "$rc" > "$shard_root/shard$k/rc"
        done
        shard_pids=()
        merge_shard_results
    fi

    if [[ -n "${active_gtest_pid:-}" ]]; then
        echo "  cleaning up active test (pid $active_gtest_pid) and simulator..."
        cleanup_emu_attempt "$active_gtest_pid" "${active_tracked_sim_pids[@]}"
        active_gtest_pid=""
        active_tracked_sim_pids=()
        tracked_sim_pids=()
    fi

    print_summary
    exit 130
}

run_start=$SECONDS
trap on_interrupt INT TERM
run_num=0

declare -A log_base_counts=()
declare -a extra_env_pairs=()
declare -a gtest_cmd_env=()
declare -a emu_run_cmd=()
gtest_emu_hostname_conflict=0
gtest_emu_conflict_lines=""
active_gtest_pid=""
declare -a active_tracked_sim_pids=()
declare -a tracked_sim_pids=()
emu_poll_conflict_chunk=""

# Back-to-back batch state. batch_groups is parallel to batch_filters so pytest
# can pass several files to one process. Gtest batches still share one group.
declare -a batch_groups=()
declare -a batch_filters=()
batch_group=""
batch_config=""
batch_envvars=""
batch_gtest_repeat=""
batch_runner=""
batch_pytest_mark=""
batch_key_current=""

if [[ $JOBS -gt 1 ]]; then
    run_parallel_shards
    print_summary
    [[ $failed -gt 0 ]] && exit 1
    exit 0
fi

for entry in "${test_entries[@]}"; do
    IFS="$SEP" read -r group filter config envvars gtest_repeat back2back runner pytest_mark <<< "$entry"

    if [[ -n "$FILTER_CONFIG" && "$config" != "$FILTER_CONFIG" ]]; then
        filtered=$((filtered + 1))
        continue
    fi
    if [[ -n "$FILTER_GROUP" && "$group" != "$FILTER_GROUP" ]]; then
        filtered=$((filtered + 1))
        continue
    fi

    if [[ "$BACK2BACK" == true && "$back2back" == "true" ]]; then
        local_key="$(batch_key "$group" "$config" "$envvars" "$gtest_repeat" "$runner" "$pytest_mark")"
        if [[ -n "$batch_key_current" && "$local_key" != "$batch_key_current" ]]; then
            flush_back2back_batch
        fi
        batch_key_current="$local_key"
        batch_group="$group"
        batch_config="$config"
        batch_envvars="$envvars"
        batch_gtest_repeat="$gtest_repeat"
        batch_runner="$runner"
        batch_pytest_mark="$pytest_mark"
        batch_groups+=("$group")
        batch_filters+=("$filter")
    else
        flush_back2back_batch
        run_num=$((run_num + 1))
        label="$(format_test_label "$runner" "$config" "$group" "$filter" "$gtest_repeat" "$pytest_mark")"
        run_test_invocation "$runner" "$config" "$envvars" "$gtest_repeat" "$label" "$pytest_mark" "$group" "$filter"
    fi
done

flush_back2back_batch

print_summary

if [[ $failed -gt 0 ]]; then
    exit 1
fi
