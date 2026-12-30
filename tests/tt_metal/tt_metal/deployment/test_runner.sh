#!/bin/sh

# The deployment test suite is now the health check's install tier:
#     tools/scaleout/exabox/health_check_test_suite/run_diag.sh install
# This script maps its old options onto that and runs it, so existing callers keep working.
# See "Migrating from test_runner.sh" in tools/scaleout/exabox/health_check_test_suite/HEALTH_CHECK.md.

set -u

REPO_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)" || exit 1
RUN_DIAG="$REPO_ROOT/tools/scaleout/exabox/health_check_test_suite/run_diag.sh"

LOGDIR="."
ITERATIONS=""
SKIP_RESET=0
NO_ETH_LINKS=0
MGD=""

usage() {
	cat << EOF
Usage: $0 [--output <logdir>] [--iterations <n>] [--skip-reset] [--no-eth-links] [--mgd <path>]

Deprecated: runs the health check's install tier, which is now the deployment test suite:
    $RUN_DIAG install

Every per-boot test (GDDR full, GDDR retention, GDDR ACT, Ethernet link-up and bandwidth,
PCIe read and write on every MMIO chip) runs on 5 boots, each after tt-smi -glx_reset and a
snapshot, stopping at the first failure. DIDT (tests/didt/didt_runner.py, install config,
NOC data integrity included) runs once, after the last boot. Every chip must have 10 Ethernet
links up.

Options, and what they become:
    --output <logdir>       Each run gets <logdir>/deployment_<host>_<date>/ (the --output
                            of run_diag.sh is diag_report.json there, with the per-test
                            logs under logs/), and its console in
                            <logdir>/deployment_<host>_<date>.log.
    --iterations <n>        --boots <n>: boots each per-boot test runs on (default: 5).
    --skip-reset            --skip-reset: one boot, no resets, and no DIDT (its runner resets).
    --no-eth-links          --eth-expected-links 0: no per-chip link count, for partly
                            cabled systems.
    --mgd <path>            --mgd <path>: the mesh graph descriptor (default: the single
                            BH galaxy descriptor).
    --continue-on-failure   No longer supported, and ignored: a failing boot ends the run.
    -h                      Display this help message and exit
EOF
}

while [ -n "${1:-}" ]
do
	case "$1" in
	--output)
		if [ -z "${2:-}" ]; then echo "Missing argument to $1"; exit 1; fi
		LOGDIR="$2"
		shift
		;;
	--iterations)
		if [ -z "${2:-}" ]; then echo "Missing argument to $1"; exit 1; fi
		case "$2" in
		''|*[!0-9]*|0) echo "$1 must be a positive integer, got '$2'"; exit 1 ;;
		esac
		ITERATIONS="$2"
		shift
		;;
	--skip-reset)
		SKIP_RESET=1
		;;
	--continue-on-failure)
		echo "Warning: --continue-on-failure is no longer supported and is ignored: a failing boot ends the run." >&2
		;;
	--no-eth-links)
		NO_ETH_LINKS=1
		;;
	--mgd)
		if [ -z "${2:-}" ]; then echo "Missing argument to $1"; exit 1; fi
		MGD="$2"
		shift
		;;
	-h)
		usage
		exit
		;;
	*)
		echo "Unknown option: $1"
		usage
		exit 1
		;;
	esac
	shift
done

if [ "$SKIP_RESET" -eq 1 ] && [ -n "$ITERATIONS" ] && [ "$ITERATIONS" -gt 1 ]; then
	echo "Warning: with --skip-reset every test runs once; --iterations $ITERATIONS is ignored." >&2
fi

# The old runner's default: every test and the DIDT runner open the single BH galaxy mesh, whatever the shell has.
# It took a relative --mgd from the directory it was started in.
case "$MGD" in
'') MGD="$REPO_ROOT/tt_metal/fabric/mesh_graph_descriptors/single_bh_galaxy_mesh_graph_descriptor.textproto" ;;
/*) ;;
*) MGD="$PWD/$MGD" ;;
esac

mkdir -p "$LOGDIR" || exit 1
LOGDIR="$(cd "$LOGDIR" && pwd)" || exit 1
# One directory per run, as the old runner wrote one log per run: a second run into the same --output keeps the first.
RUN_DIR="$LOGDIR/deployment_$(hostname)_$(date +%Y-%m-%d-%H-%M-%S)"
# Another run that started in the same second (a shared log directory) keeps its directory: this one adds its PID.
mkdir "$RUN_DIR" 2>/dev/null || { RUN_DIR="${RUN_DIR}_$$"; mkdir "$RUN_DIR"; } || exit 1
RUN_LOG="$RUN_DIR.log"

# The old runner tested the checkout it was run from; so does this, whatever TT_METAL_HOME the caller's shell set.
export TT_METAL_HOME="$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$REPO_ROOT/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# POSIX sh, as the old runner was: the arguments are built in "$@", which the option loop above has emptied.
set -- install --tt-metal-path "$REPO_ROOT" --output "$RUN_DIR/diag_report.json" --snapshot-out "$RUN_DIR/diag_snapshot.json"
if [ -n "$ITERATIONS" ]; then set -- "$@" --boots "$ITERATIONS"; fi
if [ "$SKIP_RESET" -eq 1 ]; then set -- "$@" --skip-reset; fi
if [ "$NO_ETH_LINKS" -eq 1 ]; then set -- "$@" --eth-expected-links 0; fi
set -- "$@" --mgd "$MGD"

# As the old runner did, an interrupted run exits 130, never the 1 of a failed check.
trap 'exit 130' HUP INT TERM
echo "test_runner.sh is deprecated; running: $RUN_DIAG $*" | tee "$RUN_LOG"
# The run's exit status, through the pipe into tee (sh has no PIPESTATUS).
STATUS_FILE="$RUN_DIR/.exit_status"
{
	"$RUN_DIAG" "$@" 2>&1
	echo $? > "$STATUS_FILE"
} | tee -a "$RUN_LOG"
rc="$(cat "$STATUS_FILE" 2>/dev/null)"
rm -f "$STATUS_FILE"
exit "${rc:-1}"
