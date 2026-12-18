#!/bin/sh

set -e

LOGDIR="."
ITERATIONS=5
PYTHON="$(command -v python3 || command -v python)"
SKIP_RESET=0
CONTINUE_ON_FAILURE=0
RESET_CMD="tt-smi -glx_reset"
MGD="tt_metal/fabric/mesh_graph_descriptors/single_bh_galaxy_mesh_graph_descriptor.textproto"

usage() {
	cat << EOF
Usage: $0 [--output <logdir>] [--iterations <n>] [--skip-reset] [--continue-on-failure] [--no-eth-links] [--mgd <path>]

Run the deployment test suite (Ethernet, DRAM, DRAM ACT, PCIe read/write on every chip, NOC, DIDT).
Must be run from the repository root with the tests already built.
Everything printed to the console is also written to a single log file per run.

An iteration is a board reset followed by one run of the Ethernet, DRAM, DRAM ACT and PCIe tests.
The DRAM ACT test takes about 10.3 minutes per iteration.
After all iterations, the NOC tests run once, then the boards are reset and DIDT runs once:
tests/didt/didt_runner.py with its install config, results under <logdir>/didt.

Optional:
    --output <logdir>                       Directory where the log file is written
                                            (default: current directory)
    --iterations <n>                        Number of iterations to run (default: $ITERATIONS).
                                            Stops after an iteration fails.
    --skip-reset                            Do not reset the boards before each iteration.
                                            Use to stress the tests without resets in between.
    --continue-on-failure                   Run all iterations even if one fails
    --no-eth-links                          Do not require a specific number of Ethernet links per
                                            chip. Use on partially cabled systems, otherwise
                                            10 links per chip are expected.
    --mgd <path>                            Path to the mesh graph descriptor (.textproto) file to
                                            use for the Ethernet, DRAM, NOC and PCIe tests (default: $MGD).
    -h                                      Display this help message and exit

Examples:
    Deployment qualification ($ITERATIONS reset-and-test iterations), logs in ./logs:
        $0 --output ./logs

    Quick health check (one reset-and-test iteration):
        $0 --output ./logs --iterations 1

    Stress run of 20 iterations without resets, collecting every failure:
        $0 --output ./logs --iterations 20 --skip-reset --continue-on-failure

    Run on a partially cabled system:
        $0 --output ./logs --no-eth-links
EOF
}

while [ -n "$1" ]
do
	case "$1" in
	--output)
		if [ -z "$2" ]; then echo "Missing argument to $1"; exit 1; fi
		LOGDIR="$2"
		shift
		;;
	--iterations)
		if [ -z "$2" ]; then echo "Missing argument to $1"; exit 1; fi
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
		CONTINUE_ON_FAILURE=1
		;;
	--no-eth-links)
		ETH_TEST_EXPECTED_LINKS=0
		export ETH_TEST_EXPECTED_LINKS
		;;
	--mgd)
		if [ -z "$2" ]; then echo "Missing argument to $1"; exit 1; fi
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

if [ -n "$MGD" ]; then
	case "$MGD" in
	/*) ;;
	*) MGD="$PWD/$MGD" ;;
	esac
	if [ ! -f "$MGD" ]; then echo "Mesh graph descriptor not found: $MGD"; exit 1; fi
fi

# All deployment tests (eth, DRAM, NOC, PCIe) source the MGD purely via this env var.
if [ -n "$MGD" ]; then
	TT_MESH_GRAPH_DESC_PATH="$MGD"
	export TT_MESH_GRAPH_DESC_PATH
fi

mkdir -p "$LOGDIR"

RUN_LOG="$LOGDIR/deployment_$(hostname)_$(date +%4Y-%m-%d-%H-%M-%S).log"
: > "$RUN_LOG"

WORKDIR="$(mktemp -d)"
# Carries a command's exit status out of the tee pipeline
RCFILE="$WORKDIR/rc"
trap 'rm -rf "$WORKDIR"' EXIT
trap 'rm -rf "$WORKDIR"; exit 130' HUP INT TERM

RULE_HEAVY='=============================================================================='
RULE_LIGHT='------------------------------------------------------------------------------'

BOLD=""
NORM=""
FAIL=failed
PASS=passed

if [ -t 1 ]
then
	BOLD="$(printf '\033[1m')"
	NORM="$(printf '\033[m')"
	FAIL="$(printf '\033[31m')$FAIL$NORM"
	PASS="$(printf '\033[32m')$PASS$NORM"
fi

# emit: print a line.
emit() {
	printf '%s\n' "$*"
	printf '%s\n' "$*" >> "$RUN_LOG"
}

# emit_bold: print a highlighted line.
emit_bold() {
	printf '%s%s%s\n' "$BOLD" "$*" "$NORM"
	printf '%s\n' "$*" >> "$RUN_LOG"
}

# emit_banner: print a heading delimited by heavy rules.
emit_banner() {
	emit ""
	emit "$RULE_HEAVY"
	emit_bold "$*"
	emit "$RULE_HEAVY"
}

# emit_section: print a heading delimited by light rules.
emit_section() {
	emit ""
	emit "$RULE_LIGHT"
	emit_bold "$*"
	emit "$RULE_LIGHT"
}

# emit_setup: print the effective configuration for this run.
emit_setup() {
	if [ "$SKIP_RESET" -eq 1 ]; then using_board_resets=false; else using_board_resets=true; fi
	if [ "${ETH_TEST_EXPECTED_LINKS:-10}" -eq 0 ]; then checking_eth_links=false; else checking_eth_links=true; fi
	emit "$(printf '%-24s %s' 'Output:' "$RUN_LOG")"
	emit "$(printf '%-24s %s' 'Number of iterations:' "$ITERATIONS")"
	emit "$(printf '%-24s %s' 'Using board resets:' "$using_board_resets")"
	emit "$(printf '%-24s %s' 'Continue on failure:' "$([ "$CONTINUE_ON_FAILURE" -eq 1 ] && echo true || echo false)")"
	emit "$(printf '%-24s %s' 'Checking eth links:' "$checking_eth_links")"
	emit "$(printf '%-24s %s' 'Mesh graph descriptor:' "${MGD:-<auto>}")"
}

# emit_status <text> <passed|failed>: print a line ending in a pass/fail verdict.
emit_status() {
	case "$2" in
	passed) colored="$PASS" ;;
	*) colored="$FAIL" ;;
	esac
	printf '%s %s\n' "$1" "$colored"
	printf '%s %s\n' "$1" "$2" >> "$RUN_LOG"
}

# run_logged: run a command and set $rc to its exit status.
run_logged() {
	echo 0 > "$RCFILE"
	{ "$@" 2>&1 || echo "$?" > "$RCFILE"; } | tee -a "$RUN_LOG"
	rc="$(cat "$RCFILE")"
}

# run_gtest <command...>: run a gtest binary, failing if any selected test was skipped or none ran.
run_gtest() {
	results="$WORKDIR/gtest.json"
	rm -f "$results"
	"$@" --gtest_output=json:"$results" || return $?
	$PYTHON - "$results" << 'PY'
import json, sys

try:
    with open(sys.argv[1]) as f:
        data = json.load(f)
except (OSError, ValueError) as e:
    sys.exit(f"Could not read gtest results: {e}")

cases = [c for s in data.get("testsuites", []) for c in s.get("testsuite", [])]
bad = [f"{c.get('classname')}.{c.get('name')} ({c.get('result', c.get('status'))})"
       for c in cases if c.get("result") == "SKIPPED" or c.get("status") == "NOTRUN"]
if not cases:
    sys.exit("No tests were run")
if bad:
    sys.exit("Tests did not run: " + ", ".join(bad))
PY
}

# run_benchmark <command...>: run a google benchmark binary, failing if any benchmark errored, was skipped, or none ran.
run_benchmark() {
	results="$WORKDIR/benchmark.json"
	rm -f "$results"
	"$@" --benchmark_out="$results" --benchmark_out_format=json || return $?
	$PYTHON - "$results" << 'PY'
import json, sys

try:
    with open(sys.argv[1]) as f:
        data = json.load(f)
except (OSError, ValueError) as e:
    sys.exit(f"Could not read benchmark results: {e}")

benches = data.get("benchmarks", [])
bad = [b.get("name") for b in benches if b.get("error_occurred") or b.get("skipped")]
if not benches:
    sys.exit("No benchmarks were run")
if bad:
    sys.exit("Benchmarks errored or were skipped: " + ", ".join(bad))
PY
}

# run_reset <message>: reset the boards and return its exit status.
run_reset() {
	emit_section "$1"
	run_logged $RESET_CMD
	if [ "$rc" -ne 0 ]
	then
		emit "Reset failed (exit code $rc)"
		return "$rc"
	fi
	return 0
}

# run_test <label> <command...>: runs a test once and records its result.
run_test() {
	label="$1"
	shift
	emit_section "$label"
	run_logged "$@"
	if [ "$rc" -ne 0 ]
	then
		failures=$((failures + 1))
		emit_status "$label:" failed
		return 1
	fi
	passes=$((passes + 1))
	emit_status "$label:" passed
	return 0
}

# run_tests: runs one round of every per-iteration test (NOC and DIDT run once, separately, after all iterations).
# Sets last_eth_ok, last_dram_ok, last_dram_act_ok, last_retention_ok, last_pcie_read_ok, last_pcie_write_ok (1=pass, 0=fail).
# Returns 1 if any test failed, 0 otherwise.
run_tests() {
	failures=0
	passes=0

	run_test 'Ethernet tests' $PYTHON tests/tt_metal/tt_metal/deployment/eth/test_runner.py &&
		last_eth_ok=1 || last_eth_ok=0

	run_test 'DRAM tests' $PYTHON tests/tt_metal/tt_metal/deployment/dram/test_runner.py &&
		last_dram_ok=1 || last_dram_ok=0

	# Boot-dependent fault: run every iteration.
	run_test 'DRAM ACT test' env STRESS_OUT_DIR="$LOGDIR" $PYTHON -m pytest tests/dram/test_dram_act_patterns.py::test_dram_act_c3_screen -s -q -p no:randomly &&
		last_dram_act_ok=1 || last_dram_act_ok=0

	# The DRAM tests read each chunk straight back; this one writes nearly all of DRAM, then reads it 2, 4 and 6 s later.
	# Without --skip-reset every iteration starts from a reset, so each run sees a fresh GDDR training.
	run_test 'DRAM retention test' env RETENTION_OUT_DIR="$LOGDIR/dram_retention" PYTHONUNBUFFERED=1 \
		$PYTHON -m pytest tests/dram/test_dram_retention.py::test_gddr_retention -s &&
		last_retention_ok=1 || last_retention_ok=0

	# Every MMIO chip reads/writes the host at once; fails if any chip moves no data.
	run_test 'PCIe read test' run_benchmark ./build/tools/mem_bench --full --benchmark_filter='All MMIO Devices Reading Host/size:1073741824/page_size:32768/readers:1/writers:0/iterations:5/manual_time' &&
		last_pcie_read_ok=1 || last_pcie_read_ok=0

	run_test 'PCIe write test' run_benchmark ./build/tools/mem_bench --full --benchmark_filter='All MMIO Devices Writing Host/size:1073741824/page_size:32768/readers:0/writers:1/iterations:5/manual_time' &&
		last_pcie_write_ok=1 || last_pcie_write_ok=0

	emit_section 'Test results'

	if [ "$passes" -gt 0 ]
	then
		emit_status "$passes tests" passed
	fi

	if [ "$failures" -gt 0 ]
	then
		emit_status "$failures tests" failed
		return 1
	fi

	return 0
}

emit_banner "DEPLOYMENT TESTS RUN"
emit "$(printf '%-12s %s' 'Date:' "$(date)")"
emit "$(printf '%-12s %s' 'Host:' "$(hostname)")"
emit "$(printf '%-12s %s' 'Tests:' 'Ethernet, DRAM, DRAM ACT, PCIe read, PCIe write (per iteration), NOC, DIDT (once, after all iterations)')"
emit_setup
emit "$RULE_HEAVY"

iteration_failures=0
reset_failures=0
iterations_run=0
eth_pass=0
dram_pass=0
dram_act_pass=0
retention_pass=0
pcie_read_pass=0
pcie_write_pass=0

for iteration in $(seq 1 "$ITERATIONS")
do
	emit_banner "ITERATION $iteration/$ITERATIONS"
	reset_ok=1
	if [ "$SKIP_RESET" -eq 0 ]
	then
		if ! run_reset "Resetting boards ($RESET_CMD)..."
		then
			reset_ok=0
			reset_failures=$((reset_failures + 1))
		fi
	fi
	if [ "$reset_ok" -eq 0 ]
	then
		last_eth_ok=0
		last_dram_ok=0
		last_dram_act_ok=0
		last_retention_ok=0
		last_pcie_read_ok=0
		last_pcie_write_ok=0
		iteration_failures=$((iteration_failures + 1))
		emit_banner "ITERATION $iteration FAILED (reset failed)"
	elif run_tests
	then
		emit_banner "ITERATION $iteration PASSED"
	else
		iteration_failures=$((iteration_failures + 1))
		emit_banner "ITERATION $iteration FAILED"
	fi
	iterations_run=$((iterations_run + 1))
	eth_pass=$((eth_pass + last_eth_ok))
	dram_pass=$((dram_pass + last_dram_ok))
	dram_act_pass=$((dram_act_pass + last_dram_act_ok))
	retention_pass=$((retention_pass + last_retention_ok))
	pcie_read_pass=$((pcie_read_pass + last_pcie_read_ok))
	pcie_write_pass=$((pcie_write_pass + last_pcie_write_ok))
	if [ "$CONTINUE_ON_FAILURE" -eq 0 ] && [ "$iteration_failures" -gt 0 ]
	then
		emit "Stopping: iteration $iteration failed."
		break
	fi
done

failures=0
passes=0

# NOC runs once, after all iterations, regardless of whether any iteration above failed.
# It can leave chips wedged (exit code 2), which only a board reset recovers.
emit_banner "NOC (single run after all iterations)"
# Active Ethernet cores only accept kernels in slow dispatch.
if run_test 'NOC tests' run_gtest env TT_METAL_SLOW_DISPATCH_MODE=1 ./build/test/tt_metal/unit_tests_deployment --gtest_filter='*DeploymentNoc*'
then
	noc_ok=1
else
	noc_ok=0
	if [ "$rc" -eq 2 ]
	then
		emit ""
		emit_bold "NOC tests left chips wedged. Reset the boards with '$RESET_CMD' before running anything else on them."
	fi
fi

# DIDT runs once, after NOC, regardless of whether anything above failed. The runner resets before each of its own
# attempts and exits non-zero on any FAIL, HANG, skipped or uncollected test; its status.json names the failing chips.
emit_banner "DIDT (single run after all iterations)"
didt_reset_ok=1
if [ "$SKIP_RESET" -eq 0 ]
then
	if ! run_reset "Resetting boards ($RESET_CMD)..."
	then
		didt_reset_ok=0
	fi
fi
if [ "$didt_reset_ok" -eq 0 ]
then
	emit_status "DIDT tests:" failed
	didt_ok=0
else
	sleep 5
	# --mgd: the descriptor this run uses for its other tests reaches the DIDT steps that open the mesh with one.
	run_test 'DIDT tests' $PYTHON tests/didt/didt_runner.py --config install --out "$LOGDIR/didt" ${MGD:+--mgd "$MGD"} &&
		didt_ok=1 || didt_ok=0
fi

emit_banner "DEPLOYMENT TEST SUITE - RESULTS SUMMARY (${iterations_run}/${ITERATIONS} iterations ran)"
emit "$(printf '%-20s %s' 'Host:'            "$(hostname)")"
emit_setup
emit "$RULE_LIGHT"
emit "$(printf '%-20s %s' 'Board resets:'     "$((iterations_run - reset_failures))/$iterations_run iterations passed")"
emit "$(printf '%-20s %s' 'Ethernet tests:'  "$eth_pass/$iterations_run iterations passed")"
emit "$(printf '%-20s %s' 'DRAM tests:'      "$dram_pass/$iterations_run iterations passed")"
emit "$(printf '%-20s %s' 'DRAM ACT test:'   "$dram_act_pass/$iterations_run iterations passed")"
emit "$(printf '%-20s %s' 'DRAM retention:'  "$retention_pass/$iterations_run iterations passed")"
emit "$(printf '%-20s %s' 'PCIe read test:'  "$pcie_read_pass/$iterations_run iterations passed")"
emit "$(printf '%-20s %s' 'PCIe write test:' "$pcie_write_pass/$iterations_run iterations passed")"
emit "$(printf '%-20s %s' 'NOC tests:'       "$([ "$noc_ok" -eq 1 ] && echo passed || echo failed)")"
emit "$(printf '%-20s %s' 'DIDT tests:'      "$([ "$didt_ok" -eq 1 ] && echo passed || echo failed)")"
emit "$RULE_LIGHT"
if [ "$iteration_failures" -gt 0 ] || [ "$noc_ok" -eq 0 ] || [ "$didt_ok" -eq 0 ]
then
	emit_bold "$(printf '%-20s %s' 'Overall:' "$((iterations_run - iteration_failures))/$iterations_run iterations passed, NOC $([ "$noc_ok" -eq 1 ] && echo passed || echo failed), DIDT $([ "$didt_ok" -eq 1 ] && echo passed || echo failed)")"
	emit "$RULE_HEAVY"
	exit 1
fi
emit_bold "$(printf '%-20s %s' 'Overall:' "All $iterations_run iterations passed, NOC passed, DIDT passed")"
emit "$RULE_HEAVY"
