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

Run the deployment test suite (Ethernet, DRAM, DRAM ACT, PCIe read/write on every chip, NOC data integrity, DIDT).
Must be run from the repository root with the tests already built.
Everything printed to the console is also written to a single log file per run. The raw gtest output of the Ethernet
and DRAM tests goes to eth_gtest_iteration<n>.log and dram_gtest_iteration<n>.log, the PCIe link and AER tables to
pcie_links_<label>.txt and pcie_aer_<label>.txt, all in <logdir>.

An iteration is a board reset followed by one run of the Ethernet, DRAM, DRAM ACT and PCIe tests.
The DRAM ACT test takes about 10.3 minutes per iteration.
After all iterations, the boards are reset and DIDT runs once: tests/didt/didt_runner.py with its install config
(the same steps as the weekly health check), results under <logdir>/didt. Its steps include NOC data integrity
(tests/didt/test_noc_integrity.py), once per source case (nd:noc-integrity-eth, nd:noc-integrity-tensix).
The runner resets before each step and handles failures the same way as the weekly health check: a step with
non-deterministic chips gets a clock x VDD sweep (its vf_sweep fallback, all failing chips forced together), and a
hang is triaged and reported (throttled rerun where the step has one), not swept.

Environment:
    DRAM_TEST_EDC_CHECK=1                   Read the GDDR EDC counters after the DRAM tests (default: on; 0 to skip)
    PCIE_MIN_DEV_BW_GBPS=<GB/s>             Fail the PCIe tests if the slowest chip moves less than this (default: off)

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
                                            use for the Ethernet, DRAM and PCIe tests and DIDT (default: $MGD).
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
# The DRAM tests read every GDDR's EDC counters after the last test and fail on an uncorrectable error flag
# (DRAM_TEST_EDC_CHECK). On by default here; the caller can export DRAM_TEST_EDC_CHECK=0 to skip the read.
: "${DRAM_TEST_EDC_CHECK:=1}"
export DRAM_TEST_EDC_CHECK

# The DIDT runner checks that the tt-metal Python package imports
if ! $PYTHON -c 'import pytest' > /dev/null 2>&1
then
	echo "$PYTHON cannot import pytest. Activate the tt-metal Python environment first (source python_env/bin/activate)."
	exit 1
fi

mkdir -p "$LOGDIR"

RUN_LOG="$LOGDIR/deployment_$(hostname)_$(date +%4Y-%m-%d-%H-%M-%S).log"
: > "$RUN_LOG"

WORKDIR="$(mktemp -d)"
# Carries a command's exit status out of the tee pipeline
RCFILE="$WORKDIR/rc"
# Output of the last run_logged command alone
STEP_LOG="$WORKDIR/step.log"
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

# emit_status <text> <passed|failed> [detail]: print a line ending in a pass/fail verdict, then the detail if given.
emit_status() {
	case "$2" in
	passed) colored="$PASS" ;;
	*) colored="$FAIL" ;;
	esac
	printf '%s %s%s\n' "$1" "$colored" "${3:+ $3}"
	printf '%s %s%s\n' "$1" "$2" "${3:+ $3}" >> "$RUN_LOG"
}

# run_logged: run a command and set $rc to its exit status.
run_logged() {
	echo 0 > "$RCFILE"
	{ "$@" 2>&1 || echo "$?" > "$RCFILE"; } | tee "$STEP_LOG" | tee -a "$RUN_LOG"
	rc="$(cat "$RCFILE")"
}

# run_benchmark <command...>: run a google benchmark binary, failing if any benchmark errored, was skipped, or none ran.
run_benchmark() {
	results="$WORKDIR/benchmark.json"
	rm -f "$results"
	console="$WORKDIR/benchmark.txt"
	"$@" --benchmark_out="$results" --benchmark_out_format=json > "$console" 2>&1 || { bench_rc=$?; cat "$console"; return "$bench_rc"; }
	# Google Benchmark's context header (timestamp, CPU caches, load average) and the per-device open lines say nothing
	# about the result; the table rows and the PCIE_BW line do. grep -v exits 1 when nothing is left to print.
	grep -v -E '^(Running |Run on \(|CPU Caches:|  L[0-9] |Load Average:|Using Device: |perf\.metric\.|[0-9]{4}-[0-9]{2}-[0-9]{2}T)' "$console" || true
	$PYTHON - "$results" << 'PY'
import json, os, sys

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

# The all-chip benchmarks report dev_bw (per device, aggregate) and the slowest device as min_dev_bw / min_dev_id.
# PCIE_MIN_DEV_BW_GBPS, when set, is the floor the slowest chip must reach: a chip on a degraded link fails the step.
floor = os.environ.get("PCIE_MIN_DEV_BW_GBPS")
for b in benches:
    if "min_dev_bw" not in b:
        continue
    gbps = b["min_dev_bw"] / 1e9
    print(
        f"PCIE_BW {b['name'].split('/')[0]}: dev_bw={b.get('dev_bw', 0) / 1e9:.2f} GB/s "
        f"min_dev_bw={gbps:.2f} GB/s on device {int(b.get('min_dev_id', -1))} of {int(b.get('num_mmio_devices', 0))}"
    )
    if floor and gbps < float(floor):
        sys.exit(
            f"PCIe bandwidth floor: device {int(b.get('min_dev_id', -1))} moved {gbps:.2f} GB/s, "
            f"below PCIE_MIN_DEV_BW_GBPS={floor}"
        )
PY
}

# aer_total <aer_dev_* file>: its TOTAL_ERR_* count (0 when the file is missing or has no total).
aer_total() {
	awk '/^TOTAL_ERR/ { print $2; found = 1 } END { if (!found) print 0 }' "$1" 2>/dev/null
}

# pcie_links <label>: one PCIE_LINK line per Tenstorrent chip with its current PCIe link width and speed, and one
# PCIE_AER line with the AER totals (correctable / nonfatal / fatal) of the chip and of its root port, all read from
# sysfs (no device open, no root), saved as $LOGDIR/pcie_links_<label>.txt and pcie_aer_<label>.txt. The log gets one
# line with the chip count per width/speed, and a PCIE_KLOG line that counts the AER lines in dmesg when it is readable.
pcie_links() {
	pcie_links_file="$LOGDIR/pcie_links_$1.txt"
	pcie_aer_file="$LOGDIR/pcie_aer_$1.txt"
	: > "$pcie_links_file"
	: > "$pcie_aer_file"
	for pdev in /sys/bus/pci/devices/*
	do
		[ "$(cat "$pdev/vendor" 2>/dev/null)" = "0x1e52" ] || continue
		pw="$(cat "$pdev/current_link_width" 2>/dev/null)"
		ps="$(cat "$pdev/current_link_speed" 2>/dev/null | cut -d' ' -f1)"
		pmw="$(cat "$pdev/max_link_width" 2>/dev/null)"
		pms="$(cat "$pdev/max_link_speed" 2>/dev/null | cut -d' ' -f1)"
		printf '%s\n' "PCIE_LINK bdf=$(basename "$pdev") width=x$pw speed=${ps}GT/s max=x$pmw/${pms}GT/s" >> "$pcie_links_file"
		prp="$(basename "$(readlink -f "$pdev/..")")"
		aline="PCIE_AER $(basename "$pdev") cor=$(aer_total "$pdev/aer_dev_correctable") nonfatal=$(aer_total "$pdev/aer_dev_nonfatal") fatal=$(aer_total "$pdev/aer_dev_fatal") rp=$prp rp_cor=$(aer_total "$pdev/../aer_dev_correctable") rp_nonfatal=$(aer_total "$pdev/../aer_dev_nonfatal") rp_fatal=$(aer_total "$pdev/../aer_dev_fatal")"
		printf '%s\n' "$aline" >> "$pcie_aer_file"
	done
	emit "PCIe link state ($1): $(wc -l < "$pcie_links_file" | tr -d ' ') chips$(cut -d' ' -f3,4 "$pcie_links_file" | sed -e 's/width=//' -e 's| speed=|/|' | sort | uniq -c | awk '{ printf ", %d at %s", $1, $2 }'), tables in $(basename "$pcie_links_file") and $(basename "$pcie_aer_file")"
	if klog="$(dmesg 2>/dev/null)"
	then
		# grep -c exits 1 on a zero count; keep set -e out of it
		kline="PCIE_KLOG klog aer_lines=$(printf '%s\n' "$klog" | grep -c -E 'AER:|PCIe Bus Error' || true)"
	else
		kline="PCIE_KLOG klog aer_lines=unreadable"
		emit "kernel log not readable (dmesg_restrict without sudo): AER from sysfs only"
	fi
	emit "$kline"
	printf '%s\n' "$kline" >> "$pcie_aer_file"
}

# pcie_aer_warn: AER totals that grew since the baseline, on the chip, its root port or in the kernel log. Warning
# only: it is printed and counted but never changes a verdict (the pass/fail rule is still to be agreed, SYS-5767).
pcie_aer_warn() {
	[ -f "$LOGDIR/pcie_aer_baseline.txt" ] || return 0
	grown="$(awk '
		NR == FNR { for (i = 3; i <= NF; i++) { split($i, kv, "="); base[$2, kv[1]] = kv[2] }; next }
		{ for (i = 3; i <= NF; i++) { split($i, kv, "=");
		    if (kv[1] != "rp" && kv[2] ~ /^[0-9]+$/ && (($2, kv[1]) in base) && base[$2, kv[1]] ~ /^[0-9]+$/ && kv[2] + 0 > base[$2, kv[1]] + 0)
		      printf "%s %s %s -> %s\n", $2, kv[1], base[$2, kv[1]], kv[2] } }
	' "$LOGDIR/pcie_aer_baseline.txt" "$pcie_aer_file")"
	if [ -n "$grown" ]
	then
		emit "PCIe AER counters grew since the baseline (WARN only, not a verdict):"
		printf '%s\n' "$grown" | while IFS= read -r gline; do emit "  $gline"; done
		emit "PCIe AER check: WARN"
		pcie_aer_warnings=$((pcie_aer_warnings + 1))
	else
		emit "PCIe AER check: no change"
	fi
}

# pcie_links_check <label>: take the link table now and compare it with the baseline taken after the first reset.
# A chip whose width or speed is below its baseline fails the check (a link that re-trained low after a reset or a
# hang, which no test traffic would notice). Sets last_pcie_link_ok.
pcie_links_check() {
	pcie_links "$1"
	if [ ! -f "$LOGDIR/pcie_links_baseline.txt" ]
	then
		last_pcie_link_ok=1
		return 0
	fi
	degraded="$(awk '
		NR == FNR { split($3, w, "=x"); split($4, s, "="); sub(/GT\/s/, "", s[2]); base_w[$2] = w[2]; base_s[$2] = s[2]; next }
		{ split($3, w, "=x"); split($4, s, "="); sub(/GT\/s/, "", s[2]);
		  if (($2 in base_w) && (w[2] + 0 < base_w[$2] + 0 || s[2] + 0 < base_s[$2] + 0))
		    printf "%s now x%s/%sGT/s (was x%s/%sGT/s)\n", $2, w[2], s[2], base_w[$2], base_s[$2] }
	' "$LOGDIR/pcie_links_baseline.txt" "$pcie_links_file")"
	pcie_aer_warn
	if [ -n "$degraded" ]
	then
		emit "PCIe links degraded since the baseline:"
		printf '%s\n' "$degraded" | while IFS= read -r dline; do emit "  $dline"; done
		emit_status "PCIe link check:" failed
		last_pcie_link_ok=0
		return 1
	fi
	emit_status "PCIe link check:" passed
	last_pcie_link_ok=1
	return 0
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
	step_start_timestamp="$(date +%s)"
	run_logged "$@"
	step_elapsed_s=$(( $(date +%s) - step_start_timestamp ))
	step_elapsed="in $(printf '%d:%02d' $((step_elapsed_s / 60)) $((step_elapsed_s % 60)))"
	if [ "$rc" -ne 0 ]
	then
		failures=$((failures + 1))
		emit_status "$label:" failed "$step_elapsed"
		return 1
	fi
	passes=$((passes + 1))
	emit_status "$label:" passed "$step_elapsed"
	return 0
}

# run_tests: runs one round of every per-iteration test (DIDT, with NOC integrity, runs once after all iterations).
# Sets last_eth_ok, last_dram_ok, last_dram_act_ok, last_retention_ok, last_pcie_read_ok, last_pcie_write_ok (1=pass, 0=fail).
# Returns 1 if any test failed, 0 otherwise.
run_tests() {
	failures=0
	passes=0

	# -q keeps the gtest output off the console; -f / -l keep all of it in a file per iteration.
	run_test 'Ethernet tests' $PYTHON tests/tt_metal/tt_metal/deployment/eth/test_runner.py -q -f "$LOGDIR/eth_gtest_iteration$iteration.log" &&
		last_eth_ok=1 || last_eth_ok=0

	run_test 'DRAM tests' $PYTHON tests/tt_metal/tt_metal/deployment/dram/test_runner.py -q -l "$LOGDIR/dram_gtest_iteration$iteration.log" &&
		last_dram_ok=1 || last_dram_ok=0

	# Boot-dependent fault: run every iteration. TT_LOGGER_LEVEL / LOGURU_LEVEL keep the UMD topology and ttnn config
	# dumps that every pytest start prints out of the log; the tests report at INFO and above.
	run_test 'DRAM ACT test' env STRESS_OUT_DIR="$LOGDIR" TT_LOGGER_LEVEL=warn LOGURU_LEVEL=INFO $PYTHON -m pytest tests/dram/test_dram_act_patterns.py::test_dram_act_c3_screen -s -q -p no:randomly &&
		last_dram_act_ok=1 || last_dram_act_ok=0

	# The DRAM tests read each chunk straight back; this one writes nearly all of DRAM, then reads it 2, 4 and 6 s later.
	# Without --skip-reset every iteration starts from a reset, so each run sees a fresh GDDR training.
	run_test 'DRAM retention test' env RETENTION_OUT_DIR="$LOGDIR/dram_retention" PYTHONUNBUFFERED=1 TT_LOGGER_LEVEL=warn LOGURU_LEVEL=INFO \
		$PYTHON -m pytest tests/dram/test_dram_retention.py::test_gddr_retention -s &&
		last_retention_ok=1 || last_retention_ok=0

	# Every MMIO chip reads/writes the host at once; fails if any chip moves no data.
	run_test 'PCIe read test' run_benchmark ./build/tools/mem_bench --full --benchmark_filter='All MMIO Devices Reading Host/size:1073741824/page_size:32768/readers:1/writers:0/iterations:5/manual_time' &&
		last_pcie_read_ok=1 || last_pcie_read_ok=0

	run_test 'PCIe write test' run_benchmark ./build/tools/mem_bench --full --benchmark_filter='All MMIO Devices Writing Host/size:1073741824/page_size:32768/readers:0/writers:1/iterations:5/manual_time' &&
		last_pcie_write_ok=1 || last_pcie_write_ok=0

	# Link width/speed of every chip against the baseline taken after the first reset.
	emit_section 'PCIe link check'
	if pcie_links_check "iteration$iteration"
	then
		passes=$((passes + 1))
	else
		failures=$((failures + 1))
	fi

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
emit "$(printf '%-12s %s' 'Tests:' 'Ethernet, DRAM, DRAM ACT, PCIe read, PCIe write (per iteration), DIDT with NOC integrity (once, after all iterations)')"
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
pcie_link_pass=0
pcie_aer_warnings=0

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
	if [ "$reset_ok" -eq 1 ] && [ ! -f "$LOGDIR/pcie_links_baseline.txt" ]
	then
		# The links as they trained after the first reset: every later table is compared with this one.
		pcie_links baseline
	fi
	if [ "$reset_ok" -eq 0 ]
	then
		last_eth_ok=0
		last_dram_ok=0
		last_dram_act_ok=0
		last_retention_ok=0
		last_pcie_read_ok=0
		last_pcie_write_ok=0
		last_pcie_link_ok=0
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
	pcie_link_pass=$((pcie_link_pass + last_pcie_link_ok))
	if [ "$CONTINUE_ON_FAILURE" -eq 0 ] && [ "$iteration_failures" -gt 0 ]
	then
		emit "Stopping: iteration $iteration failed."
		break
	fi
done

failures=0
passes=0

# DIDT runs once, regardless of whether anything above failed: the install config's steps, NOC integrity included. The
# runner resets before each of its own attempts and exits non-zero on any FAIL, HANG, skipped or uncollected test; its
# status.json names the failing chips and holds each fallback's result (vf_sweep: points and per-chip verdicts).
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

# The links once more after DIDT and its resets: a chip that hung can come back on a worse link.
emit_section 'PCIe link check (after DIDT)'
if pcie_links_check "after_didt"; then didt_link_ok=1; else didt_link_ok=0; fi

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
emit "$(printf '%-20s %s' 'PCIe link check:' "$pcie_link_pass/$iterations_run iterations passed, after DIDT $([ "$didt_link_ok" -eq 1 ] && echo passed || echo failed)")"
emit "$(printf '%-20s %s' 'PCIe AER (WARN):' "$([ "$pcie_aer_warnings" -eq 0 ] && echo 'no counter grew' || echo "counters grew in $pcie_aer_warnings check(s), see PCIE_AER lines")")"
emit "$(printf '%-20s %s' 'DIDT tests:'      "$([ "$didt_ok" -eq 1 ] && echo passed || echo failed)")"
# One line per NOC integrity step from the DIDT runner's status.json: its result, failing chips and fallbacks.
noc_status="$($PYTHON - "$LOGDIR/didt" << 'PY'
import json, sys
from pathlib import Path

runs = sorted(Path(sys.argv[1]).glob("*/status.json"), key=lambda p: p.stat().st_mtime)
if not runs:
    print("  no DIDT status.json")
    sys.exit()
for s in json.loads(runs[-1].read_text()).get("steps", []):
    if not s["key"].startswith("nd:noc-integrity"):
        continue
    devs = ", ".join(str(d["dev"]) for d in s.get("devices", []) if "dev" in d)
    print(f"  {s['key']}: {s['status']}" + (f" on chips {devs}" if devs else "") + f" ({s.get('reason', '')})")
    for f in s.get("fallbacks", []):  # one per failing chip (vf_sweep: its result over all points)
        chip = f.get("target", {}).get("dev")
        who = f" chip {chip}" if chip is not None else ""
        print(f"    {f['name']}{who}: {f.get('status', '')} {f.get('reason', '')}".rstrip())
PY
)"
emit "NOC integrity (DIDT runner steps):"
printf '%s\n' "$noc_status" | while IFS= read -r line
do
	emit "$line"
done
emit "$RULE_LIGHT"
overall_ok=1
if [ "$iteration_failures" -gt 0 ] || [ "$didt_ok" -eq 0 ] || [ "$didt_link_ok" -eq 0 ]
then
	overall_ok=0
	emit_bold "$(printf '%-20s %s' 'Overall:' "$((iterations_run - iteration_failures))/$iterations_run iterations passed, DIDT (with NOC integrity) $([ "$didt_ok" -eq 1 ] && echo passed || echo failed), PCIe links after DIDT $([ "$didt_link_ok" -eq 1 ] && echo passed || echo failed)")"
else
	emit_bold "$(printf '%-20s %s' 'Overall:' "All $iterations_run iterations passed, DIDT (with NOC integrity) passed")"
fi
emit "$RULE_HEAVY"

# One row per chip over every step (summarize.py next to this script), printed and saved as $LOGDIR/summary.json.
# The table is a readout of the log and result files above; it never changes the verdict.
emit_section 'Per-chip summary'
if [ -n "$PYTHON" ] && [ -f "$(dirname "$0")/summarize.py" ]
then
	$PYTHON "$(dirname "$0")/summarize.py" "$LOGDIR" 2>&1 | while IFS= read -r sline; do emit "$sline"; done
else
	emit "summarize.py not found next to $0; no per-chip summary"
fi

[ "$overall_ok" -eq 1 ] || exit 1
