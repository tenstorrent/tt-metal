#!/bin/bash
# Helpers for the packed SC4 fabric CI entries in
# tests/pipeline_reorg/fabric_multihost_exabox_tests.yaml.
#
# A pack is one CI job that runs several tests one after another on the same quad. Each test is
# a shell function passed to run_section, which runs it in a subshell with errexit + pipefail,
# records a failure and moves on, so one broken test does not hide the ones after it.
# finish_sections prints a summary and fails the job if any section failed.
#
# Each section has its own deadline (--timeout MINUTES), so a hang in one section does not use up
# the pack's CI timeout and skip the sections after it. ttrun_fabric passes the time left, minus
# FABRIC_STOP_RESERVE_S, to tt-run's --job-timeout, which stops the MPI job on every host (SIGTERM
# to every rank, then up to TT_RUN_STOP_GRACE_S before forcing it, exit 241). The reserve keeps
# that stop inside the deadline, so the pack timeout can be the plain sum of its sections'
# deadlines. The section then fails and the pack moves on.
# A section that launches tt-run some other way must bound its own launches.
#
# Usage (sourced, from /home/user/tt-metal):
#   source tests/scripts/multihost/fabric_exabox_sections.sh
#   my_test() { ttrun_fabric "$MGD" "$BIN" --test_config "$CFG"; }
#   run_section --timeout 15 "My test" my_test
#   finish_sections
#
# Expects the job env from fabric-multihost-exabox-impl.yaml: TT_METAL_HOME, TTRUN_PY,
# TTRUN_CWD, PIPELINE_DIR.

FABRIC_SECTION_RESULTS=()
FABRIC_SECTION_FAILED=0

# The ranks' time to exit after a deadline stop, before tt-run forces the job (tt-run's default is
# 120 s), and the part of a section's deadline kept back for that stop: the grace, tt-run's 10 s
# SIGKILL wait, and slack for the launcher to exit. Set only on ttrun_fabric's tt-run, not exported:
# run_teardown_multihost_tests.sh picks its own default.
FABRIC_STOP_GRACE_S=60
FABRIC_STOP_RESERVE_S=$((FABRIC_STOP_GRACE_S + 30))

# run_section --timeout MINUTES NAME FUNC [ARGS...]
run_section() {
    if [[ $1 != --timeout || ! $2 =~ ^[1-9][0-9]*$ ]]; then
        echo "::error::usage: run_section --timeout MINUTES NAME FUNC [ARGS...]"
        return 1
    fi
    local timeout_min=$2
    shift 2
    local name=$1
    shift
    local rc start=$SECONDS errexit_was_on=0
    [[ $- == *e* ]] && errexit_was_on=1

    echo "::group::${name}"
    echo "=== ${name} (deadline ${timeout_min} min) ==="
    # The subshell is not in a conditional context, so set -e inside it is honoured.
    set +e
    (
        set -eo pipefail
        FABRIC_SECTION_DEADLINE=$((SECONDS + timeout_min * 60))
        cd "${TT_METAL_HOME}"
        "$@"
    )
    rc=$?
    ((errexit_was_on)) && set -e
    echo "::endgroup::"

    local elapsed=$((SECONDS - start))
    if ((rc == 0)); then
        echo "PASS (${elapsed}s): ${name}"
        FABRIC_SECTION_RESULTS+=("PASS  ${elapsed}s  ${name}")
    else
        echo "::error::FAILED (rc=${rc}, ${elapsed}s): ${name}"
        FABRIC_SECTION_RESULTS+=("FAIL  ${elapsed}s  ${name} (rc=${rc})")
        FABRIC_SECTION_FAILED=1
    fi
    return 0
}

# finish_sections: print the summary; non-zero if any section failed.
finish_sections() {
    echo "=== Pack summary ==="
    printf '  %s\n' "${FABRIC_SECTION_RESULTS[@]}"
    return "${FABRIC_SECTION_FAILED}"
}

# require_file PATH...: fail if any path is missing.
require_file() {
    local f
    for f in "$@"; do
        test -e "$f" || {
            echo "ERROR: missing $f"
            return 1
        }
    done
}

# ttrun_fabric MGD BINARY [BINARY ARGS...]
# Launches BINARY across every host in /etc/ttop/hostfile through tt-run with the given mesh
# graph descriptor. Rank logs go to ${PIPELINE_DIR}/ranklogs. Inside run_section the job is stopped
# at the section's deadline.
ttrun_fabric() {
    local mgd=$1 bin=$2
    shift 2
    local timeout_args=()
    if [[ -n ${FABRIC_SECTION_DEADLINE:-} ]]; then
        local left=$((FABRIC_SECTION_DEADLINE - SECONDS - FABRIC_STOP_RESERVE_S))
        if ((left <= 0)); then
            echo "::error::section deadline reached before launching ${bin##*/}"
            return 124
        fi
        timeout_args=(--job-timeout "${left}")
    fi
    require_file "${TTRUN_PY}" "${mgd}"
    test -x "${bin}" || {
        echo "ERROR: missing ${bin}"
        return 1
    }

    local hosts
    hosts=$(awk 'NF {printf "%s,", $1}' /etc/ttop/hostfile | sed 's/,$//')
    mkdir -p "${PIPELINE_DIR}/ranklogs" "${TTRUN_CWD}"

    (
        cd "${TTRUN_CWD}"
        TT_RUN_STOP_GRACE_S=${FABRIC_STOP_GRACE_S} python3 "${TTRUN_PY}" \
            --skip-executable-check \
            "${timeout_args[@]}" \
            --tcp-interface ens5f0np0 \
            --mesh-graph-descriptor "${mgd}" \
            --hosts "${hosts}" \
            --mpi-args "--bind-to none --tag-output --wdir ${TT_METAL_HOME} --output-filename ${PIPELINE_DIR}/ranklogs" \
            "${bin}" \
            "$@"
    )
}
