#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# A test on a 4x4 [RING,RING] stage split over two cabled Galaxies (a seam stage of the SC4 [RING,RING] carve: host
# rank 0 drives rows 0-1, rank 1 rows 2-3), one process per host through tt-run. tt-run solves the descriptor against
# the live cabling, so the two hosts must be neighbours in the pod's cabling ring; with more hosts given, the pairs
# (h0,h1), (h1,h2), ... are tried in turn until one maps.
#
#   run_seam_4x4.sh [--hosts h0,h1[,...]] [--] [test path and pytest args]
#
# Hosts default to the tt-run hostfile (${TTRUN_DIR:-/etc/ttop}/hostfile); the test defaults to the op's Galaxy 4x4
# test. SEAM_ENV ("NAME=value ...") is exported in every rank. Rank logs go to
# ${SEAM_LOGS:-$TT_METAL_HOME/generated/seam_4x4}/<pair>/.
set -uo pipefail
: "${TT_METAL_HOME:?}"
cd "${TT_METAL_HOME}"

HOSTS=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --hosts) HOSTS=$2; shift 2 ;;
        --) shift; break ;;
        *) break ;;
    esac
done
[[ -n ${HOSTS} ]] || HOSTS=$(awk 'NF && $1 !~ /^#/ {printf "%s,", $1}' "${TTRUN_DIR:-/etc/ttop}/hostfile" | sed 's/,$//')
IFS=, read -r -a HOST_LIST <<< "${HOSTS}"
[[ ${#HOST_LIST[@]} -ge 2 ]] || { echo "run_seam_4x4: need at least two hosts, got '${HOSTS}'" >&2; exit 2; }
ARGS=("$@")
[[ ${#ARGS[@]} -gt 0 ]] || ARGS=(tests/ttnn/unit_tests/operations/experimental/all_to_all_matmul/galaxy/test_all_to_all_matmul_galaxy_4x4_bh.py -v)
MGD=${TT_METAL_HOME}/models/demos/common/prefill/runners/topology_configuration/ci/sc2_4x4_rr_seam_mgd.textproto
LOGS=${SEAM_LOGS:-${TT_METAL_HOME}/generated/seam_4x4}
TCP=${SEAM_TCP_INTERFACE:-ens5f0np0}
printf -v CMD '%q ' "${ARGS[@]}"

run_pair() {  # a b
    local out="${LOGS}/$1-$2"
    rm -rf "${out}"; mkdir -p "${out}/cwd"
    echo "===== seam 4x4 on $1,$2: ${CMD}"
    (cd "${out}/cwd" && python3 "${TT_METAL_HOME}/ttnn/ttnn/distributed/ttrun.py" --skip-executable-check \
        --tcp-interface "${TCP}" --force-rediscovery --mesh-graph-descriptor "${MGD}" --hosts "$1,$2" \
        --mpi-args "--bind-to none --tag-output --allow-run-as-root --wdir ${TT_METAL_HOME} --output-filename ${out}/r -x PATH -x LD_LIBRARY_PATH" \
        bash -lc "cd '${TT_METAL_HOME}'; export PYTHONPATH='${TT_METAL_HOME}' PYTHONUNBUFFERED=1 ${SEAM_ENV:-}; python3 -m pytest ${CMD}") \
        > "${out}/ttrun.log" 2>&1
    local rc=$?
    echo "===== seam 4x4 on $1,$2: rc=${rc} (rank logs ${out})"
    tail -n 30 "${out}/ttrun.log" | cut -c1-300
    return ${rc}
}

n=${#HOST_LIST[@]}
for ((i = 0; i < (n == 2 ? 1 : n); i++)); do
    a=${HOST_LIST[$i]} b=${HOST_LIST[$(((i + 1) % n))]}
    run_pair "$a" "$b" && exit 0
    rc=$?
    # Only a pair the descriptor cannot map onto is worth retrying on the next pair; a test failure is final.
    grep -qiE 'no valid|could not|failed to map|mapping|topology' "${LOGS}/$a-$b/ttrun.log" || exit ${rc}
done
exit 1
