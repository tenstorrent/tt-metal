#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
#
# Run one test group of tests/pipeline_reorg on emule: the group's own `cmd`, with the
# environment that makes tt-metal open an emulated board instead of a device.
# Results land in $RESULTS_DIR as JUnit XML (pytest through PYTEST_ADDOPTS, gtest
# through GTEST_OUTPUT), plus exit.json. The full output goes to $RESULTS_DIR/output.log,
# not to the job log: it quotes tt-emule-blaze sources (compiler errors), and job logs
# of this repository are public. check_results.py reads the XML.
#
# Env: TT_METAL_DIR, BUILD_DIR, TT_EMULE_DIR, ARCH (blackhole|wormhole), CMD,
#      DISPATCH_MODE (sd|fd|empty), MESH_DEVICE, CLUSTER_DESC (umd:<f>|emule:<f>),
#      LIMIT_MIN, RESULTS_DIR
set -uo pipefail

: "${TT_METAL_DIR:?}" "${BUILD_DIR:?}" "${TT_EMULE_DIR:?}" "${ARCH:?}" "${CMD:?}"
: "${MESH_DEVICE:?}" "${CLUSTER_DESC:?}" "${LIMIT_MIN:?}" "${RESULTS_DIR:?}"

mkdir -p "$RESULTS_DIR/gtest"
case "$CLUSTER_DESC" in
    umd:*) desc="$TT_METAL_DIR/tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/${CLUSTER_DESC#umd:}" ;;
    emule:*) desc="$TT_EMULE_DIR/cluster_descriptors/${CLUSTER_DESC#emule:}" ;;
    *) echo "::error::bad CLUSTER_DESC $CLUSTER_DESC"; exit 2 ;;
esac
[ -f "$desc" ] || { echo "::error::cluster descriptor not found: $desc"; exit 2; }

export TT_METAL_EMULE_MODE=1
# Fast dispatch unless the test group runs in slow dispatch on silicon too.
if [ "${DISPATCH_MODE:-}" = sd ]; then export TT_METAL_SLOW_DISPATCH_MODE=1; else unset TT_METAL_SLOW_DISPATCH_MODE; fi
export ARCH_NAME=$([ "$ARCH" = blackhole ] && echo blackhole || echo wormhole_b0)
export MESH_DEVICE
export TT_METAL_MOCK_CLUSTER_DESC_PATH="$desc"
export TT_METAL_HOME="$TT_METAL_DIR" TT_METAL_RUNTIME_ROOT="$TT_METAL_DIR"
export PYTHONPATH="$TT_METAL_DIR/ttnn:$TT_METAL_DIR/tools:$BUILD_DIR/lib:$TT_METAL_DIR${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$BUILD_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# CI=true makes tt-metal's conftest.py stamp each pytest invocation's XML name, so a
# cmd that runs pytest several times keeps every report. gtest picks a fresh name too.
export CI=true
export PYTEST_ADDOPTS="${PYTEST_ADDOPTS:+$PYTEST_ADDOPTS }--junitxml=$RESULTS_DIR/pytest.xml"
export GTEST_OUTPUT="xml:$RESULTS_DIR/gtest/"

echo "running on emule ($ARCH, $MESH_DEVICE, dispatch ${DISPATCH_MODE:-fd}), limit ${LIMIT_MIN} min"
start=$(date +%s)
cd "$TT_METAL_DIR"
# SIGINT first: pytest then still writes the XML of the tests it finished.
timeout --signal=INT --kill-after=120 "${LIMIT_MIN}m" bash -c "$CMD" > "$RESULTS_DIR/output.log" 2>&1
rc=$?
secs=$(( $(date +%s) - start ))
timed_out=false
case $rc in 124 | 137) timed_out=true ;; esac
printf '{"exit_code": %d, "timed_out": %s, "seconds": %d, "limit_min": %d}\n' "$rc" "$timed_out" "$secs" "$LIMIT_MIN" > "$RESULTS_DIR/exit.json"
echo "exit code $rc after ${secs}s (timed out: $timed_out)"
exit 0
