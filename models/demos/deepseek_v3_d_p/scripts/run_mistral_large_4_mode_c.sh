#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Mistral Large 4 in Mode C on one Blackhole Galaxy: the prefill runner under tt-run discovery on the 2x4x4
# intragalaxy descriptor (two 4x4 tray-half stages, 36 layers each by compute_layer_split) with the model's one
# manifest, mistral_large_4_4x4.json, and no layout overrides (no PREFILL_SP_AXIS, PREFILL_PP_LAYER_COUNTS, window or
# chunk); then mistral_large_4_mode_c_prompt.py pushes the prompt, reads every layer's KVPE rows through the runner's
# KV chunk table, compares them with a Mode R record and shuts the runner down.
#
# usage: run_mistral_large_4_mode_c.sh <out dir> [<Mode R record>]
#   Needs TT_MISTRAL_LARGE_4_PREFILL_TTNN_CACHE (the prepared cache root, read through symlinks) and the whole Galaxy: it holds the host's
#   device lock (/tmp/tt-device.lock, scripts/run_safe_pytest.sh's) from start to shutdown.
#   MODE_C_GENERATE=<n>: also generate n tokens by repeated prefill (the runner's last stage writes its hidden rows to
#   <out dir>/last_hidden, PREFILL_LAST_HIDDEN_DIR; the client applies the host tail) and pass only if they hold "Paris".
# Exits 0 only when the client passed and tt-run exited 0 after SHUTDOWN: a failing client keeps its code, and an
# unclean runner (non-zero tt-run, or no exit within the 300 s drain) after a passing client exits 4.
set -euo pipefail

OUT="$(realpath -m "${1:?usage: run_mistral_large_4_mode_c.sh <out dir> [<Mode R record>]}")"
MODE_R="${2:+$(realpath "$2")}"
: "${TT_METAL_HOME:?TT_METAL_HOME must be set}"
: "${TT_MISTRAL_LARGE_4_PREFILL_TTNN_CACHE:?set it to the prepared Mistral Large 4 cache root}"
PY="${PYTHON:-${TT_METAL_HOME}/python_env/bin/python}"
MGD="${TT_METAL_HOME}/models/demos/common/prefill/runners/topology_configuration/pipeline_prefill_intragalaxy_2x4x4_sp1_mgd.textproto"
MANIFEST="${TT_METAL_HOME}/models/demos/deepseek_v3_d_p/tt/runners/manifests/mistral_large_4_4x4.json"
TCP_INTERFACE="${PREFILL_TCP_INTERFACE:-ens5f0np0}"
SERVICE_ID="ml4-mode-c-$$"
TABLE="${OUT}/kv_chunk_table.pb"
GENERATE="${MODE_C_GENERATE:-0}"
HIDDEN_DIR=""
if [ "${GENERATE}" != 0 ]; then
  HIDDEN_DIR="${OUT}/last_hidden"
  # Emptied first: the client waits for forward_<k>.pt, so a file left by an earlier run in this out dir would be
  # read as this run's hidden row.
  rm -rf "${HIDDEN_DIR}"
  mkdir -p "${HIDDEN_DIR}"
fi
mkdir -p "${OUT}/ranks" "${OUT}/ttrun-cwd"
stamp() { echo "[$(date -u +%FT%TZ)] $*"; }

# The runner reads weights from $PREFILL_TTNN_CACHE/mistral_large_4_bh_16dev/4x4 (MLAAdapter.weight_cache_path; each
# rank sees its 16 chips). Serve it the prepared cache as per-file symlinks in a private root, so whatever start-up
# writes lands under $OUT, never in the shared cache; the files a run wrote are listed after it.
REAL_CACHE="${TT_MISTRAL_LARGE_4_PREFILL_TTNN_CACHE}/mistral_large_4_bh_16dev/4x4"
[ -n "$(ls -A "${REAL_CACHE}" 2>/dev/null)" ] || { stamp "no prepared cache at ${REAL_CACHE}"; exit 1; }
LINKED_CACHE="${OUT}/ttnn-cache"
mkdir -p "${LINKED_CACHE}/mistral_large_4_bh_16dev/4x4"
find "${REAL_CACHE}" -maxdepth 1 -type f -exec ln -sf -t "${LINKED_CACHE}/mistral_large_4_bh_16dev/4x4" {} +
written_to_cache() { find "${LINKED_CACHE}" -type f | sed "s|^${LINKED_CACHE}/||"; }

exec 9>/tmp/tt-device.lock
stamp "waiting for the device lock"
flock 9
stamp "device lock held; rev $(git -C "${TT_METAL_HOME}" rev-parse --short HEAD) dirty: [$(git -C "${TT_METAL_HOME}" status --short | tr '\n' ' ')]"

# Reset under the lock before every launch, whatever /tmp/tt-device.dirty says: after a 4x4 tray-half job since the
# last reset, whole-Galaxy discovery (tt-run's generate_rank_bindings, and run_cluster_validation alike) aborts with
# unordered_map::at (Mode C runs 5 and 7, after other agents' 4x4 jobs), while a run straight after a reset discovers
# the Galaxy (run 6). The flag keeps scripts/run_safe_pytest.sh's protocol for the next holder: set before launch,
# cleared only when both ranks exited 0 after SHUTDOWN. It is set before the ~80 s reset, so a driver killed mid-reset
# leaves the half-reset board flagged.
DIRTY_FLAG=/tmp/tt-device.dirty
touch "${DIRTY_FLAG}"
stamp "resetting the board before a whole-Galaxy run (tt-smi -r)"
tt-smi -r || { stamp "device reset (tt-smi -r) failed; leaving it marked dirty"; exit 3; }
stamp "device reset complete"

# tt-run forwards only TT_* and a few other prefixes to the ranks: every PREFILL_* goes in the rank command.
cd "${OUT}/ttrun-cwd"
setsid "${PY}" "${TT_METAL_HOME}/ttnn/ttnn/distributed/ttrun.py" \
  --skip-executable-check \
  --tcp-interface "${TCP_INTERFACE}" \
  --force-rediscovery --mesh-graph-descriptor "${MGD}" --hosts "$(hostname)" \
  --mpi-args "--bind-to none --tag-output --wdir ${TT_METAL_HOME} --output-filename ${OUT}/ranks/runner -x PATH -x LD_LIBRARY_PATH" \
  bash -c "cd '${TT_METAL_HOME}'; \
    export PYTHONPATH='${TT_METAL_HOME}'; \
    export PYTHONUNBUFFERED=1; \
    export HF_HUB_OFFLINE=1; \
    export TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=0; \
    export PREFILL_MANIFEST='${MANIFEST}'; \
    export PREFILL_TTNN_CACHE='${LINKED_CACHE}'; \
    export PREFILL_H2D_SERVICE_ID='${SERVICE_ID}'; \
    export PREFILL_ENABLE_MIGRATION=0; \
    export PREFILL_MIGRATION_TABLE_PATH='${TABLE}'; \
    export PREFILL_MIGRATION_DEVICE_MAP_PATH='${OUT}/device_map.json'; \
    export LOGURU_LEVEL=INFO; \
    export PREFILL_LAST_HIDDEN_DIR='${HIDDEN_DIR}'; \
    exec '${PY}' -m models.demos.common.prefill.runners.prefill_runner" > "${OUT}/ttrun.log" 2>&1 &
RUNNER_PID=$!
cd "${TT_METAL_HOME}"
stop_runner() {
  kill -0 "${RUNNER_PID}" 2>/dev/null || return 0
  stamp "stopping the runner"
  kill -- "-${RUNNER_PID}" 2>/dev/null || true
  timeout 60 tail --pid="${RUNNER_PID}" -f /dev/null || kill -KILL -- "-${RUNNER_PID}" 2>/dev/null || true
}
trap stop_runner EXIT

# Bring-up, weight load, compile and trace capture of 36 layers a rank, then the table.
WAIT_SECS="${MODE_C_TABLE_WAIT_SECS:-3600}"
for ((t = 0; t < WAIT_SECS; t += 30)); do
  [ -f "${TABLE}" ] && break
  kill -0 "${RUNNER_PID}" 2>/dev/null || {
    stamp "the runner exited before publishing its KV table; files it wrote to its cache: [$(written_to_cache | tr '\n' ' ')]"
    exit 1
  }
  stamp "runner starting ($(cat "${OUT}/ttrun.log" 2>/dev/null | wc -l) rank log lines)"
  sleep 30
done
[ -f "${TABLE}" ] || { stamp "no KV table within ${WAIT_SECS}s"; exit 1; }
stamp "KV table published: ${TABLE}"

set +e
PYTHONPATH="${TT_METAL_HOME}" PREFILL_H2D_SERVICE_ID="${SERVICE_ID}" PREFILL_MIGRATION_TABLE_PATH="${TABLE}" \
  PREFILL_MIGRATION_DEVICE_MAP_PATH="${OUT}/device_map.json" HF_HUB_OFFLINE=1 \
  "${PY}" "${TT_METAL_HOME}/models/demos/deepseek_v3_d_p/scripts/mistral_large_4_mode_c_prompt.py" \
  --out "${OUT}/mode_c_kvpe.pt" ${MODE_R:+--mode-r "${MODE_R}"} \
  ${HIDDEN_DIR:+--generate "${GENERATE}" --hidden-dir "${HIDDEN_DIR}"} 2>&1 | tee "${OUT}/client.log"
RC=${PIPESTATUS[0]}
set -e
stamp "client exit ${RC}; waiting for the runner to drain"
RUNNER_RC=drain-timeout
if timeout 300 tail --pid="${RUNNER_PID}" -f /dev/null; then
  wait "${RUNNER_PID}" && RUNNER_RC=0 || RUNNER_RC=$?
fi
stamp "runner (tt-run) exit ${RUNNER_RC}"
if [ "${RUNNER_RC}" = 0 ]; then
  rm -f "${DIRTY_FLAG}"
else
  stamp "the runner did not exit cleanly: the device stays marked dirty for the next run's reset"
fi
stamp "files the run wrote to its cache: [$(written_to_cache | tr '\n' ' ')]"
stamp "done (client ${RC}, runner ${RUNNER_RC})"
# A run passes only when the client passed and both ranks exited 0 after SHUTDOWN; a client failure keeps its code.
[ "${RC}" = 0 ] && [ "${RUNNER_RC}" != 0 ] && exit 4
exit "${RC}"
