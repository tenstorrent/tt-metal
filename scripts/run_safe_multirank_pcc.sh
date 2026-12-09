#!/bin/bash
# run_safe_multirank_pcc.sh - run_multirank_pcc.sh on a shared single-Galaxy dev host
#
# CI's prefill legs get an exclusive host that setup-multihost-job resets before the job, so the launcher
# (models/demos/common/prefill/runners/ci/run_multirank_pcc.sh) takes no lock and resets nothing. On a host
# shared with other agents, this wrapper adds scripts/run_safe_pytest.sh's protocol around one launch:
#   - holds the same device lock (/tmp/tt-device.lock) for the whole launch;
#   - marks the device dirty (/tmp/tt-device.dirty) before it, and clears the flag only when the launcher exits 0.
#     A failed PCC or perf gate leaves the flag set though the device is clean: the next holder pays one extra reset;
#   - resets the board (tt-smi -r) under the lock before every launch, whatever the flag says: after a 4x4
#     tray-half job since the last reset, whole-Galaxy tt-run discovery aborts (unordered_map::at), and a
#     launch straight after a reset discovers the Galaxy.
# Without TTRUN_DIR, tt-run discovery gets a one-line hostfile naming this host under $PREFILL_SUMMARIES/ttop.
#
# Usage: PREFILL_SUMMARIES=<out dir> scripts/run_safe_multirank_pcc.sh <run_multirank_pcc.sh args>
#   e.g. PREFILL_SUMMARIES=/tmp/ml4/prefill_summaries scripts/run_safe_multirank_pcc.sh mistral_large_4 sc1_4x4
#
# Exit codes: the launcher's own, or 3 when no launch ran (bad arguments, failed reset).

set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LAUNCHER="${REPO_DIR}/models/demos/common/prefill/runners/ci/run_multirank_pcc.sh"
LOCK_FILE="/tmp/tt-device.lock"  # scripts/run_safe_pytest.sh's
DIRTY_FLAG="/tmp/tt-device.dirty"  # scripts/run_safe_pytest.sh's
stamp() { echo "[$(date -u +%FT%TZ)] SAFE_MULTIRANK: $*"; }

[[ $# -ge 1 ]] || { echo "usage: PREFILL_SUMMARIES=<out dir> $0 <run_multirank_pcc.sh args>" >&2; exit 3; }
[[ -n "${PREFILL_SUMMARIES:-}" ]] || { echo "PREFILL_SUMMARIES must be set (the launcher's output root)" >&2; exit 3; }
export TT_METAL_HOME="${TT_METAL_HOME:-${REPO_DIR}}"
if [[ -z "${TTRUN_DIR:-}" ]]; then
    export TTRUN_DIR="${PREFILL_SUMMARIES}/ttop"
    mkdir -p "${TTRUN_DIR}"
    hostname > "${TTRUN_DIR}/hostfile"
fi

exec 9>"${LOCK_FILE}"
stamp "waiting for the device lock"
flock 9
stamp "device lock held; rev $(git -C "${TT_METAL_HOME}" rev-parse --short HEAD)"
# Set before the reset, so a wrapper killed mid-reset leaves the half-reset board flagged.
touch "${DIRTY_FLAG}"
stamp "resetting the board before a whole-Galaxy launch (tt-smi -r)"
tt-smi -r || { stamp "device reset (tt-smi -r) failed; leaving it marked dirty"; exit 3; }
stamp "device reset complete; launching run_multirank_pcc.sh $*"

bash "${LAUNCHER}" "$@"
RC=$?
stamp "launcher exit ${RC}"
if [[ ${RC} -eq 0 ]]; then
    rm -f "${DIRTY_FLAG}"
    stamp "device flag cleared"
else
    stamp "device stays marked dirty for the next holder's reset"
fi
exit "${RC}"
