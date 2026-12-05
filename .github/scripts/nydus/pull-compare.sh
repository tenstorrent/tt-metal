#!/usr/bin/env bash
# Measure a standard (OCI, overlayfs) pull+run against a Nydus lazy pull+run of
# the same image, using the private containerd from snapshotter-up.sh. Optionally
# also time a plain `docker pull` as the baseline for what `container:` jobs do.
#
# Usage: pull-compare.sh <standard-ref> <nydus-ref> <smoke-command>
#   smoke-command runs as `bash -lc <cmd>` inside each container; it is what
#   forces Nydus to fetch file data on demand, so make it representative.
#
# Environment:
#   NYDUS_NERDCTL       wrapper from snapshotter-up.sh (required)
#   NYDUS_ROOT          state root from snapshotter-up.sh (default /var/lib/nydus-ci)
#   NYDUS_BIN_DIR       bin dir (for nydusctl metrics; optional)
#   DOCKER_BASELINE     "true" to also time `docker pull <standard-ref>` (default true)
#   NERDCTL_RUN_ARGS    extra arguments passed to `nerdctl run` (e.g. -v, -w, -e)
#   RESULTS_JSON        where to write the results (default ./nydus-pull-results.json)
#   RESULT_LABEL        free-form label for the summary (e.g. image name / source)
#
# Bytes are measured as the rx_bytes delta of the default-route interface. It is
# host-wide, so anything else downloading at the same time inflates it; on a
# dedicated/ephemeral runner it is a good proxy. "on-disk" is allocated disk
# blocks (not apparent size, because nydusd pre-sizes sparse blobcache files)
# across the content store + snapshotter/cache directories.

set -euo pipefail

STD_REF="${1:?usage: pull-compare.sh <standard-ref> <nydus-ref> <smoke-command>}"
NYDUS_REF="${2:?usage: pull-compare.sh <standard-ref> <nydus-ref> <smoke-command>}"
SMOKE_CMD="${3:?usage: pull-compare.sh <standard-ref> <nydus-ref> <smoke-command>}"
NERDCTL="${NYDUS_NERDCTL:?NYDUS_NERDCTL not set; run snapshotter-up.sh first}"
ROOT="${NYDUS_ROOT:-/var/lib/nydus-ci}"
DOCKER_BASELINE="${DOCKER_BASELINE:-true}"
RESULTS_JSON="${RESULTS_JSON:-$PWD/nydus-pull-results.json}"
LABEL="${RESULT_LABEL:-}"

# Default-route interface from /proc (no iproute2 dependency).
IFACE=$(awk '$2 == "00000000" { print $1; exit }' /proc/net/route 2> /dev/null || true)
if [ -z "$IFACE" ] || [ ! -r "/sys/class/net/${IFACE}/statistics/rx_bytes" ]; then
  echo "::warning::Could not determine the default network interface; byte counts will be 0"
  IFACE=""
fi
echo "Measuring rx bytes on interface: ${IFACE:-<none>}"

rx_bytes() {
  if [ -n "$IFACE" ]; then cat "/sys/class/net/${IFACE}/statistics/rx_bytes"; else echo 0; fi
}
now_ms() { date +%s%3N; }
# Allocated disk blocks (not --apparent-size: nydus blobcache uses sparse files),
# staying on one filesystem (-x) so mounted FUSE RAFS trees are not traversed.
dir_bytes() { sudo du -sx --block-size=1 "$@" 2> /dev/null | awk '{ s += $1 } END { print s + 0 }'; }
df_summary() { df -h "$1" 2> /dev/null | awk 'NR==2 { printf "%s used / %s avail (%s)", $3, $4, $5 }'; }
human() { numfmt --to=iec-i --suffix=B "${1:-0}" 2> /dev/null || echo "${1:-0}B"; }
secs() { awk -v ms="${1:-0}" 'BEGIN { printf "%.1f", ms / 1000 }'; }

RESULTS='[]'

# record <mode> <ref> <pull_ms> <pull_rx> <run_ms> <run_rx> <disk_bytes> <run_rc> <df_before> <df_after>
record() {
  RESULTS=$(jq -c \
    --arg mode "$1" --arg ref "$2" \
    --argjson pull_ms "$3" --argjson pull_rx "$4" \
    --argjson run_ms "$5" --argjson run_rx "$6" \
    --argjson disk "$7" --argjson rc "$8" \
    --arg df_before "${9:-n/a}" --arg df_after "${10:-n/a}" \
    '. + [{mode: $mode, ref: $ref, pull_ms: $pull_ms, pull_rx_bytes: $pull_rx,
           run_ms: $run_ms, run_rx_bytes: $run_rx, on_disk_bytes: $disk, run_exit_code: $rc,
           df_before: $df_before, df_after: $df_after}]' \
    <<< "$RESULTS")
}

# measure <mode> <snapshotter> <ref> <disk-dir...>
measure() {
  local mode="$1" snap="$2" ref="$3"
  shift 3
  local rx0 rx1 rx2 t0 t1 t2 rc=0 df0 df1

  df0=$(df_summary "$ROOT")
  echo "${mode}: df -h before (${ROOT}): ${df0}"
  echo "::group::${mode}: pull ${ref}"
  rx0=$(rx_bytes)
  t0=$(now_ms)
  "$NERDCTL" --snapshotter "$snap" pull --quiet --platform linux/amd64 "$ref"
  t1=$(now_ms)
  rx1=$(rx_bytes)
  echo "::endgroup::"

  echo "::group::${mode}: run smoke command"
  local extra_args=()
  if [ -n "${NERDCTL_RUN_ARGS:-}" ]; then
    # shellcheck disable=SC2206  # intentional word-splitting for caller-supplied flags
    extra_args=(${NERDCTL_RUN_ARGS})
  fi
  "$NERDCTL" --snapshotter "$snap" run --rm --net host --pull never "${extra_args[@]}" \
    "$ref" bash -lc "$SMOKE_CMD" || rc=$?
  t2=$(now_ms)
  rx2=$(rx_bytes)
  echo "::endgroup::"
  if [ "$rc" -ne 0 ]; then
    echo "::error::${mode}: smoke command exited ${rc}"
  fi

  df1=$(df_summary "$ROOT")
  echo "${mode}: df -h after (${ROOT}): ${df1}"
  record "$mode" "$ref" "$((t1 - t0))" "$((rx1 - rx0))" "$((t2 - t1))" "$((rx2 - rx1))" \
    "$(dir_bytes "$@")" "$rc" "$df0" "$df1"
  return "$rc"
}

FAILED=0

# 1) Standard OCI image through the same private containerd (overlayfs snapshotter):
#    full download + unpack before the container can start.
measure "oci-overlayfs" overlayfs "$STD_REF" \
  "${ROOT}/containerd/io.containerd.content.v1.content" \
  "${ROOT}/containerd/io.containerd.snapshotter.v1.overlayfs" || FAILED=1
# Free the unpacked copy before the next measurement (runner disk is finite).
"$NERDCTL" --snapshotter overlayfs rmi -f "$STD_REF" > /dev/null 2>&1 || true

# 2) Nydus image: pull fetches manifest + RAFS bootstrap only; file data is
#    fetched lazily (or prefetched in background if NYDUS_PREFETCH_ALL=true).
NYDUS_MODE="nydus-lazy"
if [ "${NYDUS_PREFETCH_ALL:-false}" = "true" ]; then
  NYDUS_MODE="nydus-prefetch"
fi
measure "$NYDUS_MODE" nydus "$NYDUS_REF" \
  "${ROOT}/containerd/io.containerd.content.v1.content" \
  "${ROOT}/nydus" || FAILED=1

echo "::group::nydusd metrics"
if [ -n "${NYDUS_BIN_DIR:-}" ] && [ -x "${NYDUS_BIN_DIR}/nydusctl" ]; then
  # Search only the socket dir; walking ${ROOT}/nydus descends into mounted FUSE
  # snapshots and can make `find` exit non-zero under `set -o pipefail`.
  sudo find "${ROOT}/nydus/socket" -name api.sock 2> /dev/null | while read -r sock; do
    echo "--- ${sock}"
    sudo "${NYDUS_BIN_DIR}/nydusctl" --sock "$sock" info || true
    sudo "${NYDUS_BIN_DIR}/nydusctl" --sock "$sock" metrics backend || true
    sudo "${NYDUS_BIN_DIR}/nydusctl" --sock "$sock" metrics cache || true
  done || true
fi
echo "::endgroup::"

# 3) Baseline: what a `container:` job does today (Docker daemon pull).
if [ "$DOCKER_BASELINE" = "true" ] && command -v docker > /dev/null 2>&1; then
  if docker image inspect "$STD_REF" > /dev/null 2>&1; then
    echo "::notice::docker baseline skipped: ${STD_REF} is already in the local Docker store"
  else
    echo "::group::docker pull baseline"
    rx0=$(rx_bytes)
    t0=$(now_ms)
    if docker pull --quiet "$STD_REF"; then
      t1=$(now_ms)
      rx1=$(rx_bytes)
      record "docker-pull" "$STD_REF" "$((t1 - t0))" "$((rx1 - rx0))" 0 0 0 0
    else
      echo "::warning::docker pull baseline failed for ${STD_REF}"
    fi
    docker image rm "$STD_REF" > /dev/null 2>&1 || true
    echo "::endgroup::"
  fi
fi

echo "$RESULTS" | jq --arg lbl "$LABEL" '{"label": $lbl, "results": .}' > "$RESULTS_JSON"
jq . "$RESULTS_JSON"

{
  echo "### Nydus pull comparison${LABEL:+: ${LABEL}}"
  echo ""
  echo "| Mode | Pull time | Pull rx | Smoke run time | Run rx (lazy fetch) | On disk | df -h before | df -h after | Exit |"
  echo "|---|---|---|---|---|---|---|---|---|"
  jq -r '.results[] | [.mode, (.pull_ms|tostring), (.pull_rx_bytes|tostring), (.run_ms|tostring),
         (.run_rx_bytes|tostring), (.on_disk_bytes|tostring), (.df_before // "n/a"), (.df_after // "n/a"), (.run_exit_code|tostring)] | @tsv' "$RESULTS_JSON" |
    while IFS=$'\t' read -r mode pms prx rms rrx disk dfb dfa rc; do
      echo "| ${mode} | $(secs "$pms")s | $(human "$prx") | $(secs "$rms")s | $(human "$rrx") | $(human "$disk") | ${dfb} | ${dfa} | ${rc} |"
    done
  echo ""
  echo "Standard: \`${STD_REF}\`  "
  echo "Nydus: \`${NYDUS_REF}\`  "
  echo "rx = bytes received on \`${IFACE:-n/a}\` (host-wide). docker-pull has no run phase."
} | tee -a "${GITHUB_STEP_SUMMARY:-/dev/null}"

exit "$FAILED"
