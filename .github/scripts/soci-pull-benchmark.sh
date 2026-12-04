#!/usr/bin/env bash
# Compare a standard (overlayfs, full download) pull against a SOCI lazy pull of
# the same image, using the isolated runtime from soci-runtime.sh.
#
# Usage: soci-pull-benchmark.sh <image-ref> [<image-ref>...]
#   <image-ref>  canonical GHCR tag (no Harbor prefix). The SOCI variant is
#                <image-ref><SOCI_TAG_SUFFIX> produced by soci-create-index-image.sh.
#
# For each image, two cold runs in the isolated containerd (separate content
# per run, nothing shared with the runner's Docker cache):
#   standard: nerdctl --snapshotter overlayfs pull + run of the original zstd tag
#   soci:     nerdctl --snapshotter soci      pull + run of the -soci tag
# and reports wall time and host network bytes received (summed over all
# non-loopback interfaces from /proc/net/dev, so other traffic on the runner
# during the window is included; treat as an upper bound) for:
#   pull                     image "available" to start a container
#   run                      first container start + SOCI_SMOKE_COMMAND
# For the SOCI run it also reports how many layers were mounted lazily (FUSE
# mounts under the snapshotter root) versus fetched eagerly, so a silent
# fallback to a full pull is visible.
#
# Env:
#   SOCI_RUNTIME           path to soci-runtime.sh (default: alongside this script)
#   SOCI_PULL_PREFIX       prepended to every ref, e.g. a Harbor pull-through prefix ("" = direct GHCR)
#   SOCI_TAG_SUFFIX        default "-soci"
#   SOCI_SMOKE_COMMAND     command run in the container (default below)
#   SOCI_RESULTS_FILE      JSON lines appended per measurement (default ${RUNNER_TEMP:-/tmp}/soci-results.jsonl)

set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "usage: $0 <image-ref>..." >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RT="${SOCI_RUNTIME:-${SCRIPT_DIR}/soci-runtime.sh}"
PREFIX="${SOCI_PULL_PREFIX:-}"
SUFFIX="${SOCI_TAG_SUFFIX:--soci}"
SMOKE="${SOCI_SMOKE_COMMAND:-python3 --version && (cmake --version || true) && ls /usr/local/bin > /dev/null}"
RESULTS="${SOCI_RESULTS_FILE:-${RUNNER_TEMP:-/tmp}/soci-results.jsonl}"
SOCI_RT_ROOT="${SOCI_RT_ROOT:-${RUNNER_TEMP:-/tmp}/soci-rt}"
SNAP_LOG="${SOCI_RT_ROOT}/logs/soci-snapshotter.log"
FAILED=0

SUDO=""
if [ "$(id -u)" -ne 0 ]; then
  SUDO="sudo"
fi

# Bytes received on physical/uplink interfaces. Bridges and veths are skipped so
# traffic forwarded to local containers is not counted twice.
rx_bytes() {
  awk 'NR > 2 {
         split($0, a, ":"); gsub(/ /, "", a[1]);
         if (a[1] ~ /^(lo|docker|veth|br-|cni|nerdctl|virbr)/) next;
         split(a[2], f, " "); sum += f[1]
       }
       END { printf "%.0f\n", sum }' /proc/net/dev
}
now_ms() { date +%s%3N; }
fuse_mounts() { awk -v root="$SOCI_RT_ROOT" 'index($2, root) == 1 && $3 ~ /^fuse/' /proc/mounts | wc -l; }
human() { numfmt --to=iec-i --suffix=B "$1" 2>/dev/null || echo "${1}B"; }

summary() {
  if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    echo "$*" >> "$GITHUB_STEP_SUMMARY"
  fi
}

# measure <image> <mode> <snapshotter> <ref>
measure() {
  local image="$1" mode="$2" snapshotter="$3" ref="$4"
  local t0 t1 t2 r0 r1 r2 log_lines fuse_before total lazy=0 eager=0 status=ok

  echo "::group::${mode}: ${ref}"
  log_lines=$($SUDO wc -l < "$SNAP_LOG" 2>/dev/null || echo 0)
  # Snapshots of the previous image may not be garbage-collected yet; count only new mounts.
  fuse_before=$(fuse_mounts)

  r0=$(rx_bytes); t0=$(now_ms)
  if ! "$RT" nerdctl --snapshotter "$snapshotter" pull --quiet "$ref"; then
    status="pull-failed"
  fi
  r1=$(rx_bytes); t1=$(now_ms)

  if [ "$status" = ok ]; then
    if ! "$RT" nerdctl --snapshotter "$snapshotter" run --rm --net host --entrypoint /bin/sh "$ref" -c "$SMOKE"; then
      status="run-failed"
    fi
  fi
  r2=$(rx_bytes); t2=$(now_ms)

  if [ "$snapshotter" = soci ] && [ "$status" = ok ]; then
    # Lazily loaded layers are FUSE mounts under the snapshotter root; every other
    # layer was downloaded and unpacked in full (no zTOC, or SOCI fell back).
    lazy=$(( $(fuse_mounts) - fuse_before ))
    total=$("$RT" nerdctl --snapshotter soci image inspect --format '{{len .RootFS.Layers}}' "$ref" 2>/dev/null || echo 0)
    eager=$(( total > lazy ? total - lazy : 0 ))
    if $SUDO tail -n "+$((log_lines + 1))" "$SNAP_LOG" | grep -q 'unable to fetch SOCI artifacts'; then
      echo "::warning::soci-snapshotter could not fetch SOCI artifacts for ${ref}; it fell back to a full download"
    fi
    if [ "$lazy" -eq 0 ]; then
      echo "::warning::No layer of ${ref} was lazily mounted; SOCI was not effective"
    fi
  fi

  "$RT" nerdctl --snapshotter "$snapshotter" rmi -f "$ref" > /dev/null 2>&1 || true
  echo "::endgroup::"

  local pull_ms=$((t1 - t0)) run_ms=$((t2 - t1)) pull_b=$((r1 - r0)) run_b=$((r2 - r1))
  echo "${mode}: status=${status} pull=${pull_ms}ms/$(human "$pull_b") run=${run_ms}ms/$(human "$run_b") lazy=${lazy} eager=${eager}"
  jq -cn --arg image "$image" --arg mode "$mode" --arg ref "$ref" --arg status "$status" \
    --argjson pull_ms "$pull_ms" --argjson run_ms "$run_ms" \
    --argjson pull_bytes "$pull_b" --argjson run_bytes "$run_b" \
    --argjson lazy_layers "$lazy" --argjson eager_layers "$eager" \
    '$ARGS.named' >> "$RESULTS"
  local layers="-"
  if [ "$snapshotter" = soci ]; then
    layers="${lazy} lazy / ${eager} eager"
  fi
  summary "| \`${image##*/}\` | ${mode} | ${status} | $(awk -v v="$pull_ms" 'BEGIN{printf "%.1f", v/1000}') | $(human "$pull_b") | $(awk -v v="$run_ms" 'BEGIN{printf "%.1f", v/1000}') | $(human "$run_b") | $(awk -v v="$((pull_ms + run_ms))" 'BEGIN{printf "%.1f", v/1000}') | $(human "$((pull_b + run_b))") | ${layers} |"
  [ "$status" = ok ]
}

summary "### SOCI vs standard pull (source: ${PREFIX:-direct GHCR})"
summary ""
summary "Smoke command: \`${SMOKE}\`"
summary ""
summary "| Image | Mode | Status | Pull s | Pull rx | Run s | Run rx | Total s | Total rx | Layers |"
summary "|---|---|---|---|---|---|---|---|---|---|"

for image in "$@"; do
  measure "$image" standard overlayfs "${PREFIX}${image}" || FAILED=1
  measure "$image" soci soci "${PREFIX}${image}${SUFFIX}" || FAILED=1
done

summary ""
summary "rx = bytes received on all non-loopback interfaces during the step (upper bound)."
summary "SOCI background fetch keeps downloading after the run; that traffic is not counted."

exit "$FAILED"
