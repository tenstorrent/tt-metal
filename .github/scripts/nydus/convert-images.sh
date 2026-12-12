#!/usr/bin/env bash
# Convert already-pushed OCI images to Nydus (RAFS v6) and push them next to the
# original as "<tag><suffix>" (default suffix: -nydus). The source tag is never
# modified.
#
# Usage: convert-images.sh <image-ref> [<image-ref> ...]
#   image-ref: canonical, tagged ref, e.g.
#     ghcr.io/tenstorrent/tt-metal/tt-metalium/ubuntu-22.04-dev-amd64:<hash>
#
# Environment:
#   NYDUS_TAG_SUFFIX  suffix appended to the source tag      (default: -nydus)
#   NYDUS_FORCE       "true" re-converts even if the target exists (default: false)
#   NYDUS_PLATFORM    platform to convert                    (default: linux/amd64)
#   NYDUS_WORK_DIR    scratch dir for nydusify               (default: $RUNNER_TEMP/nydusify or /tmp/nydusify)
#   NYDUS_BIN_DIR     dir containing nydusify + nydus-image  (default: from PATH)
#   NYDUS_CONVERT_EXTRA_ARGS  extra nydusify convert flags, whitespace-separated
#                     (e.g. "--plain-http" for a local test registry)
#
# Registry auth comes from the Docker config (docker/login-action).
# Exit status: 0 if every image was converted or already present, 1 otherwise.
# Results are appended to $GITHUB_STEP_SUMMARY when it is set.

set -euo pipefail

SUFFIX="${NYDUS_TAG_SUFFIX:--nydus}"
FORCE="${NYDUS_FORCE:-false}"
PLATFORM="${NYDUS_PLATFORM:-linux/amd64}"
WORK_ROOT="${NYDUS_WORK_DIR:-${RUNNER_TEMP:-/tmp}/nydusify}"
NYDUSIFY="nydusify"
NYDUS_IMAGE="nydus-image"
if [ -n "${NYDUS_BIN_DIR:-}" ]; then
  NYDUSIFY="${NYDUS_BIN_DIR}/nydusify"
  NYDUS_IMAGE="${NYDUS_BIN_DIR}/nydus-image"
fi

if [ "$#" -eq 0 ]; then
  echo "usage: convert-images.sh <image-ref> [<image-ref> ...]" >&2
  exit 2
fi

summary() {
  if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    echo "$*" >> "$GITHUB_STEP_SUMMARY"
  fi
}

image_exists() {
  docker manifest inspect "$1" > /dev/null 2>&1
}

human_bytes() {
  numfmt --to=iec-i --suffix=B "${1:-0}" 2>/dev/null || echo "${1:-0}B"
}

summary "### Nydus conversion"
summary ""
summary "| Source | Nydus tag | Result | Source size | Nydus size | Pull | Convert | Push |"
summary "|---|---|---|---|---|---|---|---|"

FAILED=0
for SRC in "$@"; do
  [ -z "$SRC" ] && continue

  # Require a tag (the -nydus variant is derived from it) and refuse digests.
  if [[ "$SRC" == *@sha256:* ]] || [[ "${SRC##*/}" != *:* ]]; then
    echo "::error::Nydus: '${SRC}' is not a tagged image reference"
    summary "| \`${SRC}\` | - | invalid ref | | | | | |"
    FAILED=1
    continue
  fi
  if [[ "$SRC" == *"${SUFFIX}" ]]; then
    echo "::warning::Nydus: '${SRC}' already ends in '${SUFFIX}', skipping"
    continue
  fi

  DST="${SRC}${SUFFIX}"
  echo "::group::Nydus convert ${SRC}"

  if [ "$FORCE" != "true" ] && image_exists "$DST"; then
    echo "Nydus image already exists: ${DST} (set force to re-convert)"
    summary "| \`${SRC}\` | \`${DST##*:}\` | exists, skipped | | | | | |"
    echo "::endgroup::"
    continue
  fi

  if ! image_exists "$SRC"; then
    echo "::error::Nydus: source image not found in registry: ${SRC}"
    summary "| \`${SRC}\` | \`${DST##*:}\` | source missing | | | | | |"
    FAILED=1
    echo "::endgroup::"
    continue
  fi

  read -r -a EXTRA_ARGS <<< "${NYDUS_CONVERT_EXTRA_ARGS:-}"
  WORK="$(mktemp -d "${WORK_ROOT}.XXXXXX")"
  METRICS="${WORK}.metrics.json"
  START=$(date +%s)
  if "$NYDUSIFY" convert \
      --source "$SRC" \
      --target "$DST" \
      --platform "$PLATFORM" \
      --fs-version 6 \
      --compressor zstd \
      --nydus-image "$NYDUS_IMAGE" \
      --work-dir "$WORK" \
      --push-retry-count 3 \
      --output-json "$METRICS" \
      "${EXTRA_ARGS[@]}"; then
    END=$(date +%s)
    echo "Converted ${SRC} -> ${DST} in $((END - START))s"
    if [ -s "$METRICS" ]; then
      jq . "$METRICS" || true
      SRC_SIZE=$(jq -r '.SourceImageSize // 0' "$METRICS")
      DST_SIZE=$(jq -r '.TargetImageSize // 0' "$METRICS")
      PULL_S=$(jq -r '((.SourcePullElapsed // 0) / 1e9 | floor)' "$METRICS")
      CONV_S=$(jq -r '((.ConversionElapsed // 0) / 1e9 | floor)' "$METRICS")
      PUSH_S=$(jq -r '((.TargetPushElapsed // 0) / 1e9 | floor)' "$METRICS")
      summary "| \`${SRC}\` | \`${DST##*:}\` | converted | $(human_bytes "$SRC_SIZE") | $(human_bytes "$DST_SIZE") | ${PULL_S}s | ${CONV_S}s | ${PUSH_S}s |"
    else
      summary "| \`${SRC}\` | \`${DST##*:}\` | converted | | | | $((END - START))s total | |"
    fi
  else
    echo "::error::Nydus: conversion failed for ${SRC}"
    summary "| \`${SRC}\` | \`${DST##*:}\` | **failed** | | | | | |"
    FAILED=1
  fi
  rm -rf "$WORK" "$METRICS"
  echo "::endgroup::"
done

exit "$FAILED"
