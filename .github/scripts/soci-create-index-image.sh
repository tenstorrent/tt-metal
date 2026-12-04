#!/usr/bin/env bash
# Create and push a SOCI-enabled (SOCI Index Manifest v2) copy of an image.
#
# Usage: soci-create-index-image.sh <image-ref>
#   <image-ref>  canonical GHCR tag, e.g. ghcr.io/tenstorrent/tt-metal/tt-metalium/ubuntu-22.04-dev-amd64:<hash>
#
# Pushes <image-ref><SOCI_TAG_SUFFIX> (default suffix "-soci"). The original tag
# is never modified.
#
# Why not just `soci create` + `soci push` on the original image:
#   1. soci v0.16.1 can only build zTOCs for gzip / uncompressed layers
#      (ztoc.NewBuilder registers gzip, uncompressed, unknown; zstd support is
#      awslabs/soci-snapshotter#519, still open). Our bake output is
#      compression=zstd,force-compression=true, so indexing the original image
#      fails with "no ztocs created, all layers either skipped or produced
#      errors". We therefore re-export a gzip copy of the image first.
#   2. `soci create`/`soci push` produce SOCI Index Manifest v1, which
#      soci-snapshotter >= v0.10.0 ignores unless [pull_modes.soci_v1] is
#      enabled, and which GHCR can only expose through the referrers fallback
#      tag (sha256-<digest>). v2 (`soci convert`) packages the index into an
#      ordinary OCI image index, so no referrers API or fallback tag is needed.
#
# Pipeline (no containerd needed on the build runner):
#   docker buildx build "FROM <ref>@<digest>"  -> OCI layout dir, gzip layers
#   soci convert --standalone                  -> OCI layout dir, SOCI v2 index
#   oras cp --from-oci-layout                  -> <ref>-soci in GHCR
#
# Idempotent: the source manifest digest is recorded as a manifest annotation
# (org.tenstorrent.soci.source-manifest). If <ref>-soci already exists and was
# built from the same source digest it is left alone (SOCI_FORCE=true overrides).
#
# Requires: docker buildx with a docker-container builder (setup-buildx-action),
# soci, oras, jq on PATH; docker credentials for the registry (docker login).
#
# Env:
#   SOCI_TAG_SUFFIX        default "-soci"
#   SOCI_MIN_LAYER_SIZE    bytes, default 10485760 (soci default; smaller layers get no zTOC and are fetched eagerly)
#   SOCI_SPAN_SIZE         bytes, default 4194304  (soci default; granularity of lazy range fetches)
#   SOCI_GZIP_LEVEL        default 6
#   SOCI_PLATFORM          default linux/amd64
#   SOCI_WORK_DIR          scratch dir, default ${RUNNER_TEMP:-/tmp}/soci-work
#   SOCI_FORCE             "true" to rebuild even if an up-to-date -soci tag exists

set -euo pipefail

SRC_REF="${1:?usage: $0 <image-ref>}"
SUFFIX="${SOCI_TAG_SUFFIX:--soci}"
MIN_LAYER_SIZE="${SOCI_MIN_LAYER_SIZE:-10485760}"
SPAN_SIZE="${SOCI_SPAN_SIZE:-4194304}"
GZIP_LEVEL="${SOCI_GZIP_LEVEL:-6}"
PLATFORM="${SOCI_PLATFORM:-linux/amd64}"
WORK_ROOT="${SOCI_WORK_DIR:-${RUNNER_TEMP:-/tmp}/soci-work}"
FORCE="${SOCI_FORCE:-false}"
ANNOTATION_KEY="org.tenstorrent.soci.source-manifest"

if [[ "$SRC_REF" == *@* ]]; then
  echo "::error::pass a tagged ref, not a digest ref: $SRC_REF" >&2
  exit 2
fi
DST_REF="${SRC_REF}${SUFFIX}"

summary() {
  if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    echo "$*" >> "$GITHUB_STEP_SUMMARY"
  fi
}

human() { numfmt --to=iec-i --suffix=B "$1" 2>/dev/null || echo "${1}B"; }

summary "| Source image | SOCI tag | zTOCs / layers | Lazily loadable / gzip size | zstd source size |"
summary "|---|---|---|---|---|"

echo "::group::Resolve ${SRC_REF} (${PLATFORM})"
SRC_DESC=$(oras manifest fetch --descriptor --platform "$PLATFORM" "$SRC_REF")
SRC_DIGEST=$(jq -r '.digest' <<< "$SRC_DESC")
SRC_MANIFEST=$(oras manifest fetch --platform "$PLATFORM" "$SRC_REF")
SRC_LAYER_TYPES=$(jq -r '[.layers[].mediaType] | unique | join(", ")' <<< "$SRC_MANIFEST")
SRC_SIZE=$(jq '[.layers[].size] | add' <<< "$SRC_MANIFEST")
echo "source manifest: ${SRC_DIGEST}"
echo "source layers:   $(jq '.layers | length' <<< "$SRC_MANIFEST") (${SRC_LAYER_TYPES}), $(human "$SRC_SIZE")"
echo "::endgroup::"

if [ "$FORCE" != "true" ]; then
  if EXISTING=$(oras manifest fetch "$DST_REF" 2>/dev/null); then
    EXISTING_SRC=$(jq -r --arg k "$ANNOTATION_KEY" \
      '[.manifests[]? | .annotations[$k]? // empty] | first // empty' <<< "$EXISTING")
    if [ "$EXISTING_SRC" = "$SRC_DIGEST" ]; then
      echo "Up to date: ${DST_REF} was built from ${SRC_DIGEST}; skipping."
      summary "| \`${SRC_REF##*/}\` | skipped (up to date) | | | |"
      exit 0
    fi
    echo "::warning::${DST_REF} exists but was built from '${EXISTING_SRC:-unknown}', not ${SRC_DIGEST}; rebuilding."
  fi
fi

SAFE_NAME=$(tr -c 'A-Za-z0-9._-' '_' <<< "${SRC_REF##*/}")
WORK="${WORK_ROOT}/${SAFE_NAME}"
rm -rf "$WORK"
mkdir -p "$WORK/ctx" "$WORK/tmp"
# soci convert --standalone copies the input layout into TMPDIR, so keep TMPDIR on the
# same (large) volume as the work dir instead of a possibly small /tmp.
export TMPDIR="$WORK/tmp"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT

echo "::group::Re-export ${SRC_REF}@${SRC_DIGEST} with gzip layers"
START=$(date +%s)
# FROM-only Dockerfile: BuildKit re-exports the source layers unchanged in content
# (same diff_ids / image config) but force-compression rewrites every layer as gzip.
# Provenance/SBOM are disabled so the output is a single manifest, not an index with
# an unknown/unknown attestation entry.
printf 'FROM %s@%s\n' "$SRC_REF" "$SRC_DIGEST" > "$WORK/ctx/Dockerfile"
docker buildx build \
  --platform "$PLATFORM" \
  --provenance=false \
  --sbom=false \
  --output "type=oci,dest=${WORK}/gzip,tar=false,compression=gzip,compression-level=${GZIP_LEVEL},force-compression=true,oci-mediatypes=true,annotation.${ANNOTATION_KEY}=${SRC_DIGEST}" \
  "$WORK/ctx"
echo "re-export took $(( $(date +%s) - START ))s"
echo "::endgroup::"

echo "::group::soci convert --standalone"
START=$(date +%s)
soci convert --standalone --format oci-dir \
  --min-layer-size "$MIN_LAYER_SIZE" \
  --span-size "$SPAN_SIZE" \
  "$WORK/gzip" "$WORK/soci" | tee "$WORK/convert.log"
echo "convert took $(( $(date +%s) - START ))s"
rm -rf "$WORK/gzip"
echo "::endgroup::"

blob() { cat "$WORK/soci/blobs/${1%%:*}/${1#*:}"; }
OUT_INDEX_DIGEST=$(jq -r '.manifests[0].digest' "$WORK/soci/index.json")
OUT_INDEX=$(blob "$OUT_INDEX_DIGEST")
IMG_DIGEST=$(jq -r '.manifests[] | select(.annotations["com.amazon.soci.index-digest"]) | .digest' <<< "$OUT_INDEX")
SOCI_INDEX_DIGEST=$(jq -r '.manifests[] | select(.artifactType == "application/vnd.amazon.soci.index.v2+json") | .digest' <<< "$OUT_INDEX")
IMG_MANIFEST=$(blob "$IMG_DIGEST")
SOCI_MANIFEST=$(blob "$SOCI_INDEX_DIGEST")
N_LAYERS=$(jq '.layers | length' <<< "$IMG_MANIFEST")
GZ_SIZE=$(jq '[.layers[].size] | add' <<< "$IMG_MANIFEST")
N_ZTOCS=$(jq '[.layers[] | select(.mediaType == "application/octet-stream")] | length' <<< "$SOCI_MANIFEST")
ZTOC_SIZE=$(jq '[.layers[] | select(.mediaType == "application/octet-stream") | .size] | add // 0' <<< "$SOCI_MANIFEST")
INDEXED_SIZE=$(jq -n --argjson img "$IMG_MANIFEST" --argjson soci "$SOCI_MANIFEST" '
  [$soci.layers[].annotations["com.amazon.soci.image-layer-digest"] // empty] as $ix
  | [$img.layers[] | select(.digest as $d | $ix | index($d)) | .size] | add // 0')
echo "SOCI-enabled index: ${OUT_INDEX_DIGEST}"
echo "  image manifest:   ${IMG_DIGEST} (${N_LAYERS} gzip layers, $(human "$GZ_SIZE"); zstd source was $(human "$SRC_SIZE"))"
echo "  soci index:       ${SOCI_INDEX_DIGEST} (${N_ZTOCS} zTOCs, $(human "$ZTOC_SIZE"))"
echo "  lazily loadable:  $(human "$INDEXED_SIZE") of $(human "$GZ_SIZE")"

echo "::group::Push ${DST_REF}"
START=$(date +%s)
oras cp --from-oci-layout "${WORK}/soci@${OUT_INDEX_DIGEST}" "$DST_REF"
echo "push took $(( $(date +%s) - START ))s"
echo "::endgroup::"

summary "| \`${SRC_REF##*/}\` | \`${DST_REF##*:}\` | ${N_ZTOCS}/${N_LAYERS} | $(human "$INDEXED_SIZE") / $(human "$GZ_SIZE") | $(human "$SRC_SIZE") |"
