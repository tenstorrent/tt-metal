#!/usr/bin/env bash
# Usage: accept-concurrent-publish.sh
#   SET_LINES  bake set-lines; every "<target>.tags=<ref>[,<ref>...]" line is checked
#   TAGS       extra image refs, one per line
#
# Runs only after a docker-publish / docker-bake-publish step failed. The tool,
# Ubuntu, ManyLinux and venv tags are content hashes of their inputs, and
# several jobs can miss the same tag at preflight and build it at once: within
# one run (merge-gate's docker-images and llk-perf-impl's Docker setup both call
# build-docker-artifact.yaml) or across runs of the same commit. Builds are not
# bit-for-bit reproducible, so each job pushes a different index and moves the
# tag. docker-publish then checks that the tag resolves to its own index, and
# the job that tagged first fails with "<tag> resolved to <digest>, expected
# <digest>", although the image it needed is in the registry.
#
# Preflight already treats "the tag exists" as "nothing to build". This applies
# the same rule after the fact: if every tag is now in the registry and its
# index carries the org.opencontainers.image.revision annotation that only the
# gated docker-publish path writes (so it went through the label and Trivy
# gate), the job passes with a warning. Otherwise it fails as before.
set -euo pipefail

refs=()
while IFS= read -r line; do
  case "$line" in
    *.tags=*)
      IFS=',' read -r -a parts <<< "${line#*.tags=}"
      for p in "${parts[@]}"; do [ -n "$p" ] && refs+=("$p"); done
      ;;
  esac
done <<< "${SET_LINES:-}"
while IFS= read -r line; do
  [ -n "$line" ] && refs+=("$line")
done <<< "${TAGS:-}"

if [ "${#refs[@]}" -eq 0 ]; then
  echo "::error::The publish step failed and there are no tags to look up."
  exit 1
fi

missing=0
for ref in "${refs[@]}"; do
  raw=""
  for attempt in 1 2 3; do
    if raw="$(docker buildx imagetools inspect --raw "$ref" 2>/dev/null)"; then
      break
    fi
    raw=""
    [ "$attempt" -eq 3 ] || sleep 10
  done
  if [ -z "$raw" ]; then
    echo "::error::${ref} is not in the registry: the publish step's failure stands."
    missing=1
    continue
  fi
  digest="$(docker buildx imagetools inspect --format '{{.Manifest.Digest}}' "$ref" 2>/dev/null || echo unknown digest)"
  revision="$(jq -r '.annotations["org.opencontainers.image.revision"] // empty' <<< "$raw" 2>/dev/null || true)"
  if [ -z "$revision" ]; then
    echo "::error::${ref} (${digest}) has no org.opencontainers.image.revision index annotation, so it did not come through docker-publish: the publish step's failure stands."
    missing=1
    continue
  fi
  echo "${ref} -> ${digest} (revision ${revision})"
done

if [ "$missing" -ne 0 ]; then
  exit 1
fi
echo "::warning title=Tag published by a concurrent job::The publish step failed, but every tag it was to publish is in the registry, pushed through docker-publish by another job (most likely a concurrent build of the same content-addressed tag). Using those images."
