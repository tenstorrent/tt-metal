#!/usr/bin/env bash
# SPDX-FileCopyrightText: (c) 2025 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# Dockerfile.base is patched to swap the FROM line; the in-tree LLK source stays unmodified.
# CI uses mirror.gcr.io for reliable Docker Hub access:
#   LLK_UBUNTU_BASE_IMAGE=mirror.gcr.io/ubuntu:22.04
LLK_UBUNTU_BASE_IMAGE="${LLK_UBUNTU_BASE_IMAGE:-ubuntu:22.04}"
# FORCE_REBUILD=true rebuilds and pushes both images even if the tag exists.
#
# This script only prepares the build: it patches the Dockerfiles, works out which images
# are missing, and moves :latest on main for images that already exist. The build and push
# is done by the build-llk-images action through tenstorrent/.github's docker-publish.
# Writes to $GITHUB_OUTPUT: base-dockerfile, ci-dockerfile, base-tags, ci-tags,
# build-base, build-ci, base-cache-from, ci-cache-from, docker-tag, ci-image.

LLK_PATH="tt_metal/tt-llk"
if [[ ! -d "$LLK_PATH" || ! -f "$LLK_PATH/.github/Dockerfile.base" ]]; then
  echo "::error::LLK source missing (expected $LLK_PATH with .github/Dockerfile.base)." >&2
  exit 1
fi

REPO="${GITHUB_REPOSITORY:-tenstorrent/tt-metal}"
BASE_IMAGE_NAME=ghcr.io/$REPO/tt-llk-base-ubuntu-22-04
CI_IMAGE_NAME=ghcr.io/$REPO/tt-llk-ci-ubuntu-22-04

# The patched Dockerfiles must outlive this script: the build steps read them.
OUT_DIR=$(mktemp -d "${RUNNER_TEMP:-/tmp}/llk-dockerfiles.XXXXXX")
LLK_BASE_DOCKERFILE_PATCHED="$OUT_DIR/Dockerfile.base"
LLK_CI_DOCKERFILE_PATCHED="$OUT_DIR/Dockerfile.ci"

# Patch Dockerfile.base to use the specified Ubuntu base image
awk -v img="$LLK_UBUNTU_BASE_IMAGE" '
  $0 == "FROM ubuntu:22.04" { print "FROM " img; next }
  { print }
' "$LLK_PATH/.github/Dockerfile.base" >"$LLK_BASE_DOCKERFILE_PATCHED"
echo "LLK Dockerfile.base rootfs: ${LLK_UBUNTU_BASE_IMAGE}"

# Patch Dockerfile.ci to use the Metal repo's base image location instead of tt-llk
awk -v base_img="$BASE_IMAGE_NAME" '
  /^FROM ghcr\.io\/tenstorrent\/tt-llk\/tt-llk-base-ubuntu-22-04:/ {
    sub(/ghcr\.io\/tenstorrent\/tt-llk\/tt-llk-base-ubuntu-22-04/, base_img)
  }
  { print }
' "$LLK_PATH/.github/Dockerfile.ci" >"$LLK_CI_DOCKERFILE_PATCHED"
echo "LLK Dockerfile.ci base image: ${BASE_IMAGE_NAME}"

DOCKER_TAG=$(./.github/scripts/llk-get-docker-tag.sh)
echo "Docker tag: $DOCKER_TAG"

# Are we on main branch - use GITHUB_REF_NAME if available (GitHub Actions), otherwise fall back to git
if [ -n "${GITHUB_REF_NAME-}" ]; then
    ON_MAIN=$([ "${GITHUB_REF_NAME}" = "main" ] && echo "true" || echo "false")
else
    ON_MAIN=$(git branch --show-current 2>/dev/null | grep -q main && echo "true" || echo "false")
fi

# Decides what to build for one image. Sets BUILD_<name>=true/false, TAGS_<name> (newline
# separated) and CACHE_FROM_<name>. An image that already exists is not rebuilt, but on
# main its :latest tag still moves to it.
prepare_image() {
    local name=$1
    local image_name=$2
    local on_main=$3

    local prefixed_image="${HARBOR_PREFIX:-}${image_name}"
    local build=true tags cache_from=""

    if [ "${FORCE_REBUILD:-false}" != "true" ] && docker manifest inspect "${prefixed_image}:${DOCKER_TAG}" > /dev/null 2>&1; then
        echo "Image $image_name:$DOCKER_TAG already exists"
        build=false

        # If we're on main, update the latest tag even if the image exists
        if [ "$on_main" = "true" ]; then
            # Check if latest already points to this tag (compare manifest digests)
            latest_digest=$(docker buildx imagetools inspect "$image_name:latest" 2>/dev/null | awk '/^Digest: / {print $2; exit}' || echo "")
            current_digest=$(docker buildx imagetools inspect "$image_name:$DOCKER_TAG" 2>/dev/null | awk '/^Digest: / {print $2; exit}')

            if [ "$latest_digest" != "$current_digest" ]; then
                echo "Updating latest tag for $image_name"
                docker buildx imagetools create -t "$image_name:latest" "$image_name:$DOCKER_TAG"
            else
                echo "Latest tag already points to $DOCKER_TAG"
            fi
        fi
    else
        echo "Image $image_name:$DOCKER_TAG will be built and pushed"
    fi

    tags="$image_name:$DOCKER_TAG"
    if [ "$on_main" = "true" ]; then
        tags+=$'\n'"$image_name:latest"
    fi

    if [ -n "${HARBOR_PREFIX:-}" ]; then
        cache_from="type=registry,ref=${prefixed_image}:${DOCKER_TAG}"
    fi

    {
        echo "build-${name}=${build}"
        echo "${name}-cache-from=${cache_from}"
        echo "${name}-tags<<EOF_TAGS"
        echo "$tags"
        echo "EOF_TAGS"
    } >> "${GITHUB_OUTPUT:-/dev/stdout}"
}

# Base image (patched Dockerfile: see LLK_UBUNTU_BASE_IMAGE above), then the CI image
# (patched Dockerfile.ci with the correct base image reference).
prepare_image base "$BASE_IMAGE_NAME" "$ON_MAIN"
prepare_image ci "$CI_IMAGE_NAME" "$ON_MAIN"

{
    echo "base-dockerfile=$LLK_BASE_DOCKERFILE_PATCHED"
    echo "ci-dockerfile=$LLK_CI_DOCKERFILE_PATCHED"
    echo "docker-tag=$DOCKER_TAG"
    echo "docker-image=$CI_IMAGE_NAME:$DOCKER_TAG"
} >> "${GITHUB_OUTPUT:-/dev/stdout}"

echo "CI_IMAGE_NAME:"
echo "$CI_IMAGE_NAME:$DOCKER_TAG"
