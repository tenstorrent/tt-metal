#!/bin/sh
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# Install uv and uvx for riscv64 into /.
#
# astral-sh publishes a uv container image for amd64 and arm64 only, so the
# other Dockerfiles' `FROM ${UV_IMAGE}` has nothing to pull on riscv64. The
# release tarball does cover riscv64, so fetch that instead. It is the musl
# build, which is static, so it runs on any riscv64 userland - including the
# glibc images this gets copied into.
#
# This runs on the BUILD machine (the stage is pinned to $BUILDPLATFORM), so
# nothing riscv64 is executed here; the binary is only unpacked.
#
# Inputs: UV_VERSION, UV_SHA256_RISCV64

set -eu

: "${UV_VERSION:?UV_VERSION is required}"
: "${UV_SHA256_RISCV64:?UV_SHA256_RISCV64 is required - run dockerfile/scripts/compute-hashes.sh uv}"

DIR=uv-riscv64gc-unknown-linux-musl
URL="https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/${DIR}.tar.gz"

curl -fsSL -o /tmp/uv.tar.gz "$URL"
echo "${UV_SHA256_RISCV64}  /tmp/uv.tar.gz" | sha256sum -c -
tar -xzf /tmp/uv.tar.gz -C /tmp --strip-components=1 "${DIR}/uv" "${DIR}/uvx"
mv /tmp/uv /tmp/uvx /
rm -f /tmp/uv.tar.gz
