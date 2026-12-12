#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# Build doxygen from source.
#
# doxygen.nl publishes exactly one Linux binary and it is x86_64 - there is no
# aarch64 or riscv64 build - so every other architecture compiles the same
# release instead. Keeping the version identical across architectures is the
# whole point: doxygen's output feeds the docs build, and two architectures
# emitting different markup would show up as a docs diff nobody asked for.
#
# Inputs: DOXYGEN_VERSION, DOXYGEN_SOURCE_SHA256, INSTALL_PREFIX, JOBS

set -euo pipefail

DOXYGEN_VERSION="${DOXYGEN_VERSION:?DOXYGEN_VERSION is required}"
DOXYGEN_SOURCE_SHA256="${DOXYGEN_SOURCE_SHA256:?DOXYGEN_SOURCE_SHA256 is required}"
INSTALL_PREFIX="${INSTALL_PREFIX:-/usr/local}"
JOBS="${JOBS:-$(nproc)}"

WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

URL="https://www.doxygen.nl/files/doxygen-${DOXYGEN_VERSION}.src.tar.gz"
echo "==> Downloading ${URL}"
if command -v curl > /dev/null; then
	curl -fsSL -o "${WORK}/src.tar.gz" "${URL}"
else
	wget -q -O "${WORK}/src.tar.gz" "${URL}"
fi
echo "${DOXYGEN_SOURCE_SHA256}  ${WORK}/src.tar.gz" | sha256sum -c -

mkdir -p "${WORK}/src"
tar -xzf "${WORK}/src.tar.gz" -C "${WORK}/src" --strip-components=1

echo "==> Configuring"
# build_doc would need LaTeX and produces the manual, which nothing here
# consumes; build_search pulls in xapian. Neither belongs in a tool layer.
cmake -S "${WORK}/src" -B "${WORK}/build" \
	-DCMAKE_BUILD_TYPE=Release \
	-DCMAKE_INSTALL_PREFIX="${INSTALL_PREFIX}" \
	-Dbuild_doc=OFF \
	-Dbuild_search=OFF \
	-Dbuild_wizard=OFF

echo "==> Building with ${JOBS} jobs"
cmake --build "${WORK}/build" --parallel "${JOBS}"
cmake --install "${WORK}/build"

# This runs natively - the stage is the target architecture - so the binary
# can actually be executed here, which is the check that matters.
"${INSTALL_PREFIX}/bin/doxygen" --version
echo "doxygen ${DOXYGEN_VERSION} built from source and installed"
