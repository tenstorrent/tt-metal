#!/bin/bash
# Install cmake from official tarball
# Usage: CMAKE_VERSION=4.2.3 CMAKE_SHA256=... INSTALL_DIR=/install ./install-cmake.sh

set -euo pipefail

# shellcheck source=dockerfile/scripts/lib-tool-arch.sh
source "${LIB_TOOL_ARCH:-$(dirname "${BASH_SOURCE[0]}")/lib-tool-arch.sh}"

CMAKE_VERSION=${CMAKE_VERSION:?CMAKE_VERSION is required}
INSTALL_DIR=${INSTALL_DIR:-/usr/local}

# Kitware names its tarballs with the uname spelling. Note that Kitware
# publishes no riscv64 binary, so tool_checksum fails there by design; a
# riscv64 image gets cmake from the cmake-cross stage in Dockerfile.tools,
# which cross-builds the same release from source, so this script is never
# reached with TARGET_ARCH=riscv64.
CMAKE_ARCH="$(tool_arch_uname)"
CMAKE_SHA256="$(tool_checksum CMAKE_SHA256)"

TARBALL_URL="https://github.com/Kitware/CMake/releases/download/v${CMAKE_VERSION}/cmake-${CMAKE_VERSION}-linux-${CMAKE_ARCH}.tar.gz"
TMPFILE="/tmp/cmake-${CMAKE_VERSION}-linux-${CMAKE_ARCH}.tar.gz"

echo "Installing cmake ${CMAKE_VERSION} for ${CMAKE_ARCH}..."

# Download (use curl if wget not available)
if command -v wget &> /dev/null; then
    wget -q --show-progress "${TARBALL_URL}" -O "${TMPFILE}"
else
    curl -fsSL -o "${TMPFILE}" "${TARBALL_URL}"
fi

# Verify hash
if ! echo "${CMAKE_SHA256}  ${TMPFILE}" | sha256sum -c - ; then
    echo "[ERROR] SHA256 checksum verification failed for ${TMPFILE}. Aborting." >&2
    exit 1
fi

# Extract to install directory
# The tarball contains cmake-X.Y.Z-linux-<arch>/{bin, doc, man, share}
mkdir -p "${INSTALL_DIR}"
tar -xzf "${TMPFILE}" -C "${INSTALL_DIR}" --strip-components=1

# move doc and man into share to match expected locations
# Use POSIX-compatible mv (no -t flag) for Alpine BusyBox compatibility
mv "${INSTALL_DIR}"/man "${INSTALL_DIR}"/doc "${INSTALL_DIR}"/share/

# Cleanup
rm -f "${TMPFILE}"

# Verify installation (skip if binary can't run, e.g., glibc binary on musl/Alpine)
if "${INSTALL_DIR}/bin/cmake" --version 2>/dev/null; then
    echo "cmake ${CMAKE_VERSION} installed and verified successfully"
else
    echo "cmake ${CMAKE_VERSION} installed (verification skipped - binary may require glibc)"
fi
