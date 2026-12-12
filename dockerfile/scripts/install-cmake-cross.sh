#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# Build cmake from source for a target architecture that Kitware publishes no
# binary for. Today that means riscv64.
#
# Usage: CMAKE_VERSION=4.2.3 CMAKE_SOURCE_SHA256=... CMAKE_TARGET_TRIPLE=riscv64-linux-gnu \
#        INSTALL_DIR=/install ./install-cmake-cross.sh
#
# This runs on the BUILD machine with a cross compiler, not under emulation:
# building cmake emulated would take hours for a layer that is rebuilt on every
# version bump.
#
# The result is self-contained in the same way Kitware's own binaries are.
# CMake vendors curl, expat, zlib, zstd, lzma, rhash, libuv and jsoncpp and
# links them statically, so the installed binary needs only libc, libstdc++ and
# libm from the image it lands in - which is what makes it usable as a tool
# layer that is simply copied into place.

set -euo pipefail

CMAKE_VERSION=${CMAKE_VERSION:?CMAKE_VERSION is required}
CMAKE_SOURCE_SHA256=${CMAKE_SOURCE_SHA256:?CMAKE_SOURCE_SHA256 is required}
CMAKE_TARGET_TRIPLE=${CMAKE_TARGET_TRIPLE:-riscv64-linux-gnu}
CMAKE_TARGET_PROCESSOR=${CMAKE_TARGET_PROCESSOR:-${CMAKE_TARGET_TRIPLE%%-*}}
INSTALL_DIR=${INSTALL_DIR:-/install}
JOBS=${JOBS:-$(nproc)}

WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

TARBALL="${WORK}/cmake-${CMAKE_VERSION}.tar.gz"
URL="https://github.com/Kitware/CMake/releases/download/v${CMAKE_VERSION}/cmake-${CMAKE_VERSION}.tar.gz"

echo "Building cmake ${CMAKE_VERSION} for ${CMAKE_TARGET_TRIPLE}..."

if command -v wget > /dev/null 2>&1; then
	wget -q -O "${TARBALL}" "${URL}"
else
	curl -fsSL -o "${TARBALL}" "${URL}"
fi

if ! echo "${CMAKE_SOURCE_SHA256}  ${TARBALL}" | sha256sum -c -; then
	echo "[ERROR] SHA256 checksum verification failed for ${TARBALL}. Aborting." >&2
	exit 1
fi

tar -xzf "${TARBALL}" -C "${WORK}"
SRC="${WORK}/cmake-${CMAKE_VERSION}"

# CMAKE_SYSTEM_NAME is what puts CMake into cross mode; without it the build
# would quietly produce binaries for this machine.
cmake -S "${SRC}" -B "${WORK}/build" -G Ninja \
	-DCMAKE_SYSTEM_NAME=Linux \
	-DCMAKE_SYSTEM_PROCESSOR="${CMAKE_TARGET_PROCESSOR}" \
	-DCMAKE_C_COMPILER="${CMAKE_TARGET_TRIPLE}-gcc" \
	-DCMAKE_CXX_COMPILER="${CMAKE_TARGET_TRIPLE}-g++" \
	-DCMAKE_BUILD_TYPE=Release \
	-DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}" \
	-DBUILD_TESTING=OFF \
	-DBUILD_CursesDialog=OFF \
	-DBUILD_QtDialog=OFF \
	-DCMAKE_USE_OPENSSL=OFF

cmake --build "${WORK}/build" --parallel "${JOBS}"
cmake --install "${WORK}/build"

# The binary cannot be run here, so check its shape instead: the right machine,
# and nothing linked that the image it lands in would not already have.
# Not a pipeline: under pipefail the exit status of a short-circuiting grep -q
# races with the left-hand command's (shellcheck SC2337).
if ! grep -qi "${CMAKE_TARGET_PROCESSOR}" <<< "$(file "${INSTALL_DIR}/bin/cmake")"; then
	echo "[ERROR] ${INSTALL_DIR}/bin/cmake is not a ${CMAKE_TARGET_PROCESSOR} binary:" >&2
	file "${INSTALL_DIR}/bin/cmake" >&2
	exit 1
fi

echo "Linked against:"
"${CMAKE_TARGET_TRIPLE}-objdump" -p "${INSTALL_DIR}/bin/cmake" | awk '/NEEDED/ { print "  " $2 }'
while read -r lib; do
	case "${lib}" in
		libc.so.* | libm.so.* | libstdc++.so.* | libgcc_s.so.* | ld-linux-*) ;;
		*)
			echo "[ERROR] cmake links ${lib}, which the image is not guaranteed to have." >&2
			echo "        A tool layer has to be self-contained; check the vendored-dependency options above." >&2
			exit 1
			;;
	esac
done < <("${CMAKE_TARGET_TRIPLE}-objdump" -p "${INSTALL_DIR}/bin/cmake" | awk '/NEEDED/ { print $2 }')

echo "cmake ${CMAKE_VERSION} built for ${CMAKE_TARGET_TRIPLE}"
