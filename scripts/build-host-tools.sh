#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# Build the code generators tt-metal RUNS during its build, for the BUILD host.
#
# protoc, flatc and capnp turn schema files into C++. A cross build cannot use
# the copies CPM builds, because those are target binaries. This builds the
# same versions natively and installs them into one prefix, which the cross
# build is then pointed at with -DTT_HOST_TOOLS_DIR.
#
# Usage: scripts/build-host-tools.sh [INSTALL_PREFIX]
#   INSTALL_PREFIX defaults to $TT_HOST_TOOLS_DIR, then build/host-tools.
#
# Only the generators are built - not the runtime libraries, which are
# cross-built with everything else.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="${1:-${TT_HOST_TOOLS_DIR:-${REPO_ROOT}/build/host-tools}}"
WORK="${TT_HOST_TOOLS_WORKDIR:-${PREFIX}/.src}"
JOBS="${TT_HOST_TOOLS_JOBS:-$(nproc)}"

# These must match the versions in third_party/CMakeLists.txt: the generated
# code is compiled against the matching runtime, which is cross-built from
# there. check_pinned_version below fails the build if they drift apart.
PROTOBUF_TAG="v21.12"
FLATBUFFERS_TAG="v24.3.25"
CAPNPROTO_TAG="d135c9ca5e15219eaf131dfce1a41afdbaea9aab" # v1.2.0

DEPS_FILE="${REPO_ROOT}/third_party/CMakeLists.txt"

check_pinned_version() {
	local name="$1" tag="$2"
	if ! grep -qF -- "${tag}" "${DEPS_FILE}"; then
		echo "[ERROR] ${name} is pinned to ${tag} here, but that tag does not appear" >&2
		echo "        in ${DEPS_FILE#"${REPO_ROOT}/"}. The host generator and the" >&2
		echo "        cross-built runtime must be the same version; update both." >&2
		exit 1
	fi
}

check_pinned_version protobuf "${PROTOBUF_TAG}"
check_pinned_version flatbuffers "${FLATBUFFERS_TAG}"
check_pinned_version capnproto "${CAPNPROTO_TAG}"

mkdir -p "${PREFIX}" "${WORK}"
PREFIX="$(cd "${PREFIX}" && pwd)"
WORK="$(cd "${WORK}" && pwd)"

fetch() {
	local name="$1" url="$2" ref="$3" dir="${WORK}/$1"
	if [[ -d "${dir}/.git" ]]; then
		echo "==> ${name}: reusing ${dir}"
		return 0
	fi
	echo "==> ${name}: cloning ${ref}"
	rm -rf "${dir}"
	git init -q "${dir}"
	git -C "${dir}" remote add origin "${url}"
	git -C "${dir}" fetch -q --depth 1 origin "${ref}"
	git -C "${dir}" checkout -q FETCH_HEAD
	git -C "${dir}" submodule update -q --init --recursive --depth 1
}

build() {
	local name="$1"
	shift
	echo "==> ${name}: configuring"
	cmake -S "${WORK}/${name}" -B "${WORK}/${name}/build-host" \
		-DCMAKE_BUILD_TYPE=Release \
		-DCMAKE_INSTALL_PREFIX="${PREFIX}" \
		-DCMAKE_POSITION_INDEPENDENT_CODE=ON \
		-DBUILD_SHARED_LIBS=OFF \
		-DBUILD_TESTING=OFF \
		"$@" > /dev/null
	echo "==> ${name}: building"
	cmake --build "${WORK}/${name}/build-host" --parallel "${JOBS}" > /dev/null
	echo "==> ${name}: installing into ${PREFIX}"
	cmake --install "${WORK}/${name}/build-host" > /dev/null
}

fetch protobuf https://github.com/protocolbuffers/protobuf.git "${PROTOBUF_TAG}"
build protobuf \
	-Dprotobuf_BUILD_TESTS=OFF \
	-Dprotobuf_BUILD_EXAMPLES=OFF \
	-Dprotobuf_INSTALL=ON

fetch flatbuffers https://github.com/google/flatbuffers.git "${FLATBUFFERS_TAG}"
build flatbuffers \
	-DFLATBUFFERS_BUILD_FLATC=ON \
	-DFLATBUFFERS_BUILD_TESTS=OFF \
	-DFLATBUFFERS_BUILD_FLATLIB=OFF \
	-DFLATBUFFERS_SKIP_MONSTER_EXTRA=ON \
	-DFLATBUFFERS_STRICT_MODE=OFF

fetch capnproto https://github.com/capnproto/capnproto.git "${CAPNPROTO_TAG}"
build capnproto \
	-DBUILD_TESTING=OFF \
	-DCAPNP_LITE=OFF \
	-DCMAKE_CXX_EXTENSIONS=ON

missing=()
for tool in protoc flatc capnp capnpc-c++; do
	[[ -x "${PREFIX}/bin/${tool}" ]] || missing+=("${tool}")
done
if [[ ${#missing[@]} -gt 0 ]]; then
	echo "[ERROR] host tools missing after build: ${missing[*]}" >&2
	exit 1
fi

echo
echo "Host tools installed in ${PREFIX}:"
for tool in protoc flatc capnp capnpc-c++; do
	printf '  %-12s %s\n' "${tool}" "$("${PREFIX}/bin/${tool}" --version 2>&1 | head -1)"
done
echo
echo "Pass this to the cross build:"
echo "  -DTT_HOST_TOOLS_DIR=${PREFIX}"
