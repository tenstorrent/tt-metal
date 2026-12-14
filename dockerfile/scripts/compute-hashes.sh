#!/bin/bash
# Compute SHA256 hashes for tool downloads. Use when updating versions in
# Dockerfile.tools.
#
# Versions are read OUT of Dockerfile.tools rather than repeated here, so there
# is nothing to keep in sync: bump the ARG, run this, paste the hashes back.
#
# Tools that ship one binary per architecture print one hash per architecture,
# named exactly as the ARG that holds it. Everything else is built from source
# and has a single architecture-independent tarball.
#
# Usage: dockerfile/scripts/compute-hashes.sh [TOOL ...]
#   With no arguments, every tool. Run from the repository root.

set -euo pipefail

DOCKERFILE="dockerfile/Dockerfile.tools"
if [[ ! -f "${DOCKERFILE}" ]]; then
	echo "ERROR: run this from the repository root (${DOCKERFILE} not found)" >&2
	exit 1
fi

TMPDIR=$(mktemp -d)
trap 'rm -rf "${TMPDIR}"' EXIT

if command -v sha256sum &> /dev/null; then
	SHA_CMD=(sha256sum)
elif command -v shasum &> /dev/null; then
	SHA_CMD=(shasum -a 256)
else
	echo "ERROR: Neither sha256sum nor shasum found" >&2
	exit 1
fi

# The version Dockerfile.tools actually declares; the environment can still
# override it to check a version before committing to it.
arg_value() {
	local name="$1" from_env
	from_env="${!name:-}"
	if [[ -n "${from_env}" ]]; then
		printf '%s' "${from_env}"
		return
	fi
	grep -E "^ARG ${name}=" "${DOCKERFILE}" | head -1 | cut -d= -f2-
}

# Prints "<ARG name>=<sha256>", or a note when that architecture has no build.
hash_url() {
	local arg_name="$1" url="$2" dest
	dest="${TMPDIR}/$(printf '%s' "${arg_name}" | tr '[:upper:]' '[:lower:]')"
	if ! curl -fsSL -o "${dest}" "${url}" 2> /dev/null; then
		echo "# ${arg_name}=  # not published: ${url}"
		return
	fi
	echo "${arg_name}=$("${SHA_CMD[@]}" "${dest}" | cut -d' ' -f1)"
}

want() {
	[[ $# -eq 0 ]] && return 0
	local tool="$1"
	shift
	[[ $# -eq 0 ]] && return 0
	local requested
	for requested in "$@"; do
		[[ "${requested}" == "${tool}" ]] && return 0
	done
	return 1
}

# Docker's spelling, which is what the ARG suffixes use.
ARCHES=(amd64 arm64 riscv64)
# Some projects name their downloads with uname's spelling instead.
uname_arch() {
	case "$1" in
		amd64) echo x86_64 ;;
		arm64) echo aarch64 ;;
		riscv64) echo riscv64 ;;
	esac
}

echo "Computing SHA256 hashes from ${DOCKERFILE}..."
echo "=============================================="
echo ""

#############################################################
# Per-architecture downloads
#############################################################

if want ccache "$@"; then
	V="$(arg_value CCACHE_VERSION)"
	echo "# ccache ${V}"
	for a in "${ARCHES[@]}"; do
		hash_url "CCACHE_SHA256_$(echo "${a}" | tr '[:lower:]' '[:upper:]')" \
			"https://github.com/ccache/ccache/releases/download/v${V}/ccache-${V}-linux-$(uname_arch "${a}")-glibc.tar.xz"
	done
	echo ""

	# The helper's version is not an ARG; it is pinned in install-ccache.sh.
	V="${STORAGE_HELPER_VERSION:-$(grep -E '^STORAGE_HELPER_VERSION=' \
		dockerfile/scripts/install-ccache.sh | head -1 | sed -E 's/.*:-([^}]*)\}.*/\1/')}"
	echo "# ccache-storage-s3 ${V}"
	for a in "${ARCHES[@]}"; do
		hash_url "STORAGE_HELPER_SHA256_$(echo "${a}" | tr '[:lower:]' '[:upper:]')" \
			"https://github.com/blozano-tt/ccache-storage-s3-go/releases/download/v${V}/ccache-storage-s3-go-${V}-linux-${a}.tar.gz"
	done
	echo ""
fi

if want mold "$@"; then
	V="$(arg_value MOLD_VERSION)"
	echo "# mold ${V}"
	for a in "${ARCHES[@]}"; do
		hash_url "MOLD_SHA256_$(echo "${a}" | tr '[:lower:]' '[:upper:]')" \
			"https://github.com/rui314/mold/releases/download/v${V}/mold-${V}-$(uname_arch "${a}")-linux.tar.gz"
	done
	echo ""
fi

if want cmake "$@"; then
	V="$(arg_value CMAKE_VERSION)"
	echo "# cmake ${V}"
	# Kitware publishes x86_64 and aarch64 binaries only, so riscv64 builds
	# cmake from source instead - see install-cmake-cross.sh. That is why the
	# riscv64 hash below is the SOURCE tarball's, under a different ARG name.
	for a in amd64 arm64; do
		hash_url "CMAKE_SHA256_$(echo "${a}" | tr '[:lower:]' '[:upper:]')" \
			"https://github.com/Kitware/CMake/releases/download/v${V}/cmake-${V}-linux-$(uname_arch "${a}").tar.gz"
	done
	hash_url "CMAKE_SOURCE_SHA256" \
		"https://github.com/Kitware/CMake/releases/download/v${V}/cmake-${V}.tar.gz"
	echo ""
fi

if want yq "$@"; then
	V="$(arg_value YQ_VERSION)"
	echo "# yq ${V}"
	for a in "${ARCHES[@]}"; do
		hash_url "YQ_SHA256_$(echo "${a}" | tr '[:lower:]' '[:upper:]')" \
			"https://github.com/mikefarah/yq/releases/download/${V}/yq_linux_${a}"
	done
	echo ""
fi

if want oras "$@"; then
	V="$(arg_value ORAS_VERSION)"
	echo "# oras ${V}"
	for a in "${ARCHES[@]}"; do
		hash_url "ORAS_SHA256_$(echo "${a}" | tr '[:lower:]' '[:upper:]')" \
			"https://github.com/oras-project/oras/releases/download/v${V}/oras_${V}_linux_${a}.tar.gz"
	done
	echo ""
fi

# oras is pinned twice: as the ARGs above for the oras tool image, and again
# in .github/scripts/manual-docker-bake.sh, which downloads it directly when
# no tool image is passed. The hashes are the same tarballs, so the block
# above covers both - paste them into each file.

if want syft "$@"; then
	# syft has no tool image, so its version lives in manual-docker-bake.sh
	# rather than in an ARG - same situation as the ccache storage helper.
	V="${SYFT_VERSION:-$(grep -E '^SYFT_VERSION=' \
		.github/scripts/manual-docker-bake.sh | head -1 | sed -E 's/.*:-([^}]*)\}.*/\1/')}"
	echo "# syft ${V}"
	for a in "${ARCHES[@]}"; do
		hash_url "SYFT_SHA256_$(echo "${a}" | tr '[:lower:]' '[:upper:]')" \
			"https://github.com/anchore/syft/releases/download/${V}/syft_${V#v}_linux_${a}.tar.gz"
	done
	echo ""
fi

if want doxygen "$@"; then
	V="$(arg_value DOXYGEN_VERSION)"
	echo "# doxygen ${V}"
	# The published binary is x86_64 only; every other architecture builds the
	# source tarball, so both hashes matter.
	hash_url DOXYGEN_SHA256 "https://www.doxygen.nl/files/doxygen-${V}.linux.bin.tar.gz"
	hash_url DOXYGEN_SOURCE_SHA256 "https://www.doxygen.nl/files/doxygen-${V}.src.tar.gz"
	echo ""
fi

#############################################################
# Architecture-independent source tarballs
#############################################################

if want clangbuildanalyzer "$@"; then
	V="$(arg_value CLANGBUILDANALYZER_VERSION)"
	echo "# ClangBuildAnalyzer ${V}"
	hash_url CLANGBUILDANALYZER_SHA256 \
		"https://github.com/aras-p/ClangBuildAnalyzer/archive/refs/tags/v${V}.tar.gz"
	echo ""
fi

if want iwyu "$@"; then
	V="$(arg_value IWYU_VERSION)"
	echo "# include-what-you-use ${V}"
	echo "# (IWYU_LLVM_MAJOR in ${DOCKERFILE} has to move with this - 0.24 is the clang-20 release)"
	hash_url IWYU_SHA256 \
		"https://github.com/include-what-you-use/include-what-you-use/archive/refs/tags/${V}.tar.gz"
	echo ""
fi

if want gdb "$@"; then
	V="$(arg_value GDB_VERSION)"
	echo "# gdb ${V}"
	hash_url GDB_SHA256 "https://mirror.csclub.uwaterloo.ca/gnu/gdb/gdb-${V}.tar.xz"
	echo ""
fi

if want zstd "$@"; then
	V="$(arg_value ZSTD_VERSION)"
	echo "# zstd ${V}"
	hash_url ZSTD_SHA256 \
		"https://github.com/facebook/zstd/releases/download/v${V}/zstd-${V}.tar.gz"
	echo ""
fi

if want curl "$@"; then
	V="$(arg_value CURL_VERSION)"
	echo "# curl ${V}"
	hash_url CURL_SHA256 "https://curl.se/download/curl-${V}.tar.gz"
	echo ""

	V="$(arg_value OPENSSL_VERSION)"
	echo "# OpenSSL ${V} (statically linked into curl - see install-curl.sh)"
	hash_url OPENSSL_SHA256 \
		"https://github.com/openssl/openssl/releases/download/openssl-${V}/openssl-${V}.tar.gz"
	echo ""
fi

if want openmpi "$@"; then
	echo "# OpenMPI: integrity is a git commit SHA, not a tarball hash."
	echo "#   git ls-remote --refs https://github.com/open-mpi/ompi.git <new-tag>"
	echo "#   annotated tags need dereferencing: git clone --branch <tag> --depth 1 && git rev-parse HEAD"
	echo "# OMPI_COMMIT_SHA=$(arg_value OMPI_COMMIT_SHA)"
	echo ""
fi

if want sfpi "$@"; then
	echo "# sfpi: version and hashes come from tt_metal/sfpi-version, not ${DOCKERFILE}."
	echo "#   grep _debian_deb_hash tt_metal/sfpi-version"
	echo ""
fi

echo "=============================================="
echo "Paste these into the ARG declarations in ${DOCKERFILE}."
echo "A commented-out line means that architecture has no published build;"
echo "leave the ARG empty so the install script fails with an explanation"
echo "rather than installing the wrong thing."
