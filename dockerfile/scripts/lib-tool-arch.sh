#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# Shared architecture helpers for the tool install scripts.
#
# Sourced, never executed. Callers set TARGET_ARCH (normally from Docker's
# automatic TARGETARCH build arg); it falls back to the builder's own uname,
# which is what a plain `docker build` without Bake gets.
#
# Upstreams disagree on how to spell an architecture - Docker says amd64/arm64,
# most release tarballs say x86_64/aarch64 - so callers ask for the spelling
# their download URL needs instead of one name being forced on all of them.

# Docker spelling: amd64 | arm64 | riscv64
tool_arch() {
	local raw="${TARGET_ARCH:-}"
	[[ -n "${raw}" ]] || raw="$(uname -m)"
	case "${raw}" in
		x86_64 | amd64) printf '%s' "amd64" ;;
		aarch64 | arm64) printf '%s' "arm64" ;;
		riscv64) printf '%s' "riscv64" ;;
		*)
			echo "[ERROR] Unsupported architecture: ${raw}" >&2
			return 1
			;;
	esac
}

# uname spelling: x86_64 | aarch64 | riscv64
tool_arch_uname() {
	local arch
	arch="$(tool_arch)" || return 1
	case "${arch}" in
		amd64) printf '%s' "x86_64" ;;
		arm64) printf '%s' "aarch64" ;;
		riscv64) printf '%s' "riscv64" ;;
	esac
}

# Resolve a per-architecture checksum.
#
#   tool_checksum MOLD_SHA256
#
# returns $MOLD_SHA256 when set - the escape hatch for a one-off local build -
# and otherwise $MOLD_SHA256_AMD64 / _ARM64 / _RISCV64 for the target
# architecture. A tool with no upstream build for this architecture has no
# such variable, and failing here is the point: it stops a build that would
# otherwise install a binary of the wrong architecture.
tool_checksum() {
	local base="${1:?tool_checksum requires a variable name}"
	local arch var value

	value="${!base:-}"
	if [[ -n "${value}" ]]; then
		printf '%s' "${value}"
		return 0
	fi

	arch="$(tool_arch)" || return 1
	var="${base}_$(printf '%s' "${arch}" | tr '[:lower:]' '[:upper:]')"
	value="${!var:-}"
	if [[ -z "${value}" ]]; then
		echo "[ERROR] No ${base} is recorded for ${arch}." >&2
		echo "        ${var} is unset, which usually means this tool publishes no" >&2
		echo "        ${arch} build. Add the hash to dockerfile/Dockerfile.tools," >&2
		echo "        or set ${base} explicitly to override." >&2
		return 1
	fi
	printf '%s' "${value}"
}
