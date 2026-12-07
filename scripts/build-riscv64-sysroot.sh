#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# Build a riscv64 Linux sysroot for cross-compiling tt-metal.
#
# The cross toolchain needs riscv64 headers and libraries to compile and link
# against: libstdc++ and the startup files, plus every -dev package tt-metal
# links. Either way the target distribution's own package manager assembles
# them, so the set is self-consistent; the two backends differ only in how
# much of that distribution has to run.
#
#   apt     (default) Point a private, hermetic apt at ports.ubuntu.com and
#           let it resolve and download the riscv64 packages, then unpack
#           them. Nothing riscv64 is ever executed, so this needs neither
#           docker nor emulation and runs in about a minute. It is what CI
#           uses, where the build runs inside a container with no docker.
#
#   docker  Install the packages inside a riscv64 container under binfmt
#           emulation and export the filesystem. Slower, and needs a docker
#           daemon with riscv64 registered, but it exercises apt's own
#           maintainer scripts, so it is the cross-check when the apt backend
#           produces something that looks wrong.
#
# The result is a directory, cacheable as a tarball between CI runs, that is
# passed to the build as -DTT_RISCV64_SYSROOT.
#
# Usage: scripts/build-riscv64-sysroot.sh [OUTPUT_DIR] [--backend apt|docker]
#   OUTPUT_DIR defaults to $RISCV64_SYSROOT, then /opt/riscv64-sysroot.
#
# The docker backend needs riscv64 emulation registered:
#   docker run --privileged --rm tonistiigi/binfmt --install riscv64

set -euo pipefail

OUT=""
BACKEND="${SYSROOT_BACKEND:-apt}"
while [[ $# -gt 0 ]]; do
	case "$1" in
		--backend)
			BACKEND="${2:?--backend requires apt or docker}"
			shift 2
			;;
		--backend=*)
			BACKEND="${1#*=}"
			shift
			;;
		-*)
			echo "[ERROR] Unknown option: $1" >&2
			exit 1
			;;
		*)
			OUT="$1"
			shift
			;;
	esac
done
OUT="${OUT:-${RISCV64_SYSROOT:-/opt/riscv64-sysroot}}"
case "${BACKEND}" in
	apt | docker) ;;
	*)
		echo "[ERROR] Unknown backend '${BACKEND}' (expected apt or docker)" >&2
		exit 1
		;;
esac

UBUNTU_VERSION="${UBUNTU_VERSION:-24.04}"
IMAGE_TAG="tt-riscv64-sysroot:${UBUNTU_VERSION}"

# ports.ubuntu.com is indexed by suite name, not version number.
case "${UBUNTU_VERSION}" in
	22.04) SUITE=jammy ;;
	24.04) SUITE=noble ;;
	*)
		echo "[ERROR] No suite name recorded for Ubuntu ${UBUNTU_VERSION}." >&2
		echo "        Add it to the case above in $(basename "$0")." >&2
		exit 1
		;;
esac

# Python matters here: nanobind compiles the bindings against the target's
# Python headers, and the wheel is tagged for the target, so the host's Python
# is the wrong one in both cases.
# libstdc++'s dev package is versioned with the suite's default GCC.
case "${SUITE}" in
	jammy) LIBSTDCXX_DEV=libstdc++-11-dev ;;
	noble) LIBSTDCXX_DEV=libstdc++-14-dev ;;
esac

PACKAGES=(
	g++
	libc6-dev
	"${LIBSTDCXX_DEV}"
	libatomic1
	libcapstone-dev
	libhwloc-dev
	libnuma-dev
	libssl-dev
	libtbb-dev
	python3-dev
	zlib1g-dev
)

WORKDIR="$(mktemp -d)"
cleanup() { rm -rf "${WORKDIR}"; }
trap cleanup EXIT

mkdir -p "${OUT}"
if [[ -n "$(ls -A "${OUT}" 2> /dev/null)" ]]; then
	echo "[ERROR] ${OUT} is not empty. Remove it first, so a stale sysroot" >&2
	echo "        cannot be silently mixed with a new one." >&2
	exit 1
fi

# ---------------------------------------------------------------------------
# apt backend: a private apt that resolves riscv64 packages and unpacks them.
#
# Every path apt would normally read or write is redirected into a temporary
# directory, including apt.conf and apt.conf.d. That is what makes it safe to
# run on a developer's own machine: it installs nothing, and it cannot pick up
# a host APT::Architectures that would make it resolve for the wrong machine.
# The empty status file is what tells apt nothing is installed yet, so it
# downloads the whole dependency closure rather than just the top-level names.
# ---------------------------------------------------------------------------
build_sysroot_apt() {
	local aptroot keyring
	aptroot="${WORKDIR}/apt"
	keyring=/usr/share/keyrings/ubuntu-archive-keyring.gpg

	for tool in apt-get dpkg-deb; do
		if ! command -v "${tool}" > /dev/null; then
			echo "[ERROR] The apt backend needs ${tool}, which is not on PATH." >&2
			echo "        Use --backend docker on a non-Debian host." >&2
			exit 1
		fi
	done
	if [[ ! -f "${keyring}" ]]; then
		echo "[ERROR] ${keyring} is missing; install ubuntu-keyring." >&2
		exit 1
	fi

	mkdir -p "${aptroot}"/{etc,lists/partial,cache/archives/partial}
	: > "${aptroot}/status"

	{
		for pocket in "" -updates -security; do
			echo "deb [arch=riscv64 signed-by=${keyring}] http://ports.ubuntu.com/ubuntu-ports ${SUITE}${pocket} main universe"
		done
	} > "${aptroot}/etc/sources.list"

	local apt_opts=(
		-o "Dir::Etc::main=/dev/null"
		-o "Dir::Etc::parts=/dev/null"
		-o "Dir::Etc::sourcelist=${aptroot}/etc/sources.list"
		-o "Dir::Etc::sourceparts=/dev/null"
		-o "Dir::Etc::preferences=/dev/null"
		-o "Dir::Etc::preferencesparts=/dev/null"
		-o "Dir::State::lists=${aptroot}/lists"
		-o "Dir::State::status=${aptroot}/status"
		-o "Dir::Cache=${aptroot}/cache"
		-o "APT::Architecture=riscv64"
		-o "Acquire::Languages=none"
	)

	echo "==> Resolving riscv64 packages from ports.ubuntu.com (${SUITE})"
	apt-get "${apt_opts[@]}" update
	apt-get "${apt_opts[@]}" install -y --no-install-recommends --download-only "${PACKAGES[@]}"

	local count=0
	shopt -s nullglob
	for deb in "${aptroot}"/cache/archives/*.deb; do
		dpkg-deb -x "${deb}" "${OUT}"
		count=$((count + 1))
	done
	shopt -u nullglob
	if [[ "${count}" -eq 0 ]]; then
		echo "[ERROR] apt downloaded no packages." >&2
		exit 1
	fi
	echo "    unpacked ${count} packages"

	# Unpacking debs by hand skips the usr-merge a real install already has,
	# and the sysroot needs it either way: glibc's libc.so is a linker script
	# naming an ABSOLUTE /lib/<triple>/libc.so.6, which the linker resolves
	# against the sysroot. Ubuntu 22.04 ships that file under /lib and 24.04
	# under /usr/lib, so one release needs the files moved and the other only
	# needs the symlink. Both end up with /lib -> usr/lib.
	local d
	for d in lib lib64; do
		if [[ -d "${OUT}/${d}" && ! -L "${OUT}/${d}" ]]; then
			mkdir -p "${OUT}/usr/${d}"
			cp -a "${OUT}/${d}/." "${OUT}/usr/${d}/"
			rm -rf "${OUT:?}/${d}"
			ln -s "usr/${d}" "${OUT}/${d}"
			echo "    merged /${d} into /usr/${d}"
		elif [[ ! -e "${OUT}/${d}" && -d "${OUT}/usr/${d}" ]]; then
			ln -s "usr/${d}" "${OUT}/${d}"
			echo "    linked /${d} -> usr/${d}"
		fi
	done
}

# ---------------------------------------------------------------------------
# docker backend: let a riscv64 container install the packages, then export it.
# ---------------------------------------------------------------------------
build_sysroot_docker() {
	# Not a pipeline: under pipefail the exit status of a short-circuiting
	# grep -q races with the left-hand command's (shellcheck SC2337).
	if ! grep -q 'linux/riscv64' <<< "$(docker buildx inspect --bootstrap 2> /dev/null || true)"; then
		echo "[ERROR] This docker builder cannot build linux/riscv64." >&2
		echo "        Register emulation first:" >&2
		echo "          docker run --privileged --rm tonistiigi/binfmt --install riscv64" >&2
		exit 1
	fi

	cat > "${WORKDIR}/Dockerfile" <<DOCKEREOF
FROM ubuntu:${UBUNTU_VERSION}
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \\
    && apt-get install -y --no-install-recommends ${PACKAGES[*]} \\
    && rm -rf /var/lib/apt/lists/*
DOCKEREOF

	echo "==> Building riscv64 rootfs (apt runs emulated; this takes a while)"
	docker buildx build --platform linux/riscv64 --load -t "${IMAGE_TAG}" "${WORKDIR}"

	echo "==> Exporting to ${OUT}"
	local container
	container="$(docker create --platform linux/riscv64 "${IMAGE_TAG}" /bin/true)"
	trap 'docker rm -f "${container}" > /dev/null 2>&1 || true; cleanup' EXIT
	# Only the parts a sysroot needs. /usr/share alone is most of the image size
	# and none of it is read by the compiler.
	docker export "${container}" \
		| tar -x -C "${OUT}" --no-same-owner \
			usr/include usr/lib usr/lib64 lib lib64 2> /dev/null || true
}

"build_sysroot_${BACKEND}"

# A sysroot is only ever read by a compiler and a linker running on the HOST.
# Everything here is either a riscv64 executable the host cannot run or
# documentation, and together they are a third of the size.
echo "==> Pruning what a cross compiler never reads"
before="$(du -sm "${OUT}" | cut -f1)"
rm -rf \
	"${OUT:?}"/usr/bin \
	"${OUT:?}"/usr/sbin \
	"${OUT:?}"/usr/libexec \
	"${OUT:?}"/bin \
	"${OUT:?}"/sbin \
	"${OUT:?}"/usr/share/{doc,man,locale,info,lintian,bug,javascript}
echo "    ${before}M -> $(du -sm "${OUT}" | cut -f1)M"

# nanobind compiles against the target's Python headers, so a sysroot without
# them builds everything except the bindings and fails late.
if ! compgen -G "${OUT}/usr/include/python3*/Python.h" > /dev/null; then
	echo "[ERROR] Sysroot has no Python headers; the bindings cannot be built." >&2
	exit 1
fi

for probe in usr/include/stdio.h usr/lib/riscv64-linux-gnu/libc.so.6; do
	if [[ ! -e "${OUT}/${probe}" ]]; then
		echo "[ERROR] Sysroot looks incomplete: ${OUT}/${probe} is missing." >&2
		exit 1
	fi
done

# Absolute symlinks inside the rootfs point outside the sysroot once it is
# unpacked somewhere else, so the linker follows them to the HOST's libraries.
# Rewrite them to be relative to the sysroot root.
echo "==> Rewriting absolute symlinks to stay inside the sysroot"
rewritten=0
while IFS= read -r -d '' link; do
	target="$(readlink "${link}")"
	[[ "${target}" == /* ]] || continue
	depth="$(dirname "${link#"${OUT}/"}" | tr -cd '/' | wc -c)"
	prefix=""
	for ((i = 0; i <= depth; i++)); do prefix="../${prefix}"; done
	ln -sfn "${prefix}${target#/}" "${link}"
	rewritten=$((rewritten + 1))
done < <(find "${OUT}" -type l -print0)
echo "    rewrote ${rewritten} symlinks"

echo
echo "riscv64 sysroot ready: ${OUT} ($(du -sh "${OUT}" | cut -f1))"
echo
echo "Pass this to the cross build:"
echo "  -DTT_RISCV64_SYSROOT=${OUT}"
