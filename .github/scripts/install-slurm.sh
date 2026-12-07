#!/bin/bash
# Build and install Slurm headers + libslurm from source.
# Provides the development files needed for OpenMPI's --with-slurm configure option.
# Only headers and the client library are installed — no daemons or plugins.
set -euo pipefail

SLURM_VERSION="25.11.4"
SLURM_TARBALL="slurm-${SLURM_VERSION}.tar.bz2"
SLURM_URL="https://github.com/SchedMD/slurm/releases/download/slurm-25-11-4-1/${SLURM_TARBALL}"
SLURM_SHA256="237f515adcb37b99ff6cb3e1fa81691a5f7188e94c3b6b495858b4eaecf6531d"
SLURM_PREFIX="${SLURM_PREFIX:-/opt/slurm}"

# Cross-compilation. Set CROSS_HOST to a target triple (and CROSS_SYSROOT to a
# filesystem for it) to build on one architecture for another; leave both unset
# for an ordinary native build. See the openmpi-builder-cross stage in
# dockerfile/Dockerfile.tools for why: emulating this build costs hours.
CROSS_HOST="${CROSS_HOST:-}"
CROSS_SYSROOT="${CROSS_SYSROOT:-}"
CONFIGURE_ARGS=()
if [ -n "${CROSS_HOST}" ]; then
    [ -n "${CROSS_SYSROOT}" ] || { echo "[ERROR] CROSS_HOST set without CROSS_SYSROOT" >&2; exit 1; }
    CONFIGURE_ARGS+=(--host="${CROSS_HOST}" --build="$(uname -m)-pc-linux-gnu")
    export CC="${CROSS_HOST}-gcc --sysroot=${CROSS_SYSROOT}"
    export LDFLAGS="-L${CROSS_SYSROOT}/usr/lib64 -Wl,-rpath-link,${CROSS_SYSROOT}/usr/lib64 ${LDFLAGS:-}"
fi

WORKDIR="/tmp/slurm-build"
rm -rf "${WORKDIR}"
mkdir -p "${WORKDIR}"
cd "${WORKDIR}"

echo "==> Downloading Slurm ${SLURM_VERSION}..."
curl -fSL -o "${SLURM_TARBALL}" "${SLURM_URL}"

echo "==> Verifying SHA256..."
echo "${SLURM_SHA256}  ${SLURM_TARBALL}" | sha256sum -c -

echo "==> Extracting..."
tar xf "${SLURM_TARBALL}"
cd "slurm-${SLURM_VERSION}"

echo "==> Configuring (headers + libs only)..."
./configure \
    "${CONFIGURE_ARGS[@]+"${CONFIGURE_ARGS[@]}"}" \
    --prefix="${SLURM_PREFIX}" \
    --disable-debug \
    --disable-x11 \
    --disable-sview \
    --disable-slurmrestd \
    --without-rpath \
    --without-readline \
    --without-munge

echo "==> Building libslurm..."
# Build only the API library — we don't need daemons, plugins, or CLI tools.
# This produces libslurm.{a,so} which is all OpenMPI links against.
make -j"$(nproc)" -C src/api

echo "==> Installing headers and libraries to ${SLURM_PREFIX}..."
mkdir -p "${SLURM_PREFIX}/include" "${SLURM_PREFIX}/lib"

# Install headers (slurm/*.h)
cp -a slurm "${SLURM_PREFIX}/include/"

# Install libraries
cp -a src/api/.libs/libslurm.so* "${SLURM_PREFIX}/lib/"
cp -a src/api/.libs/libslurm.a   "${SLURM_PREFIX}/lib/" 2>/dev/null || true

# Guard: ensure libslurm.so has no munge runtime dependency.
# munge is only needed for Slurm daemon auth — the API library must be clean
# so that runtime containers without munge can load binaries built against it.
#
# ldd runs the loader, so it only works on a library for this machine. A cross
# build reads the same DT_NEEDED entries statically instead.
if [ -n "${CROSS_HOST}" ]; then
    NEEDED_CMD=("${CROSS_HOST}-readelf" -d "${SLURM_PREFIX}/lib/libslurm.so")
else
    NEEDED_CMD=(ldd "${SLURM_PREFIX}/lib/libslurm.so")
fi
if grep -q munge <<<"$("${NEEDED_CMD[@]}" 2>/dev/null || true)"; then
    echo "[ERROR] libslurm.so links against libmunge — runtime containers will fail to load." >&2
    exit 1
fi
echo "==> Verified: libslurm.so has no munge runtime dependency"

# Create pkgconfig for discoverability
mkdir -p "${SLURM_PREFIX}/lib/pkgconfig"
cat > "${SLURM_PREFIX}/lib/pkgconfig/slurm.pc" <<PCEOF
prefix=${SLURM_PREFIX}
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: slurm
Description: Slurm client library
Version: ${SLURM_VERSION}
Libs: -L\${libdir} -lslurm
Cflags: -I\${includedir}
PCEOF

echo "==> Cleaning up build directory..."
cd /
rm -rf "${WORKDIR}"

echo "==> Slurm ${SLURM_VERSION} headers + libs installed to ${SLURM_PREFIX}"
ls -la "${SLURM_PREFIX}/include/slurm/" "${SLURM_PREFIX}/lib/"
