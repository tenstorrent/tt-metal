#!/bin/bash
# Build UCX from the release tarball, configured for Broadcom RoCE (generic verbs).
# Used by Dockerfile.tools to give the OpenMPI build something to point --with-ucx at.
# Output is installed under ${UCX_PREFIX} (default /opt/ucx-<version>).
#
# The transport set is deliberate: bnxt_re is a stock rdma-core provider, so RoCE runs
# through rc_verbs/ud_verbs. --with-verbs/--with-rc/--with-ud/--with-rdmacm are the four
# load-bearing options; without them UCX still builds but comes up with only self/tcp/sysv
# and osc/ucx would silently run at TCP speed. Everything mlx5-specific is switched OFF so
# configure cannot pick up Mellanox direct-verbs headers if they are present in the builder.
set -euo pipefail

UCX_VERSION="${UCX_VERSION:-1.22.0}"
INSTALL_DIR="${INSTALL_DIR:-/opt}"
UCX_PREFIX="${UCX_PREFIX:-${INSTALL_DIR}/ucx-${UCX_VERSION}}"
UCX_SHA256="${UCX_SHA256:-}"
UCX_JOBS="${UCX_JOBS:-4}"

# Cross-compilation. Set CROSS_HOST to a target triple and CROSS_SYSROOT to a
# filesystem for it to build on one architecture for another; leave both unset
# for an ordinary native build. riscv64 uses this because emulating the build
# costs hours - see the openmpi-builder-cross stage in Dockerfile.tools.
CROSS_HOST="${CROSS_HOST:-}"
CROSS_SYSROOT="${CROSS_SYSROOT:-}"
CONFIGURE_ARGS=()
if [ -n "${CROSS_HOST}" ]; then
    [ -n "${CROSS_SYSROOT}" ] || { echo "[ERROR] CROSS_HOST set without CROSS_SYSROOT" >&2; exit 1; }
    CONFIGURE_ARGS+=(--host="${CROSS_HOST}" --build="$(uname -m)-pc-linux-gnu")
    export CC="${CROSS_HOST}-gcc --sysroot=${CROSS_SYSROOT}"
    export CXX="${CROSS_HOST}-g++ --sysroot=${CROSS_SYSROOT}"
    export LDFLAGS="-L${CROSS_SYSROOT}/usr/lib64 -Wl,-rpath-link,${CROSS_SYSROOT}/usr/lib64 ${LDFLAGS:-}"
fi

# --with-verbs and --with-rdmacm are checked by looking for a header on disk
# rather than by compiling anything, so they default to /usr - the BUILD
# machine's /usr in a cross build, where rdma/rdma_cma.h is not. --sysroot
# cannot help with a plain file test, so point them at the sysroot explicitly.
# Native builds pass them bare, exactly as before.
VERBS_PATH_ARG="--with-verbs"
RDMACM_PATH_ARG="--with-rdmacm"
if [ -n "${CROSS_HOST}" ]; then
    VERBS_PATH_ARG="--with-verbs=${CROSS_SYSROOT}/usr"
    RDMACM_PATH_ARG="--with-rdmacm=${CROSS_SYSROOT}/usr"
fi

TARBALL="ucx-${UCX_VERSION}.tar.gz"
URL="https://github.com/openucx/ucx/releases/download/v${UCX_VERSION}/${TARBALL}"

echo "Building UCX ${UCX_VERSION} to ${UCX_PREFIX}..."

WORKDIR="/tmp/ucx-src"
rm -rf "${WORKDIR}"
mkdir -p "${WORKDIR}"
cd "${WORKDIR}"

curl -fsSL -o "${TARBALL}" "${URL}"

if [ -n "${UCX_SHA256}" ]; then
    echo "${UCX_SHA256}  ${TARBALL}" | sha256sum -c -
    echo "==> Verified ${TARBALL} against UCX_SHA256"
else
    # Every other tool in Dockerfile.tools pins a hash (see ZSTD_SHA256). This one is
    # unpinned until someone fills in ARG UCX_SHA256, and says so rather than pretending.
    echo "[WARNING] UCX_SHA256 is empty -- ${TARBALL} was NOT checksum-verified." >&2
    echo "[WARNING] Pin it: sha256sum ${TARBALL}, then set ARG UCX_SHA256 in Dockerfile.tools." >&2
fi

tar xf "${TARBALL}"
cd "ucx-${UCX_VERSION}"

# The release tarball ships a pre-generated configure, so there is no autogen.sh step and
# none of the autoconf/automake/libtool build deps a git clone would need.

# It also ships config.guess and config.sub from 2013, which predate riscv64
# entirely: configure stops at "cannot guess build type", and passing --build
# does not help because config.sub rejects riscv64-linux-gnu as well. Replace
# the pair with the build machine's own copies, which the distribution keeps
# current. Only done when the vendored pair cannot identify this machine, so
# every architecture that already configures is left exactly as it was.
# The same pair is too old for a riscv64 --host even on a build machine it can
# identify: config.guess answers x86_64 happily and configure then stops at
# "config.sub riscv64-linux-gnu failed". So test whichever question this build
# actually asks of them.
aux_too_old() {
    ./config.guess > /dev/null 2>&1 || return 0
    if [ -n "${CROSS_HOST}" ] && ! ./config.sub "${CROSS_HOST}" > /dev/null 2>&1; then
        return 0
    fi
    return 1
}

if aux_too_old; then
    echo "==> Vendored config.guess/config.sub are too old for this build; refreshing"
    for aux in config.guess config.sub; do
        found=""
        for candidate in \
            /usr/share/automake-*/"${aux}" \
            /usr/share/libtool/build-aux/"${aux}" \
            /usr/share/misc/"${aux}"; do
            if [ -f "${candidate}" ]; then
                found="${candidate}"
                break
            fi
        done
        if [ -z "${found}" ]; then
            echo "[ERROR] No system ${aux} to copy from. Install automake or libtool" >&2
            echo "        in the builder stage, or UCX cannot be configured here." >&2
            exit 1
        fi
        cp "${found}" "${aux}"
        chmod +x "${aux}"
        echo "    ${aux} <- ${found}"
    done
    # If they still cannot answer, stop here rather than let configure fall back
    # to something plausible and wrong.
    if aux_too_old; then
        echo "[ERROR] Even refreshed, config.guess/config.sub cannot describe this build." >&2
        echo "        build machine: $(./config.guess 2>&1 || true)" >&2
        [ -n "${CROSS_HOST}" ] && echo "        target: $(./config.sub "${CROSS_HOST}" 2>&1 || true)" >&2
        exit 1
    fi
    echo "    build type: $(./config.guess)"
    [ -n "${CROSS_HOST}" ] && echo "    host type:  $(./config.sub "${CROSS_HOST}")"
fi

./configure \
    "${CONFIGURE_ARGS[@]+"${CONFIGURE_ARGS[@]}"}" \
    --prefix="${UCX_PREFIX}" \
    --enable-mt \
    --enable-cma \
    "${VERBS_PATH_ARG}" \
    --with-rc \
    --with-ud \
    "${RDMACM_PATH_ARG}" \
    --without-mlx5 \
    --without-devx \
    --without-dc \
    --without-dm \
    --without-gga \
    --without-ib-hw-tm \
    --without-efa \
    --without-cuda \
    --without-rocm \
    --without-ze \
    --without-gaudi \
    --without-java \
    --without-go \
    --disable-doxygen-doc

make -j"${UCX_JOBS}"
make install -j"${UCX_JOBS}"
cd /
rm -rf "${WORKDIR}"

# GUARD: verbs is the whole point. A UCX without rc_verbs builds and installs cleanly and
# then runs everything over TCP, which looks like a working RDMA run at one tenth the
# bandwidth -- so fail the image build here rather than ship that.
if ! { [ -e "${UCX_PREFIX}/lib/ucx/libuct_ib.so" ] || [ -e "${UCX_PREFIX}/lib/ucx/libuct_ib.a" ] || [ -e "${UCX_PREFIX}/lib64/ucx/libuct_ib.so" ] || [ -e "${UCX_PREFIX}/lib64/ucx/libuct_ib.a" ]; }; then
    echo "[ERROR] ${UCX_PREFIX}/lib{,64}/ucx/libuct_ib.* is missing: UCX built without verbs." >&2
    echo "[ERROR] libibverbs-devel / librdmacm-devel are required in the builder stage." >&2
    exit 1
fi
echo "==> Verified: uct_ib module present (verbs support built)"

echo "UCX ${UCX_VERSION} installed to ${UCX_PREFIX}"
# ucx_info is a target binary, so only a native build can run it.
if [ -z "${CROSS_HOST}" ] && [ -x "${UCX_PREFIX}/bin/ucx_info" ]; then
    "${UCX_PREFIX}/bin/ucx_info" -v || true
fi
