#!/bin/bash
# Build OpenMPI from source with ULFM (User Level Fault Mitigation) support.
# Used by Dockerfile.tools to produce a pre-built OpenMPI layer for manylinux.
# Output is installed under ${OMPI_PREFIX} (default /opt/openmpi-<tag>-ulfm).
set -euo pipefail

OMPI_VERSION="${OMPI_VERSION:-v5.0.7}"
INSTALL_DIR="${INSTALL_DIR:-/opt}"
OMPI_PREFIX="${INSTALL_DIR}/openmpi-${OMPI_VERSION}-ulfm"

# Cross-compilation. Set CROSS_HOST to a target triple and CROSS_SYSROOT to a
# filesystem for it to build on one architecture for another; leave both unset
# for an ordinary native build. riscv64 uses this: emulated, this build took
# 1h57m on 20 cores, almost all of it in autogen.pl and configure, which are
# thousands of tiny compile-and-run probes - exactly what QEMU is worst at.
CROSS_HOST="${CROSS_HOST:-}"
CROSS_SYSROOT="${CROSS_SYSROOT:-}"
CONFIGURE_ARGS=()
if [ -n "${CROSS_HOST}" ]; then
    [ -n "${CROSS_SYSROOT}" ] || { echo "[ERROR] CROSS_HOST set without CROSS_SYSROOT" >&2; exit 1; }
    CONFIGURE_ARGS+=(--host="${CROSS_HOST}" --build="$(uname -m)-pc-linux-gnu")
    # MPI's Fortran bindings cannot be configured without running target
    # binaries: configure measures the Fortran types by compiling and
    # executing probes, and stops at "Can not determine size of CHARACTER when
    # cross-compiling". The alternative is to assert those sizes by hand, and
    # a wrong one is an ABI break that nothing would catch, so the riscv64
    # OpenMPI ships without Fortran bindings instead. tt-metal has no Fortran
    # at all - no sources, no mpif.h, no mpi_f08 - and upstream's own riscv64
    # workflow disables them the same way. amd64 and arm64 build natively and
    # keep theirs.
    CONFIGURE_ARGS+=(--disable-mpi-fortran)
    export CC="${CROSS_HOST}-gcc --sysroot=${CROSS_SYSROOT}"
    export CXX="${CROSS_HOST}-g++ --sysroot=${CROSS_SYSROOT}"
    # -rpath-link is how a cross link resolves a dependency OF a dependency.
    # libmpi.so records libucp.so in DT_NEEDED, and linking anything against
    # libmpi then needs to find it. A native link finds it through the
    # loader's own search; a cross link only looks where it is told, so
    # without the UCX prefix here the build fails late, at the first
    # executable, with pages of "undefined reference to `ucp_worker_create'".
    export LDFLAGS="-L${CROSS_SYSROOT}/usr/lib64 -Wl,-rpath-link,${CROSS_SYSROOT}/usr/lib64 -Wl,-rpath-link,${UCX_PREFIX:-}/lib -Wl,-rpath-link,${UCX_PREFIX:-}/lib64 ${LDFLAGS:-}"
fi

echo "Building OpenMPI ${OMPI_VERSION} (from git) with ULFM to ${OMPI_PREFIX}..."

# Passed in by Dockerfile.tools, which builds UCX into this prefix before calling us.
# Required, not defaulted: guessing it is how you end up with an MPI that configured
# without UCX and silently runs over TCP.
UCX_PREFIX="${UCX_PREFIX:?UCX_PREFIX must be set (path UCX was installed to)}"

if [ ! -e "${UCX_PREFIX}/include/ucp/api/ucp.h" ]; then
    echo "[ERROR] no UCX at ${UCX_PREFIX} (missing include/ucp/api/ucp.h)." >&2
    echo "[ERROR] Check UCX_PREFIX matches where install-ucx.sh installed." >&2
    exit 1
fi

WORKDIR="/tmp/ompi-src"
rm -rf "${WORKDIR}"
mkdir -p "${WORKDIR}"

if [ -n "${OMPI_COMMIT_SHA:-}" ]; then
    echo "Fetching OpenMPI commit ${OMPI_COMMIT_SHA} from GitHub..."
    git init "${WORKDIR}"
    git -C "${WORKDIR}" remote add origin https://github.com/open-mpi/ompi.git
    git -C "${WORKDIR}" fetch --depth 1 origin "${OMPI_COMMIT_SHA}"
    git -C "${WORKDIR}" checkout FETCH_HEAD
    git -C "${WORKDIR}" submodule update --init --recursive
else
    echo "WARNING: OMPI_COMMIT_SHA not set, cloning by tag ${OMPI_VERSION} (less secure)"
    git clone --branch "${OMPI_VERSION}" --depth 1 --recursive https://github.com/open-mpi/ompi.git "${WORKDIR}"
fi

cd "${WORKDIR}"

# Run autogen.pl to generate configure script (required when building from git)
echo "Running autogen.pl..."
./autogen.pl

# NOTE: OpenMPI configure options for ULFM fault tolerance and HPC environment compatibility.
# The --with-slurm=/opt/slurm option enables SLURM process management support for multi-host jobs.
# --disable-mca-dso and --disable-dlopen create a static build for portability.
# These settings were validated for the current manylinux-based environment.
# If issues arise with different MPI runtimes or cluster configurations, review with the scaleout team.
# See: https://github.com/open-mpi/ompi/blob/main/docs/features/ulfm.rst
#
# CFLAGS: force C17 (-std=gnu17). GCC 14 auto-selects C23 (gnu23) which promotes
# certain OpenMPI _Bool->volatile void* assignments to hard errors. GCC uses the
# last -std flag on the command line, so this overrides the gnu23 embedded in CC.
# --disable-oshmem: OpenSHMEM is auto-enabled once UCX is found, but tt-metal does
# not use it and oshmem/mca/sshmem fails under GCC 14 (-Wint-conversion is an error:
# "initialization of 'void *' from 'long unsigned int'"). Without UCX it was never built.
CFLAGS="-std=gnu17" ./configure \
    "${CONFIGURE_ARGS[@]+"${CONFIGURE_ARGS[@]}"}" \
    --prefix="${OMPI_PREFIX}" \
    --with-ft=ulfm \
    --enable-wrapper-rpath \
    --enable-mpirun-prefix-by-default \
    --disable-mca-dso \
    --disable-dlopen \
    --with-ucx="${UCX_PREFIX}" \
    --disable-oshmem \
    --enable-static \
    --with-slurm=/opt/slurm \
    --without-munge \
    --with-pic

make -j"$(nproc)"
make install -j"$(nproc)"
cd /
rm -rf "${WORKDIR}"

# Provide mpirun-ulfm for scripts expecting this name, as a plain symlink to mpirun. This matches the
# tenstorrent/ompi .deb used by install_dependencies.sh (its postinst symlinks /usr/local/bin/mpirun-ulfm
# to <prefix>/bin/mpirun).
#
# It must NOT be a wrapper that adds "--with-ft ulfm". That flag marks the job recoverable: a rank killed by
# a signal no longer aborts the job, surviving ranks keep waiting, and mpirun exits 0 even when every rank
# crashed, so CI steps report success after fatal rank failures and the next command starts on a wedged
# device. Nothing after "--with-ft ulfm" on the
# command line can turn it back off. Programs that handle rank failures themselves (the fault-tolerance
# tests) pass "--with-ft ulfm" explicitly.
if [ -e "${OMPI_PREFIX}/bin/mpirun-ulfm" ]; then
    echo "[WARNING] mpirun-ulfm already exists at ${OMPI_PREFIX}/bin/mpirun-ulfm, skipping symlink creation"
elif [ ! -x "${OMPI_PREFIX}/bin/mpirun" ]; then
    echo "[ERROR] mpirun not found or not executable at ${OMPI_PREFIX}/bin/mpirun, cannot create mpirun-ulfm symlink" >&2
    exit 1
else
    ln -s mpirun "${OMPI_PREFIX}/bin/mpirun-ulfm"
fi

# Guard: ensure no munge runtime dependency leaked into libmpi.so.
# munge-devel must not be present in the builder image; this catches it if it ever is.
# ldd runs the loader, so it only works on a library for this machine. A cross
# build reads the same DT_NEEDED entries statically instead.
if [ -n "${CROSS_HOST}" ]; then
    NEEDED_CMD=("${CROSS_HOST}-readelf" -d "${OMPI_PREFIX}/lib/libmpi.so")
else
    NEEDED_CMD=(ldd "${OMPI_PREFIX}/lib/libmpi.so")
fi
if grep -q munge <<<"$("${NEEDED_CMD[@]}" 2>/dev/null || true)"; then
    echo "[ERROR] libmpi.so links against libmunge — runtime containers will fail to load." >&2
    exit 1
fi
echo "==> Verified: libmpi.so has no munge runtime dependency"

# Guard: UCX must be built in for both one-sided (osc/ucx) and point-to-point (pml/ucx).
# Which PML is used is a runtime choice: pml/ucx only outranks ob1 when
# opal_common_ucx_devices matches the RDMA driver (default "mlx*"; "bnxt*" on Broadcom),
# and ULFM users pin OMPI_MCA_pml=ob1 since fault tolerance is not supported over UCX.
# Components are static here (--disable-mca-dso --disable-dlopen), so what is
# compiled in is settled at link time and can be read off the binary.
#
# A native build asks ompi_info, which is authoritative. A cross build cannot
# run a target binary, so it looks for the components' symbols instead: with
# the MCA DSOs disabled, mca_osc_ucx_component and mca_pml_ucx_component are
# linked into libmpi itself, and their absence is exactly the failure this
# guard is for.
ucx_component_present() {
    local symbol="$1" lib
    for lib in "${OMPI_PREFIX}/lib/libmpi.a" "${OMPI_PREFIX}/lib/libmpi.so"; do
        [ -e "${lib}" ] || continue
        if grep -q "${symbol}" <<<"$("${CROSS_HOST}-nm" --defined-only "${lib}" 2>/dev/null || true)"; then
            return 0
        fi
    done
    return 1
}

if [ -n "${CROSS_HOST}" ]; then
    if ! ucx_component_present mca_osc_ucx_component; then
        echo "[ERROR] osc/ucx was NOT built -- MPI RMA would fall back off UCX." >&2
        exit 1
    fi
    echo "==> Verified: osc/ucx present (symbol in libmpi)"
    if ! ucx_component_present mca_pml_ucx_component; then
        echo "[ERROR] pml/ucx was NOT built -- two-sided MPI would fall back off UCX." >&2
        exit 1
    fi
    echo "==> Verified: pml/ucx present (symbol in libmpi)"
else
    if ! OMPI_INFO_OUT="$(LD_LIBRARY_PATH="${OMPI_PREFIX}/lib:${LD_LIBRARY_PATH:-}" \
            "${OMPI_PREFIX}/bin/ompi_info" --parsable 2>&1)"; then
        echo "[ERROR] ompi_info failed to run; cannot verify UCX components:" >&2
        echo "${OMPI_INFO_OUT}" >&2
        exit 1
    fi

    if ! grep -q '^mca:osc:ucx:' <<<"${OMPI_INFO_OUT}"; then
        echo "[ERROR] osc/ucx was NOT built -- MPI RMA would fall back off UCX." >&2
        grep -E '^mca:(osc|pml):' <<<"${OMPI_INFO_OUT}" >&2 || true
        exit 1
    fi
    echo "==> Verified: osc/ucx present"

    if ! grep -q '^mca:pml:ucx:' <<<"${OMPI_INFO_OUT}"; then
        echo "[ERROR] pml/ucx was NOT built -- two-sided MPI would fall back off UCX." >&2
        grep -E '^mca:(osc|pml):' <<<"${OMPI_INFO_OUT}" >&2 || true
        exit 1
    fi
    echo "==> Verified: pml/ucx present"
fi

# Default the PML to ob1 (TCP / shared memory) in the installed MCA params file.
# pml/ucx stays compiled in but is opt-in (OMPI_MCA_pml=ucx or --mca pml ucx):
# ULFM fault tolerance is only supported on ob1 and forcing pml/ucx under
# "mpirun --with-ft ulfm" segfaults, so existing ULFM launch paths keep the
# behaviour they had before UCX was added. One-sided (osc/ucx) is unaffected.
MCA_PARAMS_CONF="${OMPI_PREFIX}/etc/openmpi-mca-params.conf"
cat >> "${MCA_PARAMS_CONF}" <<'MCA_EOF'

# tt-metal defaults (dockerfile/scripts/install-openmpi.sh):
# UCX is opt-in for point-to-point; override with OMPI_MCA_pml=ucx / --mca pml ucx.
pml = ob1
MCA_EOF
if ! grep -qx 'pml = ob1' "${MCA_PARAMS_CONF}"; then
    echo "[ERROR] failed to set default pml = ob1 in ${MCA_PARAMS_CONF}" >&2
    exit 1
fi
echo "==> Verified: default pml = ob1 set in ${MCA_PARAMS_CONF} (pml/ucx is opt-in)"

echo "OpenMPI ${OMPI_VERSION} installed to ${OMPI_PREFIX}"
if [ -x "${OMPI_PREFIX}/bin/mpicc" ]; then
    "${OMPI_PREFIX}/bin/mpicc" --version || true
fi
