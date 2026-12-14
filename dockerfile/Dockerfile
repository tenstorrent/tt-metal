# syntax=ghcr.io/tenstorrent/tt-metal/tt-metalium/tools/dockerfile-frontend:1.25
# (docker/dockerfile:1.25, re-hosted on our own ghcr.io - see
# dockerfile/Dockerfile.tools' dockerfile-frontend target)
# TT-Metalium Dockerfile
# Optimized with multi-stage builds for tool and Python dependency caching.
#
# Tool and venv layers are injected via Docker Buildx Bake contexts
# (see docker-bake.hcl). The FROM scratch stubs below are overridden by
# Bake with either local tool target outputs or pre-built GHCR images.
#
# =============================================================================
# BUILD INSTRUCTIONS
# =============================================================================
#
#   docker buildx bake -f dockerfile/docker-bake.hcl dev
#   docker buildx bake -f dockerfile/docker-bake.hcl dev-light
#   docker buildx bake -f dockerfile/docker-bake.hcl ci-test
#   docker buildx bake -f dockerfile/docker-bake.hcl ci-build-light
#   docker buildx bake -f dockerfile/docker-bake.hcl ci-build
#   docker buildx bake -f dockerfile/docker-bake.hcl ci-test-light
#   UBUNTU_VERSION=24.04 PYTHON_VERSION=3.12 docker buildx bake -f dockerfile/docker-bake.hcl dev
#   docker buildx bake -f dockerfile/docker-bake.hcl --print dev   # dry run
#
# Or use the wrapper script:
#   ./dockerfile/build-local.sh dev
#   ./dockerfile/build-local.sh --help
#
# Available targets: ci-build-light, ci-build, ci-test-light, ci-test, dev-light, dev, release, release-models
# =============================================================================

#############################################################
# Build arguments
#############################################################

ARG UBUNTU_VERSION=22.04
# As of June 2026: this is where you set SMI version of Metal container image
# for CI and things like IRD or other workflows using the dev container.
ARG TT_SMI_VERSION=6.7.0
# PYTHON_VERSION can be explicitly set or auto-detected from UBUNTU_VERSION:
# Ubuntu 22.04 -> Python 3.10
# Ubuntu 24.04 -> Python 3.12
ARG PYTHON_VERSION=""
# Fallback UV_IMAGE for standalone `docker build` without Bake.
# The single source of truth is docker-bake.hcl variable "UV_IMAGE".
# When upgrading uv, update docker-bake.hcl first, then sync this default.
ARG UV_IMAGE=ghcr.io/astral-sh/uv@sha256:9f130421e930bfbdc563c00740466603f8723158e90297d07957c2294640262b
# uv ships riscv64 binaries but publishes no riscv64 container image, so that
# one architecture takes uv from the release tarball instead - see the uv
# layer below. These two must stay in step with UV_IMAGE: the version is the
# one that digest holds, and the checksum is that version's riscv64 tarball.
ARG UV_VERSION=0.13.4
ARG UV_SHA256_RISCV64=250aa02f66cf080651f13c9696dece1023f1e38a825f9c9a8f21627ccb3a3ef2
# Declared globally so the uv layer can select a stage per architecture.
# BuildKit fills it in: amd64, arm64 or riscv64.
ARG TARGETARCH
# Prebuilt tt-llm-engine migration image that release-models bakes _migration_client
# out of on the 3.10 build (see the mig-client stages before release-models), so that
# image doubles as the disaggregated-prefill worker. Global because it is used in a
# FROM. Single source of truth is docker-bake.hcl variable "TT_LLM_ENGINE_IMAGE".
ARG TT_LLM_ENGINE_IMAGE=ghcr.io/tenstorrent/tt-llm-engine/migration-worker:598154ddb3b838e5a516c220db83442340a72f74

#############################################################
# Tool and venv layers (resolved by docker-bake.hcl contexts)
#
# These FROM scratch stubs are overridden by Bake:
#   - Locally: Bake builds Dockerfile.tools/Dockerfile.python targets first
#   - In CI:   Bake substitutes pre-built GHCR images via --set contexts
# WARNING: Plain `docker build` is NOT supported — it will fail because these
# stubs resolve to empty scratch images. Always use `docker buildx bake`.
#############################################################

FROM scratch AS ccache-layer
FROM scratch AS mold-layer
FROM scratch AS doxygen-layer
FROM scratch AS clangbuildanalyzer-layer
FROM scratch AS iwyu-layer
FROM scratch AS gdb-layer
FROM scratch AS cmake-layer
FROM scratch AS yq-layer
FROM scratch AS zstd-layer
FROM scratch AS curl-layer
FROM scratch AS sfpi-layer
FROM scratch AS openmpi-layer
FROM scratch AS wheelhouse-layer
FROM scratch AS ci-build-venv-layer
FROM scratch AS ci-test-venv-layer

#############################################################
# uv layer - copy from official distroless image
# Using SHA256 pinning for reproducible builds
# See: https://docs.astral.sh/uv/guides/integration/docker/#installing-uv
#
# One stage per architecture, selected by TARGETARCH. BuildKit prunes the
# stages a build does not reach, so an amd64 or arm64 build never fetches
# anything from GitHub, and a riscv64 build never tries to pull an image that
# has no riscv64 variant.
#############################################################

FROM ${UV_IMAGE} AS uv-amd64
FROM ${UV_IMAGE} AS uv-arm64

# The official image has no riscv64 variant, so unpack the release tarball to
# the same shape: /uv and /uvx at the root. uv's musl builds are static, which
# is what the official image ships too, so nothing here depends on the final
# image's libc.
#
# Pinned to the BUILD platform on purpose: this stage only downloads and
# unpacks, so there is nothing to gain from running it emulated.
FROM --platform=$BUILDPLATFORM mirror.gcr.io/alpine:3.21 AS uv-riscv64
ARG UV_VERSION
ARG UV_SHA256_RISCV64
RUN apk add --no-cache curl
COPY dockerfile/scripts/install-uv-riscv64.sh /tmp/install-uv-riscv64.sh
RUN sh /tmp/install-uv-riscv64.sh

FROM uv-${TARGETARCH} AS uv-layer

#############################################################
# Base Ubuntu image with system dependencies
#############################################################

FROM mirror.gcr.io/ubuntu:${UBUNTU_VERSION} AS base

ARG UBUNTU_VERSION
ARG PYTHON_VERSION

# Enforce strict error handling: exit on error, unset vars, pipe failures
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

# IMPORTANT: OMPI_VERSION must match the ARG OMPI_VERSION in Dockerfile.tools.
# The openmpi-layer provides /install/openmpi-<tag>-ulfm/ which we copy to /opt/.
# A mismatch causes a silent empty copy; validated after COPY below.

# For system installs of uv, UV_PYTHON_INSTALL_DIR ensures Python is in an accessible
# shared path. When the venv is copied to NFS for multi-host use, the Python interpreter
# must be reachable from all nodes. See scripts/install-uv.sh post-install message.

ENV DEBIAN_FRONTEND=noninteractive
ENV OMPI_VERSION=v5.0.7
ENV OMPI_PREFIX=/opt/openmpi-${OMPI_VERSION}-ulfm
ENV PATH="${OMPI_PREFIX}/bin:/usr/local/bin:$PATH"
ENV LD_LIBRARY_PATH=${OMPI_PREFIX}/lib
ENV CPATH=${OMPI_PREFIX}/include
ENV PKG_CONFIG_PATH=${OMPI_PREFIX}/lib/pkgconfig
ENV UV_PYTHON_INSTALL_DIR="/usr/local/share/uv"

COPY --from=uv-layer --link /uv /uvx /usr/local/bin/
COPY --from=cmake-layer --link /install/ /usr/local/
COPY --from=zstd-layer --link /install/ /usr/local/
COPY --from=openmpi-layer --link /install/ /opt/

RUN test -x /usr/local/bin/cmake || { echo "ERROR: cmake not found in cmake-layer" >&2; exit 1; } && \
    test -x /usr/local/bin/zstd || { echo "ERROR: zstd not found in zstd-layer" >&2; exit 1; } && \
    test -d "${OMPI_PREFIX}/bin" || \
    { echo "ERROR: ${OMPI_PREFIX}/bin not found. OMPI_VERSION (${OMPI_VERSION}) likely differs from Dockerfile.tools ARG OMPI_VERSION." >&2; exit 1; }

# UCX links libmpi.so against libibverbs/librdmacm/libnuma. These live in `base`, not in
# a CI stage: release, mig-client and release-models all derive straight from base, and
# without them libmpi.so fails to load in exactly the images that ship.
#
# libevent is in the same DT_NEEDED list and was only ever present by accident:
# nothing in install_dependencies.sh asks for it, and whether it arrives as
# some other package's dependency differs by architecture. On riscv64 it does
# not arrive at all, and libmpi.so then fails to load with "libevent_core-2.1
# .so.7: cannot open shared object file". Listing it is the same fix, for the
# same reason, as the three above.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libibverbs1 \
    librdmacm1 \
    libnuma1 \
    libevent-core-2.1-7 \
    libevent-pthreads-2.1-7 \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Auto-detect Python version from Ubuntu version if not explicitly provided
RUN DETECTED_PYTHON_VERSION="${PYTHON_VERSION}"; \
    if [ -z "${DETECTED_PYTHON_VERSION}" ]; then \
    if [ "${UBUNTU_VERSION}" = "24.04" ]; then \
    DETECTED_PYTHON_VERSION="3.12"; \
    else \
    DETECTED_PYTHON_VERSION="3.10"; \
    fi; \
    fi; \
    echo "Installing Python ${DETECTED_PYTHON_VERSION} for Ubuntu ${UBUNTU_VERSION}"; \
    umask 000 && uv python install "${DETECTED_PYTHON_VERSION}"

# Install runtime deps (SFPI already copied from tool image above)
COPY /install_dependencies.sh /opt/tt_metal_infra/scripts/docker/install_dependencies.sh
COPY /tt_metal/sfpi-info.sh /opt/tt_metal_infra/scripts/docker/sfpi-info.sh
COPY /tt_metal/sfpi-version /opt/tt_metal_infra/scripts/docker/sfpi-version
RUN /bin/bash /opt/tt_metal_infra/scripts/docker/install_dependencies.sh --docker

# Copy SFPI from pre-built tool image.
# COPY --link makes this an independent merge layer whose blob depends only on
# the sfpi content, not on upstream base-stage churn (decouples registry cache).
COPY --from=sfpi-layer --link /install/opt/tenstorrent/sfpi /opt/tenstorrent/sfpi
RUN test -d /opt/tenstorrent/sfpi || { echo "ERROR: sfpi not found in sfpi-layer" >&2; exit 1; }

#############################################################
# CI Build light image (no Python venv layers)
#############################################################

FROM base AS ci-build-light
LABEL org.opencontainers.image.source="https://github.com/tenstorrent/tt-metal"
LABEL org.opencontainers.image.description="TT-Metalium CI build environment without pre-built Python venv layers"
LABEL org.opencontainers.image.licenses="Apache-2.0"
LABEL org.opencontainers.image.documentation="https://docs.tenstorrent.com/"

ENV CCACHE_TEMPDIR=/tmp/ccache

# Copy pre-built tools from GHCR tool images
# These images are built by Dockerfile.tools and pushed by build-docker-artifact.yaml
COPY --from=ccache-layer --link /install/ /usr/local/
COPY --from=doxygen-layer --link /install/ /usr/local/
COPY --from=clangbuildanalyzer-layer --link /install/ /usr/local/
COPY --from=yq-layer --link /install/bin/yq /usr/local/bin/
COPY --from=mold-layer --link /install/ /usr/local/
# curl >=8.x - shadows apt's /usr/bin/curl (7.81 on Ubuntu 22.04, permanently
# stuck below the version where --aws-sigv4 started sending the
# X-Amz-Content-Sha256 header Garage requires; see MINFRA-1374). /usr/local/bin
# is ahead of /usr/bin on PATH (see base stage ENV PATH above), so this
# transparently replaces curl everywhere in the image, not just for Garage.
COPY --from=curl-layer --link /install/ /usr/local/
RUN test -x /usr/local/bin/ccache || { echo "ERROR: ccache not found in ccache-layer" >&2; exit 1; } && \
    test -x /usr/local/bin/doxygen || { echo "ERROR: doxygen not found in doxygen-layer" >&2; exit 1; } && \
    test -x /usr/local/bin/yq || { echo "ERROR: yq not found in yq-layer" >&2; exit 1; } && \
    test -x /usr/local/bin/mold || { echo "ERROR: mold not found in mold-layer" >&2; exit 1; } && \
    test -x /usr/local/bin/curl || { echo "ERROR: curl not found in curl-layer" >&2; exit 1; }

RUN git config --global --add safe.directory '*'

# Install extra ci apt requirements
# Note: llvm-20 is required for llvm-ar-20, which CMake needs for LTO support detection
# clang-tidy-23 comes from the llvm-23 apt repo set up in install_dependencies.sh.
RUN apt-get update && apt-get install -y --no-install-recommends \
    apt-utils \
    bc \
    libclang-20-dev \
    libclang-rt-20-dev \
    clang-tidy-20 \
    clang-tidy-23 \
    clang-20 \
    llvm-20 \
    curl \
    dialog \
    file \
    graphviz \
    jq \
    sudo \
    uuid-runtime \
    unzip \
    wget \
    zstd \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# LLVM ships versioned names only; CodeChecker needs the unversioned ones.
# clang-tidy defaults to v23 to match CI.
RUN update-alternatives --install /usr/bin/clang clang /usr/bin/clang-20 100 && \
    update-alternatives --install /usr/bin/clang++ clang++ /usr/bin/clang++-20 100 && \
    update-alternatives --install /usr/bin/clang-tidy clang-tidy /usr/bin/clang-tidy-23 100 && \
    clang --version && clang-tidy --version

#############################################################
# CI Build image
#############################################################

FROM ci-build-light AS ci-build
LABEL org.opencontainers.image.source="https://github.com/tenstorrent/tt-metal"
LABEL org.opencontainers.image.description="TT-Metalium CI build environment for compiling tt-metal"
LABEL org.opencontainers.image.licenses="Apache-2.0"
LABEL org.opencontainers.image.documentation="https://docs.tenstorrent.com/"

ENV PYTHON_ENV_DIR=/opt/venv
ENV PATH="$PYTHON_ENV_DIR/bin:$PATH"
ENV VIRTUAL_ENV="$PYTHON_ENV_DIR"

# Copy pre-built ci-build venv from tool image.
# COPY --link makes this an independent merge layer whose blob depends only on
# the venv content, not on upstream base/ci-build-light churn (registry dedupe).
# The venv is built world-writable (umask 000) in Dockerfile.python; --link
# preserves those source permissions verbatim, so no umask is needed here.
# SECURITY NOTE: The venv is world-writable, enabling any container user to
# modify the Python environment (required for uv pip install at runtime).
# Do NOT add --chmod: it disables the --link merge fast path.
COPY --from=ci-build-venv-layer --link /install/venv /opt/venv
RUN echo "source $PYTHON_ENV_DIR/bin/activate" >> /etc/bash.bashrc

#############################################################
# CI Test light image (no Python venv layers)
#############################################################

FROM ci-build-light AS ci-test-light
LABEL org.opencontainers.image.source="https://github.com/tenstorrent/tt-metal"
LABEL org.opencontainers.image.description="TT-Metalium CI test environment without pre-built Python venv layers"
LABEL org.opencontainers.image.licenses="Apache-2.0"
LABEL org.opencontainers.image.documentation="https://docs.tenstorrent.com/"

ARG UBUNTU_VERSION
ARG TT_SMI_VERSION
ARG TT_METAL_INFRA_DIR=/opt/tt_metal_infra

# Install tt-smi from GitHub releases and make it executable for all users
# (notably the default non-root container user). Verify the installed version
# matches TT_SMI_VERSION in the same command.
RUN curl -fsSL -o /usr/local/bin/tt-smi \
    "https://github.com/tenstorrent/tt-smi/releases/download/v${TT_SMI_VERSION}/tt-smi-${TT_SMI_VERSION}-ubuntu-${UBUNTU_VERSION}" && \
    chmod a+rx /usr/local/bin/tt-smi && \
    tt-smi --version | grep -q "${TT_SMI_VERSION}"

# include-what-you-use. Here rather than with the other tools in ci-build-light
# because nothing in the build needs it: this is the first stage shared by the
# CI test images and the dev images, which are the two consumers.
#
# IWYU reads Clang's builtin headers from the LLVM prefix it was built against,
# which is the same /usr/lib/llvm-<major> the apt packages above install. The
# check below analyzes a file that needs those headers, so that coupling breaks
# the image build rather than the first analysis run.
COPY --from=iwyu-layer --link /install/ /usr/local/
RUN test -x /usr/local/bin/include-what-you-use || \
      { echo "ERROR: include-what-you-use not found in iwyu-layer" >&2; exit 1; }; \
    printf '#include <stddef.h>\nsize_t f(void) { return 0; }\n' > /tmp/iwyu-check.c; \
    include-what-you-use -xc /tmp/iwyu-check.c 2>&1 | grep -q 'has correct #includes' || \
      { echo "ERROR: include-what-you-use cannot find Clang's builtin headers" >&2; exit 1; }; \
    rm -f /tmp/iwyu-check.c

# Create directories for infra (needed even with pre-built venv for requirements file reference)
RUN mkdir -p ${TT_METAL_INFRA_DIR}/tt-metal/docs/ && \
    mkdir -p ${TT_METAL_INFRA_DIR}/tt-metal/tests/sweep_framework/ && \
    mkdir -p ${TT_METAL_INFRA_DIR}/tt-metal/tt_metal/python_env/ && \
    mkdir -p ${TT_METAL_INFRA_DIR}/tt-metal/models/tt_dit/utils/ && \
    mkdir -p ${TT_METAL_INFRA_DIR}/tools/triage/

# Copy requirements files (needed for fallback install if no pre-built venv)
COPY /docs/requirements-docs.txt ${TT_METAL_INFRA_DIR}/tt-metal/docs/.
COPY /tests/sweep_framework/requirements-sweeps.txt ${TT_METAL_INFRA_DIR}/tt-metal/tests/sweep_framework/.
COPY /tt_metal/python_env/requirements-dev.txt ${TT_METAL_INFRA_DIR}/tt-metal/tt_metal/python_env/.
COPY /models/tt_dit/utils/vbench-requirements.txt ${TT_METAL_INFRA_DIR}/tt-metal/models/tt_dit/utils/vbench-requirements.txt
COPY /tools/triage/requirements.txt ${TT_METAL_INFRA_DIR}/tools/triage/requirements.txt

#############################################################
# CI Test image
#############################################################

FROM ci-test-light AS ci-test
LABEL org.opencontainers.image.source="https://github.com/tenstorrent/tt-metal"
LABEL org.opencontainers.image.description="TT-Metalium CI test environment with Python dependencies"
LABEL org.opencontainers.image.licenses="Apache-2.0"
LABEL org.opencontainers.image.documentation="https://docs.tenstorrent.com/"

ENV PYTHON_ENV_DIR=/opt/venv
ENV PATH="$PYTHON_ENV_DIR/bin:$PATH"
ENV VIRTUAL_ENV="$PYTHON_ENV_DIR"

# Copy pre-built ci-test venv. This layer already includes the ci-build venv packages.
# COPY --link makes this an independent merge layer whose blob depends only on
# the venv content, not on upstream churn (registry dedupe). The venv is built
# world-writable (umask 000) in Dockerfile.python; --link preserves those source
# permissions verbatim. Do NOT add --chmod: it disables the --link fast path.
COPY --from=ci-test-venv-layer --link /install/venv /opt/venv
RUN echo "source $PYTHON_ENV_DIR/bin/activate" >> /etc/bash.bashrc

#############################################################
# Development light image (no Python venv layers)
#############################################################

FROM ci-test-light AS dev-light
LABEL org.opencontainers.image.source="https://github.com/tenstorrent/tt-metal"
LABEL org.opencontainers.image.description="TT-Metalium development environment with full toolchain, without pre-built Python venv layers"
LABEL org.opencontainers.image.licenses="Apache-2.0"
LABEL org.opencontainers.image.documentation="https://docs.tenstorrent.com/"

ARG UBUNTU_VERSION

COPY /dockerfile/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]

# gdb is kept as RUN --mount (not converted to COPY --link) because the source is
# chosen conditionally on UBUNTU_VERSION (tool image on 22.04, apt gdb on 24.04),
# which a single COPY --link cannot express. gdb is a small binary, so its
# contribution to registry cache bloat is low; the venv layers are the offenders.
RUN --mount=from=gdb-layer,source=/install,target=/gdb-staging \
    if [ "$UBUNTU_VERSION" != "24.04" ]; then \
        cp -a /gdb-staging/* /usr/local/; \
    else \
        apt-get update && apt-get install -y --no-install-recommends gdb && \
        apt-get clean && rm -rf /var/lib/apt/lists/*; \
    fi

# Install dev deps
# libgl1-mesa-glx is needed for Yolo models https://github.com/tenstorrent/tt-metal/pull/19899
# libgl1-mesa-glx does not exist in ubuntu 24.04 which is right around the corner
# switching to libgl1
RUN apt-get update && apt-get install -y --no-install-recommends \
    acl \
    emacs \
    gh \
    less \
    libmpfr-dev \
    nano \
    openssh-server \
    vim \
    libgl1 \
    ipmitool \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Configure SSH for MPI multihost jobs readiness
# To be safe, keep this **after** the apt install to avoid openssh-server mangling configs
RUN adduser --uid 1001 --shell /bin/bash --disabled-password --gecos "" user && \
    usermod -aG sudo user && \
    echo 'user ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/user && chmod 0440 /etc/sudoers.d/user && \
    mkdir -p /run/sshd && \
    echo "StrictModes no" >> /etc/ssh/sshd_config

#############################################################
# Development image
#############################################################

FROM dev-light AS dev
LABEL org.opencontainers.image.source="https://github.com/tenstorrent/tt-metal"
LABEL org.opencontainers.image.description="TT-Metalium development environment with full toolchain"
LABEL org.opencontainers.image.licenses="Apache-2.0"
LABEL org.opencontainers.image.documentation="https://docs.tenstorrent.com/"

ENV PYTHON_ENV_DIR=/opt/venv
ENV PATH="$PYTHON_ENV_DIR/bin:$PATH"
ENV VIRTUAL_ENV="$PYTHON_ENV_DIR"

# Copy pre-built ci-test venv. This layer already includes the ci-build venv packages.
# COPY --link makes this an independent merge layer whose blob depends only on
# the venv content, not on upstream churn (registry dedupe). The venv is built
# world-writable (umask 000) in Dockerfile.python; --link preserves those source
# permissions verbatim. Do NOT add --chmod: it disables the --link fast path.
COPY --from=ci-test-venv-layer --link /install/venv /opt/venv
RUN echo "source $PYTHON_ENV_DIR/bin/activate" >> /etc/bash.bashrc

#############################################################
# Release image
#############################################################

FROM base AS release
LABEL org.opencontainers.image.source="https://github.com/tenstorrent/tt-metal"
LABEL org.opencontainers.image.description="TT-Metalium runtime environment for deployment"
LABEL org.opencontainers.image.licenses="Apache-2.0"
LABEL org.opencontainers.image.documentation="https://docs.tenstorrent.com/"

ARG PYTHON_VERSION

# Set up virtual environment
ENV PYTHON_ENV_DIR=/opt/venv
ENV PATH="$PYTHON_ENV_DIR/bin:$PATH"
ENV VIRTUAL_ENV="$PYTHON_ENV_DIR"

ARG WHEEL_FILENAME
ADD $WHEEL_FILENAME $WHEEL_FILENAME

# Set umask 000 to allow all users to write (required for uv pip install at runtime)
# SECURITY NOTE: This enables any user in the container to modify the Python environment.
# This is acceptable for single-user containers but should be reconsidered for multi-tenant
# or security-sensitive deployments. Consider using user-specific venvs in those cases.
# Patch relocatable venv activate for POSIX sh (Docker RUN uses /bin/sh)
COPY /scripts/patch_activate_posix.sh /opt/tt_metal_infra/scripts/patch_activate_posix.sh
COPY dockerfile/scripts/create-release-venv.sh /opt/tt_metal_infra/scripts/create-release-venv.sh
# Mirrored riscv64 wheels for the eight compiled packages PyPI has no riscv64
# build of. Empty on amd64 and arm64, which resolve everything from PyPI - the
# COPY stays unconditional so there is one code path to reason about.
COPY --from=wheelhouse-layer --link /install/wheelhouse/ /opt/tt_metal_infra/wheelhouse/
ARG TARGETARCH
RUN TARGET_ARCH="${TARGETARCH}" \
    PYTHON_VERSION="${PYTHON_VERSION}" \
    PYTHON_ENV_DIR="${PYTHON_ENV_DIR}" \
    WHEEL_FILENAME="${WHEEL_FILENAME}" \
    /bin/bash /opt/tt_metal_infra/scripts/create-release-venv.sh

# -----------------------------------------------------------------------------
# Disaggregated-prefill client source (selected by Python version)
#
# release-models doubles as the disaggregated-prefill worker by baking in
# tt-llm-engine's _migration_client - a nanobind extension, hence Python-version
# specific. The engine image is built for Python 3.10, so it's only valid on the
# 3.10 (Ubuntu 22.04) build
# -----------------------------------------------------------------------------
FROM ${TT_LLM_ENGINE_IMAGE} AS mig-client-3.10
FROM base AS mig-client-3.12
RUN mkdir -p /opt/tt-llm-engine/disaggregation/migration/build_RelWithDebInfo/python
FROM mig-client-${PYTHON_VERSION:-3.10} AS mig-client

#############################################################
# Release models image
#############################################################

FROM base AS release-models
LABEL org.opencontainers.image.source="https://github.com/tenstorrent/tt-metal"
LABEL org.opencontainers.image.description="TT-Metalium runtime environment with models"
LABEL org.opencontainers.image.licenses="Apache-2.0"
LABEL org.opencontainers.image.documentation="https://docs.tenstorrent.com/"

ARG PYTHON_VERSION

# Set up virtual environment and TT_METAL_HOME
ENV PYTHON_ENV_DIR=/opt/venv
ENV TT_METAL_HOME=/tt-metal
ENV PYTHONPATH=/tt-metal
ENV PATH="$PYTHON_ENV_DIR/bin:$PATH"
ENV VIRTUAL_ENV="$PYTHON_ENV_DIR"

# Accept git reference argument
ARG GIT_REF=main

# Clone tt-metal
RUN /bin/bash -c "git clone --filter=blob:none --recurse-submodules --tags \
    https://github.com/tenstorrent/tt-metal.git ${TT_METAL_HOME} \
    && cd ${TT_METAL_HOME} \
    && git checkout ${GIT_REF} \
    && git submodule update --init --recursive"

WORKDIR /tt-metal

# Build tt-metal and venv, then clear cache
# Set umask 000 to allow all users to write (required for uv pip install at runtime)
# SECURITY NOTE: This enables any user in the container to modify the Python environment.
# This is acceptable for single-user containers but should be reconsidered for multi-tenant
# or security-sensitive deployments. Consider using user-specific venvs in those cases.
RUN umask 000 && /bin/bash -c "./build_metal.sh \
    && ./create_venv.sh --bundle-python --python-version \"$PYTHON_VERSION\" --env-dir \"$PYTHON_ENV_DIR\" \
    && rm -rf /root/.cache /root/.cargo /tt-metal/.cpmcache" && \
    umask 002 && \
    echo "source $PYTHON_ENV_DIR/bin/activate" >> /etc/bash.bashrc

# Extra system deps
RUN apt-get update && apt-get install -y \
    # required
    gosu \
    libgl1 \
    libsndfile1 \
    # libmlx5, which the Mooncake store client links
    ibverbs-providers \
    && rm -rf /var/lib/apt/lists/*

# Mooncake store client for the prefill runner's media embedding store
RUN umask 000 && \
    uv pip install --no-cache -r models/common/multimedia_store/requirements.txt && \
    "$PYTHON_ENV_DIR/bin/python3" -c "import mooncake.store"

COPY --from=mig-client \
     /opt/tt-llm-engine/disaggregation/migration/build_RelWithDebInfo/python/ \
     /opt/tt-llm-engine/disaggregation/migration/build_RelWithDebInfo/python/
RUN find /opt/tt-llm-engine/disaggregation/migration/build_RelWithDebInfo/python -maxdepth 1 -type f ! -name '_migration_client*.so' -delete 2>/dev/null || true
RUN if ls /opt/tt-llm-engine/disaggregation/migration/build_RelWithDebInfo/python/_migration_client*.so >/dev/null 2>&1; then \
      "$PYTHON_ENV_DIR/bin/python3" -c "import sys; sys.path.insert(0, '/opt/tt-llm-engine/disaggregation/migration/build_RelWithDebInfo/python'); import _migration_client; print('OK _migration_client:', _migration_client.__file__); assert hasattr(_migration_client, 'MigrationLayerClient'), 'MigrationLayerClient missing'"; \
    else \
      echo 'No _migration_client (non-3.10 build) - release-models ships without the disaggregated-prefill client.'; \
    fi
