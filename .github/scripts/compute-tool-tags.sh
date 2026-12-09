#!/bin/bash
# Compute content-addressed tool image tags for all tools in Dockerfile.tools.
# Single source of truth for tag computation; used by build-docker-tools.yaml
# and build-evaluation-image.yaml to avoid drift.
#
# Usage: compute-tool-tags.sh [REPOSITORY]
#   REPOSITORY defaults to $GITHUB_REPOSITORY (e.g. tenstorrent/tt-metal)
#
# Outputs: JSON object to stdout with keys ccache-tag, mold-tag, etc.
# Example: {"ccache-tag":"ghcr.io/tenstorrent/tt-metal/tt-metalium/tools/ccache:4.10.2-abc123456789ab",...}
#
# Output tags are always canonical (ghcr.io/...) without any Harbor prefix.
# Callers that need Harbor-prefixed tags should apply the prefix afterward
# via resolve-docker-pull-refs or equivalent.

set -euo pipefail

REPO="${1:-${GITHUB_REPOSITORY:?GITHUB_REPOSITORY or repository argument required}}"

# Extract versions from Dockerfile.tools (head -1 so multiple ARG lines don't produce multiline output)
CCACHE_VERSION=$(grep -E "^ARG CCACHE_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)
MOLD_VERSION=$(grep -E "^ARG MOLD_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)
DOXYGEN_VERSION=$(grep -E "^ARG DOXYGEN_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)
CLANGBUILDANALYZER_VERSION=$(grep -E "^ARG CLANGBUILDANALYZER_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)
IWYU_VERSION=$(grep -E "^ARG IWYU_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)
GDB_VERSION=$(grep -E "^ARG GDB_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)
CMAKE_VERSION=$(grep -E "^ARG CMAKE_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)
YQ_VERSION=$(grep -E "^ARG YQ_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)
ZSTD_VERSION=$(grep -E "^ARG ZSTD_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)
CURL_VERSION=$(grep -E "^ARG CURL_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)
OPENMPI_VERSION=$(grep -E "^ARG OMPI_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)
SFPI_VERSION=$(grep -E "^sfpi_version=" tt_metal/sfpi-version | cut -d"'" -f2)
DOCKERFILE_FRONTEND_VERSION=$(grep -E "^ARG DOCKERFILE_FRONTEND_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)

# Compute hashes for each tool (version + install script)
for tool in ccache mold doxygen clangbuildanalyzer gdb cmake yq zstd curl; do
    hash_var="$(printf '%s_HASH' "$tool" | tr '[:lower:]' '[:upper:]')"
    declare "$hash_var=$(cat "dockerfile/scripts/install-${tool}.sh" | sha1sum | cut -d' ' -f1 | head -c 12)"
done

# Handle special cases (sfpi, openmpi and iwyu) separately
SFPI_HASH=$(cat dockerfile/scripts/install-sfpi.sh tt_metal/sfpi-version | sha1sum | cut -d' ' -f1 | head -c 12)
# iwyu is bound to a Clang major version that the builder stage needs as an ARG,
# so it lives in Dockerfile.tools as well as the script. Both feed the hash, or
# bumping the Clang major alone would silently reuse the old image.
IWYU_HASH=$({ cat dockerfile/scripts/install-iwyu.sh; grep -E "^ARG IWYU_LLVM_MAJOR=" dockerfile/Dockerfile.tools; } | sha1sum | cut -d' ' -f1 | head -c 12)
OPENMPI_HASH=$(cat dockerfile/scripts/install-openmpi.sh .github/scripts/install-slurm.sh | sha1sum | cut -d' ' -f1 | head -c 12)
# dockerfile-frontend has no install script: its content is the upstream
# digest plus the LABELs its Dockerfile.tools stage adds. Hash that stage
# text and the digest ARG, so changing either gives a new tag instead of
# leaving the old image in place under the same one.
# The stage runs from its FROM line to the next FROM or EOF; an empty match
# (header renamed or reformatted) is an error, not a hash of the ARG alone.
DOCKERFILE_FRONTEND_STAGE=$(awk '
    /^FROM / { if (s) exit; if (/ AS dockerfile-frontend$/) s = 1 }
    s
' dockerfile/Dockerfile.tools)
if [ -z "$DOCKERFILE_FRONTEND_STAGE" ]; then
    echo "::error file=dockerfile/Dockerfile.tools::no 'FROM ... AS dockerfile-frontend' stage found" >&2
    exit 1
fi
DOCKERFILE_FRONTEND_HASH=$({
    grep -E "^ARG DOCKERFILE_FRONTEND_DIGEST=" dockerfile/Dockerfile.tools
    printf '%s\n' "$DOCKERFILE_FRONTEND_STAGE"
} | sha1sum | cut -d' ' -f1 | head -c 12)

# Generate canonical tags: ghcr.io/<repo>/tt-metalium/tools/<tool>:<version>-<hash>
BASE="ghcr.io/${REPO}/tt-metalium/tools"

# The `# syntax=` lines name the frontend tag literally (BuildKit reads them
# before any ARG), so they must be edited whenever the tag above changes.
# Fail here rather than parse Dockerfiles with a stale or unpublished frontend.
FRONTEND_TAG="ghcr.io/tenstorrent/tt-metal/tt-metalium/tools/dockerfile-frontend:${DOCKERFILE_FRONTEND_VERSION}-${DOCKERFILE_FRONTEND_HASH}"
for dockerfile in dockerfile/Dockerfile dockerfile/Dockerfile.manylinux dockerfile/Dockerfile.disaggregated-prefill-worker; do
    if [ "$(head -1 "$dockerfile")" != "# syntax=${FRONTEND_TAG}" ]; then
        echo "::error file=${dockerfile},line=1::expected '# syntax=${FRONTEND_TAG}' (from dockerfile/Dockerfile.tools' dockerfile-frontend stage)" >&2
        exit 1
    fi
done

jq -n \
  --arg ccache "${BASE}/ccache:${CCACHE_VERSION}-${CCACHE_HASH}" \
  --arg mold "${BASE}/mold:${MOLD_VERSION}-${MOLD_HASH}" \
  --arg doxygen "${BASE}/doxygen:${DOXYGEN_VERSION}-${DOXYGEN_HASH}" \
  --arg clangbuildanalyzer "${BASE}/clangbuildanalyzer:${CLANGBUILDANALYZER_VERSION}-${CLANGBUILDANALYZER_HASH}" \
  --arg iwyu "${BASE}/iwyu:${IWYU_VERSION}-${IWYU_HASH}" \
  --arg gdb "${BASE}/gdb:${GDB_VERSION}-${GDB_HASH}" \
  --arg cmake "${BASE}/cmake:${CMAKE_VERSION}-${CMAKE_HASH}" \
  --arg yq "${BASE}/yq:${YQ_VERSION}-${YQ_HASH}" \
  --arg zstd "${BASE}/zstd:${ZSTD_VERSION}-${ZSTD_HASH}" \
  --arg curl "${BASE}/curl:${CURL_VERSION}-${CURL_HASH}" \
  --arg sfpi "${BASE}/sfpi:${SFPI_VERSION}-${SFPI_HASH}" \
  --arg openmpi "${BASE}/openmpi:${OPENMPI_VERSION}-${OPENMPI_HASH}" \
  --arg dockerfilefrontend "${BASE}/dockerfile-frontend:${DOCKERFILE_FRONTEND_VERSION}-${DOCKERFILE_FRONTEND_HASH}" \
  '{
    "ccache-tag": $ccache,
    "mold-tag": $mold,
    "doxygen-tag": $doxygen,
    "clangbuildanalyzer-tag": $clangbuildanalyzer,
    "iwyu-tag": $iwyu,
    "gdb-tag": $gdb,
    "cmake-tag": $cmake,
    "yq-tag": $yq,
    "zstd-tag": $zstd,
    "curl-tag": $curl,
    "sfpi-tag": $sfpi,
    "openmpi-tag": $openmpi,
    "dockerfile-frontend-tag": $dockerfilefrontend
  }'
