# Docker Build Scripts

This directory contains installation scripts for external tools used in the TT-Metalium Docker images.

## Architecture

The Docker build system uses **pre-built tool images** stored in GHCR (GitHub Container Registry) to avoid hitting third-party endpoints repeatedly. This significantly speeds up builds and reduces external dependencies.

### How It Works

1. **Tool images are built once** and pushed to GHCR by `build-docker-tools.yaml`
2. **The main Dockerfile pulls** these pre-built tool images instead of building from scratch
3. **Tool images are versioned** by `<version>-<script_hash>` to ensure cache invalidation when needed

### Layer Types

1. **Pre-built Tool Images** (11 tools)
   - Built by `Dockerfile.tools` and pushed to GHCR
   - Injected into downstream Dockerfiles via Bake `contexts` (overriding `FROM scratch AS <tool>-layer` stubs)
   - Tagged as `ghcr.io/<repo>/tt-metalium/tools/<tool>:<version>-<hash>`
   - Third-party endpoints only hit once per tool version

   | Tool | Purpose |
   |------|---------|
   | ccache | Compiler cache for faster rebuilds |
   | mold | Fast linker |
   | doxygen | Documentation generator |
   | clangbuildanalyzer | ClangBuildAnalyzer for build profiling |
   | iwyu | include-what-you-use; include analysis. Pinned to the Clang major version |
   | gdb | GNU Debugger |
   | cmake | Build system generator |
   | yq | YAML processor |
   | zstd | Zstandard compression CLI and libzstd |
   | curl | HTTPS client; needed at >=8.x for Garage/S3 SigV4 uploads (MINFRA-1374) |
   | sfpi | SFPI compiler tools |
   | openmpi | MPI implementation for distributed computing |
   | wheelhouse | Prebuilt riscv64 Python wheels for the release venv; empty on amd64 and arm64 |

2. **Official Image Layers** (`uv-layer`)
   - Uses `COPY --from=` with SHA256-pinned official images
   - Zero build overhead - just copies pre-built binaries
   - See: https://docs.astral.sh/uv/guides/integration/docker/#installing-uv

### Benefits

- **No repeated downloads**: Third-party tools downloaded once, then pulled from GHCR
- **Faster CI builds**: Tool images cached in GHCR, not rebuilt every time
- **Reduced external dependencies**: Less reliance on GitHub releases, doxygen.nl, GNU mirrors
- **Hash validation**: All downloads verified with SHA256 before use
- **Reproducible builds**: Version + script hash ensures exact same binaries

### Building Tool Images

Tool images are automatically built and pushed by `build-docker-tools.yaml` when they don't exist in GHCR.

**Using docker buildx bake (recommended):**
```bash
# Build dev image - tools and venvs are built automatically via bake contexts
docker buildx bake -f dockerfile/docker-bake.hcl dev

# Build dev-light image - tools only, no pre-built Python venv layer
docker buildx bake -f dockerfile/docker-bake.hcl dev-light

# Or use the wrapper script
./dockerfile/build-local.sh dev
```

**Build just the tool images:**
```bash
docker buildx bake -f dockerfile/docker-bake.hcl tools
```

## Scripts

| Script | Purpose |
|--------|---------|
| `install-ccache.sh` | Install ccache binary release |
| `install-cmake.sh` | Install CMake binary release |
| `install-cmake-cross.sh` | Cross-build CMake for riscv64 on the build machine (Kitware publishes no riscv64 binary) |
| `install-clangbuildanalyzer.sh` | Build and install ClangBuildAnalyzer |
| `install-curl.sh` | Build and install curl from source |
| `install-doxygen.sh` | Install the published doxygen binary (x86_64 only) |
| `install-doxygen-source.sh` | Build doxygen from source, for arm64 and riscv64 |
| `install-gdb.sh` | Build and install GDB from source |
| `install-iwyu.sh` | Build and install include-what-you-use |
| `install-mold.sh` | Install mold linker binary release |
| `install-openmpi.sh` | Build and install OpenMPI with ULFM support |
| `install-sfpi.sh` | Install SFPI compiler tools |
| `install-yq.sh` | Install yq binary release |
| `install-zstd.sh` | Build and install Zstandard from source tarball |
| `install-uv-riscv64.sh` | Unpack the uv release tarball for riscv64 (astral-sh publishes no riscv64 image) |
| `fetch-riscv64-wheels.sh` | Mirror the pinned riscv64 Python wheels named in `../riscv64-wheels-cp312.txt`, verifying each sha256 |
| `create-release-venv.sh` | Build the release image's venv and install the ttnn wheel into it |
| `lib-tool-arch.sh` | Shared architecture helpers, sourced by the install scripts |
| `compute-hashes.sh` | Utility to compute SHA256 hashes for updates |

## Updating Tool Versions

### Updating uv

1. Find the new version's multi-arch index digest at: https://github.com/astral-sh/uv/pkgs/container/uv/versions (tag `X.Y.Z`)
2. Update `UV_IMAGE` in `dockerfile/docker-bake.hcl` (single source of truth)
3. Sync the fallback `ARG UV_IMAGE=ghcr.io/astral-sh/uv@sha256:...` default in `Dockerfile`, `Dockerfile.python`, `Dockerfile.basic-dev` and `Dockerfile.evaluation`
4. Update `UV_VERSION` and `UV_INSTALLER_SHA256` in `scripts/install-uv.sh`
   (`curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" | sha256sum`)
5. Update `UV_VERSION` and `UV_SHA256_RISCV64` in `dockerfile/docker-bake.hcl`,
   and sync the fallback defaults in `Dockerfile`. uv publishes no
   riscv64 container image, so that architecture takes uv from the release
   tarball and needs the version spelled out rather than a digest. They must
   name the same release as the digest above — `docker run --rm --entrypoint
   /uv <UV_IMAGE> --version` says which that is, and the checksum comes from
   `curl -fsSL https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-riscv64gc-unknown-linux-musl.tar.gz.sha256`

### Updating other tools

1. Update the version ARG in the Dockerfile
2. Ensure compute-hashes.sh defaults match Dockerfile.tools ARGs before running
3. Run `compute-hashes.sh` to get the new SHA256 hash
4. Update the corresponding SHA256 ARG in the Dockerfile
5. Test the build

```bash
# Compute hashes for current versions
./dockerfile/scripts/compute-hashes.sh

# Compute hash for a specific version
CCACHE_VERSION=4.11.0 ./dockerfile/scripts/compute-hashes.sh
```

## Hash Verification Sources

| Tool | Source |
|------|--------|
| uv | GitHub Container Registry page (SHA256 digest shown for each version) |
| ccache | GPG signatures available at release page |
| cmake | Official CMake download page checksums |
| mold | GitHub release page |
| doxygen | SourceForge release page |
| clangbuildanalyzer | GitHub release (compute from download) |
| curl | Official curl.se release archive + PGP signature; hash computed from a verified download |
| gdb | GNU announcement mailing list or FTP .sig files |
| iwyu | GitHub release (compute from download) |
| yq | GitHub release checksums file |
| zstd | GitHub release `*.tar.gz.sha256` sidecar |
| sfpi | Internal release artifacts |
| openmpi | OpenMPI download page checksums |
| riscv64 wheels | The RISE package index itself - its URLs are content-addressed by sha256, so the hash in `riscv64-wheels-cp312.txt` is the URL |

## Standalone Script Usage

The scripts can also be used outside Docker for local development:

```bash
# Install to /usr/local (default)
sudo ./install-ccache.sh

# Install to custom prefix
INSTALL_DIR=/opt/tools ./install-ccache.sh
```
