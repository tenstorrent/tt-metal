# TT-Metalium Docker Build System

This directory contains the Docker build system for TT-Metalium, including multi-stage Dockerfiles, tool installation scripts, and a Bake file for build orchestration.

## Architecture Overview

### Docker Image Layers

```mermaid
flowchart TB
    subgraph GHCR [GHCR Container Registry]
        ToolImages[Tool Images<br/>ccache, mold, doxygen, clangbuildanalyzer,<br/>gdb, cmake, yq, zstd, sfpi, openmpi]
        VenvImages[Python Venv Images<br/>ci-build-venv, ci-test-venv]
        MainImages[Main Images<br/>ci-build-light, ci-build,<br/>ci-test-light, ci-test,<br/>dev-light, dev]
        BasicImages[Basic Images<br/>basic-dev, basic-ttnn-runtime]
        ManylinuxImage[ManyLinux Image]
        EvalImage[Evaluation Image]
    end

    subgraph Dockerfiles [Dockerfiles]
        DockerfileTools[Dockerfile.tools]
        DockerfilePython[Dockerfile.python]
        DockerfileMain[Dockerfile]
        DockerfileBasic[Dockerfile.basic-dev]
        DockerfileManylinux[Dockerfile.manylinux]
        DockerfileEval[Dockerfile.evaluation]
    end

    subgraph Orchestration [Build Orchestration]
        BakeFile[docker-bake.hcl]
    end

    BakeFile -->|defines targets| Dockerfiles
    DockerfileTools -->|build & push| ToolImages
    DockerfilePython -->|build & push| VenvImages
    ToolImages -->|"bake contexts / COPY --from"| DockerfileMain
    ToolImages -->|"bake contexts / COPY --from"| DockerfileBasic
    ToolImages -->|"bake contexts / COPY --from"| DockerfileManylinux
    ToolImages -->|"bake contexts / COPY --from"| DockerfileEval
    VenvImages -->|"bake contexts / COPY --from"| DockerfileMain
    DockerfileMain -->|build & push| MainImages
    DockerfileBasic -->|build & push| BasicImages
    DockerfileManylinux -->|build & push| ManylinuxImage
    DockerfileEval -->|build & push| EvalImage
```

- **Tool images** are built once by `Dockerfile.tools` and pushed to GHCR. They contain pre-built binaries (ccache, mold, doxygen, etc.) to avoid repeated downloads and compilations.
- **Python venv images** are built by `Dockerfile.python` and contain pre-installed Python dependencies for ci-build, ci-test, and the full dev environment.
- **Main images** pull pre-built layers via Bake `contexts` which resolve to either local builds or GHCR images, dramatically reducing build times. The `*-light` images intentionally consume only tool contexts and skip venv contexts; their non-light counterparts add the matching pre-built venv layer.
- **Final image tags are dependency-aware.** Platform image hashes include the canonical tool tag bundle and any consumed venv hash. The `dev` tag also includes the preceding main image hashes, making the `dev` image a registry canary for the main Docker image chain.
- **docker-bake.hcl** is the **true** single source of truth for all build targets, dependencies, and configuration — not just for local builds, but also for CI. CI scripts and workflows derive tool lists from `docker buildx bake --print` at runtime rather than maintaining parallel hardcoded lists.

Main `Dockerfile` stage inheritance:

```mermaid
flowchart LR
    base --> ci-build-light
    ci-build-light --> ci-build
    ci-build-light --> ci-test-light
    ci-test-light --> ci-test
    ci-test-light --> dev-light
    dev-light --> dev
    base --> release
    base --> release-models
```

### How Bake Contexts Work

Tool and venv layers are injected into Dockerfiles via [Docker Buildx Bake contexts](https://docs.docker.com/build/bake/). Each downstream Dockerfile declares stub stages (`FROM scratch AS ccache-layer`, etc.) that Bake overrides:

- **Locally:** `"target:ccache"` -- Bake builds the `ccache` target from `Dockerfile.tools` first, then wires its output into the main build.
- **In CI:** `"docker-image://ghcr.io/.../ccache:tag"` -- workflows pass context overrides to manual `docker buildx bake` CLI invocations.

This eliminates the need for `--build-arg TOOL_X_IMAGE=...` plumbing between Dockerfiles, shell scripts, and workflows.

### CI Workflow Architecture

```mermaid
flowchart TD
    subgraph MergeGate [merge-gate.yaml]
        MG[Merge Gate]
    end

    subgraph AllDocker [build-all-docker-images.yaml]
        Preflight["Preflight<br/>Harbor check + compute tags"]
        BuildTools[build-docker-tools.yaml]
        Build2204["build-docker-artifact.yaml<br/>Ubuntu 22.04"]
        Build2404["build-docker-artifact.yaml<br/>Ubuntu 24.04"]
        PrewarmCache["Prewarm Harbor cache"]

        Preflight -->|tool-data| BuildTools
        Preflight -->|platform-data| Build2204
        Preflight -->|platform-data| Build2404
        BuildTools -->|tool-tags| Build2204
        BuildTools -->|tool-tags| Build2404
        Build2204 --> PrewarmCache
        Build2404 --> PrewarmCache
    end

    subgraph DockerArtifact [build-docker-artifact.yaml]
        Metadata[📋 metadata]
        DAVenvs[🐍 venvs]
        Ubuntu[🐳 bake ubuntu]
        ML[🐳 bake manylinux]
        TagLatest[🏷️ tag-latest]

        Metadata --> DAVenvs
        Metadata --> Ubuntu
        Metadata --> ML
        DAVenvs --> Ubuntu
        Ubuntu --> TagLatest
        ML --> TagLatest
    end

    MG --> AllDocker
```

**Job naming convention:** Short job IDs (e.g., `tags`, `ubuntu`) with descriptive `name:` fields for the GitHub UI (e.g., "📋 Compute image tags").

| Emoji | Meaning |
|-------|---------|
| 📋 | Compute tags / check existence |
| 🔧 | Build tools |
| 🐍 | Python-related |
| 🐳 | Docker image builds |
| 🏷️ | Tagging / labeling |

### Why CI Uses Manual Bake

CI intentionally runs `docker buildx bake` through shell commands (wrapped by `.github/actions/manual-docker-bake`) instead of `docker/bake-action`.

- `docker/bake-action` consistently failed in this repository with registry metadata resolution timeouts during `HEAD` requests.
- The observed failures triggered after a short timeout window that is not configurable through the action inputs.
- Manual CLI invocation with explicit retries and host-builder selection proved reliable on the same runners.

The result is: same Bake targets and contexts, but a more controllable execution path.

### Manual Bake Command Pattern (CI)

Workflows build a newline-delimited `set` payload, then run bake manually. Venv
contexts are added per target: `ci-build` uses `ci-build-venv-layer`, `ci-test`
and `dev` use `ci-test-venv-layer`, and `ci-build-light`, `ci-test-light`,
and `dev-light` use no venv layer.

```bash
docker buildx bake -f dockerfile/docker-bake.hcl \
  --set "ci-build.contexts.cmake-layer=docker-image://ghcr.io/.../tools/cmake:tag" \
  --set "ci-build.contexts.ci-build-venv-layer=docker-image://ghcr.io/.../python-venv/ci-build:tag" \
  --set "ci-build.tags=ghcr.io/.../ubuntu-22.04-ci-build-amd64:<hash>" \
  --set "ci-build.output=type=image,push=true,compression=zstd,compression-level=22,force-compression=true,oci-mediatypes=true" \
  ci-build

docker buildx bake -f dockerfile/docker-bake.hcl \
  --set "dev-light.contexts.cmake-layer=docker-image://ghcr.io/.../tools/cmake:tag" \
  --set "dev-light.tags=ghcr.io/.../ubuntu-22.04-dev-light-amd64:<hash>" \
  --set "dev-light.output=type=image,push=true,compression=zstd,compression-level=22,force-compression=true,oci-mediatypes=true" \
  dev-light

docker buildx bake -f dockerfile/docker-bake.hcl \
  --set "dev.contexts.cmake-layer=docker-image://ghcr.io/.../tools/cmake:tag" \
  --set "dev.contexts.ci-test-venv-layer=docker-image://ghcr.io/.../python-venv/ci-test:tag" \
  --set "dev.tags=ghcr.io/.../ubuntu-22.04-dev-amd64:<hash>" \
  --set "dev.output=type=image,push=true,compression=zstd,compression-level=22,force-compression=true,oci-mediatypes=true" \
  dev
```

The same pattern is used for tools, venvs, main images, basic images, and manylinux.

### Tool Tags JSON Bundle

Tool image tags are passed between workflows as a single JSON bundle instead of 9 individual parameters. In CI, the JSON is parsed to generate Bake `--set` context overrides for manual `docker buildx bake` invocations.

**JSON bundle format:**
```json
{
  "ccache-tag": "ghcr.io/.../tools/ccache:4.10.2-<hash>",
  "mold-tag": "ghcr.io/.../tools/mold:2.42.0-<hash>",
  "doxygen-tag": "ghcr.io/.../tools/doxygen:1.16.1-<hash>",
  "clangbuildanalyzer-tag": "ghcr.io/.../tools/clangbuildanalyzer:1.6.0-<hash>",
  "gdb-tag": "ghcr.io/.../tools/gdb:14.2-<hash>",
  "cmake-tag": "ghcr.io/.../tools/cmake:4.2.3-<hash>",
  "yq-tag": "ghcr.io/.../tools/yq:v4.44.6-<hash>",
  "zstd-tag": "ghcr.io/.../tools/zstd:1.5.7-<hash>",
  "sfpi-tag": "ghcr.io/.../tools/sfpi:<version>-<hash>",
  "openmpi-tag": "ghcr.io/.../tools/openmpi:v5.0.7-<hash>"
}
```

## When to Use CI vs Local Builds

- **CI (GitHub Actions)**: The `build-docker-artifact.yaml` workflow builds tool images, Python venv images, and main images automatically using manual `docker buildx bake` with GHCR context overrides. Used by merge-gate, pr-gate, and build-artifact.
- **Local development**: Use `docker buildx bake -f dockerfile/docker-bake.hcl <target>` directly. Bake automatically builds required tool and venv dependencies first.

## Local Builds

### Quick Start

```bash
# Build the development image (tools+venvs built automatically)
docker buildx bake -f dockerfile/docker-bake.hcl dev

# Build the development image without pre-built venv layers
docker buildx bake -f dockerfile/docker-bake.hcl dev-light

# Ubuntu 24.04 variant — PYTHON_VERSION must match: 22.04→3.10, 24.04→3.12
UBUNTU_VERSION=24.04 PYTHON_VERSION=3.12 docker buildx bake -f dockerfile/docker-bake.hcl dev

# Build CI test image
docker buildx bake -f dockerfile/docker-bake.hcl ci-test

# Dry run (show what would be built)
docker buildx bake -f dockerfile/docker-bake.hcl --print dev

# Force rebuild with no cache
docker buildx bake -f dockerfile/docker-bake.hcl --no-cache dev
```

### Targets

| Target | Description |
|--------|-------------|
| `dev` | Development image (default), built from `dev-light` plus `ci-test-venv-layer` |
| `dev-light` | Development image without pre-built Python venv layers |
| `ci-build` | CI build image, built from `ci-build-light` plus `ci-build-venv-layer` |
| `ci-build-light` | CI build image without pre-built Python venv layers |
| `ci-test` | CI test image, built from `ci-test-light` plus `ci-test-venv-layer` |
| `ci-test-light` | CI test image without pre-built Python venv layers |
| `release` | Release image |
| `release-models` | Release models image |
| `basic-dev` | Basic dev image |
| `basic-ttnn-runtime` | Basic TTNN runtime image |
| `manylinux` | ManyLinux wheel build image |
| `evaluation` | Evaluation build image |
| `tools` | All tool images only |
| `venvs` | All Python venv images only |
| `all` | Everything |

## Dockerfiles

| Dockerfile | Purpose | Targets |
|------------|---------|---------|
| `Dockerfile` | Main CI/build/dev images | ci-build-light, ci-build, ci-test-light, ci-test, dev-light, dev, release, release-models |
| `Dockerfile.basic-dev` | Minimal dev environment | base, basic-ttnn-runtime |
| `Dockerfile.evaluation` | Evaluation builds | evaluation |
| `Dockerfile.manylinux` | ManyLinux wheel builds | manylinux |
| `Dockerfile.python` | Python venv images | ci-build-venv, ci-test-venv |
| `Dockerfile.tools` | Tool images | ccache, mold, doxygen, clangbuildanalyzer, gdb, cmake, yq, zstd, sfpi, openmpi |

## Key Files

| File | Purpose |
|------|---------|
| `docker-bake.hcl` | Single source of truth for all build targets and dependencies |
| `Dockerfile.tools` | Tool versions, hashes, and install stages |

## Workflow Files

| Workflow | Purpose |
|----------|---------|
| `build-all-docker-images.yaml` | Orchestrates preflight, tool, and platform builds; outputs all image tags |
| `build-docker-artifact.yaml` | Builds images for a single platform (Ubuntu 22.04 or 24.04) |
| `build-docker-tools.yaml` | Builds tool images, outputs `tool-tags` JSON |
| `build-docker-python-venvs.yaml` | Builds Python venv images |
| `build-evaluation-image.yaml` | Builds the evaluation image with explicit tool layer build-contexts |
| `check-harbor.yaml` | Checks Harbor registry availability, outputs `harbor-prefix` |

## Utility Scripts And Actions

These utilities are part of the build architecture even though they are not Dockerfiles or top-level workflows. They explain why adding a tool touches more than just `Dockerfile.tools`.

| Utility | Purpose | Why it is separate |
|---------|---------|--------------------|
| `.github/scripts/compute-tool-tags.sh` | Computes deterministic `tool-tags` JSON such as `ccache-tag` or `sfpi-tag` from the tool version source of truth plus install-script content hashes | This script is pure tag computation. It does not check the registry. Keeping it pure makes the tag format reusable anywhere a workflow needs the canonical tag values |
| `.github/scripts/compute-tool-data.sh` | Wraps `compute-tool-tags.sh`, checks whether each tool image already exists, and emits `*_exists` booleans plus `any_missing`. With `--targets "<bake targets>"` it narrows the required set to the tool layers those targets consume, plus `dockerfile-frontend`, `syft-scanner` and `oras` | CI needs both the tag values and the build/no-build decision. Separating this from `compute-tool-tags.sh` avoids duplicating tag logic while keeping registry access optional. The `--targets` narrowing is what keeps an architecture from being required to build tool layers none of its images copy |
| `.github/scripts/compute-platform-data.sh` | Computes tags, existence metadata, and venv required flags for platform images and Python venv images, including all `*-light` images | Tool and venv changes affect downstream image hashes. This script checks the dependency-aware `dev` image first as a canary, then inspects light image manifests and only checks dependency manifests when a missing final image needs them |
| `.github/scripts/dockerfile-hash.sh` | Hashes a Dockerfile together with its `COPY` inputs and selected extra files | This is the cache-drift guardrail for content-addressed image tags. When tool-related files change, downstream image tags change automatically |
| `.github/actions/manual-docker-bake` | Shared wrapper that runs `docker buildx bake` via CLI with retries, env setup, and post-build validation | CI intentionally uses manual Bake instead of `docker/bake-action`, so this action centralizes the reliable invocation pattern in one place |
| `.github/scripts/get-target-tools.sh` | Queries `docker buildx bake --print <target>` and returns space-separated tool names by extracting `-layer` context keys. For groups (e.g. `tools`), returns the group's targets array. Used by workflows to derive tool lists without hardcoding them | Centralizes the bake `--print` query pattern so all callers (`build-docker-artifact.yaml`, `build-docker-tools.yaml`, `validate-docker-bake-ci.py`) get tool lists from the same source |
| `.github/actions/prewarm-images` | Pulls images through Harbor or GHCR to warm caches after builds | `tool-tags` is consumed as structured JSON outside the build steps themselves, so adding a new `"<tool>-tag"` key may require updating explicit key lists in callers such as `build-all-docker-images.yaml` |

### Why both `compute-tool-tags` and `compute-tool-data` exist

- `compute-tool-tags.sh` answers: "What should the tag be for this tool image?"
- `compute-tool-data.sh` answers: "What should the tags be, and which of those images are already present in the registry?"
- The split matters because some callers only need canonical tags, while others also need existence checks to decide whether to skip or trigger builds.
- It also keeps local validation easy: you can run `compute-tool-tags.sh` without requiring registry access, and only use `compute-tool-data.sh` when you want the CI-style missing-image decision.

## Architectures

Images are built for one architecture at a time, named in Docker's spelling
(`amd64`, `arm64`, `riscv64`) and carried through as a `--arch` argument to the
tag scripts and an `architecture` input to the workflows. Tool image tags end
in `-<arch>`, so the three never collide in the registry.

| Architecture | How it is built | Status |
|---|---|---|
| `amd64` | Native, on the Tenstorrent pool | Everything |
| `arm64` | Native, on GitHub-hosted `ubuntu-24.04-arm` | CI images, manylinux images, release images, wheels |
| `riscv64` | Cross-compiled on an `amd64` runner; only the image assembly is emulated | Release image only, and only on Ubuntu 24.04 |

riscv64 has no runner pool anywhere, so its build is a real cross build:
`cmake/riscv64-linux-clang-20-cross-toolchain.cmake`, a sysroot from
`scripts/build-riscv64-sysroot.sh`, and the code generators from
`scripts/build-host-tools.sh`, which run on the build host and so are built for
it rather than for the target. Ubuntu 22.04 is refused for riscv64 because the
release image builds its venv with uv's managed Python and
`python-build-standalone` publishes no riscv64 Python 3.10.

### Which tool layers an architecture builds

The preflight does not build every tool for every architecture. It builds the
layers the images that architecture publishes actually consume, which
`.github/scripts/compute-tool-data.sh --targets` derives from those targets'
bake contexts.

| Image | Tool layers |
|---|---|
| `release` | `cmake` `zstd` `openmpi` `sfpi` `wheelhouse` |
| `release-models` | `cmake` `zstd` `openmpi` `sfpi` |
| CI and developer images | the above plus `ccache` `mold` `doxygen` `clangbuildanalyzer` `gdb` `yq` `curl` `iwyu` |

Every image build additionally needs `dockerfile-frontend` (the `# syntax=`
frontend) and `syft-scanner` and `oras` (SBOM generation and enrichment),
which are not layers in any image.

Because those three are not layers, they are the only tools whose tags carry
no `-<arch>` suffix. They run on the machine doing the build rather than
inside the image being built - BuildKit pulls the frontend and the SBOM
generator itself, and `manual-docker-bake.sh` extracts `oras` and executes it
on the runner - so each is published as a single multi-platform tag and every
consumer resolves the architecture it needs. That also keeps the frontend tag
equal to the literal `# syntax=` line at the top of each Dockerfile, which
cannot carry a suffix.

riscv64 publishes `release` alone, so this is the difference between six tool
layers and sixteen. The nine it does not need cost about 1h45m of emulation
between them, and one of them - `iwyu` - used to fail outright there. Wiring a layer into
`_main-common` rather than `_main-ci-common` therefore has a real cost: put
each one on the narrowest target that copies it.

### Selecting per-architecture sources

Several upstreams do not publish a build for every architecture. The pattern
everywhere is one stage per architecture plus a selector, because BuildKit only
builds the stages the final target actually reaches - so the two that are not
needed are never pulled or run:

```dockerfile
ARG TARGETARCH            # before the first FROM, or FROM cannot expand it

FROM <published binary>        AS <tool>-builder-amd64
FROM <published binary>        AS <tool>-builder-arm64
FROM <built from source>       AS <tool>-builder-riscv64
FROM <tool>-builder-${TARGETARCH} AS <tool>-builder
```

Where it is used today, and why:

| Tool | amd64 | arm64 | riscv64 |
|---|---|---|---|
| `uv` | official image | official image | release tarball - astral-sh publishes no riscv64 image |
| `cmake` | Kitware binary | Kitware binary | cross-built from the same source release - Kitware publishes x86_64 and aarch64 only, and Ubuntu's 3.28 would configure under a different policy set than `cmake_minimum_required(VERSION 3.25...4.2)` gives everyone else |
| `doxygen` | published binary | built from source | built from source - doxygen.nl publishes one Linux binary and it is x86_64 |
| `manylinux` base | `manylinux_2_34_x86_64` | `manylinux_2_34_aarch64` | `manylinux_2_39_riscv64` - the riscv64 baseline starts at 2_39, and that image is Rocky 10, not AlmaLinux 9 |
| `wheelhouse` | empty | empty | eight prebuilt Python wheels, mirrored and pinned - see below |
| `openmpi` | native, in manylinux | native, in manylinux | cross-built on an amd64 builder against a riscv64 sysroot - see below |
| `iwyu` | jammy + apt.llvm.org | jammy + apt.llvm.org | noble + the distro archive - apt.llvm.org publishes no riscv64 for any codename, and jammy's own archive stops at clang-15 |

A stage that only downloads and unpacks is pinned to
`--platform=$BUILDPLATFORM`: there is nothing to gain from running it emulated.

### OpenMPI on riscv64

OpenMPI is cross-built rather than emulated. Under QEMU this layer took 1h57m
on 20 cores, which was the single most expensive step in the riscv64 pipeline,
and almost none of it was compilation: UCX's and OpenMPI's `configure`, and
OpenMPI's `autogen.pl`, are thousands of small compile-link-run probes, which
is exactly the workload emulation is worst at.

The `openmpi-builder-cross` stage runs an Ubuntu 24.04 cross toolchain
(`gcc-riscv64-linux-gnu`) on `$BUILDPLATFORM` against a riscv64 sysroot, and
Slurm, UCX and OpenMPI are all configured with `--host=riscv64-linux-gnu`. The
install scripts take `CROSS_HOST` and `CROSS_SYSROOT`; unset, they build
natively exactly as before, which is what amd64 and arm64 still do.

The sysroot is assembled by the target distribution's own `dnf` inside an
emulated `manylinux_2_39_riscv64` container and then copied out - about 45s,
and the only emulated step left. Doing it that way rather than from Ubuntu's
cross packages keeps the glibc the result is built against identical to the
one the native build used. Rocky keeps `/lib` and `/lib64` as symlinks into
`/usr`, and the dynamic linker is named through `/lib`, so the stage recreates
both; without them the link step fails with `cannot find
/lib/ld-linux-riscv64-lp64d.so.1 inside /sysroot`.

Two guards had to change, because they ran target binaries: the munge check
now reads `DT_NEEDED` with `readelf` instead of `ldd`, and the UCX component
check looks for `mca_osc_ucx_component` and `mca_pml_ucx_component` in
`libmpi` with `nm` instead of asking `ompi_info`. Both are equivalent here
because the build disables the MCA DSOs, so the components are linked into
`libmpi` itself. Native builds still use `ldd` and `ompi_info`.

### Python dependencies on riscv64

The release image installs the ttnn wheel into a venv, and ttnn's dependency
closure contains eight packages with compiled extensions: `numpy`, `pandas`,
`pyyaml`, `pillow`, `matplotlib`, `contourpy`, `kiwisolver` and `ml_dtypes`.
PyPI publishes no riscv64 wheel for any of them, so a plain install falls back
to building each from its sdist - under emulation, on every build. numpy and
pandas alone are most of an hour.

The `wheelhouse` tool layer mirrors prebuilt riscv64 wheels instead. They come
from the RISE project's package index, which builds them on native riscv64
hardware; `dockerfile/riscv64-wheels-cp312.txt` pins each one by sha256, and
`fetch-riscv64-wheels.sh` verifies every file before it lands. The layer is
published to Tenstorrent's registry like every other tool image, so the release
build installs from our own registry and reaches no third-party index.

Mirroring is a download, not a build, so the whole layer is pinned to
`$BUILDPLATFORM` and never emulated: 24s for riscv64, and an empty wheelhouse
in a quarter of a second for amd64 and arm64, which resolve from PyPI as
before. `create-release-venv.sh` keeps one code path for all three - uv's
managed Python everywhere - and on riscv64 adds `--find-links`, a constraint
pinning each package to the mirrored version, and `--only-binary` for those
eight, so a pin that fails to bind fails the build instead of quietly starting
an hour-long compile.

The wheels are cp312-only, which is consistent with riscv64 being restricted to
Ubuntu 24.04. Bumping Python means re-resolving the manifest and bumping
`ARG WHEELHOUSE_VERSION`; both the fetch script and the venv script check the
interpreter tag and say so rather than falling through to sdist builds.

### What the emulated builds cost

riscv64 tool layers are built under emulation, which is the slowest thing in
the pipeline by a wide margin. Measured on a 20-core x86_64 host:

| Tool image | riscv64 | Note |
|---|---|---|
| `cmake` | 2m28s | Cross-built, not emulated - it runs on the build machine |
| `zstd` | 5m05s | |
| `curl` | 23m38s | OpenSSL is statically linked into it |
| `openmpi` | 1h57m | UCX plus OpenMPI from git, with autogen |

That is why riscv64's tool layers go to the large runner pool rather than a
shared runner: on four cores, openmpi alone would be in reach of the six-hour
job limit. The tags are content-addressed, so this is paid once per version
bump, not per build.

For comparison, arm64 is native in CI but emulated here, which is why a local
cross-check is misleading about it: doxygen from source took 45m10s emulated
and well under a minute's worth of that work natively.

### Adding an architecture to a tool

1. Add `ARG <TOOL>_SHA256_<ARCH>` next to the others in `Dockerfile.tools` and
   fill it from `dockerfile/scripts/compute-hashes.sh <tool>`, which reads every
   version out of `Dockerfile.tools` and prints one hash per architecture, named
   exactly as the ARG that holds it. It says so when an architecture has no
   published build.
2. If there is no published build, add a second install script and the selector
   stages above. Name it `install-<tool>-source.sh` or `install-<tool>-cross.sh`:
   `compute-tool-tags.sh` picks up those two suffixes automatically, so editing
   one moves the tool tag. Any other name leaves the script outside the tag and
   a stale image will be reused.
3. Leave the ARG empty rather than guessing a hash. The install script then
   fails with an explanation instead of installing the wrong architecture.

## Adding a New Tool

Use this checklist when adding a new tool. All listed files must be updated to avoid build failures or cache drift.

| # | File | Change |
|---|------|--------|
| 1 | `dockerfile/Dockerfile.tools` | Add version metadata (`ARG <TOOL>_VERSION` or `ARG <TOOL>_TAG`, plus `ARG <TOOL>_SHA256` when applicable) unless the tool already has an external single source of truth like `sfpi`. Add a builder stage that installs into `/install`, then add `FROM scratch AS <tool>` as the exported tool target |
| 2 | `dockerfile/scripts/install-<tool>.sh` | Create or reuse an install script unless the tool is copied directly from an official pinned image. Follow existing script conventions: `set -euo pipefail`, SHA256 verification, and install into `/install` or `/install/...` |
| 3 | `dockerfile/docker-bake.hcl` | Add `target "<tool>"`, add it to group `tools`, and wire `<tool>-layer = "target:<tool>"` into every consumer target that should receive it: `_main-common` (the `base` stage, so every main image), `_main-ci-common` (the CI and developer images only), `_basic-common`, `manylinux`, and/or `evaluation`. Wire it into the narrowest one that works - the contexts are read as the answer to "which tool images does this target need?", so a tool listed on a target that never copies it gets built for every architecture that publishes that target |
| 4 | Consuming Dockerfiles (`dockerfile/Dockerfile`, `dockerfile/Dockerfile.basic-dev`, `dockerfile/Dockerfile.manylinux`, `dockerfile/Dockerfile.evaluation`) | For each image that uses the tool, add `FROM scratch AS <tool>-layer` and the actual `COPY --from=<tool>-layer ...` or `RUN --mount=from=<tool>-layer ...` usage. Do not add only the stub; the tool must also be consumed in the build stage |
| 5 | `.github/scripts/compute-tool-tags.sh` | Add version extraction from the real source of truth, compute the content hash from the install script and any version file(s), then add the new `--arg` and `"<tool>-tag"` JSON entry |
| 6 | `.github/scripts/compute-tool-data.sh` | **No changes needed.** The `TOOLS` list and per-tool existence flags are derived automatically - from the `tools` group by default, and from the named targets' `-layer` contexts when a caller passes `--targets` |
| 7 | `.github/workflows/build-docker-tools.yaml` | **No changes needed.** The `add_if_missing` loop now iterates over bake group targets automatically |
| 8 | `.github/workflows/build-docker-artifact.yaml` | **No changes needed for tool-only additions.** `ALL_TOOLS`, `BASIC_TOOLS`, and the manylinux tool loop are derived automatically from `docker buildx bake --print` via `get-target-tools.sh`. Update this workflow when adding/removing image targets or changing per-target venv context wiring |
| 9 | `.github/scripts/get-target-tools.sh` | **No changes needed for tool-only additions.** Tool lists are derived from bake at runtime. Update comments/examples if target names or groups change |
| 10 | `.github/workflows/build-evaluation-image.yaml` | If `dockerfile/Dockerfile.evaluation` uses the tool, expose `<tool>-tag` from `check-tool-images` and add `<tool>-layer=docker-image://...` to `build-contexts` |
| 11 | Other explicit `tool-tags` consumers (currently `build-all-docker-images.yaml`) | If a workflow enumerates JSON keys explicitly, add the new `"<tool>-tag"` key there too so prewarming/reporting includes the new image |

### Validation steps

Before considering the change complete, validate all of the following:

1. `docker buildx bake -f dockerfile/docker-bake.hcl --print tools` shows the new tool target.
2. `docker buildx bake -f dockerfile/docker-bake.hcl --print <consumer-target>` shows the new `<tool>-layer` context for each image that should consume it.
3. `.github/scripts/compute-tool-tags.sh <repo>` emits a `"<tool>-tag"` entry.
4. `.github/scripts/compute-tool-data.sh <repo> --no-check-exists` emits a `<tool>_exists` field.

Optional but recommended follow-up docs:

- Add the new script to `dockerfile/scripts/README.md` if you created one.
- Update any comments or tool lists in Dockerfiles that enumerate the available tools.

### AI agent prompt

Use this prompt when asking an AI to add a new tool:

```
Add a new tool "<tool-name>" to the TT-Metalium Docker build system.

Requirements:
- First inspect the existing patterns in `dockerfile/Dockerfile.tools`, `dockerfile/docker-bake.hcl`, `.github/scripts/compute-tool-tags.sh`, and `.github/workflows/build-evaluation-image.yaml`.
- Determine which images should consume the tool: main (`dockerfile/Dockerfile`), basic (`dockerfile/Dockerfile.basic-dev`), manylinux (`dockerfile/Dockerfile.manylinux`), and/or evaluation (`dockerfile/Dockerfile.evaluation`).
- Update every required file from the "Adding a New Tool" checklist in `dockerfile/README.md`.
- In `Dockerfile.tools`, add the builder stage and exported `FROM scratch AS <tool>` stage. Install into `/install`. If the tool follows a special source-of-truth pattern like `sfpi` or `openmpi`, preserve that pattern instead of forcing a generic `<TOOL>_VERSION`/`<TOOL>_SHA256` layout.
- Create or reuse `dockerfile/scripts/install-<tool>.sh` unless the tool can be copied from an official pinned image.
- In `docker-bake.hcl`, add the target, add it to the `tools` group, and wire `<tool>-layer` into the contexts of every consumer target that should receive it.
- In consumer Dockerfiles, add both the `FROM scratch AS <tool>-layer` stub and the actual `COPY --from` or `RUN --mount=from` usage.
- In `.github/scripts/compute-tool-tags.sh`, add version extraction and hash computation for the new tool.
- If evaluation uses the tool, update `.github/workflows/build-evaluation-image.yaml`.
- If `build-all-docker-images.yaml` enumerates tool-tags keys explicitly, add the new key there.
- For tool-only additions, do not edit `build-docker-artifact.yaml`, `build-docker-tools.yaml`, `compute-tool-data.sh`, `validate-docker-bake-ci.py`, or `get-target-tools.sh` unless validation shows a mismatch; these derive tool lists automatically from `docker buildx bake --print` at runtime. For image target or venv wiring changes, update the affected workflow and validation logic explicitly.
- Match the style of existing tools such as `ccache`, `cmake`, `openmpi`, or `sfpi`, whichever is structurally closest.

Validation:
- Run `docker buildx bake -f dockerfile/docker-bake.hcl --print tools`
- Run `docker buildx bake -f dockerfile/docker-bake.hcl --print <each consumer target you changed>`
- Run `.github/scripts/compute-tool-tags.sh <repo>`
- Run `.github/scripts/compute-tool-data.sh <repo> --no-check-exists`

After editing, summarize:
1. which files changed,
2. which images now consume the tool,
3. the generated JSON key name (`<tool>-tag`),
4. any special cases or assumptions.
```

## Scripts

See [scripts/README.md](scripts/README.md) for:
- Tool installation scripts (install-ccache.sh, install-mold.sh, etc.)
- How to update tool versions
- Hash verification and compute-hashes.sh
