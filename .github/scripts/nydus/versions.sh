#!/usr/bin/env bash
# Pinned versions and SHA256 checksums for the Nydus tool chain used in CI.
# Sourced by .github/scripts/nydus/install.sh. Single place to bump versions.
#
# Checksums were copied from each project's published release checksum file
# (*.sha256sum / SHA256SUMS) and re-verified against the downloaded assets.
# Only linux/amd64 is pinned: every runner that uses this is amd64.
#
# shellcheck disable=SC2034  # variables are consumed by the sourcing script

# https://github.com/dragonflyoss/nydus/releases/tag/v2.3.4
# nydus-static: nydusify, nydus-image, nydusd, nydusctl, nydus-overlayfs
# Pinned to v2.3.4: v2.4.x explicitly calls reqwest::ClientBuilder::no_proxy()
# on the direct client while hardcoding temp_disable_proxy=true for registry
# auth token requests, which breaks on self-hosted runners behind an HTTP/HTTPS
# egress proxy (and v2.4.x's hickory-dns rejects non-standard /etc/resolv.conf).
NYDUS_VERSION="v2.3.4"
NYDUS_SHA256="8e899fcf31c72d81bd1a166209b210711c5d5b4caeffb5fc90ffb46c4d139b2b"

# https://github.com/containerd/nydus-snapshotter/releases/tag/v0.16.1
# containerd-nydus-grpc (the proxy snapshotter plugin)
NYDUS_SNAPSHOTTER_VERSION="v0.16.1"
NYDUS_SNAPSHOTTER_SHA256="6e8925642d90896b4dacd903b812548631f6f3dd12495b77bb16bffe533a8f82"

# https://github.com/containerd/containerd/releases/tag/v2.4.3 (static build)
CONTAINERD_VERSION="2.4.3"
CONTAINERD_SHA256="3c04696609939393e9943924009ce39177bdf0718d742b35796cb2b42adcbf05"

# https://github.com/opencontainers/runc/releases/tag/v1.5.3
# (the runc version containerd v2.4.3 is tested against: script/setup/runc-version)
RUNC_VERSION="v1.5.3"
RUNC_SHA256="50dcc0b257d724fe07f3852c2dda52340223f038227c7572644eec870741223e"

# https://github.com/containerd/nerdctl/releases/tag/v2.2.2 (minimal: nerdctl only)
# Pinned to 2.2.x: nerdctl 2.3.0+ switched pull to containerd 2.x's transfer service,
# which omits the snapshot image-ref label that nydus-snapshotter v0.16.1 requires
# when mounting RAFS ("failed to find image ref of snapshot").
NERDCTL_VERSION="2.2.2"
NERDCTL_SHA256="6f637760fb2875e3454e97c3de7438fd17281b5996908cbd8ee1c872b0653cc8"
