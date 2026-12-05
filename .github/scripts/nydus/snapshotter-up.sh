#!/usr/bin/env bash
# Start a private containerd + nydus-snapshotter pair on a CI runner.
#
# The pair is fully isolated from the runner's own Docker/containerd: its own
# root, state dir, socket and nerdctl namespace. Nothing in /etc is modified and
# the host Docker daemon is not restarted, so this is safe on long-lived
# self-hosted runners. Stop it with snapshotter-down.sh.
#
# Usage: snapshotter-up.sh
# Environment (all optional):
#   NYDUS_BIN_DIR       dir with binaries from install.sh runtime profile (required)
#   NYDUS_ROOT          persistent state root      (default: /var/lib/nydus-ci)
#   NYDUS_STATE         runtime state dir          (default: /run/nydus-ci)
#   NYDUS_PREFETCH_ALL  "true" lets nydusd prefetch the whole image in the
#                       background after mount     (default: false)
#   DOCKER_CONFIG       docker config dir used for registry credentials
#                       (default: $HOME/.docker)
#
# Writes these to $GITHUB_ENV / $GITHUB_OUTPUT when set:
#   NYDUS_NERDCTL  wrapper script: nerdctl bound to the private containerd
#   NYDUS_ROOT, NYDUS_STATE

set -euo pipefail

BIN="${NYDUS_BIN_DIR:?NYDUS_BIN_DIR must point at the install.sh runtime bin dir}"
ROOT="${NYDUS_ROOT:-/var/lib/nydus-ci}"
STATE="${NYDUS_STATE:-/run/nydus-ci}"
PREFETCH_ALL="${NYDUS_PREFETCH_ALL:-false}"
DOCKER_CONFIG_DIR="${DOCKER_CONFIG:-${HOME}/.docker}"

CTRD_SOCK="${STATE}/containerd/containerd.sock"
SNAP_SOCK="${STATE}/nydus/containerd-nydus-grpc.sock"
CONF_DIR="${ROOT}/etc"

# ── Preflight ────────────────────────────────────────────────────────────────
if ! sudo -n true 2> /dev/null; then
  echo "::error::Nydus runtime setup needs passwordless sudo on the runner (containerd, FUSE mounts)."
  exit 1
fi
if [ ! -e /dev/fuse ]; then
  sudo modprobe fuse 2> /dev/null || true
fi
if [ ! -e /dev/fuse ]; then
  echo "::error::/dev/fuse is not available; nydusd (fusedev driver) cannot mount RAFS images on this runner."
  exit 1
fi
if ! grep -qw overlay /proc/filesystems && ! sudo modprobe overlay 2> /dev/null; then
  echo "::error::overlayfs is not available on this runner."
  exit 1
fi
for b in containerd containerd-shim-runc-v2 runc nerdctl containerd-nydus-grpc nydusd nydus-image; do
  if [ ! -x "${BIN}/${b}" ]; then
    echo "::error::missing ${BIN}/${b}; run install.sh <prefix> runtime first"
    exit 1
  fi
done

sudo mkdir -p "$CONF_DIR" "${ROOT}/logs" "${STATE}/containerd" "${STATE}/nydus"

# ── Sanitize /etc/resolv.conf for nydusd (hickory-dns) ───────────────────────
# nydusd v2.4.x uses Rust's hickory-dns, which fails DNS resolution with
# "directive at line N is not recognized" if /etc/resolv.conf contains any
# non-standard directive (observed on self-hosted k8s runners). Back up the
# original and filter unrecognized directives; snapshotter-down.sh restores it.
if [ -r /etc/resolv.conf ]; then
  BAD_RESOLV=$(grep -nEv '^[[:space:]]*($|[#;]|(nameserver|domain|search|sortlist|options)([[:space:]]|$))' /etc/resolv.conf || true)
  if [ -n "$BAD_RESOLV" ]; then
    echo "::warning::Sanitizing /etc/resolv.conf for nydusd (hickory-dns); unrecognized lines: ${BAD_RESOLV}"
    if ! sudo test -f "${ROOT}/resolv.conf.orig"; then
      sudo cp -a /etc/resolv.conf "${ROOT}/resolv.conf.orig"
    fi
    grep -E '^[[:space:]]*($|[#;]|(nameserver|domain|search|sortlist|options)([[:space:]]|$))' "${ROOT}/resolv.conf.orig" \
      | sudo tee /etc/resolv.conf > /dev/null
  fi
fi

# ── nydusd config (one dedicated nydusd per image, FUSE driver, registry backend) ──
# nydusd v2.4.x explicitly calls reqwest's .no_proxy() when backend.config.proxy.url
# is empty, ignoring HTTP_PROXY/HTTPS_PROXY env vars. Forward the runner's proxy
# into nydusd's config so self-hosted runners behind an egress proxy can fetch blobs.
PROXY_URL="${NYDUS_PROXY_URL:-${HTTPS_PROXY:-${https_proxy:-${HTTP_PROXY:-${http_proxy:-}}}}}"
PROXY_JSON=""
if [ -n "$PROXY_URL" ]; then
  echo "Configuring nydusd backend proxy: ${PROXY_URL}"
  PROXY_JSON=$(printf ',\n        "proxy": {\n          "url": "%s",\n          "fallback": false\n        }' "$PROXY_URL")
fi

sudo tee "${CONF_DIR}/nydusd-config.fusedev.json" > /dev/null << EOF
{
  "device": {
    "backend": {
      "type": "registry",
      "config": {
        "timeout": 60,
        "connect_timeout": 10,
        "retry_limit": 3${PROXY_JSON}
      }
    },
    "cache": {
      "type": "blobcache"
    }
  },
  "mode": "direct",
  "digest_validate": false,
  "iostats_files": false,
  "enable_xattr": true,
  "amplify_io": 1048576,
  "fs_prefetch": {
    "enable": ${PREFETCH_ALL},
    "threads_count": 8,
    "merging_size": 1048576,
    "prefetch_all": ${PREFETCH_ALL}
  }
}
EOF

# ── nydus-snapshotter config (based on misc/snapshotter/config.toml @ v0.16.1) ──
sudo tee "${CONF_DIR}/nydus-snapshotter.toml" > /dev/null << EOF
version = 1
root = "${ROOT}/nydus"
address = "${SNAP_SOCK}"
daemon_mode = "dedicated"
cleanup_on_close = false

[system]
enable = true
address = "${STATE}/nydus/system.sock"

[daemon]
nydusd_config = "${CONF_DIR}/nydusd-config.fusedev.json"
nydusd_path = "${BIN}/nydusd"
nydusimage_path = "${BIN}/nydus-image"
fs_driver = "fusedev"
recover_policy = "restart"
threads_number = 4
log_rotation_size = 100

[cgroup]
# Leave the runner's cgroup hierarchy alone.
enable = false

[log]
log_to_stdout = false
level = "info"
dir = "${ROOT}/logs"

[metrics]
# Disabled: the default :9110 could collide with something on a shared runner.
address = ""

[remote]
convert_vpc_registry = false

[remote.auth]
enable_kubeconfig_keychain = false
enable_cri_keychain = false

[snapshot]
enable_nydus_overlayfs = false
sync_remove = true

[cache_manager]
disable = false
gc_period = "24h"
cache_dir = "${ROOT}/nydus/cache"

[image]
public_key_file = ""
validate_signature = false

[experimental]
enable_stargz = false
enable_referrer_detect = false
EOF

# ── containerd config (schema v3, containerd 2.x) ────────────────────────────
sudo tee "${CONF_DIR}/containerd.toml" > /dev/null << EOF
version = 3
root = "${ROOT}/containerd"
state = "${STATE}/containerd"
# CRI is not needed (nerdctl talks to containerd directly) and would try to set up CNI.
disabled_plugins = ["io.containerd.grpc.v1.cri"]

[grpc]
  address = "${CTRD_SOCK}"

[ttrpc]
  address = "${CTRD_SOCK}.ttrpc"

[debug]
  address = "${STATE}/containerd/debug.sock"
  level = "info"

[proxy_plugins]
  [proxy_plugins.nydus]
    type = "snapshot"
    address = "${SNAP_SOCK}"
EOF

# wait_for_socket <path> <name> <log>
wait_for_socket() {
  local sock="$1" name="$2" log="$3"
  for _ in $(seq 1 60); do
    if sudo test -S "$sock"; then
      echo "${name} is up (${sock})"
      return 0
    fi
    sleep 1
  done
  echo "::error::${name} did not come up within 60s"
  sudo tail -n 100 "$log" || true
  return 1
}

# ── Start nydus-snapshotter, then containerd ─────────────────────────────────
SNAP_LOG="${ROOT}/logs/containerd-nydus-grpc.stdout.log"
CTRD_LOG="${ROOT}/logs/containerd.log"

# start_bg <pidfile> <logfile> <command...>: run a root daemon detached, record its pid.
# All paths here are generated above (no spaces or quotes), so plain quoting is enough.
start_bg() {
  local pidfile="$1" logfile="$2"
  shift 2
  sudo -b sh -c "echo \$\$ > '${pidfile}'; exec $* >> '${logfile}' 2>&1 < /dev/null"
}

# DOCKER_CONFIG lets the snapshotter (and nydusd via it) reuse the registry
# credentials written by docker/login-action. Credentials are never echoed.
start_bg "${STATE}/nydus.pid" "$SNAP_LOG" \
  env "DOCKER_CONFIG=${DOCKER_CONFIG_DIR}" "PATH=${BIN}:/usr/sbin:/usr/bin:/sbin:/bin" \
  "${BIN}/containerd-nydus-grpc" --config "${CONF_DIR}/nydus-snapshotter.toml"
wait_for_socket "$SNAP_SOCK" "nydus-snapshotter" "$SNAP_LOG"

# PATH must contain BIN so containerd-shim-runc-v2 finds the pinned runc.
start_bg "${STATE}/containerd.pid" "$CTRD_LOG" \
  env "PATH=${BIN}:/usr/sbin:/usr/bin:/sbin:/bin" \
  "${BIN}/containerd" --config "${CONF_DIR}/containerd.toml"
wait_for_socket "$CTRD_SOCK" "containerd" "$CTRD_LOG"

sudo "${BIN}/ctr" --address "$CTRD_SOCK" version
if ! sudo "${BIN}/ctr" --address "$CTRD_SOCK" plugins ls | grep -E 'io\.containerd\.snapshotter\.v1\s+nydus\s+.*ok'; then
  echo "::error::containerd does not report the nydus proxy snapshotter as ok"
  sudo "${BIN}/ctr" --address "$CTRD_SOCK" plugins ls | grep -i snapshotter || true
  exit 1
fi

# ── nerdctl wrapper bound to the private containerd ──────────────────────────
WRAPPER="${BIN}/nerdctl-nydus"
cat > "$WRAPPER" << EOF
#!/usr/bin/env bash
# Generated by snapshotter-up.sh: nerdctl against the private containerd.
exec sudo env DOCKER_CONFIG="${DOCKER_CONFIG_DIR}" PATH="${BIN}:\${PATH}" \\
  "${BIN}/nerdctl" --address "${CTRD_SOCK}" --namespace nydus-ci \\
  --data-root "${ROOT}/nerdctl" --cgroup-manager cgroupfs "\$@"
EOF
chmod 0755 "$WRAPPER"
"$WRAPPER" version

if [ -n "${GITHUB_ENV:-}" ]; then
  {
    echo "NYDUS_NERDCTL=${WRAPPER}"
    echo "NYDUS_ROOT=${ROOT}"
    echo "NYDUS_STATE=${STATE}"
  } >> "$GITHUB_ENV"
fi
if [ -n "${GITHUB_OUTPUT:-}" ]; then
  {
    echo "nerdctl=${WRAPPER}"
    echo "containerd-address=${CTRD_SOCK}"
    echo "root=${ROOT}"
  } >> "$GITHUB_OUTPUT"
fi
echo "Nydus runtime ready: ${WRAPPER} --snapshotter nydus run <image>-nydus ..."
