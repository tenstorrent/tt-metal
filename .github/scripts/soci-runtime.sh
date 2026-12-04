#!/usr/bin/env bash
# Run an isolated containerd + soci-snapshotter-grpc pair on a CI runner.
#
# Usage:
#   soci-runtime.sh start      start both daemons in the background (idempotent)
#   soci-runtime.sh stop       stop containers and daemons, unmount, delete state
#   soci-runtime.sh status     print plugin status
#   soci-runtime.sh nerdctl …  run nerdctl against the isolated containerd
#
# Isolation: nothing here touches the runner's own Docker daemon or system
# containerd. Every path (root, state, sockets, nerdctl data root, Docker
# credentials) lives under SOCI_RT_ROOT / SOCI_RT_STATE, so the pair can run
# next to a shared Docker install and be removed without trace by `stop`.
#
# Requires: passwordless sudo (or running as root), /dev/fuse, overlayfs, and
# the binaries from `soci-install-tools.sh <bin> soci nerdctl` in SOCI_RT_BIN.
#
# Env:
#   SOCI_RT_BIN       dir with containerd, containerd-shim-runc-v2, runc, nerdctl, soci-snapshotter-grpc
#   SOCI_RT_ROOT      persistent dir (default ${RUNNER_TEMP:-/tmp}/soci-rt)
#   SOCI_RT_STATE     runtime dir for sockets (default /run/soci-rt)
#   SOCI_RT_LOG_LEVEL soci-snapshotter log level (default debug, needed to see per-layer lazy/eager decisions)
#   SOCI_RT_BACKGROUND_FETCH  "true" (default) keeps soci's background fetcher on; "false" disables it so
#                     byte counts reflect only on-demand fetches
#   DOCKER_CONFIG     if set (or ~/.docker/config.json exists) credentials are copied for the daemons

set -euo pipefail

SOCI_RT_BIN="${SOCI_RT_BIN:?SOCI_RT_BIN must point at the installed binaries}"
SOCI_RT_ROOT="${SOCI_RT_ROOT:-${RUNNER_TEMP:-/tmp}/soci-rt}"
SOCI_RT_STATE="${SOCI_RT_STATE:-/run/soci-rt}"
SOCI_RT_LOG_LEVEL="${SOCI_RT_LOG_LEVEL:-debug}"
SOCI_RT_BACKGROUND_FETCH="${SOCI_RT_BACKGROUND_FETCH:-true}"
NAMESPACE="soci-ci"

SUDO=""
if [ "$(id -u)" -ne 0 ]; then
  SUDO="sudo"
fi

CTR_SOCK="${SOCI_RT_STATE}/containerd.sock"
SOCI_SOCK="${SOCI_RT_STATE}/soci-snapshotter-grpc.sock"
CONF_DIR="${SOCI_RT_ROOT}/etc"
LOG_DIR="${SOCI_RT_ROOT}/logs"

nerdctl_cmd() {
  # PATH must include SOCI_RT_BIN so nerdctl finds containerd-shim-runc-v2/runc via containerd.
  $SUDO env PATH="${SOCI_RT_BIN}:${PATH}" \
    NERDCTL_TOML="${CONF_DIR}/nerdctl.toml" \
    DOCKER_CONFIG="${CONF_DIR}/docker" \
    "${SOCI_RT_BIN}/nerdctl" "$@"
}

wait_for_socket() {
  local sock="$1" name="$2" log="$3"
  for _ in $(seq 1 60); do
    if $SUDO test -S "$sock"; then
      return 0
    fi
    sleep 1
  done
  echo "::error::${name} did not create ${sock} within 60s" >&2
  $SUDO tail -n 50 "$log" >&2 || true
  return 1
}

write_configs() {
  # Logs are created by the calling (non-root) shell's redirections, and uploaded as
  # artifacts later, so the log dir must be owned by the invoking user.
  mkdir -p "$LOG_DIR"
  $SUDO mkdir -p "$CONF_DIR/docker" "$SOCI_RT_STATE" \
    "${SOCI_RT_ROOT}/containerd" "${SOCI_RT_ROOT}/soci" "${SOCI_RT_ROOT}/nerdctl"

  $SUDO tee "${CONF_DIR}/containerd.toml" > /dev/null <<EOF
version = 3
root = "${SOCI_RT_ROOT}/containerd"
state = "${SOCI_RT_STATE}/containerd"
# CRI is not needed and would compete with any CRI on the host.
disabled_plugins = ["io.containerd.grpc.v1.cri", "io.containerd.cri.v1.images", "io.containerd.cri.v1.runtime"]

[grpc]
  address = "${CTR_SOCK}"

[ttrpc]
  address = "${SOCI_RT_STATE}/containerd.sock.ttrpc"

[debug]
  address = "${SOCI_RT_STATE}/containerd-debug.sock"

[proxy_plugins]
  [proxy_plugins.soci]
    type = "snapshot"
    address = "${SOCI_SOCK}"
    [proxy_plugins.soci.exports]
      root = "${SOCI_RT_ROOT}/soci/"
      enable_remote_snapshot_annotations = "true"
EOF

  local bg_disable="false"
  if [ "$SOCI_RT_BACKGROUND_FETCH" != "true" ]; then
    bg_disable="true"
  fi
  $SUDO tee "${CONF_DIR}/soci-snapshotter.toml" > /dev/null <<EOF
[content_store]
  type = "soci"
  containerd_address = "${CTR_SOCK}"

[background_fetch]
  disable = ${bg_disable}

[pull_modes]
  [pull_modes.soci_v2]
    enable = true
EOF

  $SUDO tee "${CONF_DIR}/nerdctl.toml" > /dev/null <<EOF
address = "unix://${CTR_SOCK}"
namespace = "${NAMESPACE}"
data_root = "${SOCI_RT_ROOT}/nerdctl"
EOF

  # Credentials for nerdctl (fetching manifests) and for the snapshotter (lazy blob
  # fetches). Both read DOCKER_CONFIG; it is pointed at a private copy so the runner's
  # root user config is never modified.
  local src_cfg="${DOCKER_CONFIG:-${HOME}/.docker}/config.json"
  if [ -f "$src_cfg" ]; then
    $SUDO install -m 0600 "$src_cfg" "${CONF_DIR}/docker/config.json"
  else
    echo '{}' | $SUDO tee "${CONF_DIR}/docker/config.json" > /dev/null
  fi
}

start() {
  if $SUDO test -S "$CTR_SOCK" && $SUDO test -S "$SOCI_SOCK"; then
    echo "soci runtime already running"
    return 0
  fi
  if [ ! -e /dev/fuse ]; then
    $SUDO modprobe fuse || true
  fi
  if [ ! -e /dev/fuse ]; then
    echo "::error::/dev/fuse is not available; the SOCI snapshotter cannot lazy-load without FUSE" >&2
    return 1
  fi

  write_configs

  # setsid + nohup: keep the daemons alive across GitHub Actions step boundaries.
  $SUDO env DOCKER_CONFIG="${CONF_DIR}/docker" PATH="${SOCI_RT_BIN}:${PATH}" \
    setsid nohup "${SOCI_RT_BIN}/soci-snapshotter-grpc" \
      --address "$SOCI_SOCK" \
      --root "${SOCI_RT_ROOT}/soci" \
      --config "${CONF_DIR}/soci-snapshotter.toml" \
      --log-level "$SOCI_RT_LOG_LEVEL" \
      > "${LOG_DIR}/soci-snapshotter.log" 2>&1 < /dev/null &
  wait_for_socket "$SOCI_SOCK" soci-snapshotter-grpc "${LOG_DIR}/soci-snapshotter.log"

  $SUDO env PATH="${SOCI_RT_BIN}:${PATH}" \
    setsid nohup "${SOCI_RT_BIN}/containerd" --config "${CONF_DIR}/containerd.toml" \
      > "${LOG_DIR}/containerd.log" 2>&1 < /dev/null &
  wait_for_socket "$CTR_SOCK" containerd "${LOG_DIR}/containerd.log"

  status
}

status() {
  local plugins
  plugins=$($SUDO env PATH="${SOCI_RT_BIN}:${PATH}" "${SOCI_RT_BIN}/ctr" --address "$CTR_SOCK" plugins ls)
  echo "$plugins" | grep -E 'snapshotter|TYPE' || true
  if ! echo "$plugins" | grep -E 'io\.containerd\.snapshotter\.v1[[:space:]]+soci[[:space:]].*ok' > /dev/null; then
    echo "::error::containerd does not report the soci snapshotter plugin as ok" >&2
    return 1
  fi
}

stop() {
  if $SUDO test -S "$CTR_SOCK"; then
    local ids
    ids=$(nerdctl_cmd ps -aq 2>/dev/null || true)
    if [ -n "$ids" ]; then
      # shellcheck disable=SC2086
      nerdctl_cmd rm -f $ids > /dev/null 2>&1 || true
    fi
  fi
  # Match on our unique config/socket paths only; never touch the host's daemons.
  $SUDO pkill -f -- "--config ${CONF_DIR}/containerd.toml" || true
  $SUDO pkill -f -- "--address ${SOCI_SOCK}" || true
  sleep 2
  # Lazily-loaded layers are FUSE mounts under the snapshotter root.
  awk -v root="$SOCI_RT_ROOT" 'index($2, root) == 1 {print $2}' /proc/mounts | sort -r | while read -r m; do
    $SUDO umount -l "$m" || true
  done
  $SUDO rm -rf "$SOCI_RT_ROOT" "$SOCI_RT_STATE"
}

cmd="${1:-}"
shift || true
case "$cmd" in
  start) start ;;
  stop) stop ;;
  status) status ;;
  nerdctl) nerdctl_cmd "$@" ;;
  *)
    echo "usage: $0 start|stop|status|nerdctl <args>" >&2
    exit 2
    ;;
esac
