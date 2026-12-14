#!/usr/bin/env bash
# Stop the private containerd + nydus-snapshotter started by snapshotter-up.sh,
# unmount everything it mounted and (unless NYDUS_KEEP_STATE=true) delete its
# state. Safe to call more than once and when setup failed half-way.
#
# Environment: NYDUS_BIN_DIR, NYDUS_ROOT, NYDUS_STATE, NYDUS_KEEP_STATE,
#              NYDUS_LOG_DIR (if set, daemon logs are copied there first)

set -uo pipefail

BIN="${NYDUS_BIN_DIR:-}"
ROOT="${NYDUS_ROOT:-/var/lib/nydus-ci}"
STATE="${NYDUS_STATE:-/run/nydus-ci}"
KEEP="${NYDUS_KEEP_STATE:-false}"

if ! sudo -n true 2> /dev/null; then
  echo "No passwordless sudo; nothing to tear down."
  exit 0
fi

# Remove any containers left in our namespace first so their mounts go away.
if [ -n "$BIN" ] && [ -x "${BIN}/nerdctl-nydus" ]; then
  "${BIN}/nerdctl-nydus" ps -aq 2> /dev/null | xargs -r "${BIN}/nerdctl-nydus" rm -f > /dev/null 2>&1 || true
fi

if [ -n "${NYDUS_LOG_DIR:-}" ] && sudo test -d "${ROOT}/logs"; then
  mkdir -p "$NYDUS_LOG_DIR"
  sudo cp -r "${ROOT}/logs/." "$NYDUS_LOG_DIR/" 2> /dev/null || true
  sudo chown -R "$(id -u):$(id -g)" "$NYDUS_LOG_DIR" 2> /dev/null || true
fi

for name in containerd nydus; do
  pidfile="${STATE}/${name}.pid"
  if sudo test -f "$pidfile"; then
    pid=$(sudo cat "$pidfile")
    if [ -n "$pid" ] && sudo kill -0 "$pid" 2> /dev/null; then
      echo "Stopping ${name} (pid ${pid})"
      sudo kill -TERM "$pid" 2> /dev/null || true
      for _ in $(seq 1 20); do
        sudo kill -0 "$pid" 2> /dev/null || break
        sleep 0.5
      done
      sudo kill -KILL "$pid" 2> /dev/null || true
    fi
  fi
done

# dedicated-mode nydusd processes outlive the snapshotter on purpose (failover);
# only kill the ones that belong to our root.
sudo pkill -f "nydusd.*${ROOT}/" 2> /dev/null || true

# Unmount deepest paths first; lazy unmount covers busy FUSE mounts.
sudo awk -v root="$ROOT" -v state="$STATE" \
  'index($2, root) == 1 || index($2, state) == 1 { print $2 }' /proc/mounts \
  | sort -r | while read -r mnt; do
      sudo umount -l "$mnt" 2> /dev/null || true
    done

if sudo test -f "${ROOT}/resolv.conf.orig"; then
  sudo cp -a "${ROOT}/resolv.conf.orig" /etc/resolv.conf 2> /dev/null || true
  echo "Restored /etc/resolv.conf from ${ROOT}/resolv.conf.orig"
fi

if [ "$KEEP" != "true" ]; then
  sudo rm -rf "$ROOT" "$STATE"
  echo "Removed ${ROOT} and ${STATE}"
fi
