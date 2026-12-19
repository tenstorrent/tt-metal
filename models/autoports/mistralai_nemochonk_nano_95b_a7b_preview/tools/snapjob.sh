#!/bin/bash
# Run a device job from a snapshot of HEAD (or of $SNAP_REV) (a detached worktree under $SNAP_ROOT), so the working tree can be
# edited while the job waits for the device. Usage: snapjob.sh NAME TIMEOUT_S STALL_S -- cmd...  (env LANE as devjob)
# Inside cmd, $SNAP is the snapshot root; PYTHONPATH points at it, TT_METAL_HOME at the main checkout (builds).
set -e
MAIN=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
SNAP_ROOT=${SNAP_ROOT:-/tmp/claude-1000/s/694443556565/scratchpad/snaps}
mkdir -p "$SNAP_ROOT"
REV=$(git -C "$MAIN" rev-parse --short "${SNAP_REV:-HEAD}")  # SNAP_REV: run a verified commit instead of HEAD
SNAP="$SNAP_ROOT/$REV"
# one worktree add at a time (two jobs queued at once for the same commit raced: git index.lock / half trees)
exec 9>"$SNAP_ROOT/.add.lock"
flock 9
if [ ! -d "$SNAP" ]; then
  git -C "$MAIN" worktree add --detach "$SNAP" "$REV" > /dev/null
fi
# prune snapshots older than 6 h that no process has as its cwd (459 worktrees had filled the disk: 239 GB, 3 GB free)
INUSE=" $(for p in /proc/[0-9]*; do readlink $p/cwd 2>/dev/null; done | grep -o "$SNAP_ROOT/[0-9a-f]*" | xargs -rn1 basename | sort -u | tr '\n' ' ') "
for d in $(find "$SNAP_ROOT" -maxdepth 1 -mindepth 1 -type d -mmin +360); do
  case "$INUSE" in *" $(basename $d) "*) continue;; esac
  [ "$d" = "$SNAP" ] && continue
  git -C "$MAIN" worktree remove --force "$d" > /dev/null 2>&1 || rm -rf "$d"
done
git -C "$MAIN" worktree prune
flock -u 9
exec 9>&-
export SNAP PYTHONPATH="$SNAP" TT_METAL_HOME="$MAIN"
cd "$SNAP"
exec bash "$MAIN/models/autoports/mistralai_nemochonk_nano_95b_a7b_preview/tools/devjob.sh" "$@"
