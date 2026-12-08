#!/bin/bash
# TEMPORARY, never merged: derive the Kimi-K3 SP-axis-0 weight cache (mesh4x4.tpaxis1) from the axis-1 cache
# (mesh4x4.tpaxis0) on the Weka cluster the CI workers mount. Runs on the worker host (mpirun -np 1).
#   convert.sh <tool dir> <log dir>
# Writes only under $PARENT: the staging dir and the target dir. Never overwrites, never deletes data it did not write.
set -Eeuo pipefail
umask 002
TOOL=$1
LOGDIR=$2
# Whole console (with the set -x trace) also to a file, uploaded with the tool logs.
exec > >(tee -a "$LOGDIR/convert_console.log") 2>&1
PARENT=/mnt/weka/model-cache/scratch/moonshotai/Kimi-K3-Cache/Kimi-K3-Cache-prefill/kimi_k3_bh_16dev/8fed7e3cb8140565
SRC=$PARENT/mesh4x4.tpaxis0
TGT=$PARENT/mesh4x4.tpaxis1
STG=$PARENT/.mesh4x4.tpaxis1.staging-ci-${RUN_TAG:?}
CACHE_GID=60106
export K3_CACHE_GID=$CACHE_GID
EXPECT_SURVEY="END copy=209(0.0GB) expert_transpose=15456(1531.6GB) obsolete=1380(67.1GB) tp_reverse=1811(61.9GB) unrecognized=0"
THREADS=16
STAGE=init
STAGING_CREATED=0
ALL_DONE=0

ts() { date -u +%FT%TZ; }
log() { echo "$(ts) [k3convert] $*"; }
PS4='+ $(date -u +%FT%TZ) [${STAGE}] '

on_err() {
  local rc=$? cmd=$BASH_COMMAND line=${BASH_LINENO[0]}
  log "ERROR stage=${STAGE} rc=${rc} line=${line} command: ${cmd}"
}
dump_state() {
  set +x
  log "===== STATE DUMP (stage=${STAGE}) ====="
  df -h /mnt/weka || true
  echo "--- ls -la parent"; ls -la --time-style=full-iso "$PARENT" || true
  for d in "$TGT" "$STG"; do
    echo "--- $d"
    if [ -d "$d" ]; then
      stat "$d" || true
      ls -la --time-style=full-iso "$d" | sed -n 1,5p || true
      find "$d" -mindepth 1 -maxdepth 1 -printf '%s\n' 2>/dev/null | awk '{n++; b+=$1} END {printf "entries=%d bytes=%.0f\n", n, b}' || true
    else
      echo "(absent)"
    fi
  done
  for f in "$LOGDIR"/*.log; do
    [ -f "$f" ] || continue
    echo "--- last 50 lines of $f"; tail -n 50 "$f" || true
  done
  log "===== STATE DUMP end ====="
}
on_exit() {
  local rc=$?
  set +x
  [ -n "${HEARTBEAT_PID:-}" ] && kill "$HEARTBEAT_PID" 2>/dev/null || true
  if [ "$rc" -ne 0 ] || [ "$ALL_DONE" -ne 1 ]; then
    log "FAILED stage=${STAGE} rc=${rc}"
    if [ "$STAGING_CREATED" -eq 1 ]; then
      if [ -d "$STG" ] && [ -z "$(find "$STG" -mindepth 1 -print -quit)" ]; then
        remove_empty_dir "$STG" && log "empty staging dir removed: $STG"
      else
        log "staging left in place for inspection: $STG (not deleted)"
      fi
    fi
    dump_state
    [ "$rc" -eq 0 ] && rc=1
  else
    dump_state
    log "ALL STAGES PASSED"
  fi
  exit "$rc"
}
trap on_err ERR
trap on_exit EXIT

# Runs one tool stage with a start/end banner; its output goes to the job log and to $LOGDIR/<name>.log.
stage() {
  local name=$1; shift
  STAGE=$name
  echo "$name" > "$LOGDIR/.stage"
  local start rc
  start=$(date +%s)
  log "===== STAGE ${name} START: $*"
  set +e
  "$@" 2>&1 | tee "$LOGDIR/${name}.log"
  rc=$?
  set -e
  log "===== STAGE ${name} END rc=${rc} duration=$(( $(date +%s) - start ))s"
  return "$rc"
}

# Creates a cache directory: group $CACHE_GID, setgid, 2775, owned by this user (never root).
# Plain mkdir when this user can write the parent; otherwise sudo, recorded in the log.
make_cache_dir() {
  local dir=$1
  if mkdir "$dir" 2>/dev/null; then
    log "created $dir as $(id -un) with plain mkdir (umask $(umask))"
    [ "$(stat -c %g "$dir")" = "$CACHE_GID" ] || chgrp "$CACHE_GID" "$dir"
    [ "$(stat -c %a "$dir")" = 2775 ] || chmod 2775 "$dir"
  else
    log "plain mkdir of $dir not permitted for $(id -un); using: sudo -n install -d -o $(id -un) -g $CACHE_GID -m 2775 $dir"
    sudo -n install -d -o "$(id -un)" -g "$CACHE_GID" -m 2775 "$dir"
  fi
  stat "$dir"
  local owner gid mode
  owner=$(stat -c %u "$dir"); gid=$(stat -c %g "$dir"); mode=$(stat -c %a "$dir")
  if [ "$owner" = 0 ] || [ "$gid" != "$CACHE_GID" ] || [ "$mode" != 2775 ] || [ ! -w "$dir" ]; then
    log "BLOCKED: $dir has owner=$owner gid=$gid mode=$mode writable=$([ -w "$dir" ] && echo yes || echo no); want non-root owner, gid $CACHE_GID, 2775, writable"
    return 1
  fi
}

remove_empty_dir() {
  local dir=$1
  rmdir "$dir" 2>/dev/null || { log "plain rmdir not permitted; using: sudo -n rmdir $dir (empty dir only)"; sudo -n rmdir "$dir"; }
}

set -x

# ---------- environment facts ----------
STAGE=env
set +x
log "===== ENVIRONMENT"
echo "hostname: $(hostname)"; echo "uname: $(uname -a)"; echo "id: $(id)"; echo "groups: $(groups)"
echo "umask: $(umask)"; echo "python3: $(command -v python3) $(python3 --version 2>&1)"
echo "mount /mnt/weka: $(mount | grep ' /mnt/weka ' || echo NONE)"
if sudo -n true 2>/dev/null; then echo "sudo -n true: OK"; else echo "sudo -n true: FAILED rc=$?"; fi
echo "tool: $TOOL"; ls -la "$TOOL"; sha256sum "$TOOL"/*.py
echo "log dir: $LOGDIR"
set -x

# ---------- heartbeat ----------
( set +x; set +eE +o pipefail; trap - ERR; while sleep 60; do
    echo "$(ts) [k3convert] HEARTBEAT stage=$(cat "$LOGDIR/.stage" 2>/dev/null) staging_entries=$(find "$STG" -mindepth 1 -maxdepth 1 2>/dev/null | wc -l) target_entries=$(find "$TGT" -mindepth 1 -maxdepth 1 2>/dev/null | wc -l)"
  done ) &
HEARTBEAT_PID=$!

# ---------- preflight and write probe ----------
STAGE=preflight
echo preflight > "$LOGDIR/.stage"
log "===== STAGE preflight START"
WEKA_SOURCE=$(mount | awk '$3 == "/mnt/weka" {print $1}')
log "mount source of /mnt/weka: ${WEKA_SOURCE:-NONE}"
[[ "$WEKA_SOURCE" =~ ^10\.32\.14\. ]] || { log "FAIL /mnt/weka is not the demo cluster (10.32.14.x)"; exit 1; }
df -h /mnt/weka
ls -la --time-style=full-iso "$PARENT"
stat "$PARENT"
log "source tensorbins: $(find "$SRC" -mindepth 1 -maxdepth 1 -name '*.tensorbin' | wc -l) markers: $(find "$SRC" -mindepth 1 -maxdepth 1 -name '.layer_*.complete' | wc -l)"
if [ -e "$TGT" ]; then log "STOP target exists already: $TGT (never overwrite or merge)"; ls -la "$TGT" | sed -n 1,10p; exit 3; fi
if [ -e "$STG" ]; then log "STOP staging exists already: $STG"; exit 3; fi
log "target absent: $TGT"
PROBE=$PARENT/.k3convert-write-probe-$RUN_TAG
if touch "$PROBE" 2>/dev/null; then
  stat "$PROBE"; rm -f "$PROBE"; log "write probe: $(id -un) CAN create files in the parent"
else
  log "write probe: $(id -un) can NOT create files in the parent (expected: root:$CACHE_GID 2775, user not in the group); directories will be created with sudo install -d -o $(id -un) -g $CACHE_GID -m 2775"
  sudo -n true || { log "BLOCKED: parent not writable and sudo -n unavailable"; exit 4; }
fi
# The write probe proper: create the staging dir (group, setgid, mode, non-root owner checked) and write a file in it.
make_cache_dir "$STG" || { log "BLOCKED: cannot create the staging dir with group $CACHE_GID, setgid, 2775, non-root owner"; exit 4; }
STAGING_CREATED=1
PROBE=$STG/.write-probe
if ! { echo probe > "$PROBE" && stat "$PROBE" && [ "$(stat -c %g "$PROBE")" = "$CACHE_GID" ]; }; then
  log "BLOCKED: cannot write a file of group $CACHE_GID in the staging dir"; exit 4
fi
rm -f "$PROBE"
log "PASS write probe: staging dir created and writable"
log "===== STAGE preflight END rc=0"

# ---------- survey (read-only) ----------
ls -la --time-style=+%s "$SRC" > "$LOGDIR/source_listing.txt"
log "source listing: $(wc -l < "$LOGDIR/source_listing.txt") lines"
stage survey python3 -u "$TOOL/survey.py" "$SRC" --threads "$THREADS"
got=$(grep ' END ' "$LOGDIR/survey.log" | tail -1 | cut -d' ' -f2-)
log "survey END: $got"
log "expected  : $EXPECT_SURVEY"
[ "$got" = "$EXPECT_SURVEY" ] || { log "FAIL survey class counts differ from the record"; exit 1; }
log "PASS survey class counts equal the record's"

# ---------- derive into staging ----------
stage derive python3 -u "$TOOL/derive.py" "$SRC" "$STG" --manifest "$LOGDIR/derive_all.manifest" --layers 0-92 --globals --threads "$THREADS"
log "manifest lines: $(wc -l < "$LOGDIR/derive_all.manifest")"

# ---------- move into the target ----------
STAGE=mkdir-target
[ -e "$TGT" ] && { log "STOP target appeared during the derive: $TGT"; exit 3; }
make_cache_dir "$TGT"
stage move python3 -u "$TOOL/move.py" "$STG" "$TGT" --manifest "$LOGDIR/derive_all.manifest"

# ---------- verify, markers, complete ----------
stage verify_markers python3 -u "$TOOL/verify_final.py" "$SRC" "$TGT" --manifest "$LOGDIR/derive_all.manifest" --layers 0-92 --globals --source-listing "$LOGDIR/source_listing.txt" --write-markers --threads "$THREADS"
stage verify_complete python3 -u "$TOOL/verify_final.py" "$SRC" "$TGT" --manifest "$LOGDIR/derive_all.manifest" --layers 0-92 --globals --source-listing "$LOGDIR/source_listing.txt" --expect-complete --threads "$THREADS"

# ---------- permission audit ----------
STAGE=permissions
echo permissions > "$LOGDIR/.stage"
log "===== STAGE permissions START"
stat "$TGT"
ls -la --time-style=full-iso "$TGT" | sed -n 1,8p  # sed reads all input: no SIGPIPE under pipefail
ls -la --time-style=full-iso "$TGT" | grep -E 'layer_(0|92)\.complete|embed_weight' || true
n_file_or=$(find "$TGT" -type f ! -perm -o=r | wc -l)
n_dir_bad=$(find "$TGT" -type d \( ! -perm -o=rx -o ! -perm -g=s \) | wc -l)
n_gid=$(find "$TGT" ! -group "$CACHE_GID" | wc -l)
n_root=$(find "$TGT" -user 0 | wc -l)
n_mode=$(find "$TGT" -type f ! -perm 664 | wc -l)
log "files lacking o+r: $n_file_or; dirs lacking o+rx or g+s: $n_dir_bad; entries not group $CACHE_GID: $n_gid; entries owned by root: $n_root; files not mode 664: $n_mode"
[ $(( n_file_or + n_dir_bad + n_gid + n_root + n_mode )) -eq 0 ] || { log "FAIL permission audit"; exit 1; }
log "PASS permission audit"
log "===== STAGE permissions END rc=0"

# ---------- remove the empty staging dir ----------
STAGE=cleanup
left=$(find "$STG" -mindepth 1 | wc -l)
[ "$left" -eq 0 ] || { log "FAIL staging not empty after move ($left entries); left in place"; exit 1; }
remove_empty_dir "$STG"
STAGING_CREATED=0
[ ! -e "$STG" ] && log "staging removed: $STG"
ALL_DONE=1
