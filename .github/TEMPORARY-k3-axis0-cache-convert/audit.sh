#!/bin/bash
# TEMPORARY, never merged: read-only permission and content audit of the Kimi-K3 SP-axis-0 weight cache
# (mesh4x4.tpaxis1) that convert.sh built. Runs on the worker host (mpirun -np 1). Writes nothing on /mnt/weka; no sudo.
#   audit.sh <log dir>
set -Eeuo pipefail
LOGDIR=$1
exec > >(tee -a "$LOGDIR/audit_console.log") 2>&1
PARENT=/mnt/weka/model-cache/scratch/moonshotai/Kimi-K3-Cache/Kimi-K3-Cache-prefill/kimi_k3_bh_16dev/8fed7e3cb8140565
TGT=$PARENT/mesh4x4.tpaxis1
CACHE_GID=60106
log() { echo "$(date -u +%FT%TZ) [k3audit] $*"; }
trap 'log "ERROR rc=$? line=${LINENO} command: ${BASH_COMMAND}"' ERR
trap 'rc=$?; log "EXIT rc=$rc"' EXIT
PS4='+ $(date -u +%FT%TZ) [audit] '

log "===== ENVIRONMENT"
echo "hostname: $(hostname)"; echo "id: $(id)"; echo "umask: $(umask)"
WEKA_SOURCE=$(mount | awk '$3 == "/mnt/weka" {print $1}')
log "mount source of /mnt/weka: ${WEKA_SOURCE:-NONE}"
[[ "$WEKA_SOURCE" =~ ^10\.32\.14\. ]] || { log "FAIL /mnt/weka is not the demo cluster (10.32.14.x)"; exit 1; }
set -x
df -h /mnt/weka
ls -la --time-style=full-iso "$PARENT"
stat "$TGT"
ls -la --time-style=full-iso "$TGT" | sed -n 1,8p  # sed reads all input: no SIGPIPE under pipefail
ls -la --time-style=full-iso "$TGT" | grep -E '\.layer_(0|92)\.complete$|embed_weight|layer_92\.routed_expert\.local_0_' || true
set +x

log "===== CONTENT"
n_bins=$(find "$TGT" -mindepth 1 -maxdepth 1 -type f -name '*.tensorbin' | wc -l)
n_markers=$(find "$TGT" -mindepth 1 -maxdepth 1 -type f -name '.layer_*.complete' | wc -l)
n_all=$(find "$TGT" -mindepth 1 | wc -l)
bytes=$(find "$TGT" -mindepth 1 -maxdepth 1 -type f -name '*.tensorbin' -printf '%s\n' | awk '{b+=$1} END {printf "%.0f", b}')
log "tensorbins=$n_bins markers=$n_markers entries=$n_all tensorbin_bytes=$bytes (expect 17476, 93, 17569, 1593433316736)"
leftover=$(find "$PARENT" -mindepth 1 -maxdepth 1 -name '.mesh4x4.tpaxis1.staging*' | wc -l)
log "staging dirs left in the parent: $leftover (expect 0)"

log "===== PERMISSIONS"
n_file_or=$(find "$TGT" -type f ! -perm -o=r | wc -l)
n_dir_bad=$(find "$TGT" -type d \( ! -perm -o=rx -o ! -perm -g=s \) | wc -l)
n_gid=$(find "$TGT" ! -group "$CACHE_GID" | wc -l)
n_root=$(find "$TGT" -user 0 | wc -l)
n_mode=$(find "$TGT" -type f ! -perm 664 | wc -l)
n_dirmode=$(find "$TGT" -type d ! -perm 2775 | wc -l)
log "files lacking o+r: $n_file_or; dirs lacking o+rx or g+s: $n_dir_bad; entries not group $CACHE_GID: $n_gid; entries owned by root: $n_root; files not mode 664: $n_mode; dirs not mode 2775: $n_dirmode"

fail=0
[ "$n_bins" -eq 17476 ] && [ "$n_markers" -eq 93 ] && [ "$n_all" -eq 17569 ] && [ "$bytes" = 1593433316736 ] || { log "FAIL content counts"; fail=1; }
[ "$leftover" -eq 0 ] || { log "FAIL staging dir left"; fail=1; }
[ $(( n_file_or + n_dir_bad + n_gid + n_root + n_mode + n_dirmode )) -eq 0 ] || { log "FAIL permission audit"; fail=1; }
[ "$fail" -eq 0 ] || exit 1
log "PASS content counts"
log "PASS permission audit"
