#!/bin/bash
# fh-job.sbatch: FastH3's one job on an exabox Blackhole galaxy node. Submit only through fh-submit.sh.
#   FH_MODE=build   no device use: builds each tree in FH_TREES (incremental, shared ccache), optionally reads the
#                   weights and converted caches into the node's page cache (FH_PREWARM=1), writes the node facts
#   FH_MODE=device  runs $FH_JOBDIR/job.sh on the node, ending inside the job's time (at most 30 min); the trees
#                   must be built for their synced state (a build job does that; device time is not for compiling)
#   FH_MODE=cpu     no device use: runs $FH_JOBDIR/job.sh on the node's CPUs (scoring, fh-score-run.py), ending
#                   inside the job's time (at most 30 min); needs no tree
# Ends itself; writes $FH_JOBDIR/job-<id>.rc ("JOB_RC=<rc> <UTC>") and start/end lines in $F/alloc.log.
#SBATCH -N 1
set -o pipefail
# sbatch carries the submit shell's soft limits into the job (the login node allows 512 processes): a 64-core build
# and a 32-chip run need more (job 239880: "ccache: Failed to fork", "posix_spawn: Operation not permitted")
ulimit -Su "$(ulimit -Hu)" 2>/dev/null; ulimit -Sn "$(ulimit -Hn)" 2>/dev/null
. /data/smarton/fasth3/bin/fh-lib.sh
J=$FH_JOBDIR; NODE=$(hostname -s); T0=$(date +%s); END=$((T0 + FH_MINUTES * 60)); SAMPLER=; WARM=
IFS=, read -ra TREES <<<"$FH_TREES"
log() { echo "[fh-job $(date -u +%T)] $*"; }
fh_alloc "start job=$SLURM_JOB_ID node=$NODE part=$SLURM_JOB_PARTITION mode=$FH_MODE name=$FH_NAME"
trap 'exit 143' TERM
trap 'rc=$?; for p in $SAMPLER $WARM; do kill $p 2>/dev/null; done; echo "JOB_RC=$rc $(date -u +%FT%TZ)" > $J/job-$SLURM_JOB_ID.rc; fh_alloc "end job=$SLURM_JOB_ID node=$NODE rc=$rc"' EXIT
log "start node=$NODE job=$SLURM_JOB_ID mode=$FH_MODE trees=$FH_TREES minutes=$FH_MINUTES"
{ echo "node=$NODE job=$SLURM_JOB_ID $(date -u +%FT%TZ)"; echo "kernel=$(uname -r) os=$(. /etc/os-release; echo $PRETTY_NAME)"
  echo "cores=$(nproc) cpu=$(lscpu | sed -n 's/^Model name: *//p' | head -1)"; free -g | sed -n 2p
  echo "chips=$(ls /dev/tenstorrent 2>/dev/null | wc -l) aiclk_as_found=$(fh_aiclk)"
  echo "ulimit_u=$(ulimit -Su)/$(ulimit -Hu) ulimit_n=$(ulimit -Sn)/$(ulimit -Hn)"
  echo "fw=$(cat $FH_SYSFS/tenstorrent\!*/tt_fw_bundle_ver 2>/dev/null | sort | uniq -c | awk '{printf "%sx%s ", $1, $2}')"
  grep -E 'HugePages_(Total|Free)|Hugepagesize' /proc/meminfo | tr -s ' ' | tr '\n' ' '; echo
  df -h / /tmp /dev/shm /data 2>/dev/null | sed 's/^/df: /'
  for t in clang++-20 ccache cmake ninja ffmpeg tt-smi; do printf '%s=%s ' $t "$(command -v $t || echo none)"; done; echo
  echo "internet=$(timeout 8 curl -sI -o /dev/null -w '%{http_code}' https://github.com 2>/dev/null || echo none)"
} > $J/node-$NODE.txt 2>&1
cat $J/node-$NODE.txt
chips=$(ls /dev/tenstorrent 2>/dev/null | wc -l); ones=$(fh_allones); reads=$(fh_reads); memg=$(awk '/^MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
mkdir -p $F/nodes; echo "$(date -u +%FT%TZ) job=$SLURM_JOB_ID mode=$FH_MODE chips=$chips mem_available_g=$memg root_pct=$(df --output=pcent / | tail -1 | tr -dc 0-9)" >> $F/nodes/$NODE.txt
unfit() { log "$1"; echo "$(date -u +%FT%TZ) job=$SLURM_JOB_ID $1" >> $F/nodes/$NODE.bad; }  # fh-submit.sh then skips this node for 12 h
[ "$chips" -ge 32 ] || unfit "only $chips chips in /dev/tenstorrent (need 32)"
[ "${ones:-0}" = 0 ] || unfit "$ones of $chips chips read 0xffffffff (clock, id or firmware; clocks as found: $(fh_aiclk)): the board needs a reset by the cluster's admins"
[ "${reads:-0}" -ge 32 ] || unfit "only ${reads:-0} of $chips chips answer a clock read (need 32; clocks as found: '$(fh_aiclk)'): chips that do not answer need a look by the cluster's admins"
[ "${memg:-0}" -ge $FH_MIN_FREE_G ] || unfit "only ${memg} G of host memory available (need $FH_MIN_FREE_G G)"
avail=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "${avail:-0}" -ge 250 ] || { log "/data has only ${avail}G free"; exit 5; }

if [ "$FH_MODE" = build ]; then
  if [ "$FH_PREWARM" = 1 ]; then
    ( find $F/dit_cache $F/models -type f -size +1M -print0 2>/dev/null | xargs -0 -r -P 8 -n 4 cat > /dev/null ) & WARM=$!
    log "reading weights and caches into the page cache in the background (pid $WARM)"
  fi
  export PATH=$F/python_env/bin:$PATH CCACHE_DIR=$F/ccache
  for t in "${TREES[@]}"; do
    W=$F/trees/$t; [ -f $F/trees/.$t.want ] || { log "tree $t was never synced"; exit 3; }
    cp $F/trees/.$t.want $J/want-$t; left=$((END - $(date +%s) - 90)); [ $left -ge 60 ] || { log "no time left for tree $t"; exit 20; }
    log "build tree $t ($(sed -n 1p $J/want-$t)), up to $left s"
    [ ! -e $W/build_Release/.fh-shared ] || { echo "[fh-job] $t: removing the copied build ($(cat $W/build_Release/.fh-shared)) before a real one"; rm -rf $W/build_Release $W/build $W/runtime $W/tt_metal/llrt/hal/generated $W/tt_metal/pre-compiled $W/ttnn/ttnn/_ttnn.so; }
    ( cd $W && CCACHE_BASEDIR=$W timeout --foreground -k 10 $left nice -n 5 bash build_metal.sh --release --enable-ccache --cpm-source-cache $F/cpm-cache ) > $J/build-$t.log 2>&1
    rc=$?; [ $rc != 124 ] || { log "build of $t ran out of time (progress kept: ninja and ccache)"; tail -3 $J/build-$t.log; exit 75; }
    [ $rc = 0 ] || { log "build of $t failed rc=$rc:"; grep -m5 -nE 'error|Error|FAILED' $J/build-$t.log; tail -20 $J/build-$t.log; exit 20; }
    [ -f $W/ttnn/ttnn/_ttnn.so ] && [ -f $W/build_Release/lib/_ttnncpp.so ] || { log "build of $t left no _ttnn.so"; exit 21; }
    cmp -s $J/want-$t $F/trees/.$t.want || { log "tree $t changed during the build"; exit 22; }
    cp $J/want-$t $F/trees/.$t.built; log "tree $t built in $(( $(date +%s) - T0 )) s since job start"
  done
  if [ -n "$WARM" ]; then left=$((END - $(date +%s) - 60)); timeout $left tail --pid=$WARM -f /dev/null; kill $WARM 2>/dev/null; WARM=; log "page cache read ended"; free -g | sed -n 2p; fi
  log "build job done"; exit 0
fi

if [ "$FH_MODE" = cpu ]; then
  export FH_OUT=$J FH_BIN=$F/bin FH_DEADLINE=$((END - 45)); left=$((FH_DEADLINE - $(date +%s) + 15))
  [ ! -f $J/job.env ] || { set -a; . $J/job.env; set +a; }
  log "cpu step: job.sh, up to $left s"
  ( cd $J && timeout --foreground -k 15 $left bash $J/job.sh ) 2>&1 | tee $J/job-$SLURM_JOB_ID.out; rc=${PIPESTATUS[0]}
  log "cpu step rc=$rc after $(( $(date +%s) - T0 )) s"; exit $rc
fi

[ "$FH_MODE" = device ] || { log "unknown FH_MODE=$FH_MODE"; exit 5; }
[ "$chips" -ge 32 ] && [ "${ones:-0}" = 0 ] && [ "${reads:-0}" -ge 32 ] || exit 30
[ "${memg:-0}" -ge $FH_MIN_FREE_G ] || exit 32
for t in "${TREES[@]}"; do
  cmp -s <(grep build_key $F/trees/.$t.want) <(grep build_key $F/trees/.$t.built 2>/dev/null) || { log "tree $t is not built for its synced state: run a build job first"; exit 31; }
  cp $F/trees/.$t.want $J/stamp-$t; echo "built_so=$(md5sum < $F/trees/$t/build_Release/lib/_ttnncpp.so | cut -d' ' -f1)" >> $J/stamp-$t
done
( while sleep 20; do echo "$(date -u +%T) $(fh_aiclk)"; done > $J/aiclk-$SLURM_JOB_ID.txt 2>&1 ) & SAMPLER=$!
export FH_OUT=$J FH_BIN=$F/bin FH_TREE_DIR=$F/trees/${TREES[0]} FH_TREE2_DIR=${TREES[1]:+$F/trees/${TREES[1]}} FH_DEADLINE=$((END - 45))
left=$((FH_DEADLINE - $(date +%s) + 15))
[ ! -f $J/job.env ] || { set -a; . $J/job.env; set +a; }
log "device step: job.sh, up to $left s"
( cd $J && timeout --foreground -k 15 $left bash $J/job.sh ) 2>&1 | tee $J/job-$SLURM_JOB_ID.out; rc=${PIPESTATUS[0]}
log "device step rc=$rc after $(( $(date +%s) - T0 )) s; aiclk now $(fh_aiclk)"
exit $rc
