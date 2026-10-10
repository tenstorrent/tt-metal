#!/bin/bash
# t366 driver on blx01 (no device work itself): (1) worktree of /var/tmp/fasth3/t48's repo at d2c3d298f96 (from
# t366.bundle) + Release build in t366/b; (2) broker jobs one at a time, -t 570 each: w (fused default, cold JIT fill;
# its timing counts only if it finishes), y0 (LTX_FUSE_YUV_OUTPUT=0, old default), y1 (new default, fused YUV).
# Submitted only when the broker shows no upgrade/hold/health/reset/fabric-check job and no other smarton job.
# A non-completed job without its T366_EXIT line counts as a drop and is rerun once (two in a row: skipped).
# Logs: t366/drv366.log, t366/run_<tag>_job<id>.log. Marker: t366/drv366.done.
set -o pipefail
F=/var/tmp/fasth3; A=$F/t48; D=$F/t366; B=$D/b; M=$D/drv366.done; L=$D/drv366.log
REV=d2c3d298f96d773afe4cdb50c2fffc43c351f1fc
trap 'rc=$?; echo "exit=$rc $(date -u +%T)" >> $L; [ -e $M ] || echo "DRIVER_EXIT rc=$rc" > $M' EXIT
log() { echo "$(date -u '+%F %T') $*" >> $L; }
export HOME=$F/home XDG_CACHE_HOME=$F/home/.cache TMPDIR=$F/tmp CPM_SOURCE_CACHE=$F/.cpmcache
build() {
  set -x
  git -C $A cat-file -e $REV^{commit} 2>/dev/null || git -C $A fetch -q $D/t366.bundle refs/remotes/origin/ttp/t48-ltx25-integrated || return 11
  git -C $A cat-file -e $REV^{commit} || return 12
  [ -d $B ] || git -C $A worktree add --detach $B $REV || return 13
  cd $B || return 14
  git checkout -q --detach $REV || return 21
  [ "$(git rev-parse HEAD)" = $REV ] || return 15
  git submodule update --init tt_metal/third_party/tracy tt_metal/third_party/tt-cluster-descriptors \
    tt_metal/third_party/umd || return 16
  ./build_metal.sh --build-type Release || return 17
  test -f ttnn/ttnn/_ttnn.so || return 18
  source $A/python_env/bin/activate || return 19
  TT_METAL_HOME=$B PYTHONPATH=$B:$B/ttnn:$B/tools python -c "import ttnn; from models.tt_dit.models.vae import vae_ltx; print('IMPORT_OK')" || return 20
}
use=$(df --output=pcent / | tail -1 | tr -dc 0-9); [ "$use" -le 60 ] || { echo "DISK / $use%" > $M; exit 1; }
build > $D/build.log 2>&1; brc=$?; log "build rc=$brc"
[ $brc = 0 ] || { echo "BUILD_FAILED rc=$brc" > $M; exit 1; }
st() { tt-device-mcp status -j $1 2>&1 | awk '/^Status:/{print $2}'; }
waitjob() { for i in $(seq 1 120); do s=$(st $1); case $s in running|queued|pending|"") sleep 30;; *) echo $s; return;; esac; done; echo stillrunning; }
submit() {  # tag fuse -> job id
  for i in $(seq 1 720); do
    out=$(tt-device-mcp status 2>&1)
    run=$(echo "$out" | sed -n '/^RUNNING/,/^QUEUED/p'); q=$(echo "$out" | sed -n '/^QUEUED/,/^RECENT/p')
    if echo "$out" | grep -qi upgrade || echo "$run$q" | grep -qiE 'hold|health|reset|fabric-check|smarton'; then sleep 30; continue; fi
    sub=$(tt-device-mcp run-bg "bash $D/run366.sh $1 $2" -w $D -e $D/env366.yaml -t 570 2>&1)
    echo "$sub" >> $L; echo "$sub" | grep -oE 'Job [0-9]+' | head -1 | grep -oE '[0-9]+'; return
  done
}
OUT=""
for spec in w:1 y0:0 y1:1; do
  tag=${spec%%:*}; fuse=${spec##*:}
  for att in 1 2; do
    J=$(submit $tag $fuse); [ -n "$J" ] || { OUT="$OUT $tag:notsubmitted"; break; }
    log "tag=$tag attempt=$att job=$J"
    s=$(waitjob $J); log "tag=$tag job=$J status=$s"
    cp $D/out_$tag/run.log $D/run_${tag}_job$J.log 2>/dev/null
    sleep 10; log "tag=$tag job=$J leftover: $(ps -u $(id -u) -o pid=,pgid=,args= | grep -E 'pytest|run366' | grep -v grep | tr '\n' ';')"
    OUT="$OUT $tag:job=$J:$s"
    { [ "$s" = completed ] || grep -q '^T366_EXIT=' $D/out_$tag/run.log 2>/dev/null; } && break
    log "tag=$tag job=$J DROP? status=$s (no exit line); waiting for the broker, then rerun"; sleep 240
  done
done
echo "DONE$OUT" > $M
