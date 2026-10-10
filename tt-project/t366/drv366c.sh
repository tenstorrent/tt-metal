#!/bin/bash
# t366 driver c (after the 20:25Z blx01 power-cycle killed drv366b): adopts broker job 487 (y0, re-queued by the
# broker itself), then runs the remaining arms one at a time, -t 570 each. An arm without T366_EXIT=0 (drop or cold-JIT
# pytest timeout) is rerun once; a second miss skips it. No device work itself. Marker: t366/drv366c.done.
set -o pipefail
F=/var/tmp/fasth3; D=$F/t366; M=$D/drv366c.done; L=$D/drv366.log
trap 'rc=$?; echo "exit=$rc $(date -u +%T)" >> $L; [ -e $M ] || echo "DRIVER_EXIT rc=$rc" > $M' EXIT
log() { echo "$(date -u '+%F %T') $*" >> $L; }
export HOME=$F/home XDG_CACHE_HOME=$F/home/.cache TMPDIR=$F/tmp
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
ok() { grep -q '^T366_EXIT=0' $D/out_$1/run.log 2>/dev/null; }
finish() {  # tag job
  s=$(waitjob $2); cp $D/out_$1/run.log $D/run_${1}_job$2.log 2>/dev/null
  mkdir -p $D/keep_$1_job$2; cp $D/out_$1/ltx_av_fast_* $D/keep_$1_job$2/ 2>/dev/null
  sleep 10; log "tag=$1 job=$2 status=$s exit=$(grep -o '^T366_EXIT=.*' $D/out_$1/run.log 2>/dev/null) leftover: $(ps -u $(id -u) -o pid=,args= | grep -E 'pytest|run366' | grep -v grep | tr '\n' ';')"
  OUT="$OUT $1:job=$2:$s"
}
OUT=""
log "drv366c start: adopting job 487 (y0)"
finish y0 487
todo="y1:1"; ok y0 || todo="y0:0 y1:1"
for spec in $todo; do
  tag=${spec%%:*}; fuse=${spec##*:}
  for att in 1 2; do
    [ "$tag" = y0 ] && [ $att = 2 ] && break   # 487 was y0's first attempt
    J=$(submit $tag $fuse); [ -n "$J" ] || { OUT="$OUT $tag:notsubmitted"; break; }
    log "tag=$tag attempt=$att job=$J"; finish $tag $J
    ok $tag && break
    log "tag=$tag job=$J no T366_EXIT=0; waiting 240 s then rerun once"; sleep 240
  done
done
echo "DONE$OUT" > $M
