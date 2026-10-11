#!/bin/bash
# t397 chain (g15blx02): t2va seeds 0-3 with the v1.0 Turbo adapter on blx01 (stages run397.sh, env and plugin first), one broker job at a time. Per seed: submit (waits while
# another smarton job or an unhealthy broker blocks blx01), wait, take stills, copy mp4 + run.log back with
# an md5 check, delete the blx01 outputs. A seed that fails twice in a row is skipped.
# Writes chain.log; last line T397_CHAIN_DONE <rc>.
set -eo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
D=tt-project/t397; L=$D/chain.log; mkdir -p $D/stills $D/mp4 $D/logs
trap 'rc=$?; echo "T397_CHAIN_DONE $rc $(date -u +%T)" >> $L' EXIT
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 g15blx01"
O=/var/tmp/fasth3/t397
log() { echo "[chain $(date -u +%T)] $*" >> $L; }

wait_job() {  # up to 3 h, queued behind other tenants
  for _ in $(seq 360); do
    st=$($SSH "tt-device-mcp status -j $1" 2>/dev/null | sed -n 's/^Status: *//p' | head -1) || st=
    case "$st" in ""|running*|queued*|pending*|started*) ;; *) log "job $1: $st"; return 0;; esac
    sleep 30
  done
  log "job $1 still not ended after 3 h"; return 3
}

submit() {  # $1 spec; echoes job id. Retries up to 2 h while blx01 is busy or its health check fails.
  local out rc
  for _ in $(seq 120); do
    set +e; out=$(tt-project/t288/blx01-submit.sh $1 2>&1); rc=$?; set -e
    echo "$out" >> $L
    [ $rc = 0 ] && { echo "$out" | sed -n 's/^job=//p'; return 0; }
    log "submit $1 rc $rc, retry in 60 s"
    sleep 60
  done
  return 1
}

fetch() {  # $1 remote file, $2 local file: copy under ionice and check md5
  $SSH "ionice -c3 nice cat $1" > $2
  [ "$($SSH "md5sum < $1" | cut -d' ' -f1)" = "$(md5sum < $2 | cut -d' ' -f1)" ] || { log "md5 mismatch $1"; return 7; }
}

# Stage the job files: copy under temporary names, then mv into place.
$SSH "mkdir -p $O"
for f in run397.sh:run397.sh env397-blx01.yaml:env397.yaml t394_seed.py:t394_seed.py; do
  $SSH "cat > $O/.${f#*:}.tmp && mv $O/.${f#*:}.tmp $O/${f#*:}" < $D/${f%%:*}
done
log "staged job files in $O"

rc_all=0
for s in 0 1 2 3; do
  tag=t2va_s${s}_v10; ok=0
  for a in 1 2; do
    J=$(submit $D/specs/blx01/s$s.txt) || { log "seed $s: could not submit"; break; }
    log "seed $s attempt $a: blx01 job $J"
    wait_job $J
    if $SSH "test -e $O/out_$tag/PASS"; then ok=1; break; fi
    log "seed $s attempt $a (job $J) did not pass"
    $SSH "test -e $O/out_$tag/run.log" && fetch $O/out_$tag/run.log $D/logs/run_${tag}_fail$a.log || true
    $SSH "tail -20 $O/out_$tag/run.log" >> $L 2>&1 || true
    $SSH "rm -rf $O/out_$tag"
  done
  [ $ok = 1 ] || { log "seed $s skipped after failures"; rc_all=8; continue; }
  mp4=$($SSH "ls $O/out_$tag/*.mp4" | head -1)
  [ -n "$mp4" ] || { log "no mp4 for $tag"; rc_all=4; continue; }
  $SSH "cd $O/out_$tag && for t in 0 1.5 2.5 3.5 4.5; do ffmpeg -loglevel error -y -ss \$t -i $mp4 -frames:v 1 -q:v 3 still_\$t.jpg; done"
  for t in 0 1.5 2.5 3.5 4.5; do fetch $O/out_$tag/still_$t.jpg $D/stills/still_${tag}_$t.jpg; done
  fetch $mp4 $D/mp4/$tag.mp4
  fetch $O/out_$tag/run.log $D/logs/run_$tag.log
  $SSH "rm -rf $O/out_$tag"
  log "seed $s done (job $J), outputs copied and deleted on blx01"
done
exit $rc_all
