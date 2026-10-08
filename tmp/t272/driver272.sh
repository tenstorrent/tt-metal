#!/bin/bash
# t272 driver on blx01: build t272/b (worktree of t48's repo) at the pre-fix rev, run the new cache-key test
# (job P, expected to FAIL only at the new L1 step), move t272/b to the fix and rebuild, run the test again (job T, must pass), then the
# DiffVAE default decode seed 0 (job D), md5 against t246's approx arm (= the default since 946a37952bd).
# Broker jobs one at a time. Health/drop logic copied from t252's driver; never resets.
# Marker: $T/drv/driver.marker "T272_DRIVER_DONE stage=.. rc=.. jobs=.."
F=/var/tmp/fasth3; A=$F/t48; T=$F/t272; B=$T/b; L=$T/drv/driver.log; M=$T/drv/driver.marker; W=$T
INC=/var/lib/tt-device-broker/health/incidents; FSM=/var/lib/tt-device-broker/health/fsm.json
PRE=b1ca9870f09; REV=cae4b52657d
STAGE=start; JOBS=
trap 'rc=$?; echo "T272_DRIVER_DONE stage=$STAGE rc=$rc jobs=${JOBS# }" > $M' EXIT
log() { echo "$(date -u '+%F %T') $*" >> $L; }
fsm() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["state"])' $FSM 2> /dev/null; }
health() {
  [ "$(systemctl is-active tt-device-broker 2> /dev/null)" = active ] || { log "health: broker inactive"; return 1; }
  pgrep -f /opt/tt-device-broker/autoupdate.sh > /dev/null && { log "health: broker upgrade running"; return 1; }
  [ "$(fsm)" = healthy ] || { log "health: fsm=$(fsm)"; return 1; }
  st=$(timeout 60 tt-device-mcp status 1 2>&1) || { log "health: status failed"; return 1; }
  echo "$st" | sed -n '/^RUNNING/,/^RECENT/p' | grep -q smarton && { log "health: a smarton job is running/queued"; return 1; }
  last=$(ls $INC 2> /dev/null | sort | tail -1)
  if [ -n "$last" ]; then
    lt=$(date -u -d "$(echo $last | sed -E 's/^(....)(..)(..)T(..)(..)(..)Z.*/\1-\2-\3 \4:\5:\6/')" +%s 2> /dev/null || echo 0)
    [ $(($(date -u +%s) - lt)) -ge 600 ] || { log "health: incident $last < 10 min old"; return 1; }
  fi
  return 0
}
wait_health() {
  local ok=0
  for i in $(seq 360); do
    if health; then ok=$((ok + 1)); [ $ok -ge $1 ] && return 0; else ok=0; fi
    sleep 60
  done
  return 1
}
job() {
  local tag=$1 arms=$2 O=$3 tmo=$4 need=1 a
  for a in 1 2; do
    STAGE=$tag.health$a
    wait_health $need || { log "broker never healthy"; exit 8; }
    STAGE=$tag.job$a
    inc0=$(ls $INC 2> /dev/null | sort | tail -1); t0=$(date -u '+%F %T')
    out=$(timeout 120 tt-device-mcp run-bg "bash $T/drv/run272.sh '$arms' $O" -w $W -e $T/drv/env.yaml -t $tmo 2>&1)
    JOB=$(echo "$out" | sed -n 's/^Job \([0-9]*\) queued.*/\1/p' | head -1)
    log "$tag attempt $a submit: $(echo "$out" | tr '\n' ' ' | cut -c1-200) JOB=$JOB"
    [ -n "$JOB" ] || exit 7
    JOBS="$JOBS $tag:$JOB"
    while :; do
      st=$(timeout 60 tt-device-mcp status -j $JOB 2>&1)
      S=$(echo "$st" | sed -n 's/^Status: *//p' | head -1)
      case "$S" in queued | running | pending | "") sleep 30 ;; *) break ;; esac
    done
    sleep 120  # the broker's post-job gate
    new=$(ls $INC 2> /dev/null | sort | awk -v z="$inc0" '$0 > z' | paste -sd' ' -)
    JRC=$(grep -oE 'T272_EXIT=[0-9]+' $O/run.log 2> /dev/null | tail -1 | cut -d= -f2)
    log "$tag job $JOB status=$S T272_EXIT=$JRC new_incidents=[$new] $(echo "$st" | grep -iE '^(Exit|Cause|Runtime)' | tr '\n' ' ' | cut -c1-200)"
    case "$S" in
      broker-kill | power-cycle | reboot | interrupted | abandoned) drop=1 ;;
      *) [ -n "$new" ] && [ "$JRC" != 0 ] && drop=1 || drop=0 ;;
    esac
    if [ $drop = 1 ] && grep -q '^Traceback' $O/run.log 2> /dev/null; then
      log "$tag: job $JOB failed with a traceback; incidents [$new] came after it, not counted as a drop"; drop=0
    fi
    if [ $drop = 0 ]; then
      return 0
    fi
    for f in $new; do
      log "DROP-INCIDENT $f: $(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("label"), d.get("evidence"), "job=", d.get("job"), "present=", d.get("chips_present_at_capture"))' $INC/$f/incident.json 2>&1 | head -c 600)"
    done
    log "DROP utc=$t0..$(date -u '+%T') box=g15blx01 job=$JOB status=$S whose=smarton(t272 $tag) incidents=[$new]"
    mv $O ${O}_drop$a 2> /dev/null
    need=2
  done
  log "$tag: two drops (or drop after cold timeout), skipped"; S=skipped; JRC=
}
build() {
  (
    set -eux
    git -C $A cat-file -e $REV^{commit} 2> /dev/null || git -C $A fetch -q $T/drv/t272.bundle "ttp/t272-neighborhood-sdpa-make-kv-ring-mode-a-pu:refs/t272/base"
    [ -d $B ] || git -C $A worktree add --detach $B $1
    cd $B
    git checkout -q --detach $1
    test "$(git rev-parse --short=11 HEAD)" = $1
    git submodule update --init tt_metal/third_party/tracy tt_metal/third_party/tt-cluster-descriptors tt_metal/third_party/umd
    ./build_metal.sh --build-type Release
    test -f ttnn/ttnn/_ttnn.so
  ) > $T/build_$1.log 2>&1 || { log "build $1 failed: $(tail -3 $T/build_$1.log | tr '\n' ' ')"; exit 20; }
  log "built $B @ $(git -C $B rev-parse --short=11 HEAD)"
}
log "start; disk: $(df -h / | tail -1)"
STAGE=build
export HOME=$F/home XDG_CACHE_HOME=$F/home/.cache TMPDIR=$F/tmp CPM_SOURCE_CACHE=$F/.cpmcache
build $PRE
mkdir -p $T/pre && git -C $A show $REV:models/tt_dit/tests/unit/test_neighborhood_sdpa.py > $T/pre/test_neighborhood_sdpa.py
job P pre $T/outP 60
log "P: status=$S rc=$JRC $(grep -hE 'PRE_FIX_RC|passed|failed|assert' $T/outP/run.log 2> /dev/null | tail -6 | tr '\n' ' ')"
[ "$S" = skipped ] && exit 11
STAGE=build2
build $REV
job T test $T/outT 60
log "T: status=$S rc=$JRC $(grep -hE 'POST_FIX_RC|passed|failed' $T/outT/run.log 2> /dev/null | tail -6 | tr '\n' ' ')"
[ "$S" = skipped ] && exit 12
job D decode $T/outD 150
log "D: status=$S rc=$JRC $(grep -hE 'DECODE seed|warm-up' $T/outD/run.log 2> /dev/null | tr '\n' ' ')"
log "D ring modes: $(grep -oE 'kv ring: mode=[0-9]+ columns=[0-9]+ ring_bytes=[0-9]+ cb_bytes=[0-9]+ free_bytes=[0-9]+' $T/outD/run.log | sort | uniq -c | tr '\n' ';')"
log "T ring modes: $(grep -oE 'kv ring: mode=[0-9]+ columns=[0-9]+ ring_bytes=[0-9]+ cb_bytes=[0-9]+ free_bytes=[0-9]+' $T/outT/run.log | sort | uniq -c | tr '\n' ';')"
[ "$S" = skipped ] && exit 13
STAGE=md5
a=$(md5sum < $F/t246/outA/approx/ref_dvx_seed0.yuv | cut -c1-32); b=$(md5sum < $T/outD/def/ref_dvx_seed0.yuv | cut -c1-32)
log "MD5 host-noise seed 0: before(t246 approx arm)=$a after(t272)=$b $([ "$a" = "$b" ] && echo IDENTICAL || echo DIFFERENT)"
log "MD5 device-noise seed 0: before(t246 approx)=$(grep -ohE 'approx DECODE seed 0: .* md5=[0-9a-f]+' $F/t246/outA/run.log $F/t246/outA/*/run.log 2> /dev/null | head -1 | sed 's/.*md5=//') after=$(grep -oE 'DECODE seed 0: .* md5=[0-9a-f]+' $T/outD/run.log | sed 's/.*md5=//')"
grep -q 'DECODE seed 0: .* md5=13802b012e19cf652be8d9c88cdd9316' $T/outD/run.log && log "MD5 device-noise matches 13802b012e19cf652be8d9c88cdd9316" || log "MD5 device-noise DIFFERS from 13802b012e19cf652be8d9c88cdd9316"
grep -q 'PRE_FIX_RC=1' $T/outP/run.log || exit 14
grep -q 'T272_EXIT=0' $T/outT/run.log || exit 15
grep -q 'T272_EXIT=0' $T/outD/run.log || exit 16
STAGE=done
exit 0
