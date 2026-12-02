#!/bin/bash
# seq1140.sh <run folder of the worker that started chains s3dw, s3da and s3de>
# Starts the remaining chains of task #1140 in order, each as soon as fewer than 3 chains of ours are alive (a chain
# holds at most one job in blx04's line; the broker takes 3 jobs of one task). It submits nothing itself and reads no
# clip: chain1140.sh submits, exports and sends each clip. A chain whose clips all have their records is skipped.
#   s3mw  tt-metal main, Sulphur 3 as a regular H3 folder: job 1 converts and writes the leaf, job 2 renders the alley
#         and, if time is left, the hedgehog          s3me  main's hedgehog, if s3mw did not keep it (after s3mw)
#   s3aa, s3ae  our tree at its defaults, the alley and the hedgehog (the leaf is the one job 139 wrote)
#   s3lx, s3hf  Sulphur 3's folder + LightX2V (4 forwards) and + HyperFlow (8 forwards), speed defaults off
# Our tree's chains start only after s3dw ended as planned (0, or 16: its one job converted and wrote the leaf).
# A device fault found by any chain (<name>.safety_stop) stops everything not yet started.
# Launch: ttp detach seq --idle-ok "waits on the blx04 broker" -- bash seq1140.sh <run folder>
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1140; RUNDIR=${1:?run folder}
MAIN=ef845e9eb28a370e7f7c19f3cba6dd46803dddc5
FIRST="s3dw s3da s3de"
ROWS=(
  "s3mw|s3h.e|alley-10-f49-e-s6|ex4s-10-f49-e-s44|3|main|-"
  "s3aa|s3|alley-10-f49-a-s6|-|2|tip|-"
  "s3ae|s3|ex4s-10-f49-a-s44|-|2|tip|-"
  "s3me|s3h.e|ex4s-10-f49-e-s44|-|2|main|s3mw"
  "s3lx|s3lx.d|ex4s-10-f4-d-s44,c4-10-f4-d-s42|-|3|tip|-"
  "s3hf|s3hf.d|ex4s-10-f8-d-s44,c4-10-f8-d-s42|-|3|tip|-"
)
declare -A STATE PID
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
log() { echo "$(now) $*" >> $D/seq.log; }
ended() {  # a chain that ran and is over
  local c=$1
  case " $FIRST " in *" $c "*) [ -e $D/$c.done ] || [ -e $RUNDIR/$c.rc ]; return ;; esac
  [ -n "${PID[$c]}" ] && ! kill -0 "${PID[$c]}" 2>/dev/null
}
alive() {
  local n=0 c
  for c in $FIRST; do ended $c || n=$((n + 1)); done
  for c in "${!PID[@]}"; do ended $c || n=$((n + 1)); done
  echo $n
}
kept() {  # every clip of the plan has its record
  local label=$1 plan=$2 t
  for t in ${plan//,/ }; do [ -e $R/out/$label/${label%%.*}-$t.json ] || return 1; done
}
log "seq starts: $(alive) chains alive"
tick=0
while :; do
  left=0
  if ls $D/*.safety_stop > /dev/null 2>&1; then log "device fault recorded ($(ls $D/*.safety_stop | tr '\n' ' ')): nothing more starts"; break; fi
  if [ ! -e $D/seq.disk ] && line=$(grep -ahm1 'no FastH3 job until' $D/*.log 2>/dev/null | head -1) && [ -n "$line" ]; then
    : > $D/seq.disk
    ttp notify --severity normal "task #1140: blx04's disk check refuses our device submits at $(now): $line. The chains retry each minute; clips already rendered are not affected." >> $D/seq.log 2>&1 || true
  fi
  for row in "${ROWS[@]}"; do
    IFS='|' read -r name label plan opt max tree after <<< "$row"
    [ "${STATE[$name]:-todo}" = todo ] || continue
    left=$((left + 1))
    [ "$after" = - ] || ended $after || continue
    if [ $tree = tip ]; then
      ended s3dw || continue
      rc=$(cat $D/s3dw.done 2>/dev/null || echo none)
      case $rc in 0 | 16) ;; *) STATE[$name]=held; log "$name not started: s3dw ended $rc, our tree's first job did not end as planned"; continue ;; esac
    else
      [ -e /home/smarton/models/sulphur-3/h3-layout/SOURCE.json ] || { STATE[$name]=held; log "$name not started: no Sulphur 3 folder"; continue; }
    fi
    if kept $label "$plan"; then STATE[$name]=skip; log "$name skipped: its clips are kept ($plan)"; continue; fi
    [ "$(alive)" -lt 3 ] || continue
    if [ $tree = main ]; then
      T1140_RUN=run1140e.sh T1140_SHA=$MAIN T1140_TREE="tt-metal main" bash $D/chain1140.sh $name $label "$plan" "$opt" $max > $D/$name.out 2>&1 &
    else
      bash $D/chain1140.sh $name $label "$plan" "$opt" $max > $D/$name.out 2>&1 &
    fi
    PID[$name]=$!; STATE[$name]=run
    log "$name started (pid ${PID[$name]}): $label, plan $plan, optional $opt, at most $max jobs; $(alive) chains alive"
  done
  [ $left -gt 0 ] || break
  tick=$((tick + 1)); [ $tick -le 900 ] || { log "15 h: stops with chains not started"; break; }
  sleep 60
done
wait
for c in "${!STATE[@]}"; do log "end: $c ${STATE[$c]} $(cat $D/$c.done 2>/dev/null)"; done
log "seq done"
