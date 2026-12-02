#!/bin/bash
# after1160.sh: the model-free wait of task #1160. It judges nothing: every verdict is read from the stills by the worker.
#   1. waits for the four ltx-rt chains (hf124, lx124, hf243, lx243: <name>.done beside this file); a chain whose last
#      job ended before our run script printed a line (dropped from the broker's line by the broker restart of
#      2026-12-02, coordinator update of 12:10 PST) is started again, at most twice a chain, and that job is taken out
#      of <name>.ran: it never ran and is no job of the task's 6;
#   2. about every 90 min writes one progress line (job ids, states, clips kept, paths) as a note and on the
#      obligations o413 and o440;
#   3. reads each pair whose two clips are kept with post1160.py into the result folder (CPU, through fasth3-cpu);
#   4. submits the tt-metal main pair at 10 s only where RULE-SIZE-LENGTH.txt gives 10 s whatever the crops say: all
#      four chains ended 0 in 4 jobs, both pairs like for like, and the 124-frame pair's R120 (lossless) under 1.25
#      (no gap at 124 frames by the number, so the case that can show it, or "not reproduced", is 10 s). Else the
#      worker decides at its wake;
#   5. writes after1160.done with one line on what is there.
# Launch: ttp detach t1160-after --idle-ok "waits on the blx04 broker" -- bash after1160.sh
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1160; R=/home/smarton/fasth3/data/t1160
RES=/home/smarton/fasth3/private/hyperflow-8fwd/size-length
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python3
MAIN=ef845e9eb28a370e7f7c19f3cba6dd46803dddc5
LOG=$D/after1160.log; BEAT=5400; START=$(date +%s); LIMIT=$((START + 12 * 3600)); last_beat=$START
FAULTS='fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl'
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
log() { echo "$(now) $*" >> $LOG; }
finish() { echo "$(now) $*" > $D/after1160.done.tmp && mv $D/after1160.done.tmp $D/after1160.done; log "done: $*"; exit 0; }
label_of() { case $1 in mhf243) echo mhf ;; mlx243) echo mlx ;; *) echo "$1" ;; esac; }
rec_of() {  # the kept clip's record of a chain
  case $1 in
    hf124) echo $R/out/hf124/hf124-ex4s-n124-f8-a-s44.json ;;
    lx124) echo $R/out/lx124/lx124-ex4s-n124-f4-a-s44.json ;;
    hf243) echo $R/out/hf243/hf243-ex4s-n243-f8-a-s44.json ;;
    lx243) echo $R/out/lx243/lx243-ex4s-n243-f4-a-s44.json ;;
    mhf243) echo $R/out/mhf/main-hf-ex4s-n243-f8-a-s44.json ;;
    mlx243) echo $R/out/mlx/main-lx-ex4s-n243-f4-a-s44.json ;;
  esac
}
frames_of() {  # the raw frames beside a record
  case $1 in
    mhf243) echo $R/out/mhf/frames/main-hf-ex4s-n243-f8-a-s44.yuv ;;
    mlx243) echo $R/out/mlx/frames/main-lx-ex4s-n243-f4-a-s44.yuv ;;
    *) r=$(rec_of $1); echo "${r%.json}.yuv" ;;
  esac
}
kept() { [ -s "$(rec_of $1)" ] && [ -s "$(frames_of $1)" ]; }
launch() {  # one chain as a child of this script
  rm -f $D/$1.done
  case $1 in
    hf124) bash $D/chain1160.sh hf124 hf124 ex4s-n124-f8-a-s44 - ;;
    lx124) bash $D/chain1160.sh lx124 lx124 ex4s-n124-f4-a-s44 - ;;
    hf243) bash $D/chain1160.sh hf243 hf243 ex4s-n243-f8-a-s44 - ;;
    lx243) bash $D/chain1160.sh lx243 lx243 ex4s-n243-f4-a-s44 - ;;
    mhf243) T1160_RUN=runm1160.sh T1160_TREE="tt-metal main" T1160_SHA=$MAIN bash $D/chain1160.sh mhf243 mhf n243 - ;;
    mlx243) T1160_RUN=runm1160.sh T1160_TREE="tt-metal main" T1160_SHA=$MAIN bash $D/chain1160.sh mlx243 mlx n243 - ;;
  esac < /dev/null >> $D/$1.chain.out 2>&1 &
  log "chain $1 started as pid $!"
}
ids_of() { awk -F'\t' '$2 == "job" { print $3 }' $D/$1.state 2>/dev/null | sort -un | tr '\n' ' ' | sed 's/ $//'; }
job_state() {  # queued, running, or the end status and exit code, from the broker
  local out st ex
  out=$(tt-device-mcp status -j "$1" 2>&1) || { echo "state not read"; return; }
  st=$(echo "$out" | sed -n 's/^Status: *//p' | head -1 | awk '{print $1}')
  ex=$(echo "$out" | sed -n 's/^Exit: *//p' | head -1 | awk '{print $1}')
  case $st in queued | running) echo "$st" ;; '') echo "state not read" ;; *) echo "$st exit ${ex:--}" ;; esac
}
line_of() {
  local n=$1 ids id s=
  ids=$(ids_of $n)
  if [ -z "$ids" ]; then s=$(grep -c 'submit refused' $D/$n.log 2>/dev/null || true); s="no job yet (${s:-0} submits refused)"
  else for id in $ids; do s="$s${s:+, }job $id $(job_state $id)"; done; fi
  [ ! -e $D/$n.done ] || s="$s, chain ended $(cat $D/$n.done)"
  kept $n && s="$s, clip kept"
  echo "$n: $s"
}
beat() {  # the progress line
  local n t=
  for n in "$@"; do t="$t${t:+; }$(line_of $n)"; done
  t="task #1160 progress $(now), blx04: $t. Records and frames under $R/out/<label>/, chain logs $D/<name>.results, reads under $RES/ (rule: ${RES%/size-length}/RULE-SIZE-LENGTH.txt)"
  log "$t"
  ttp note "$t" >> $LOG 2>&1 || true
  ttp obligation progress o413 "$t" >> $LOG 2>&1 || true
  ttp obligation progress o440 "$t" >> $LOG 2>&1 || true
  last_beat=$(date +%s)
}
dropped() {  # 0 when the chain ended on a job that never ran our script; prints that job's id
  local n=$1 id L
  [ -e $D/$n.done ] && [ "$(cat $D/$n.done)" != 0 ] && [ ! -e $D/$n.safety_stop ] || return 1
  kept $n && return 1
  id=$(tail -1 $D/$n.ran 2>/dev/null); [ -n "$id" ] || return 1
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  [ -n "$L" ] && grep -aqE "^(LABEL=|T1160)|$FAULTS" "$L" && return 1
  echo "$id"
}
wait_chains() {  # until every named chain has its .done; restarts dropped ones; keeps the progress line going
  local n id all
  while :; do
    all=1
    for n in "$@"; do
      if id=$(dropped $n); then
        c=$(cat $D/$n.relaunched 2>/dev/null || echo 0)
        if [ "$c" -lt 2 ]; then
          echo $((c + 1)) > $D/$n.relaunched
          grep -vx "$id" $D/$n.ran > $D/$n.ran.tmp; mv $D/$n.ran.tmp $D/$n.ran
          log "chain $n: job $id ended before our script ran (dropped from the line): not counted, chain started again ($((c + 1)) of 2)"
          ttp note "task #1160 $n: blx04 job $id was dropped from the broker's line before it started (no job of the task's 6); the chain submits it again, $(now)" >> $LOG 2>&1 || true
          launch $n; all=0; continue
        fi
      fi
      [ -e $D/$n.done ] || all=0
    done
    [ $all = 0 ] || return 0
    [ "$(date +%s)" -lt $LIMIT ] || return 1
    [ $(($(date +%s) - last_beat)) -lt $BEAT ] || beat "$@"
    sleep 60
  done
}
post() {  # post1160.py for the pairs given as <pair>=<chain of HyperFlow>,<chain of LightX2V>
  local a args= p h l
  for a in "$@"; do
    p=${a%%=*}; h=${a#*=}; l=${h#*,}; h=${h%,*}
    if kept $h && kept $l; then args="$args $p=$(rec_of $h),$(rec_of $l)"; else log "pair $p: not read ($h kept: $(kept $h && echo yes || echo no), $l kept: $(kept $l && echo yes || echo no))"; fi
  done
  [ -n "$args" ] || return 1
  mkdir -p $RES $R/tmp
  (cd $R/tmp && $P/harness/bin/fasth3-cpu $PY -I -B $D/post1160.py $RES $args) >> $D/after1160.post.log 2>&1
  local rc=$?
  log "post1160.py$args: rc $rc: $(tail -1 $D/after1160.post.log | cut -c1-200)"
  return $rc
}

if [ "${AFTER1160_TEST:-}" = 1 ]; then  # read-only look at the functions: no file written, nothing started
  for n in hf124 lx124 hf243 lx243 mhf243 mlx243; do line_of $n; id=$(dropped $n) && echo "  dropped: job $id"; kept $n || echo "  not kept: $(rec_of $n) $(frames_of $n)"; done
  exit 0
fi
echo $$ > $D/after1160.pid.tmp && mv $D/after1160.pid.tmp $D/after1160.pid
rm -f $D/after1160.done
log "start, pid $$"
FOUR="hf124 lx124 hf243 lx243"
wait_chains $FOUR || { beat $FOUR; finish "timeout: the four ltx-rt chains had not all ended after 12 h: $(for n in $FOUR; do line_of $n; done | tr '\n' ';')"; }
beat $FOUR
post pair-124=hf124,lx124 pair-10s=hf243,lx243; prc=$?
codes=$(for n in $FOUR; do printf '%s=%s ' $n "$(cat $D/$n.done)"; done)
jobs=$(cat $D/*.ran 2>/dev/null | sort -u | grep -c . || true)
[ $prc = 0 ] || finish "ltx-rt chains ended ($codes; $jobs jobs); the read failed or had no pair (rc $prc): see $D/after1160.post.log; no main pair submitted"
# the main pair at 10 s, only where the rule gives 10 s without the crops
go=$(cd $R/tmp && $PY -I -B - $RES/numbers.json <<'EOF'
import json, sys
n = json.load(open(sys.argv[1]))
a, b = n.get("pair-124"), n.get("pair-10s")
if not a or not b:
    print("no: a pair is missing")
elif a["pair"]["void"] or b["pair"]["void"]:
    print("no: a pair is not like for like")
else:
    r = a["pair"]["lossless"]["R120"]
    print(f"yes: R120 of the 124-frame pair is {r:.3f}, under 1.25" if r < 1.25 else f"no: R120 of the 124-frame pair is {r:.3f}, 1.25 or over: the crops decide the case")
EOF
) || go="no: numbers.json not read"
log "main pair by script: $go"
case "$codes" in "hf124=0 lx124=0 hf243=0 lx243=0 ") ;; *) go="no: a chain did not end 0 ($codes)" ;; esac
[ "$jobs" = 4 ] || go="no: $jobs jobs used by the four clips, 2 are not left for a pair"
case $go in
  yes*)
    ttp note "task #1160: the four ltx-rt clips are kept and read ($RES/rows.txt); $go, so the rule's main pair is the 10 s one: submitting it on tt-metal main ${MAIN:0:12}, $(now)" >> $LOG 2>&1 || true
    launch mhf243; sleep 20; launch mlx243
    MAINP="mhf243 mlx243"
    wait_chains $MAINP || { beat $MAINP; finish "ltx-rt pairs read ($codes); timeout waiting for the main pair: $(for n in $MAINP; do line_of $n; done | tr '\n' ';')"; }
    beat $MAINP
    post pair-main-10s=mhf243,mlx243; mrc=$?
    finish "ltx-rt pairs read ($codes); main pair at 10 s by the rule ($go): chains mhf243=$(cat $D/mhf243.done) mlx243=$(cat $D/mlx243.done), read rc $mrc; rows $RES/rows.txt, page $RES/index.html" ;;
  *) finish "ltx-rt pairs read ($codes; $jobs jobs); main pair not submitted by script ($go): the worker decides the case from the crops; rows $RES/rows.txt, page $RES/index.html" ;;
esac
