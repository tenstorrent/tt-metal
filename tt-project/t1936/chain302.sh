#!/bin/bash
# Task 1936: the arm jobs on om-f3-gbh02 through the lane's own sender (tt-project/t1599/send1599.sh):
# preemptable broker jobs of 570 s, each ending by itself; the sender runs the occupancy and warm-cover
# checks before every submit, after this chain's own pre-send check (pre302.sh). Pattern: tt-project/t1713/chain1713e.sh. Start:
#   ttp detach t1936-f302 --idle-ok "waits on the om-f3-gbh02 broker" --step none -- bash tt-project/t1936/chain302.sh
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=om-f3-gbh02; T=$(head -n 1 $P/t1599/LANE)
D=/home/smarton/fasth3/data/t1936/f302; S=$P/t1599/send1599.sh; SENT=/home/smarton/fasth3/data/t1599/send/sent.log
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
# step | plan | key file | label | jobs at most
# The arms of this box (update of 13:35 PST 12-15): the two sampler-per-pass arms first, then the third full-size
# forward and the full clip, then the speed defaults off. noise-lo, noise-hi and upscale-plain are exabox's
# (tt-project/t1936/exa1936.sh): never the same arm on two boxes.
STEPS=${T1936_STEPS:-"a|base,samp-euler-lcm,samp-lcm-euler|t1936.env|t1936|8
c|base,noise-lo,noise-hi,upscale-plain|t1936.env|t1936|8
b|base,refine3,full|t1936.env|t1936|8
s|base|t1936so.env|t1936so|6"}
GEN=${T1936_GEN:-g}
CAP=${T1936_CAP:-16200}      # the whole chain, seconds
export TTP_TASK_ID=${TTP_TASK_ID:-1936}
case $T in /mnt/sulphur/fasth3) ;; *) echo "chain302: lane folder $T"; exit 2 ;; esac
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; }
after() {  # the serving worker is back in the broker (up to 8 min)
  local i a
  for i in $(seq 1 16); do
    a=$($S after 2>&1 | tail -n 1 | cut -c1-200)
    case $a in WORKER_BACK*) say "$a"; return 0 ;; esac
    sleep 30
  done
  say "AFTER_OPEN $a"; return 1
}
fin() { [ -n "${CPID:-}" ] && wait "$CPID" 2> /dev/null; after; say "CHAIN_END rc=$1 $2"; exit "$1"; }
over() { [ $(( $(date +%s) - T0 )) -gt $CAP ]; }
box() { $P/harness/bin/ttp lock --shared $BOX -- $SSH $BOX "$1" 2> /dev/null; }
result() { box "cat $T/jobs/$1/RESULT 2> /dev/null" | head -n 1 | cut -c1-300; }
gone() {  # returns once no job of the lane is in the broker; 1 when the chain's time is over
  while :; do
    $S wait > /dev/null 2>&1 && return 0
    over && return 1
    sleep 30
  done
}
collect() {  # the records, then per finished clip its three small files (the frame files stay in the lane)
  local label=$1 tag=$2
  mkdir -p $D/out/$label
  box "cd $T/out/$label 2> /dev/null && { ls rows.jsonl done-*.json post-*.log 2> /dev/null; for f in post-*.ok; do n=\${f#post-}; n=\${n%.ok}; ls \$f \$n-rawwin.mp4 \$n-k25.mp4 \$n-u00.mp4 2> /dev/null; done; }" > $D/chain/$label.list
  nice -n 19 timeout 2400 rsync -a -e "$SSH" --files-from=$D/chain/$label.list $BOX:$T/out/$label/ $D/out/$label/ 2>&1 | tail -n 2
  box "grep -aE 'job1599 |T1205 |T1936 ROW|T1936 POST|RESULT|Error|Traceback|OutOfTime' $T/jobs/$tag/flash.log 2> /dev/null | tail -n 60 | cut -c1-260; echo ---; tail -n 25 $T/jobs/$tag/flash.log 2> /dev/null | cut -c1-260" > $D/chain/$tag.flash.tail
  say "COLLECTED $label after $tag: $(ls $D/out/$label/post-*.ok 2> /dev/null | wc -l) clips here, $(grep -c '"kind": "clip"' $D/out/$label/rows.jsonl 2> /dev/null) clip rows, $(du -sm $D/out/$label 2> /dev/null | cut -f1) MB"
  nc=$(ls $D/out/$label/post-*.ok 2> /dev/null | wc -l); [ "$nc" != "${LASTNC:-0}" ] && { LASTNC=$nc; ttp progress report result --key "f302-$label-$nc" "om-f3-gbh02 lane: $nc clips of $label on the project host after $tag" > /dev/null 2>&1; }
}

mkdir -p $D/chain $D/out
T0=$(date +%s); CPID=
claim_now() {   # one box per arm (claim1936.sh), taken when a job is about to go, not while the step waits for the box:
  case $step in   # the box that opens first takes the arm; an arm another box holds by then is left out here
    w) ;;
    s) [ "$($P/t1936/claim1936.sh $BOX speed-off)" = speed-off ] || return 1 ;;
    v) [ "$($P/t1936/claim1936.sh $BOX so-vae64)" = so-vae64 ] || return 1 ;;      # the three parts of speed-off, each alone
    h) [ "$($P/t1936/claim1936.sh $BOX so-hifi4)" = so-hifi4 ] || return 1 ;;      # (order of 15:22 PST 12-15): load-time keys,
    x) [ "$($P/t1936/claim1936.sh $BOX so-accurate)" = so-accurate ] || return 1 ;;   # so each is a job of plan base with its own key file
    *) plan=$($P/t1936/claim1936.sh $BOX $plan); case $plan in ''|base) return 1 ;; esac ;;
  esac
  export SEND1599_PLAN=$plan
}
say "chain302 starts: box $BOX, lane $T"
while IFS='|' read -r step plan more label sends <&3; do   # fd 3: ssh and rsync inside the loop read stdin
  [ -n "$step" ] || continue
  export SEND1599_PLAN=$plan
  n=0; rc=; hb=0; prec=0; skip=
  while :; do
    n=$((n + 1)); tag=t1936$GEN$step$n
    [ $n -gt "$sends" ] && { say "STEP_CUT $step: $sends jobs ran and the plan is not done"; rc=7; break; }
    gone || fin 75 "the chain's $CAP s are over at $tag (a lane job is still in the broker or the route is down)"
    R=$(result $tag)
    if [ -z "$R" ] && ! grep -q " submit $tag $label rc=0" $SENT 2> /dev/null; then
      w0=$(date +%s); cause=
      while :; do   # the lane's own check, then the send (it runs the occupancy and warm-cover checks itself)
        over && fin 75 "the chain's $CAP s are over before $tag was sent: $cause"
        # before each send, as the serving project asked (its note d47fb0cb72c3a90d): no customer pods, no user job,
        # and the last generation of the box 600 s or more ago
        pz=$($P/t1936/pre302.sh 2>&1 | tail -n 1 | cut -c1-200)
        case $pz in PRE_GO*) ;; PRE_STOP*) fin 9 "the leaf check stops the chain before $tag: $pz" ;; *) cause="pre: $pz"; say "$tag waits: $pz"; sleep 60; continue ;; esac
        c=$($S check 2>&1 | tail -n 1 | cut -c1-200)
        case $c in
          GO*)
            claim_now || { say "STEP_SKIP $step: its arms are another box's"; skip=1; break; }
            say "LOAD1 before $tag: $(box 'cut -d" " -f1-3 /proc/loadavg')"
            t1=$(date +%s)
            o=$($S submit $tag 570 $label $more 2>&1 | tail -n 3 | tr '\n' ';' | cut -c1-400)
            grep -q " submit $tag $label rc=0" $SENT 2> /dev/null && break
            cause="submit: $o"; say "$tag not sent: $o" ;;
          *) cause="check: $c" ;;
        esac
        sleep 60
      done
      [ -n "$skip" ] && break
      m=$(( (t1 - w0) / 60 )); [ $m -ge 5 ] && $P/harness/bin/fasth3-box-hours add --wait $BOX 1936 $m "no job sent to $BOX for $m min before $tag: $cause" > /dev/null 2>&1
      say "$tag (step $step, job $n, plan $plan) sent: $o"
      sleep 30
      gone || fin 75 "the chain's $CAP s are over while $tag ran"
      $P/harness/bin/fasth3-box-hours add $BOX 1936 $(( $(date +%s) - t1 )) "ErosMax fast aliasing arms, step $step, job $tag (task 1936)" > /dev/null 2>&1
      R=$(result $tag)
    fi
    say "$tag RESULT ${R:-none}; LOAD1 after: $(box 'cut -d" " -f1-3 /proc/loadavg')"
    [ -n "$CPID" ] && wait "$CPID" 2> /dev/null
    collect $label $tag & CPID=$!
    case $R in
      DONE*) rc=0; break ;;
      STOPPED*|'') ;;   # cut by its budget, or given back to a user job before it wrote a result: the next tag goes on
      *) wait "$CPID" 2> /dev/null; CPID=; fin 6 "$tag FAILED (${R:0:200}): nothing more is sent to $BOX" ;;
    esac
    nrec=$(box "ls $T/out/$label/done-*.json $T/out/$label/built $T/out/$label/warm-done 2> /dev/null | wc -l")
    case $R in *"hold check busy"*|*"before the start"*) if [ "$nrec" = "$prec" ]; then hb=$((hb + 1)); else hb=0; fi ;; *) hb=0 ;; esac
    prec=$nrec
    [ $hb -ge 4 ] && fin 8 "four jobs in a row were stopped by the hold check of $BOX with no new record (the last: $tag, ${R:0:160}): nothing more is sent"
  done
  [ -n "$skip" ] && continue
  say "STEP_END $step rc=$rc jobs=$n label=$label plan=$plan"
  [ "$rc" = 0 ] || { [ "$step" = w ] && fin 7 "the build and warm step did not end in $sends jobs: no arm job is sent"; }
done 3<<EOF
$STEPS
EOF
fin 0 "all steps sent"
