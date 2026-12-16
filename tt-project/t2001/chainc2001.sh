#!/bin/bash
# Task 2001: the yyz2-c21u08 broker jobs of the mallow scene, one at a time: submit, wait, fetch back.
#   fl   = fl:fl6:42 (HyperFlow Flash)      lxhf = lx:lx4:42 hf:hf8:42 (LightX2V 4, HyperFlow 8)      base = base:full50:42
# All seed 42, 10 s, 1344x768, sound kept; the job body is run2001c.sh (run2001.sh with the lane's paths).
# Each send goes through the kit's sender (templates/broker-box/send.sh run): device-lint.sh, `ttp occupancy`, then
# tt-buddy's broker with -t 600 --preemptable and a job body of 570 s. No direct run, no private lock. Its collect
# books the box-hours row (the job's real seconds), so this script books one only when that row was not written.
# After each job: the model folders come back into /home/smarton/fasth3/data/t2001/out/<model>/ (clip, audio, done,
# rows.jsonl, run log; tree-<arm>.txt = `<tree> <tag> <broker job id>`), one `ttp progress report result`, one line in
# chain-steps.log. At the end: chainc.done with one line per label.
# A clip that is there is never rendered again. A job stopped on time or preempted (7, 137, 143) is sent again under
# a new tag for what is missing; one that failed (6) is sent once more; one that opened nothing (75) is sent again
# after 2 minutes, 20 times at most.
# blx04's own chain (chain2001.sh: J2 = lx4 + hf8, J3 = full50) may have a clip in a blx04 broker job: this chain
# then waits for that job's end (45 minutes at most) and sends only what is still missing. So fl goes first.
# base is not sent while the lane's cache has no base leaf (transformer_resident_adaln) and building it (62 GiB)
# would take /mnt/raid under its 205 G line (floor 200 G, message id 6345).
cd /home/smarton/fasth3/tt-metal || exit 2
P=tt-project; S=$P/harness/templates/broker-box/send.sh; TTP=$P/harness/bin/ttp; HRS=$P/harness/bin/fasth3-box-hours
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; QB=$T/t2001; Q=/home/smarton/fasth3/data/t2001; D=$Q/c21
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"; TREE=c3aa12b56948
LEAF=$T/cache/dit/minimax-h3/transformer_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
export BROKER_BOX_STATE=$D/broker; mkdir -p $D/log $BROKER_BOX_STATE || exit 2
pst() { TZ=America/Los_Angeles date +%H:%M:%S; }
step() { echo "$(pst) PST c21 $*" | tee -a $Q/chain-steps.log; }
have() { [ -e $Q/out/$1/done-$2-s42.json ]; }  # have <model> <arm>
missing() { local st m a out=; for st in "$@"; do IFS=: read -r m a _ <<< "$st"; have $m $a || out+=" $st"; done; echo $out; }
blx_busy() { # blx_busy <blx04 chain label> <stage>...: a blx04 broker job of chain2001.sh has these clips now
  local J=$1 st f; shift
  [ "$J" != - ] || return 1
  if [ ! -e $Q/chain.done ] && [ "$(tail -n 1 $Q/$J.state 2> /dev/null | cut -f2)" = job ]; then
    f=$(ls -t $P/state/runs/*/t2001-chain.rc 2> /dev/null | head -n 1)  # that chain's end file, if it ended since
    { [ -n "$f" ] && [ "$f" -nt $Q/$J.state ]; } || return 0
  fi
  for st in "$@"; do [ -n "$(find $Q/out/${st%%:*} -maxdepth 1 -type f -mmin -3 2> /dev/null | head -n 1)" ] && return 0; done
  return 1
}
room() { # room <stage>...: 0 go, 3 base is held (no leaf, no disk room), 75 no answer from the box
  local a
  [[ " $* " == *" base:"* ]] || return 0
  a=$($SSH -n $BOX "test -e $LEAF && echo leaf || df -BG --output=avail $T | tail -n 1" 2> /dev/null | tr -dc a-z0-9)
  [ "$a" = leaf ] && return 0
  [[ $a =~ ^[0-9]+$ ]] || return 75
  [ $((a - 64)) -ge 205 ] && return 0
  HELD="no base leaf in the lane's cache and $a G free on /mnt/raid: building it (62 GiB) goes under the 205 G line"
  return 3
}
fetch() { # fetch <tag> <broker job id> <stage>...: results back to blx04; never deletes, a differing local file is kept as *.pre-c21
  local tag=$1 id=$2 st m a i ok; shift 2
  for i in 1 2 3 4 5; do
    ok=1
    timeout 120 rsync -a -e "$SSH" $BOX:$QB/out/job-$tag.log $D/log/ 2> /dev/null
    for st in "$@"; do
      m=${st%%:*}; mkdir -p $Q/out/$m
      timeout 200 rsync -a --backup --suffix=.pre-c21 --exclude 'tree-*.txt' --exclude stop -e "$SSH" $BOX:$QB/out/$m/ $Q/out/$m/ || ok=0
    done
    [ $ok = 1 ] && break
    sleep 30
  done
  for st in "$@"; do
    IFS=: read -r m a _ <<< "$st"
    have $m $a && [ ! -e $Q/out/$m/tree-$a.txt ] && echo "$TREE $tag $id" > $Q/out/$m/tree-$a.txt
  done
  return 0
}
job() { # job <label> <most jobs> <blx04 chain label or -> <stage>...
  local L=$1 max=$2 J=$3; shift 3
  local n=0 sent=0 busy=0 again6=0 w rc tag id secs todo look r m f
  while :; do
    todo=$(missing "$@")
    [ -n "$todo" ] || { step "$L: clips are there"; return 0; }
    if [ $sent = 0 ]; then
      w=0
      while blx_busy $J $todo && [ $w -lt 45 ]; do
        [ $w != 0 ] || step "$L: blx04's chain has $J in a broker job: waits for its end"
        w=$((w + 1)); sleep 60
      done
      todo=$(missing "$@")
      [ -n "$todo" ] || { step "$L: clips are there (blx04)"; return 0; }
    fi
    room $todo; r=$?
    [ $r != 3 ] || { step "$L HELD: $HELD"; return 3; }
    if [ $r != 0 ]; then busy=$((busy + 1)); [ $busy -le 20 ] || { step "$L: no answer from the box 20 times"; return 75; }; sleep 120; continue; fi
    n=$((n + 1)); tag=c21-$L-$n
    [ -e $BROKER_BOX_STATE/$tag.job.last ] && [ ! -e $BROKER_BOX_STATE/$tag.job ] && continue
    [ $sent -lt $max ] || { step "$L: not done after $max jobs"; return 7; }
    sent=$((sent + 1)); look=0
    while :; do
      $S run $BOX 2001 $tag 570 "mallow ${todo// /, }" -- bash $QB/job/run2001c.sh 570 $tag $todo > $D/log/$tag.send 2>&1; rc=$?
      [ -e $BROKER_BOX_STATE/$tag.job ] || break
      look=$((look + 1)); [ $look -le 60 ] || break  # the job is at the broker and not collected yet: look again
      sleep 20
    done
    id=$(cat $BROKER_BOX_STATE/$tag.job.last $BROKER_BOX_STATE/$tag.job 2> /dev/null | head -n 1)
    secs=$(sed -n 's/^RC [0-9]* SECONDS \([0-9]*\).*/\1/p' $BROKER_BOX_STATE/$tag.rec 2> /dev/null)
    if [ -z "$id" ]; then  # nothing was sent (lint, occupancy or the box said no): the tag is free again
      n=$((n - 1)); sent=$((sent - 1)); busy=$((busy + 1))
      step "$L: not sent (rc $rc): $(tail -n 1 $D/log/$tag.send | cut -c1-200)"
      [ $rc = 75 ] || return $rc  # not a 'not now': a refusal to read and fix
      [ $busy -le 20 ] || { step "$L: the box stayed off 20 times"; return 75; }
      sleep 120; continue
    fi
    [ ! -e $BROKER_BOX_STATE/$tag.job ] || { step "$L $tag: broker job $id is still at the broker, not collected (rc $rc)"; return 75; }
    fetch $tag $id $todo
    grep -q "box-hours row was not written" $D/log/$tag.send && [ -n "$secs" ] \
      && $HRS add $BOX 2001 $secs "mallow ${todo// /, }, $tag (broker job $id, rc $rc)" > /dev/null 2>&1
    step "$L $tag: broker job $id rc $rc, ${secs:-?} s; still missing: $(missing "$@" | sed 's/^$/nothing/')"
    grep -a "^t2001:" $D/log/job-$tag.log 2> /dev/null | tail -n 8 | cut -c1-260
    $TTP progress report result --key $tag "yyz2-c21u08 broker job $id ($tag: ${todo// /, }) rc $rc, ${secs:-?} s; still missing: $(missing "$@" | sed 's/^$/nothing/')" > /dev/null 2>&1
    case $rc in
      0) [ -z "$(missing "$@")" ] && { step "$L: done"; return 0; }
         step "$L: rc 0 but a clip did not come back"; return 4 ;;
      7 | 137 | 143) ;;  # stopped on time, preempted or killed: what is missing goes again under a new tag
      75) grep -aq REFUSED $D/log/job-$tag.log 2> /dev/null && { step "$L refused: $(grep -a REFUSED $D/log/job-$tag.log | tail -n 1 | cut -c1-240)"; return 3; }
          sent=$((sent - 1)); busy=$((busy + 1)); [ $busy -le 20 ] || { step "$L: the box stayed off 20 times"; return 75; }
          sleep 120 ;;
      *) for m in $todo; do  # a failure: the first error line and the last 20 lines of the newest run log
           f=$(ls -t $Q/out/${m%%:*}/run-*.log 2> /dev/null | head -n 1); [ -n "$f" ] || continue
           echo "--- $f: first error line, then the last 20 lines"
           grep -a -n -m 1 -E "Error|FAILED|Traceback" $f | cut -c1-300; tail -n 20 $f | cut -c1-300
         done
         again6=$((again6 + 1)); [ $again6 -le 1 ] || { step "$L: failed twice (rc $rc)"; return 6; } ;;
    esac
  done
}
step "chain start (fl, lxhf, base)"
job fl 3 - fl:fl6:42; RF=$?
job lxhf 4 J2 lx:lx4:42 hf:hf8:42; RL=$?
job base 4 J3 base:full50:42; RB=$?
step "chain end: fl $RF, lxhf $RL, base $RB (0 done, 3 held or refused, 4 not fetched, 6 failed, 7 out of sends, 75 box off)"
printf '%s\n' "$(pst) PST" "fl $RF" "lxhf $RL" "base $RB" > $Q/chainc.done
for r in $RF $RL $RB; do [ $r = 0 ] || exit $r; done
exit 0
