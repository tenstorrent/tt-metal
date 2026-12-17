#!/bin/bash
# Task 2056 on FastH3's lane of yyz2-c21u08: the decode tile overlap pair (64 as served against 32, same noise) on
# LightX2V h3-fast (lx), then on HyperFlow h3-hyperflow (hf):
#   bash tt-project/t2056/chain2056-box.sh [models, default: lx hf]
#   launch: tt-project/harness/bin/ttp detach lane2056 --step none --idle-ok "waits on the yyz2-c21u08 broker" -- bash tt-project/t2056/chain2056-box.sh
# First: ttp lock --cpu yyz2-c21u08 -- bash tt-project/t2056/stage2056-box.sh (the job's files on the lane).
# This is task 2054's chain2054-box.sh for two models. Each job goes through tt-buddy's broker with
# templates/broker-box/send.sh (which runs device-lint.sh and `ttp occupancy` itself, submits with -t 600
# --preemptable and books the box-hours row at its collect), 570 s, BROKER_BOX_QUIET=1 (timed clips). A job that ends
# with 7 (out of time) is sent again as <model>-<next send>, at most 3 sends a model: the driver skips the seeds whose
# two clips are on the lane, so the clips stay there. A model that fails or cannot be sent does not stop the next one.
# Before a send, one look at the box over ssh: room, chips, HOLD files, the broker's hold (waited for up to 8
# minutes: the broker holds the box about 4 minutes after a job that failed), the model's leaf, the tree, the staged
# files (same bytes as here), and whether out/<model>/complete or failed is there already.
# After each send the rows and run logs come to /home/smarton/fasth3/data/t2056/out/<model>, with the job's log
# lines and the QUIET rows in .../t2056/box; after a model is complete its six clips come too, and the audio and
# ykeys arrays when clips and arrays are under 200 MB together. Nothing is removed on the lane.
# Per job: a PST line in /home/smarton/fasth3/data/t2056/lane-steps.log and a `ttp note` with the broker's job id
# and the exit code. The broker's records land in tt-project/t2056/broker.
# Exit: 0 every model complete and copied; else the first model's code that was not 0: 6 failed, 7 not complete in
# its sends, 75 the box cannot take a job now (no answer, HOLD, hold, room, chips), 3 the lane lacks something, 2 usage.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
H=tt-project/t2056; B=yyz2-c21u08; L=/mnt/raid/smarton/fasth3-c21u08; Q=$L/t2056; D=/home/smarton/fasth3/data/t2056
SEND=$PWD/tt-project/harness/templates/broker-box/send.sh; TTP=$PWD/tt-project/harness/bin/ttp
export BROKER_BOX_STATE=$PWD/$H/broker
SSH="ssh -o BatchMode=yes -o ConnectTimeout=30"
TREE=tree-d6bd9cd803a3; LEAFS=cache/dit/minimax-h3; KIT="drive2056.py fasth3_ab.py run2056-box.sh"
BUDGET=570 # s, the body's; the broker's limit is 600
SENDS=3
NEED=206848 # MiB: 202 GiB free before a send (the job's own guard is 201 GiB)
MODELS=${*:-lx hf}
for m in $MODELS; do case $m in lx | hf | lx-b10 | hf-b10) ;; *) echo "chain2056-box: model '$m' is not lx or hf"; exit 2 ;; esac; done
for f in $KIT; do [ -s $H/$f ] || { echo "chain2056-box: missing $H/$f"; exit 3; }; done
[ -x $SEND ] || { echo "chain2056-box: missing $SEND"; exit 3; }
mkdir -p $D/out $D/box $H/broker
HERE=$(cd $H && cat $KIT | sha256sum | cut -c1-16)
say() { echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S PST') $*" | tee -a $D/lane-chain.state; }
code() { sed -n '1s/^RC \([0-9]*\) .*/\1/p' $H/broker/$1.rec 2> /dev/null; }
leaf() { case ${1%-b10} in lx) echo transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16 ;; hf) echo transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0 ;; esac; }
box() { # $1 model; one read: MiB free, chips, the model's leaf folders, HOLD files, broker hold, load1, the tree's COMMIT file, complete, failed, clips there, job.env, the staged files' hash
  local o=$Q/out/$1 lf=$L/$LEAFS/$(leaf $1)
  local c="S=\$(tt-device-mcp status 2>&1); echo \$(df --output=avail -BM /mnt/raid | tail -n 1 | tr -dc 0-9) \$(ls /sys/class/tenstorrent 2> /dev/null | wc -l) \$(ls -d ${lf}_*/[!.]*/ 2> /dev/null | wc -l) \$(ls -d $L/HOLD* $L/NOT-USABLE $Q/HOLD $Q/NOT-USABLE /mnt/raid/smarton/HOLD* 2> /dev/null | wc -l) \$(echo \"\$S\" | grep -m1 ' hold ' | grep -c HELD) \$(cut -d' ' -f1 /proc/loadavg) \$(ls $L/$TREE/COMMIT 2> /dev/null | wc -l) \$(ls $o/complete 2> /dev/null | wc -l) \$(ls $o/failed 2> /dev/null | wc -l) \$(ls $o 2> /dev/null | grep -c '^clip-.*mp4\$') \$(ls $Q/job.env 2> /dev/null | wc -l) \$({ cd $Q/job 2> /dev/null && cat $KIT 2> /dev/null; } | sha256sum | cut -c1-16)"
  timeout 60 $SSH $B "$c" 2> /dev/null || { sleep 20; timeout 60 $SSH $B "$c" 2> /dev/null; }
}
pre() { # $1 model, $2 tag -> 0 the box can take the job, 10 the model is complete there, 6 it failed there, 75 not now, 3 the lane lacks something
  local m=$1 t=$2 r w=0
  while :; do
    r=$(box $m) || { say "$t: $B does not answer: not sent"; return 75; }
    set -- $r
    [ $# = 12 ] || { say "$t: the box read is not 12 fields ($r): not sent"; return 75; }
    say "$t pre: free $1 MiB, chips $2, leaf $3, HOLD $4, broker hold $5, load1 $6, tree $7, complete $8, failed $9, clips ${10}, job.env ${11}, staged ${12}"
    [ "$8" = 0 ] || { say "$m: complete on the lane already: not sent"; return 10; }
    [ "$9" = 0 ] || { say "$m: $Q/out/$m/failed is there (a job of it failed): not sent; remove the file to send again"; return 6; }
    { [ "${11}" = 1 ] && [ "${12}" = "$HERE" ]; } || { say "$t: the lane's job files are not the ones here ($HERE) or job.env is missing: run stage2056-box.sh; not sent"; return 3; }
    [ "$3" -ge 1 ] || { say "$t: the weight cache leaf $(leaf $m) is missing: not sent"; return 3; }
    [ "$7" = 1 ] || { say "$t: $L/$TREE is missing: not sent"; return 3; }
    [ "$2" = 32 ] || { say "$t: $2 chips, not 32: not sent"; return 75; }
    [ "$4" = 0 ] || { say "$t: a HOLD or NOT-USABLE file: not sent"; return 75; }
    [ "$1" -ge $NEED ] || { say "$t: $1 MiB free, under $NEED (202 GiB): not sent"; return 75; }
    [ "$5" != 0 ] || return 0
    [ $w -lt 480 ] || { say "$t: the broker's hold is still on after $w s: not sent"; return 75; }
    sleep 40; w=$((w + 40))
  done
}
back() { # $1 model, $2 tag, $3 broker job id: the rows, run logs and end files come here; the clips stay on the lane
  local m=$1 tag=$2 id=${3:-} o=$D/out/$1
  mkdir -p $o
  rsync -a --max-size=50m --include='rows.jsonl' --include='run-*.log' --include='complete' --include='failed' --exclude='*' -e "$SSH" $B:$Q/out/$m/ $o/ || return 1
  if [ -n "$id" ] && [ ! -s $D/box/job-$tag.log ]; then # the job's own lines (chip clock before and after, rows, the QUIET row)
    timeout 60 $SSH $B "tt-device-mcp logs $id 2>&1 | tail -n 150 | cut -c1-700" > $D/box/job-$tag.log 2> /dev/null || true
  fi
  timeout 60 $SSH $B "grep -a 'tag=t2056-' $L/quiet/rows.log 2> /dev/null | tail -n 40" > $D/box/quiet-rows.new 2> /dev/null && mv $D/box/quiet-rows.new $D/box/quiet-rows.txt
  say "$m: rows and logs in $o ($(grep -c '"row": "clip"' $o/rows.jsonl 2> /dev/null) clip rows, $(grep -c "tag=t2056-$m-" $D/box/quiet-rows.txt 2> /dev/null) QUIET rows of $m)"
}
clips() { # $1 model, complete: its six clips come here, and the arrays when clips and arrays are under 200 MB together
  local m=$1 o=$D/out/$1 mb n
  local -a inc=(--include='clip-*.mp4')
  mkdir -p $o
  mb=$(timeout 60 $SSH $B "find $Q/out/$m -maxdepth 1 -type f \( -name 'clip-*.mp4' -o -name 'audio-*.npy' -o -name 'ykeys-*.npy' \) -printf '%s\n' | awk '{ s += \$1 } END { print int(s / 1048576) + 1 }'" 2> /dev/null)
  if [[ $mb =~ ^[0-9]+$ ]] && [ "$mb" -lt 200 ]; then inc+=(--include='audio-*.npy' --include='ykeys-*.npy'); fi
  rsync -a --include='rows.jsonl' --include='complete' "${inc[@]}" --exclude='*' -e "$SSH" $B:$Q/out/$m/ $o/ || return 1
  n=$(ls $o | grep -c '^clip-.*\.mp4$')
  say "$m: $n clips in $o, $(ls $o | grep -c '^\(audio\|ykeys\)-.*\.npy$') arrays (clips and arrays on the lane: ${mb:-?} MB; the arrays come under 200 MB)"
  [ "$n" = 6 ] || [ "${m%-b10}" != "$m" ] # a 10-at-once job keeps rows only
}
finish() { # $1 model
  clips $1 || { sleep 30; clips $1; } || { say "$1: complete on the lane, but its six clips are not all here"; return 6; }
}
runmodel() { # $1 model -> 0 complete and copied; 6, 7, 75 or 3 as in the head
  local m=$1 n=0 tag c r id what sent
  case $m in
    lx) what="LightX2V h3-fast 10 s 4 forwards, decode tile overlap 64 as served against 32, same noise, timed pair" ;;
    hf) what="HyperFlow h3-hyperflow 10 s 8 forwards, decode tile overlap 64 as served against 32, same noise, timed pair" ;;
    lx-b10) what="LightX2V h3-fast 10 s 4 forwards, 10 requests at once per arm, decode tile overlap 64 as served against 32" ;;
    hf-b10) what="HyperFlow h3-hyperflow 10 s 8 forwards, 10 requests at once per arm, decode tile overlap 64 as served against 32" ;;
  esac
  while :; do
    n=$((n + 1)); tag=$m-$n; sent=
    [ $n -le $SENDS ] || { say "$m: not complete after $SENDS sends"; return 7; }
    [ ! -e $H/broker/$tag.skip ] || continue # a send that failed for a cause fixed since (the .skip file says which)
    r=$(code $tag)
    if [ -z "$r" ]; then
      if [ ! -s $H/broker/$tag.job ]; then # not sent yet: look at the box first
        pre $m $tag; c=$?
        case $c in 0) ;; 10) finish $m; return $? ;; *) return $c ;; esac
      fi
      BROKER_BOX_QUIET=1 $SEND run $B 2056 $tag $BUDGET "$what" -- bash $Q/job/run2056-box.sh $m $BUDGET >> $D/box/chain-$tag.log 2>&1
      c=$?; r=$(code $tag); c=${r:-$c}; sent=1
    else
      c=$r
    fi
    id=$(cat $H/broker/$tag.job.last $H/broker/$tag.job 2> /dev/null | head -n 1)
    say "$tag: broker job ${id:-none} code $c ($(sed -n '1p' $H/broker/$tag.rec 2> /dev/null | cut -c1-80))"
    if [ -n "$sent" ]; then
      echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST $m send $n: job ${id:-none} exit $c" >> $D/lane-steps.log
      $TTP note "t2056 lane job $m send $n ($B): broker job ${id:-none} exit $c" > /dev/null 2>&1 || true
    fi
    back $m $tag "$id" || { sleep 30; back $m $tag "$id"; } || say "$tag: the copy back failed"
    case $c in 0) finish $m; return $? ;; 7) ;; 75) return 75 ;; *) return 6 ;; esac
  done
}
say "chain start (models: $MODELS; at most $SENDS sends each), tree $TREE, job files $HERE, broker records in $BROKER_BOX_STATE"
rc=0
for m in $MODELS; do
  runmodel $m; c=$?
  say "$m ended with $c"
  [ $rc != 0 ] || rc=$c
done
say "chain done rc=$rc"
exit $rc
