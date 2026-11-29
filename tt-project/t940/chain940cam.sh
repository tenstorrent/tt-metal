#!/bin/bash
# t940 camera-motion check of a Mystic Full text default (user msg 1532: static background under camera
# motion): run940cam.sh as 600 s preemptable blx04 broker jobs, one at a time under chain940.sh's rules, until the
# 10 clips exist (arm `off` = MINIMAX_H3_STEP_CACHE=0, arm `default` = the variable unset, same seeds). Then the
# background rows (t990/bgstab.py), the sheets (post940.sh), VBench (fasth3-score) and cam940.py's table in
# out/f<frames>cam/summary.txt. No speed table: the speed is on record from f<frames>.
#   chain940cam.sh                                      the 6 s check (158 frames, code d0d559511a56)
#   T940_CAMF=243 T940_CAMC=<commit> chain940cam.sh     another length on another default-on head
#   T940_STEM=v1nm025 T940_CAMC=<commit> chain940cam.sh another file (t997: the 0.25 fuse); names get -<stem>
#   T940_TASK=t997: the broker job counts for that task; T940_SCORE_LOCAL=1: scoring stays on blx04's 4 places
# Relaunch unchanged after a reboot: chainlib adopts a job already submitted, and each later step is rewritten.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t940
F=${T940_CAMF:-158}; CODE=${T940_CAMC:-d0d559511a56}; ST=${T940_STEM:-v1nm}; TAG=$([ $ST = v1nm ] || echo -$ST)
N=chain940cam$([ $F = 158 ] || echo $F)$TAG; KEY=f${F}cam$TAG; O=$R/out/$KEY; S=/home/smarton/fasth3/private/t940-stepcache-mystic-full/$KEY
C=$P/harness/bin/fasth3-cpu; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=160; CHAIN_SUBMIT_WAIT=45; CHAIN_PLAN=3
trap 'echo $? > "$M"' EXIT
say() { echo "$* $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results; }
gens() { { ls $O/gen_*.json 2>/dev/null || true; } | wc -l; }
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  [ -n "$L" ] && grep -aE -m3 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"
}
printf 'ID=t940-%s\nTASK=%s\nCONFIG=t940-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run940cam.sh %s %s %s\n' \
  $KEY ${T940_TASK:-t940} $KEY $R $P/t636/env636.yaml $D $F $CODE $ST > $D/spec-$KEY.txt
for t in 1 2 3 4; do
  [ ! -e $O/complete ] || break
  before=$(gens); rc=0; chain_job $KEY.$t $D/blx04-submit.sh $D/spec-$KEY.txt < /dev/null || rc=$?
  if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
    say "device fault after job $CHAIN_JOB_ID: $ev"
    ttp progress report failure --key t940-safety "device fault after our job $CHAIN_JOB_ID ($KEY): stopped, no retry" || true
    exit 99
  fi
  say "$KEY.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc gens=$before->$(gens)"
  [ -n "$CHAIN_JOB_ID" ] || break
  [ ! -e $O/complete ] || break
  sleep 45  # box order: let the other chains' submits in first
  if [ "$(gens)" -le "$before" ]; then
    case $CHAIN_JOB_STATUS in killed | expired) sleep 120; continue ;; esac
    say "$KEY.$t made no progress: stopped"; break
  fi
done
[ -e $O/complete ] || { ttp progress report failure --key t940-$KEY "clips incomplete: $(gens) of 10" || true; exit 3; }
ttp progress report result --key t940-$KEY "10 camera-motion clips made" || true
mkdir -p $S/bgstab $O/vb; rm -f $O/bg.jsonl; : > $O/bg.pairs; : > $O/vb.list.new
for f in $O/*_off.mp4; do b=$(basename $f _off.mp4); echo "$b $f $O/${b}_default.mp4" >> $O/bg.pairs; done
$C $PY $P/t990/bgstab.py $O $O --pairs $O/bg.pairs --out $O/bg.jsonl --viz $S/bgstab > $O/bg.log 2>&1 || say "bgstab rc=$?"
touch $O/speed.noted  # post940.sh then posts no speed table
T940_O=$O T940_P=$S $C bash $D/post940.sh $F > $O/post.log 2>&1 || say "post940 rc=$?"
cat > $S/README.txt <<TXT
Mystic Full ($ST, mode h3-10eros-max-mystic-nt, 50 steps, 1344x768, $F frames), text jobs on two camera-motion
prompts, code $CODE. Columns left to right: off (MINIMAX_H3_STEP_CACHE=0), default (the variable unset).
over_*: 6 frames at 384x216; det_*: 3 frames, window 384x384 at (480,192), full size; sbs_*: the arms side by side;
bgstab/: the background tool's mask and swim pictures (dense beside default).
TXT
# the three quick dimensions first, motion_smoothness in rows of its own
for f in $O/*_off.mp4 $O/*_default.mp4; do t=$(basename $f .mp4)
  echo "$f $t subject_consistency,background_consistency,imaging_quality $O/vb/$t.log" >> $O/vb.list.new; done
for f in $O/*_off.mp4 $O/*_default.mp4; do t=$(basename $f .mp4)
  echo "$f ${t}_ms motion_smoothness $O/vb/${t}_ms.log" >> $O/vb.list.new; done
mv $O/vb.list.new $O/vb.list
$P/harness/bin/fasth3-score ${T940_SCORE_LOCAL:+--local} --list $O/vb.list > $O/vb.out 2>&1 || say "vbench rc=$?"
python3 -I $D/cam940.py $O > $O/summary.txt 2>&1 || say "summary rc=$?"
say "post done"
