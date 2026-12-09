#!/bin/bash
# t1658: restage f201's job body and driver with the proven stop path (task 1649, commit 610bb9728a6a).
#   ttp lock <lane> -- bash tt-project/t1658/restage1658.sh <lane>          the restage, under the lane's lock (not taken here)
#   ttp lock <lane> -- bash tt-project/t1658/restage1658.sh <lane> undo     puts the .pre-t1658 copies back
#   bash tt-project/t1658/restage1658.sh <lane> check                       read-only: what is on the box
# lane: f201 (t1597/job1597.sh, the body f201's broker jobs run). After t1649/restage1649.sh. Before a change it reads f201's
# gate (t1597/gate1597.sh check: other owners' holds, the broker's queue, sulphur's idle check); BUSY ends 75.
# On the box it touches only bin/job<n>.sh and in/drive_flash.py of FastH3's lane folder: no sudo, no chip, no device,
# no reset, no process. It ends 75 while a job holds the lane's job.lock or the box is held for users, and 4 when a file
# on the box is neither git's pre-port file nor the new one (another base: nothing is changed). The new files go in
# under a temporary name, are checked there (sha256, bash -n, a Python parse, READY1205) and are then renamed over the
# old ones in one ssh call that holds job.lock; the old ones stay beside them as <name>.pre-t1658.
# Exit: 0 restaged (or already there), 75 busy, 4 another base, 5 a copy failed its check, 3 files missing, 255 ssh.
set -uo pipefail
LANE=${1:?lane}; MODE=${2:-restage}
case $LANE in
  f201) n=1597; T=/home/smarton/fasth3-f201 ;;
  *) echo "lane: f201"; exit 2 ;;
esac
case $MODE in restage|undo|check) ;; *) echo "mode: restage, undo or check"; exit 2 ;; esac
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; PORT=$(git -C $R log -1 --format=%H -- tt-project/t1597/job1597.sh); S=/home/smarton/fasth3/data/t1658/stage-$n
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
say() { echo "[$(TZ=America/Toronto date +%H:%M:%S) EST] restage1658 $LANE: $*"; }
sum() { sha256sum < "$1" | cut -c1-64; }
fb=tt-project/t$n/job$n.sh; fd=tt-project/t$n/drive_flash$n.py
git -C $R diff --quiet HEAD -- $fb $fd || { say "the body or the driver differs from git's HEAD: commit first"; exit 3; }
mkdir -p $S && git -C $R show HEAD:$fb > $S/job$n.sh && git -C $R show HEAD:$fd > $S/drive_flash.py || exit 3
NEW_B=$(sum $S/job$n.sh); NEW_D=$(sum $S/drive_flash.py)
PRE_B=$(git -C $R show $PORT^:$fb | sha256sum | cut -c1-64); PRE_D=$(git -C $R show $PORT^:$fd | sha256sum | cut -c1-64)
bash -n $S/job$n.sh && grep -q T1205_STOP_FILE $S/job$n.sh && grep -q T1205_STOP_FILE $S/drive_flash.py && grep -q '# READY1205' $S/drive_flash.py \
  || { say "the files to stage fail their own check"; exit 5; }
box() {  # box <mode>: one ssh call; all of it inside the lane folder
  $SSH $LANE bash -s -- "$1" $n $T $PRE_B $NEW_B $PRE_D $NEW_D <<'EOF'
set -u; MODE=$1; n=$2; T=$3; PRE_B=$4; NEW_B=$5; PRE_D=$6; NEW_D=$7
cd $T 2> /dev/null || { echo "no lane folder $T"; exit 3; }
b=bin/job$n.sh; d=in/drive_flash.py; tb=bin/.job$n.sh.t1658; td=in/.drive_flash.py.t1658
sum() { sha256sum < "$1" 2> /dev/null | cut -c1-64; }
[ -s $b ] && [ -s $d ] && [ -e job.lock ] || { echo "missing: $b, $d or job.lock"; exit 3; }
cb=$(sum $b); cd_=$(sum $d)
echo "on the box: $b ${cb:0:12} ($([ $cb = $NEW_B ] && echo new || { [ $cb = $PRE_B ] && echo pre-port || echo OTHER; })), $d ${cd_:0:12} ($([ $cd_ = $NEW_D ] && echo new || { [ $cd_ = $PRE_D ] && echo pre-port || echo OTHER; }))"
if [ $MODE = check ]; then flock -n job.lock true && echo "job.lock: free" || echo "job.lock: held by a job"; ls bin in 2> /dev/null | grep -c 'pre-t1658' | sed 's/^/pre-t1658 copies: /'; exit 0; fi
exec 9< job.lock; flock -n 9 || { echo "a job holds job.lock: nothing changed"; exit 75; }
if [ $MODE = undo ]; then
  [ -s $b.pre-t1658 ] && [ -s $d.pre-t1658 ] || { echo "no .pre-t1658 copies: nothing changed"; exit 3; }
  cp -p $b.pre-t1658 $tb && cp -p $d.pre-t1658 $td && mv -f $td $d && mv -f $tb $b || exit 5
  echo "UNDONE: $b $(sum $b | cut -c1-12), $d $(sum $d | cut -c1-12)"; exit 0
fi
if [ $MODE = precheck ]; then
  [ $cb = $NEW_B ] && [ $cd_ = $NEW_D ] && { echo "ALREADY the new files"; exit 10; }
  { [ $cb = $PRE_B ] || [ $cb = $NEW_B ]; } && { [ $cd_ = $PRE_D ] || [ $cd_ = $NEW_D ]; } || { echo "another base on the box: nothing changed"; exit 4; }
  exit 0
fi
# MODE = swap: the temporary copies are there
{ [ $cb = $PRE_B ] || [ $cb = $NEW_B ]; } && { [ $cd_ = $PRE_D ] || [ $cd_ = $NEW_D ]; } || { echo "another base on the box: nothing changed"; exit 4; }
[ "$(sum $tb)" = $NEW_B ] && [ "$(sum $td)" = $NEW_D ] || { echo "the temporary copies differ from the staged files: nothing changed"; exit 5; }
bash -n $tb && grep -q '# READY1205' $td && nice -n 19 $T/venv/bin/python -I -c 'import ast, sys; ast.parse(open(sys.argv[1]).read())' $td \
  || { echo "the temporary copies fail bash -n, READY1205 or the Python parse: nothing changed"; exit 5; }
[ $cb = $NEW_B ] || [ -e $b.pre-t1658 ] || cp -p $b $b.pre-t1658 || exit 5
[ $cd_ = $NEW_D ] || [ -e $d.pre-t1658 ] || cp -p $d $d.pre-t1658 || exit 5
chmod --reference=$b $tb && chmod --reference=$d $td && mv -f $td $d && mv -f $tb $b || { echo "the rename failed"; exit 5; }
[ "$(sum $b)" = $NEW_B ] && [ "$(sum $d)" = $NEW_D ] || { echo "after the rename the files differ"; exit 5; }
echo "SWAPPED: $b ${NEW_B:0:12}, $d ${NEW_D:0:12}; before: $b.pre-t1658 $(sum $b.pre-t1658 | cut -c1-12), $d.pre-t1658 $(sum $d.pre-t1658 | cut -c1-12)"
EOF
}
if [ $MODE = check ]; then box check; exit $?; fi
ttp occupancy $LANE --step deploy > /dev/null 2>&1; o=$?; [ $o = 0 ] || { say "the box is held for users (occupancy rc $o): nothing changed"; exit 75; }
g=$(timeout 60 bash $P/t1597/gate1597.sh check 2>&1 | tail -n 1); case $g in GO*) say "gate: ${g:0:160}" ;; *) say "gate: ${g:0:200}: nothing changed"; exit 75 ;; esac
say "lock: $(ttp lock --probe $LANE 2>&1 | head -c 220 | tr '\n' ' ')"
if [ $MODE = undo ]; then box undo; exit $?; fi
box precheck; rc=$?
if [ $rc = 10 ]; then say "RESTAGED already: body ${NEW_B:0:12}, driver ${NEW_D:0:12}"; echo "RESTAGED $LANE already body ${NEW_B:0:12} driver ${NEW_D:0:12}" > $S/RESULT; exit 0; fi
[ $rc = 0 ] || { say "precheck rc $rc"; exit $rc; }
RS=(nice -n 19 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
"${RS[@]}" $S/job$n.sh $LANE:$T/bin/.job$n.sh.t1658 && "${RS[@]}" $S/drive_flash.py $LANE:$T/in/.drive_flash.py.t1658 || { say "the copy failed"; exit 255; }
box swap; rc=$?
[ $rc = 0 ] || { say "swap rc $rc"; exit $rc; }
at="$(TZ=America/Toronto date +%H:%M) EST $(date +%m-%d)"
led=failed
ttp machines change add $LANE "FastH3 task 1658: restaged f201's job body $T/bin/job$n.sh (sha256 ${NEW_B:0:12}) and driver $T/in/drive_flash.py (sha256 ${NEW_D:0:12}) at $at with the proven stop path (commit $PORT: stop file first, SIGTERM at 4 s, SIGUSR1 at 8 s, no SIGKILL, a stop <tag> mode); under the lane's lock with job.lock free; FastH3's own lane folder only, no device opened, no process touched" \
  --undo "none: FastH3's own lane files; the earlier ones are beside them as .pre-t1658, and 'ttp lock $LANE -- bash $P/t1658/restage1658.sh $LANE undo' puts them back" --expires 1h > $S/ledger.out 2>&1 && led=ok
say "RESTAGED body ${NEW_B:0:12}, driver ${NEW_D:0:12}; ledger $led"
echo "RESTAGED $LANE at $at body ${NEW_B:0:12} driver ${NEW_D:0:12} ledger $led" > $S/RESULT
exit 0
