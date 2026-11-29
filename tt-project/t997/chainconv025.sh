#!/bin/bash
# t997: driver of the one conversion of the Mystic Full 0.25 file (v1nm025) on blx04 (coordinator update 00:31 PST
# 11-29). CPU steps here, then one broker job of conv025.sh (900 s limit, preemptable), submitted with chain_job:
#   chainconv025.sh <commit>
#   ttp detach chainconv025 --idle-ok "waits on the blx04 broker" -- bash tt-project/t997/chainconv025.sh <commit>
# Steps: nothing to do when converted weights exist (leaf025.sh: FastH3's shared copy or sulphur's own); the file's
# size and sha256 (hashed once through fasth3-cpu; the result is kept in /home/smarton/fasth3/data/t979/k/post/
# v1nm025.sha256 with the file's device:inode:mtime, so the same file is never hashed twice); the tree snapshot
# (t940's setup940.sh); the link <t940 dit_cache>/minimax-h3/<name> -> shared/v1nm025/<name>, so the job writes the
# one shared copy; then the job. blx04 takes one job of a task at a time (fasth3-blx04-locked-run), so beside the
# Turbo rows' chain (chain997.sh m) the submit is refused until a gap between that chain's jobs: it is retried
# every 20 s for up to 8 h. A preempted job (users go first) or one that found the lock held is submitted again, at
# most 3 jobs in all. While this driver lives it holds /home/smarton/fasth3/data/t979/conv025-v1nm025.lock:
# leaf025.sh reads it as "a conversion is on its way".
# Results: chainconv025.results; chainconv025.done holds the exit code. Exit 0: converted weights exist. 3: set-up.
# 4: the file is not the expected one (size or sha256): nothing converted. 11: no job could be submitted. 99: a
# device fault after our job (chainconv025.safety_stop): stopped. Else the last job's exit code.
set -o pipefail
SHA=${1:?commit}; STEM=v1nm025; SIZE=40222982264
SUM=7215ea7012f317e646888da6ef4422fb51161505b03a5987120c60cc097811fc
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t997; H=$P/harness/bin
R=/home/smarton/fasth3/data/t940; K=/home/smarton/fasth3/data/t979
exec 7>> $K/conv025-$STEM.lock
flock -n 7 || { echo "chainconv025: another driver holds $K/conv025-$STEM.lock"; exit 3; }
M=$D/chainconv025.done; rm -f $M; FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
say() { echo "$(TZ=America/Los_Angeles date '+%F %H:%M PST') $*" | tee -a $D/chainconv025.results; }
if L=$(bash $D/leaf025.sh $STEM 2>/dev/null); then say "converted weights of $STEM exist: $L (nothing to do)"; exit 0; fi
F=$(bash $D/where025.sh $STEM 2>&1) || { say "no whole file of $STEM: $F"; exit 3; }
b=$(stat -Lc %s $F)
[ "$b" = $SIZE ] || { say "$F has $b bytes, not $SIZE: not converted"
  ttp note "t997: $F has $b bytes, not the expected $SIZE: not converted" || true; exit 4; }
FX=$K/k/post/$STEM.sha256; id=$(stat -Lc %d:%i:%Y $F)
if [ "$(awk '{print $1, $2; exit}' $FX 2>/dev/null)" != "$SUM $id" ]; then
  s=$($H/fasth3-cpu sha256sum $F 7>&- | awk '{print $1; exit}')
  [ "$s" = $SUM ] || { say "sha256 of $F is ${s:-unread}, not $SUM: not converted"
    ttp note "t997: sha256 of $F is ${s:-unread}, not the expected $SUM: not converted" || true; exit 4; }
  mkdir -p $K/k/post
  echo "$s $id $F $SIZE bytes, hashed $(TZ=America/Los_Angeles date '+%F %H:%M %Z')" > $FX.new && mv $FX.new $FX
fi
say "$F: $SIZE bytes, sha256 as expected"
want=$(git -C $P/.. rev-parse "$SHA^{commit}") || { say "no commit $SHA"; exit 3; }
T940_STEM=$STEM $H/fasth3-cpu bash $P/t940/setup940.sh $want > $D/chainconv025.setup.log 2>&1 7>&-; rc=$?
case $rc in 0 | 4) ;; *) say "setup940.sh rc $rc: $(tail -n 2 $D/chainconv025.setup.log | tr '\n' ' ')"; exit 3 ;; esac
[ "$(cat $R/tree-${want:0:12}/COMMIT 2>/dev/null)" = "$want" ] || { say "no tree snapshot of $want under $R"; exit 3; }
N=comfy_pruned_${STEM}_${SIZE}_resident_adaln; E=$R/dit_cache/minimax-h3; SH=/home/smarton/fasth3/data/shared/$STEM
mkdir -p $SH/$N || { say "cannot make $SH/$N"; exit 3; }
if [ -L $E/$N ]; then
  [ "$(readlink -f $E/$N)" = "$(readlink -f $SH/$N)" ] || { say "$E/$N links to $(readlink -f $E/$N), not $SH/$N"; exit 3; }
elif [ -e $E/$N ]; then say "$E/$N is there and is no link: a job would write a second copy"; exit 3
else ln -s $SH/$N $E/$N || { say "cannot link $E/$N"; exit 3; }
fi
export FH_URGENT_TASK=t997
source $P/harness/templates/chain/chainlib.sh
CHAIN_STATE=$D/chainconv025.state; CHAIN_LOG=$D/chainconv025.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=90; CHAIN_SUBMIT_WAIT=20
CHAIN_PLAN=1
SPEC=$D/spec-conv025.txt
printf 'ID=t997-conv025\nTASK=t997\nCONFIG=t997-conv025\nTIMEOUT=900\nWORKDIR=%s\nENV=%s\nCMD=bash %s/conv025.sh %s\n' \
  $K $P/t636/env636.yaml $D $want > $SPEC.new && mv $SPEC.new $SPEC
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
for t in 1 2 3; do
  n=0; until $H/fasth3-box-health blx04 > /dev/null 2>&1; do
    n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: conv.$t not submitted"; FAIL=11; exit 11; }
    sleep 120; done
  T1=$(date +%s)
  while :; do
    chain_job conv.$t $D/blx04-submit.sh $SPEC 7>&- < /dev/null; rc=$?
    [ -n "$CHAIN_JOB_ID" ] && break
    { [ $rc = 11 ] && [ $(($(date +%s) - T1)) -lt 28800 ]; } \
      || { say "conv.$t: no job after $((($(date +%s) - T1) / 60)) min (chain_job rc $rc): $(tail -n 1 $CHAIN_LOG)"; FAIL=11; exit 11; }
    sleep 20
  done
  if ev=$(device_fault_after "$CHAIN_JOB_ID" 20); then
    printf 'job %s (conv.%s): %s\n' "$CHAIN_JOB_ID" $t "$ev" > $D/chainconv025.safety_stop
    say "device fault after our job $CHAIN_JOB_ID (conv.$t): stopped, no retry"
    ttp progress report failure --key t997-safety "device fault after our job $CHAIN_JOB_ID (conv.$t): stopped, no retry" || true
    FAIL=99; exit 99
  fi
  say "conv.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04"
  [ "$CHAIN_JOB_EXIT" = 0 ] && break
  # a user's job took the box (users go first), or another job held the conversion lock: the next job starts again
  case "$CHAIN_JOB_STATUS:$CHAIN_JOB_EXIT" in killed:* | preempted:* | *:143 | *:7) sleep 60 ;; *) break ;; esac
done
if [ "$CHAIN_JOB_EXIT" = 0 ]; then
  for i in 1 2 3; do L=$(bash $D/leaf025.sh $STEM 2>&1) && break; sleep 60; done  # sulphur's own must be 2 min old
  if [ -s "$L/cache_dict.json" ]; then
    g=$(timeout 200 du -sxBG /home/smarton/fasth3/data 2>/dev/null | cut -f1)
    say "converted weights of $STEM: $L ($(ls $L | wc -l) files, blx04 job $CHAIN_JOB_ID); /home/smarton/fasth3/data holds ${g:-(scan timed out)}"
    ttp progress report result --key t997-conv025 "v1nm025 converted by blx04 job $CHAIN_JOB_ID: $L; the data folder holds ${g:-?}" || true
    ttp note "t997: v1nm025 converted by blx04 job $CHAIN_JOB_ID into $L; /home/smarton/fasth3/data holds ${g:-?}" || true
    exit 0
  fi
  say "job $CHAIN_JOB_ID ended 0, but no converted weights: $L"; FAIL=8
else
  FAIL=${CHAIN_JOB_EXIT:-11}; case $FAIL in 0 | '' | *[!0-9]*) FAIL=11 ;; esac
fi
ttp progress report failure --key t997-conv025 "v1nm025 not converted: blx04 job $CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT" || true
exit $FAIL
