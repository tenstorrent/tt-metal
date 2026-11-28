#!/bin/bash
# t971 (re-review of #970) on blx04: the e2e of the rebased landing head (run971.sh), one broker job; a second only when the
# first ended clean with blocks left or a user's job killed it (users go first). From t945/chain945.sh.
# Relaunch unchanged after a reboot: chainlib adopts jobs already submitted. A device fault stops it (no retry).
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t971; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain971; O=$R/out/e2e
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=160; CHAIN_SUBMIT_WAIT=45; CHAIN_PLAN=2
FAIL=1
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
gens() { [ -f $O/results.jsonl ] && wc -l < $O/results.jsonl || echo 0; }
for t in 1 2 3; do
  [ ! -e $O/done ] || break
  before=$(gens); rc=0; chain_job e2e.$t $D/blx04-submit.sh $D/spec-e2e.txt < /dev/null || rc=$?
  echo "e2e.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc done=$([ -e $O/done ] && echo yes || echo no) gens=$before->$(gens) box=blx04 $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
  [ -n "$CHAIN_JOB_ID" ] || break
  L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    echo "device fault after job $CHAIN_JOB_ID: stopped, no retry" >> $D/$N.results; FAIL=99; exit 0; fi
  # a failed job is a result to read, not to repeat; a clean end with blocks left or a kill runs again
  [ "$CHAIN_JOB_EXIT" = 0 ] || [ "$CHAIN_JOB_STATUS" = killed ] || break
  [ "$CHAIN_JOB_EXIT" = 0 ] && [ "$(gens)" = "$before" ] && break  # clean but no clip added: no progress to repeat
done
[ -e $O/done ] && FAIL=0
echo "chain done fail=$FAIL $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
